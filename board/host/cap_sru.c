/*
 * cap_sru.c — SRU 外壳的命令（DDR 读写、核心复位、测试核心、帧检查）
 *
 * 本文件是新写的，不是从硬件实验室复制的。寄存器表见 docs/board.md 第 3 节
 * 与 board/host/profiles/sru_shell.ini；DDR 传输复用 cap_dma.c 的
 * dma_pool_* / dma_transfer（主机内存块表、描述符、状态轮询、驱动 DMA 分配）。
 *
 *   sru status
 *   sru core-reset on|off
 *   sru ddr-write a|b BYTE_ADDR FILE
 *   sru ddr-read  a|b BYTE_ADDR LENGTH FILE
 *   sru ddr-fill  a|b BYTE_ADDR LENGTH VALUE32
 *   sru ddr-verify a|b BYTE_ADDR FILE
 *   sru coretest rw|be|lat|frame [--ch a|b] [--addr W] [--count N] [--seed S]
 *                                 [--gap G] [--timeout SEC]
 *   sru core-ops FILE [--timeout SEC]
 *   sru frame-check BYTE_ADDR SEED [--save FILE]
 *
 * `core-ops` 回放 `tools/board_run.py export` 生成的 op 序列。每条记录 24 字节小端：
 * op / 字地址 / 写值 / 期望 / 掩码 / 参数，op 码与 `rtl/tb/top/tb_core.sv` 相同
 * （0 写、1 读并比较、2 等完成、3 延时、4 导出、5 打印统计）。地址是 BAR0 核心窗口
 * （`sru.core_window`）内的字地址，字节偏移 = 字地址 * 4。同目录的 `regnames.txt`
 * （字地址 + 名字）用来打印寄存器名；没有这个文件时按字地址打印。
 *
 * DMA 看到的 FPGA 地址：addr[32] = 1 是图案窗口；addr[32] = 0 是 DDR，
 * addr[31] 选路（0 = A，1 = B），addr[30:0] 是路内字节地址。
 * DDR 的一个字是 64 字节；起始地址和长度必须 32 字节对齐（建议 64）。
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tool.h"

#define CORE_CTRL_START  0x00000001u
#define CORE_CTRL_ABORT  0x00000002u

#define CORE_ST_BUSY     0x00000001u
#define CORE_ST_DONE     0x00000002u
#define CORE_ST_ERROR    0x00000004u
#define CORE_ST_ABORTED  0x00000008u
#define CORE_ST_FRAME    0x00000010u

/* 渲染核心 CTRL / STATUS 的位（sru/board/coreregs.py）。 */
#define RENDER_CTRL_START  0x00000001u
#define RENDER_CTRL_CLEAR  0x00000002u
#define RENDER_ST_BUSY     0x00000001u
#define RENDER_ST_DONE     0x00000002u

/* op 码与 tb_core.sv 相同。 */
#define OP_WRITE 0u
#define OP_READ  1u
#define OP_WAIT  2u
#define OP_DELAY 3u
#define OP_DUMP  4u
#define OP_PRINT 5u
#define OP_RECORD_U32 6u
#define OP_MAX_RECORDS (1u << 20)

#define DDR_ST_CAL_OK    0x01u
#define DDR_ST_CAL_FAIL  0x02u
#define DDR_ST_RST_DONE  0x04u
#define DDR_ST_CORE_QUIET 0x08u
#define DDR_ST_HOST_QUIET 0x10u

/* ------------------------------------------------------------ helpers */

static uint32_t core_off(const char *key)
{
    return reg("sru.core_window") + reg(key);
}

static uint32_t core_rd(const char *key)
{
    return rd(core_off(key));
}

static void core_wr(const char *key, uint32_t v)
{
    wr(core_off(key), v);
}

/* 核心窗口的字地址（csr_addr）→ BAR0 字节偏移。 */
static uint32_t core_word_off(uint32_t word)
{
    return reg("sru.core_window") + word * 4u;
}

static uint32_t core_rd_word(uint32_t word)
{
    return rd(core_word_off(word));
}

static void core_wr_word(uint32_t word, uint32_t v)
{
    wr(core_word_off(word), v);
}

static int parse_chan(const char *s, int *chan)
{
    if (!s || (s[0] && s[1]))
        return -1;
    if (s[0] == 'a' || s[0] == 'A') {
        *chan = 0;
        return 0;
    }
    if (s[0] == 'b' || s[0] == 'B') {
        *chan = 1;
        return 0;
    }
    return -1;
}

static int parse_u64(const char *s, uint64_t *v)
{
    char *end = NULL;
    unsigned long long x = strtoull(s, &end, 0);
    if (!s || !*s || end == s || *end)
        return -1;
    *v = (uint64_t)x;
    return 0;
}

static int parse_u32(const char *s, uint32_t *v)
{
    uint64_t x;
    if (parse_u64(s, &x) != 0 || x > 0xFFFFFFFFull)
        return -1;
    *v = (uint32_t)x;
    return 0;
}

/* 长度可以带 K / M / G 后缀（十进制或 0x 前缀都行）。 */
static int parse_size(const char *s, uint64_t *v)
{
    char *end = NULL;
    unsigned long long x = strtoull(s, &end, 0);
    if (!s || !*s || end == s)
        return -1;
    if (*end == 'K' || *end == 'k') { x <<= 10; end++; }
    else if (*end == 'M' || *end == 'm') { x <<= 20; end++; }
    else if (*end == 'G' || *end == 'g') { x <<= 30; end++; }
    if (*end)
        return -1;
    *v = (uint64_t)x;
    return 0;
}

static int shell_ok(const char *command)
{
    uint32_t sid = rd(reg("regs.shell_id"));
    if (sid != reg("sru.shell_id_value")) {
        fprintf(stderr, "'%s': SHELL_ID reads 0x%08X at BAR0 + 0x%X, expected 0x%08X "
                        "(wrong bitstream or profile 0x%08X).\n",
                command, (unsigned)sid, (unsigned)reg("regs.shell_id"),
                (unsigned)reg("sru.shell_id_value"),
                (unsigned)g_prof->shell_id);
        return -1;
    }
    if (require_id() != 0)
        return -1;
    return 0;
}

static int require_sru(uint32_t cap, const char *command)
{
    if (need_cap(cap, command) != 0)
        return -1;
    return shell_ok(command);
}

static int ddr_calibrated(int chan, const char *command)
{
    uint32_t st = rd(reg("sru.ddr_status"));
    unsigned sh = chan ? 8 : 0;
    unsigned s = (st >> sh) & 0xFFu;
    if ((s & DDR_ST_CAL_OK) && !(s & DDR_ST_CAL_FAIL))
        return 0;
    fprintf(stderr, "'%s': DDR channel %c not calibrated (DDR_STATUS 0x%08X, "
                    "channel status 0x%02X: cal ok %u, cal fail %u).\n",
            command, chan ? 'B' : 'A', (unsigned)st, s, (unsigned)(s & DDR_ST_CAL_OK),
            (unsigned)((s & DDR_ST_CAL_FAIL) ? 1u : 0u));
    return -1;
}

static int ddr_range(int chan, uint64_t addr, uint64_t len, const char *command)
{
    uint64_t limit = reg("sru.ddr_chan_bytes");
    if (addr % 32 || len % 32) {
        fprintf(stderr, "'%s': byte address 0x%llX and length %llu must be multiples of 32.\n",
                command, (unsigned long long)addr, (unsigned long long)len);
        return -1;
    }
    if (len == 0) {
        fprintf(stderr, "'%s': length is 0.\n", command);
        return -1;
    }
    if (addr >= limit || len > limit - addr) {
        fprintf(stderr, "'%s': range [0x%llX, 0x%llX) leaves channel %c (limit 0x%llX).\n",
                command, (unsigned long long)addr, (unsigned long long)(addr + len),
                chan ? 'B' : 'A', (unsigned long long)limit);
        return -1;
    }
    return 0;
}

/* DMA 的 FPGA 地址：bit31 选路，bit30:0 是路内字节地址。 */
static uint64_t ddr_fpga_addr(int chan, uint64_t byte_addr)
{
    return ((uint64_t)chan << 31) | byte_addr;
}

/* ------------------------------------------------------- host pool / file */

static int pool_open(const char *command)
{
    if (dma_pool_chunks())
        return 0;
    unsigned n = rd(reg("regs.dma_chunk_count"));
    if (n > BAR_DMA_MAX_CHUNKS)
        n = BAR_DMA_MAX_CHUNKS;
    if (n < 2) {
        fprintf(stderr, "'%s': the engine offers %u host chunks; at least 2 are needed.\n",
                command, n);
        return -1;
    }
    uint32_t chunk = 1u << rd(reg("regs.dma_chunk_shift"));
    if (dma_pool_init(n, chunk) != 0)
        return -1;
    return 0;
}

static uint32_t pool_max_xfer(void)
{
    unsigned n = dma_pool_chunks();
    if (n < 2)
        return 0;
    return (n - 1) * dma_pool_chunk_bytes();
}

/* 把池里 [first, first+len) 个字节清零；len 可以跨块。 */
static void pool_zero_range(unsigned first, uint64_t from, uint64_t to)
{
    uint32_t cb = dma_pool_chunk_bytes();
    for (uint64_t o = from; o < to;) {
        unsigned c = first + (unsigned)(o / cb);
        size_t in = (size_t)(o % cb);
        size_t n = (size_t)(to - o < cb - in ? to - o : cb - in);
        memset(dma_pool_va(c) + in, 0, n);
        o += n;
    }
}

static int pool_read_file(FILE *f, unsigned first, uint64_t len)
{
    uint32_t cb = dma_pool_chunk_bytes();
    for (uint64_t o = 0; o < len;) {
        unsigned c = first + (unsigned)(o / cb);
        size_t in = (size_t)(o % cb);
        size_t n = (size_t)(len - o < cb - in ? len - o : cb - in);
        if (fread(dma_pool_va(c) + in, 1, n, f) != n)
            return -1;
        o += n;
    }
    return 0;
}

static int pool_write_file(FILE *f, unsigned first, uint64_t len)
{
    uint32_t cb = dma_pool_chunk_bytes();
    for (uint64_t o = 0; o < len;) {
        unsigned c = first + (unsigned)(o / cb);
        size_t in = (size_t)(o % cb);
        size_t n = (size_t)(len - o < cb - in ? len - o : cb - in);
        if (fwrite(dma_pool_va(c) + in, 1, n, f) != n)
            return -1;
        o += n;
    }
    return 0;
}

/* 读文件长度；> 2 GB 时退回逐段计数（Windows 的 ftell 是 32 位）。 */
static int file_length(FILE *f, uint64_t *len)
{
    if (fseek(f, 0, SEEK_END) == 0) {
        long n = ftell(f);
        if (n >= 0) {
            rewind(f);
            *len = (uint64_t)n;
            return 0;
        }
    }
    if (fseek(f, 0, SEEK_SET) != 0)
        return -1;
    uint8_t buf[65536];
    uint64_t n = 0;
    size_t r;
    while ((r = fread(buf, 1, sizeof(buf), f)) > 0)
        n += r;
    if (ferror(f))
        return -1;
    rewind(f);
    *len = n;
    return 0;
}

static int xfer_block(int chan, uint64_t addr, uint32_t len, int dir, const char *command)
{
    double timeout = 5.0 + (double)len / 5e8;
    uint64_t cycles = 0;
    if (dma_transfer(dir, ddr_fpga_addr(chan, addr), len, 1, 1, timeout, &cycles) != 0) {
        fprintf(stderr, "'%s': DMA %s transfer failed at byte address 0x%llX, %u bytes.\n",
                command, dir == DMA_DIR_H2D ? "H2D" : "D2H",
                (unsigned long long)addr, (unsigned)len);
        return -1;
    }
    return 0;
}

/* ---------------------------------------------------------------- status */

static int cmd_status(void)
{
    if (need_cap(CAP_DDR4, "sru status") != 0 || need_cap(CAP_PR, "sru status") != 0 ||
        need_cap(CAP_DMA, "sru status") != 0)
        return 3;
    if (shell_ok("sru status") != 0)
        return 3;

    uint32_t ds = rd(reg("sru.ddr_status"));
    uint32_t cs = rd(reg("sru.core_status"));
    uint32_t cc = rd(reg("sru.core_ctrl"));
    printf("SHELL:     ID 0x%08X, VERSION 0x%08X, CAPS 0x%08X, CAPS2 0x%08X\n",
           (unsigned)rd(reg("regs.shell_id")), (unsigned)rd(reg("regs.dma_version")),
           (unsigned)g_caps, (unsigned)rd(reg("regs.caps2")));

    for (int ch = 0; ch < 2; ch++) {
        unsigned s = (ds >> (8 * ch)) & 0xFFu;
        printf("DDR %c:     0x%02X  cal ok %u, cal fail %u, user reset released %u, "
               "core port quiet %u, host port quiet %u\n", ch ? 'B' : 'A', s,
               (unsigned)((s & DDR_ST_CAL_OK) ? 1u : 0u),
               (unsigned)((s & DDR_ST_CAL_FAIL) ? 1u : 0u),
               (unsigned)((s & DDR_ST_RST_DONE) ? 1u : 0u),
               (unsigned)((s & DDR_ST_CORE_QUIET) ? 1u : 0u),
               (unsigned)((s & DDR_ST_HOST_QUIET) ? 1u : 0u));
    }
    printf("DDR PLL:   %s\n", (ds >> 16) & 1u ? "locked" : "UNLOCKED");
    printf("CORE:      0x%08X  id 0x%04X, PR freeze %u, reset %u, PLL %u\n", (unsigned)cs,
           (unsigned)(cs & 0xFFFFu), (unsigned)((cs >> 16) & 1u), (unsigned)((cs >> 17) & 1u),
           (unsigned)((cs >> 18) & 1u));
    printf("CORE_CTRL: 0x%08X  (hold core in reset %u)\n", (unsigned)cc, (unsigned)(cc & 1u));
    printf("DMA:       DDR writes %u words, DDR reads %u words, DMA_ERR 0x%08X%s\n",
           (unsigned)rd(reg("sru.dma_wr_words")), (unsigned)rd(reg("sru.dma_rd_words")),
           (unsigned)rd(reg("sru.dma_err")),
           (rd(reg("sru.dma_err")) & 1u) ? "  (burst crossed a channel boundary, sticky)" : "");
    print_temp_line();
    return 0;
}

static int cmd_core_reset(int argc, char **argv)
{
    if (argc != 1 || (strcmp(argv[0], "on") && strcmp(argv[0], "off"))) {
        fprintf(stderr, "usage: sru_host sru core-reset on|off\n");
        return 2;
    }
    if (require_sru(CAP_PR, "sru core-reset") != 0)
        return 3;
    int on = !strcmp(argv[0], "on");
    uint32_t v = rd(reg("sru.core_ctrl"));
    if (on)
        v |= 1u;
    else
        v &= ~1u;
    wr(reg("sru.core_ctrl"), v);
    printf("CORE_CTRL 0x%04X <- 0x%08X (core %s)\n", (unsigned)reg("sru.core_ctrl"), (unsigned)v,
           on ? "held in reset" : "released");
    return 0;
}

/* ------------------------------------------------------------- DDR file ops */

static int cmd_ddr_write(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: sru_host sru ddr-write a|b BYTE_ADDR FILE\n");
        return 2;
    }
    int chan;
    uint64_t addr;
    if (parse_chan(argv[0], &chan) != 0 || parse_u64(argv[1], &addr) != 0) {
        fprintf(stderr, "sru ddr-write: bad channel or byte address.\n");
        return 2;
    }
    if (require_sru(CAP_DDR4, "sru ddr-write") != 0 ||
        need_cap(CAP_DMA, "sru ddr-write") != 0)
        return 3;
    if (ddr_calibrated(chan, "sru ddr-write") != 0)
        return 3;

    FILE *f = fopen(argv[2], "rb");
    if (!f) {
        perror(argv[2]);
        return 2;
    }
    uint64_t flen = 0;
    if (file_length(f, &flen) != 0) {
        fprintf(stderr, "%s: cannot determine the file length\n", argv[2]);
        fclose(f);
        return 2;
    }
    if (flen == 0) {
        fprintf(stderr, "%s: empty file\n", argv[2]);
        fclose(f);
        return 2;
    }
    uint64_t padded = (flen + 63u) & ~(uint64_t)63u;
    if (ddr_range(chan, addr, padded, "sru ddr-write") != 0) {
        fclose(f);
        return 2;
    }
    if (pool_open("sru ddr-write") != 0) {
        fclose(f);
        return 1;
    }

    uint32_t max_xfer = pool_max_xfer();
    printf("DDR write: channel %c, byte 0x%llX, %llu bytes (%llu after 64-byte padding), "
           "%u MB host blocks\n", chan ? 'B' : 'A', (unsigned long long)addr,
           (unsigned long long)flen, (unsigned long long)padded, (unsigned)(max_xfer >> 20));
    double t0 = plat_now();
    for (uint64_t off = 0; off < padded;) {
        uint32_t n = (uint32_t)(padded - off < max_xfer ? padded - off : max_xfer);
        uint64_t real = off < flen ? (flen - off < n ? flen - off : n) : 0;
        if (real && pool_read_file(f, 1, real) != 0) {
            fprintf(stderr, "%s: read error at offset 0x%llX\n", argv[2], (unsigned long long)off);
            fclose(f);
            dma_pool_done();
            return 2;
        }
        pool_zero_range(1, real, n);
        if (xfer_block(chan, addr + off, n, DMA_DIR_H2D, "sru ddr-write") != 0) {
            fclose(f);
            dma_pool_done();
            return 6;
        }
        off += n;
        if (padded > max_xfer)
            printf("  %llu / %llu bytes\n", (unsigned long long)off, (unsigned long long)padded);
    }
    double dt = plat_now() - t0;
    fclose(f);
    dma_pool_done();
    printf("Wrote %llu bytes in %.3f s (%.1f MB/s)\n", (unsigned long long)padded, dt,
           dt > 1e-9 ? (double)padded / dt / 1e6 : 0.0);
    return 0;
}

static int cmd_ddr_read(int argc, char **argv)
{
    if (argc != 4) {
        fprintf(stderr, "usage: sru_host sru ddr-read a|b BYTE_ADDR LENGTH FILE\n");
        return 2;
    }
    int chan;
    uint64_t addr, len;
    if (parse_chan(argv[0], &chan) != 0 || parse_u64(argv[1], &addr) != 0 ||
        parse_size(argv[2], &len) != 0) {
        fprintf(stderr, "sru ddr-read: bad channel, byte address or length.\n");
        return 2;
    }
    if (require_sru(CAP_DDR4, "sru ddr-read") != 0 || need_cap(CAP_DMA, "sru ddr-read") != 0)
        return 3;
    if (ddr_calibrated(chan, "sru ddr-read") != 0)
        return 3;
    if (ddr_range(chan, addr, len, "sru ddr-read") != 0)
        return 2;
    if (pool_open("sru ddr-read") != 0)
        return 1;

    FILE *f = fopen(argv[3], "wb");
    if (!f) {
        perror(argv[3]);
        dma_pool_done();
        return 2;
    }
    uint32_t max_xfer = pool_max_xfer();
    printf("DDR read:  channel %c, byte 0x%llX, %llu bytes, %u MB host blocks\n", chan ? 'B' : 'A',
           (unsigned long long)addr, (unsigned long long)len, (unsigned)(max_xfer >> 20));
    double t0 = plat_now();
    for (uint64_t off = 0; off < len;) {
        uint32_t n = (uint32_t)(len - off < max_xfer ? len - off : max_xfer);
        if (xfer_block(chan, addr + off, n, DMA_DIR_D2H, "sru ddr-read") != 0) {
            fclose(f);
            dma_pool_done();
            return 6;
        }
        if (pool_write_file(f, 1, n) != 0) {
            fprintf(stderr, "%s: write error at offset 0x%llX\n", argv[3], (unsigned long long)off);
            fclose(f);
            dma_pool_done();
            return 2;
        }
        off += n;
        if (len > max_xfer)
            printf("  %llu / %llu bytes\n", (unsigned long long)off, (unsigned long long)len);
    }
    double dt = plat_now() - t0;
    fclose(f);
    dma_pool_done();
    printf("Read %llu bytes in %.3f s (%.1f MB/s)\n", (unsigned long long)len, dt,
           dt > 1e-9 ? (double)len / dt / 1e6 : 0.0);
    return 0;
}

static int cmd_ddr_fill(int argc, char **argv)
{
    if (argc != 4) {
        fprintf(stderr, "usage: sru_host sru ddr-fill a|b BYTE_ADDR LENGTH VALUE32\n");
        return 2;
    }
    int chan;
    uint64_t addr, len;
    uint32_t value;
    if (parse_chan(argv[0], &chan) != 0 || parse_u64(argv[1], &addr) != 0 ||
        parse_size(argv[2], &len) != 0 || parse_u32(argv[3], &value) != 0) {
        fprintf(stderr, "sru ddr-fill: bad channel, byte address, length or value.\n");
        return 2;
    }
    if (require_sru(CAP_DDR4, "sru ddr-fill") != 0 || need_cap(CAP_DMA, "sru ddr-fill") != 0)
        return 3;
    if (ddr_calibrated(chan, "sru ddr-fill") != 0)
        return 3;
    if (ddr_range(chan, addr, len, "sru ddr-fill") != 0)
        return 2;
    if (len % 4) {
        fprintf(stderr, "sru ddr-fill: length must be a multiple of 4 bytes.\n");
        return 2;
    }
    if (pool_open("sru ddr-fill") != 0)
        return 1;

    uint32_t max_xfer = pool_max_xfer();
    uint32_t cb = dma_pool_chunk_bytes();
    printf("DDR fill:  channel %c, byte 0x%llX, %llu bytes, value 0x%08X\n", chan ? 'B' : 'A',
           (unsigned long long)addr, (unsigned long long)len, (unsigned)value);
    double t0 = plat_now();
    for (uint64_t off = 0; off < len;) {
        uint32_t n = (uint32_t)(len - off < max_xfer ? len - off : max_xfer);
        for (uint32_t o = 0; o < n; o += cb) {
            uint32_t m = n - o < cb ? n - o : cb;
            uint32_t *p = (uint32_t *)dma_pool_va(1 + o / cb);
            for (uint32_t i = 0; i < m / 4; i++)
                p[i] = value;
        }
        if (xfer_block(chan, addr + off, n, DMA_DIR_H2D, "sru ddr-fill") != 0) {
            dma_pool_done();
            return 6;
        }
        off += n;
        if (len > max_xfer)
            printf("  %llu / %llu bytes\n", (unsigned long long)off, (unsigned long long)len);
    }
    double dt = plat_now() - t0;
    dma_pool_done();
    printf("Filled %llu bytes in %.3f s (%.1f MB/s)\n", (unsigned long long)len, dt,
           dt > 1e-9 ? (double)len / dt / 1e6 : 0.0);
    return 0;
}

static int cmd_ddr_verify(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: sru_host sru ddr-verify a|b BYTE_ADDR FILE\n");
        return 2;
    }
    int chan;
    uint64_t addr;
    if (parse_chan(argv[0], &chan) != 0 || parse_u64(argv[1], &addr) != 0) {
        fprintf(stderr, "sru ddr-verify: bad channel or byte address.\n");
        return 2;
    }
    if (require_sru(CAP_DDR4, "sru ddr-verify") != 0 ||
        need_cap(CAP_DMA, "sru ddr-verify") != 0)
        return 3;
    if (ddr_calibrated(chan, "sru ddr-verify") != 0)
        return 3;

    FILE *f = fopen(argv[2], "rb");
    if (!f) {
        perror(argv[2]);
        return 2;
    }
    uint64_t flen = 0;
    if (file_length(f, &flen) != 0) {
        fprintf(stderr, "%s: cannot determine the file length\n", argv[2]);
        fclose(f);
        return 2;
    }
    if (flen == 0) {
        fprintf(stderr, "%s: empty file\n", argv[2]);
        fclose(f);
        return 2;
    }
    uint64_t padded = (flen + 63u) & ~(uint64_t)63u;
    if (ddr_range(chan, addr, padded, "sru ddr-verify") != 0) {
        fclose(f);
        return 2;
    }
    if (pool_open("sru ddr-verify") != 0) {
        fclose(f);
        return 1;
    }

    uint32_t max_xfer = pool_max_xfer();
    uint32_t cb = dma_pool_chunk_bytes();
    printf("DDR verify: channel %c, byte 0x%llX, %llu bytes (%llu after padding)\n",
           chan ? 'B' : 'A', (unsigned long long)addr, (unsigned long long)flen,
           (unsigned long long)padded);
    uint64_t first = ~0ull;
    uint8_t first_exp = 0, first_got = 0;
    for (uint64_t off = 0; off < padded && first == ~0ull;) {
        uint32_t n = (uint32_t)(padded - off < max_xfer ? padded - off : max_xfer);
        if (xfer_block(chan, addr + off, n, DMA_DIR_D2H, "sru ddr-verify") != 0) {
            fclose(f);
            dma_pool_done();
            return 6;
        }
        uint64_t real = off < flen ? (flen - off < n ? flen - off : n) : 0;
        /* 文件字节逐块读入池尾部的临时区不划算：这里直接把文件块读到池 1 之外的
         * 空间会覆盖读回数据，所以按 64 KB 的小段比较。 */
        uint8_t tmp[64 * 1024];
        for (uint64_t done = 0; done < n; done += sizeof(tmp)) {
            size_t m = (size_t)(n - done < sizeof(tmp) ? n - done : sizeof(tmp));
            size_t want = (size_t)(done < real ? (real - done < m ? real - done : m) : 0);
            if (want && fread(tmp, 1, want, f) != want) {
                fprintf(stderr, "%s: read error at offset 0x%llX\n", argv[2],
                        (unsigned long long)(off + done));
                fclose(f);
                dma_pool_done();
                return 2;
            }
            memset(tmp + want, 0, m - want);
            for (size_t i = 0; i < m; i++) {
                uint64_t o = done + i;
                uint8_t got = *(dma_pool_va(1 + (unsigned)(o / cb)) + (size_t)(o % cb));
                if (got != tmp[i]) {
                    first = off + o;
                    first_exp = tmp[i];
                    first_got = got;
                    break;
                }
            }
            if (first != ~0ull)
                break;
        }
        off += n;
    }
    fclose(f);
    dma_pool_done();
    if (first == ~0ull) {
        printf("DDR verify: %llu bytes identical\n", (unsigned long long)padded);
        return 0;
    }
    printf("DDR verify: FIRST DIFFERENCE at byte 0x%llX (channel %c, +0x%llX): "
           "expected 0x%02X, read 0x%02X\n", (unsigned long long)(addr + first),
           chan ? 'B' : 'A', (unsigned long long)first, (unsigned)first_exp,
           (unsigned)first_got);
    return 4;
}

/* ------------------------------------------------------------- core test */

typedef struct coretest_opts {
    int      test;          /* 1 rw, 2 be, 3 lat, 4 frame */
    int      chan;
    uint32_t addr;          /* 字地址 */
    uint32_t count;
    uint32_t seed;
    uint32_t gap;
    double   timeout;
} coretest_opts_t;

static int parse_coretest(int argc, char **argv, coretest_opts_t *o)
{
    o->chan = 0;
    o->addr = 0;
    o->count = 4096;
    o->seed = 0;
    o->gap = 0;
    o->timeout = 10.0;
    int have_count = 0;
    if (!strcmp(argv[0], "rw"))
        o->test = 1;
    else if (!strcmp(argv[0], "be"))
        o->test = 2;
    else if (!strcmp(argv[0], "lat"))
        o->test = 3;
    else if (!strcmp(argv[0], "frame"))
        o->test = 4;
    else
        return -1;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (i + 1 >= argc)
            return -1;
        const char *v = argv[++i];
        if (!strcmp(a, "--ch")) {
            if (parse_chan(v, &o->chan) != 0)
                return -1;
        } else if (!strcmp(a, "--addr")) {
            if (parse_u32(v, &o->addr) != 0)
                return -1;
        } else if (!strcmp(a, "--count")) {
            if (parse_u32(v, &o->count) != 0)
                return -1;
            have_count = 1;
        } else if (!strcmp(a, "--seed")) {
            if (parse_u32(v, &o->seed) != 0)
                return -1;
        } else if (!strcmp(a, "--gap")) {
            if (parse_u32(v, &o->gap) != 0)
                return -1;
        } else if (!strcmp(a, "--timeout")) {
            char *end = NULL;
            o->timeout = strtod(v, &end);
            if (end == v || *end || !(o->timeout > 0.0))
                return -1;
        } else {
            return -1;
        }
    }
    if (o->test == 4) {
        if (o->chan != 0)
            return -2;      /* 测试 4 固定写 A 路 */
        if (have_count && o->count != reg("coretest.frame_words"))
            return -3;
        o->count = reg("coretest.frame_words");
    }
    if (o->addr >= (1u << 25) || o->count == 0 || o->count > (1u << 25) - o->addr)
        return -1;
    return 0;
}

static double cycles_to_mbps(uint32_t words, uint32_t cycles, uint32_t clk)
{
    if (!words || !cycles || !clk)
        return 0.0;
    double s = (double)cycles / (double)clk;
    return (double)words * 64.0 / s / 1e6;
}

static void print_error_words(void)
{
    uint32_t ew = core_rd("coretest.err_words");
    printf("Errors:   %u word(s), first at word 0x%X (byte 0x%llX), mask index %u\n",
           (unsigned)ew, (unsigned)core_rd("coretest.err_addr"),
           (unsigned long long)((uint64_t)core_rd("coretest.err_addr") * 64u),
           (unsigned)core_rd("coretest.err_info"));
    printf("  ERR_EXP:");
    for (int i = 0; i < 16; i++)
        printf(" %08X", (unsigned)rd(core_off("coretest.err_exp") + 4u * (unsigned)i));
    printf("\n  ERR_GOT:");
    for (int i = 0; i < 16; i++)
        printf(" %08X", (unsigned)rd(core_off("coretest.err_got") + 4u * (unsigned)i));
    printf("\n");
}

static void print_latency(void)
{
    uint32_t words = core_rd("coretest.rd_words");
    uint32_t lo = core_rd("coretest.lat_min"), hi = core_rd("coretest.lat_max");
    uint64_t sum = ((uint64_t)core_rd("coretest.lat_sum_hi") << 32) |
                   core_rd("coretest.lat_sum_lo");
    printf("Latency:  min %u, avg %.2f, max %u cycles over %u words\n", (unsigned)lo,
           words ? (double)sum / (double)words : 0.0, (unsigned)hi, (unsigned)words);
    printf("Histogram:");
    for (int i = 0; i < 64; i++) {
        uint32_t n = rd(core_off("coretest.lat_hist") + 4u * (unsigned)i);
        if (n)
            printf(" %s%d:%u", i == 63 ? ">=" : "", i, (unsigned)n);
    }
    printf("\n");
}

static int cmd_coretest(int argc, char **argv)
{
    if (argc < 1) {
        fprintf(stderr, "usage: sru_host sru coretest rw|be|lat|frame [options]\n");
        return 2;
    }
    coretest_opts_t o;
    int pr = parse_coretest(argc, argv, &o);
    if (pr != 0) {
        if (pr == -2)
            fprintf(stderr, "sru coretest frame: test 4 always writes channel A.\n");
        else if (pr == -3)
            fprintf(stderr, "sru coretest frame: --count must be %u (800x600).\n",
                    (unsigned)reg("coretest.frame_words"));
        else
            fprintf(stderr, "usage: sru_host sru coretest rw|be|lat|frame [--ch a|b] [--addr W] "
                            "[--count N] [--seed S] [--gap G] [--timeout SEC]\n");
        return 2;
    }
    if (require_sru(CAP_DDR4, "sru coretest") != 0 || need_cap(CAP_PR, "sru coretest") != 0)
        return 3;
    if (ddr_calibrated(o.chan, "sru coretest") != 0)
        return 3;

    uint32_t id = core_rd("coretest.id");
    if (id != reg("coretest.id_value")) {
        fprintf(stderr, "sru coretest: core ID reads 0x%08X, expected 0x%08X.\n",
                (unsigned)id, (unsigned)reg("coretest.id_value"));
        return 3;
    }
    if (core_rd("coretest.status") & CORE_ST_BUSY) {
        fprintf(stderr, "sru coretest: core is busy (STATUS 0x%08X).\n",
                (unsigned)core_rd("coretest.status"));
        return 6;
    }

    static const char *names[5] = { "?", "rw", "be", "lat", "frame" };
    printf("Coretest: %s, channel %c, word 0x%X (byte 0x%llX), %u words, seed 0x%08X, gap %u\n",
           names[o.test], o.chan ? 'B' : 'A', (unsigned)o.addr,
           (unsigned long long)((uint64_t)o.addr * 64u), (unsigned)o.count, (unsigned)o.seed,
           (unsigned)o.gap);

    core_wr("coretest.test", (uint32_t)o.test | (o.chan ? 0x10u : 0u));
    core_wr("coretest.addr", o.addr);
    core_wr("coretest.count", o.count);
    core_wr("coretest.seed", o.seed);
    core_wr("coretest.gap", o.gap);
    core_wr("coretest.ctrl", CORE_CTRL_START);

    double t0 = plat_now();
    while (core_rd("coretest.status") & CORE_ST_BUSY) {
        if (plat_now() - t0 > o.timeout) {
            fprintf(stderr, "sru coretest: timeout after %.1f s (STATUS 0x%08X); aborting.\n",
                    o.timeout, (unsigned)core_rd("coretest.status"));
            core_wr("coretest.ctrl", CORE_CTRL_ABORT);
            return 6;
        }
        plat_sleep_ms(1);
    }
    double dt = plat_now() - t0;
    uint32_t status = core_rd("coretest.status");
    uint32_t clk = core_rd("coretest.clk_hz");
    uint32_t wr_words = core_rd("coretest.wr_words"), rd_words = core_rd("coretest.rd_words");
    uint32_t wr_cyc = core_rd("coretest.wr_cycles"), rd_cyc = core_rd("coretest.rd_cycles");
    printf("Status:   0x%08X  busy %u, done %u, error %u, aborted %u, frame length error %u "
           "(%.3f s)\n", (unsigned)status, (unsigned)(status & CORE_ST_BUSY ? 1u : 0u),
           (unsigned)(status & CORE_ST_DONE ? 1u : 0u),
           (unsigned)(status & CORE_ST_ERROR ? 1u : 0u),
           (unsigned)(status & CORE_ST_ABORTED ? 1u : 0u),
           (unsigned)(status & CORE_ST_FRAME ? 1u : 0u), dt);
    printf("Write:    %u words in %u cycles (%.1f MB/s), read %u words in %u cycles "
           "(%.1f MB/s) at %u Hz\n", (unsigned)wr_words, (unsigned)wr_cyc,
           cycles_to_mbps(wr_words, wr_cyc, clk), (unsigned)rd_words, (unsigned)rd_cyc,
           cycles_to_mbps(rd_words, rd_cyc, clk), (unsigned)clk);

    if (status & CORE_ST_ERROR)
        print_error_words();
    if (o.test == 3)
        print_latency();
    if (o.test == 4)
        printf("Frame:    %u words written to channel A at word 0x%X; check with "
               "'sru_host sru frame-check %llu 0x%08X'\n", (unsigned)o.count, (unsigned)o.addr,
               (unsigned long long)((uint64_t)o.addr * 64u), (unsigned)o.seed);

    if (status & CORE_ST_FRAME) {
        fprintf(stderr, "sru coretest: frame length error (STATUS bit 4).\n");
        return 4;
    }
    if (status & CORE_ST_ABORTED) {
        fprintf(stderr, "sru coretest: aborted (STATUS bit 3).\n");
        return 6;
    }
    if (status & CORE_ST_ERROR) {
        fprintf(stderr, "sru coretest: data error (STATUS bit 2).\n");
        return 4;
    }
    if (!(status & CORE_ST_DONE)) {
        fprintf(stderr, "sru coretest: core is idle but STATUS bit 1 (done) is 0.\n");
        return 6;
    }
    return 0;
}

/* -------------------------------------------------------------- core ops */

/* `regnames.txt`：每行“字地址 名字”，由 tools/board_run.py export 写出。 */
static char g_core_name[1024][40];

static void core_names_load(const char *ops_path)
{
    char dir[900], path[1024];
    snprintf(dir, sizeof(dir), "%s", ops_path);
    char *s1 = strrchr(dir, '/');
    char *s2 = strrchr(dir, '\\');
    char *slash = (s1 && s2) ? (s1 > s2 ? s1 : s2) : (s1 ? s1 : s2);
    if (slash)
        slash[1] = '\0';
    else
        dir[0] = '\0';
    snprintf(path, sizeof(path), "%sregnames.txt", dir);
    FILE *f = fopen(path, "r");
    if (!f)
        return;                       /* 名字可选，没有就按字地址打印 */
    int addr;
    char name[40];
    while (fscanf(f, "%i %39s", &addr, name) == 2) {
        if (addr >= 0 && addr < 1024)
            snprintf(g_core_name[addr], sizeof(g_core_name[addr]), "%s", name);
    }
    fclose(f);
}

static const char *core_reg_name(uint32_t word)
{
    return g_core_name[word & 1023u][0] ? g_core_name[word & 1023u] : NULL;
}

/* 轮询 STATUS：busy 落下且 done = 1 才算完成；max_polls = 0 时不限次数，
 * 只受墙钟 timeout_s 限制（与测试平台的 op=2 对应）。 */
static int core_wait_done(uint32_t max_polls, double timeout_s)
{
    double t0 = plat_now();
    uint64_t polls = 0;
    for (;;) {
        uint32_t st = core_rd("core.status");
        if (!(st & RENDER_ST_BUSY) && (st & RENDER_ST_DONE))
            return 0;
        if (max_polls && polls >= max_polls) {
            fprintf(stderr, "sru core-ops: wait poll limit %u reached (STATUS 0x%08X).\n",
                    (unsigned)max_polls, (unsigned)st);
            return -1;
        }
        if (plat_now() - t0 >= timeout_s) {
            fprintf(stderr, "sru core-ops: timeout after %.1f s waiting for DONE "
                            "(STATUS 0x%08X).\n", timeout_s, (unsigned)st);
            return -1;
        }
        polls++;
        plat_sleep_ms(1);
    }
}

static void core_delay_cycles(uint32_t cycles, uint32_t clk)
{
    if (!cycles)
        return;
    if (!clk)
        clk = 150000000u;
    double sec = (double)cycles / (double)clk;
    if (sec >= 0.002) {
        plat_sleep_ms((unsigned)(sec * 1000.0 + 0.5));
        return;
    }
    /* 短延时用忙等，避免 1 ms 的睡眠粒度把时序拉长。 */
    double t0 = plat_now();
    while (plat_now() - t0 < sec) {
    }
}

static int cmd_core_ops(int argc, char **argv)
{
    const char *path = NULL;
    double timeout = 60.0;
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--timeout") && i + 1 < argc) {
            char *end = NULL;
            timeout = strtod(argv[++i], &end);
            if (end == argv[i] || *end || !(timeout > 0.0)) {
                fprintf(stderr, "sru core-ops: bad --timeout value.\n");
                return 2;
            }
        } else if (!path && argv[i][0] != '-') {
            path = argv[i];
        } else {
            fprintf(stderr, "usage: sru_host sru core-ops FILE [--timeout SEC]\n");
            return 2;
        }
    }
    if (!path) {
        fprintf(stderr, "usage: sru_host sru core-ops FILE [--timeout SEC]\n");
        return 2;
    }
    if (require_sru(CAP_DDR4, "sru core-ops") != 0 ||
        need_cap(CAP_PR, "sru core-ops") != 0)
        return 3;
    for (int ch = 0; ch < 2; ch++) {
        if (ddr_calibrated(ch, "sru core-ops") != 0)
            return 3;
    }

    uint32_t want_id = reg("core.id_value");
    uint32_t cs = rd(reg("sru.core_status"));
    if ((cs & 0xFFFFu) != (want_id & 0xFFFFu) || (cs & (1u << 17))) {
        fprintf(stderr, "sru core-ops: core not ready: CORE_STATUS 0x%08X (id 0x%04X, "
                        "expected 0x%04X; reset %u). Run 'sru core-reset off' first.\n",
                (unsigned)cs, (unsigned)(cs & 0xFFFFu), (unsigned)(want_id & 0xFFFFu),
                (unsigned)((cs >> 17) & 1u));
        return 3;
    }
    uint32_t id = core_rd("core.id");
    if (id != want_id) {
        fprintf(stderr, "sru core-ops: core window ID reads 0x%08X, expected 0x%08X.\n",
                (unsigned)id, (unsigned)want_id);
        return 3;
    }
    uint32_t clk = core_rd("core.clk_hz");

    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        return 2;
    }
    core_names_load(path);

    uint32_t sh[1024];
    uint8_t seen[1024];
    uint32_t seq[1024];
    memset(sh, 0, sizeof(sh));
    memset(seen, 0, sizeof(seen));
    unsigned nseq = 0;
    uint64_t ops = 0;
    unsigned reads = 0, mismatches = 0, waits = 0, dumps = 0, prints = 0, delays = 0;
    int rc = 0;

    for (;;) {
        uint32_t rec[OP_RECORD_U32];
        size_t n = fread(rec, sizeof(uint32_t), OP_RECORD_U32, f);
        if (n == 0)
            break;
        if (n != OP_RECORD_U32) {
            fprintf(stderr, "sru core-ops: short record at op %llu (%zu words).\n",
                    (unsigned long long)ops, n);
            rc = 2;
            break;
        }
        ops++;
        if (ops > OP_MAX_RECORDS) {
            fprintf(stderr, "sru core-ops: more than %u records.\n",
                    (unsigned)OP_MAX_RECORDS);
            rc = 2;
            break;
        }
        uint32_t op = rec[0], addr = rec[1], wdata = rec[2];
        uint32_t exp = rec[3], mask = rec[4];
        if (addr >= 1024) {
            fprintf(stderr, "sru core-ops: word address 0x%X is outside 0..1023.\n",
                    (unsigned)addr);
            rc = 2;
            break;
        }
        switch (op) {
        case OP_WRITE:
            core_wr_word(addr, wdata);
            break;
        case OP_READ: {
            reads++;
            uint32_t got = core_rd_word(addr);
            sh[addr] = got;
            if (mask == 0) {
                if (!seen[addr]) {
                    seen[addr] = 1;
                    seq[nseq++] = addr;
                }
            } else if ((got & mask) != (exp & mask)) {
                mismatches++;
                if (mismatches <= 64) {
                    const char *name = core_reg_name(addr);
                    if (name)
                        printf("CORE_MISMATCH addr=0x%03X name=%s got=0x%08X "
                               "exp=0x%08X mask=0x%08X\n", (unsigned)addr, name,
                               (unsigned)got, (unsigned)exp, (unsigned)mask);
                    else
                        printf("CORE_MISMATCH addr=0x%03X got=0x%08X exp=0x%08X "
                               "mask=0x%08X\n", (unsigned)addr, (unsigned)got,
                               (unsigned)exp, (unsigned)mask);
                }
            }
            break;
        }
        case OP_WAIT:
            waits++;
            if (core_wait_done(wdata, timeout) != 0) {
                rc = 6;
                goto done;
            }
            break;
        case OP_DELAY:
            delays++;
            core_delay_cycles(wdata, clk);
            break;
        case OP_DUMP:
            /* 帧缓冲由主机用 `sru ddr-read` 读回，这里什么都不做。 */
            dumps++;
            break;
        case OP_PRINT:
            printf("CORE_STAT");
            for (unsigned i = 0; i < nseq; i++) {
                uint32_t a = seq[i];
                const char *name = core_reg_name(a);
                if (name)
                    printf(" %s=%u", name, (unsigned)sh[a]);
                else
                    printf(" 0x%03X=%u", (unsigned)a, (unsigned)sh[a]);
            }
            printf(" frame=%u\n", prints);
            prints++;
            break;
        default:
            fprintf(stderr, "sru core-ops: unknown op %u at record %llu.\n",
                    (unsigned)op, (unsigned long long)(ops - 1));
            rc = 2;
            break;
        }
        if (rc != 0)
            break;
    }
done:
    fclose(f);
    if (rc == 0 && ops == 0) {
        fprintf(stderr, "sru core-ops: %s is empty.\n", path);
        rc = 2;
    }
    if (rc != 0)
        return rc;

    printf("CORE_OPS ops=%llu reads=%u mismatches=%u waits=%u delays=%u dumps=%u\n",
           (unsigned long long)ops, reads, mismatches, waits, delays, dumps);
    if (mismatches) {
        if (mismatches > 64)
            fprintf(stderr, "sru core-ops: %u mismatches (first 64 printed).\n", mismatches);
        else
            fprintf(stderr, "sru core-ops: %u register read(s) differ.\n", mismatches);
        return 4;
    }
    return 0;
}

/* ------------------------------------------------------------ frame check */

static uint8_t *expected_frame(uint32_t w, uint32_t h, uint32_t seed)
{
    size_t n = (size_t)w * h * 4;
    uint8_t *p = malloc(n);
    if (!p)
        return NULL;
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            uint8_t r = (uint8_t)((x & 0xFFu) ^ (seed & 0xFFu));
            uint8_t g = (uint8_t)((y & 0xFFu) ^ ((seed >> 8) & 0xFFu));
            uint8_t b = (uint8_t)((((x >> 8) & 3u) << 6) | (((y >> 8) & 3u) << 4) |
                                   ((((x >> 4) ^ (y >> 4)) & 1u) ? 0x0Fu : 0u));
            size_t o = ((size_t)y * w + x) * 4u;
            /* 与 sru/core/framebuf.py::pack_frame 相同：B, G, R, 0。 */
            p[o + 0] = b;
            p[o + 1] = g;
            p[o + 2] = r;
            p[o + 3] = 0;
        }
    }
    return p;
}

static int cmd_frame_check(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: sru_host sru frame-check BYTE_ADDR SEED [--save FILE]\n");
        return 2;
    }
    uint64_t addr;
    uint32_t seed;
    const char *save = NULL;
    if (parse_u64(argv[0], &addr) != 0 || parse_u32(argv[1], &seed) != 0) {
        fprintf(stderr, "sru frame-check: bad byte address or seed.\n");
        return 2;
    }
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--save") && i + 1 < argc)
            save = argv[++i];
        else {
            fprintf(stderr, "usage: sru_host sru frame-check BYTE_ADDR SEED [--save FILE]\n");
            return 2;
        }
    }
    if (require_sru(CAP_DDR4, "sru frame-check") != 0 ||
        need_cap(CAP_DMA, "sru frame-check") != 0)
        return 3;
    if (ddr_calibrated(0, "sru frame-check") != 0)
        return 3;

    uint32_t w = reg("coretest.frame_width"), h = reg("coretest.frame_height");
    uint64_t bytes = reg("coretest.frame_bytes");
    if (bytes != (uint64_t)w * h * 4u || bytes != (uint64_t)reg("coretest.frame_words") * 64u) {
        fprintf(stderr, "sru frame-check: profile frame geometry is inconsistent.\n");
        return 2;
    }
    if (addr % 64 || addr >= reg("sru.ddr_chan_bytes") ||
        bytes > reg("sru.ddr_chan_bytes") - addr) {
        fprintf(stderr, "sru frame-check: byte address 0x%llX is not a 64-byte aligned "
                        "in-range address.\n", (unsigned long long)addr);
        return 2;
    }
    if (pool_open("sru frame-check") != 0)
        return 1;
    if (bytes > pool_max_xfer()) {
        fprintf(stderr, "sru frame-check: frame is larger than the host pool window.\n");
        dma_pool_done();
        return 2;
    }

    printf("Frame:     800x600 at byte 0x%llX, seed 0x%08X, %llu bytes\n",
           (unsigned long long)addr, (unsigned)seed, (unsigned long long)bytes);
    if (xfer_block(0, addr, (uint32_t)bytes, DMA_DIR_D2H, "sru frame-check") != 0) {
        dma_pool_done();
        return 6;
    }

    uint8_t *exp = expected_frame(w, h, seed);
    if (!exp) {
        fprintf(stderr, "sru frame-check: out of memory\n");
        dma_pool_done();
        return 2;
    }
    if (save) {
        FILE *f = fopen(save, "wb");
        if (!f) {
            perror(save);
            free(exp);
            dma_pool_done();
            return 2;
        }
        if (pool_write_file(f, 1, bytes) != 0) {
            fprintf(stderr, "%s: write error\n", save);
            fclose(f);
            free(exp);
            dma_pool_done();
            return 2;
        }
        fclose(f);
        printf("Saved:     %s (%llu bytes)\n", save, (unsigned long long)bytes);
    }

    uint32_t cb = dma_pool_chunk_bytes();
    uint64_t first = ~0ull;
    uint8_t first_exp = 0, first_got = 0;
    for (uint64_t o = 0; o < bytes; o++) {
        uint8_t got = *(dma_pool_va(1 + (unsigned)(o / cb)) + (size_t)(o % cb));
        if (got != exp[o]) {
            first = o;
            first_exp = exp[o];
            first_got = got;
            break;
        }
    }
    free(exp);
    dma_pool_done();
    if (first == ~0ull) {
        printf("Frame:     MATCH (%llu bytes identical to pack_frame)\n",
               (unsigned long long)bytes);
        return 0;
    }
    printf("Frame:     FIRST DIFFERENCE at byte 0x%llX (0x%llX + 0x%llX): "
           "expected 0x%02X, read 0x%02X\n", (unsigned long long)(addr + first),
           (unsigned long long)addr, (unsigned long long)first, (unsigned)first_exp,
           (unsigned)first_got);
    return 4;
}

/* ---------------------------------------------------------------- dispatch */

static void sru_usage(void)
{
    printf("sru status                              DDR / core / DMA status and temperature\n"
           "sru core-reset on|off                   hold or release the core reset\n"
           "sru ddr-write a|b BYTE_ADDR FILE         write a file over DMA (pad to 64 bytes)\n"
           "sru ddr-read  a|b BYTE_ADDR LENGTH FILE  read over DMA into a file\n"
           "sru ddr-fill  a|b BYTE_ADDR LENGTH VALUE32   write a constant over DMA\n"
           "sru ddr-verify a|b BYTE_ADDR FILE        read back and compare with a file\n"
           "sru coretest rw|be|lat|frame [options]  run the test core\n"
           "  --ch a|b       channel (default a; frame is always a)\n"
           "  --addr W       first word address in the channel (default 0)\n"
           "  --count N      words (default 4096; frame fixed at 30000)\n"
           "  --seed S       pattern seed (default 0)\n"
           "  --gap G        read gap in cycles, test lat only (0 = continuous)\n"
           "  --timeout SEC  poll timeout (default 10)\n"
           "sru core-ops FILE [--timeout SEC]       replay a render-core op sequence\n"
           "sru frame-check BYTE_ADDR SEED [--save FILE]   compare a 800x600 frame\n");
}

int cmd_sru(int argc, char **argv)
{
    if (argc < 1 || !strcmp(argv[0], "help")) {
        sru_usage();
        return argc < 1 ? 2 : 0;
    }
    const char *sub = argv[0];
    if (!strcmp(sub, "status"))
        return cmd_status();
    if (!strcmp(sub, "core-reset"))
        return cmd_core_reset(argc - 1, argv + 1);
    if (!strcmp(sub, "ddr-write"))
        return cmd_ddr_write(argc - 1, argv + 1);
    if (!strcmp(sub, "ddr-read"))
        return cmd_ddr_read(argc - 1, argv + 1);
    if (!strcmp(sub, "ddr-fill"))
        return cmd_ddr_fill(argc - 1, argv + 1);
    if (!strcmp(sub, "ddr-verify"))
        return cmd_ddr_verify(argc - 1, argv + 1);
    if (!strcmp(sub, "coretest"))
        return cmd_coretest(argc - 1, argv + 1);
    if (!strcmp(sub, "core-ops"))
        return cmd_core_ops(argc - 1, argv + 1);
    if (!strcmp(sub, "frame-check"))
        return cmd_frame_check(argc - 1, argv + 1);
    sru_usage();
    return 2;
}
