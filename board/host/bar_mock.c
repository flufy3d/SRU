/*
 * bar_mock.c — 离线模拟的 SRU 外壳（不访问板卡、不装驱动）
 *
 * 用途：在没有板卡的机器上测试 board/host/ 的命令与配置。它实现
 * bar_access.h 的整套接口，行为按 docs/board.md 第 3 节的寄存器表：
 *
 *   - BAR0 64 KB：外壳寄存器、coretest 核心窗口、PR 控制器、主机内存块表；
 *   - 两路“模拟 DDR”：稀疏、按 64 字节字存放在 bar_mock.c 自己维护的哈希表里；
 *   - DMA 的 H2D / D2H 直接在主机内存块与模拟 DDR 之间拷贝；
 *   - coretest 的四个测试给出确定性结果；test 4 真的把 800×600 图案写进
 *     模拟 DDR 的 A 路，供 sru frame-check 读回；
 *   - 模拟 DDR 落到一个文件（$SRU_MOCK_DDR，默认 tmp/sru_mock_ddr.bin），
 *     这样 ddr-write 与 ddr-read 分属两个进程时数据还在。
 *
 * 环境变量：
 *   SRU_MOCK_DDR=path        模拟 DDR 的落盘文件（默认为 tmp/sru_mock_ddr.bin）
 *   SRU_MOCK_CORE=render     核心窗口模拟 2 路渲染核心 sru_core（缺省是测试核心
 *                            sru_core_test）；设了 SRU_MOCK_CORE_FRAME 也自动切换
 *   SRU_MOCK_CORE_FRAME=path 渲染核心启动时把该文件（1 920 000 字节）当作画好的帧
 *                            写进模拟 A 路 DDR 的 FB_BASE 处（字地址取自寄存器 0x1054）
 *   SRU_MOCK_INJECT=coretest-error   让下一次 coretest 报 1 个数据错误
 *   SRU_MOCK_INJECT=coretest-hang    让 coretest 一直忙（测超时与中止）
 *   SRU_MOCK_INJECT=core-hang        让渲染核心一直忙（测 core-ops 的超时）
 *   SRU_MOCK_INJECT=d2h-corrupt      让 D2H 读回的第一个字节取反（测校验失败）
 *
 * 编译：build.ps1 -Mock 或 make MOCK=1。
 */
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#define _POSIX_C_SOURCE 200809L
#include <time.h>
#include <unistd.h>
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "bar_access.h"

#define MOCK_BAR_BYTES    0x10000u
#define MOCK_CHUNK_BYTES  (4u * 1024u * 1024u)
#define MOCK_MAX_CHUNKS   64u
#define MOCK_DDR_WORD     64u
#define MOCK_DDR_WORDS    (1u << 25)     /* 每路 2 GiB / 64 B */

#define MOCK_SHELL_ID     0x53525501u
#define MOCK_CAPS         0x00000015u
#define MOCK_VERSION      0x53520001u
#define MOCK_CLK_HZ       250000000u
#define MOCK_CORE_CLK_HZ  150000000u
#define MOCK_TEMP_WORD    0x100001CAu    /* conv=1, code=458 -> 45.0 degC */

struct bar {
    int unused;
};

/* ------------------------------------------------------------ registers */

static uint32_t g_reg[MOCK_BAR_BYTES / 4];
static int      g_core_reset;
static uint32_t g_counter;
static uint64_t g_time;
static uint32_t g_time_hi;
static uint32_t g_dma_status;

static uint32_t g_core_wr_cycles, g_core_rd_cycles;
static uint32_t g_core_wr_words, g_core_rd_words;
static uint32_t g_core_status;
static uint32_t g_core_lat_min, g_core_lat_max;
static uint64_t g_core_lat_sum;
static int      g_pr_busy;

/* --------------------------------------------------------- DDR storage */

typedef struct ddr_ent {
    uint32_t key;
    uint8_t  used;
    uint8_t  data[MOCK_DDR_WORD];
} ddr_ent_t;

static ddr_ent_t *g_ddr;
static size_t     g_ddr_cap, g_ddr_used;

static size_t ddr_hash(uint32_t key)
{
    return (size_t)((key * 2654435761u) >> 8) & (g_ddr_cap - 1);
}

static void ddr_grow(void)
{
    size_t ncap = g_ddr_cap ? g_ddr_cap * 2 : 4096;
    ddr_ent_t *n = calloc(ncap, sizeof(*n));
    if (!n)
        return;
    ddr_ent_t *old = g_ddr;
    size_t ocap = g_ddr_cap;
    g_ddr = n;
    g_ddr_cap = ncap;
    g_ddr_used = 0;
    for (size_t i = 0; i < ocap; i++) {
        if (!old[i].used)
            continue;
        size_t h = ddr_hash(old[i].key);
        while (g_ddr[h].used)
            h = (h + 1) & (g_ddr_cap - 1);
        g_ddr[h] = old[i];
        g_ddr_used++;
    }
    free(old);
}

static uint8_t *ddr_word(int chan, uint64_t byte_addr, int create)
{
    uint64_t idx = byte_addr / MOCK_DDR_WORD;
    if (idx >= MOCK_DDR_WORDS)
        return NULL;
    uint32_t key = ((uint32_t)chan << 25) | (uint32_t)idx;
    if (!g_ddr_cap)
        ddr_grow();
    if (!g_ddr_cap)
        return NULL;
    if ((g_ddr_used + 1) * 10 >= g_ddr_cap * 7)
        ddr_grow();
    if (g_ddr_used + 1 >= g_ddr_cap)
        return NULL;
    size_t h = ddr_hash(key);
    while (g_ddr[h].used) {
        if (g_ddr[h].key == key)
            return g_ddr[h].data;
        h = (h + 1) & (g_ddr_cap - 1);
    }
    if (!create)
        return NULL;
    g_ddr[h].used = 1;
    g_ddr[h].key = key;
    memset(g_ddr[h].data, 0, sizeof(g_ddr[h].data));
    g_ddr_used++;
    return g_ddr[h].data;
}

static void ddr_write_bytes(int chan, uint64_t addr, const uint8_t *src, size_t len)
{
    size_t o = 0;
    while (o < len) {
        uint64_t a = addr + o;
        size_t in = (size_t)(a % MOCK_DDR_WORD);
        size_t n = len - o < MOCK_DDR_WORD - in ? len - o : MOCK_DDR_WORD - in;
        uint8_t *w = ddr_word(chan, a, 1);
        if (!w)
            return;
        memcpy(w + in, src + o, n);
        o += n;
    }
}

static void ddr_read_bytes(int chan, uint64_t addr, uint8_t *dst, size_t len)
{
    size_t o = 0;
    while (o < len) {
        uint64_t a = addr + o;
        size_t in = (size_t)(a % MOCK_DDR_WORD);
        size_t n = len - o < MOCK_DDR_WORD - in ? len - o : MOCK_DDR_WORD - in;
        const uint8_t *w = ddr_word(chan, a, 0);
        if (w)
            memcpy(dst + o, w + in, n);
        else
            memset(dst + o, 0, n);
        o += n;
    }
}

static const char *mock_ddr_path(void)
{
    const char *p = getenv("SRU_MOCK_DDR");
    return p && *p ? p : "tmp/sru_mock_ddr.bin";
}

static void ddr_load(void)
{
    const char *path = mock_ddr_path();
    FILE *f = fopen(path, "rb");
    if (!f)
        return;
    char magic[8];
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "SRUDDR1\n", 8) != 0) {
        fclose(f);
        return;
    }
    for (;;) {
        uint32_t key;
        uint8_t data[MOCK_DDR_WORD];
        if (fread(&key, sizeof(key), 1, f) != 1)
            break;
        if (fread(data, 1, sizeof(data), f) != sizeof(data))
            break;
        int chan = (key >> 25) & 1;
        uint64_t idx = key & (MOCK_DDR_WORDS - 1);
        uint8_t *w = ddr_word(chan, idx * MOCK_DDR_WORD, 1);
        if (w)
            memcpy(w, data, sizeof(data));
    }
    fclose(f);
}

static int ddr_saved;
static void ddr_save(void)
{
    if (ddr_saved)
        return;
    ddr_saved = 1;
    const char *path = mock_ddr_path();
    size_t n = strlen(path);
    char *tmp = malloc(n + 5);
    if (!tmp)
        return;
    snprintf(tmp, n + 5, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) {
        free(tmp);
        return;
    }
    fwrite("SRUDDR1\n", 1, 8, f);
    for (size_t i = 0; i < g_ddr_cap; i++) {
        if (!g_ddr[i].used)
            continue;
        fwrite(&g_ddr[i].key, sizeof(g_ddr[i].key), 1, f);
        fwrite(g_ddr[i].data, 1, MOCK_DDR_WORD, f);
    }
    fclose(f);
    remove(path);
    if (rename(tmp, path) != 0)
        remove(tmp);
    free(tmp);
}

/* ---------------------------------------------------- host buffer pool */

typedef struct mock_chunk {
    uint8_t *va;
    uint64_t bus;
} mock_chunk_t;

static mock_chunk_t g_pool[MOCK_MAX_CHUNKS];
static unsigned     g_npool;

static uint64_t g_bus_base = 0x0000000200000000ull;

static uint8_t *host_ptr(uint64_t bus, size_t len)
{
    for (unsigned i = 0; i < g_npool; i++) {
        if (bus >= g_pool[i].bus && bus + len <= g_pool[i].bus + MOCK_CHUNK_BYTES)
            return g_pool[i].va + (bus - g_pool[i].bus);
    }
    return NULL;
}

static uint64_t chunk_bus(unsigned i)
{
    uint32_t lo = g_reg[(0x800u + 8u * i) / 4];
    uint32_t hi = g_reg[(0x800u + 8u * i + 4u) / 4];
    return ((uint64_t)hi << 32) | lo;
}

/*
 * 模拟外壳的块数（默认 64）。测试可以把它设小（例如 3），用较小的文件
 * 走到 cap_sru.c 的「一次传输装不下，分多次」路径。
 */
static unsigned mock_chunks(void)
{
    const char *s = getenv("SRU_MOCK_CHUNKS");
    if (!s || !*s)
        return MOCK_MAX_CHUNKS;
    char *end = NULL;
    unsigned long v = strtoul(s, &end, 0);
    if (end == s || *end || v < 2 || v > MOCK_MAX_CHUNKS)
        return MOCK_MAX_CHUNKS;
    return (unsigned)v;
}

/* ---------------------------------------------------------- pattern */

static uint32_t pat_dw(uint32_t idx, uint32_t seed)
{
    /* dma_pkg::pat_dw / cap_dma.c：同一个 xorshift32。 */
    uint32_t x = idx ^ seed;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

/* ------------------------------------------------------------- DMA */

static void checker_clear(void)
{
    for (uint32_t o = 0; o < 0x20; o += 4)
        g_reg[(0x200u + o) / 4] = 0;
}

static void dma_run(int dir)
{
    uint32_t base = dir ? 0x180u : 0x100u;
    uint64_t fpga = g_reg[base / 4] | ((uint64_t)g_reg[base / 4 + 1] << 32);
    uint32_t len = g_reg[(base + 0x08) / 4];
    uint32_t chunk0 = g_reg[(base + 0x0C) / 4];
    uint32_t shift = g_reg[(base + 0x10) / 4];
    uint32_t loops = g_reg[(base + 0x14) / 4];
    uint32_t seq = g_reg[(base + 0x1C) / 4];
    uint64_t stat = g_reg[(base + 0x20) / 4] | ((uint64_t)g_reg[(base + 0x24) / 4] << 32);
    uint32_t desc_err = 0;
    uint64_t beats = 0;
    int first_kind = -1;
    int corrupt = 0;
    const char *inj = getenv("SRU_MOCK_INJECT");
    if (inj && !strcmp(inj, "d2h-corrupt") && dir == 1)
        corrupt = 1;
    if (!loops)
        loops = 1;
    if (len == 0 || len % 32 || len > 0xFFFFFFE0u) {
        desc_err = 1;
        len = 0;
    }
    if (shift < 8 || shift > 19)
        shift = 19;
    if (dir == 0)
        checker_clear();

    uint64_t t0 = ++g_time * 4 + 1000;
    for (uint32_t lp = 0; lp < loops && len; lp++) {
        for (uint32_t off = 0; off < len; off += 32) {
            uint64_t fa = fpga + off;
            int kind = (int)((fa >> 31) & 3);   /* bit32: pattern, bit31: B */
            if (first_kind < 0)
                first_kind = kind;
            else if (kind != first_kind && !(g_reg[0x318 / 4] & 1u)) {
                g_reg[0x318 / 4] |= 1u;         /* DMA_ERR：突发跨了路的边界（粘滞） */
            }
            unsigned ci = (unsigned)((chunk0 + off / MOCK_CHUNK_BYTES) % MOCK_MAX_CHUNKS);
            uint64_t bus = chunk_bus(ci) + off % MOCK_CHUNK_BYTES;
            uint8_t *hp = host_ptr(bus, 32);
            uint8_t tmp[32];
            if (!hp) {
                desc_err++;
                continue;
            }
            if (fa & (1ull << 32)) {
                /* 图案窗口：H2D 检查、D2H 生成 */
                if (dir == 0) {
                    const uint32_t *d = (const uint32_t *)hp;
                    for (int k = 0; k < 8; k++) {
                        uint32_t a32 = (uint32_t)(fa + 4u * (uint32_t)k);
                        uint32_t exp = pat_dw((uint32_t)((fa + 4u * (uint32_t)k) >> 2),
                                              g_reg[0x088 / 4]);
                        if (d[k] != exp) {
                            uint32_t n = g_reg[0x200 / 4];
                            if (n == 0) {
                                g_reg[0x204 / 4] = a32;
                                g_reg[0x20C / 4] = exp;
                                g_reg[0x210 / 4] = d[k];
                            }
                            g_reg[0x200 / 4] = n + 1;
                        }
                    }
                } else {
                    uint32_t *d = (uint32_t *)hp;
                    for (int k = 0; k < 8; k++) {
                        d[k] = pat_dw((uint32_t)((fa + 4u * (uint32_t)k) >> 2),
                                      g_reg[0x088 / 4]);
                    }
                }
            } else {
                int chan = (int)((fa >> 31) & 1);
                uint64_t byte = fa & 0x7FFFFFFFull;
                if (dir == 0) {
                    ddr_write_bytes(chan, byte, hp, 32);
                    g_reg[0x310 / 4] += 1;      /* 一个 64 字节 DDR 字（近似） */
                } else {
                    ddr_read_bytes(chan, byte, tmp, 32);
                    if (corrupt) {
                        tmp[0] ^= 0xFF;
                        corrupt = 0;
                    }
                    memcpy(hp, tmp, 32);
                    g_reg[0x314 / 4] += 1;
                }
            }
            beats++;
        }
    }
    if (dir == 0) {
        g_reg[(0x200 + 0x14) / 4] = (uint32_t)beats;
        g_reg[(0x200 + 0x18) / 4] = 0;
    }
    uint64_t cycles = beats * 3 + 100;
    uint32_t nb = base / 4;
    g_reg[nb + 0x50 / 4] = (uint32_t)t0;
    g_reg[nb + 0x54 / 4] = (uint32_t)(t0 >> 32);
    g_reg[nb + 0x58 / 4] = (uint32_t)(t0 + cycles);
    g_reg[nb + 0x5C / 4] = (uint32_t)((t0 + cycles) >> 32);
    g_reg[nb + 0x60 / 4] = (uint32_t)t0;
    g_reg[nb + 0x64 / 4] = (uint32_t)(t0 >> 32);
    g_reg[nb + 0x68 / 4] = (uint32_t)(t0 + cycles);
    g_reg[nb + 0x6C / 4] = (uint32_t)((t0 + cycles) >> 32);
    g_reg[nb + 0x70 / 4] = (uint32_t)beats;
    g_reg[nb + 0x74 / 4] = 0;
    g_reg[nb + 0x78 / 4] = (uint32_t)cycles;
    g_reg[nb + 0x7C / 4] = (uint32_t)(cycles >> 32);
    uint32_t ndesc = len ? (len + (1u << shift) - 1u) / (1u << shift) : 0;
    g_reg[nb + 0x40 / 4] = ndesc * loops;
    g_reg[nb + 0x44 / 4] = desc_err ? 0 : ndesc * loops;
    g_reg[nb + 0x48 / 4] = desc_err;
    g_reg[nb + 0x4C / 4] = 2;               /* [1] done */
    g_time += cycles;

    if (stat) {
        uint32_t *p = (uint32_t *)host_ptr(stat, 16);
        if (p) {
            p[1] = (uint32_t)cycles;
            p[2] = (uint32_t)(cycles >> 32);
            p[3] = ((desc_err ? 1u : 0u) << 16) | (ndesc * loops & 0xFFFFu);
            p[0] = seq;
        }
    }
    g_dma_status &= ~(dir ? 2u : 1u);
    g_dma_status |= dir ? 8u : 4u;
}

static void dma_ctrl(uint32_t v)
{
    if (v & 0x10u) {
        g_dma_status = (g_dma_status & ~3u) | 0x30u;
        return;
    }
    if (v & 0x100u)
        checker_clear();
    if (v & 1u) {
        g_dma_status = (g_dma_status & ~(1u | 4u | 0x10u)) | 1u;
        dma_run(0);
    }
    if (v & 2u) {
        g_dma_status = (g_dma_status & ~(2u | 8u | 0x20u)) | 2u;
        dma_run(1);
    }
}

/* --------------------------------------------------------- core test */

static void core_set_error(uint32_t addr, uint32_t seed, uint32_t info)
{
    g_core_status |= 0x04u;
    g_reg[(0x1000 + 0x020) / 4] = 1;
    g_reg[(0x1000 + 0x024) / 4] = addr;
    g_reg[(0x1000 + 0x028) / 4] = info;
    for (int k = 0; k < 16; k++) {
        uint32_t exp = pat_dw(addr * 16u + (uint32_t)k, seed);
        g_reg[(0x1000 + 0x080) / 4 + (uint32_t)k] = exp;
        g_reg[(0x1000 + 0x0C0) / 4 + (uint32_t)k] = exp ^ (k == 0 ? 1u : 0u);
    }
}

static void core_run_test(void)
{
    uint32_t test = g_reg[(0x1000 + 0x008) / 4] & 7u;
    int chan = (int)((g_reg[(0x1000 + 0x008) / 4] >> 4) & 1u);
    uint32_t addr = g_reg[(0x1000 + 0x010) / 4];
    uint32_t count = g_reg[(0x1000 + 0x014) / 4];
    uint32_t seed = g_reg[(0x1000 + 0x018) / 4];
    uint32_t gap = g_reg[(0x1000 + 0x01C) / 4];
    const char *inj = getenv("SRU_MOCK_INJECT");
    int inject = inj && !strcmp(inj, "coretest-error");
    int hang = inj && !strcmp(inj, "coretest-hang");

    g_core_status = 0;
    g_core_lat_min = 0xFFFFFFFFu;
    g_core_lat_max = 0;
    g_core_lat_sum = 0;
    g_core_wr_cycles = g_core_rd_cycles = 0;
    g_core_wr_words = g_core_rd_words = 0;
    for (int i = 0; i < 64; i++)
        g_reg[(0x1000 + 0x100) / 4 + (uint32_t)i] = 0;
    for (int i = 0; i < 16; i++) {
        g_reg[(0x1000 + 0x080) / 4 + (uint32_t)i] = 0;
        g_reg[(0x1000 + 0x0C0) / 4 + (uint32_t)i] = 0;
    }
    g_reg[(0x1000 + 0x020) / 4] = 0;
    g_reg[(0x1000 + 0x024) / 4] = 0;
    g_reg[(0x1000 + 0x028) / 4] = 0;

    if (test < 1 || test > 4 || count == 0 || addr >= MOCK_DDR_WORDS ||
        count > MOCK_DDR_WORDS - addr || (test == 4 && (chan != 0 || count != 30000u))) {
        g_core_status = 0x10u;              /* 帧长度错误 / 参数无效 */
        return;
    }
    if (hang) {
        g_core_status = 0x01u;
        return;
    }

    if (test == 4) {
        uint8_t word[MOCK_DDR_WORD];
        for (uint32_t w = 0; w < count; w++) {
            for (uint32_t k = 0; k < 16; k++) {
                uint32_t pix = w * 16u + k;
                uint32_t x = pix % 800u, y = pix / 800u;
                uint8_t r = (uint8_t)((x & 0xFFu) ^ (seed & 0xFFu));
                uint8_t g = (uint8_t)((y & 0xFFu) ^ ((seed >> 8) & 0xFFu));
                uint8_t b = (uint8_t)((((x >> 8) & 3u) << 6) | (((y >> 8) & 3u) << 4) |
                                       ((((x >> 4) ^ (y >> 4)) & 1u) ? 0x0Fu : 0u));
                word[4 * k + 0] = b;
                word[4 * k + 1] = g;
                word[4 * k + 2] = r;
                word[4 * k + 3] = 0;
            }
            ddr_write_bytes(0, ((uint64_t)addr + w) * MOCK_DDR_WORD, word, MOCK_DDR_WORD);
        }
        g_core_wr_words = count;
        g_core_wr_cycles = count * 2u + 64u;
        g_core_status = 0x02u;
        return;
    }

    if (test == 3) {
        for (uint32_t i = 0; i < count; i++) {
            uint8_t tmp[MOCK_DDR_WORD];
            ddr_read_bytes(chan, ((uint64_t)addr + i) * MOCK_DDR_WORD, tmp, sizeof(tmp));
            uint32_t lat = gap ? gap + 2u + (i % 3u) : 5u + (i % 9u);
            uint32_t h = lat < 63u ? lat : 63u;
            g_reg[(0x1000 + 0x100) / 4 + h]++;
            if (lat < g_core_lat_min)
                g_core_lat_min = lat;
            if (lat > g_core_lat_max)
                g_core_lat_max = lat;
            g_core_lat_sum += lat;
        }
        g_core_rd_words = count;
        g_core_rd_cycles = gap ? count * gap + 64u : count * 3u + 64u;
        g_reg[(0x1000 + 0x03C) / 4] = g_core_lat_min;
        g_reg[(0x1000 + 0x040) / 4] = g_core_lat_max;
        g_reg[(0x1000 + 0x044) / 4] = (uint32_t)g_core_lat_sum;
        g_reg[(0x1000 + 0x048) / 4] = (uint32_t)(g_core_lat_sum >> 32);
        g_core_status = 0x02u;
        return;
    }

    /* 测试 1 / 2：写 + 读回比对 */
    static const uint64_t masks[12] = {
        0xFFFFFFFFFFFFFFFFull, 0x00000000FFFFFFFFull, 0xFFFFFFFF00000000ull,
        0x5555555555555555ull, 0xAAAAAAAAAAAAAAAAull, 0x00000000000000FFull,
        0x000000000000FF00ull, 0x0000FFFF00000000ull, 0x00FF00FF00FF00FFull,
        0xFF00FF00FF00FF00ull, 0x0F0F0F0F0F0F0F0Full, 0xF0F0F0F0F0F0F0F0ull };
    uint8_t exp[MOCK_DDR_WORD], got[MOCK_DDR_WORD];
    for (uint32_t i = 0; i < count; i++) {
        for (int k = 0; k < 16; k++) {
            uint32_t dw = pat_dw((addr + i) * 16u + (uint32_t)k, seed);
            memcpy(exp + 4 * k, &dw, 4);
        }
        if (test == 1) {
            ddr_write_bytes(chan, ((uint64_t)addr + i) * MOCK_DDR_WORD, exp, sizeof(exp));
        } else {
            uint64_t mask = masks[i % 12u];
            uint8_t *w = ddr_word(chan, ((uint64_t)addr + i) * MOCK_DDR_WORD, 1);
            if (w) {
                for (unsigned j = 0; j < MOCK_DDR_WORD; j++)
                    if ((mask >> (j % 64)) & 1u)
                        w[j] = exp[j];
            }
        }
        ddr_read_bytes(chan, ((uint64_t)addr + i) * MOCK_DDR_WORD, got, sizeof(got));
        for (unsigned j = 0; j < MOCK_DDR_WORD; j++) {
            uint64_t mask = test == 1 ? ~0ull : masks[i % 12u];
            if (!((mask >> (j % 64)) & 1u))
                continue;
            if (got[j] != exp[j] && !(g_core_status & 0x04u)) {
                core_set_error(addr + i, seed, test == 2 ? i % 12u : 0);
                break;
            }
        }
    }
    g_core_wr_words = count;
    g_core_rd_words = count;
    g_core_wr_cycles = count * 4u + 64u;
    g_core_rd_cycles = count * 5u + 64u;
    if (inject)
        core_set_error(addr, seed, test == 2 ? 3u : 0u);
    g_core_status |= 0x02u;
}

/* ------------------------------------------------- render core (sru_core) */

/*
 * 核心窗口的第二种模型：`SRU_MOCK_CORE=render`（或给了 SRU_MOCK_CORE_FRAME）
 * 时按 `sru/board/coreregs.py` 的渲染核心寄存器表响应。写入的 RW 寄存器原样保存，
 * 只读寄存器给出固定值：LANES = 2，统计值是一帧茶壶的近似数字（不是实测）。
 * 写 CTRL[0] 启动后，第 4 次读 STATUS 置 done；`SRU_MOCK_INJECT=core-hang` 时
 * 永远忙。启动时若给了帧文件，把它抄进模拟 A 路 DDR 的 FB_BASE 字地址处。
 */
static uint32_t g_render_status;
static uint32_t g_render_polls;
static int      g_render_started;
static int      g_render_hang;

static int mock_core_render(void)
{
    const char *m = getenv("SRU_MOCK_CORE");
    if (m && *m)
        return !strcmp(m, "render");
    const char *f = getenv("SRU_MOCK_CORE_FRAME");
    return f && *f;
}

static void render_core_load_frame(void)
{
    const char *path = getenv("SRU_MOCK_CORE_FRAME");
    if (!path || !*path)
        return;
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "bar_mock: cannot open SRU_MOCK_CORE_FRAME %s\n", path);
        return;
    }
    uint32_t fb = g_reg[(0x1000u + 0x054u) / 4] & 0x01FFFFFFu;
    uint8_t word[MOCK_DDR_WORD];
    uint32_t i = 0;
    while (i < 30000u && fread(word, 1, sizeof(word), f) == sizeof(word)) {
        ddr_write_bytes(0, ((uint64_t)fb + i) * MOCK_DDR_WORD, word, sizeof(word));
        i++;
    }
    if (i != 30000u)
        fprintf(stderr, "bar_mock: %s has %u frame words, expected 30000\n", path, i);
    fclose(f);
}

static void render_core_start(void)
{
    g_render_status = 0x01u;              /* busy */
    g_render_polls = 0;
    g_render_started = 1;
    const char *inj = getenv("SRU_MOCK_INJECT");
    g_render_hang = inj && !strcmp(inj, "core-hang");
    render_core_load_frame();
}

static uint32_t render_core_status(void)
{
    if (g_render_started && (g_render_status & 0x01u) && !g_render_hang) {
        g_render_polls++;
        if (g_render_polls >= 4u)
            g_render_status = 0x02u;      /* done */
    }
    return g_render_status;
}

static uint32_t render_core_read(uint32_t off)
{
    switch (off) {
    case 0x000: return 0x00015301u;
    case 0x004: return 0;                  /* CTRL 只写 */
    case 0x008: return render_core_status();
    case 0x00C: return MOCK_CORE_CLK_HZ;
    case 0x010: return 2u;                 /* LANES */
    case 0x100: return 243204u;            /* CLEAR_CYCLES */
    case 0x104: return 575575u;            /* RENDER_CYCLES */
    case 0x108: return 510690u;            /* SHADE_CYCLES */
    case 0x10C: return 1329469u;           /* FRAME_CYCLES */
    case 0x110: return 8720u;              /* STAT_QUADS */
    case 0x118: return 840u;               /* STAT_SEAM_QUADS */
    case 0x140: case 0x144: return 4360u;  /* lane 0 / 1 四边形 */
    case 0x150: return 65634u;
    case 0x154: return 65633u;
    case 0x160: return 128u;               /* A_RD_CMDS */
    case 0x164: return 30000u;             /* A_WR_CMDS */
    case 0x168: return 60003u;             /* B_RD_CMDS */
    case 0x16C: return 131267u;            /* B_WR_CMDS */
    default:
        if (off >= 0x100u && off < 0x170u)
            return 0;                      /* 其余只读统计 */
        return g_reg[(0x1000u + off) / 4];
    }
}

static void render_core_write(uint32_t off, uint32_t v)
{
    if (g_core_reset)
        return;
    if (off == 0x004u) {
        if (v & 0x02u) {                   /* 清粘滞错误（空闲时软复位） */
            g_render_status = 0;
            g_render_started = 0;
        }
        if (v & 0x01u)
            render_core_start();
        return;
    }
    if (off >= 0x100u && off < 0x170u)
        return;                            /* 只读统计忽略写入 */
    g_reg[(0x1000u + off) / 4] = v;
}

static uint32_t core_read(uint32_t off)
{
    if (g_core_reset)
        return 0;
    if (mock_core_render())
        return render_core_read(off);
    switch (off) {
    case 0x000: return 0x00015401u;
    case 0x00C: return g_core_status;
    case 0x034: return g_core_wr_words;
    case 0x038: return g_core_rd_words;
    case 0x02C: return g_core_wr_cycles;
    case 0x030: return g_core_rd_cycles;
    case 0x04C: return MOCK_CORE_CLK_HZ;
    default:    return g_reg[(0x1000u + off) / 4];
    }
}

static void core_write(uint32_t off, uint32_t v)
{
    if (g_core_reset)
        return;
    if (mock_core_render()) {
        render_core_write(off, v);
        return;
    }
    if (off == 0x004) {
        if (v & 0x02u) {
            g_core_status = 0x08u;
            return;
        }
        if (v & 0x01u)
            core_run_test();
        return;
    }
    g_reg[(0x1000u + off) / 4] = v;
}

/* ---------------------------------------------------------- BAR access */

static void mock_init(void)
{
    if (g_reg[0x000 / 4])
        return;
    g_reg[0x000 / 4] = MOCK_SHELL_ID;
    g_reg[0x004 / 4] = MOCK_CAPS;
    g_reg[0x008 / 4] = 0;
    g_reg[0x00C / 4] = 0;
    g_reg[0x040 / 4] = 0x50434945u;
    g_reg[0x050 / 4] = MOCK_TEMP_WORD;
    g_reg[0x060 / 4] = MOCK_VERSION;
    g_reg[0x064 / 4] = MOCK_CLK_HZ;
    g_reg[0x068 / 4] = 0;
    g_reg[0x06C / 4] = 22;
    g_reg[0x070 / 4] = 64;
    g_reg[0x088 / 4] = 0x1234ABCDu;
    g_reg[0x08C / 4] = 1;
    g_reg[0x2004 / 4] = 0x00000014u;     /* PR status 5 = SUCCESS */
    g_reg[0x2008 / 4] = 0xAA500003u;     /* alt_pr CSR_VERSION */
    g_reg[0x200C / 4] = 0x00040001u;     /* bitstream ID */
    g_dma_status = 0x0Cu;
    g_core_status = 0;
    ddr_load();
}

int bar_open(bar_t **out, const char *select)
{
    (void)select;
    bar_t *b = calloc(1, sizeof(*b));
    if (!b)
        return -1;
    mock_init();
    atexit(ddr_save);
    fprintf(stderr, "bar_mock: offline simulated SRU shell (no device access)\n");
    *out = b;
    return 0;
}

void bar_close(bar_t *b)
{
    ddr_save();
    free(b);
}

int bar_get_info(bar_t *b, bar_info_t *info)
{
    (void)b;
    memset(info, 0, sizeof(*info));
    info->vendor_id = LAB_VENDOR_ID;
    info->device_id = LAB_DEVICE_ID;
    info->bar_phys = 0x00000000F0000000ull;
    info->bar_length = MOCK_BAR_BYTES;
    info->link_speed = 3;
    info->link_width = 8;
    snprintf(info->location, sizeof(info->location), "mock (offline)");
    return 0;
}

static int bad_offset(uint32_t off)
{
    if ((off & 3u) || off + 4u > MOCK_BAR_BYTES) {
        fprintf(stderr, "bar_mock: offset 0x%X outside BAR0 or unaligned\n", (unsigned)off);
        return -1;
    }
    return 0;
}

int bar_read32(bar_t *b, uint32_t off, uint32_t *value)
{
    (void)b;
    if (bad_offset(off))
        return -1;
    if (off >= 0x1000u && off < 0x2000u) {
        *value = core_read(off - 0x1000u);
        return 0;
    }
    switch (off) {
    case 0x030:
        g_counter += 1000;
        *value = g_counter;
        return 0;
    case 0x074:
        *value = (uint32_t)g_time;
        g_time_hi = (uint32_t)(g_time >> 32);
        return 0;
    case 0x078:
        *value = g_time_hi;
        return 0;
    case 0x070:
        *value = mock_chunks();
        return 0;
    case 0x084:
        *value = g_dma_status;
        return 0;
    case 0x300:
        *value = 0x00011D1Du;               /* A/B 都校准成功，PLL 锁定 */
        return 0;
    case 0x304:
        *value = (g_core_reset ? 0u : (mock_core_render() ? 0x5301u : 0x5401u)) |
                 ((g_core_reset ? 1u : 0u) << 17) | (1u << 18);
        return 0;
    case 0x308:
        *value = g_core_reset ? 1u : 0u;
        return 0;
    default:
        *value = g_reg[off / 4];
        return 0;
    }
}

int bar_write32(bar_t *b, uint32_t off, uint32_t value)
{
    (void)b;
    if (bad_offset(off))
        return -1;
    if (off >= 0x1000u && off < 0x2000u) {
        core_write(off - 0x1000u, value);
        return 0;
    }
    switch (off) {
    case 0x080:
        dma_ctrl(value);
        return 0;
    case 0x308:
        g_core_reset = (int)(value & 1u);
        if (g_core_reset) {
            g_render_status = 0;           /* 复位清掉 done / busy */
            g_render_started = 0;
        }
        g_reg[0x308 / 4] = value;
        return 0;
    case 0x2004:
        /* alt_pr：写 1 开始；数据写完（第一次写数据口）后报 SUCCESS。 */
        g_reg[0x2004 / 4] = (value & 1u) ? 0x10u : value;
        g_pr_busy = (int)(value & 1u);
        return 0;
    case 0x2000:
        g_reg[0x2000 / 4] = value;
        if (g_pr_busy) {
            g_pr_busy = 0;
            g_reg[0x2004 / 4] = 0x14u;       /* status 5 = SUCCESS */
        }
        return 0;
    default:
        /* 只读寄存器忽略写入；其余（scratch、DMA 块、块表）原样保存。 */
        if (off >= 0x100u && off < 0x300u)
            g_reg[off / 4] = value;
        else if (off >= 0x2000u && off < 0x2010u)
            g_reg[off / 4] = value;
        else if (off >= 0x800u && off < 0xA00u)
            g_reg[off / 4] = value;
        else if (off >= 0x010u && off < 0x100u)
            g_reg[off / 4] = value;
        return 0;
    }
}

int bar_cfg_read32(bar_t *b, uint32_t off, uint32_t *value)
{
    (void)b;
    switch (off & 0xFFCu) {
    case 0x000: *value = 0xE0031172u; return 0;
    case 0x004: *value = 0x00100406u; return 0;  /* status: cap list; cmd: bus master */
    case 0x034: *value = 0x00000040u; return 0;
    case 0x040: *value = 0x00000010u; return 0;  /* PCIe capability */
    case 0x044: *value = 0x00000002u; return 0;  /* MPS 256 supported */
    case 0x048: *value = 0x00003040u; return 0;  /* MPS 256, MRRS 512 */
    case 0x04C: *value = 0x00000083u; return 0;  /* Gen3 x8 capable */
    case 0x050: *value = 0x00830000u; return 0;  /* Gen3 x8 current */
    default:    *value = 0; return 0;
    }
}

int bar_dma_info(bar_t *b, bar_dma_info_t *info)
{
    (void)b;
    memset(info, 0, sizeof(*info));
    info->version = 0x00010001u;
    info->chunk_bytes = MOCK_CHUNK_BYTES;
    info->max_chunks = MOCK_MAX_CHUNKS;
    info->allocated = g_npool;
    info->enabled = 1;
    info->command = 0x0406;
    return 0;
}

int bar_dma_alloc(bar_t *b, unsigned n, bar_dma_chunk_t *chunks, uint32_t *chunk_bytes)
{
    (void)b;
    if (g_npool) {
        fprintf(stderr, "bar_mock: a DMA pool is already allocated\n");
        return -1;
    }
    if (n == 0 || n > MOCK_MAX_CHUNKS) {
        fprintf(stderr, "bar_mock: %u chunks asked, max %u\n", n, MOCK_MAX_CHUNKS);
        return -1;
    }
    for (unsigned i = 0; i < n; i++) {
        g_pool[i].va = calloc(1, MOCK_CHUNK_BYTES);
        if (!g_pool[i].va) {
            for (unsigned j = 0; j < i; j++) {
                free(g_pool[j].va);
                g_pool[j].va = NULL;
            }
            return -1;
        }
        g_pool[i].bus = g_bus_base + (uint64_t)i * MOCK_CHUNK_BYTES;
        chunks[i].va = g_pool[i].va;
        chunks[i].bus = g_pool[i].bus;
    }
    g_npool = n;
    *chunk_bytes = MOCK_CHUNK_BYTES;
    return (int)n;
}

int bar_dma_free(bar_t *b)
{
    (void)b;
    for (unsigned i = 0; i < g_npool; i++) {
        free(g_pool[i].va);
        g_pool[i].va = NULL;
    }
    g_npool = 0;
    return 0;
}

/* ----------------------------------------------------------- platform */

double plat_now(void)
{
#ifdef _WIN32
    static LARGE_INTEGER freq;
    LARGE_INTEGER t;
    if (!freq.QuadPart)
        QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

void plat_sleep_ms(unsigned ms)
{
#ifdef _WIN32
    Sleep(ms);
#else
    struct timespec ts = { (time_t)(ms / 1000), (long)(ms % 1000) * 1000000L };
    nanosleep(&ts, NULL);
#endif
}

void plat_timestamp(char *buf, unsigned len)
{
    time_t t = time(NULL);
    struct tm tm;
#ifdef _WIN32
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    strftime(buf, len, "%Y-%m-%dT%H:%M:%S", &tm);
}

int plat_exe_dir(char *buf, unsigned len)
{
#ifdef _WIN32
    DWORD n = GetModuleFileNameA(NULL, buf, len);
    if (n == 0 || n >= len)
        return -1;
    while (n > 0 && buf[n - 1] != '\\' && buf[n - 1] != '/')
        n--;
    if (n == 0)
        return -1;
    buf[n - 1] = '\0';
    return 0;
#else
    ssize_t n = readlink("/proc/self/exe", buf, (size_t)len - 1);
    if (n <= 0)
        return -1;
    buf[n] = '\0';
    char *slash = strrchr(buf, '/');
    if (!slash)
        return -1;
    *slash = '\0';
    return 0;
#endif
}
