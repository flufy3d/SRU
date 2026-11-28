/*
 * rt_dev.c — 运行时库的设备部分：外壳寄存器、DMA、两路 DDR、渲染核心
 *
 * 只经 bar_access.h 访问硬件（Windows 走 KMDF 驱动 1.1，离线测试走 bar_mock.c），
 * 不依赖 sru_host 命令行工具的全局状态（core.c / profile.c）。外壳寄存器的偏移按
 * profiles/sru_shell.ini 抄成常数，tests/test_host_rt.py 核对两边一致；DMA 引擎的
 * 编程顺序照 cap_dma.c 的 program_xfer / run_xfers（来源：硬件实验室 projects/07_dma）。
 * 渲染核心寄存器的偏移照 sru/board/coreregs.py（同一测试核对）。
 *
 * DMA 主机内存池（驱动的 4 MiB 物理连续块）：
 *   块 0          两个方向的状态记录（H2D 在 +0，D2H 在 +64）
 *   块 1、2       根面片表的两个槽（调用方直接写，sru_dev_patch_buf）
 *   块 3          帧读回缓冲（800×600×4 = 1.92 MB）
 *   块 4 .. 11    暂存区 32 MiB（装资产等大块传输分段走这里）
 */
#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bar_access.h"
#include "rt_internal.h"

/* ---------------------------------------------------------------- 外壳寄存器（sru_shell.ini） */

#define SH_SHELL_ID        0x0000u
#define SH_ID              0x0040u    /* 驱动要求读到 0x50434945 才放行写 */
#define SH_DMA_VERSION     0x0060u
#define SH_DMA_CHUNK_SHIFT 0x006Cu
#define SH_DMA_CHUNK_COUNT 0x0070u
#define SH_DMA_CTRL        0x0080u
#define SH_DMA_STATUS      0x0084u
#define SH_DMA_H2D         0x0100u
#define SH_DMA_D2H         0x0180u
#define SH_CHUNK_TABLE     0x0800u
#define SH_DDR_STATUS      0x0300u
#define SH_CORE_STATUS     0x0304u
#define SH_CORE_CTRL       0x0308u
#define SH_CORE_WINDOW     0x1000u

/* DMA 块内偏移 */
#define DB_FPGA_LO     0x00u
#define DB_FPGA_HI     0x04u
#define DB_LENGTH      0x08u
#define DB_CHUNK0      0x0Cu
#define DB_DESC_SHIFT  0x10u
#define DB_LOOPS       0x14u
#define DB_MAX_OUT     0x18u
#define DB_SEQ         0x1Cu
#define DB_STAT_LO     0x20u
#define DB_STAT_HI     0x24u
#define DB_ERR         0x48u
#define DB_STATE       0x4Cu

#define SHELL_ID_VALUE   0x53525501u
#define DRIVER_ID_VALUE  0x50434945u
#define DMA_VERSION      0x53520001u
#define DMA_CTRL_H2D     0x001u
#define DMA_CTRL_D2H     0x002u
#define DMA_CTRL_ABORT   0x010u
#define DDR_ST_CAL_OK    0x01u
#define DDR_ST_CAL_FAIL  0x02u
#define CORE_ST_RESET    (1u << 17)
#define CORE_ST_PLL      (1u << 18)

/* ---------------------------------------------------------------- 核心寄存器（coreregs.py） */

#define CR_ID            0x000u
#define CR_CTRL          0x004u
#define CR_STATUS        0x008u
#define CR_CLK_HZ        0x00Cu
#define CR_LANES         0x010u
#define CR_CAM_FOCAL     0x020u
#define CR_CAM_NEAR16C   0x024u
#define CR_CAM_NEAR16    0x028u
#define CR_CAM_WIDTH     0x02Cu
#define CR_CAM_HEIGHT    0x030u
#define CR_CFG_G_Q4      0x034u
#define CR_CFG_SWITCH    0x038u
#define CR_CFG_TEX_BASE  0x03Cu
#define CR_CFG_DIR_WORDS 0x040u
#define CR_CFG_BND_BASE  0x044u
#define CR_CFG_GBUF_BASE 0x048u
#define CR_PATCH_BASE    0x04Cu
#define CR_PATCH_COUNT   0x050u
#define CR_FB_BASE       0x054u
#define CR_SHADE0        0x060u    /* LIGHT_DIR0 .. SHADE_UNLIT_EYES，22 个 */
#define CR_TBL_SEL       0x0C0u
#define CR_TBL_ADDR      0x0C4u
#define CR_TBL_WE        0x0C8u
#define CR_TBL_WDATA0    0x0CCu
#define CR_CLEAR_CYCLES  0x100u
#define CR_RENDER_CYCLES 0x104u
#define CR_SHADE_CYCLES  0x108u
#define CR_FRAME_CYCLES  0x10Cu
#define CR_STAT_QUADS    0x110u
#define CR_STAT_HIZ      0x114u
#define CR_STAT_SEAM     0x118u
#define CR_TIE_READS     0x120u
#define CR_COLOR_LOADS   0x124u
#define CR_COLOR_WAIT    0x128u

#define CORE_ID_VALUE    0x00015301u
#define ST_BUSY          0x1u
#define ST_DONE          0x2u
#define ST_ERR_MASK      0xFF00u

/* ---------------------------------------------------------------- 池 */

#define POOL_STATUS   0u
#define POOL_PATCH0   1u
#define POOL_FRAME    3u
#define POOL_STAGE0   4u
#define POOL_STAGE_N  8u
#define POOL_CHUNKS   (POOL_STAGE0 + POOL_STAGE_N)

struct sru_dev {
    bar_t          *bar;
    bar_dma_chunk_t pool[BAR_DMA_MAX_CHUNKS];
    unsigned        npool;
    uint32_t        chunk;
    uint32_t        seq;
    double          last_dma_s;
    uint32_t        lanes, clk_hz;
    uint32_t        wcache[SRU_MAT_WORDS];
    int             wcache_ok;
    double          start_t;
    sru_tables_t   *shadow;              /* 片上七张表现在的内容（M6.4：换资产只写变化的行） */
    int             shadow_ok[SRU_TBL_RSQ + 1];
};

/* ---------------------------------------------------------------- 寄存器 */

static int sh_rd(sru_dev_t *d, uint32_t off, uint32_t *v)
{
    if (bar_read32(d->bar, off, v) != 0)
        return rt_fail("BAR0 读 0x%04X 失败", off);
    return 0;
}

static int sh_wr(sru_dev_t *d, uint32_t off, uint32_t v)
{
    if (bar_write32(d->bar, off, v) != 0)
        return rt_fail("BAR0 写 0x%04X <- 0x%08X 失败", off, v);
    return 0;
}

int sru_dev_shell_read(sru_dev_t *d, uint32_t off, uint32_t *v) { return sh_rd(d, off, v); }
int sru_dev_shell_write(sru_dev_t *d, uint32_t off, uint32_t v) { return sh_wr(d, off, v); }

int sru_dev_core_read(sru_dev_t *d, uint32_t off, uint32_t *v)
{
    if (off >= 0x1000u || off % 4)
        return rt_fail("核心寄存器偏移 0x%X 不对", off);
    return sh_rd(d, SH_CORE_WINDOW + off, v);
}

int sru_dev_core_write(sru_dev_t *d, uint32_t off, uint32_t v)
{
    if (off >= 0x1000u || off % 4)
        return rt_fail("核心寄存器偏移 0x%X 不对", off);
    return sh_wr(d, SH_CORE_WINDOW + off, v);
}

#define CRD(off, vp)  do { if (sru_dev_core_read(d, (off), (vp))) return -1; } while (0)
#define CWR(off, v)   do { if (sru_dev_core_write(d, (off), (v))) return -1; } while (0)

/* ---------------------------------------------------------------- DMA */

static volatile uint32_t *stat_rec(sru_dev_t *d, int h2d)
{
    return (volatile uint32_t *)(d->pool[POOL_STATUS].va + (h2d ? 0 : 64));
}

/* 一次单方向传输：主机侧从池块 chunk0 起连续 len 字节，FPGA 地址 = 路 << 31 | 字节地址。 */
static int dma_once(sru_dev_t *d, int h2d, int ch, uint64_t byte_addr, uint32_t len,
                    unsigned chunk0)
{
    if (len == 0 || len % 32u)
        return rt_fail("DMA 长度 %u 不是 32 的非零倍数", len);
    if (byte_addr % 32u)
        return rt_fail("DMA 字节地址 0x%llX 不是 32 的倍数", (unsigned long long)byte_addr);
    if (byte_addr + len > 0x80000000ull)
        return rt_fail("DMA 范围超出一路 2 GiB");
    uint64_t last = chunk0 + (uint64_t)(len - 1) / d->chunk;
    if (last >= d->npool)
        return rt_fail("DMA 长度 %u 超出池（块 %u 起）", len, chunk0);
    uint32_t st;
    if (sh_rd(d, SH_DMA_STATUS, &st))
        return -1;
    if (st & 3u)
        return rt_fail("DMA 引擎忙（STATUS 0x%X）", st);
    uint32_t blk = h2d ? SH_DMA_H2D : SH_DMA_D2H;
    uint64_t fpga = ((uint64_t)(ch & 1) << 31) | byte_addr;
    uint64_t sbus = d->pool[POOL_STATUS].bus + (h2d ? 0 : 64);
    uint32_t seq = ++d->seq;
    if (seq == 0)
        seq = ++d->seq;
    volatile uint32_t *rec = stat_rec(d, h2d);
    rec[0] = rec[1] = rec[2] = rec[3] = 0;
    if (sh_wr(d, blk + DB_FPGA_LO, (uint32_t)fpga) || sh_wr(d, blk + DB_FPGA_HI, (uint32_t)(fpga >> 32)) ||
        sh_wr(d, blk + DB_LENGTH, len) || sh_wr(d, blk + DB_CHUNK0, chunk0) ||
        sh_wr(d, blk + DB_DESC_SHIFT, 19) || sh_wr(d, blk + DB_LOOPS, 1) ||
        sh_wr(d, blk + DB_MAX_OUT, 64) || sh_wr(d, blk + DB_STAT_LO, (uint32_t)sbus) ||
        sh_wr(d, blk + DB_STAT_HI, (uint32_t)(sbus >> 32)) || sh_wr(d, blk + DB_SEQ, seq))
        return -1;
    double t0 = plat_now();
    double timeout = 5.0 + (double)len / 5e8;
    if (sh_wr(d, SH_DMA_CTRL, h2d ? DMA_CTRL_H2D : DMA_CTRL_D2H))
        return -1;
    unsigned spin = 0;
    while (rec[0] != seq) {
        if ((++spin & 0xFFFu) == 0 && plat_now() - t0 > timeout) {
            uint32_t state = 0, err = 0;
            sh_rd(d, blk + DB_STATE, &state);
            sh_rd(d, blk + DB_ERR, &err);
            sh_wr(d, SH_DMA_CTRL, DMA_CTRL_ABORT);
            return rt_fail("DMA %s 超时 %.1f s（STATE 0x%X，错误 %u）", h2d ? "H2D" : "D2H", timeout,
                           state, err);
        }
    }
    d->last_dma_s = plat_now() - t0;
    uint32_t derr = rec[3] >> 16;
    if (derr)
        return rt_fail("DMA %s 报告 %u 个描述符错误", h2d ? "H2D" : "D2H", derr);
    return 0;
}

double sru_dev_last_dma_s(sru_dev_t *d)
{
    return d ? d->last_dma_s : 0.0;
}

static uint32_t stage_bytes(sru_dev_t *d)
{
    return POOL_STAGE_N * d->chunk;
}

/* 主机缓冲 <-> 暂存块（跨块拷贝）。 */
static void stage_copy(sru_dev_t *d, void *buf, uint64_t n, int to_stage)
{
    for (uint64_t o = 0; o < n;) {
        unsigned c = POOL_STAGE0 + (unsigned)(o / d->chunk);
        uint32_t in = (uint32_t)(o % d->chunk);
        uint64_t m = n - o < d->chunk - in ? n - o : d->chunk - in;
        if (to_stage)
            memcpy(d->pool[c].va + in, (uint8_t *)buf + o, (size_t)m);
        else
            memcpy((uint8_t *)buf + o, d->pool[c].va + in, (size_t)m);
        o += m;
    }
}

int sru_dev_ddr_write(sru_dev_t *d, int ch, uint64_t byte_addr, const void *src, uint64_t len)
{
    rt_clear_error();
    if (len % 32u)
        return rt_fail("DDR 写长度 %llu 不是 32 的倍数", (unsigned long long)len);
    double t0 = plat_now();
    for (uint64_t o = 0; o < len;) {
        uint64_t n = len - o < stage_bytes(d) ? len - o : stage_bytes(d);
        stage_copy(d, (uint8_t *)src + o, n, 1);
        if (dma_once(d, 1, ch, byte_addr + o, (uint32_t)n, POOL_STAGE0))
            return -1;
        o += n;
    }
    d->last_dma_s = plat_now() - t0;
    return 0;
}

int sru_dev_ddr_read(sru_dev_t *d, int ch, uint64_t byte_addr, void *dst, uint64_t len)
{
    rt_clear_error();
    if (len % 32u)
        return rt_fail("DDR 读长度 %llu 不是 32 的倍数", (unsigned long long)len);
    double t0 = plat_now();
    for (uint64_t o = 0; o < len;) {
        uint64_t n = len - o < stage_bytes(d) ? len - o : stage_bytes(d);
        if (dma_once(d, 0, ch, byte_addr + o, (uint32_t)n, POOL_STAGE0))
            return -1;
        stage_copy(d, (uint8_t *)dst + o, n, 0);
        o += n;
    }
    d->last_dma_s = plat_now() - t0;
    return 0;
}

/* ---------------------------------------------------------------- 打开 / 关闭 */

int sru_dev_core_reset(sru_dev_t *d)
{
    uint32_t v;
    memset(d->shadow_ok, 0, sizeof(d->shadow_ok));   /* 复位后不假设片上表还在 */
    if (sh_rd(d, SH_CORE_CTRL, &v) || sh_wr(d, SH_CORE_CTRL, v | 1u))
        return -1;
    plat_sleep_ms(1);
    if (sh_wr(d, SH_CORE_CTRL, v & ~1u))
        return -1;
    plat_sleep_ms(1);
    uint32_t cs;
    if (sh_rd(d, SH_CORE_STATUS, &cs))
        return -1;
    if (cs & CORE_ST_RESET)
        return rt_fail("核心复位没有放开（CORE_STATUS 0x%08X）", cs);
    if (!(cs & CORE_ST_PLL))
        return rt_fail("核心锁相环没有锁定（CORE_STATUS 0x%08X）", cs);
    d->wcache_ok = 0;
    return 0;
}

int sru_dev_open(sru_dev_t **out)
{
    rt_clear_error();
    *out = NULL;
    sru_dev_t *d = calloc(1, sizeof(*d));
    if (!d)
        return rt_fail("内存不足");
    if (bar_open(&d->bar, NULL) != 0) {
        free(d);
        return rt_fail("打不开设备 1172:E003（驱动没装、板卡没上电或比特流没加载）");
    }
    uint32_t v;
    if (sh_rd(d, SH_SHELL_ID, &v))
        goto fail;
    if (v != SHELL_ID_VALUE) {
        rt_fail("SHELL_ID 读到 0x%08X，应为 0x%08X（比特流不对）", v, SHELL_ID_VALUE);
        goto fail;
    }
    if (sh_rd(d, SH_ID, &v))
        goto fail;
    if (v != DRIVER_ID_VALUE) {
        rt_fail("ID 寄存器读到 0x%08X，驱动只在 0x%08X 时放行写", v, DRIVER_ID_VALUE);
        goto fail;
    }
    if (sh_rd(d, SH_DMA_VERSION, &v))
        goto fail;
    if (v != DMA_VERSION) {
        rt_fail("DMA VERSION 读到 0x%08X，应为 0x%08X", v, DMA_VERSION);
        goto fail;
    }
    if (sh_rd(d, SH_DDR_STATUS, &v))
        goto fail;
    for (int ch = 0; ch < 2; ch++) {
        uint32_t s = (v >> (8 * ch)) & 0xFFu;
        if (!(s & DDR_ST_CAL_OK) || (s & DDR_ST_CAL_FAIL)) {
            rt_fail("DDR %c 路没有校准（DDR_STATUS 0x%08X）", ch ? 'B' : 'A', v);
            goto fail;
        }
    }
    uint32_t shift, count;
    if (sh_rd(d, SH_DMA_CHUNK_SHIFT, &shift) || sh_rd(d, SH_DMA_CHUNK_COUNT, &count))
        goto fail;
    if (count < POOL_CHUNKS) {
        rt_fail("DMA 块表只有 %u 项，需要 %u", count, POOL_CHUNKS);
        goto fail;
    }
    uint32_t cb = 0;
    if (bar_dma_alloc(d->bar, POOL_CHUNKS, d->pool, &cb) != (int)POOL_CHUNKS) {
        rt_fail("驱动分配 %u 个 DMA 块失败", POOL_CHUNKS);
        goto fail;
    }
    d->npool = POOL_CHUNKS;
    d->chunk = cb;
    if (cb != (1u << shift)) {
        rt_fail("驱动的块 %u 字节与引擎的块 %u 字节不一致", cb, 1u << shift);
        goto fail;
    }
    if (cb < SRU_PATCH_SLOT_WORDS * SRU_WORD_BYTES) {
        rt_fail("DMA 块 %u 字节放不下一个根面片表槽", cb);
        goto fail;
    }
    for (unsigned i = 0; i < d->npool; i++) {
        if (sh_wr(d, SH_CHUNK_TABLE + 8 * i, (uint32_t)d->pool[i].bus) ||
            sh_wr(d, SH_CHUNK_TABLE + 8 * i + 4, (uint32_t)(d->pool[i].bus >> 32)))
            goto fail;
    }
    if (sru_dev_core_reset(d))
        goto fail;
    if (sru_dev_core_read(d, CR_ID, &v))
        goto fail;
    if (v != CORE_ID_VALUE) {
        rt_fail("核心 ID 读到 0x%08X，应为 0x%08X（不是渲染核心）", v, CORE_ID_VALUE);
        goto fail;
    }
    if (sru_dev_core_read(d, CR_LANES, &d->lanes) || sru_dev_core_read(d, CR_CLK_HZ, &d->clk_hz))
        goto fail;
    *out = d;
    return 0;
fail:
    sru_dev_close(d);
    return -1;
}

void sru_dev_close(sru_dev_t *d)
{
    if (!d)
        return;
    free(d->shadow);
    if (d->npool)
        bar_dma_free(d->bar);
    if (d->bar)
        bar_close(d->bar);
    free(d);
}

int sru_dev_get_info(sru_dev_t *d, sru_dev_info_t *info)
{
    memset(info, 0, sizeof(*info));
    bar_info_t bi;
    if (sh_rd(d, SH_SHELL_ID, &info->shell_id) || sh_rd(d, SH_DMA_VERSION, &info->dma_version) ||
        sh_rd(d, SH_DDR_STATUS, &info->ddr_status) || sh_rd(d, SH_CORE_STATUS, &info->core_status) ||
        sru_dev_core_read(d, CR_ID, &info->core_id))
        return -1;
    info->core_clk_hz = d->clk_hz;
    info->lanes = d->lanes;
    info->dma_chunk_bytes = d->chunk;
    info->dma_chunks = d->npool;
    info->link_speed = info->link_width = -1;
    if (bar_get_info(d->bar, &bi) == 0) {
        info->link_speed = bi.link_speed;
        info->link_width = bi.link_width;
    }
    return 0;
}

/* ---------------------------------------------------------------- 表与资产 */

/* 写一张表；prev 非空时只写与 prev 不同的行。*written 加上写了的行数。 */
static int write_rows(sru_dev_t *d, int sel, const uint32_t *rows, const uint32_t *prev,
                      uint32_t nrows, uint32_t wpr, uint32_t *written)
{
    int selected = 0;
    for (uint32_t i = 0; i < nrows; i++) {
        if (prev && !memcmp(rows + (size_t)i * wpr, prev + (size_t)i * wpr, wpr * 4u))
            continue;
        if (!selected) {
            CWR(CR_TBL_SEL, (uint32_t)sel);
            selected = 1;
        }
        CWR(CR_TBL_ADDR, i);
        for (uint32_t k = 0; k < wpr; k++) {
            uint32_t w = rows[(size_t)i * wpr + k];
            if (!d->wcache_ok || d->wcache[k] != w) {
                CWR(CR_TBL_WDATA0 + 4 * k, w);
                d->wcache[k] = w;
            }
        }
        d->wcache_ok = 1;
        CWR(CR_TBL_WE, 1);
        if (written)
            (*written)++;
    }
    return 0;
}

int sru_dev_write_table(sru_dev_t *d, int sel, const uint32_t *rows, uint32_t nrows,
                        uint32_t wpr)
{
    rt_clear_error();
    if (sel < SRU_TBL_LUT || sel > SRU_TBL_RSQ || wpr < 1 || wpr > SRU_MAT_WORDS)
        return rt_fail("表号 %d / 每行字数 %u 不对", sel, wpr);
    d->shadow_ok[sel] = 0;          /* 单独写的表不进影子 */
    /* TBL_WDATA 是普通寄存器：与上一行相同的字不再重写（面片表大段相同，省 IOCTL）。 */
    return write_rows(d, sel, rows, NULL, nrows, wpr, NULL);
}

/* 七张表：表号、在 sru_tables_t 里的位置、行数、每行字数。 */
static void table_view(const sru_tables_t *t, int sel, const uint32_t **p, uint32_t *n,
                       uint32_t *w)
{
    *w = 1;
    switch (sel) {
    case SRU_TBL_LUT:  *p = t->lut;  *n = 256; break;
    case SRU_TBL_RLUT: *p = t->rlut; *n = 256; break;
    case SRU_TBL_PM:   *p = t->pm;   *n = SRU_PM_ROWS; break;
    case SRU_TBL_MAT:  *p = &t->mat[0][0]; *n = SRU_MAT_ROWS; *w = SRU_MAT_WORDS; break;
    case SRU_TBL_S2L:  *p = t->s2l;  *n = 256; break;
    case SRU_TBL_L2S:  *p = t->l2s;  *n = 257; break;
    default:           *p = t->rsq;  *n = 256; break;
    }
}

static int update_tables(sru_dev_t *d, const sru_tables_t *t, int full, uint32_t pm_rows,
                         uint32_t mat_rows, uint32_t *rows_written)
{
    rt_clear_error();
    if (!t)
        return rt_fail("表为空");
    if (!d->shadow) {
        d->shadow = calloc(1, sizeof(*d->shadow));
        if (!d->shadow)
            return rt_fail("内存不足");
    }
    if (rows_written)
        *rows_written = 0;
    d->wcache_ok = 0;
    for (int sel = SRU_TBL_LUT; sel <= SRU_TBL_RSQ; sel++) {
        const uint32_t *rows, *prev;
        uint32_t n, w;
        table_view(t, sel, &rows, &n, &w);
        table_view(d->shadow, sel, &prev, &n, &w);
        int use_prev = !full && d->shadow_ok[sel];
        /* 资产只用得到面片表前 pm_rows 行、材质表前 mat_rows 行（0 = 全部）：只比、只写这些行，
         * 其余行保持片上原样（影子同步保持）。没有影子时整张写。 */
        uint32_t lim = n;
        if (use_prev && sel == SRU_TBL_PM && pm_rows && pm_rows < n)
            lim = pm_rows;
        if (use_prev && sel == SRU_TBL_MAT && mat_rows && mat_rows < n)
            lim = mat_rows;
        d->shadow_ok[sel] = 0;
        if (write_rows(d, sel, rows, use_prev ? prev : NULL, lim, w, rows_written))
            return -1;
        memcpy((uint32_t *)prev, rows, (size_t)lim * w * 4u);
        d->shadow_ok[sel] = 1;
    }
    return 0;
}

int sru_dev_write_tables(sru_dev_t *d, const sru_tables_t *t)
{
    return update_tables(d, t, 1, 0, 0, NULL);
}

int sru_dev_update_tables(sru_dev_t *d, const sru_tables_t *t, uint32_t pm_rows,
                          uint32_t mat_rows, uint32_t *rows_written)
{
    return update_tables(d, t, 0, pm_rows, mat_rows, rows_written);
}

int sru_dev_load_image(sru_dev_t *d, const sru_image_t *img, uint32_t tex_base)
{
    if (!img || img->bytes == 0)
        return 0;
    if ((uint64_t)tex_base + img->words > SRU_PATCH_SLOT_BASE)
        return rt_fail("映像 %u 字放在 0x%X 会压到每帧输入区", img->words, tex_base);
    return sru_dev_ddr_write(d, 0, (uint64_t)tex_base * SRU_WORD_BYTES, img->data, img->bytes);
}

int sru_dev_load_asset(sru_dev_t *d, const sru_asset_t *a, uint32_t tex_base, sru_asset_cfg_t *cfg)
{
    rt_clear_error();
    sru_image_t img;
    sru_tables_t *t = malloc(sizeof(*t));
    if (!t)
        return rt_fail("内存不足");
    int rc = -1;
    if (sru_asset_build_image(a, &img))
        goto out_t;
    if (sru_asset_tables(a, t))
        goto out;
    if (sru_dev_load_image(d, &img, tex_base))
        goto out;
    if (sru_dev_write_tables(d, t))
        goto out;
    if (cfg && sru_asset_cfg(a, &img, tex_base, cfg))
        goto out;
    rc = 0;
out:
    sru_image_free(&img);
out_t:
    free(t);
    return rc;
}

/* ---------------------------------------------------------------- 每帧 */

static int wr_chk(sru_dev_t *d, uint32_t off, uint32_t v, uint32_t mask, int verify)
{
    CWR(off, v);
    if (verify) {
        uint32_t r;
        CRD(off, &r);
        if ((r & mask) != (v & mask))
            return rt_fail("核心寄存器 0x%03X 写 0x%08X 读回 0x%08X（掩码 0x%08X）", off, v, r, mask);
    }
    return 0;
}

int sru_dev_set_frame(sru_dev_t *d, const sru_frame_cfg_t *f, int verify)
{
    rt_clear_error();
    const sru_camera_t *c = &f->cam;
    if (c->width == 0 || c->height == 0 || c->width > 800 || c->height > 600)
        return rt_fail("画面 %ux%u 超出核心上限 800x600", c->width, c->height);
    uint32_t sw = (f->switches & 0x3Eu) | (c->bspline ? SRU_SW_BSPLINE : 0u);
    uint32_t words[SRU_SHADE_WORDS];
    if (sru_shade_pack(&f->shade, words))
        return -1;
    if (wr_chk(d, CR_CAM_FOCAL, c->focal, 0xFFFFu, verify) ||
        wr_chk(d, CR_CAM_NEAR16C, c->near16_ctrl, 0xFFFFFFFFu, verify) ||
        wr_chk(d, CR_CAM_NEAR16, c->near16, 0xFFFFFFFFu, verify) ||
        wr_chk(d, CR_CAM_WIDTH, c->width, 0xFFFu, verify) ||
        wr_chk(d, CR_CAM_HEIGHT, c->height, 0xFFFu, verify) ||
        wr_chk(d, CR_CFG_G_Q4, c->g_q4, 0xFFu, verify) ||
        wr_chk(d, CR_CFG_SWITCH, sw, 0x3Fu, verify) ||
        wr_chk(d, CR_CFG_TEX_BASE, f->asset.tex_base, 0x1FFFFFFu, verify) ||
        wr_chk(d, CR_CFG_DIR_WORDS, f->asset.dir_words, 0x1FFFFFFu, verify) ||
        wr_chk(d, CR_CFG_BND_BASE, f->asset.bnd_base, 0x1FFFFFFu, verify) ||
        wr_chk(d, CR_CFG_GBUF_BASE, f->gbuf_base, 0x1FFFFFFu, verify))
        return -1;
    static const uint32_t masks[SRU_SHADE_WORDS] = {
        ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u, ~0u,
        0xFFFFu, 0x3FFu, 0x3FFu, 0xFFu, 0x1u,
    };
    for (int i = 0; i < SRU_SHADE_WORDS; i++)
        if (wr_chk(d, CR_SHADE0 + 4u * (uint32_t)i, words[i], masks[i], verify))
            return -1;
    return 0;
}

uint8_t *sru_dev_patch_buf(sru_dev_t *d, int slot)
{
    if (!d || slot < 0 || slot >= SRU_SLOTS)
        return NULL;
    return d->pool[POOL_PATCH0 + (unsigned)slot].va;
}

int sru_dev_submit_patches(sru_dev_t *d, int slot, uint32_t count)
{
    rt_clear_error();
    if (slot < 0 || slot >= SRU_SLOTS)
        return rt_fail("根面片表槽 %d 不对", slot);
    if (count == 0 || count > SRU_MAX_PATCHES)
        return rt_fail("根面片数 %u 超出 1..%u", count, SRU_MAX_PATCHES);
    uint64_t addr = ((uint64_t)SRU_PATCH_SLOT_BASE + (uint64_t)slot * SRU_PATCH_SLOT_WORDS) *
                    SRU_WORD_BYTES;
    return dma_once(d, 1, 0, addr, count * SRU_PATCH_BYTES, POOL_PATCH0 + (unsigned)slot);
}

int sru_dev_start(sru_dev_t *d, int patch_slot, uint32_t count, int fb_slot)
{
    rt_clear_error();
    if (patch_slot < 0 || patch_slot >= SRU_SLOTS || fb_slot < 0 || fb_slot >= SRU_SLOTS)
        return rt_fail("槽号不对（根面片 %d，帧 %d）", patch_slot, fb_slot);
    if (count == 0 || count > SRU_MAX_PATCHES)
        return rt_fail("根面片数 %u 超出 1..%u", count, SRU_MAX_PATCHES);
    uint32_t st;
    CRD(CR_STATUS, &st);
    if (st & ST_BUSY)
        return rt_fail("核心还在忙（STATUS 0x%08X）", st);
    CWR(CR_PATCH_BASE, SRU_PATCH_SLOT_BASE + (uint32_t)patch_slot * SRU_PATCH_SLOT_WORDS);
    CWR(CR_PATCH_COUNT, count);
    CWR(CR_FB_BASE, SRU_FB_SLOT_BASE + (uint32_t)fb_slot * SRU_FB_SLOT_WORDS);
    d->start_t = plat_now();
    CWR(CR_CTRL, 1u);
    return 0;
}

int sru_dev_wait(sru_dev_t *d, double timeout_s, sru_frame_stats_t *stats)
{
    rt_clear_error();
    uint32_t st = 0, polls = 0;
    for (;;) {
        CRD(CR_STATUS, &st);
        polls++;
        if ((st & ST_DONE) && !(st & ST_BUSY))
            break;
        if (plat_now() - d->start_t > timeout_s)
            return rt_fail("等核心完成超时 %.1f s（STATUS 0x%08X）", timeout_s, st);
    }
    double waited = plat_now() - d->start_t;
    if (stats) {
        memset(stats, 0, sizeof(*stats));
        stats->status = st;
        stats->host_wait_s = waited;
        stats->polls = polls;
        CRD(CR_CLEAR_CYCLES, &stats->clear_cycles);
        CRD(CR_RENDER_CYCLES, &stats->render_cycles);
        CRD(CR_SHADE_CYCLES, &stats->shade_cycles);
        CRD(CR_FRAME_CYCLES, &stats->frame_cycles);
        CRD(CR_STAT_QUADS, &stats->quads);
        CRD(CR_STAT_HIZ, &stats->hiz_culled);
        CRD(CR_STAT_SEAM, &stats->seam_quads);
        CRD(CR_TIE_READS, &stats->tie_reads);
        CRD(CR_COLOR_LOADS, &stats->color_loads);
        CRD(CR_COLOR_WAIT, &stats->color_wait);
    }
    if (st & ST_ERR_MASK)
        return rt_fail("核心粘滞错误位 0x%02X（STATUS 0x%08X）", (st & ST_ERR_MASK) >> 8, st);
    return 0;
}

const uint8_t *sru_dev_read_frame(sru_dev_t *d, int fb_slot, uint32_t width, uint32_t height)
{
    rt_clear_error();
    if (fb_slot < 0 || fb_slot >= SRU_SLOTS) {
        rt_fail("帧槽 %d 不对", fb_slot);
        return NULL;
    }
    uint32_t bytes = SRU_FRAME_BYTES(width, height);
    uint32_t len = (bytes + 31u) / 32u * 32u;
    if (bytes == 0 || len > d->chunk || bytes > SRU_FB_SLOT_WORDS * SRU_WORD_BYTES) {
        rt_fail("帧 %ux%u 放不进读回缓冲", width, height);
        return NULL;
    }
    uint64_t addr = ((uint64_t)SRU_FB_SLOT_BASE + (uint64_t)fb_slot * SRU_FB_SLOT_WORDS) * SRU_WORD_BYTES;
    if (dma_once(d, 0, 0, addr, len, POOL_FRAME))
        return NULL;
    return d->pool[POOL_FRAME].va;
}
