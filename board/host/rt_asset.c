/*
 * rt_asset.c — 运行时库的资产部分：解析 .sru、排 DDR 映像、算核心的表（纯离线，不碰设备）
 *
 * 逐位对照的 Python 金模型（tests/test_host_rt.py 逐字节核对）：
 *   解析     sru/asset/format.py::read_sru（文件头、块 CRC、CTRL / PATCH / STENCIL /
 *            BAKE / DISP_EDGE；JSON 块用 cJSON 解析，SKIN / EXPR / SPRING 先留原样）
 *   BC1 解码 sru/asset/format.py::_bc1_decode
 *   映像     sru/asset/ddrimage.py::build_image（目录 16 字节 / 步长表 / 边界记录 / 贴图块）
 *   边界记录 sru/core/dispedge.py::boundary_records 与 ddrimage._default_boundary_records
 *   面片表   tools/rtl/cases_shade.py::_pm_stream（面片号按 clip 展开到 16384 项）
 *   材质表   tools/rtl/cases_shade.py::_pack_mat_row + sru/shading/shade.py::ShadeTable._build
 *   着色打包 tools/rtl/cases_core.py::_shade_config
 *
 * 只用整数；所有长度与下标在读文件时检查，越界报错而不是读坏内存。
 */
#define _CRT_SECURE_NO_WARNINGS
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rt_internal.h"
#include "rt_tables.h"
#include "third_party/cjson/cJSON.h"

/* ---------------------------------------------------------------- 错误串 */

#if defined(_MSC_VER)
#define RT_TLS __declspec(thread)
#else
#define RT_TLS _Thread_local
#endif

static RT_TLS char g_err[512];

int rt_fail(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_err, sizeof(g_err), fmt, ap);
    va_end(ap);
    return -1;
}

void rt_clear_error(void)
{
    g_err[0] = '\0';
}

const char *sru_rt_last_error(void)
{
    return g_err;
}

uint32_t sru_rt_version(void)
{
    return SRU_RT_VERSION;
}

/* ---------------------------------------------------------------- CRC32（zlib） */

static uint32_t crc32_zlib(const uint8_t *p, size_t n)
{
    static uint32_t table[256];
    static int ready;
    if (!ready) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++)
                c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
        ready = 1;
    }
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++)
        c = table[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

/* ---------------------------------------------------------------- 小工具 */

static uint16_t le16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static uint32_t le32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static void put32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}

static void *xcalloc(size_t n, size_t sz)
{
    if (n == 0)
        n = 1;
    return calloc(n, sz);
}

/* 顺序读一块 payload 的游标。 */
typedef struct cur {
    const uint8_t *p;
    size_t n, o;
    const char *what;
} cur_t;

static int take(cur_t *c, size_t nbytes, const uint8_t **out)
{
    if (nbytes > c->n - c->o)
        return rt_fail("%s 数据不足（要 %zu 字节，剩 %zu）", c->what, nbytes, c->n - c->o);
    *out = c->p + c->o;
    c->o += nbytes;
    return 0;
}

/* 把 count 个小端 u16 / i16 / u32 / i32 读进新分配的数组。 */
static int take_u16(cur_t *c, size_t count, uint16_t **out)
{
    const uint8_t *s;
    if (take(c, count * 2, &s))
        return -1;
    uint16_t *a = xcalloc(count, sizeof(*a));
    if (!a)
        return rt_fail("内存不足");
    for (size_t i = 0; i < count; i++)
        a[i] = le16(s + 2 * i);
    *out = a;
    return 0;
}

static int take_u32(cur_t *c, size_t count, uint32_t **out)
{
    const uint8_t *s;
    if (take(c, count * 4, &s))
        return -1;
    uint32_t *a = xcalloc(count, sizeof(*a));
    if (!a)
        return rt_fail("内存不足");
    for (size_t i = 0; i < count; i++)
        a[i] = le32(s + 4 * i);
    *out = a;
    return 0;
}

static int take_u8(cur_t *c, size_t count, uint8_t **out)
{
    const uint8_t *s;
    if (take(c, count, &s))
        return -1;
    uint8_t *a = xcalloc(count, 1);
    if (!a)
        return rt_fail("内存不足");
    memcpy(a, s, count);
    *out = a;
    return 0;
}

/* ---------------------------------------------------------------- 释放 */

void sru_asset_free(sru_asset_t *a)
{
    if (!a)
        return;
    free(a->ctrl);
    free(a->patch_idx);
    free(a->patch_basis);
    free(a->nb_off);
    free(a->nb);
    free(a->row_tmpl);
    free(a->loc_off);
    free(a->loc);
    free(a->patch_material);
    free(a->double_sided);
    free(a->patch_flip);
    free(a->tex_slot);
    free(a->max_disp);
    free(a->st_off);
    free(a->st_w);
    free(a->st_slot);
    free(a->lv_c);
    free(a->lv_d);
    free(a->bstep);
    free(a->bflags);
    free(a->disp_off);
    free(a->color_off);
    free(a->alpha_off);
    free(a->disp_pool);
    free(a->color_pool);
    free(a->alpha_pool);
    free(a->de_eid);
    free(a->de_flip);
    free(a->de_pin);
    free(a->de_deg);
    free(a->de_corner);
    free(a->de_len);
    free(a->de_estep);
    free(a->de_cols);
    free(a->de_vstep);
    free(a->de_vdisp);
    cJSON_Delete(a->j_material);
    cJSON_Delete(a->j_skin);
    cJSON_Delete(a->j_expr);
    cJSON_Delete(a->j_spring);
    cJSON_Delete(a->j_meta);
    free(a);
}

/* ---------------------------------------------------------------- 块解析 */

static int parse_patch(sru_asset_t *a, const uint8_t *p, size_t n)
{
    if (n < 5)
        return rt_fail("PATCH chunk 过短");
    uint32_t P = le32(p);
    uint32_t mode = p[4];
    a->num_patches = P;
    a->patch_mode = mode;
    cur_t c = { p, n, 5, "PATCH chunk" };
    if (mode == 0) {
        if (take_u16(&c, (size_t)P * 16, &a->patch_idx))
            return -1;
        if (take_u8(&c, P, &a->patch_basis))
            return -1;
    } else if (mode == 1 || mode == 2) {
        if (take_u32(&c, (size_t)P + 1, &a->nb_off))
            return -1;
        if (take_u16(&c, a->nb_off[P], &a->nb))
            return -1;
        for (uint32_t i = 0; i < P; i++)
            if (a->nb_off[i] > a->nb_off[i + 1])
                return rt_fail("PATCH 邻域偏移不单调（片 %u）", i);
        if (take_u16(&c, (size_t)P * 16, &a->row_tmpl))
            return -1;
        if (mode == 1) {
            if (take_u32(&c, (size_t)P * 16 + 1, &a->loc_off))
                return -1;
            if (take_u8(&c, a->loc_off[(size_t)P * 16], &a->loc))
                return -1;
        }
    } else {
        return rt_fail("未知 PATCH mode %u", mode);
    }
    if (take_u16(&c, P, &a->patch_material) || take_u8(&c, P, &a->double_sided) ||
        take_u8(&c, P, &a->patch_flip))
        return -1;
    uint16_t *slot = NULL, *disp = NULL;
    if (take_u16(&c, P, &slot) || take_u16(&c, P, &disp)) {
        free(slot);
        free(disp);
        return -1;
    }
    a->tex_slot = (int16_t *)slot;
    a->max_disp = (int16_t *)disp;
    return 0;
}

static int parse_stencil(sru_asset_t *a, const uint8_t *q, size_t n)
{
    if (n < 5)
        return rt_fail("STENCIL chunk 过短");
    uint32_t nt = le32(q);
    a->stencil_frac_bits = q[4];
    a->n_tmpl = nt;
    a->st_off = xcalloc((size_t)nt + 1, sizeof(uint32_t));
    if (!a->st_off)
        return rt_fail("内存不足");
    /* 第一遍数总项数。 */
    size_t o = 5, total = 0;
    for (uint32_t t = 0; t < nt; t++) {
        if (o + 2 > n)
            return rt_fail("STENCIL 数据不足");
        uint32_t k = le16(q + o);
        o += 2 + 2 * (size_t)k + (a->patch_mode == 2 ? k : 0);
        if (o > n)
            return rt_fail("STENCIL 数据不足");
        a->st_off[t] = (uint32_t)total;
        total += k;
    }
    a->st_off[nt] = (uint32_t)total;
    a->st_w = xcalloc(total, sizeof(int16_t));
    if (a->patch_mode == 2)
        a->st_slot = xcalloc(total, 1);
    if (!a->st_w || (a->patch_mode == 2 && !a->st_slot))
        return rt_fail("内存不足");
    o = 5;
    for (uint32_t t = 0; t < nt; t++) {
        uint32_t k = le16(q + o);
        o += 2;
        for (uint32_t i = 0; i < k; i++)
            a->st_w[a->st_off[t] + i] = (int16_t)le16(q + o + 2 * i);
        o += 2 * (size_t)k;
        if (a->patch_mode == 2) {
            memcpy(a->st_slot + a->st_off[t], q + o, k);
            o += k;
        }
    }
    return 0;
}

/* BC1 块（每 4×4 两个 RGB565 端点 + 2 位索引）解成 L×L 个 RGB565，照 _bc1_decode。 */
static void bc1_decode(const uint8_t *raw, uint32_t L, uint16_t *out)
{
    uint32_t B = (L + 3) / 4;
    for (uint32_t by = 0; by < B; by++) {
        for (uint32_t bx = 0; bx < B; bx++) {
            const uint8_t *blk = raw + 8 * ((size_t)by * B + bx);
            uint32_t c[2] = { le16(blk), le16(blk + 2) };
            uint32_t bits = le32(blk + 4);
            int32_t lv[4][3];
            for (int e = 0; e < 2; e++) {
                lv[e][0] = (int32_t)(((c[e] >> 11) & 31u) << 3);
                lv[e][1] = (int32_t)(((c[e] >> 5) & 63u) << 2);
                lv[e][2] = (int32_t)((c[e] & 31u) << 3);
            }
            for (int k = 0; k < 3; k++) {
                lv[2][k] = (2 * lv[0][k] + lv[1][k] + 1) / 3;   /* 都是非负数，/ 与 // 相同 */
                lv[3][k] = (lv[0][k] + 2 * lv[1][k] + 1) / 3;
            }
            for (uint32_t i = 0; i < 16; i++) {
                uint32_t y = by * 4 + i / 4, x = bx * 4 + i % 4;
                if (y >= L || x >= L)
                    continue;
                const int32_t *v = lv[(bits >> (2 * i)) & 3u];
                out[(size_t)y * L + x] = (uint16_t)(((uint32_t)(v[0] >> 3) << 11) |
                                                    ((uint32_t)(v[1] >> 2) << 5) |
                                                    (uint32_t)(v[2] >> 3));
            }
        }
    }
}

static int parse_bake(sru_asset_t *a, const uint8_t *b, size_t n)
{
    if (n < 12)
        return rt_fail("BAKE chunk 过短");
    uint32_t ver = b[0], dbits = b[1], cfmt = b[2], abits = b[3];
    uint32_t P = le32(b + 4);
    if (ver < 1 || ver > 4 || dbits != 8 || (cfmt != 1 && cfmt != 2) || abits != 8)
        return rt_fail("未知 BAKE 版本/格式 %u/%u/%u/%u", ver, dbits, cfmt, abits);
    if (P != a->num_patches)
        return rt_fail("BAKE 片数 %u != 面片数 %u", P, a->num_patches);
    cur_t c = { b, n, 8, "BAKE 头" };
    if (take_u8(&c, P, &a->lv_c))
        return -1;
    if (ver >= 4) {
        if (take_u8(&c, P, &a->lv_d))
            return -1;
    } else {
        a->lv_d = xcalloc(P, 1);
        if (!a->lv_d)
            return rt_fail("内存不足");
        memcpy(a->lv_d, a->lv_c, P);
    }
    uint32_t *step = NULL;
    if (take_u32(&c, P, &step))
        return -1;
    a->bstep = (int32_t *)step;
    if (ver >= 2) {
        if (take_u8(&c, P, &a->bflags))
            return -1;
    } else {
        a->bflags = xcalloc(P, 1);
        if (!a->bflags)
            return rt_fail("内存不足");
    }
    a->bake_color_bc1 = (ver == 3 || (ver == 4 && cfmt == 2));

    /* 每片的块：常数块只存一个值。先数总量。 */
    a->disp_off = xcalloc((size_t)P + 1, sizeof(uint64_t));
    a->color_off = xcalloc((size_t)P + 1, sizeof(uint64_t));
    a->alpha_off = xcalloc((size_t)P + 1, sizeof(uint64_t));
    if (!a->disp_off || !a->color_off || !a->alpha_off)
        return rt_fail("内存不足");
    uint64_t nd_tot = 0, nc_tot = 0, na_tot = 0;
    for (uint32_t p = 0; p < P; p++) {
        if (a->lv_c[p] > 6 || a->lv_d[p] > 6)
            return rt_fail("片 %u 的等级 %u/%u 超出 0..6", p, a->lv_c[p], a->lv_d[p]);
        uint64_t Lc = 1u << a->lv_c[p], Ld = 1u << a->lv_d[p];
        uint32_t f = a->bflags[p];
        a->disp_off[p] = nd_tot;
        a->color_off[p] = nc_tot;
        a->alpha_off[p] = na_tot;
        nd_tot += (f & 1u) ? 1 : Ld * Ld;
        nc_tot += (f & 2u) ? 1 : Lc * Lc;
        na_tot += (f & 4u) ? 0 : Lc * Lc;
    }
    a->disp_off[P] = nd_tot;
    a->color_off[P] = nc_tot;
    a->alpha_off[P] = na_tot;
    a->disp_pool = xcalloc((size_t)nd_tot, 1);
    a->color_pool = xcalloc((size_t)nc_tot, sizeof(uint16_t));
    a->alpha_pool = xcalloc((size_t)na_tot, 1);
    if (!a->disp_pool || !a->color_pool || !a->alpha_pool)
        return rt_fail("内存不足");

    c.what = "BAKE 数据";
    for (uint32_t p = 0; p < P; p++) {
        uint32_t Lc = 1u << a->lv_c[p], Ld = 1u << a->lv_d[p];
        uint32_t f = a->bflags[p];
        size_t nd = (f & 1u) ? 1 : (size_t)Ld * Ld;
        const uint8_t *s;
        if (take(&c, nd, &s))
            return -1;
        memcpy(a->disp_pool + a->disp_off[p], s, nd);
        if (f & 2u) {
            if (take(&c, 2, &s))
                return -1;
            a->color_pool[a->color_off[p]] = le16(s);
        } else if (cfmt == 2) {
            size_t B = (Lc + 3) / 4;
            if (take(&c, B * B * 8, &s))
                return -1;
            bc1_decode(s, Lc, a->color_pool + a->color_off[p]);
        } else {
            if (take(&c, (size_t)Lc * Lc * 2, &s))
                return -1;
            for (size_t i = 0; i < (size_t)Lc * Lc; i++)
                a->color_pool[a->color_off[p] + i] = le16(s + 2 * i);
        }
        if (!(f & 4u)) {
            if (take(&c, (size_t)Lc * Lc, &s))
                return -1;
            memcpy(a->alpha_pool + a->alpha_off[p], s, (size_t)Lc * Lc);
        }
    }
    a->has_bake = 1;
    return 0;
}

static int parse_disp_edge(sru_asset_t *a, const uint8_t *e, size_t n)
{
    if (n < 20)
        return rt_fail("DISP_EDGE chunk 过短");
    uint32_t Pd = le32(e), Ed = le32(e + 4), Lmax = le32(e + 8), Vd = le32(e + 12);
    if (Pd != a->num_patches)
        return rt_fail("DISP_EDGE 片数 %u != 面片数 %u", Pd, a->num_patches);
    cur_t c = { e, n, 20, "DISP_EDGE" };
    uint32_t *eid = NULL, *corner = NULL, *estep = NULL, *vstep = NULL;
    if (take_u32(&c, (size_t)Pd * 4, &eid))
        return -1;
    a->de_eid = (int32_t *)eid;
    if (take_u8(&c, (size_t)Pd * 4, &a->de_flip) || take_u8(&c, (size_t)Pd * 4, &a->de_pin) ||
        take_u8(&c, Pd, &a->de_deg))
        return -1;
    if (take_u32(&c, (size_t)Pd * 4, &corner))
        return -1;
    a->de_corner = (int32_t *)corner;
    if (take_u16(&c, Ed, &a->de_len))
        return -1;
    if (take_u32(&c, Ed, &estep))
        return -1;
    a->de_estep = (int32_t *)estep;
    if (take_u8(&c, (size_t)Ed * Lmax, &a->de_cols))
        return -1;
    if (take_u32(&c, Vd, &vstep))
        return -1;
    a->de_vstep = (int32_t *)vstep;
    if (take_u8(&c, Vd, &a->de_vdisp))
        return -1;
    a->de_P = Pd;
    a->de_E = Ed;
    a->de_Lmax = Lmax;
    a->de_V = Vd;
    a->has_disp_edge = 1;
    return 0;
}

static int parse_json(const uint8_t *p, size_t n, const char *what, cJSON **out)
{
    cJSON *j = cJSON_ParseWithLength((const char *)p, n);
    if (!j)
        return rt_fail("%s JSON 解析失败", what);
    *out = j;
    return 0;
}

/* ---------------------------------------------------------------- 读文件 */

enum { CH_CTRL = 1, CH_PATCH, CH_TEXTURE, CH_SKIN, CH_EXPR, CH_MATERIAL, CH_SPRING, CH_META,
       CH_STENCIL, CH_TRIM, CH_BAKE, CH_DISP_EDGE, CH_COUNT };

int sru_asset_load(const char *path, sru_asset_t **out)
{
    rt_clear_error();
    *out = NULL;
    FILE *f = fopen(path, "rb");
    if (!f)
        return rt_fail("打不开 %s", path);
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return rt_fail("读不了 %s 的长度", path);
    }
    long flen = ftell(f);
    rewind(f);
    if (flen < 20) {
        fclose(f);
        return rt_fail("%s：文件过短", path);
    }
    uint8_t *data = malloc((size_t)flen);
    if (!data) {
        fclose(f);
        return rt_fail("内存不足（%ld 字节）", flen);
    }
    size_t got = fread(data, 1, (size_t)flen, f);
    fclose(f);
    if (got != (size_t)flen) {
        free(data);
        return rt_fail("%s：读到 %zu / %ld 字节", path, got, flen);
    }

    sru_asset_t *a = calloc(1, sizeof(*a));
    if (!a) {
        free(data);
        return rt_fail("内存不足");
    }
    int rc = -1;
    if (memcmp(data, "SRU\0", 4) != 0) {
        rt_fail("%s：魔数不符", path);
        goto done;
    }
    a->format_version = le32(data + 4);
    {
        uint32_t v = a->format_version;
        uint32_t major = v >> 8;
        if (v != 0x00050000u && v != 0x00040001u && major != 0x200 && major != 0x300 &&
            major != 0x400 && major != 0x500) {
            rt_fail("%s：格式版本 0x%08X 不支持", path, v);
            goto done;
        }
    }
    a->ctrl_frac_bits = data[8];
    a->ctrl_coord_bits = data[9];
    a->skin_weight_frac = data[10];
    a->num_ctrl = le32(data + 12);
    a->num_patches = le32(data + 16);

    const uint8_t *ch[CH_COUNT] = { 0 };
    size_t chn[CH_COUNT] = { 0 };
    size_t off = 20, n = (size_t)flen;
    while (off < n) {
        if (off + 8 > n) {
            rt_fail("chunk 头越界");
            goto done;
        }
        uint32_t ctype = le32(data + off), len = le32(data + off + 4);
        off += 8;
        if ((uint64_t)off + len + 4 > n) {
            rt_fail("chunk %u 数据越界", ctype);
            goto done;
        }
        const uint8_t *pl = data + off;
        off += len;
        uint32_t crc = le32(data + off);
        off += 4;
        if (crc32_zlib(pl, len) != crc) {
            rt_fail("chunk %u CRC 校验失败", ctype);
            goto done;
        }
        if (ctype > 0 && ctype < CH_COUNT) {   /* 未知块跳过（向前兼容） */
            ch[ctype] = pl;
            chn[ctype] = len;
        }
    }

    if (!ch[CH_CTRL]) {
        rt_fail("缺少 CTRL chunk");
        goto done;
    }
    if (chn[CH_CTRL] < (size_t)a->num_ctrl * 6) {
        rt_fail("CTRL chunk 数据不足");
        goto done;
    }
    a->ctrl = xcalloc((size_t)a->num_ctrl * 3, sizeof(int16_t));
    if (!a->ctrl) {
        rt_fail("内存不足");
        goto done;
    }
    for (size_t i = 0; i < (size_t)a->num_ctrl * 3; i++)
        a->ctrl[i] = (int16_t)le16(ch[CH_CTRL] + 2 * i);

    if (!ch[CH_PATCH]) {
        rt_fail("缺少 PATCH chunk");
        goto done;
    }
    if (parse_patch(a, ch[CH_PATCH], chn[CH_PATCH]))
        goto done;
    if (a->patch_mode != 0) {
        if (!ch[CH_STENCIL]) {
            rt_fail("缺少 STENCIL chunk");
            goto done;
        }
        if (parse_stencil(a, ch[CH_STENCIL], chn[CH_STENCIL]))
            goto done;
    }
    if (ch[CH_BAKE] && parse_bake(a, ch[CH_BAKE], chn[CH_BAKE]))
        goto done;
    if (ch[CH_DISP_EDGE] && parse_disp_edge(a, ch[CH_DISP_EDGE], chn[CH_DISP_EDGE]))
        goto done;
    if (ch[CH_MATERIAL] && parse_json(ch[CH_MATERIAL], chn[CH_MATERIAL], "MATERIAL", &a->j_material))
        goto done;
    if (ch[CH_SKIN] && parse_json(ch[CH_SKIN], chn[CH_SKIN], "SKIN", &a->j_skin))
        goto done;
    if (ch[CH_EXPR] && parse_json(ch[CH_EXPR], chn[CH_EXPR], "EXPR", &a->j_expr))
        goto done;
    if (ch[CH_SPRING] && parse_json(ch[CH_SPRING], chn[CH_SPRING], "SPRING", &a->j_spring))
        goto done;
    if (ch[CH_META] && parse_json(ch[CH_META], chn[CH_META], "META", &a->j_meta))
        goto done;
    rc = 0;
done:
    free(data);
    if (rc == 0)
        *out = a;
    else
        sru_asset_free(a);
    return rc;
}

int sru_asset_get_info(const sru_asset_t *a, sru_asset_info_t *info)
{
    if (!a || !info)
        return rt_fail("参数为空");
    memset(info, 0, sizeof(*info));
    info->format_version = a->format_version;
    info->num_ctrl = a->num_ctrl;
    info->num_patches = a->num_patches;
    info->patch_mode = a->patch_mode;
    info->num_materials = cJSON_IsArray(a->j_material) ? (uint32_t)cJSON_GetArraySize(a->j_material) : 0;
    info->has_bake = (uint32_t)a->has_bake;
    info->has_disp_edge = (uint32_t)a->has_disp_edge;
    info->bake_color_bc1 = (uint32_t)a->bake_color_bc1;
    info->ctrl_frac_bits = a->ctrl_frac_bits;
    info->stencil_frac_bits = a->stencil_frac_bits;
    info->num_stencils = a->n_tmpl;
    return 0;
}

/* ---------------------------------------------------------------- 边界记录 */

#define BND_BYTES 128u
#define DE_LMAX   16u
#define DE_ZERO   128u

static int edge_len_log2(uint32_t len, uint32_t *out)
{
    for (uint32_t k = 0; k <= 4; k++) {
        if (len == (1u << k)) {
            *out = k;
            return 0;
        }
    }
    if (len < 1 || len > DE_LMAX)
        return rt_fail("边列长度 %u 超出 1..%u", len, DE_LMAX);
    return rt_fail("边列长度 %u 不是 2 的幂", len);
}

static int check_step(const char *name, int64_t s)
{
    if (s < 0 || s > 255)
        return rt_fail("%s 的步长 %lld 超出记录的无符号 8 位（0..255）", name, (long long)s);
    return 0;
}

/* 整张边界记录表（P × 128 字节），照 dispedge.boundary_records。 */
static int boundary_table(const sru_asset_t *a, uint8_t *rec)
{
    uint32_t P = a->num_patches;
    if (!a->has_disp_edge) {
        for (uint32_t p = 0; p < P; p++) {
            uint8_t *r = rec + (size_t)p * BND_BYTES;
            memset(r, 0, BND_BYTES);
            memset(r + 68, 1, 4);
            memset(r + 72, DE_ZERO, 4);
            memset(r + 76, 1, 4);
        }
        return 0;
    }
    /* 整体检查（与 Python 的顺序相同：边长、边步长、顶点步长）。 */
    uint32_t tmp;
    for (uint32_t e = 0; e < a->de_E; e++)
        if (edge_len_log2(a->de_len[e], &tmp))
            return -1;
    for (uint32_t e = 0; e < a->de_E; e++)
        if (check_step("edge_step_q16", a->de_estep[e]))
            return -1;
    for (uint32_t v = 0; v < a->de_V; v++)
        if (check_step("vert_step_q16", a->de_vstep[v]))
            return -1;
    uint32_t width = a->de_Lmax < DE_LMAX ? a->de_Lmax : DE_LMAX;
    for (uint32_t p = 0; p < P; p++) {
        uint8_t *r = rec + (size_t)p * BND_BYTES;
        memset(r, 0, BND_BYTES);
        for (uint32_t s = 0; s < 4; s++) {
            int32_t eid = a->de_eid[p * 4 + s];
            if (eid >= (int32_t)a->de_E)
                return rt_fail("片 %u 的边号 %d 超出边数 %u", p, eid, a->de_E);
            uint32_t flip = a->de_flip[p * 4 + s] ? 1u : 0u;
            uint32_t pin = a->de_pin[p * 4 + s] ? 1u : 0u;
            uint32_t valid = (eid >= 0) && !pin;
            uint32_t safe = eid >= 0 ? (uint32_t)eid : 0u;
            uint32_t llog = 0;
            if (a->de_E > 0 && edge_len_log2(a->de_len[safe], &llog))
                return -1;
            if (eid < 0)
                llog = 0;
            uint32_t lens_sel = a->de_E > 0 ? a->de_len[safe] : 0;
            int32_t step = valid ? a->de_estep[safe] : 1;
            if (eid >= 0) {
                for (uint32_t i = 0; i < width && i < lens_sel; i++)
                    r[s * 16 + i] = a->de_cols[(size_t)safe * a->de_Lmax + i];
            }
            r[64 + s] = (uint8_t)(llog | (flip << 3) | (valid << 4));
            r[68 + s] = (uint8_t)step;
        }
        for (uint32_t k = 0; k < 4; k++) {
            int32_t vid = a->de_corner[p * 4 + k];
            if (vid < 0 || (uint32_t)vid >= a->de_V)
                return rt_fail("patch_corner_vid 超出 vert_disp 的范围 0..%u", a->de_V - 1);
            if (check_step("角点", a->de_vstep[vid]))
                return -1;
            if (vid >= (1 << 16))
                return rt_fail("笼顶点号 %d 超出 16 位", vid);
            r[72 + k] = a->de_vdisp[vid];
            r[76 + k] = (uint8_t)a->de_vstep[vid];
            r[80 + 2 * k] = (uint8_t)(vid & 0xFF);
            r[81 + 2 * k] = (uint8_t)(vid >> 8);
        }
        r[88] = (uint8_t)((a->de_deg[p] ? 1u : 0u) | 2u);
    }
    return 0;
}

/* ---------------------------------------------------------------- 映像 */

#define REC_BYTES 16u
static uint64_t align64(uint64_t n) { return (n + 63u) / 64u * 64u; }

void sru_image_free(sru_image_t *img)
{
    if (img) {
        free(img->data);
        memset(img, 0, sizeof(*img));
    }
}

int sru_asset_build_image(const sru_asset_t *a, sru_image_t *img)
{
    rt_clear_error();
    if (!a || !img)
        return rt_fail("参数为空");
    memset(img, 0, sizeof(*img));
    uint32_t P = a->num_patches;
    if (P == 0 || !a->has_bake)
        return 0;                       /* 没有贴图：映像为空（茶壶一类） */

    uint64_t dir_bytes = align64((uint64_t)P * REC_BYTES);
    uint64_t step_bytes = align64((uint64_t)P * 4);
    uint32_t dir_words = (uint32_t)(dir_bytes / 64), step_words = (uint32_t)(step_bytes / 64);
    uint32_t bnd_word0 = dir_words + step_words;
    uint32_t bnd_words = 2 * P;
    uint32_t data_word0 = bnd_word0 + bnd_words;

    /* 第一遍：逐片按 [位移][颜色][alpha] 排字节偏移，每块起点对齐到字。 */
    int64_t *off = malloc((size_t)P * 3 * sizeof(int64_t));
    if (!off)
        return rt_fail("内存不足");
    uint64_t cur = (uint64_t)data_word0 * 64;
    for (uint32_t p = 0; p < P; p++) {
        uint32_t f = a->bflags[p];
        uint64_t Lc = 1u << a->lv_c[p], Ld = 1u << a->lv_d[p];
        off[p * 3 + 0] = off[p * 3 + 1] = off[p * 3 + 2] = -1;
        if (!(f & 1u)) { off[p * 3 + 0] = (int64_t)cur; cur = align64(cur + Ld * Ld); }
        if (!(f & 2u)) { off[p * 3 + 1] = (int64_t)cur; cur = align64(cur + Lc * Lc * 2); }
        if (!(f & 4u)) { off[p * 3 + 2] = (int64_t)cur; cur = align64(cur + Lc * Lc); }
    }
    uint64_t total = cur;
    if (total / 64 > 0xFFFFFFFFu) {
        free(off);
        return rt_fail("映像过大");
    }
    uint8_t *im = calloc((size_t)total, 1);
    if (!im) {
        free(off);
        return rt_fail("内存不足（映像 %llu 字节）", (unsigned long long)total);
    }

    for (uint32_t p = 0; p < P; p++) {
        uint32_t f = a->bflags[p];
        uint32_t Lc = 1u << a->lv_c[p], Ld = 1u << a->lv_d[p];
        uint32_t lvb = (a->lv_d[p] & 0xFu) | ((a->lv_c[p] & 0xFu) << 4);
        uint32_t dw = (f & 1u) ? 0 : (uint32_t)(off[p * 3 + 0] / 64);
        uint32_t cw = (f & 2u) ? 0 : (uint32_t)(off[p * 3 + 1] / 64);
        uint32_t aw = (f & 4u) ? 0 : (uint32_t)(off[p * 3 + 2] / 64);
        uint32_t dv = 0;
        if (f & 1u) {
            dv = a->disp_pool[a->disp_off[p]];
            dw = dv;
        }
        if (f & 2u)
            cw = a->color_pool[a->color_off[p]];
        uint8_t *r = im + (size_t)p * REC_BYTES;
        put32(r, dw);
        put32(r + 4, cw);
        put32(r + 8, aw);
        r[12] = (uint8_t)lvb;
        r[13] = (uint8_t)f;
        r[14] = (uint8_t)dv;            /* 照 build_image 的 pack("<IIIBBBB", ..., f, dv, 0) */
        r[15] = 0;
        if (!(f & 1u))
            memcpy(im + off[p * 3 + 0], a->disp_pool + a->disp_off[p], (size_t)Ld * Ld);
        if (!(f & 2u)) {
            uint8_t *dst = im + off[p * 3 + 1];
            const uint16_t *src = a->color_pool + a->color_off[p];
            for (size_t i = 0; i < (size_t)Lc * Lc; i++) {
                dst[2 * i] = (uint8_t)src[i];
                dst[2 * i + 1] = (uint8_t)(src[i] >> 8);
            }
        }
        if (!(f & 4u))
            memcpy(im + off[p * 3 + 2], a->alpha_pool + a->alpha_off[p], (size_t)Lc * Lc);
    }
    free(off);
    for (uint32_t p = 0; p < P; p++)
        put32(im + dir_bytes + 4 * (size_t)p, (uint32_t)a->bstep[p]);
    if (boundary_table(a, im + (size_t)bnd_word0 * 64) != 0) {
        free(im);
        return -1;
    }
    img->data = im;
    img->bytes = total;
    img->words = (uint32_t)(total / 64);
    img->dir_words = dir_words;
    img->step_words = step_words;
    img->bnd_word0 = bnd_word0;
    img->data_word0 = data_word0;
    return 0;
}

int sru_asset_cfg(const sru_asset_t *a, const sru_image_t *img, uint32_t tex_base,
                  sru_asset_cfg_t *cfg)
{
    if (!a || !img || !cfg)
        return rt_fail("参数为空");
    memset(cfg, 0, sizeof(*cfg));
    if (img->bytes == 0)
        return 0;
    cfg->tex_base = tex_base;
    cfg->dir_words = img->dir_words;
    cfg->bnd_base = tex_base + img->bnd_word0;
    cfg->disp_en = 1;
    cfg->color_en = 1;
    cfg->owner_en = a->has_disp_edge ? 1u : 0u;
    return 0;
}

/* ---------------------------------------------------------------- 表 */

void sru_tables_init(sru_tables_t *t)
{
    memset(t, 0, sizeof(*t));
    memcpy(t->lut, RT_RECIP_LUT, sizeof(t->lut));
    memcpy(t->rlut, RT_RSQRT_LUT, sizeof(t->rlut));
    memcpy(t->s2l, RT_SRGB_TO_LIN, sizeof(t->s2l));
    memcpy(t->l2s, RT_LIN_TO_SRGB, sizeof(t->l2s));
    memcpy(t->rsq, RT_RSQRT_LUT, sizeof(t->rsq));
}

/* 往 256 位行里放一个位域（值先截到位宽，负数按补码）。 */
static void mat_put(uint32_t row[SRU_MAT_WORDS], unsigned lsb, unsigned w, int64_t v)
{
    uint64_t u = (uint64_t)v & ((w >= 64) ? ~0ull : ((1ull << w) - 1));
    for (unsigned i = 0; i < w; i++) {
        if ((u >> i) & 1u) {
            unsigned b = lsb + i;
            row[b / 32] |= 1u << (b % 32);
        }
    }
}

static int jint(const cJSON *o, const char *key, int has_default, int64_t def, int64_t *out)
{
    const cJSON *v = cJSON_GetObjectItemCaseSensitive(o, key);
    if (!v || cJSON_IsNull(v)) {
        if (!has_default)
            return rt_fail("材质 runtime 缺少 %s", key);
        *out = def;
        return 0;
    }
    if (cJSON_IsBool(v)) {
        *out = cJSON_IsTrue(v) ? 1 : 0;
        return 0;
    }
    if (!cJSON_IsNumber(v))
        return rt_fail("材质 runtime 的 %s 不是数", key);
    double d = v->valuedouble;
    int64_t i = (int64_t)d;
    if ((double)i != d)
        return rt_fail("材质 runtime 的 %s = %g 不是整数", key, d);
    *out = i;
    return 0;
}

static int jint3(const cJSON *o, const char *key, int64_t out[3])
{
    const cJSON *v = cJSON_GetObjectItemCaseSensitive(o, key);
    if (!cJSON_IsArray(v) || cJSON_GetArraySize(v) != 3)
        return rt_fail("材质 runtime 的 %s 不是 3 个数", key);
    for (int k = 0; k < 3; k++) {
        const cJSON *e = cJSON_GetArrayItem(v, k);
        if (!cJSON_IsNumber(e) || (double)(int64_t)e->valuedouble != e->valuedouble)
            return rt_fail("材质 runtime 的 %s[%d] 不是整数", key, k);
        out[k] = (int64_t)e->valuedouble;
    }
    return 0;
}

int rt_pack_mat_row(const cJSON *rt, uint32_t row[SRU_MAT_WORDS])
{
    memset(row, 0, SRU_MAT_WORDS * sizeof(uint32_t));
    int64_t flags, cls, am, cut, sa, a16, inv, rp, rl, rm, om;
    int64_t sm[3], rc[3], oc[3], em[3];
    if (jint(rt, "flags", 0, 0, &flags) || jint(rt, "class_id", 0, 0, &cls) ||
        jint(rt, "alpha_mode", 1, 0, &am) || jint(rt, "alpha_cutoff_q8", 1, 128, &cut) ||
        jint(rt, "shading_a_q16", 0, 0, &a16) || jint(rt, "shading_inv", 0, 0, &inv) ||
        jint(rt, "rim_power", 0, 0, &rp) || jint(rt, "rim_lift_q8", 0, 0, &rl) ||
        jint(rt, "rim_mix_q8", 0, 0, &rm) || jint(rt, "outline_mix_q8", 0, 0, &om) ||
        jint3(rt, "shade_mul_q8", sm) || jint3(rt, "rim_color_q12", rc) ||
        jint3(rt, "outline_color_q12", oc) || jint3(rt, "emissive_q12", em))
        return -1;
    if (cls < 0 || cls >= (int64_t)(sizeof(RT_SHADOW_ALPHA_BY_CLASS) / sizeof(RT_SHADOW_ALPHA_BY_CLASS[0])))
        return rt_fail("材质 class_id %lld 超出范围", (long long)cls);
    if (jint(rt, "shadow_alpha_q8", 1, RT_SHADOW_ALPHA_BY_CLASS[cls], &sa))
        return -1;
    mat_put(row, RT_MAT_FLAGS_LSB, RT_MAT_FLAGS_W, flags);
    mat_put(row, RT_MAT_CLASS_ID_LSB, RT_MAT_CLASS_ID_W, cls);
    mat_put(row, RT_MAT_ALPHA_MODE_LSB, RT_MAT_ALPHA_MODE_W, am);
    mat_put(row, RT_MAT_ALPHA_CUTOFF_LSB, RT_MAT_ALPHA_CUTOFF_W, cut);
    mat_put(row, RT_MAT_SHADOW_ALPHA_LSB, RT_MAT_SHADOW_ALPHA_W, sa);
    mat_put(row, RT_MAT_SHADE_MUL_R_LSB, RT_MAT_SHADE_MUL_R_W, sm[0]);
    mat_put(row, RT_MAT_SHADE_MUL_G_LSB, RT_MAT_SHADE_MUL_G_W, sm[1]);
    mat_put(row, RT_MAT_SHADE_MUL_B_LSB, RT_MAT_SHADE_MUL_B_W, sm[2]);
    mat_put(row, RT_MAT_A_Q16_LSB, RT_MAT_A_Q16_W, a16);
    mat_put(row, RT_MAT_INV_LSB, RT_MAT_INV_W, inv);
    mat_put(row, RT_MAT_RIM_R_LSB, RT_MAT_RIM_R_W, rc[0]);
    mat_put(row, RT_MAT_RIM_G_LSB, RT_MAT_RIM_G_W, rc[1]);
    mat_put(row, RT_MAT_RIM_B_LSB, RT_MAT_RIM_B_W, rc[2]);
    mat_put(row, RT_MAT_RIM_POWER_LSB, RT_MAT_RIM_POWER_W, rp);
    mat_put(row, RT_MAT_RIM_LIFT_LSB, RT_MAT_RIM_LIFT_W, rl);
    mat_put(row, RT_MAT_RIM_MIX_LSB, RT_MAT_RIM_MIX_W, rm);
    mat_put(row, RT_MAT_OUTLINE_R_LSB, RT_MAT_OUTLINE_R_W, oc[0]);
    mat_put(row, RT_MAT_OUTLINE_G_LSB, RT_MAT_OUTLINE_G_W, oc[1]);
    mat_put(row, RT_MAT_OUTLINE_B_LSB, RT_MAT_OUTLINE_B_W, oc[2]);
    mat_put(row, RT_MAT_OUTLINE_MIX_LSB, RT_MAT_OUTLINE_MIX_W, om);
    mat_put(row, RT_MAT_EMISSIVE_R_LSB, RT_MAT_EMISSIVE_R_W, em[0]);
    mat_put(row, RT_MAT_EMISSIVE_G_LSB, RT_MAT_EMISSIVE_G_W, em[1]);
    mat_put(row, RT_MAT_EMISSIVE_B_LSB, RT_MAT_EMISSIVE_B_W, em[2]);
    return 0;
}

int sru_asset_tables(const sru_asset_t *a, sru_tables_t *t)
{
    rt_clear_error();
    if (!a || !t)
        return rt_fail("参数为空");
    sru_tables_init(t);
    uint32_t P = a->num_patches;
    for (uint32_t i = 0; i < SRU_PM_ROWS && P > 0; i++) {
        uint32_t m = a->patch_material[i < P ? i : P - 1];
        if (m > 0xFF)
            return rt_fail("片 %u 的材质号 %u 超出 8 位", i < P ? i : P - 1, m);
        t->pm[i] = m;
    }
    if (!cJSON_IsArray(a->j_material) || cJSON_GetArraySize(a->j_material) == 0)
        return rt_fail("资产没有 MATERIAL 块（或为空），核心需要材质表");
    int nmat = cJSON_GetArraySize(a->j_material);
    for (int i = 0; i < nmat && i < (int)SRU_MAT_ROWS; i++) {
        const cJSON *m = cJSON_GetArrayItem(a->j_material, i);
        const cJSON *rt = cJSON_GetObjectItemCaseSensitive(m, "runtime");
        if (!cJSON_IsObject(rt))
            return rt_fail("材质 %d 没有 runtime 定点参数（资产要用 compile --shade-mtoon 编）", i);
        if (rt_pack_mat_row(rt, t->mat[i]) != 0) {
            char buf[512];
            snprintf(buf, sizeof(buf), "材质 %d：%s", i, sru_rt_last_error());
            return rt_fail("%s", buf);
        }
    }
    return 0;
}

/* ---------------------------------------------------------------- 着色打包 */

int sru_shade_pack(const sru_shade_t *s, uint32_t w[SRU_SHADE_WORDS])
{
    if (!s || !w)
        return rt_fail("参数为空");
    memset(w, 0, SRU_SHADE_WORDS * sizeof(uint32_t));
    /* 位数组：light_dir 144 位（9 × 16），light_w 189 位（9 × 21），hemi 48 / 63 / 63 位。 */
    uint32_t dirw[5] = { 0 }, lw[6] = { 0 }, hd[2] = { 0 }, sky[2] = { 0 }, gnd[2] = { 0 };
    for (int i = 0; i < 3; i++)
        for (int k = 0; k < 3; k++) {
            unsigned b = 16u * (unsigned)(3 * i + k);
            uint32_t v = (uint32_t)s->light_dir[i][k] & 0xFFFFu;
            for (unsigned j = 0; j < 16; j++)
                if ((v >> j) & 1u)
                    dirw[(b + j) / 32] |= 1u << ((b + j) % 32);
        }
    for (int i = 0; i < 3; i++)
        for (int c = 0; c < 3; c++) {
            if (s->light_w[i][c] >= (1u << 21))
                return rt_fail("light_w[%d][%d] = %u 超出 21 位", i, c, s->light_w[i][c]);
            unsigned b = 21u * (unsigned)(3 * i + c);
            for (unsigned j = 0; j < 21; j++)
                if ((s->light_w[i][c] >> j) & 1u)
                    lw[(b + j) / 32] |= 1u << ((b + j) % 32);
        }
    for (int k = 0; k < 3; k++) {
        unsigned b = 16u * (unsigned)k;
        uint32_t v = (uint32_t)s->hemi_dir[k] & 0xFFFFu;
        for (unsigned j = 0; j < 16; j++)
            if ((v >> j) & 1u)
                hd[(b + j) / 32] |= 1u << ((b + j) % 32);
    }
    for (int c = 0; c < 3; c++) {
        if (s->hemi_sky[c] >= (1u << 21) || s->hemi_ground[c] >= (1u << 21))
            return rt_fail("半球光颜色超出 21 位");
        unsigned b = 21u * (unsigned)c;
        for (unsigned j = 0; j < 21; j++) {
            if ((s->hemi_sky[c] >> j) & 1u)
                sky[(b + j) / 32] |= 1u << ((b + j) % 32);
            if ((s->hemi_ground[c] >> j) & 1u)
                gnd[(b + j) / 32] |= 1u << ((b + j) % 32);
        }
    }
    int o = 0;
    for (int i = 0; i < 5; i++) w[o++] = dirw[i];
    for (int i = 0; i < 6; i++) w[o++] = lw[i];
    w[o++] = hd[0]; w[o++] = hd[1];
    w[o++] = sky[0]; w[o++] = sky[1];
    w[o++] = gnd[0]; w[o++] = gnd[1];
    w[o++] = s->inv2f;
    w[o++] = s->width;
    w[o++] = s->height;
    w[o++] = s->bg;
    w[o++] = s->unlit_eyes & 1u;
    return 0;
}
