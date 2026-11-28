/*
 * rt_internal.h — 运行时库内部的数据结构与小工具（不对外）。
 */
#ifndef RT_INTERNAL_H
#define RT_INTERNAL_H

#include <stdint.h>

#include "sru_rt.h"

struct cJSON;

/* 解析后的 .sru（字段对应 sru/asset/format.py 的 SruAsset）。 */
struct sru_asset {
    uint32_t format_version;
    uint32_t ctrl_frac_bits, ctrl_coord_bits, skin_weight_frac;
    uint32_t num_ctrl, num_patches;
    int16_t *ctrl;                  /* num_ctrl × 3 */

    uint32_t patch_mode;            /* 0 / 1 / 2 */
    uint16_t *patch_idx;            /* mode 0：P × 16 */
    uint8_t  *patch_basis;          /* mode 0：P */
    uint32_t *nb_off;               /* mode 1/2：P + 1 */
    uint16_t *nb;                   /* 邻域笼顶点 */
    uint16_t *row_tmpl;             /* P × 16 行模板号 */
    uint32_t *loc_off;              /* mode 1：P × 16 + 1 */
    uint8_t  *loc;                  /* mode 1：行局部索引 */
    uint16_t *patch_material;
    uint8_t  *double_sided, *patch_flip;
    int16_t  *tex_slot, *max_disp;

    uint32_t n_tmpl, stencil_frac_bits;
    uint32_t *st_off;               /* n_tmpl + 1 */
    int16_t  *st_w;                 /* Q14 权重 */
    uint8_t  *st_slot;              /* mode 2：规范角色 slot */

    int       has_bake, bake_color_bc1;
    uint8_t  *lv_c, *lv_d, *bflags;
    int32_t  *bstep;
    uint64_t *disp_off, *color_off, *alpha_off;     /* P + 1，常数块只占 1 项（alpha 常数占 0） */
    uint8_t  *disp_pool, *alpha_pool;
    uint16_t *color_pool;           /* 已解成 RGB565 */

    int       has_disp_edge;
    uint32_t  de_P, de_E, de_Lmax, de_V;
    int32_t  *de_eid;               /* P × 4 */
    uint8_t  *de_flip, *de_pin;     /* P × 4 */
    uint8_t  *de_deg;               /* P */
    int32_t  *de_corner;            /* P × 4 */
    uint16_t *de_len;               /* E */
    int32_t  *de_estep;             /* E */
    uint8_t  *de_cols;              /* E × Lmax */
    int32_t  *de_vstep;             /* V */
    uint8_t  *de_vdisp;             /* V */

    struct cJSON *j_material, *j_skin, *j_expr, *j_spring, *j_meta;
};

int  rt_fail(const char *fmt, ...);
void rt_clear_error(void);
int  rt_pack_mat_row(const struct cJSON *runtime, uint32_t row[SRU_MAT_WORDS]);

#endif
