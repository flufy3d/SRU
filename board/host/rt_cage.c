/*
 * rt_cage.c — 运行时库动画的整数段（控制点更新、模板展开、视图变换、提交顺序、邻接表、打包）。
 * 接口见 sru_rt.h 的「动画」一节。（桩：待实现）
 */
#include "rt_internal.h"

int  sru_cage_create(const sru_asset_t *a, int threads, sru_cage_t **out) { (void)a; (void)threads; *out = NULL; return rt_fail("sru_cage 未实现"); }
void sru_cage_free(sru_cage_t *c) { (void)c; }
int  sru_cage_get_info(const sru_cage_t *c, sru_cage_info_t *info) { (void)c; (void)info; return rt_fail("未实现"); }
int sru_cage_update(sru_cage_t *c, const uint32_t *w, uint32_t ne, const int32_t *r, const int32_t *t, uint32_t nb, int16_t *o, uint32_t *s)
{ (void)c; (void)w; (void)ne; (void)r; (void)t; (void)nb; (void)o; (void)s; return rt_fail("未实现"); }
int sru_cage_stencils(sru_cage_t *c, const int16_t *cage, int32_t *o) { (void)c; (void)cage; (void)o; return rt_fail("未实现"); }
int sru_cage_view(sru_cage_t *c, const int32_t *x, uint32_t n, const int64_t v[16], int32_t *o) { (void)c; (void)x; (void)n; (void)v; (void)o; return rt_fail("未实现"); }
int sru_cage_order(sru_cage_t *c, const int32_t *x, uint32_t b, uint32_t *o) { (void)c; (void)x; (void)b; (void)o; return rt_fail("未实现"); }
int sru_cage_edges(sru_cage_t *c, const int32_t *x, uint32_t *e, uint8_t *f, uint32_t *k, uint32_t *n) { (void)c; (void)x; (void)e; (void)f; (void)k; (void)n; return rt_fail("未实现"); }
int sru_cage_patches(sru_cage_t *c, const int16_t *cage, const int64_t v[16], uint32_t b, uint8_t *o, uint32_t *n, sru_patch_timing_t *t)
{ (void)c; (void)cage; (void)v; (void)b; (void)o; (void)n; (void)t; return rt_fail("未实现"); }
