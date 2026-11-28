/*
 * rt_skel.c — 运行时库动画的浮点段（姿态、摇摆骨骼、表情权重、片段）。
 * 接口见 sru_rt.h 的「动画」一节。（桩：待实现）
 */
#include "rt_internal.h"

int  sru_skel_create(const sru_asset_t *a, sru_skel_t **out) { (void)a; *out = NULL; return rt_fail("sru_skel 未实现"); }
void sru_skel_free(sru_skel_t *s) { (void)s; }
int  sru_skel_get_info(const sru_skel_t *s, sru_skel_info_t *info) { (void)s; (void)info; return rt_fail("未实现"); }
int  sru_skel_reset(sru_skel_t *s) { (void)s; return rt_fail("未实现"); }
int  sru_skel_advance(sru_skel_t *s, const sru_motion_t *m, double dt, int use_spring,
                      uint32_t *w, int32_t *r, int32_t *t)
{ (void)s; (void)m; (void)dt; (void)use_spring; (void)w; (void)r; (void)t; return rt_fail("未实现"); }
int  sru_skel_tails(const sru_skel_t *s, double *xyz, uint32_t n) { (void)s; (void)xyz; (void)n; return rt_fail("未实现"); }
int  sru_skel_skin_float(const sru_skel_t *s, double *m, uint32_t n) { (void)s; (void)m; (void)n; return rt_fail("未实现"); }
int      sru_clip_load(const char *path, sru_clip_t **out) { (void)path; *out = NULL; return rt_fail("未实现"); }
void     sru_clip_free(sru_clip_t *c) { (void)c; }
uint32_t sru_clip_frames(const sru_clip_t *c) { (void)c; return 0; }
double   sru_clip_fps(const sru_clip_t *c) { (void)c; return 0.0; }
int      sru_clip_frame(const sru_clip_t *c, uint32_t i, sru_motion_t *m) { (void)c; (void)i; (void)m; return rt_fail("未实现"); }
