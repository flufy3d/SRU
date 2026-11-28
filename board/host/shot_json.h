/*
 * shot_json.h — 机位 JSON → 每帧参数、视图矩阵、深度桶数（tools/board_clip.py::shot 的格式）。
 */
#ifndef SHOT_JSON_H
#define SHOT_JSON_H

#include <stdint.h>

#include "sru_rt.h"

/* 0 成功；失败时已往 stderr 打印原因。 */
int sru_load_shot(const char *path, sru_frame_cfg_t *f, int64_t view[16], uint32_t *buckets);
/* 机位文件里可选的 eye / target（浮点，世界坐标）；有就填并返回 0，没有返回 -1、不改输出。 */
int sru_load_shot_orbit(const char *path, double eye[3], double target[3]);

#endif
