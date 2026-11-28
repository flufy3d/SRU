/*
 * shot_json.c — 读机位 JSON（tools/board_clip.py::shot 导出），sru_clip 与 sru_live 共用。
 * 从 sru_clip.c 挪出来，内容不变。
 */
#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "shot_json.h"
#include "third_party/cjson/cJSON.h"

static char *read_text(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    rewind(f);
    char *s = malloc((size_t)n + 1);
    if (s && fread(s, 1, (size_t)n, f) != (size_t)n) {
        free(s);
        s = NULL;
    }
    if (s)
        s[n] = '\0';
    fclose(f);
    return s;
}

static int jget(const cJSON *o, const char *k, double *v)
{
    const cJSON *x = cJSON_GetObjectItemCaseSensitive(o, k);
    if (!cJSON_IsNumber(x)) {
        fprintf(stderr, "机位文件缺少数值 %s\n", k);
        return -1;
    }
    *v = x->valuedouble;
    return 0;
}

/* 机位 JSON → 每帧参数与视图矩阵。 */
int sru_load_shot(const char *path, sru_frame_cfg_t *f, int64_t view[16], uint32_t *buckets)
{
    char *txt = read_text(path);
    if (!txt) {
        fprintf(stderr, "读不了机位文件 %s\n", path);
        return -1;
    }
    cJSON *j = cJSON_Parse(txt);
    free(txt);
    if (!j) {
        fprintf(stderr, "机位文件 %s 不是 JSON\n", path);
        return -1;
    }
    int rc = -1;
    const cJSON *cam = cJSON_GetObjectItemCaseSensitive(j, "camera");
    const cJSON *sh = cJSON_GetObjectItemCaseSensitive(j, "shade");
    const cJSON *vw = cJSON_GetObjectItemCaseSensitive(j, "view");
    if (!cJSON_IsObject(cam) || !cJSON_IsObject(sh) || !cJSON_IsArray(vw) ||
        cJSON_GetArraySize(vw) != 16) {
        fprintf(stderr, "机位文件要有 camera / shade / view[16]\n");
        goto out;
    }
    memset(f, 0, sizeof(*f));
    {
        double v;
        if (jget(cam, "focal", &v))
            goto out;
        f->cam.focal = (uint32_t)v;
        if (jget(cam, "near16", &v))
            goto out;
        f->cam.near16 = (uint32_t)v;
        if (jget(cam, "near16_ctrl", &v))
            goto out;
        f->cam.near16_ctrl = (uint32_t)v;
        if (jget(cam, "width", &v))
            goto out;
        f->cam.width = (uint32_t)v;
        if (jget(cam, "height", &v))
            goto out;
        f->cam.height = (uint32_t)v;
        if (jget(cam, "g_q4", &v))
            goto out;
        f->cam.g_q4 = (uint32_t)v;
        if (jget(cam, "bspline", &v))
            goto out;
        f->cam.bspline = (uint32_t)v;
        if (jget(j, "switches", &v))
            goto out;
        f->switches = (uint32_t)v;
        if (jget(j, "gbuf_base", &v))
            goto out;
        f->gbuf_base = (uint32_t)v;
        if (jget(j, "buckets", &v))
            goto out;
        *buckets = (uint32_t)v;
        for (int i = 0; i < 16; i++)
            view[i] = (int64_t)cJSON_GetArrayItem(vw, i)->valuedouble;
        static const char *ax = "xyz";
        char k[16];
        for (int i = 0; i < 3; i++) {
            for (int a = 0; a < 3; a++) {
                snprintf(k, sizeof(k), "l%d%c", i, ax[a]);
                if (jget(sh, k, &v)) goto out;
                f->shade.light_dir[i][a] = (int32_t)v;
                snprintf(k, sizeof(k), "w_%d_%d", i, a);
                if (jget(sh, k, &v)) goto out;
                f->shade.light_w[i][a] = (uint32_t)v;
            }
        }
        static const char *hn[3] = { "hx", "hy", "hz" };
        static const char *sn[3] = { "sky_r", "sky_g", "sky_b" };
        static const char *gn[3] = { "gnd_r", "gnd_g", "gnd_b" };
        for (int a = 0; a < 3; a++) {
            if (jget(sh, hn[a], &v))
                goto out;
            f->shade.hemi_dir[a] = (int32_t)v;
            if (jget(sh, sn[a], &v))
                goto out;
            f->shade.hemi_sky[a] = (uint32_t)v;
            if (jget(sh, gn[a], &v))
                goto out;
            f->shade.hemi_ground[a] = (uint32_t)v;
        }
        if (jget(sh, "inv2f", &v))
            goto out;
        f->shade.inv2f = (uint32_t)v;
        if (jget(sh, "width", &v))
            goto out;
        f->shade.width = (uint32_t)v;
        if (jget(sh, "height", &v))
            goto out;
        f->shade.height = (uint32_t)v;
        if (jget(sh, "bg", &v))
            goto out;
        f->shade.bg = (uint32_t)v;
        if (jget(sh, "unlit_eyes", &v))
            goto out;
        f->shade.unlit_eyes = (uint32_t)v;
    }
    rc = 0;
out:
    cJSON_Delete(j);
    return rc;
}

int sru_load_shot_orbit(const char *path, double eye[3], double target[3])
{
    char *txt = read_text(path);
    if (!txt)
        return -1;
    cJSON *j = cJSON_Parse(txt);
    free(txt);
    if (!j)
        return -1;
    int rc = -1;
    const cJSON *e = cJSON_GetObjectItemCaseSensitive(j, "eye");
    const cJSON *t = cJSON_GetObjectItemCaseSensitive(j, "target");
    if (cJSON_IsArray(e) && cJSON_IsArray(t) && cJSON_GetArraySize(e) == 3 &&
        cJSON_GetArraySize(t) == 3) {
        for (int i = 0; i < 3; i++) {
            eye[i] = cJSON_GetArrayItem(e, i)->valuedouble;
            target[i] = cJSON_GetArrayItem(t, i)->valuedouble;
        }
        rc = 0;
    }
    cJSON_Delete(j);
    return rc;
}
