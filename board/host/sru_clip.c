/*
 * sru_clip.c — 片段回放：Motion State 片段 → 主机动画 → 板卡渲染 → 读回（M6.2）
 *
 * 只用运行时库（sru_rt.h）。每帧循环（双缓冲，主机算第 k 帧时板卡在渲第 k-1 帧）：
 *
 *   1. 浮点段 sru_skel_advance（Motion State → 权重 Q16 / 旋转 Q14 / 平移 Q20）
 *   2. 整数段 sru_cage_update + sru_cage_patches，根面片表直接写进槽 k%2 的 DMA 缓冲
 *   3. 根面片表 DMA 进 A 路槽 k%2（板卡此时在读槽 (k-1)%2）
 *   4. 等第 k-1 帧完成 → 启动第 k 帧（帧槽 k%2）
 *   5. 读回第 k-1 帧（帧槽 (k-1)%2，第 k 帧写的是另一个槽）；要存的帧写成文件
 *
 * 每帧的各段主机耗时写进 <out>/timing.csv；第 k 帧的量化输入（权重 / 旋转 / 平移）写进
 * <out>/inputs.bin，期望帧由 Python 金模型用同一份输入离线渲染（tools/board_clip.py）。
 *
 * 机位（相机寄存器、视图矩阵、着色配置、开关）由 tools/board_clip.py 从金模型导出成 JSON
 * （--shot），这里不做浮点相机量化。
 *
 * 用法：
 *   sru_clip --asset A.sru --clip C.motion.json --shot shot.json --out DIR
 *            [--save 0,15,30] [--frames N] [--warmup 120] [--threads N] [--no-board]
 *            [--dump-patches] [--timeout SEC]
 * 返回 0 成功；2 用法；3 资产 / 设备 / 核心错误。
 */
#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bar_access.h"
#include "sru_rt.h"
#include "third_party/cjson/cJSON.h"

#define MAX_SAVE 1024

typedef struct {
    const char *asset, *clip, *shot, *out;
    uint32_t    save[MAX_SAVE];
    unsigned    nsave;
    int         frames, warmup, threads, no_board, dump_patches;
    double      timeout;
} opts_t;

static int die(const char *what)
{
    fprintf(stderr, "sru_clip: %s：%s\n", what, sru_rt_last_error());
    return 3;
}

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
        fprintf(stderr, "sru_clip: 机位文件缺少数值 %s\n", k);
        return -1;
    }
    *v = x->valuedouble;
    return 0;
}

/* 机位 JSON → 每帧参数与视图矩阵。 */
static int load_shot(const char *path, sru_frame_cfg_t *f, int64_t view[16], uint32_t *buckets)
{
    char *txt = read_text(path);
    if (!txt) {
        fprintf(stderr, "sru_clip: 读不了机位文件 %s\n", path);
        return -1;
    }
    cJSON *j = cJSON_Parse(txt);
    free(txt);
    if (!j) {
        fprintf(stderr, "sru_clip: 机位文件 %s 不是 JSON\n", path);
        return -1;
    }
    int rc = -1;
    const cJSON *cam = cJSON_GetObjectItemCaseSensitive(j, "camera");
    const cJSON *sh = cJSON_GetObjectItemCaseSensitive(j, "shade");
    const cJSON *vw = cJSON_GetObjectItemCaseSensitive(j, "view");
    if (!cJSON_IsObject(cam) || !cJSON_IsObject(sh) || !cJSON_IsArray(vw) ||
        cJSON_GetArraySize(vw) != 16) {
        fprintf(stderr, "sru_clip: 机位文件要有 camera / shade / view[16]\n");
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

static int parse_list(const char *s, opts_t *o)
{
    while (*s) {
        char *end;
        unsigned long v = strtoul(s, &end, 10);
        if (end == s || o->nsave >= MAX_SAVE)
            return -1;
        o->save[o->nsave++] = (uint32_t)v;
        s = *end == ',' ? end + 1 : end;
        if (*end && *end != ',')
            return -1;
    }
    return 0;
}

static int wanted(const opts_t *o, uint32_t k)
{
    for (unsigned i = 0; i < o->nsave; i++)
        if (o->save[i] == k)
            return 1;
    return 0;
}

static int write_file(const char *dir, const char *fmt, uint32_t k, const void *p, size_t n)
{
    char path[1024], name[64];
    snprintf(name, sizeof(name), fmt, (unsigned)k);
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(p, 1, n, f) != n) {
        if (f)
            fclose(f);
        fprintf(stderr, "sru_clip: 写不了 %s\n", path);
        return -1;
    }
    fclose(f);
    return 0;
}

static void usage(void)
{
    fprintf(stderr,
            "用法：sru_clip --asset A.sru --clip C.motion.json --shot shot.json --out DIR\n"
            "              [--save 0,15,30] [--frames N] [--warmup 120] [--threads N]\n"
            "              [--no-board] [--dump-patches] [--timeout SEC]\n");
}

int main(int argc, char **argv)
{
    opts_t o;
    memset(&o, 0, sizeof(o));
    o.frames = -1;
    o.warmup = 120;
    o.timeout = 10.0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--no-board")) { o.no_board = 1; continue; }
        if (!strcmp(a, "--dump-patches")) { o.dump_patches = 1; continue; }
        if (!v) { usage(); return 2; }
        if (!strcmp(a, "--asset")) o.asset = v;
        else if (!strcmp(a, "--clip")) o.clip = v;
        else if (!strcmp(a, "--shot")) o.shot = v;
        else if (!strcmp(a, "--out")) o.out = v;
        else if (!strcmp(a, "--frames")) o.frames = atoi(v);
        else if (!strcmp(a, "--warmup")) o.warmup = atoi(v);
        else if (!strcmp(a, "--threads")) o.threads = atoi(v);
        else if (!strcmp(a, "--timeout")) o.timeout = atof(v);
        else if (!strcmp(a, "--save")) { if (parse_list(v, &o)) { usage(); return 2; } }
        else { usage(); return 2; }
        i++;
    }
    if (!o.asset || !o.clip || !o.shot || !o.out) {
        usage();
        return 2;
    }

    sru_frame_cfg_t fc;
    int64_t view[16];
    uint32_t buckets = 64;
    if (load_shot(o.shot, &fc, view, &buckets))
        return 2;

    double t0 = plat_now();
    sru_asset_t *asset = NULL;
    if (sru_asset_load(o.asset, &asset))
        return die("读资产");
    sru_skel_t *skel = NULL;
    sru_cage_t *cage = NULL;
    sru_clip_t *clip = NULL;
    if (sru_skel_create(asset, &skel))
        return die("建骨架");
    if (sru_cage_create(asset, o.threads, &cage))
        return die("建控制笼");
    if (sru_clip_load(o.clip, &clip))
        return die("读片段");
    sru_skel_info_t si;
    sru_cage_info_t ci;
    sru_skel_get_info(skel, &si);
    sru_cage_get_info(cage, &ci);
    if (si.num_expr != ci.num_expr || si.num_bones < ci.num_bones) {
        fprintf(stderr, "sru_clip: 骨架（%u 表情 / %u 骨）与控制笼（%u / %u）不配\n", si.num_expr,
                si.num_bones, ci.num_expr, ci.num_bones);
        return 3;
    }
    uint32_t nframes = sru_clip_frames(clip);
    if (o.frames >= 0 && (uint32_t)o.frames < nframes)
        nframes = (uint32_t)o.frames;
    double dt = 1.0 / sru_clip_fps(clip);
    uint32_t P = ci.num_patches;

    uint32_t *w = calloc(si.num_expr ? si.num_expr : 1, sizeof(uint32_t));
    int32_t *rot = calloc((size_t)si.num_bones * 9, sizeof(int32_t));
    int32_t *tr = calloc((size_t)si.num_bones * 3, sizeof(int32_t));
    int16_t *cg = calloc((size_t)ci.num_ctrl * 3, sizeof(int16_t));
    uint8_t *local_patch[2] = { NULL, NULL };
    if (!w || !rot || !tr || !cg)
        return die("内存不足");

    sru_dev_t *dev = NULL;
    sru_asset_cfg_t acfg;
    if (!o.no_board) {
        if (sru_dev_open(&dev))
            return die("打开设备");
        if (sru_dev_load_asset(dev, asset, SRU_TEX_BASE, &acfg))
            return die("装资产");
        fc.asset = acfg;
        if (sru_dev_set_frame(dev, &fc, 1))
            return die("写每帧参数");
    } else {
        for (int s = 0; s < 2; s++) {
            local_patch[s] = malloc((size_t)P * SRU_PATCH_BYTES);
            if (!local_patch[s])
                return die("内存不足");
        }
    }
    double t_setup = plat_now() - t0;

    char path[1024];
    snprintf(path, sizeof(path), "%s/timing.csv", o.out);
    FILE *csv = fopen(path, "w");
    snprintf(path, sizeof(path), "%s/inputs.bin", o.out);
    FILE *inp = fopen(path, "wb");
    if (!csv || !inp) {
        fprintf(stderr, "sru_clip: 输出目录 %s 写不了\n", o.out);
        return 2;
    }
    fprintf(csv, "frame,skel_ms,update_ms,stencils_ms,view_ms,order_ms,edges_ms,pack_ms,"
                 "h2d_ms,wait_ms,read_ms,host_ms,frame_cycles,status\n");
    /* inputs.bin：头（魔数、帧数、表情数、骨数），然后每帧 weights / rot / trans。 */
    uint32_t hdr[4] = { 0x31504E49u /* "INP1" */, nframes, si.num_expr, si.num_bones };
    fwrite(hdr, sizeof(hdr), 1, inp);

    /* 预热：与 tools/render_clip.py::control_frames 相同，用第一帧推进 warmup 次 1/60 s。 */
    sru_motion_t m;
    if (sru_clip_frame(clip, 0, &m))
        return die("取片段第 0 帧");
    for (int i = 0; i < o.warmup; i++)
        if (sru_skel_advance(skel, &m, 1.0 / 60.0, 1, NULL, NULL, NULL))
            return die("预热");

    /* 每帧一行：0 skel 1 update 2 stencils 3 view 4 order 5 edges 6 pack 7 h2d
     * 8 wait（等这一帧完成）9 read（读回这一帧）10 host（这一轮循环的主机时间）。 */
    double (*rows)[11] = calloc(nframes ? nframes : 1, sizeof(*rows));
    uint32_t *cyc = calloc(nframes ? nframes : 1, sizeof(uint32_t));
    uint32_t *sts = calloc(nframes ? nframes : 1, sizeof(uint32_t));
    if (!rows || !cyc || !sts)
        return die("内存不足");
    int pending = 0;                /* 有一帧在板上渲 */
    uint32_t pend_k = 0;
    int rc = 0, bad_status = 0;
    sru_frame_stats_t st;
    double t_loop = plat_now();
    for (uint32_t k = 0; k <= nframes; k++) {
        int slot = (int)(k & 1u);
        double h0 = plat_now();
        if (k < nframes) {
            double *row = rows[k];
            if (sru_clip_frame(clip, k, &m))
                return die("取片段帧");
            double a = plat_now();
            if (sru_skel_advance(skel, &m, dt, 1, w, rot, tr))
                return die("浮点段");
            double b = plat_now();
            uint32_t sat = 0;
            if (sru_cage_update(cage, w, si.num_expr, rot, tr, si.num_bones, cg, &sat))
                return die("控制点更新");
            double c = plat_now();
            uint8_t *buf = o.no_board ? local_patch[slot] : sru_dev_patch_buf(dev, slot);
            uint32_t count = 0;
            sru_patch_timing_t pt;
            if (sru_cage_patches(cage, cg, view, buckets, buf, &count, &pt))
                return die("根面片表");
            row[0] = (b - a) * 1e3;
            row[1] = (c - b) * 1e3;
            row[2] = pt.stencils_s * 1e3;
            row[3] = pt.view_s * 1e3;
            row[4] = pt.order_s * 1e3;
            row[5] = pt.edges_s * 1e3;
            row[6] = pt.pack_s * 1e3;
            fwrite(w, sizeof(uint32_t), si.num_expr, inp);
            fwrite(rot, sizeof(int32_t), (size_t)si.num_bones * 9, inp);
            fwrite(tr, sizeof(int32_t), (size_t)si.num_bones * 3, inp);
            if (o.dump_patches && wanted(&o, k) &&
                write_file(o.out, "patches_%04u.bin", k, buf, (size_t)count * SRU_PATCH_BYTES))
                return 2;
            if (!o.no_board) {
                double d = plat_now();
                if (sru_dev_submit_patches(dev, slot, count))
                    return die("送根面片表");
                row[7] = (plat_now() - d) * 1e3;
            }
        }
        if (pending) {
            /* 等第 pend_k 帧完成，马上启动第 k 帧（另一个槽），再读回第 pend_k 帧。 */
            double e = plat_now();
            if (sru_dev_wait(dev, o.timeout, &st)) {
                fprintf(stderr, "sru_clip: 第 %u 帧：%s\n", pend_k, sru_rt_last_error());
                bad_status++;
                rc = 3;
            }
            rows[pend_k][8] = (plat_now() - e) * 1e3;
            cyc[pend_k] = st.frame_cycles;
            sts[pend_k] = st.status;
        }
        if (k < nframes && !o.no_board && sru_dev_start(dev, slot, P, slot))
            return die("启动");
        if (pending) {
            double r = plat_now();
            if (wanted(&o, pend_k)) {
                const uint8_t *fb = sru_dev_read_frame(dev, (int)(pend_k & 1u), fc.cam.width,
                                                       fc.cam.height);
                if (!fb)
                    return die("读帧");
                if (write_file(o.out, "frame_%04u.bin", pend_k, fb,
                               SRU_FRAME_BYTES(fc.cam.width, fc.cam.height)))
                    return 2;
            }
            rows[pend_k][9] = (plat_now() - r) * 1e3;
        }
        if (k < nframes)
            rows[k][10] = (plat_now() - h0) * 1e3;
        pending = (!o.no_board && k < nframes);
        pend_k = k;
    }
    double wall = plat_now() - t_loop;
    double sum[11] = { 0 };
    for (uint32_t k = 0; k < nframes; k++) {
        fprintf(csv, "%u", k);
        for (int i = 0; i < 11; i++) {
            fprintf(csv, ",%.3f", rows[k][i]);
            sum[i] += rows[k][i];
        }
        fprintf(csv, ",%u,0x%08X\n", cyc[k], sts[k]);
    }
    fclose(csv);
    fclose(inp);
    static const char *names[11] = { "skel", "update", "stencils", "view", "order", "edges",
                                     "pack", "h2d", "wait", "read", "host" };
    printf("CLIP frames=%u setup=%.1fms wall=%.1fms (%.1f fps) threads=%u bad_status=%d\n",
           nframes, t_setup * 1e3, wall * 1e3, wall > 0 ? nframes / wall : 0.0, ci.threads,
           bad_status);
    printf("CLIP_MEAN_MS");
    for (int i = 0; i < 11; i++)
        printf(" %s=%.3f", names[i], sum[i] / (nframes ? nframes : 1));
    printf("\n");
    free(rows); free(cyc); free(sts);
    free(w); free(rot); free(tr); free(cg);
    free(local_patch[0]); free(local_patch[1]);
    sru_clip_free(clip);
    sru_cage_free(cage);
    sru_skel_free(skel);
    sru_asset_free(asset);
    if (dev)
        sru_dev_close(dev);
    return rc;
}
