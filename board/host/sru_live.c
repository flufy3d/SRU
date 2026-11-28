/*
 * sru_live.c — 端到端实时程序：面捕 UDP → 主机动画 → 板卡渲染 → 每帧读回 → GDI 窗口（M6.3）
 *
 * 计划书已定事项第 62–64 条。只用运行时库（sru_rt.h）与 Win32 GDI，不调 GPU。
 * 每帧循环与 sru_clip.c 相同（双缓冲，主机算第 k 帧时板卡在渲第 k-1 帧），区别：
 *   - 输入是收包线程里的最新一包（sru_face_rx_*），没收到包时用全零（中性）表情；
 *   - 浮点段按实际墙钟间隔推进（夹在 [0, 0.1] s，摇摆骨骼内部再按 1/60 s 子步）；
 *   - 不限帧率：板卡一画完就启动下一帧（已定事项第 63 条）；
 *   - 每一帧都读回、算 CRC32、贴进窗口；
 *   - 每隔 --save-every 秒存一帧（frame_NNNN.bin，按存的顺序编号）与它的量化输入
 *     （inputs.bin 只含存下的帧，格式同 sru_clip），saved.csv 记编号 → 帧号，
 *     期望帧由 tools/board_live.py 走 tools/board_clip.py 的 Python 金模型离线渲染。
 *
 * 输出目录：
 *   frames.csv   每帧一行（包序号、发送 / 收到 / 开始 / 显示的 Unix 毫秒、各段耗时、帧拍数、STATUS、CRC）
 *   monitor.csv  每 10 s 一行（芯片温度、本进程 CPU 占用（核数）、收包统计）
 *   summary.txt  结束时的汇总（同时打印到标准输出）
 *
 * 鼠标视角（已定事项第 68 条）：左键拖动绕目标点转、右键拖动平移、滚轮缩放、R 复位、Esc 退出。
 * 每帧在 C 里算整数视图矩阵与视图空间灯光（rt_camera.c）；视角变了就在启动该帧之前重写每帧参数。
 * 存帧时另写 camera_NNNN.json（那一帧的视图矩阵与灯光方向），金模型用它们复算。
 *
 * 用法：
 *   sru_live --asset A.sru --shot shot.json --out DIR [--seconds S] [--save-every 60]
 *            [--bind 127.0.0.1] [--port 49983] [--protocol auto|livelink|livelink-mh|ifacialmocap]
 *            [--threads N] [--timeout SEC] [--warmup 120] [--scale N] [--no-window] [--no-board]
 * 返回 0 成功；2 用法；3 资产 / 设备 / 核心错误（含任何一帧等待失败）。
 */
#define _CRT_SECURE_NO_WARNINGS
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <windows.h>

#include "bar_access.h"
#include "shot_json.h"
#include "sru_rt.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define REG_TEMP 0x0050u              /* profiles/sru_shell.ini 的 regs.temp */

typedef struct {
    const char *asset, *shot, *out, *bind;
    int         port, protocol, threads, warmup, scale, no_window, no_board;
    double      seconds, save_every, timeout;
} opts_t;

/* 一帧在两个循环之间要带着走的记录（按槽存）。 */
typedef struct {
    uint32_t k;
    int      has_pkt;
    int64_t  seq;
    double   sent_ms, recv_ms, start_ms;
    double   skel, update, stencils, view, order, edges, pack, h2d;
} rec_t;

static volatile int g_quit;
static const uint8_t *g_last_fb;
static BITMAPINFO g_bi;
static int g_w, g_h, g_scale = 1;

/* 鼠标视角（已定事项第 68 条）：左键转、右键平移、滚轮缩放、R 复位。只在主线程的消息泵里改。 */
static sru_orbit_t g_orbit, g_orbit0;
static int    g_orbit_on;             /* 机位文件的视图矩阵与初始轨道参数一致时才开 */
static double g_focal = 1120.0;       /* 平移：一像素对应 distance / focal 米 */
static int    g_drag;                 /* 0 无 / 1 左键转 / 2 右键平移 */
static int    g_mx, g_my;

#define ORBIT_DEG_PER_PX 0.5
#define ORBIT_PITCH_MAX  85.0
#define ORBIT_DIST_MIN   0.3
#define ORBIT_DIST_MAX   6.0

static void orbit_drag(int dx, int dy)
{
    if (g_drag == 1) {
        g_orbit.yaw_deg -= dx * ORBIT_DEG_PER_PX;
        g_orbit.yaw_deg = fmod(g_orbit.yaw_deg, 360.0);
        g_orbit.pitch_deg += dy * ORBIT_DEG_PER_PX;
        if (g_orbit.pitch_deg > ORBIT_PITCH_MAX) g_orbit.pitch_deg = ORBIT_PITCH_MAX;
        if (g_orbit.pitch_deg < -ORBIT_PITCH_MAX) g_orbit.pitch_deg = -ORBIT_PITCH_MAX;
    } else if (g_drag == 2) {
        /* 目标点沿屏幕右 / 上方向移动，一像素 = distance / focal 米（目标点处的像素尺寸）。 */
        double y = g_orbit.yaw_deg * (M_PI / 180.0), p = g_orbit.pitch_deg * (M_PI / 180.0);
        double right[3] = { cos(y), 0.0, -sin(y) };
        double up[3] = { -sin(p) * sin(y), cos(p), -sin(p) * cos(y) };
        double k = g_orbit.distance / g_focal;
        for (int i = 0; i < 3; i++)
            g_orbit.target[i] += (-dx * right[i] + dy * up[i]) * k;
    }
}

static void orbit_wheel(int delta)
{
    g_orbit.distance *= pow(0.9, delta / 120.0);
    if (g_orbit.distance < ORBIT_DIST_MIN) g_orbit.distance = ORBIT_DIST_MIN;
    if (g_orbit.distance > ORBIT_DIST_MAX) g_orbit.distance = ORBIT_DIST_MAX;
}

static int die(const char *what)
{
    fprintf(stderr, "sru_live: %s：%s\n", what, sru_rt_last_error());
    return 3;
}

static uint32_t crc_tab[256];

static void crc_init(void)
{
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++)
            c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        crc_tab[i] = c;
    }
}

static uint32_t crc32_buf(const uint8_t *p, size_t n)
{
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++)
        c = crc_tab[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

static void blit(HDC dc)
{
    if (!g_last_fb)
        return;
    if (g_scale == 1)
        SetDIBitsToDevice(dc, 0, 0, (DWORD)g_w, (DWORD)g_h, 0, 0, 0, (UINT)g_h, g_last_fb, &g_bi,
                          DIB_RGB_COLORS);
    else
        StretchDIBits(dc, 0, 0, g_w * g_scale, g_h * g_scale, 0, 0, g_w, g_h, g_last_fb, &g_bi,
                      DIB_RGB_COLORS, SRCCOPY);
}

static LRESULT CALLBACK wndproc(HWND h, UINT msg, WPARAM wp, LPARAM lp)
{
    switch (msg) {
    case WM_CLOSE:
        g_quit = 1;
        return 0;
    case WM_PAINT: {
        PAINTSTRUCT ps;
        HDC dc = BeginPaint(h, &ps);
        blit(dc);
        EndPaint(h, &ps);
        return 0;
    }
    case WM_KEYDOWN:
        if (wp == VK_ESCAPE)
            g_quit = 1;
        else if (wp == 'R')
            g_orbit = g_orbit0;
        return 0;
    case WM_LBUTTONDOWN:
    case WM_RBUTTONDOWN:
        if (g_orbit_on) {
            g_drag = msg == WM_LBUTTONDOWN ? 1 : 2;
            g_mx = (short)LOWORD(lp);
            g_my = (short)HIWORD(lp);
            SetCapture(h);
        }
        return 0;
    case WM_LBUTTONUP:
    case WM_RBUTTONUP:
        g_drag = 0;
        ReleaseCapture();
        return 0;
    case WM_CAPTURECHANGED:
        g_drag = 0;
        return 0;
    case WM_MOUSEMOVE:
        if (g_drag) {
            int x = (short)LOWORD(lp), y = (short)HIWORD(lp);
            orbit_drag(x - g_mx, y - g_my);
            g_mx = x;
            g_my = y;
        }
        return 0;
    case WM_MOUSEWHEEL:
        if (g_orbit_on)
            orbit_wheel(GET_WHEEL_DELTA_WPARAM(wp));
        return 0;
    default:
        return DefWindowProcW(h, msg, wp, lp);
    }
}

static HWND make_window(int w, int h, int scale)
{
    WNDCLASSW wc;
    memset(&wc, 0, sizeof(wc));
    wc.lpfnWndProc = wndproc;
    wc.hInstance = GetModuleHandleW(NULL);
    wc.hCursor = LoadCursor(NULL, IDC_ARROW);
    wc.lpszClassName = L"sru_live";
    RegisterClassW(&wc);
    RECT r = { 0, 0, w * scale, h * scale };
    DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    AdjustWindowRect(&r, style, FALSE);
    HWND hw = CreateWindowW(L"sru_live", L"SRU live", style | WS_VISIBLE, CW_USEDEFAULT,
                            CW_USEDEFAULT, r.right - r.left, r.bottom - r.top, NULL, NULL,
                            wc.hInstance, NULL);
    return hw;
}

static void pump(void)
{
    MSG m;
    while (PeekMessageW(&m, NULL, 0, 0, PM_REMOVE)) {
        TranslateMessage(&m);
        DispatchMessageW(&m);
    }
}

static double proc_cpu_s(void)
{
    FILETIME c, e, k, u;
    if (!GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u))
        return 0.0;
    uint64_t kk = (uint64_t)k.dwHighDateTime << 32 | k.dwLowDateTime;
    uint64_t uu = (uint64_t)u.dwHighDateTime << 32 | u.dwLowDateTime;
    return (double)(kk + uu) * 1e-7;
}

static int motion_finite(const sru_motion_t *m)
{
    for (int i = 0; i < SRU_MOTION_DIMS; i++)
        if (!isfinite(m->dims[i]))
            return 0;
    return 1;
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
        fprintf(stderr, "sru_live: 写不了 %s\n", path);
        return -1;
    }
    fclose(f);
    return 0;
}

/* 存帧时这一帧的相机（整数视图矩阵与视图空间灯光方向），金模型直接用它们复算。 */
static int write_camera(const char *dir, uint32_t k, const int64_t view[16], const sru_shade_t *sh)
{
    char path[1024];
    snprintf(path, sizeof(path), "%s/camera_%04u.json", dir, (unsigned)k);
    FILE *f = fopen(path, "w");
    if (!f) {
        fprintf(stderr, "sru_live: 写不了 %s\n", path);
        return -1;
    }
    fprintf(f, "{\"view\": [");
    for (int i = 0; i < 16; i++)
        fprintf(f, "%s%lld", i ? ", " : "", (long long)view[i]);
    fprintf(f, "],\n \"shade\": {");
    static const char *ax = "xyz";
    for (int i = 0; i < 3; i++)
        for (int a = 0; a < 3; a++)
            fprintf(f, "\"l%d%c\": %d, ", i, ax[a], (int)sh->light_dir[i][a]);
    fprintf(f, "\"hx\": %d, \"hy\": %d, \"hz\": %d}}\n", (int)sh->hemi_dir[0],
            (int)sh->hemi_dir[1], (int)sh->hemi_dir[2]);
    fclose(f);
    return 0;
}

static int cmp_dbl(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double pct(double *v, size_t n, double p)
{
    if (!n)
        return 0.0;
    size_t i = (size_t)(p * (double)(n - 1) + 0.5);
    return v[i < n ? i : n - 1];
}

static void usage(void)
{
    fprintf(stderr,
            "用法：sru_live --asset A.sru --shot shot.json --out DIR [--seconds S] [--save-every 60]\n"
            "              [--bind 127.0.0.1] [--port 49983] [--protocol auto|livelink|livelink-mh|ifacialmocap]\n"
            "              [--threads N] [--timeout SEC] [--warmup 120] [--scale N]\n"
            "              [--no-window] [--no-board]\n");
}

int main(int argc, char **argv)
{
    opts_t o;
    memset(&o, 0, sizeof(o));
    o.bind = "127.0.0.1";
    o.port = SRU_IFACIALMOCAP_PORT;
    o.protocol = SRU_FACE_AUTO;
    o.warmup = 120;
    o.scale = 1;
    o.save_every = 60.0;
    o.timeout = 10.0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--no-window")) { o.no_window = 1; continue; }
        if (!strcmp(a, "--no-board")) { o.no_board = 1; continue; }
        if (!v) { usage(); return 2; }
        if (!strcmp(a, "--asset")) o.asset = v;
        else if (!strcmp(a, "--shot")) o.shot = v;
        else if (!strcmp(a, "--out")) o.out = v;
        else if (!strcmp(a, "--bind")) o.bind = v;
        else if (!strcmp(a, "--port")) o.port = atoi(v);
        else if (!strcmp(a, "--protocol")) {
            if (!strcmp(v, "auto")) o.protocol = SRU_FACE_AUTO;
            else if (!strcmp(v, "livelink")) o.protocol = SRU_FACE_LIVELINK;
            else if (!strcmp(v, "livelink-mh")) o.protocol = SRU_FACE_LIVELINK_MH;
            else if (!strcmp(v, "ifacialmocap")) o.protocol = SRU_FACE_IFACIALMOCAP;
            else { usage(); return 2; }
        }
        else if (!strcmp(a, "--seconds")) o.seconds = atof(v);
        else if (!strcmp(a, "--save-every")) o.save_every = atof(v);
        else if (!strcmp(a, "--threads")) o.threads = atoi(v);
        else if (!strcmp(a, "--timeout")) o.timeout = atof(v);
        else if (!strcmp(a, "--warmup")) o.warmup = atoi(v);
        else if (!strcmp(a, "--scale")) o.scale = atoi(v);
        else { usage(); return 2; }
        i++;
    }
    if (!o.asset || !o.shot || !o.out || o.port < 0 || o.port > 65535 || o.scale < 1 ||
        o.scale > 4 || o.save_every <= 0) {
        usage();
        return 2;
    }
    crc_init();

    sru_frame_cfg_t fc;
    int64_t view[16];
    uint32_t buckets = 64;
    if (sru_load_shot(o.shot, &fc, view, &buckets))
        return 2;
    g_w = (int)fc.cam.width;
    g_h = (int)fc.cam.height;
    g_focal = fc.cam.focal ? (double)fc.cam.focal : 1120.0;
    /* 初始轨道：机位文件里的 eye / target（没有时按胸像机位），重算的视图矩阵要与文件里的相同，
     * 鼠标视角才打开（保证不动鼠标时与原来逐位相同）。 */
    {
        double eye[3] = { 0.0, 1.40, 1.75 }, tgt[3] = { 0.0, 1.40, 0.0 };
        sru_load_shot_orbit(o.shot, eye, tgt);
        double d[3] = { eye[0] - tgt[0], eye[1] - tgt[1], eye[2] - tgt[2] };
        double dist = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        memcpy(g_orbit.target, tgt, sizeof(tgt));
        g_orbit.distance = dist;
        g_orbit.yaw_deg = atan2(d[0], d[2]) * (180.0 / M_PI);
        g_orbit.pitch_deg = dist > 0 ? asin(d[1] / dist) * (180.0 / M_PI) : 0.0;
        int64_t vq[16];
        if (!o.no_window && dist > 0 && !sru_camera_orbit_frame(&g_orbit, vq, NULL) &&
            !memcmp(vq, view, sizeof(vq))) {
            g_orbit_on = 1;
        } else if (!o.no_window) {
            fprintf(stderr, "sru_live: 机位文件的视图矩阵与轨道相机重算的不同，鼠标视角关闭\n");
        }
        g_orbit0 = g_orbit;
    }
    g_scale = o.scale;
    size_t fbytes = SRU_FRAME_BYTES(fc.cam.width, fc.cam.height);

    double t0 = plat_now();
    sru_asset_t *asset = NULL;
    sru_skel_t *skel = NULL;
    sru_cage_t *cage = NULL;
    if (sru_asset_load(o.asset, &asset))
        return die("读资产");
    if (sru_skel_create(asset, &skel))
        return die("建骨架");
    if (sru_cage_create(asset, o.threads, &cage))
        return die("建控制笼");
    sru_skel_info_t si;
    sru_cage_info_t ci;
    sru_skel_get_info(skel, &si);
    sru_cage_get_info(cage, &ci);
    if (si.num_expr != ci.num_expr || si.num_bones < ci.num_bones) {
        fprintf(stderr, "sru_live: 骨架与控制笼不配\n");
        return 3;
    }
    uint32_t P = ci.num_patches;
    size_t nw = si.num_expr ? si.num_expr : 1, nr = (size_t)si.num_bones * 9,
           nt = (size_t)si.num_bones * 3;
    /* 量化输入按槽存两份：第 k 帧读回时要写的是它自己的输入。 */
    uint32_t *w[2];
    int32_t *rot[2], *tr[2];
    for (int s = 0; s < 2; s++) {
        w[s] = calloc(nw, sizeof(uint32_t));
        rot[s] = calloc(nr, sizeof(int32_t));
        tr[s] = calloc(nt, sizeof(int32_t));
        if (!w[s] || !rot[s] || !tr[s])
            return die("内存不足");
    }
    int16_t *cg = calloc((size_t)ci.num_ctrl * 3, sizeof(int16_t));
    uint8_t *local_patch = o.no_board ? malloc((size_t)P * SRU_PATCH_BYTES) : NULL;
    if (!cg || (o.no_board && !local_patch))
        return die("内存不足");

    sru_dev_t *dev = NULL;
    if (!o.no_board) {
        sru_asset_cfg_t acfg;
        if (sru_dev_open(&dev))
            return die("打开设备");
        if (sru_dev_load_asset(dev, asset, SRU_TEX_BASE, &acfg))
            return die("装资产");
        fc.asset = acfg;
        if (sru_dev_set_frame(dev, &fc, 1))
            return die("写每帧参数");
    }

    sru_face_rx_t *rx = NULL;
    if (sru_face_rx_open(o.bind, (uint16_t)o.port, o.protocol, &rx))
        return die("开收包线程");

    HWND hw = NULL;
    if (!o.no_window) {
        memset(&g_bi, 0, sizeof(g_bi));
        g_bi.bmiHeader.biSize = sizeof(g_bi.bmiHeader);
        g_bi.bmiHeader.biWidth = g_w;
        g_bi.bmiHeader.biHeight = -g_h;             /* 自上而下 */
        g_bi.bmiHeader.biPlanes = 1;
        g_bi.bmiHeader.biBitCount = 32;             /* 板卡帧就是 BGRx，不用转换 */
        g_bi.bmiHeader.biCompression = BI_RGB;
        hw = make_window(g_w, g_h, g_scale);
        if (!hw) {
            fprintf(stderr, "sru_live: 建窗口失败\n");
            return 3;
        }
        pump();
    }
    HDC dc = hw ? GetDC(hw) : NULL;
    double t_setup = plat_now() - t0;

    char path[1024];
    snprintf(path, sizeof(path), "%s/frames.csv", o.out);
    FILE *csv = fopen(path, "w");
    snprintf(path, sizeof(path), "%s/monitor.csv", o.out);
    FILE *mon = fopen(path, "w");
    snprintf(path, sizeof(path), "%s/inputs.bin", o.out);
    FILE *inp = fopen(path, "wb");
    snprintf(path, sizeof(path), "%s/saved.csv", o.out);
    FILE *sav = fopen(path, "w");
    if (!csv || !mon || !inp || !sav) {
        fprintf(stderr, "sru_live: 输出目录 %s 写不了\n", o.out);
        return 2;
    }
    fprintf(csv, "frame,seq,sent_ms,recv_ms,start_ms,shown_ms,skel_ms,update_ms,stencils_ms,"
                 "view_ms,order_ms,edges_ms,pack_ms,h2d_ms,wait_ms,read_ms,blit_ms,"
                 "frame_cycles,status,crc32\n");
    fprintf(mon, "t_s,temp_c,cpu_cores,frames,packets,bad,seq_gaps,reordered\n");
    fprintf(sav, "index,frame\n");
    uint32_t hdr[4] = { 0x31504E49u /* "INP1" */, 0, si.num_expr, si.num_bones };
    fwrite(hdr, sizeof(hdr), 1, inp);

    /* 预热：中性表情推进 warmup 次 1/60 s（同 sru_clip）。 */
    sru_face_packet_t pkt;
    sru_motion_t m, m_prev;
    memset(&pkt, 0, sizeof(pkt));
    sru_face_to_motion(&pkt, NULL, &m);
    m_prev = m;
    for (int i = 0; i < o.warmup; i++)
        if (sru_skel_advance(skel, &m, 1.0 / 60.0, 1, NULL, NULL, NULL))
            return die("预热");

    size_t cap = 1 << 16, nshow = 0;
    double *lat = malloc(cap * sizeof(double)), *gap = malloc(cap * sizeof(double));
    if (!lat || !gap)
        return die("内存不足");
    size_t nlat = 0, ngap = 0;
    rec_t rec[2];
    memset(rec, 0, sizeof(rec));
    int pending = 0, slot_p = 0, rc = 0;
    /* 每个槽的相机：视图矩阵与每帧参数（灯光随视角变）；view_reg 是核心寄存器里现在的视图。 */
    int64_t view_s[2][16], view_reg[16];
    sru_frame_cfg_t fc_s[2];
    memcpy(view_reg, view, sizeof(view_reg));
    fc_s[0] = fc_s[1] = fc;
    memcpy(view_s[0], view, sizeof(view_reg));
    memcpy(view_s[1], view, sizeof(view_reg));
    uint32_t bad_wait = 0, nonfinite = 0, saved = 0, k = 0;
    uint64_t sum_cycles = 0;
    double next_save = 0.0, next_mon = 0.0, next_title = 1.0, prev_start = 0.0, prev_shown = 0.0;
    double cpu0 = proc_cpu_s(), cpu_prev = cpu0, wall_prev = 0.0, sum_host = 0.0, sum_wait = 0.0;
    double hmax = 0.0;
    uint32_t title_frames = 0;
    sru_face_stats_t fst;
    memset(&fst, 0, sizeof(fst));
    double t_loop = plat_now();
    int stop = 0;
    for (;;) {
        double now_s = plat_now() - t_loop;
        if (!stop && (g_quit || (o.seconds > 0 && now_s >= o.seconds)))
            stop = 1;
        int slot = (int)(k & 1u);
        double h0 = plat_now();
        if (!stop) {
            rec_t *r = &rec[slot];
            memset(r, 0, sizeof(*r));
            r->k = k;
            r->start_ms = sru_wall_ms();
            int have = sru_face_rx_latest(rx, &pkt, &fst);
            if (have > 0) {
                sru_motion_t mm;
                sru_face_to_motion(&pkt, NULL, &mm);
                if (motion_finite(&mm)) {
                    m = mm;
                    r->has_pkt = 1;
                    r->seq = pkt.has_seq ? pkt.seq : -1;
                    r->sent_ms = pkt.has_sent ? pkt.sent_ms : NAN;
                    r->recv_ms = pkt.recv_ms;
                } else {
                    nonfinite++;
                    m = m_prev;
                }
            }
            m_prev = m;
            double dt = k == 0 ? 1.0 / 40.0 : h0 - prev_start;
            if (dt < 0.0) dt = 0.0;
            if (dt > 0.1) dt = 0.1;
            prev_start = h0;
            double a = plat_now();
            if (sru_skel_advance(skel, &m, dt, 1, w[slot], rot[slot], tr[slot]))
                return die("浮点段");
            double b = plat_now();
            if (sru_cage_update(cage, w[slot], si.num_expr, rot[slot], tr[slot], si.num_bones, cg,
                                NULL))
                return die("控制点更新");
            double c = plat_now();
            fc_s[slot] = fc;
            if (g_orbit_on) {
                if (sru_camera_orbit_frame(&g_orbit, view_s[slot], &fc_s[slot].shade))
                    return die("轨道相机");
            } else {
                memcpy(view_s[slot], view, sizeof(view_reg));
            }
            uint8_t *buf = o.no_board ? local_patch : sru_dev_patch_buf(dev, slot);
            uint32_t count = 0;
            sru_patch_timing_t pt;
            if (sru_cage_patches(cage, cg, view_s[slot], buckets, buf, &count, &pt))
                return die("根面片表");
            r->skel = (b - a) * 1e3;
            r->update = (c - b) * 1e3;
            r->stencils = pt.stencils_s * 1e3;
            r->view = pt.view_s * 1e3;
            r->order = pt.order_s * 1e3;
            r->edges = pt.edges_s * 1e3;
            r->pack = pt.pack_s * 1e3;
            if (!o.no_board) {
                double d = plat_now();
                if (sru_dev_submit_patches(dev, slot, count))
                    return die("送根面片表");
                r->h2d = (plat_now() - d) * 1e3;
            }
            double host = (plat_now() - h0) * 1e3;
            sum_host += host;
            if (host > hmax) hmax = host;
        }
        sru_frame_stats_t st;
        memset(&st, 0, sizeof(st));
        double wait_ms = 0.0;
        if (pending) {
            double e = plat_now();
            if (sru_dev_wait(dev, o.timeout, &st)) {
                fprintf(stderr, "sru_live: 第 %u 帧：%s\n", rec[slot_p].k, sru_rt_last_error());
                bad_wait++;
                rc = 3;
            }
            wait_ms = (plat_now() - e) * 1e3;
            sum_wait += wait_ms;
        }
        /* 视角变了：等上一帧画完之后、启动这一帧之前改灯光等每帧参数。 */
        if (!stop && !o.no_board && memcmp(view_s[slot], view_reg, sizeof(view_reg))) {
            if (sru_dev_set_frame(dev, &fc_s[slot], 0))
                return die("写每帧参数");
            memcpy(view_reg, view_s[slot], sizeof(view_reg));
        }
        if (!stop && !o.no_board && sru_dev_start(dev, slot, P, slot))
            return die("启动");
        if (pending) {
            /* 读回第 k-1 帧、贴窗口、记一行。 */
            rec_t *r = &rec[slot_p];
            double rd0 = plat_now();
            const uint8_t *fb = sru_dev_read_frame(dev, slot_p, fc.cam.width, fc.cam.height);
            if (!fb)
                return die("读帧");
            double rd1 = plat_now();
            g_last_fb = fb;
            if (dc) {
                blit(dc);
                GdiFlush();
            }
            double shown = sru_wall_ms();
            double rd2 = plat_now();
            uint32_t crc = crc32_buf(fb, fbytes);
            double t_rel = rd2 - t_loop;
            if (t_rel >= next_save) {
                if (write_file(o.out, "frame_%04u.bin", saved, fb, fbytes))
                    return 2;
                fwrite(w[slot_p], sizeof(uint32_t), si.num_expr, inp);
                fwrite(rot[slot_p], sizeof(int32_t), nr, inp);
                fwrite(tr[slot_p], sizeof(int32_t), nt, inp);
                fprintf(sav, "%u,%u\n", saved, r->k);
                if (write_camera(o.out, saved, view_s[slot_p], &fc_s[slot_p].shade))
                    return 2;
                saved++;
                while (next_save <= t_rel)
                    next_save += o.save_every;
            }
            fprintf(csv, "%u,%lld,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,"
                         "%.3f,%.3f,%.3f,%u,0x%08X,0x%08X\n",
                    r->k, r->has_pkt ? (long long)r->seq : -1LL, r->has_pkt ? r->sent_ms : NAN,
                    r->has_pkt ? r->recv_ms : NAN, r->start_ms, shown, r->skel, r->update,
                    r->stencils, r->view, r->order, r->edges, r->pack, r->h2d, wait_ms,
                    (rd1 - rd0) * 1e3, (rd2 - rd1) * 1e3, st.frame_cycles, st.status, crc);
            sum_cycles += st.frame_cycles;
            if (r->has_pkt && isfinite(r->sent_ms)) {
                if (nlat == cap || ngap == cap) {
                    cap *= 2;
                    lat = realloc(lat, cap * sizeof(double));
                    gap = realloc(gap, cap * sizeof(double));
                    if (!lat || !gap)
                        return die("内存不足");
                }
                lat[nlat++] = shown - r->sent_ms;
            }
            if (nshow > 0) {
                if (ngap == cap) {
                    cap *= 2;
                    lat = realloc(lat, cap * sizeof(double));
                    gap = realloc(gap, cap * sizeof(double));
                    if (!lat || !gap)
                        return die("内存不足");
                }
                gap[ngap++] = shown - prev_shown;
            }
            prev_shown = shown;
            nshow++;
            title_frames++;
        } else if (o.no_board && !stop) {
            nshow++;            /* 不要板卡：只计主机帧 */
            title_frames++;
        }
        if (hw) {
            pump();
            double tn = plat_now() - t_loop;
            if (tn >= next_title) {
                wchar_t t[128];
                swprintf(t, 128, L"SRU live  %.1f fps  %u 帧", title_frames / (tn - next_title + 1.0),
                         (unsigned)nshow);
                SetWindowTextW(hw, t);
                title_frames = 0;
                next_title = tn + 1.0;
            }
        }
        double tm = plat_now() - t_loop;
        if (tm >= next_mon || stop) {
            uint32_t traw = 0;
            double temp = NAN;
            if (dev && !sru_dev_shell_read(dev, REG_TEMP, &traw))
                temp = (double)(traw & 0x3FFu) * 693.0 / 1024.0 - 265.0;
            double cpu = proc_cpu_s();
            double cores = tm > wall_prev ? (cpu - cpu_prev) / (tm - wall_prev) : 0.0;
            sru_face_rx_latest(rx, NULL, &fst);
            fprintf(mon, "%.1f,%.1f,%.3f,%zu,%llu,%llu,%llu,%llu\n", tm, temp, cores, nshow,
                    (unsigned long long)fst.packets, (unsigned long long)fst.bad,
                    (unsigned long long)fst.seq_gaps, (unsigned long long)fst.reordered);
            fflush(mon);
            cpu_prev = cpu;
            wall_prev = tm;
            while (next_mon <= tm)
                next_mon += 10.0;
        }
        pending = !stop && !o.no_board;
        slot_p = slot;
        if (stop)
            break;
        k++;
    }
    double wall = plat_now() - t_loop;
    double cpu_all = proc_cpu_s() - cpu0;
    fclose(csv);
    fclose(mon);
    fclose(sav);
    /* 回填 inputs.bin 的帧数。 */
    fseek(inp, 4, SEEK_SET);
    fwrite(&saved, sizeof(saved), 1, inp);
    fclose(inp);

    qsort(lat, nlat, sizeof(double), cmp_dbl);
    qsort(gap, ngap, sizeof(double), cmp_dbl);
    double gmax = ngap ? gap[ngap - 1] : 0.0, gmed = pct(gap, ngap, 0.5);
    size_t hitches = 0;
    for (size_t i = 0; i < ngap; i++)
        if (gap[i] > 2.0 * gmed)
            hitches++;
    sru_face_rx_latest(rx, NULL, &fst);
    snprintf(path, sizeof(path), "%s/summary.txt", o.out);
    FILE *sum = fopen(path, "w");
    for (int pass = 0; pass < 2; pass++) {
        FILE *f = pass ? sum : stdout;
        if (!f)
            continue;
        fprintf(f, "LIVE frames=%zu wall=%.1fs fps=%.2f setup=%.1fs threads=%u board=%s window=%s\n",
                nshow, wall, wall > 0 ? nshow / wall : 0.0, t_setup, ci.threads,
                o.no_board ? "no" : "yes", hw ? "gdi" : "no");
        fprintf(f, "LIVE_ERRORS wait_fail=%u nonfinite_motion=%u\n", bad_wait, nonfinite);
        fprintf(f, "LIVE_INPUT packets=%llu bad=%llu seq_gaps=%llu reordered=%llu\n",
                (unsigned long long)fst.packets, (unsigned long long)fst.bad,
                (unsigned long long)fst.seq_gaps, (unsigned long long)fst.reordered);
        fprintf(f, "LIVE_INTERVAL_MS median=%.2f p99=%.2f max=%.2f over2x=%zu\n", gmed,
                pct(gap, ngap, 0.99), gmax, hitches);
        fprintf(f, "LIVE_LATENCY_MS n=%zu median=%.2f p95=%.2f p99=%.2f max=%.2f\n", nlat,
                pct(lat, nlat, 0.5), pct(lat, nlat, 0.95), pct(lat, nlat, 0.99),
                nlat ? lat[nlat - 1] : 0.0);
        fprintf(f, "LIVE_HOST_MS mean=%.3f max=%.3f wait_mean=%.3f frame_cycles_mean=%.0f\n",
                k ? sum_host / k : 0.0, hmax, nshow ? sum_wait / nshow : 0.0,
                nshow ? (double)sum_cycles / nshow : 0.0);
        fprintf(f, "LIVE_CPU cores_mean=%.3f saved=%u\n", wall > 0 ? cpu_all / wall : 0.0, saved);
    }
    if (sum)
        fclose(sum);

    if (dc)
        ReleaseDC(hw, dc);
    if (hw)
        DestroyWindow(hw);
    sru_face_rx_close(rx);
    free(lat);
    free(gap);
    for (int s = 0; s < 2; s++) {
        free(w[s]);
        free(rot[s]);
        free(tr[s]);
    }
    free(cg);
    free(local_patch);
    sru_cage_free(cage);
    sru_skel_free(skel);
    sru_asset_free(asset);
    if (dev)
        sru_dev_close(dev);
    return rc;
}
