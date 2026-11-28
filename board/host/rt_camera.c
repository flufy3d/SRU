/*
 * rt_camera.c — 轨道相机 → 整数视图矩阵与视图空间灯光（运行时库，sru_live 的鼠标视角）
 *
 * 计划书已定事项第 68 条。照 Python 移植：
 *   - 相机：sru/scene/raster.py::look_at（up = +Y）→ sru/core/quantize.py::quantize_camera
 *     的视图矩阵部分（rint(view × 2^12)）；
 *   - 灯光：sru/shading/shade.py::viewer_lights（yaw = pitch = 0）里随视角变的部分——
 *     三盏方向光与半球光方向转到视图空间再归一化成 Q1.14（_normalize_q14）。
 *     灯的颜色权重、半球光颜色不随视角变，由调用方沿用机位文件里的值。
 * 这一步是主机浮点段，以 C 为准（同已定事项第 58 条）；tests/test_host_camera.py 与 Python 对拍。
 */
#include <math.h>
#include <string.h>

#include "rt_internal.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* shade.py 的 VIEWER_LIGHT_POS（世界空间，表面 → 光源）。key 光 = 第 0 盏（yaw = pitch = 0）。 */
static const double LIGHT_POS[3][3] = {
    { 1.4, 2.8, 3.2 }, { -2.6, 1.4, 2.0 }, { 0.4, 2.2, -2.8 },
};

static double norm3(const double v[3])
{
    return sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

static void cross3(const double a[3], const double b[3], double o[3])
{
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
}

int sru_camera_orbit_eye(const sru_orbit_t *o, double eye[3])
{
    rt_clear_error();
    if (!o || !eye)
        return rt_fail("参数为空");
    double y = o->yaw_deg * (M_PI / 180.0), p = o->pitch_deg * (M_PI / 180.0);
    eye[0] = o->target[0] + o->distance * cos(p) * sin(y);
    eye[1] = o->target[1] + o->distance * sin(p);
    eye[2] = o->target[2] + o->distance * cos(p) * cos(y);
    return 0;
}

int sru_camera_view_q12(const double eye[3], const double target[3], int64_t view_q[16])
{
    rt_clear_error();
    if (!eye || !target || !view_q)
        return rt_fail("参数为空");
    static const double up[3] = { 0.0, 1.0, 0.0 };
    double f[3] = { target[0] - eye[0], target[1] - eye[1], target[2] - eye[2] };
    double n = norm3(f);
    if (!(n > 0.0))
        return rt_fail("相机位置与目标点重合");
    for (int i = 0; i < 3; i++)
        f[i] /= n;
    double s[3], u[3];
    cross3(f, up, s);
    n = norm3(s);
    if (!(n > 1e-9))
        return rt_fail("视线与 +Y 平行，look_at 没有定义");
    for (int i = 0; i < 3; i++)
        s[i] /= n;
    cross3(s, f, u);
    double m[16] = { 0 };
    for (int i = 0; i < 3; i++) {
        m[0 * 4 + i] = s[i];
        m[1 * 4 + i] = u[i];
        m[2 * 4 + i] = -f[i];
    }
    m[15] = 1.0;
    /* m[:3, 3] = -m[:3, :3] @ eye */
    for (int r = 0; r < 3; r++)
        m[r * 4 + 3] = -(m[r * 4 + 0] * eye[0] + m[r * 4 + 1] * eye[1] + m[r * 4 + 2] * eye[2]);
    for (int i = 0; i < 16; i++)
        view_q[i] = (int64_t)nearbyint(m[i] * 4096.0);
    return 0;
}

/* shade.py::_normalize_q14：rint(v / |v| × 2^14)。 */
static void normalize_q14(const double v[3], int32_t out[3])
{
    double n = norm3(v);
    if (!(n > 0.0))
        n = 1.0;
    for (int i = 0; i < 3; i++)
        out[i] = (int32_t)nearbyint(v[i] / n * 16384.0);
}

int sru_camera_lights(const int64_t view_q[16], sru_shade_t *shade)
{
    rt_clear_error();
    if (!view_q || !shade)
        return rt_fail("参数为空");
    double r[3][3];
    for (int i = 0; i < 3; i++)
        for (int k = 0; k < 3; k++)
            r[i][k] = (double)view_q[i * 4 + k] / 4096.0;
    for (int li = 0; li < 3; li++) {
        double p[3];
        memcpy(p, LIGHT_POS[li], sizeof(p));
        double n = norm3(p);
        for (int k = 0; k < 3; k++)
            p[k] /= n;
        double v[3];
        for (int i = 0; i < 3; i++)
            v[i] = r[i][0] * p[0] + r[i][1] * p[1] + r[i][2] * p[2];
        normalize_q14(v, shade->light_dir[li]);
    }
    double h[3] = { r[0][1], r[1][1], r[2][1] };        /* view @ (0, 1, 0) */
    normalize_q14(h, shade->hemi_dir);
    return 0;
}

int sru_camera_orbit_frame(const sru_orbit_t *o, int64_t view_q[16], sru_shade_t *shade)
{
    double eye[3];
    if (sru_camera_orbit_eye(o, eye) || sru_camera_view_q12(eye, o->target, view_q))
        return -1;
    return shade ? sru_camera_lights(view_q, shade) : 0;
}
