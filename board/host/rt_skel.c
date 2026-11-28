/*
 * rt_skel.c — 运行时库动画的浮点段：Motion State → 表情权重 / 骨骼姿态 / 摇摆骨骼 / 蒙皮矩阵 → 量化。
 * 接口见 sru_rt.h 的「动画」一节。
 *
 * 地位：这份 C 实现是浮点段的金模型（计划书已定事项第 58 条）。Python 原实现
 *   sru/rig/motion.py   expression_weights / quantize_expression_weights / PoseRig / quantize_skin_matrices
 *   sru/rig/spring.py   SpringRig / SpringSimulator
 *   sru/rig/clips.py    read_clip
 * 留作参考，按容差对拍（tests/test_host_skel.py）。数学与运算顺序逐条照 Python 写，便于对拍；
 * 量化之后（权重 Q16、旋转 Q14、平移 Q20）是整数段，与这里无关。
 *
 * 与 Python 参考的差别（都只在最低几位）：
 *   - 求逆：Python 每帧用 LAPACK（numpy.linalg.inv，LU 分解）；这里在 sru_skel_create 时用
 *     部分主元的 Gauss-Jordan 一次算好（静止相对变换 rel、静止矩阵的逆 inv_rest）。
 *   - 矩阵乘：Python 走 OpenBLAS（分块、可能带 FMA，累加顺序不定）；这里按 k = 0..3 顺序累加，
 *     不收缩成 FMA。
 *   - 模长：Python np.linalg.norm（BLAS ddot）；这里 sqrt(x*x + y*y + z*z)。
 *   - 三角函数：两边都调 C 运行库的 sin / cos（本机 UCRT），角度转弧度同 CPython math.radians
 *     （deg * (π/180)）。
 *   表情权重只有比较、加法、乘除和钳制，与 Python 逐位相同；头部角度照 clamp_motion 先转 float32。
 *
 * 确定性的前提：同一份二进制、同一个 C 运行库，输入相同则输出逐位相同。为此
 *   - 只用 double；不用 -ffast-math，不加 -mfma；-std=c11 下 GCC 默认 -ffp-contract=off（不生成 FMA）。
 *     build.ps1 的 -mavx2 不含 FMA，自动向量化也不改变 IEEE 运算顺序。
 *   - 单线程；摇摆关节按骨骼拓扑序串行推进（父先于子），碰撞体姿态每个子步开头算一次。
 *   - 无随机数、无未初始化读。
 *
 * 每帧不求逆、不分配内存；姿态常数（逆矩阵、静止相对变换、关节表、碰撞体）在 sru_skel_create 时建好。
 */
#define _CRT_SECURE_NO_WARNINGS
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rt_internal.h"
#include "third_party/cjson/cJSON.h"

/* ---------------------------------------------------------------- 常数（与 Python 相同） */

#define FIXED_DT       (1.0 / 60.0)    /* spring.FIXED_DT */
#define COLLISION_PASSES 12            /* SpringSimulator(collision_passes=12) */
#define DEG2RAD        (3.14159265358979323846 / 180.0)   /* CPython math.radians 的 degToRad */
#define ROT_FRAC_BITS   14
#define TRANS_FRAC_BITS 20
#define EXPR_FRAC_BITS  16

/* Motion State v0 的维序号（docs/spec/motion-state-v0.md，冻结）。 */
enum { D_HEAD_YAW = 0, D_HEAD_PITCH, D_HEAD_ROLL, D_BLINK_L, D_BLINK_R, D_GAZE_X, D_GAZE_Y,
       D_BROW_RAISE, D_BROW_FURROW, D_MOUTH_OPEN, D_MOUTH_SMILE, D_MOUTH_FROWN, D_MOUTH_O,
       D_MOUTH_U, D_MOUTH_CLOSE };

/* motion.EXPRESSION_BINDINGS（每维一个目标）；顺序就是 Python 字典的顺序，嘴形组合计按这个顺序累加。 */
static const struct { int dim; const char *name; double gain; int mouth; } BINDINGS[] = {
    { D_BLINK_L,      "detail_blink_L",        1.0,  0 },
    { D_BLINK_R,      "detail_blink_R",        1.0,  0 },
    { D_BROW_RAISE,   "detail_brow_surprised", 1.0,  0 },
    { D_BROW_FURROW,  "detail_brow_angry",     1.0,  0 },
    { D_MOUTH_OPEN,   "detail_aa",             1.0,  1 },
    { D_MOUTH_SMILE,  "detail_happy_mouth",    1.0,  1 },
    { D_MOUTH_FROWN,  "detail_sad_mouth",      1.0,  1 },
    { D_MOUTH_O,      "detail_oh",             1.0,  1 },
    { D_MOUTH_U,      "detail_ou",             1.0,  1 },
    { D_MOUTH_CLOSE,  "detail_ih",             0.65, 1 },
};
#define N_BIND ((int)(sizeof(BINDINGS) / sizeof(BINDINGS[0])))
/* 表情目标：先是 10 个绑定目标，再是视线 4 个。 */
enum { T_LOOK_RIGHT = N_BIND, T_LOOK_LEFT, T_LOOK_UP, T_LOOK_DOWN, N_TARGET };
static const char *const LOOK_NAMES[4] = { "lookRight", "lookLeft", "lookUp", "lookDown" };

/* v1 body 驱动的 humanoid 骨骼（motion.PoseRig._rotations_for）。 */
enum { H_SPINE = 0, H_NECK, H_L_UPPER, H_L_LOWER, H_R_UPPER, H_R_LOWER, N_HUM };
static const char *const HUM_NAMES[N_HUM] = {
    "spine", "neck", "leftUpperArm", "leftLowerArm", "rightUpperArm", "rightLowerArm" };

/* ---------------------------------------------------------------- 数据 */

typedef struct {
    int    bone;
    int    capsule;            /* 0 = 球，1 = 胶囊 */
    double offset[3], tail[3], radius;
} skel_collider_t;

typedef struct {
    int    bone, parent, child_bone;
    double child_local[3], axis_local[3];
    double length, stiffness, gravity_power, gravity_dir[3], drag, hit_radius;
    int   *coll;               /* 碰撞体序号（去重，保持出现顺序） */
    int    ncoll;
} skel_joint_t;

struct sru_skel {
    int     B;                 /* 骨骼数 */
    double *rest, *ibm, *rel, *inv_rest;       /* B × 16，行优先 4×4 */
    int    *parents, *order;
    int     head;
    int     hum[N_HUM];        /* -1 = 资产没有这根 */

    int     E;                 /* 表情个数 */
    int    *expr_target;       /* E：资产表情 → 目标号（-1 = 不驱动，恒 0） */

    int            ncoll;
    skel_collider_t *coll;
    int            njoint;
    skel_joint_t  *jspec;      /* B 项，has_joint[b] 才有效 */
    int           *has_joint;
    int           *joint_order;            /* njoint：拓扑序里的关节骨骼 */
    int           *desc_order;             /* 摇摆关节的后代（不含关节本身），拓扑序 */
    int            ndesc;

    double *rest_tail;         /* B × 3 */
    double *cur, *prev;        /* B × 3（只用关节那几行） */

    /* 每帧工作区 */
    double *pose;              /* B × 16 */
    double *skin;              /* B × 16，最近一次 advance 的结果 */
    double (*coll_center)[3], (*coll_tail)[3];
    int     have_skin;
};

/* ---------------------------------------------------------------- 小矩阵 */

static void mat4_identity(double *m)
{
    memset(m, 0, 16 * sizeof(double));
    m[0] = m[5] = m[10] = m[15] = 1.0;
}

/* c = a · b（4×4，k = 0..3 顺序累加；c 可以与 a、b 重叠）。 */
static void mat4_mul(const double *a, const double *b, double *c)
{
    double t[16];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            double s = a[i * 4 + 0] * b[0 * 4 + j];
            s += a[i * 4 + 1] * b[1 * 4 + j];
            s += a[i * 4 + 2] * b[2 * 4 + j];
            s += a[i * 4 + 3] * b[3 * 4 + j];
            t[i * 4 + j] = s;
        }
    memcpy(c, t, sizeof(t));
}

/* c = a · b（3×3）。 */
static void mat3_mul(const double a[9], const double b[9], double c[9])
{
    double t[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double s = a[i * 3 + 0] * b[0 * 3 + j];
            s += a[i * 3 + 1] * b[1 * 3 + j];
            s += a[i * 3 + 2] * b[2 * 3 + j];
            t[i * 3 + j] = s;
        }
    memcpy(c, t, sizeof(t));
}

/* 4×4 求逆（部分主元 Gauss-Jordan）。奇异时返回 -1。只在 create 时用。 */
static int mat4_inverse(const double *m, double *out)
{
    double a[4][8];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            a[i][j] = m[i * 4 + j];
            a[i][4 + j] = (i == j) ? 1.0 : 0.0;
        }
    for (int c = 0; c < 4; c++) {
        int p = c;
        for (int r = c + 1; r < 4; r++)
            if (fabs(a[r][c]) > fabs(a[p][c]))
                p = r;
        if (a[p][c] == 0.0)
            return -1;
        if (p != c)
            for (int j = 0; j < 8; j++) {
                double t = a[c][j];
                a[c][j] = a[p][j];
                a[p][j] = t;
            }
        double piv = a[c][c];
        for (int j = 0; j < 8; j++)
            a[c][j] /= piv;
        for (int r = 0; r < 4; r++) {
            if (r == c)
                continue;
            double f = a[r][c];
            if (f == 0.0)
                continue;
            for (int j = 0; j < 8; j++)
                a[r][j] -= f * a[c][j];
        }
    }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            out[i * 4 + j] = a[i][4 + j];
    return 0;
}

static double norm3(const double v[3])
{
    return sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

static double dot3(const double a[3], const double b[3])
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/* spring._normalize：模长 <= 1e-30 时给 (0, 0, 1)。 */
static void normalize3(const double v[3], double out[3])
{
    double n = norm3(v);
    if (n > 1e-30) {
        out[0] = v[0] / n;
        out[1] = v[1] / n;
        out[2] = v[2] / n;
    } else {
        out[0] = 0.0;
        out[1] = 0.0;
        out[2] = 1.0;
    }
}

static void cross3(const double a[3], const double b[3], double c[3])
{
    double t0 = a[1] * b[2] - a[2] * b[1];
    double t1 = a[2] * b[0] - a[0] * b[2];
    double t2 = a[0] * b[1] - a[1] * b[0];
    c[0] = t0;
    c[1] = t1;
    c[2] = t2;
}

/* 4×4 的左上 3×3 乘向量。 */
static void rot_apply(const double *m4, const double v[3], double out[3])
{
    double t[3];
    for (int i = 0; i < 3; i++)
        t[i] = m4[i * 4 + 0] * v[0] + m4[i * 4 + 1] * v[1] + m4[i * 4 + 2] * v[2];
    memcpy(out, t, sizeof(t));
}

/* spring._transform_point。 */
static void transform_point(const double *m4, const double p[3], double out[3])
{
    double r[3];
    rot_apply(m4, p, r);
    out[0] = r[0] + m4[3];
    out[1] = r[1] + m4[7];
    out[2] = r[2] + m4[11];
}

/* spring.rotation_between：单位向量 a 转到 b 的最小旋转（3×3）。 */
static void rotation_between(const double a_in[3], const double b_in[3], double r[9])
{
    double a[3], b[3];
    normalize3(a_in, a);
    normalize3(b_in, b);
    double d = dot3(a, b);
    static const double I[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    if (d > 1.0 - 1e-12) {
        memcpy(r, I, sizeof(I));
        return;
    }
    if (d < -1.0 + 1e-12) {
        static const double ex[3] = { 1, 0, 0 }, ey[3] = { 0, 1, 0 };
        double axis[3];
        cross3(a, ex, axis);
        if (norm3(axis) < 1e-6)
            cross3(a, ey, axis);
        normalize3(axis, axis);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                r[i * 3 + j] = 2.0 * (axis[i] * axis[j]) - I[i * 3 + j];
        return;
    }
    double v[3];
    cross3(a, b, v);
    double s = norm3(v);
    double c = d;
    double vx[9] = { 0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0 };
    double vx2[9];
    mat3_mul(vx, vx, vx2);
    double k = (1.0 - c) / (s * s);
    for (int i = 0; i < 9; i++)
        r[i] = (I[i] + vx[i]) + vx2[i] * k;
}

/* spring._rotation_about：绕 point 的旋转（4×4）。 */
static void rotation_about(const double point[3], const double rot[9], double out[16])
{
    mat4_identity(out);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            out[i * 4 + j] = rot[i * 3 + j];
    for (int i = 0; i < 3; i++) {
        double rp = rot[i * 3 + 0] * point[0] + rot[i * 3 + 1] * point[1] + rot[i * 3 + 2] * point[2];
        out[i * 4 + 3] = point[i] - rp;
    }
}

/* motion._euler_world：按给定顺序右乘世界轴旋转。axis 是 'x' / 'y' / 'z'。 */
static void euler_world(const char *axis, const double *deg, int n, double out[9])
{
    static const double I[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    memcpy(out, I, sizeof(I));
    for (int k = 0; k < n; k++) {
        double a = deg[k] * DEG2RAD;
        double c = cos(a), s = sin(a);
        double r[9];
        if (axis[k] == 'x') {
            double t[9] = { 1, 0, 0, 0, c, -s, 0, s, c };
            memcpy(r, t, sizeof(r));
        } else if (axis[k] == 'y') {
            double t[9] = { c, 0, s, 0, 1, 0, -s, 0, c };
            memcpy(r, t, sizeof(r));
        } else {
            double t[9] = { c, -s, 0, s, c, 0, 0, 0, 1 };
            memcpy(r, t, sizeof(r));
        }
        mat3_mul(out, r, out);
    }
}

/* Python 的 clamp(value, lo, hi) = min(max(value, lo), hi)。 */
static double clampd(double v, double lo, double hi)
{
    if (lo > v)
        v = lo;
    if (hi < v)
        v = hi;
    return v;
}

/* motion.round_half_up：floor(x + 0.5)。 */
static double round_half_up(double x)
{
    return floor(x + 0.5);
}

/* clamp_motion：先转 float32，再按维度范围钳制（范围在 float32 里精确）。 */
static double clamp_motion_f32(double v, int dim)
{
    int unit = (dim == D_BLINK_L || dim == D_BLINK_R || (dim >= D_BROW_RAISE && dim <= D_MOUTH_CLOSE));
    float f = (float)v;
    float lo = unit ? 0.0f : -1.0f, hi = 1.0f;
    if (f < lo)
        f = lo;
    else if (f > hi)
        f = hi;
    return (double)f;
}

/* ---------------------------------------------------------------- JSON 小工具 */

static const cJSON *jget(const cJSON *o, const char *k)
{
    return cJSON_IsObject(o) ? cJSON_GetObjectItemCaseSensitive(o, k) : NULL;
}

/* 取数（缺省 dflt；存在但不是数时报错）。 */
static int jnum(const cJSON *o, const char *k, double dflt, double *out, const char *what)
{
    const cJSON *v = jget(o, k);
    if (!v) {
        *out = dflt;
        return 0;
    }
    if (!cJSON_IsNumber(v))
        return rt_fail("%s 的 %s 不是数", what, k);
    *out = v->valuedouble;
    return 0;
}

/* 数组 → n 个 double（长度必须正好是 n）。 */
static int jvec(const cJSON *arr, double *out, int n, const char *what)
{
    if (!cJSON_IsArray(arr) || cJSON_GetArraySize(arr) != n)
        return rt_fail("%s 必须是 %d 个数的数组", what, n);
    int i = 0;
    const cJSON *e;
    cJSON_ArrayForEach(e, arr) {
        if (!cJSON_IsNumber(e))
            return rt_fail("%s 含非数元素", what);
        out[i++] = e->valuedouble;
    }
    return 0;
}

/* 可选的 3 元向量：缺省 dflt。 */
static int jvec3_opt(const cJSON *o, const char *k, const double dflt[3], double out[3],
                     const char *what)
{
    const cJSON *v = jget(o, k);
    if (!v) {
        memcpy(out, dflt, 3 * sizeof(double));
        return 0;
    }
    return jvec(v, out, 3, what);
}

static int jint(const cJSON *v, long *out)
{
    if (!cJSON_IsNumber(v))
        return -1;
    double d = v->valuedouble;
    if (!(d >= -2147483648.0 && d <= 2147483647.0))
        return -1;
    *out = (long)d;           /* Python int(x) 向零截断 */
    return 0;
}

/* ---------------------------------------------------------------- 建骨架 */

void sru_skel_free(sru_skel_t *s)
{
    if (!s)
        return;
    free(s->rest);
    free(s->ibm);
    free(s->rel);
    free(s->inv_rest);
    free(s->parents);
    free(s->order);
    free(s->expr_target);
    free(s->coll);
    if (s->jspec)
        for (int b = 0; b < s->B; b++)
            free(s->jspec[b].coll);
    free(s->jspec);
    free(s->has_joint);
    free(s->joint_order);
    free(s->desc_order);
    free(s->rest_tail);
    free(s->cur);
    free(s->prev);
    free(s->pose);
    free(s->skin);
    free(s->coll_center);
    free(s->coll_tail);
    free(s);
}

/* SKIN 的 bone_rest_matrices / bone_inverse_bind_matrices：B 行，每行 16 个数（行优先）。 */
static int read_mats(const cJSON *skin, const char *key, int B, double *out)
{
    const cJSON *arr = jget(skin, key);
    if (!cJSON_IsArray(arr) || cJSON_GetArraySize(arr) != B)
        return rt_fail("SKIN.%s 必须有 %d 行", key, B);
    int b = 0;
    const cJSON *row;
    cJSON_ArrayForEach(row, arr) {
        char what[64];
        snprintf(what, sizeof(what), "SKIN.%s[%d]", key, b);
        if (jvec(row, out + (size_t)b * 16, 16, what))
            return -1;
        b++;
    }
    return 0;
}

/* PoseRig.from_asset 的拓扑序：根按序号入栈，弹栈顶，子骨骼按序号压栈。 */
static int topo_order(sru_skel_t *s)
{
    int B = s->B;
    int *nchild = calloc((size_t)B + 1, sizeof(int));
    int *cstart = calloc((size_t)B + 1, sizeof(int));
    int *clist = calloc((size_t)B + 1, sizeof(int));
    int *stack = calloc((size_t)B + 1, sizeof(int));
    int rc = -1;
    if (!nchild || !cstart || !clist || !stack) {
        rt_fail("内存不足");
        goto out;
    }
    for (int b = 0; b < B; b++)
        if (s->parents[b] >= 0)
            nchild[s->parents[b]]++;
    for (int b = 0, acc = 0; b < B; b++) {
        cstart[b] = acc;
        acc += nchild[b];
        nchild[b] = 0;
    }
    for (int b = 0; b < B; b++) {
        int p = s->parents[b];
        if (p >= 0)
            clist[cstart[p] + nchild[p]++] = b;
    }
    int sp = 0, n = 0;
    for (int b = 0; b < B; b++)
        if (s->parents[b] < 0)
            stack[sp++] = b;
    while (sp > 0) {
        int b = stack[--sp];
        if (n >= B)
            break;
        s->order[n++] = b;
        for (int k = 0; k < nchild[b]; k++)
            stack[sp++] = clist[cstart[b] + k];
    }
    if (n != B) {
        rt_fail("骨骼父表有环");
        goto out;
    }
    rc = 0;
out:
    free(nchild);
    free(cstart);
    free(clist);
    free(stack);
    return rc;
}

/* SpringRig.__init__：碰撞体、链、关节、静止尾端。 */
static int build_spring(sru_skel_t *s, const cJSON *spring, const cJSON *bone_nodes)
{
    int B = s->B;
    /* node → bone（重复节点取最后一个，同 Python 字典推导式） */
    int nn = cJSON_IsArray(bone_nodes) ? cJSON_GetArraySize(bone_nodes) : 0;
    long *nodes = calloc((size_t)nn + 1, sizeof(long));
    if (!nodes)
        return rt_fail("内存不足");
    {
        int i = 0;
        const cJSON *e;
        cJSON_ArrayForEach(e, bone_nodes) {
            if (jint(e, &nodes[i])) {
                free(nodes);
                return rt_fail("SKIN.bone_nodes 含非整数");
            }
            i++;
        }
    }
#define NODE_TO_BONE(node, outb) do { (outb) = -1; \
        for (int q_ = nn - 1; q_ >= 0; q_--) if (nodes[q_] == (node)) { (outb) = q_; break; } } while (0)

    int rc = -1;
    const cJSON *colliders = jget(spring, "colliders");
    const cJSON *groups = jget(spring, "colliderGroups");
    const cJSON *springs = jget(spring, "springs");
    int nc_max = cJSON_IsArray(colliders) ? cJSON_GetArraySize(colliders) : 0;
    s->coll = calloc((size_t)nc_max + 1, sizeof(skel_collider_t));
    s->coll_center = calloc((size_t)nc_max + 1, sizeof(*s->coll_center));
    s->coll_tail = calloc((size_t)nc_max + 1, sizeof(*s->coll_tail));
    if (!s->coll || !s->coll_center || !s->coll_tail) {
        rt_fail("内存不足");
        goto out;
    }
    static const double zero3[3] = { 0, 0, 0 };
    if (cJSON_IsArray(colliders)) {
        const cJSON *item;
        cJSON_ArrayForEach(item, colliders) {
            long node = -1;
            const cJSON *jn = jget(item, "node");
            if (jn && jint(jn, &node)) {
                rt_fail("SPRING 碰撞体的 node 不是整数");
                goto out;
            }
            int bone;
            NODE_TO_BONE(node, bone);
            if (bone < 0)
                continue;
            const cJSON *shape = jget(item, "shape");
            const cJSON *sph = jget(shape, "sphere"), *cap = jget(shape, "capsule");
            skel_collider_t *c = &s->coll[s->ncoll];
            c->bone = bone;
            if (sph) {
                c->capsule = 0;
                if (jvec3_opt(sph, "offset", zero3, c->offset, "球碰撞体 offset") ||
                    jnum(sph, "radius", 0.0, &c->radius, "球碰撞体"))
                    goto out;
            } else if (cap) {
                c->capsule = 1;
                if (jvec3_opt(cap, "offset", zero3, c->offset, "胶囊碰撞体 offset") ||
                    jnum(cap, "radius", 0.0, &c->radius, "胶囊碰撞体") ||
                    jvec3_opt(cap, "tail", zero3, c->tail, "胶囊碰撞体 tail"))
                    goto out;
            } else {
                continue;
            }
            s->ncoll++;
        }
    }
    int ngroups = cJSON_IsArray(groups) ? cJSON_GetArraySize(groups) : 0;

    if (cJSON_IsArray(springs)) {
        const cJSON *sp;
        cJSON_ArrayForEach(sp, springs) {
            const cJSON *joints = jget(sp, "joints");
            int nj = cJSON_IsArray(joints) ? cJSON_GetArraySize(joints) : 0;
            /* 链的碰撞体：各组的 colliders 依次拼接 */
            int ncc = 0, cap_cc = 0;
            int *cc = NULL;
            const cJSON *gl = jget(sp, "colliderGroups");
            if (cJSON_IsArray(gl)) {
                const cJSON *g;
                cJSON_ArrayForEach(g, gl) {
                    long gi;
                    if (jint(g, &gi)) {
                        free(cc);
                        rt_fail("SPRING 链的 colliderGroups 含非整数");
                        goto out;
                    }
                    if (gi < 0 || gi >= ngroups)
                        continue;
                    const cJSON *members = jget(cJSON_GetArrayItem(groups, (int)gi), "colliders");
                    const cJSON *m;
                    cJSON_ArrayForEach(m, members) {
                        long ci;
                        if (jint(m, &ci)) {
                            free(cc);
                            rt_fail("SPRING 碰撞组含非整数");
                            goto out;
                        }
                        int dup = 0;              /* dict.fromkeys：去重保序 */
                        for (int q = 0; q < ncc; q++)
                            if (cc[q] == (int)ci)
                                dup = 1;
                        if (dup)
                            continue;
                        if (ncc == cap_cc) {
                            cap_cc = cap_cc ? 2 * cap_cc : 16;
                            int *t = realloc(cc, (size_t)cap_cc * sizeof(int));
                            if (!t) {
                                free(cc);
                                rt_fail("内存不足");
                                goto out;
                            }
                            cc = t;
                        }
                        cc[ncc++] = (int)ci;
                    }
                }
            }
            int *bones = calloc((size_t)nj + 1, sizeof(int));
            if (!bones) {
                free(cc);
                rt_fail("内存不足");
                goto out;
            }
            {
                int k = 0;
                const cJSON *j;
                cJSON_ArrayForEach(j, joints) {
                    long node = -1;
                    const cJSON *jn = jget(j, "node");
                    if (jn && jint(jn, &node)) {
                        free(cc);
                        free(bones);
                        rt_fail("SPRING 关节的 node 不是整数");
                        goto out;
                    }
                    NODE_TO_BONE(node, bones[k]);
                    k++;
                }
            }
            int k = 0;
            const cJSON *entry;
            int fail = 0;
            cJSON_ArrayForEach(entry, joints) {
                int bone = bones[k];
                int child = (k + 1 < nj) ? bones[k + 1] : -1;
                k++;
                if (bone < 0)
                    continue;
                skel_joint_t *js = &s->jspec[bone];
                free(js->coll);
                memset(js, 0, sizeof(*js));
                js->bone = bone;
                js->parent = s->parents[bone];
                js->child_bone = child;
                if (child >= 0) {
                    for (int i = 0; i < 3; i++)
                        js->child_local[i] = s->rel[(size_t)child * 16 + i * 4 + 3];
                    double d[3];
                    for (int i = 0; i < 3; i++)
                        d[i] = s->rest[(size_t)child * 16 + i * 4 + 3] - s->rest[(size_t)bone * 16 + i * 4 + 3];
                    js->length = norm3(d);
                } else {
                    double local[3], unit[3];
                    for (int i = 0; i < 3; i++)
                        local[i] = s->rel[(size_t)bone * 16 + i * 4 + 3];
                    double n = norm3(local);
                    if (n > 1e-12) {
                        for (int i = 0; i < 3; i++)
                            unit[i] = local[i] / n;
                    } else {
                        unit[0] = 0.0;
                        unit[1] = 1.0;
                        unit[2] = 0.0;
                    }
                    for (int i = 0; i < 3; i++)
                        js->child_local[i] = unit[i] * 0.07;
                    double w[3];
                    rot_apply(s->rest + (size_t)bone * 16, js->child_local, w);
                    js->length = norm3(w);
                }
                normalize3(js->child_local, js->axis_local);
                static const double gdef[3] = { 0.0, -1.0, 0.0 };
                if (jnum(entry, "stiffness", 1.0, &js->stiffness, "SPRING 关节") ||
                    jnum(entry, "gravityPower", 0.0, &js->gravity_power, "SPRING 关节") ||
                    jvec3_opt(entry, "gravityDir", gdef, js->gravity_dir, "SPRING 关节 gravityDir") ||
                    jnum(entry, "dragForce", 0.4, &js->drag, "SPRING 关节") ||
                    jnum(entry, "hitRadius", 0.0, &js->hit_radius, "SPRING 关节")) {
                    fail = 1;
                    break;
                }
                js->ncoll = ncc;
                js->coll = malloc(((size_t)ncc + 1) * sizeof(int));
                if (!js->coll) {
                    rt_fail("内存不足");
                    fail = 1;
                    break;
                }
                if (ncc)
                    memcpy(js->coll, cc, (size_t)ncc * sizeof(int));
                s->has_joint[bone] = 1;
            }
            free(cc);
            free(bones);
            if (fail)
                goto out;
        }
    }

    /* 关节的拓扑序、后代表、静止尾端 */
    s->njoint = 0;
    for (int i = 0; i < B; i++) {
        int b = s->order[i];
        if (s->has_joint[b])
            s->joint_order[s->njoint++] = b;
    }
    {
        int *desc = calloc((size_t)B + 1, sizeof(int));
        if (!desc) {
            rt_fail("内存不足");
            goto out;
        }
        for (int i = 0; i < B; i++) {
            int b = s->order[i], p = s->parents[b];
            if (p >= 0 && (s->has_joint[p] || desc[p]))
                desc[b] = 1;
        }
        s->ndesc = 0;
        for (int i = 0; i < B; i++) {
            int b = s->order[i];
            if (desc[b] && !s->has_joint[b])
                s->desc_order[s->ndesc++] = b;
        }
        free(desc);
    }
    for (int b = 0; b < B; b++)
        if (s->has_joint[b])
            transform_point(s->rest + (size_t)b * 16, s->jspec[b].child_local, s->rest_tail + (size_t)b * 3);
    rc = 0;
out:
#undef NODE_TO_BONE
    free(nodes);
    return rc;
}

int sru_skel_create(const sru_asset_t *a, sru_skel_t **out)
{
    rt_clear_error();
    if (!out)
        return rt_fail("参数为空");
    *out = NULL;
    if (!a)
        return rt_fail("参数为空");
    const cJSON *skin = a->j_skin;
    if (!cJSON_IsObject(skin))
        return rt_fail("资产没有 SKIN 块");
    const cJSON *jparents = jget(skin, "bone_parents");
    if (!cJSON_IsArray(jparents) || cJSON_GetArraySize(jparents) < 1)
        return rt_fail("SKIN.bone_parents 为空");
    int B = cJSON_GetArraySize(jparents);

    sru_skel_t *s = calloc(1, sizeof(*s));
    if (!s)
        return rt_fail("内存不足");
    s->B = B;
    size_t m16 = (size_t)B * 16 * sizeof(double);
    s->rest = malloc(m16);
    s->ibm = malloc(m16);
    s->rel = malloc(m16);
    s->inv_rest = malloc(m16);
    s->pose = malloc(m16);
    s->skin = calloc((size_t)B * 16, sizeof(double));
    s->parents = calloc((size_t)B, sizeof(int));
    s->order = calloc((size_t)B, sizeof(int));
    s->jspec = calloc((size_t)B, sizeof(skel_joint_t));
    s->has_joint = calloc((size_t)B, sizeof(int));
    s->joint_order = calloc((size_t)B, sizeof(int));
    s->desc_order = calloc((size_t)B, sizeof(int));
    s->rest_tail = calloc((size_t)B * 3, sizeof(double));
    s->cur = calloc((size_t)B * 3, sizeof(double));
    s->prev = calloc((size_t)B * 3, sizeof(double));
    if (!s->rest || !s->ibm || !s->rel || !s->inv_rest || !s->pose || !s->skin || !s->parents ||
        !s->order || !s->jspec || !s->has_joint || !s->joint_order || !s->desc_order ||
        !s->rest_tail || !s->cur || !s->prev) {
        rt_fail("内存不足");
        goto fail;
    }
    {
        int b = 0;
        const cJSON *e;
        cJSON_ArrayForEach(e, jparents) {
            long p;
            if (jint(e, &p)) {
                rt_fail("SKIN.bone_parents 含非整数");
                goto fail;
            }
            if (p >= B) {
                rt_fail("骨骼 %d 的父骨骼 %ld 越界", b, p);
                goto fail;
            }
            s->parents[b++] = p < 0 ? -1 : (int)p;
        }
    }
    if (read_mats(skin, "bone_rest_matrices", B, s->rest) ||
        read_mats(skin, "bone_inverse_bind_matrices", B, s->ibm))
        goto fail;

    /* humanoid：head 必须有；body 用到的 6 根可缺 */
    const cJSON *hum = jget(skin, "humanoid");
    {
        long h;
        const cJSON *jh = jget(hum, "head");
        if (!jh || jint(jh, &h) || h < 0 || h >= B) {
            rt_fail("SKIN.humanoid 没有有效的 head");
            goto fail;
        }
        s->head = (int)h;
        for (int k = 0; k < N_HUM; k++) {
            const cJSON *v = jget(hum, HUM_NAMES[k]);
            long x;
            s->hum[k] = -1;
            if (v) {
                if (jint(v, &x) || x < 0 || x >= B) {
                    rt_fail("SKIN.humanoid.%s 越界", HUM_NAMES[k]);
                    goto fail;
                }
                s->hum[k] = (int)x;
            }
        }
    }

    if (topo_order(s))
        goto fail;
    for (int b = 0; b < B; b++) {
        if (mat4_inverse(s->rest + (size_t)b * 16, s->inv_rest + (size_t)b * 16)) {
            rt_fail("骨骼 %d 的静止矩阵奇异", b);
            goto fail;
        }
    }
    /* PoseRig.rest_relative：rel_b = inv(rest_p) · rest_b；根骨骼是自身世界矩阵 */
    for (int b = 0; b < B; b++) {
        int p = s->parents[b];
        if (p < 0)
            memcpy(s->rel + (size_t)b * 16, s->rest + (size_t)b * 16, 16 * sizeof(double));
        else
            mat4_mul(s->inv_rest + (size_t)p * 16, s->rest + (size_t)b * 16, s->rel + (size_t)b * 16);
    }

    /* 表情：资产表情名 → 目标号 */
    {
        const cJSON *names = jget(a->j_expr, "expression_names");
        s->E = cJSON_IsArray(names) ? cJSON_GetArraySize(names) : 0;
        s->expr_target = calloc((size_t)s->E + 1, sizeof(int));
        if (!s->expr_target) {
            rt_fail("内存不足");
            goto fail;
        }
        int e = 0;
        const cJSON *n;
        cJSON_ArrayForEach(n, names) {
            const char *str = cJSON_GetStringValue(n);
            int t = -1;
            if (str) {
                for (int k = 0; k < N_BIND && t < 0; k++)
                    if (strcmp(str, BINDINGS[k].name) == 0)
                        t = k;
                for (int k = 0; k < 4 && t < 0; k++)
                    if (strcmp(str, LOOK_NAMES[k]) == 0)
                        t = N_BIND + k;
            }
            s->expr_target[e++] = t;
        }
    }

    const cJSON *spring = a->j_spring;
    if (build_spring(s, cJSON_IsObject(spring) ? spring : NULL, jget(skin, "bone_nodes")))
        goto fail;
    sru_skel_reset(s);
    *out = s;
    return 0;
fail:
    sru_skel_free(s);
    return -1;
}

int sru_skel_get_info(const sru_skel_t *s, sru_skel_info_t *info)
{
    if (!s || !info)
        return rt_fail("参数为空");
    info->num_bones = (uint32_t)s->B;
    info->num_expr = (uint32_t)s->E;
    info->num_joints = (uint32_t)s->njoint;
    info->num_colliders = (uint32_t)s->ncoll;
    return 0;
}

int sru_skel_reset(sru_skel_t *s)
{
    if (!s)
        return rt_fail("参数为空");
    memcpy(s->cur, s->rest_tail, (size_t)s->B * 3 * sizeof(double));
    memcpy(s->prev, s->rest_tail, (size_t)s->B * 3 * sizeof(double));
    return 0;
}

/* ---------------------------------------------------------------- 每帧 */

/* motion.expression_weights + quantize_expression_weights。 */
static void expression_weights_q16(const sru_skel_t *s, const double *m, uint32_t *out)
{
    double w[N_TARGET];
    for (int t = 0; t < N_TARGET; t++)
        w[t] = 0.0;
    double ev[N_BIND];
    double total = 0.0;
    for (int k = 0; k < N_BIND; k++) {
        double value = clampd(m[BINDINGS[k].dim], 0.0, 1.0);
        ev[k] = clampd(value * BINDINGS[k].gain, 0.0, 1.0);
    }
    /* _mouth_group_scale：嘴形组的 clamp(value·gain) 按 EXPRESSION_BINDINGS 顺序从 0.0 累加 */
    for (int k = 0; k < N_BIND; k++)
        if (BINDINGS[k].mouth)
            total += ev[k];
    double scale = total > 1.0 ? 1.0 / total : 1.0;
    for (int k = 0; k < N_BIND; k++) {
        double v = clampd(BINDINGS[k].mouth ? ev[k] * scale : ev[k], 0.0, 1.0);
        if (v > w[k])
            w[k] = v;
    }
    double gx = clampd(m[D_GAZE_X], -1.0, 1.0);
    double gy = clampd(m[D_GAZE_Y], -1.0, 1.0);
    int tx = gx >= 0.0 ? T_LOOK_RIGHT : T_LOOK_LEFT;
    double vx = clampd(gx >= 0.0 ? gx * 1.0 : -gx * 1.0, 0.0, 1.0);
    if (vx > w[tx])
        w[tx] = vx;
    int ty = gy >= 0.0 ? T_LOOK_UP : T_LOOK_DOWN;
    double vy = clampd(gy >= 0.0 ? gy * 1.0 : -gy * 1.0, 0.0, 1.0);
    if (vy > w[ty])
        w[ty] = vy;
    for (int e = 0; e < s->E; e++) {
        int t = s->expr_target[e];
        double x = t < 0 ? 0.0 : w[t];
        x = x < 0.0 ? 0.0 : (x > 1.0 ? 1.0 : x);          /* np.clip */
        out[e] = (uint32_t)round_half_up(x * (double)(1u << EXPR_FRAC_BITS));
    }
}

/* 一根骨骼的欧拉旋转表（PoseRig._rotations_for 的一项）。 */
#define MAX_ROT_BONES 8
#define MAX_ROT_ENTRIES 12
typedef struct {
    int    n;
    int    bone[MAX_ROT_BONES];
    int    cnt[MAX_ROT_BONES];
    char   axis[MAX_ROT_BONES][MAX_ROT_ENTRIES];
    double deg[MAX_ROT_BONES][MAX_ROT_ENTRIES];
} rot_table_t;

static void rot_put(rot_table_t *r, int bone, const char *axis, const double *deg, int n)
{
    if (bone < 0)
        return;
    int i = 0;
    while (i < r->n && r->bone[i] != bone)
        i++;
    if (i == r->n) {
        r->bone[r->n] = bone;
        r->cnt[r->n] = 0;
        r->n++;
    }
    for (int k = 0; k < n; k++) {
        r->axis[i][r->cnt[i]] = axis[k];
        r->deg[i][r->cnt[i]] = deg[k];
        r->cnt[i]++;
    }
}

static void rotations_for(const sru_skel_t *s, const sru_motion_t *m, rot_table_t *r)
{
    r->n = 0;
    double yaw = clamp_motion_f32(m->dims[D_HEAD_YAW], D_HEAD_YAW);
    double pitch = clamp_motion_f32(m->dims[D_HEAD_PITCH], D_HEAD_PITCH);
    double roll = clamp_motion_f32(m->dims[D_HEAD_ROLL], D_HEAD_ROLL);
    double hd[3] = { -30.0 * yaw, -20.0 * pitch, 20.0 * roll };   /* HEAD_LIMITS_DEG */
    rot_put(r, s->head, "yxz", hd, 3);
    if (!m->has_body)
        return;
    const double (*b)[6] = m->body;
    double sp[3] = { b[0][1], b[0][0], b[0][2] };
    rot_put(r, s->hum[H_SPINE], "yxz", sp, 3);
    double nk[3] = { b[1][1], b[1][0], b[1][2] };
    rot_put(r, s->hum[H_NECK], "yxz", nk, 3);
    for (int col = 0; col < 2; col++) {
        double sgn = col == 0 ? 1.0 : -1.0;
        int upper = s->hum[col == 0 ? H_L_UPPER : H_R_UPPER];
        int lower = s->hum[col == 0 ? H_L_LOWER : H_R_LOWER];
        double up[3] = { sgn * b[2 + col][0], -sgn * b[2 + col][1], b[2 + col][2] };
        rot_put(r, upper, "zyx", up, 3);
        double lo[1] = { -sgn * b[2 + col][3] };
        rot_put(r, lower, "y", lo, 1);
    }
}

/* PoseRig.pose_world → s->pose。 */
static void pose_world(sru_skel_t *s, const sru_motion_t *m)
{
    rot_table_t r;
    rotations_for(s, m, &r);
    for (int i = 0; i < s->B; i++) {
        int b = s->order[i], p = s->parents[b];
        double *pb = s->pose + (size_t)b * 16;
        const double *rest_b = s->rest + (size_t)b * 16;
        int slot = -1;
        for (int k = 0; k < r.n; k++)
            if (r.bone[k] == b) {
                slot = k;
                break;
            }
        if (slot < 0 || r.cnt[slot] == 0) {
            if (p < 0)
                memcpy(pb, s->rel + (size_t)b * 16, 16 * sizeof(double));
            else
                mat4_mul(s->pose + (size_t)p * 16, s->rel + (size_t)b * 16, pb);
            continue;
        }
        double mrot[9], trot[16];
        euler_world(r.axis[slot], r.deg[slot], r.cnt[slot], mrot);
        double anchor[3] = { rest_b[3], rest_b[7], rest_b[11] };
        mat4_identity(trot);
        for (int u = 0; u < 3; u++)
            for (int v = 0; v < 3; v++)
                trot[u * 4 + v] = mrot[u * 3 + v];
        for (int u = 0; u < 3; u++) {
            double ra = mrot[u * 3 + 0] * anchor[0] + mrot[u * 3 + 1] * anchor[1] + mrot[u * 3 + 2] * anchor[2];
            trot[u * 4 + 3] = anchor[u] - ra;
        }
        if (p >= 0) {
            double t[16];
            mat4_mul(s->inv_rest + (size_t)p * 16, trot, t);
            mat4_mul(t, rest_b, t);
            mat4_mul(s->pose + (size_t)p * 16, t, pb);
        } else {
            mat4_mul(trot, rest_b, pb);
        }
    }
    if (m->has_root) {
        double r4[16], rr[9];
        static const char xyz[3] = { 'x', 'y', 'z' };
        euler_world(xyz, m->root_euler, 3, rr);
        mat4_identity(r4);
        for (int u = 0; u < 3; u++) {
            for (int v = 0; v < 3; v++)
                r4[u * 4 + v] = rr[u * 3 + v];
            r4[u * 4 + 3] = m->root_position[u];
        }
        for (int b = 0; b < s->B; b++)
            mat4_mul(r4, s->pose + (size_t)b * 16, s->pose + (size_t)b * 16);
    }
}

/* spring._push_out：返回有符号距离，dist < 0 时 dir 是推出方向。 */
static double push_out(const skel_collider_t *c, const double center[3], const double tail[3],
                       const double point[3], double hit_radius, double dir[3])
{
    double closest[3];
    if (!c->capsule) {
        memcpy(closest, center, sizeof(closest));
    } else {
        double seg[3], d[3];
        for (int i = 0; i < 3; i++) {
            seg[i] = tail[i] - center[i];
            d[i] = point[i] - center[i];
        }
        double seg_len2 = dot3(seg, seg);
        if (seg_len2 <= 1e-18) {
            memcpy(closest, center, sizeof(closest));
        } else {
            double t = dot3(d, seg) / seg_len2;
            t = clampd(t, 0.0, 1.0);
            for (int i = 0; i < 3; i++)
                closest[i] = center[i] + t * seg[i];
        }
    }
    double delta[3];
    for (int i = 0; i < 3; i++)
        delta[i] = point[i] - closest[i];
    double length = norm3(delta);
    double distance = length - hit_radius - c->radius;
    if (distance < 0.0)
        normalize3(delta, dir);
    else
        dir[0] = dir[1] = dir[2] = 0.0;
    return distance;
}

/* nxt = base_pos + normalize(nxt - base_pos) * length。 */
static void constrain_length(const double base_pos[3], double length, double nxt[3])
{
    double d[3], u[3];
    for (int i = 0; i < 3; i++)
        d[i] = nxt[i] - base_pos[i];
    normalize3(d, u);
    for (int i = 0; i < 3; i++)
        nxt[i] = base_pos[i] + u[i] * length;
}

/* SpringSimulator._simulate_pose（一个子步，步长 h）→ s->pose。 */
static void simulate_pose(sru_skel_t *s, const sru_motion_t *m, double h)
{
    pose_world(s, m);
    for (int c = 0; c < s->ncoll; c++) {
        const skel_collider_t *cl = &s->coll[c];
        const double *mb = s->pose + (size_t)cl->bone * 16;
        transform_point(mb, cl->offset, s->coll_center[c]);
        if (cl->capsule)
            transform_point(mb, cl->tail, s->coll_tail[c]);
        else
            memcpy(s->coll_tail[c], s->coll_center[c], 3 * sizeof(double));
    }
    for (int i = 0; i < s->njoint; i++) {
        int b = s->joint_order[i];
        const skel_joint_t *js = &s->jspec[b];
        int p = s->parents[b];
        double base[16];
        if (p < 0)
            memcpy(base, s->rel + (size_t)b * 16, sizeof(base));
        else
            mat4_mul(s->pose + (size_t)p * 16, s->rel + (size_t)b * 16, base);
        double base_pos[3] = { base[3], base[7], base[11] };
        double axis[3];
        rot_apply(base, js->axis_local, axis);
        normalize3(axis, axis);
        double *cur = s->cur + (size_t)b * 3, *prev = s->prev + (size_t)b * 3;
        double nxt[3];
        double ks = js->stiffness * h, kg = js->gravity_power * h, kd = 1.0 - js->drag;
        for (int u = 0; u < 3; u++)
            nxt[u] = ((cur[u] + (cur[u] - prev[u]) * kd) + axis[u] * ks) + js->gravity_dir[u] * kg;
        constrain_length(base_pos, js->length, nxt);
        for (int pass = 0; pass < COLLISION_PASSES; pass++) {
            int pushed = 0;
            for (int q = 0; q < js->ncoll; q++) {
                int ci = js->coll[q];
                if (ci < 0 || ci >= s->ncoll)
                    continue;
                double dir[3];
                double distance = push_out(&s->coll[ci], s->coll_center[ci], s->coll_tail[ci], nxt,
                                           js->hit_radius, dir);
                if (distance < 0.0) {
                    for (int u = 0; u < 3; u++)
                        nxt[u] = nxt[u] - dir[u] * distance;
                    constrain_length(base_pos, js->length, nxt);
                    pushed = 1;
                }
            }
            if (!pushed)
                break;
        }
        memcpy(prev, cur, 3 * sizeof(double));
        memcpy(cur, nxt, 3 * sizeof(double));
        double delta[3] = { nxt[0] - base_pos[0], nxt[1] - base_pos[1], nxt[2] - base_pos[2] };
        double rot[9], ra[16];
        rotation_between(axis, delta, rot);
        rotation_about(base_pos, rot, ra);
        mat4_mul(ra, base, s->pose + (size_t)b * 16);
    }
    /* _recompute_descendants：摇摆关节以下的非关节骨骼跟着父骨骼走 */
    for (int i = 0; i < s->ndesc; i++) {
        int b = s->desc_order[i], p = s->parents[b];
        if (p < 0)
            memcpy(s->pose + (size_t)b * 16, s->rel + (size_t)b * 16, 16 * sizeof(double));
        else
            mat4_mul(s->pose + (size_t)p * 16, s->rel + (size_t)b * 16, s->pose + (size_t)b * 16);
    }
}

int sru_skel_advance(sru_skel_t *s, const sru_motion_t *m, double dt, int use_spring,
                     uint32_t *weights_q16, int32_t *rot_q14, int32_t *trans_q20)
{
    if (!s || !m)
        return rt_fail("参数为空");
    for (int i = 0; i < SRU_MOTION_DIMS; i++)
        if (!isfinite(m->dims[i]))
            return rt_fail("Motion State 第 %d 维不是有限数", i);
    if (!isfinite(dt))
        return rt_fail("dt 不是有限数");

    if (use_spring && dt > 0.0) {
        double q = ceil(dt / FIXED_DT - 1e-9);
        long steps = q < 1.0 ? 1 : (q > 1e6 ? -1 : (long)q);
        if (steps < 0)
            return rt_fail("dt = %g 秒过长", dt);
        double h = dt / (double)steps;
        for (long k = 0; k < steps; k++)
            simulate_pose(s, m, h);
    } else {
        pose_world(s, m);           /* _base_pose，或 use_spring = 0 的 pose_world */
    }
    for (int b = 0; b < s->B; b++)
        mat4_mul(s->pose + (size_t)b * 16, s->ibm + (size_t)b * 16, s->skin + (size_t)b * 16);
    s->have_skin = 1;

    if (weights_q16)
        expression_weights_q16(s, m->dims, weights_q16);
    if (rot_q14 || trans_q20) {
        /* motion.quantize_skin_matrices：先全部检查范围，超范围报错、不写输出 */
        for (int b = 0; b < s->B; b++) {
            const double *k = s->skin + (size_t)b * 16;
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    double r = round_half_up(k[i * 4 + j] * (double)(1 << ROT_FRAC_BITS));
                    if (!(fabs(r) <= 32767.0))
                        return rt_fail("蒙皮旋转超出 int16 Q14 范围（骨骼 %d）", b);
                }
                double t = round_half_up(k[i * 4 + 3] * (double)(1 << TRANS_FRAC_BITS));
                if (!(fabs(t) < (double)(1 << 24)))
                    return rt_fail("蒙皮平移超出 int32 Q20 的 ±16 m 设计范围（骨骼 %d）", b);
            }
        }
        for (int b = 0; b < s->B; b++) {
            const double *k = s->skin + (size_t)b * 16;
            for (int i = 0; i < 3; i++) {
                if (rot_q14)
                    for (int j = 0; j < 3; j++)
                        rot_q14[(size_t)b * 9 + i * 3 + j] =
                            (int32_t)round_half_up(k[i * 4 + j] * (double)(1 << ROT_FRAC_BITS));
                if (trans_q20)
                    trans_q20[(size_t)b * 3 + i] =
                        (int32_t)round_half_up(k[i * 4 + 3] * (double)(1 << TRANS_FRAC_BITS));
            }
        }
    }
    return 0;
}

int sru_skel_tails(const sru_skel_t *s, double *xyz, uint32_t n)
{
    if (!s || !xyz)
        return rt_fail("参数为空");
    if (n < (uint32_t)s->njoint)
        return rt_fail("缓冲只有 %u 个关节，要 %d", n, s->njoint);
    for (int i = 0; i < s->njoint; i++)
        memcpy(xyz + (size_t)i * 3, s->cur + (size_t)s->joint_order[i] * 3, 3 * sizeof(double));
    return 0;
}

int sru_skel_skin_float(const sru_skel_t *s, double *mats, uint32_t n)
{
    if (!s || !mats)
        return rt_fail("参数为空");
    if (n < (uint32_t)s->B)
        return rt_fail("缓冲只有 %u 根骨骼，要 %d", n, s->B);
    if (!s->have_skin)
        return rt_fail("还没有调用过 sru_skel_advance");
    memcpy(mats, s->skin, (size_t)s->B * 16 * sizeof(double));
    return 0;
}

/* ---------------------------------------------------------------- 片段 */

struct sru_clip {
    uint32_t frames;
    double   fps;
    double  *dims;             /* frames × 18，已按 clamp_motion 转 float32 并钳制 */
    uint32_t has_body, has_root;
    double  *body;             /* frames × 36 */
    double  *root;             /* frames × 6：position[3], rotation_euler[3] */
};

void sru_clip_free(sru_clip_t *c)
{
    if (!c)
        return;
    free(c->dims);
    free(c->body);
    free(c->root);
    free(c);
}

uint32_t sru_clip_frames(const sru_clip_t *c) { return c ? c->frames : 0; }
double   sru_clip_fps(const sru_clip_t *c) { return c ? c->fps : 0.0; }

static char *read_text(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        rt_fail("打不开 %s", path);
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        rt_fail("读不了 %s 的长度", path);
        return NULL;
    }
    long n = ftell(f);
    rewind(f);
    if (n < 0) {
        fclose(f);
        rt_fail("读不了 %s 的长度", path);
        return NULL;
    }
    char *buf = malloc((size_t)n + 1);
    if (!buf) {
        fclose(f);
        rt_fail("内存不足");
        return NULL;
    }
    size_t got = fread(buf, 1, (size_t)n, f);
    fclose(f);
    if (got != (size_t)n) {
        free(buf);
        rt_fail("%s：读到 %zu / %ld 字节", path, got, n);
        return NULL;
    }
    buf[n] = '\0';
    *len = (size_t)n;
    return buf;
}

/* clips.read_clip：顶层是数组（fps 24）或对象（motion / frames，fps，可选 body / root）。 */
int sru_clip_load(const char *path, sru_clip_t **out)
{
    rt_clear_error();
    if (!out)
        return rt_fail("参数为空");
    *out = NULL;
    if (!path)
        return rt_fail("参数为空");
    size_t len = 0;
    char *text = read_text(path, &len);
    if (!text)
        return -1;
    const char *p = text;                         /* 跳过 UTF-8 BOM */
    if (len >= 3 && (unsigned char)p[0] == 0xEF && (unsigned char)p[1] == 0xBB &&
        (unsigned char)p[2] == 0xBF) {
        p += 3;
        len -= 3;
    }
    cJSON *j = cJSON_ParseWithLength(p, len);
    free(text);
    if (!j)
        return rt_fail("%s：JSON 解析失败", path);

    sru_clip_t *c = calloc(1, sizeof(*c));
    int rc = -1;
    if (!c) {
        rt_fail("内存不足");
        goto done;
    }
    const cJSON *motion = NULL, *body = NULL, *root = NULL;
    c->fps = 24.0;                                /* clips.DEFAULT_FPS */
    if (cJSON_IsArray(j)) {
        motion = j;
    } else if (cJSON_IsObject(j)) {
        motion = jget(j, "motion");
        if (!motion)
            motion = jget(j, "frames");
        const cJSON *fps = jget(j, "fps");
        if (fps && !cJSON_IsNull(fps)) {
            if (!cJSON_IsNumber(fps)) {
                rt_fail("%s：fps 不是数", path);
                goto done;
            }
            if (fps->valuedouble != 0.0)          /* `obj.get("fps", 24) or 24` */
                c->fps = fps->valuedouble;
        }
        body = jget(j, "body");
        root = jget(j, "root");
        if (body && cJSON_IsNull(body))
            body = NULL;
        if (root && cJSON_IsNull(root))
            root = NULL;
    }
    if (!cJSON_IsArray(motion) || cJSON_GetArraySize(motion) < 1) {
        rt_fail("%s：motion 必须是 (T,%d)", path, SRU_MOTION_DIMS);
        goto done;
    }
    c->frames = (uint32_t)cJSON_GetArraySize(motion);
    c->dims = malloc((size_t)c->frames * SRU_MOTION_DIMS * sizeof(double));
    if (!c->dims) {
        rt_fail("内存不足");
        goto done;
    }
    {
        uint32_t t = 0;
        const cJSON *row;
        cJSON_ArrayForEach(row, motion) {
            double *d = c->dims + (size_t)t * SRU_MOTION_DIMS;
            if (jvec(row, d, SRU_MOTION_DIMS, "motion 的一行")) {
                rt_fail("%s：motion 必须是 (T,%d)", path, SRU_MOTION_DIMS);
                goto done;
            }
            for (int i = 0; i < SRU_MOTION_DIMS; i++) {
                if (!isfinite(d[i])) {
                    rt_fail("%s：motion 含 NaN/Inf", path);
                    goto done;
                }
                d[i] = clamp_motion_f32(d[i], i);
            }
            t++;
        }
    }
    if (body) {
        if (!cJSON_IsArray(body) || (uint32_t)cJSON_GetArraySize(body) < c->frames) {
            rt_fail("%s：body 必须是 (T,6,6)，T >= %u", path, c->frames);
            goto done;
        }
        c->body = calloc((size_t)c->frames * 36, sizeof(double));
        if (!c->body) {
            rt_fail("内存不足");
            goto done;
        }
        uint32_t t = 0;
        const cJSON *fr;
        cJSON_ArrayForEach(fr, body) {
            if (t >= c->frames)
                break;
            if (!cJSON_IsArray(fr) || cJSON_GetArraySize(fr) != 6) {
                rt_fail("%s：body 第 %u 帧不是 6×6", path, t);
                goto done;
            }
            int r = 0;
            const cJSON *row;
            cJSON_ArrayForEach(row, fr) {
                if (jvec(row, c->body + (size_t)t * 36 + r * 6, 6, "body 的一行"))
                    goto done;
                r++;
            }
            t++;
        }
        c->has_body = 1;
    }
    if (root) {
        if (!cJSON_IsArray(root) || (uint32_t)cJSON_GetArraySize(root) < c->frames) {
            rt_fail("%s：root 必须是长度 >= %u 的数组", path, c->frames);
            goto done;
        }
        c->root = calloc((size_t)c->frames * 6, sizeof(double));
        if (!c->root) {
            rt_fail("内存不足");
            goto done;
        }
        static const double zero3[3] = { 0, 0, 0 };
        uint32_t t = 0;
        const cJSON *e;
        cJSON_ArrayForEach(e, root) {
            if (t >= c->frames)
                break;
            if (!cJSON_IsObject(e)) {
                rt_fail("%s：root 第 %u 帧不是对象", path, t);
                goto done;
            }
            if (jvec3_opt(e, "position", zero3, c->root + (size_t)t * 6, "root.position") ||
                jvec3_opt(e, "rotation_euler", zero3, c->root + (size_t)t * 6 + 3,
                          "root.rotation_euler"))
                goto done;
            t++;
        }
        c->has_root = 1;
    }
    rc = 0;
done:
    cJSON_Delete(j);
    if (rc == 0)
        *out = c;
    else
        sru_clip_free(c);
    return rc;
}

int sru_clip_frame(const sru_clip_t *c, uint32_t i, sru_motion_t *m)
{
    if (!c || !m)
        return rt_fail("参数为空");
    if (i >= c->frames)
        return rt_fail("帧号 %u 超出 0..%u", i, c->frames - 1);
    memset(m, 0, sizeof(*m));
    memcpy(m->dims, c->dims + (size_t)i * SRU_MOTION_DIMS, sizeof(m->dims));
    if (c->has_body) {
        m->has_body = 1;
        memcpy(m->body, c->body + (size_t)i * 36, sizeof(m->body));
    }
    if (c->has_root) {
        m->has_root = 1;
        memcpy(m->root_position, c->root + (size_t)i * 6, 3 * sizeof(double));
        memcpy(m->root_euler, c->root + (size_t)i * 6 + 3, 3 * sizeof(double));
    }
    return 0;
}
