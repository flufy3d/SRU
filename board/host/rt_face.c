/*
 * rt_face.c — 面捕 UDP 收包与 ARKit → Motion State（运行时库，M6.3）
 *
 * 照 sru/rig/ipad.py 与 sru/rig/motion.py::arkit_to_motion 移植，计划书已定事项第 62 条。
 * 支持三种 App 原生格式：
 *   - Live Link Face 原生 UDP（ARKit，版本 6，大端），ipad.py::parse_livelink_udp；
 *   - Live Link Face 1.5+ MetaHuman 实时 UDP（版本 1，小端，251 通道），ipad.py::parse_livelink_mh_udp；
 *   - iFacialMocap v1/v2 文本（`name-value|...|=head#x,y,z,...|`），ipad.py::parse_ifacialmocap，
 *     含桥自用的 `sru_meta-<seq>,<sent_ms>` 扩展（tools/fake_ipad.py 发，App 不发）。
 * ipad.py 里桥自定义的 Live Link JSON 只给 M3.3 的测试用，这里不支持（auto 遇到 `{` 开头报错）。
 *
 * 与 Python 逐位一致的范围（tests/test_host_face.py 核对）：ASCII 报文；数字是十进制
 * （可带符号、小数点、指数）或 inf / infinity / nan。Python 的 float() 还接受下划线分组
 * （`1_0`）和非 ASCII 空白，这里不接受，这类字段当成解析失败跳过（Python 会收下）。
 * 非有限值照 Python 原样传下去；实时程序在用之前自己检查（sru_live.c）。
 *
 * 收包线程只保留最新一包，并按包里的序号数丢包与乱序（同 UDPFaceReceiver）。
 */
#define _CRT_SECURE_NO_WARNINGS
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

#include "rt_internal.h"

/* sru/rig/motion.py 的 ARKIT_52（顺序就是 sru_face_packet_t::arkit 的下标）。 */
static const char *const ARKIT[SRU_ARKIT_COUNT] = {
    "eyeBlinkLeft", "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft",
    "eyeSquintLeft", "eyeWideLeft", "eyeBlinkRight", "eyeLookDownRight", "eyeLookInRight",
    "eyeLookOutRight", "eyeLookUpRight", "eyeSquintRight", "eyeWideRight", "jawForward",
    "jawLeft", "jawRight", "jawOpen", "mouthClose", "mouthFunnel", "mouthPucker", "mouthLeft",
    "mouthRight", "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthDimpleLeft", "mouthDimpleRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthPressLeft",
    "mouthPressRight", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthUpperUpLeft",
    "mouthUpperUpRight", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
    "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "noseSneerLeft",
    "noseSneerRight", "tongueOut",
};

enum {
    A_eyeBlinkLeft = 0, A_eyeLookDownLeft = 1, A_eyeLookInLeft = 2, A_eyeLookOutLeft = 3,
    A_eyeLookUpLeft = 4, A_eyeBlinkRight = 7, A_eyeLookDownRight = 8, A_eyeLookInRight = 9,
    A_eyeLookOutRight = 10, A_eyeLookUpRight = 11, A_jawOpen = 17, A_mouthClose = 18,
    A_mouthFunnel = 19, A_mouthPucker = 20, A_mouthSmileLeft = 23, A_mouthSmileRight = 24,
    A_mouthFrownLeft = 25, A_mouthFrownRight = 26, A_browDownLeft = 41, A_browDownRight = 42,
    A_browInnerUp = 43, A_browOuterUpLeft = 44, A_browOuterUpRight = 45,
};

const char *sru_arkit_name(uint32_t i)
{
    return i < SRU_ARKIT_COUNT ? ARKIT[i] : NULL;
}

/* ---------------------------------------------------------------- 文本小工具 */

/* Python str.strip() 在 ASCII 范围内认的空白。 */
static int py_space(unsigned char c)
{
    return c == ' ' || (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x1F);
}

typedef struct { const char *p; size_t n; } span_t;

static span_t sp_strip(span_t s)
{
    while (s.n && py_space((unsigned char)s.p[0])) { s.p++; s.n--; }
    while (s.n && py_space((unsigned char)s.p[s.n - 1])) s.n--;
    return s;
}

static span_t sp_lstrip_q(span_t s)
{
    while (s.n && s.p[0] == '?') { s.p++; s.n--; }
    return s;
}

static long sp_find(span_t s, char c)
{
    const char *q = s.n ? memchr(s.p, c, s.n) : NULL;
    return q ? (long)(q - s.p) : -1;
}

static long sp_rfind(span_t s, char c)
{
    for (size_t i = s.n; i-- > 0;)
        if (s.p[i] == c)
            return (long)i;
    return -1;
}

static int sp_eq(span_t s, const char *z)
{
    size_t n = strlen(z);
    return s.n == n && memcmp(s.p, z, n) == 0;
}

static int sp_ieq(span_t s, const char *z)
{
    size_t n = strlen(z);
    if (s.n != n)
        return 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char a = (unsigned char)s.p[i], b = (unsigned char)z[i];
        if (a >= 'A' && a <= 'Z') a = (unsigned char)(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = (unsigned char)(b - 'A' + 'a');
        if (a != b)
            return 0;
    }
    return 1;
}

/* Python float(s)：先去两端空白；十进制或 inf / infinity / nan（大小写不限，可带符号）。 */
static int py_float(span_t s, double *out)
{
    s = sp_strip(s);
    if (!s.n || s.n > 400)
        return -1;
    if (memchr(s.p, 0, s.n))
        return -1;
    char buf[416];
    memcpy(buf, s.p, s.n);
    buf[s.n] = '\0';
    const char *p = buf;
    int neg = 0;
    if (*p == '+' || *p == '-') {
        neg = *p == '-';
        p++;
    }
    span_t w = { p, strlen(p) };
    if (sp_ieq(w, "inf") || sp_ieq(w, "infinity")) {
        *out = neg ? -INFINITY : INFINITY;
        return 0;
    }
    if (sp_ieq(w, "nan")) {
        *out = neg ? -NAN : NAN;
        return 0;
    }
    /* 只认十进制：digits [. digits] [e[+-]digits]，整数部分与小数部分至少一边有数字。 */
    const char *q = p;
    int nd = 0;
    while (*q >= '0' && *q <= '9') { q++; nd++; }
    if (*q == '.') {
        q++;
        while (*q >= '0' && *q <= '9') { q++; nd++; }
    }
    if (!nd)
        return -1;
    if (*q == 'e' || *q == 'E') {
        q++;
        if (*q == '+' || *q == '-')
            q++;
        if (!(*q >= '0' && *q <= '9'))
            return -1;
        while (*q >= '0' && *q <= '9')
            q++;
    }
    if (*q)
        return -1;
    char *end;
    *out = strtod(buf, &end);
    return *end ? -1 : 0;
}

/* Python int(s)：去空白，可带符号，十进制。 */
static int py_int(span_t s, int64_t *out)
{
    s = sp_strip(s);
    if (!s.n || s.n > 30)
        return -1;
    if (memchr(s.p, 0, s.n))
        return -1;
    char buf[32];
    memcpy(buf, s.p, s.n);
    buf[s.n] = '\0';
    const char *p = buf;
    if (*p == '+' || *p == '-')
        p++;
    if (!*p)
        return -1;
    for (const char *q = p; *q; q++)
        if (*q < '0' || *q > '9')
            return -1;
    char *end;
    *out = strtoll(buf, &end, 10);
    return *end ? -1 : 0;
}

/* ipad.py::_arkit_key 后再查 ARKIT_52；返回下标或 -1。 */
static int arkit_index(span_t name)
{
    name = sp_strip(name);
    for (int i = 0; i < SRU_ARKIT_COUNT; i++)
        if (sp_eq(name, ARKIT[i]))
            return i;
    for (int i = 0; i < SRU_ARKIT_COUNT; i++)
        if (sp_ieq(name, ARKIT[i]))
            return i;
    if (name.n >= 2 && name.p[name.n - 2] == '_' &&
        (name.p[name.n - 1] == 'L' || name.p[name.n - 1] == 'R')) {
        char buf[96];
        size_t b = name.n - 2;
        const char *suf = name.p[name.n - 1] == 'L' ? "Left" : "Right";
        if (b + strlen(suf) < sizeof(buf)) {
            memcpy(buf, name.p, b);
            strcpy(buf + b, suf);
            span_t c = { buf, strlen(buf) };
            for (int i = 0; i < SRU_ARKIT_COUNT; i++)
                if (sp_eq(c, ARKIT[i]))
                    return i;
            for (int i = 0; i < SRU_ARKIT_COUNT; i++)
                if (sp_ieq(c, ARKIT[i]))
                    return i;
        }
    }
    return -1;
}

/* ---------------------------------------------------------------- iFacialMocap */

/* ipad.py::_parse_meta：text 里 & 换成 -，按 | 切，第一个 sru_meta 开头的段。 */
static void parse_meta(span_t text, sru_face_packet_t *out)
{
    size_t i = 0;
    while (i <= text.n) {
        size_t j = i;
        while (j < text.n && text.p[j] != '|')
            j++;
        span_t tok = sp_lstrip_q(sp_strip((span_t){ text.p + i, j - i }));
        if (tok.n >= 8 && memcmp(tok.p, "sru_meta", 8) == 0) {
            /* rsplit("-", 1)，& 也算 - */
            long cut = -1;
            for (size_t k = tok.n; k-- > 0;)
                if (tok.p[k] == '-' || tok.p[k] == '&') {
                    cut = (long)k;
                    break;
                }
            if (cut < 0)
                return;
            span_t value = { tok.p + cut + 1, tok.n - (size_t)cut - 1 };
            long c1 = sp_find(value, ',');
            if (c1 < 0)
                return;
            span_t a = { value.p, (size_t)c1 };
            span_t rest = { value.p + c1 + 1, value.n - (size_t)c1 - 1 };
            long c2 = sp_find(rest, ',');
            span_t b = { rest.p, c2 < 0 ? rest.n : (size_t)c2 };
            int64_t seq;
            double sent;
            if (py_int(a, &seq) || py_float(b, &sent))
                return;
            out->has_seq = 1;
            out->seq = seq;
            out->has_sent = 1;
            out->sent_ms = sent;
            return;
        }
        i = j + 1;
    }
}

static int parse_ifm(span_t text, sru_face_packet_t *out)
{
    size_t i = 0;
    while (i <= text.n) {
        size_t j = i;
        while (j < text.n && text.p[j] != '|')
            j++;
        span_t part = sp_strip((span_t){ text.p + i, j - i });
        i = j + 1;
        if (!part.n)
            continue;
        if (part.p[0] == '=') {
            span_t body = sp_strip((span_t){ part.p + 1, part.n - 1 });
            long h = sp_find(body, '#');
            if (h < 0)
                continue;
            span_t kind = sp_strip((span_t){ body.p, (size_t)h });
            span_t raw = { body.p + h + 1, body.n - (size_t)h - 1 };
            /* raw 里的 & 当逗号；每项 float，失败记 0。只用前三项。 */
            double nums[3] = { 0, 0, 0 };
            int cnt = 0;
            size_t a = 0;
            while (a <= raw.n) {
                size_t b = a;
                while (b < raw.n && raw.p[b] != ',' && raw.p[b] != '&')
                    b++;
                double v;
                if (py_float((span_t){ raw.p + a, b - a }, &v))
                    v = 0.0;
                if (cnt < 3)
                    nums[cnt] = v;
                cnt++;
                a = b + 1;
            }
            if (sp_eq(kind, "head") && cnt >= 3) {
                /* iFacialMocap 发欧拉角 X, Y, Z → (yaw, pitch, roll) = (Y, X, Z) */
                out->head_deg[0] = nums[1];
                out->head_deg[1] = nums[0];
                out->head_deg[2] = nums[2];
            }
            continue;
        }
        span_t tok = sp_lstrip_q(part);
        long amp = sp_find(tok, '&'), dash = sp_find(tok, '-');
        long cut;
        if (amp >= 0 && (dash < 0 || amp < dash))
            cut = sp_rfind(tok, '&');
        else if (dash >= 0)
            cut = sp_rfind(tok, '-');
        else
            continue;
        double v;
        if (py_float((span_t){ tok.p + cut + 1, tok.n - (size_t)cut - 1 }, &v))
            continue;
        int k = arkit_index((span_t){ tok.p, (size_t)cut });
        if (k >= 0)
            out->arkit[k] = v / 100.0;
    }
    parse_meta(text, out);
    return 0;
}

/* ---------------------------------------------------------------- Live Link Face */

static uint32_t be32(const uint8_t *p)
{
    return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3];
}

static int parse_livelink(const uint8_t *d, size_t n, sru_face_packet_t *out)
{
    size_t off = 0;
#define NEED(k) do { if (off + (k) > n) return rt_fail("Live Link 包被截断"); } while (0)
    NEED(1);
    if (d[0] != SRU_LIVELINK_VERSION)
        return rt_fail("不支持的 Live Link 包版本 %u", d[0]);
    off = 1;
    for (int s = 0; s < 2; s++) {
        NEED(4);
        int32_t len = (int32_t)be32(d + off);
        off += 4;
        if (len < 0 || len > 4096 || off + (size_t)len > n)
            return rt_fail(s ? "Live Link 主体名长度不对" : "Live Link 设备号长度不对");
        off += (size_t)len;
    }
    NEED(16);
    uint32_t frame = be32(d + off);
    off += 16;
    NEED(1);
    uint32_t count = d[off++];
    if (count != 52 && count != 61)
        return rt_fail("Live Link 曲线个数 %u 不对", count);
    if (off + (size_t)count * 4 > n)
        return rt_fail("Live Link 曲线数组被截断");
#undef NEED
    float curve[61];
    for (uint32_t i = 0; i < count; i++) {
        uint32_t u = be32(d + off + 4 * i);
        memcpy(&curve[i], &u, 4);
    }
    for (int i = 0; i < SRU_ARKIT_COUNT; i++)
        out->arkit[i] = (double)curve[i];
    if (count == 61)
        for (int i = 0; i < 3; i++)
            out->head_deg[i] = (double)curve[52 + i];
    out->has_seq = 1;
    out->seq = frame;
    return 0;
}

/* ---------------------------------------------------------------- Live Link Face 1.5+ MetaHuman */

static uint32_t le16(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8; }
static uint32_t le32(const uint8_t *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

/*
 * ipad.py::parse_livelink_mh_udp（小端 v1）：
 *   u16 version (=1) | u16 device_id_len | device_id | u32 frame | f32 subframe | u32 fps_num |
 *   u32 fps_den | u16 count | u16[count]（0..65535 → 0..1）| f32[6] 头部姿态（可选）
 * 251 个 CTRL_expressions 通道按 Ada.dna 的下标（ipad.py 的 _MH_IDX）映射到 ARKit 通道。
 */
static int parse_livelink_mh(const uint8_t *d, size_t n, sru_face_packet_t *out)
{
    if (n < 4)
        return rt_fail("Live Link MetaHuman 包被截断");
    uint32_t version = le16(d), dev = le16(d + 2);
    if (version != SRU_LIVELINK_MH_VERSION)
        return rt_fail("不支持的 Live Link MetaHuman 版本 %u", version);
    size_t off = 4 + (size_t)dev;
    if (dev > 4096 || off + 18 > n)
        return rt_fail("Live Link MetaHuman 设备号长度不对或包头被截断");
    uint32_t frame = le32(d + off);
    uint32_t count = le16(d + off + 16);
    off += 18;
    if (count < 192 || off + (size_t)count * 2 > n)
        return rt_fail("Live Link MetaHuman 曲线个数 %u 不对", count);
#define V(i) ((double)le16(d + off + 2 * (i)) / 65535.0)
    double *a = out->arkit;
    a[A_browDownLeft] = V(0);
    a[A_browDownRight] = V(1);
    a[A_browInnerUp] = 0.5 * (V(4) + V(5));
    a[A_browOuterUpLeft] = V(6);
    a[A_browOuterUpRight] = V(7);
    a[A_eyeBlinkLeft] = V(10);
    a[A_eyeBlinkRight] = V(11);
    a[A_eyeLookUpLeft] = V(30);
    a[A_eyeLookUpRight] = V(31);
    a[A_eyeLookDownLeft] = V(32);
    a[A_eyeLookDownRight] = V(33);
    a[A_eyeLookOutLeft] = V(34);      /* eyeLookLeftL */
    a[A_eyeLookInRight] = V(35);      /* eyeLookLeftR */
    a[A_eyeLookInLeft] = V(36);       /* eyeLookRightL */
    a[A_eyeLookOutRight] = V(37);     /* eyeLookRightR */
    a[A_mouthSmileLeft] = V(77);
    a[A_mouthSmileRight] = V(78);
    a[A_mouthFrownLeft] = V(85);
    a[A_mouthFrownRight] = V(86);
    a[A_mouthPucker] = 0.25 * (V(91) + V(92) + V(93) + V(94));
    a[A_mouthFunnel] = 0.25 * (V(99) + V(100) + V(101) + V(102));
    a[A_mouthClose] = 0.25 * (V(103) + V(104) + V(105) + V(106));
    a[A_jawOpen] = V(191);
#undef V
    off += (size_t)count * 2;
    if (off + 24 <= n) {
        float pose[3];
        for (int i = 0; i < 3; i++) {
            uint32_t u = le32(d + off + 4 * i);
            memcpy(&pose[i], &u, 4);
        }
        /* iPad Air 4 实测（ipad.py）：pose[0] = yaw、pose[1] = -roll、pose[2] = -pitch */
        out->head_deg[0] = (double)pose[0];
        out->head_deg[1] = -(double)pose[2];
        out->head_deg[2] = -(double)pose[1];
    }
    out->has_seq = 1;
    out->seq = frame;
    return 0;
}

int sru_face_parse(const void *data, size_t n, int protocol, sru_face_packet_t *out)
{
    rt_clear_error();
    if (!out || (!data && n))
        return rt_fail("sru_face_parse：参数为空");
    memset(out, 0, sizeof(*out));
    const uint8_t *d = data;
    if (protocol == SRU_FACE_AUTO) {
        if (n >= 1 && d[0] == SRU_LIVELINK_VERSION) {
            protocol = SRU_FACE_LIVELINK;
        } else if (n >= 4 && d[0] == 0x01 && d[1] == 0x00) {
            protocol = SRU_FACE_LIVELINK_MH;
        } else {
            span_t t = sp_strip((span_t){ (const char *)d, n });
            if (t.n && t.p[0] == '{')
                return rt_fail("Live Link JSON（桥自定义格式）不支持");
            protocol = SRU_FACE_IFACIALMOCAP;
        }
    }
    out->protocol = (uint32_t)protocol;
    if (protocol == SRU_FACE_LIVELINK)
        return parse_livelink(d, n, out);
    if (protocol == SRU_FACE_LIVELINK_MH)
        return parse_livelink_mh(d, n, out);
    if (protocol == SRU_FACE_IFACIALMOCAP)
        return parse_ifm(sp_strip((span_t){ (const char *)d, n }), out);
    return rt_fail("未知协议 %d", protocol);
}

/* ---------------------------------------------------------------- ARKit → Motion State */

/* Python 的 min(max(v, lo), hi)：NaN 原样通过。 */
static double py_clamp(double v, double lo, double hi)
{
    v = (lo > v) ? lo : v;
    return (hi < v) ? hi : v;
}

int sru_face_to_motion(const sru_face_packet_t *p, const double camera[3], sru_motion_t *m)
{
    rt_clear_error();
    if (!p || !m)
        return rt_fail("sru_face_to_motion：参数为空");
    memset(m, 0, sizeof(*m));
    const double *g = p->arkit;
    double gaze_x = 0.5 * (g[A_eyeLookInLeft] + g[A_eyeLookOutRight]) -
                    0.5 * (g[A_eyeLookOutLeft] + g[A_eyeLookInRight]);
    double gaze_y = 0.5 * (g[A_eyeLookUpLeft] + g[A_eyeLookUpRight]) -
                    0.5 * (g[A_eyeLookDownLeft] + g[A_eyeLookDownRight]);
    double v[SRU_MOTION_DIMS];
    v[0] = py_clamp(p->head_deg[0] / 30.0, -1.0, 1.0);
    v[1] = py_clamp(p->head_deg[1] / 20.0, -1.0, 1.0);
    v[2] = py_clamp(p->head_deg[2] / 20.0, -1.0, 1.0);
    v[3] = py_clamp(g[A_eyeBlinkLeft], 0.0, 1.0);
    v[4] = py_clamp(g[A_eyeBlinkRight], 0.0, 1.0);
    v[5] = py_clamp(gaze_x, -1.0, 1.0);
    v[6] = py_clamp(gaze_y, -1.0, 1.0);
    v[7] = py_clamp(g[A_browInnerUp] + 0.5 * (g[A_browOuterUpLeft] + g[A_browOuterUpRight]), 0.0,
                    1.0);
    v[8] = py_clamp(0.5 * (g[A_browDownLeft] + g[A_browDownRight]), 0.0, 1.0);
    v[9] = py_clamp(g[A_jawOpen], 0.0, 1.0);
    v[10] = py_clamp(0.5 * (g[A_mouthSmileLeft] + g[A_mouthSmileRight]), 0.0, 1.0);
    v[11] = py_clamp(0.5 * (g[A_mouthFrownLeft] + g[A_mouthFrownRight]), 0.0, 1.0);
    v[12] = py_clamp(g[A_mouthFunnel], 0.0, 1.0);
    v[13] = py_clamp(g[A_mouthPucker], 0.0, 1.0);
    v[14] = py_clamp(g[A_mouthClose], 0.0, 1.0);
    for (int i = 0; i < 3; i++) {
        /* np.clip(np.asarray(camera, float32), -1, 1)：先转 float32 再夹 */
        double c = camera ? (double)(float)camera[i] : 0.0;
        v[15 + i] = py_clamp(c, -1.0, 1.0);
    }
    /* Python 存进 float32 数组 */
    for (int i = 0; i < SRU_MOTION_DIMS; i++)
        m->dims[i] = (double)(float)v[i];
    return 0;
}

/* ---------------------------------------------------------------- 时钟 */

double sru_wall_ms(void)
{
#ifdef _WIN32
    FILETIME ft;
    GetSystemTimePreciseAsFileTime(&ft);
    uint64_t t = (uint64_t)ft.dwHighDateTime << 32 | ft.dwLowDateTime;   /* 100 ns，自 1601 年 */
    return (double)(t - 116444736000000000ull) / 1e4;
#else
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec * 1e3 + tv.tv_usec / 1e3;
#endif
}

/* ---------------------------------------------------------------- 收包线程 */

#ifdef _WIN32
typedef SOCKET sock_t;
#define BAD_SOCK INVALID_SOCKET
#define close_sock closesocket
#else
typedef int sock_t;
#define BAD_SOCK (-1)
#define close_sock close
#endif

struct sru_face_rx {
    sock_t   sock;
    int      protocol;
    volatile int stop;
#ifdef _WIN32
    HANDLE   thread;
    CRITICAL_SECTION lock;
#else
    pthread_t thread;
    pthread_mutex_t lock;
#endif
    int      have;
    sru_face_packet_t latest;
    sru_face_stats_t  st;
    int      have_seq;
    int64_t  last_seq;
    uint16_t port;
};

static void rx_lock(sru_face_rx_t *r)
{
#ifdef _WIN32
    EnterCriticalSection(&r->lock);
#else
    pthread_mutex_lock(&r->lock);
#endif
}

static void rx_unlock(sru_face_rx_t *r)
{
#ifdef _WIN32
    LeaveCriticalSection(&r->lock);
#else
    pthread_mutex_unlock(&r->lock);
#endif
}

#ifdef _WIN32
static DWORD WINAPI rx_main(LPVOID arg)
#else
static void *rx_main(void *arg)
#endif
{
    sru_face_rx_t *r = arg;
    enum { RX_BUF = 65536 };
    uint8_t *b = malloc(RX_BUF);
    while (b && !r->stop) {
        int n = (int)recv(r->sock, (char *)b, RX_BUF, 0);
        double now = sru_wall_ms();
        if (n < 0)
            continue;       /* 超时（250 ms）或被关闭 */
        sru_face_packet_t p;
        int bad = sru_face_parse(b, (size_t)n, r->protocol, &p) != 0;
        p.recv_ms = now;
        rx_lock(r);
        if (bad) {
            r->st.bad++;
        } else {
            if (p.has_seq && r->have_seq) {
                if (p.seq > r->last_seq + 1)
                    r->st.seq_gaps += (uint64_t)(p.seq - r->last_seq - 1);
                else if (p.seq <= r->last_seq)
                    r->st.reordered++;
            }
            if (p.has_seq && (!r->have_seq || p.seq > r->last_seq)) {
                r->last_seq = p.seq;
                r->have_seq = 1;
            }
            r->latest = p;
            r->have = 1;
            r->st.packets++;
        }
        rx_unlock(r);
    }
    free(b);
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

int sru_face_rx_open(const char *bind_addr, uint16_t port, int protocol, sru_face_rx_t **out)
{
    rt_clear_error();
    if (!out)
        return rt_fail("sru_face_rx_open：out 为空");
    *out = NULL;
#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa))
        return rt_fail("WSAStartup 失败");
#endif
    sru_face_rx_t *r = calloc(1, sizeof(*r));
    if (!r)
        return rt_fail("内存不足");
    r->protocol = protocol;
    r->sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (r->sock == BAD_SOCK) {
        free(r);
        return rt_fail("建 UDP 套接字失败");
    }
    struct sockaddr_in a;
    memset(&a, 0, sizeof(a));
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    if (inet_pton(AF_INET, bind_addr ? bind_addr : "0.0.0.0", &a.sin_addr) != 1) {
        close_sock(r->sock);
        free(r);
        return rt_fail("地址 %s 不对", bind_addr);
    }
#ifdef _WIN32
    DWORD tmo = 250;
    setsockopt(r->sock, SOL_SOCKET, SO_RCVTIMEO, (const char *)&tmo, sizeof(tmo));
    int rcvbuf = 1 << 20;
    setsockopt(r->sock, SOL_SOCKET, SO_RCVBUF, (const char *)&rcvbuf, sizeof(rcvbuf));
#else
    struct timeval tmo = { 0, 250000 };
    setsockopt(r->sock, SOL_SOCKET, SO_RCVTIMEO, &tmo, sizeof(tmo));
#endif
    if (bind(r->sock, (struct sockaddr *)&a, sizeof(a))) {
        close_sock(r->sock);
        free(r);
        return rt_fail("绑定 UDP 端口 %u 失败", (unsigned)port);
    }
    struct sockaddr_in got;
    socklen_t gl = sizeof(got);
    if (!getsockname(r->sock, (struct sockaddr *)&got, &gl))
        r->port = ntohs(got.sin_port);
#ifdef _WIN32
    InitializeCriticalSection(&r->lock);
    r->thread = CreateThread(NULL, 0, rx_main, r, 0, NULL);
    if (!r->thread) {
        DeleteCriticalSection(&r->lock);
        close_sock(r->sock);
        free(r);
        return rt_fail("建收包线程失败");
    }
#else
    pthread_mutex_init(&r->lock, NULL);
    if (pthread_create(&r->thread, NULL, rx_main, r)) {
        close_sock(r->sock);
        free(r);
        return rt_fail("建收包线程失败");
    }
#endif
    *out = r;
    return 0;
}

uint16_t sru_face_rx_port(const sru_face_rx_t *r)
{
    return r ? r->port : 0;
}

int sru_face_rx_latest(sru_face_rx_t *r, sru_face_packet_t *p, sru_face_stats_t *st)
{
    rt_clear_error();
    if (!r)
        return rt_fail("sru_face_rx_latest：参数为空");
    rx_lock(r);
    int have = r->have;
    if (have && p)
        *p = r->latest;
    if (st)
        *st = r->st;
    rx_unlock(r);
    return have;
}

void sru_face_rx_close(sru_face_rx_t *r)
{
    if (!r)
        return;
    r->stop = 1;
#ifdef _WIN32
    WaitForSingleObject(r->thread, 2000);
    CloseHandle(r->thread);
    close_sock(r->sock);
    DeleteCriticalSection(&r->lock);
    WSACleanup();
#else
    pthread_join(r->thread, NULL);
    close_sock(r->sock);
    pthread_mutex_destroy(&r->lock);
#endif
    free(r);
}
