/*
 * rt_cage.c — 运行时库动画的整数段：控制点更新、模板展开、视图变换、提交顺序、邻接表、
 * 根面片表打包。接口见 sru_rt.h 的「动画 → 整数段」一节。
 *
 * 逐位对照的 Python 金模型（tests/test_host_cage.py 逐位核对）：
 *   sru_cage_update    sru/rig/control_update.py::ControlUpdateData.from_asset + update
 *   sru_cage_stencils  sru/core/golden.py::build_stencil_terms + apply_stencils
 *                      （mode 0：每个控制点就是一个笼顶点，cage[patch_indices]）
 *   sru_cage_view      sru/core/golden.py::view_transform（CPU 分支，np.rint = 半到偶）
 *   sru_cage_order     sru/core/golden.py::depth_bucket_order（输入已是视图空间）
 *   sru_cage_edges     sru/core/stitch_stream.py::edge_table（规范化同 stitch._canon_edges）
 *   sru_cage_patches   上面整条链 + sru/board/patchrec.py::pack，字段取法照
 *                      tools/rtl/cases_gbuf_disp.py::_gbuf_disp_streams
 *
 * 全部是整数运算（视图变换只在 |acc| >= 2^53 这种实际不会出现的情况下走一次与 numpy
 * 相同的双精度路径，见 view_round）。乘加按 numpy int64 的补码回绕语义写成无符号运算，
 * 避免 C 的有符号溢出未定义行为；算术右移依赖 gcc 对有符号数右移的定义（算术移位）。
 *
 * 并行：sru_cage_create 建一个固定线程池（Win32 线程；其它平台 pthread；做完一个任务先
 * 自旋几十微秒再睡，一帧里背靠背的几个阶段不用每次唤醒），每个阶段把面片 / 顶点按线程
 * 数等分。结果与线程数无关（每个输出只由一个线程写；邻接表的哈希分区内部按原顺序处理，
 * 分区之间互不影响）。工作线程里不调用 rt_fail（错误串是每线程一份），只置错误码，由
 * 调用线程报告。
 *
 * 数据布局：模板项在建立时整理成 CSR（每项 u32 = 笼顶点号 | Q14 权重 << 16），并把项集合
 * 相同的行去重（相邻面片的边界控制点），每帧只算不同的行；sru_cage_patches 的视图变换
 * 经行映射直接从唯一行取点，不先展开成 P × 16 × 3。
 *
 * sru_cage_patches 的计时：stencils_s = 笼顶点转 4 个一组 + 唯一行求和；view_s = 经行映射
 * 取点 + 视图变换；order_s = 最近深度 + 计数排序；edges_s = 规范化 + 分组 + 编号；
 * pack_s = 写记录。
 *
 * 一个 sru_cage_t 同一时刻只能在一个线程里调用。
 */
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE4_2__)
#include <nmmintrin.h>
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <pthread.h>
#include <time.h>
#include <unistd.h>
#endif

#include "rt_internal.h"
#include "third_party/cjson/cJSON.h"

#define ROT_FRAC_BITS   14
#define TRANS_FRAC_BITS 20
#define EXPR_Q16_BITS   16          /* control_update.EXPR_FRAC_BITS：蒙皮按 Q16 位置算 */
#define VIEW_FRAC_BITS  12
#define MAX_THREADS     64

/* ---------------------------------------------------------------- 小工具 */

/* numpy int64 的补码回绕：乘加按无符号算再转回有符号。 */
static inline int64_t wmul(int64_t a, int64_t b) { return (int64_t)((uint64_t)a * (uint64_t)b); }
static inline int64_t wadd(int64_t a, int64_t b) { return (int64_t)((uint64_t)a + (uint64_t)b); }

/* control_update.round_shift：(x + 2^(s-1)) >> s，算术右移（向最近、半数向上）。 */
static inline int64_t round_shift(int64_t x, unsigned s)
{
    return wadd(x, (int64_t)1 << (s - 1)) >> s;
}

/* golden.round_div(a, 2^s)：按绝对值「加一半再整除」，再带回符号（半数远离零）。 */
static inline int64_t round_div_pow2(int64_t a, unsigned s)
{
    uint64_t mag = a < 0 ? (uint64_t)0 - (uint64_t)a : (uint64_t)a;
    uint64_t half = s ? (uint64_t)1 << (s - 1) : 0;
    mag = (mag + half) >> s;
    return a < 0 ? (int64_t)((uint64_t)0 - mag) : (int64_t)mag;
}

/* Python 的 a // d（d > 0，向负无穷取整）。 */
static inline int64_t floor_div(int64_t a, int64_t d)
{
    int64_t q = a / d;
    if ((a % d) != 0 && a < 0)
        q--;
    return q;
}

static double now_s(void)
{
#ifdef _WIN32
    static LARGE_INTEGER f;
    LARGE_INTEGER c;
    if (!f.QuadPart)
        QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
#endif
}

static void *xmalloc(size_t n)
{
    return malloc(n ? n : 1);
}

static void *xcalloc(size_t n, size_t sz)
{
    return calloc(n ? n : 1, sz ? sz : 1);
}

/* [lo, hi) 按线程等分。 */
static inline void split_range(uint32_t n, int tid, int nthr, uint32_t *lo, uint32_t *hi)
{
    *lo = (uint32_t)(((uint64_t)n * (uint64_t)tid) / (uint64_t)nthr);
    *hi = (uint32_t)(((uint64_t)n * (uint64_t)(tid + 1)) / (uint64_t)nthr);
}

/* ---------------------------------------------------------------- 线程池 */

typedef void (*job_fn)(void *ctx, int tid, int nthr);

#ifdef _WIN32
typedef SRWLOCK            pool_lock_t;
typedef CONDITION_VARIABLE pool_cond_t;
typedef HANDLE             pool_thread_t;
#define LOCK(l)          AcquireSRWLockExclusive(l)
#define UNLOCK(l)        ReleaseSRWLockExclusive(l)
#define WAIT(cv, l)      SleepConditionVariableSRW(cv, l, INFINITE, 0)
#define WAKE_ALL(cv)     WakeAllConditionVariable(cv)
#else
typedef pthread_mutex_t    pool_lock_t;
typedef pthread_cond_t     pool_cond_t;
typedef pthread_t          pool_thread_t;
#define LOCK(l)          pthread_mutex_lock(l)
#define UNLOCK(l)        pthread_mutex_unlock(l)
#define WAIT(cv, l)      pthread_cond_wait(cv, l)
#define WAKE_ALL(cv)     pthread_cond_broadcast(cv)
#endif

typedef struct pool {
    int           n;                /* 线程总数（含调用线程） */
    pool_thread_t th[MAX_THREADS];
    int           started;          /* 已建好的工作线程数 */
    pool_lock_t   lk;
    pool_cond_t   cv_go, cv_done;
    job_fn        fn;
    void         *ctx;
    atomic_ullong gen;              /* 每发一个任务加 1 */
    atomic_int    pending;          /* 还没做完的工作线程数 */
    atomic_int    quit;
} pool_t;

typedef struct worker_arg {
    pool_t *p;
    int     tid;
} worker_arg_t;

/*
 * 一帧里几个阶段背靠背地发任务，线程每次都睡下再被唤醒要几十微秒。所以工作线程做完
 * 一个任务后先自旋等一小会儿（几十微秒，带 pause），等不到再睡在条件变量上；调用线程
 * 等完成时也一样。gen 只在锁内修改、睡前在锁内复查，pending 归零的线程在锁内唤醒，
 * 不会丢唤醒。
 */
#define POOL_SPIN 20000

static inline void cpu_relax(void)
{
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

static void worker_loop(pool_t *p, int tid)
{
    unsigned long long seen = 0;
    for (;;) {
        unsigned long long g = atomic_load(&p->gen);
        for (int i = 0; i < POOL_SPIN && g == seen && !atomic_load(&p->quit); i++) {
            cpu_relax();
            g = atomic_load(&p->gen);
        }
        if (g == seen) {
            LOCK(&p->lk);
            while ((g = atomic_load(&p->gen)) == seen && !atomic_load(&p->quit))
                WAIT(&p->cv_go, &p->lk);
            UNLOCK(&p->lk);
        }
        if (atomic_load(&p->quit))
            return;
        seen = g;
        p->fn(p->ctx, tid, p->n);
        if (atomic_fetch_sub(&p->pending, 1) == 1) {
            LOCK(&p->lk);
            WAKE_ALL(&p->cv_done);
            UNLOCK(&p->lk);
        }
    }
}

#ifdef _WIN32
static DWORD WINAPI worker_main(LPVOID arg)
{
    worker_arg_t *w = (worker_arg_t *)arg;
    pool_t *p = w->p;
    int tid = w->tid;
    free(w);
    worker_loop(p, tid);
    return 0;
}
#else
static void *worker_main(void *arg)
{
    worker_arg_t *w = (worker_arg_t *)arg;
    pool_t *p = w->p;
    int tid = w->tid;
    free(w);
    worker_loop(p, tid);
    return NULL;
}
#endif

static int cpu_count(void)
{
#ifdef _WIN32
    DWORD n = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    return n ? (int)n : 1;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
#endif
}

static void pool_stop(pool_t *p)
{
    if (!p->started)
        return;
    LOCK(&p->lk);
    atomic_store(&p->quit, 1);
    WAKE_ALL(&p->cv_go);
    UNLOCK(&p->lk);
    for (int i = 0; i < p->started; i++) {
#ifdef _WIN32
        WaitForSingleObject(p->th[i], INFINITE);
        CloseHandle(p->th[i]);
#else
        pthread_join(p->th[i], NULL);
#endif
    }
    p->started = 0;
#ifndef _WIN32
    pthread_mutex_destroy(&p->lk);
    pthread_cond_destroy(&p->cv_go);
    pthread_cond_destroy(&p->cv_done);
#endif
}

static int pool_start(pool_t *p, int n)
{
    memset(p, 0, sizeof(*p));
    p->n = n;
#ifdef _WIN32
    InitializeSRWLock(&p->lk);
    InitializeConditionVariable(&p->cv_go);
    InitializeConditionVariable(&p->cv_done);
#else
    pthread_mutex_init(&p->lk, NULL);
    pthread_cond_init(&p->cv_go, NULL);
    pthread_cond_init(&p->cv_done, NULL);
#endif
    for (int i = 1; i < n; i++) {
        worker_arg_t *w = malloc(sizeof(*w));
        if (!w)
            goto fail;
        w->p = p;
        w->tid = i;
#ifdef _WIN32
        HANDLE h = CreateThread(NULL, 0, worker_main, w, 0, NULL);
        if (!h) {
            free(w);
            goto fail;
        }
        p->th[p->started++] = h;
#else
        if (pthread_create(&p->th[p->started], NULL, worker_main, w) != 0) {
            free(w);
            goto fail;
        }
        p->started++;
#endif
    }
    return 0;
fail:
    pool_stop(p);
    return -1;
}

/* 所有线程各跑一次 fn(ctx, tid, n)，调用线程是 tid 0；返回时全部完成。 */
static void pool_run(pool_t *p, job_fn fn, void *ctx)
{
    if (p->n <= 1) {
        fn(ctx, 0, 1);
        return;
    }
    p->fn = fn;
    p->ctx = ctx;
    atomic_store(&p->pending, p->n - 1);
    LOCK(&p->lk);
    atomic_fetch_add(&p->gen, 1);           /* 顺序一致的原子写：fn / ctx 先于它可见 */
    WAKE_ALL(&p->cv_go);
    UNLOCK(&p->lk);
    fn(ctx, 0, p->n);
    for (int i = 0; i < POOL_SPIN && atomic_load(&p->pending); i++)
        cpu_relax();
    if (atomic_load(&p->pending)) {
        LOCK(&p->lk);
        while (atomic_load(&p->pending))
            WAIT(&p->cv_done, &p->lk);
        UNLOCK(&p->lk);
    }
}

/* ---------------------------------------------------------------- 句柄 */

struct sru_cage {
    uint32_t V, P, mode, nexpr, nbones, max_terms;
    uint32_t cfb, efb, swf, sfb;
    int16_t *rest;                  /* V × 3，Q12 */

    /* 蒙皮：权重 <= 0 的槽在金模型里不参与（nz = wk > 0），这里也跳过。 */
    int32_t *sk_idx;                /* V × 4 */
    int32_t *sk_w;                  /* V × 4 */

    /* 表情增量按顶点转置成 CSR：顶点 v 的项在 [ex_off[v], ex_off[v+1])。 */
    uint32_t *ex_off;               /* V + 1 */
    uint32_t *ex_e;                 /* 表情号 */
    int32_t  *ex_d;                 /* 3 个分量 */
    uint32_t *wbuf;                 /* nexpr，本帧权重（不足的补 0） */

    /* 模板：每项 u32 = 笼顶点号 | (Q14 权重 << 16)；权重 0 的项不存。建立时先按 P × 16 行
     * 排（st_rowoff / st_term，建完即释放），再去重成唯一行（ur_*），row_map 把每个控制点
     * 映射到唯一行（mode 0：直接映射到笼顶点）。 */
    uint32_t *st_rowoff;
    uint32_t *st_term;
    uint32_t  n_urow;
    uint32_t *ur_off;               /* n_urow + 1 */
    uint32_t *ur_term;
    uint32_t *row_map;              /* P × 16 */

    /* 每帧工作区 */
    int32_t  *cage4;                /* V × 4（x, y, z, 0），模板展开的 gather 源 */
    int32_t  *uval;                 /* n_urow × 4：唯一行的结果（x, y, z, 0） */
    int32_t  *cview;                /* P × 48 */
    int64_t  *dmin;                 /* P */
    int64_t  *bkt;                  /* P */
    uint32_t *cnt;                  /* 计数排序的桶 */
    size_t    cnt_cap;
    uint32_t *order;                /* P */
    uint32_t *tmp_u32;              /* P，归并排序的临时区 */

    /* 邻接表工作区（N = 4P 项） */
    int32_t  *ekey;                 /* N × 12：规范化的边（4 个点） */
    uint64_t *ehash;                /* N */
    uint8_t  *epart;                /* N：哈希分区号（= 处理它的线程号） */
    uint64_t *etab;                 /* 每线程一张哈希表（项的写法见 egroup_job） */
    uint32_t  etab_tcap;            /* 每张表的容量（2 的幂，>= 2N + 1） */
    uint32_t *erep;                 /* N：每项所在组的代表项（首次出现） */
    uint32_t *ecnt_rep;             /* N：代表项上的「不同面片数」 */
    uint32_t *elast_rep;            /* N：代表项上最近计入的面片号 */
    uint32_t *eid;                  /* N */
    uint8_t  *eflip;                /* P */
    uint32_t *ecount;               /* N */
    uint32_t  n_edges;

    pool_t pool;
};

/* ---------------------------------------------------------------- 建立 */

/* 把（可能嵌套的）JSON 数组拍平成 int64，最多 cap 个；返回个数，-1 表示不是数字。 */
static long flatten_json(const cJSON *j, int64_t *out, size_t cap, size_t *n)
{
    if (cJSON_IsNumber(j)) {
        if (*n < cap)
            out[*n] = (int64_t)j->valuedouble;
        (*n)++;
        return 0;
    }
    if (!cJSON_IsArray(j))
        return -1;
    const cJSON *e;
    cJSON_ArrayForEach(e, j) {
        if (flatten_json(e, out, cap, n) < 0)
            return -1;
    }
    return 0;
}

static size_t count_json(const cJSON *j)
{
    if (cJSON_IsNumber(j))
        return 1;
    size_t n = 0;
    const cJSON *e;
    if (cJSON_IsArray(j))
        cJSON_ArrayForEach(e, j) n += count_json(e);
    return n;
}

/* 取 JSON 数字数组（嵌套也行）为 int64；缺键或空数组时 *n = 0、*out = NULL。 */
static int json_ints(const cJSON *obj, const char *key, int64_t **out, size_t *n,
                     const char *what)
{
    *out = NULL;
    *n = 0;
    const cJSON *j = obj ? cJSON_GetObjectItemCaseSensitive(obj, key) : NULL;
    if (!j || cJSON_IsNull(j))
        return 0;
    size_t total = count_json(j);
    int64_t *buf = xmalloc(total * sizeof(int64_t));
    if (!buf)
        return rt_fail("内存不足");
    size_t got = 0;
    if (flatten_json(j, buf, total, &got) < 0 || got != total) {
        free(buf);
        return rt_fail("%s 的 %s 不是整数数组", what, key);
    }
    *out = buf;
    *n = total;
    return 0;
}

static int json_int(const cJSON *obj, const char *key, int64_t dflt, int64_t *v)
{
    const cJSON *j = obj ? cJSON_GetObjectItemCaseSensitive(obj, key) : NULL;
    *v = cJSON_IsNumber(j) ? (int64_t)j->valuedouble : dflt;
    return 0;
}

/* SKIN：cp_bone_indices / cp_bone_weights（V × 4）与 skin_weight_frac（覆盖文件头）。 */
static int build_skin(sru_cage_t *c, const sru_asset_t *a)
{
    const cJSON *s = a->j_skin;
    int64_t swf;
    json_int(s, "skin_weight_frac", a->skin_weight_frac, &swf);
    if (swf < 0 || swf > 30)
        return rt_fail("skin_weight_frac %lld 超出范围", (long long)swf);
    c->swf = (uint32_t)swf;
    c->sk_idx = xcalloc((size_t)c->V * 4, sizeof(int32_t));
    c->sk_w = xcalloc((size_t)c->V * 4, sizeof(int32_t));
    if (!c->sk_idx || !c->sk_w)
        return rt_fail("内存不足");
    int64_t *bi = NULL, *bw = NULL;
    size_t nbi = 0, nbw = 0;
    if (json_ints(s, "cp_bone_indices", &bi, &nbi, "SKIN") ||
        json_ints(s, "cp_bone_weights", &bw, &nbw, "SKIN")) {
        free(bi);
        return -1;
    }
    int rc = 0;
    if (nbi && nbi != (size_t)c->V * 4) {
        rc = rt_fail("SKIN cp_bone_indices 有 %zu 项，应为 V × 4 = %u", nbi, c->V * 4);
        goto out;
    }
    if (nbw && nbw != (size_t)c->V * 4) {
        rc = rt_fail("SKIN cp_bone_weights 有 %zu 项，应为 V × 4 = %u", nbw, c->V * 4);
        goto out;
    }
    uint32_t nb = 0;
    for (size_t i = 0; i < (size_t)c->V * 4; i++) {
        int64_t idx = nbi ? bi[i] : 0;
        int64_t w = nbw ? bw[i] : 0;
        /* 金模型按 int32 读入（np.asarray(..., dtype=np.int32)）。 */
        int32_t w32 = (int32_t)w, i32 = (int32_t)idx;
        if (w32 > 0) {
            if (i32 < 0) {
                rc = rt_fail("SKIN 顶点 %zu 的骨骼号 %d 为负", i / 4, i32);
                goto out;
            }
            if ((uint32_t)i32 + 1 > nb)
                nb = (uint32_t)i32 + 1;
        }
        c->sk_idx[i] = i32;
        c->sk_w[i] = w32;
    }
    c->nbones = nb;
out:
    free(bi);
    free(bw);
    return rc;
}

/* 一条表情 -> (cps, dx, dy, dz)，照 control_update.expression_arrays。 */
static int expr_entry(const cJSON *entry, int64_t **cps, int64_t **dx, int64_t **dy,
                      int64_t **dz, size_t *n, int e)
{
    *cps = *dx = *dy = *dz = NULL;
    *n = 0;
    if (!cJSON_IsObject(entry))
        return rt_fail("EXPR 第 %d 条不是对象", e);
    if (cJSON_GetObjectItemCaseSensitive(entry, "cps")) {
        size_t n0, n1, n2, n3;
        if (json_ints(entry, "cps", cps, &n0, "EXPR") || json_ints(entry, "dx", dx, &n1, "EXPR") ||
            json_ints(entry, "dy", dy, &n2, "EXPR") || json_ints(entry, "dz", dz, &n3, "EXPR"))
            return -1;
        if (n1 != n0 || n2 != n0 || n3 != n0)
            return rt_fail("EXPR 第 %d 条 cps/dx/dy/dz 长度不一致", e);
        *n = n0;
        return 0;
    }
    const cJSON *items = cJSON_GetObjectItemCaseSensitive(entry, "increments");
    if (!cJSON_IsArray(items))
        return 0;
    size_t m = (size_t)cJSON_GetArraySize(items);
    if (!m)
        return 0;
    *cps = xmalloc(m * sizeof(int64_t));
    *dx = xmalloc(m * sizeof(int64_t));
    *dy = xmalloc(m * sizeof(int64_t));
    *dz = xmalloc(m * sizeof(int64_t));
    if (!*cps || !*dx || !*dy || !*dz)
        return rt_fail("内存不足");
    size_t i = 0;
    const cJSON *it;
    cJSON_ArrayForEach(it, items) {
        const char *keys[4] = { "cp", "dx", "dy", "dz" };
        int64_t *dst[4] = { *cps, *dx, *dy, *dz };
        for (int k = 0; k < 4; k++) {
            const cJSON *v = cJSON_GetObjectItemCaseSensitive(it, keys[k]);
            if (!cJSON_IsNumber(v))
                return rt_fail("EXPR 第 %d 条第 %zu 项缺 %s", e, i, keys[k]);
            dst[k][i] = (int64_t)v->valuedouble;
        }
        i++;
    }
    *n = m;
    return 0;
}

/*
 * EXPR：按顶点转置成 CSR。同一条表情里一个顶点出现多次时，金模型的
 * `acc[cps, 0] += w * dx` 只保留最后一次（numpy 花式索引赋值），这里也只留最后一项。
 */
static int build_expr(sru_cage_t *c, const sru_asset_t *a)
{
    const cJSON *x = a->j_expr;
    int64_t efb = 16;                   /* 没有 EXPR 块：EXPR_FRAC_BITS_DEFAULT */
    if (x)
        json_int(x, "expr_frac_bits", 12, &efb);   /* 有块但缺键：read_sru 取 12 */
    if (efb <= 0 || efb > 40)
        return rt_fail("expr_frac_bits %lld 超出范围", (long long)efb);
    if ((uint32_t)efb < c->cfb)
        return rt_fail("expr_frac_bits %lld 小于 ctrl_frac_bits %u", (long long)efb, c->cfb);
    c->efb = (uint32_t)efb;

    const cJSON *inc = x ? cJSON_GetObjectItemCaseSensitive(x, "increments") : NULL;
    uint32_t ne = cJSON_IsArray(inc) ? (uint32_t)cJSON_GetArraySize(inc) : 0;
    c->nexpr = ne;
    c->wbuf = xcalloc(ne, sizeof(uint32_t));
    c->ex_off = xcalloc((size_t)c->V + 1, sizeof(uint32_t));
    uint32_t *last = xmalloc((size_t)c->V * sizeof(uint32_t));
    uint32_t *stamp = xcalloc(c->V, sizeof(uint32_t));
    if (!c->wbuf || !c->ex_off || !last || !stamp) {
        free(last);
        free(stamp);
        return rt_fail("内存不足");
    }

    /* 两遍：先数每个顶点几项，再填。 */
    int rc = 0;
    for (int pass = 0; pass < 2 && !rc; pass++) {
        uint32_t *fill = NULL;
        if (pass == 1) {
            for (uint32_t v = 0; v < c->V; v++)
                c->ex_off[v + 1] += c->ex_off[v];
            uint32_t tot = c->ex_off[c->V];
            c->ex_e = xmalloc((size_t)tot * sizeof(uint32_t));
            c->ex_d = xmalloc((size_t)tot * 3 * sizeof(int32_t));
            fill = xmalloc((size_t)c->V * sizeof(uint32_t));
            if (!c->ex_e || !c->ex_d || !fill) {
                free(fill);
                rc = rt_fail("内存不足");
                break;
            }
            memcpy(fill, c->ex_off, (size_t)c->V * sizeof(uint32_t));
        }
        memset(stamp, 0, (size_t)c->V * sizeof(uint32_t));
        int e = 0;
        const cJSON *entry;
        cJSON_ArrayForEach(entry, inc) {
            int64_t *cps, *dx, *dy, *dz;
            size_t n;
            if (expr_entry(entry, &cps, &dx, &dy, &dz, &n, e)) {
                rc = -1;
            } else {
                for (size_t i = 0; i < n && !rc; i++) {
                    if (cps[i] < 0 || cps[i] >= (int64_t)c->V)
                        rc = rt_fail("EXPR 第 %d 条的顶点号 %lld 越界（V = %u）", e,
                                     (long long)cps[i], c->V);
                    else if (dx[i] < INT32_MIN || dx[i] > INT32_MAX || dy[i] < INT32_MIN ||
                             dy[i] > INT32_MAX || dz[i] < INT32_MIN || dz[i] > INT32_MAX)
                        rc = rt_fail("EXPR 第 %d 条的增量超出 int32", e);
                }
                if (!rc) {
                    /* 每个顶点最后一次出现的位置。 */
                    for (size_t i = 0; i < n; i++) {
                        uint32_t v = (uint32_t)cps[i];
                        stamp[v] = (uint32_t)e + 1;
                        last[v] = (uint32_t)i;
                    }
                    for (size_t i = 0; i < n; i++) {
                        uint32_t v = (uint32_t)cps[i];
                        if (stamp[v] != (uint32_t)e + 1 || last[v] != (uint32_t)i)
                            continue;
                        if (pass == 0) {
                            c->ex_off[v + 1]++;
                        } else {
                            uint32_t k = fill[v]++;
                            c->ex_e[k] = (uint32_t)e;
                            c->ex_d[3 * (size_t)k + 0] = (int32_t)dx[i];
                            c->ex_d[3 * (size_t)k + 1] = (int32_t)dy[i];
                            c->ex_d[3 * (size_t)k + 2] = (int32_t)dz[i];
                        }
                    }
                }
            }
            free(cps);
            free(dx);
            free(dy);
            free(dz);
            if (rc)
                break;
            e++;
        }
        free(fill);
    }
    free(last);
    free(stamp);
    return rc;
}

static int cmp_u32(const void *a, const void *b)
{
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

/*
 * 相邻面片的边界控制点常由同一组（笼顶点, 权重）算出：把每行的项排序后去重，只算
 * 不同的行（正式资产 258 048 行里 154 374 行不同，项数 144 万降到 75 万）。整数精确和
 * 与项的顺序无关（int64 补码加法可交换），所以结果不变。
 */
static int dedupe_rows(sru_cage_t *c)
{
    size_t rows = (size_t)c->P * 16;
    uint32_t *off = c->st_rowoff, *term = c->st_term;
    for (size_t r = 0; r < rows; r++) {
        uint32_t *t = term + off[r];
        size_t n = off[r + 1] - off[r];
        if (n <= 24) {
            for (size_t i = 1; i < n; i++) {           /* 插入排序：多数行很短 */
                uint32_t v = t[i];
                size_t j = i;
                for (; j > 0 && t[j - 1] > v; j--)
                    t[j] = t[j - 1];
                t[j] = v;
            }
        } else {
            qsort(t, n, sizeof(uint32_t), cmp_u32);
        }
    }
    size_t tsz = 1;
    while (tsz < 2 * rows + 1)
        tsz <<= 1;
    uint32_t *tab = xcalloc(tsz, sizeof(uint32_t));     /* 0 = 空，否则唯一行号 + 1 */
    uint32_t *first = xmalloc(rows * sizeof(uint32_t));  /* 唯一行 -> 首次出现的原行 */
    c->row_map = xmalloc(rows * sizeof(uint32_t));
    if (!tab || !first || !c->row_map) {
        free(tab);
        free(first);
        return rt_fail("内存不足");
    }
    uint32_t nu = 0;
    size_t nterm = 0;
    for (size_t r = 0; r < rows; r++) {
        const uint32_t *t = term + off[r];
        uint32_t n = off[r + 1] - off[r];
        uint64_t h = 0x9E3779B97F4A7C15ULL ^ n;
        for (uint32_t i = 0; i < n; i++)
            h = (h ^ t[i]) * 0x100000001B3ULL;
        h ^= h >> 29;
        size_t s = (size_t)h & (tsz - 1);
        for (;;) {
            uint32_t v = tab[s];
            if (!v) {
                tab[s] = nu + 1;
                first[nu] = (uint32_t)r;
                c->row_map[r] = nu++;
                nterm += n;
                break;
            }
            uint32_t q = first[v - 1];
            if (off[q + 1] - off[q] == n && !memcmp(term + off[q], t, (size_t)n * 4)) {
                c->row_map[r] = v - 1;
                break;
            }
            s = (s + 1) & (tsz - 1);
        }
    }
    free(tab);
    c->n_urow = nu;
    c->ur_off = xmalloc(((size_t)nu + 1) * sizeof(uint32_t));
    c->ur_term = xmalloc((nterm ? nterm : 1) * sizeof(uint32_t));
    if (!c->ur_off || !c->ur_term) {
        free(first);
        return rt_fail("内存不足");
    }
    size_t k = 0;
    for (uint32_t u = 0; u < nu; u++) {
        uint32_t q = first[u], n = off[q + 1] - off[q];
        c->ur_off[u] = (uint32_t)k;
        memcpy(c->ur_term + k, term + off[q], (size_t)n * 4);
        k += n;
    }
    c->ur_off[nu] = (uint32_t)k;
    free(first);
    free(c->st_rowoff);
    free(c->st_term);
    c->st_rowoff = c->st_term = NULL;
    return 0;
}

/* 模板：照 golden.build_stencil_terms（n = min(len(loc), len(w))，索引 neigh[loc]）。 */
static int build_stencils(sru_cage_t *c, const sru_asset_t *a)
{
    uint32_t P = c->P;
    if (c->mode == 0) {
        /* 控制点就是笼顶点：行映射直接指向 cage4（gather 源每帧由笼顶点填）。 */
        c->row_map = xmalloc((size_t)P * 16 * sizeof(uint32_t));
        if (!c->row_map)
            return rt_fail("内存不足");
        for (size_t i = 0; i < (size_t)P * 16; i++) {
            if (a->patch_idx[i] >= c->V)
                return rt_fail("面片 %zu 的控制点号 %u 越界（V = %u）", i / 16, a->patch_idx[i],
                               c->V);
            c->row_map[i] = a->patch_idx[i];
        }
        c->max_terms = 1;
        return 0;
    }
    if (!a->st_off)
        return rt_fail("模板面片缺少 STENCIL 块");
    if (a->stencil_frac_bits > 40)
        return rt_fail("stencil_frac_bits %u 超出范围", a->stencil_frac_bits);
    c->sfb = a->stencil_frac_bits;
    size_t rows = (size_t)P * 16;
    if (c->mode == 1) {
        for (size_t r = 0; r < rows; r++)
            if (a->loc_off[r] > a->loc_off[r + 1])
                return rt_fail("PATCH 行局部索引偏移不单调（行 %zu）", r);
    }
    c->st_rowoff = xcalloc(rows + 1, sizeof(uint32_t));
    if (!c->st_rowoff)
        return rt_fail("内存不足");
    uint32_t kmax = 0;
    for (int pass = 0; pass < 2; pass++) {
        size_t k = 0;
        for (uint32_t p = 0; p < P; p++) {
            uint32_t nb0 = a->nb_off[p], nbn = a->nb_off[p + 1] - a->nb_off[p];
            for (uint32_t r = 0; r < 16; r++) {
                size_t row = (size_t)p * 16 + r;
                uint32_t rid = a->row_tmpl[row];
                if (rid >= a->n_tmpl)
                    return rt_fail("面片 %u 行 %u 的模板号 %u 越界（%u 个）", p, r, rid, a->n_tmpl);
                uint32_t w0 = a->st_off[rid], nw = a->st_off[rid + 1] - w0;
                const uint8_t *loc;
                uint32_t nloc;
                if (c->mode == 2) {
                    loc = a->st_slot + w0;
                    nloc = nw;
                } else {
                    loc = a->loc + a->loc_off[row];
                    nloc = a->loc_off[row + 1] - a->loc_off[row];
                }
                if (nloc > kmax)
                    kmax = nloc;
                uint32_t n = nloc < nw ? nloc : nw;
                if (pass == 1)
                    c->st_rowoff[row] = (uint32_t)k;
                for (uint32_t j = 0; j < n; j++) {
                    if (loc[j] >= nbn)
                        return rt_fail("面片 %u 行 %u 的局部索引 %u 越界（邻域 %u 个）", p, r,
                                       loc[j], nbn);
                    uint32_t v = a->nb[nb0 + loc[j]];
                    if (v >= c->V)
                        return rt_fail("面片 %u 的邻域笼顶点 %u 越界（V = %u）", p, v, c->V);
                    int16_t w = a->st_w[w0 + j];
                    if (w == 0)
                        continue;       /* 权重 0 的项对精确和没有贡献 */
                    if (pass == 1)
                        c->st_term[k] = v | ((uint32_t)(uint16_t)w << 16);
                    k++;
                }
            }
        }
        if (pass == 0) {
            c->st_term = xmalloc(k * sizeof(uint32_t));
            if (!c->st_term)
                return rt_fail("内存不足");
        } else {
            c->st_rowoff[rows] = (uint32_t)k;
        }
    }
    c->max_terms = kmax;
    return dedupe_rows(c);
}

int sru_cage_create(const sru_asset_t *a, int threads, sru_cage_t **out)
{
    if (!out)
        return rt_fail("out 为空");
    *out = NULL;
    if (!a)
        return rt_fail("资产为空");
    if (a->patch_mode > 2)
        return rt_fail("未知 PATCH mode %u", a->patch_mode);
    if (a->num_ctrl > 65536)
        return rt_fail("笼顶点数 %u 超过 65536", a->num_ctrl);
    if (a->ctrl_frac_bits > 30)
        return rt_fail("ctrl_frac_bits %u 超出范围", a->ctrl_frac_bits);
    sru_cage_t *c = calloc(1, sizeof(*c));
    if (!c)
        return rt_fail("内存不足");
    c->V = a->num_ctrl;
    c->P = a->num_patches;
    c->mode = a->patch_mode;
    c->cfb = a->ctrl_frac_bits;
    c->rest = xmalloc((size_t)c->V * 3 * sizeof(int16_t));
    if (!c->rest) {
        sru_cage_free(c);
        return rt_fail("内存不足");
    }
    memcpy(c->rest, a->ctrl, (size_t)c->V * 3 * sizeof(int16_t));
    if (build_skin(c, a) || build_expr(c, a) || build_stencils(c, a)) {
        sru_cage_free(c);
        return -1;
    }
    if ((int64_t)c->swf + TRANS_FRAC_BITS - (int64_t)c->cfb <= 0) {
        sru_cage_free(c);
        return rt_fail("蒙皮总移位 skin_weight_frac + 20 - ctrl_frac_bits 必须为正");
    }

    int n = threads > 0 ? threads : cpu_count();
    if (n > MAX_THREADS)
        n = MAX_THREADS;
    if (n < 1)
        n = 1;

    size_t P = c->P, N = P * 4;
    c->cage4 = xcalloc((size_t)c->V * 4, sizeof(int32_t));
    c->uval = xmalloc(((size_t)c->n_urow * 4 + 4) * sizeof(int32_t));
    c->cview = xmalloc(P * 48 * sizeof(int32_t));
    c->dmin = xmalloc(P * sizeof(int64_t));
    c->bkt = xmalloc(P * sizeof(int64_t));
    c->order = xmalloc(P * sizeof(uint32_t));
    c->tmp_u32 = xmalloc(P * sizeof(uint32_t));
    c->ekey = xmalloc(N * 12 * sizeof(int32_t));
    c->ehash = xmalloc(N * sizeof(uint64_t));
    c->epart = xmalloc(N);
    c->etab_tcap = 1;
    while (c->etab_tcap < 2 * N + 1)
        c->etab_tcap <<= 1;
    c->etab = xmalloc((size_t)n * c->etab_tcap * sizeof(uint64_t));
    c->erep = xmalloc(N * sizeof(uint32_t));
    c->ecnt_rep = xmalloc(N * sizeof(uint32_t));
    c->elast_rep = xmalloc(N * sizeof(uint32_t));
    c->eid = xmalloc(N * sizeof(uint32_t));
    c->eflip = xmalloc(P);
    c->ecount = xmalloc(N * sizeof(uint32_t));
    c->cnt_cap = P + 65536 + 2;
    c->cnt = xmalloc(c->cnt_cap * sizeof(uint32_t));
    if (!c->cage4 || !c->uval || !c->cview || !c->dmin || !c->bkt || !c->order || !c->tmp_u32 ||
        !c->ekey || !c->ehash || !c->epart || !c->etab || !c->erep || !c->ecnt_rep ||
        !c->elast_rep || !c->eid || !c->eflip || !c->ecount || !c->cnt) {
        sru_cage_free(c);
        return rt_fail("内存不足");
    }

    if (pool_start(&c->pool, n)) {
        sru_cage_free(c);
        return rt_fail("建线程池失败（%d 个线程）", n);
    }
    *out = c;
    return 0;
}

void sru_cage_free(sru_cage_t *c)
{
    if (!c)
        return;
    pool_stop(&c->pool);
    void *bufs[] = { c->rest, c->sk_idx, c->sk_w, c->ex_off, c->ex_e, c->ex_d, c->wbuf,
                     c->st_rowoff, c->st_term, c->ur_off, c->ur_term, c->row_map, c->cage4,
                     c->uval, c->cview, c->dmin, c->bkt, c->cnt, c->order, c->tmp_u32,
                     c->ekey, c->ehash, c->epart,
                     c->etab, c->erep, c->ecnt_rep, c->elast_rep, c->eid, c->eflip, c->ecount };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++)
        free(bufs[i]);
    free(c);
}

int sru_cage_get_info(const sru_cage_t *c, sru_cage_info_t *info)
{
    if (!c || !info)
        return rt_fail("参数为空");
    info->num_ctrl = c->V;
    info->num_expr = c->nexpr;
    info->num_bones = c->nbones;
    info->num_patches = c->P;
    info->max_terms = c->max_terms;
    info->threads = (uint32_t)c->pool.n;
    return 0;
}

/* ---------------------------------------------------------------- 控制点更新 */

typedef struct upd_ctx {
    sru_cage_t    *c;
    const int32_t *rot, *trans;
    int16_t       *out;
    uint32_t       sat[MAX_THREADS];
} upd_ctx_t;

static void upd_job(void *vctx, int tid, int nthr)
{
    upd_ctx_t *x = vctx;
    sru_cage_t *c = x->c;
    uint32_t lo, hi, sat = 0;
    split_range(c->V, tid, nthr, &lo, &hi);
    const unsigned efb = c->efb, up = c->efb - c->cfb;
    const unsigned to_trans = ROT_FRAC_BITS + EXPR_Q16_BITS - TRANS_FRAC_BITS;
    const unsigned total = c->swf + TRANS_FRAC_BITS - c->cfb;
    for (uint32_t v = lo; v < hi; v++) {
        /* 1. 表情增量 Σ α_e Δ_e（Q16 精确和，舍入一次）。 */
        int64_t acc[3] = { 0, 0, 0 };
        for (uint32_t k = c->ex_off[v]; k < c->ex_off[v + 1]; k++) {
            int64_t w = c->wbuf[c->ex_e[k]];
            if (!w)
                continue;
            const int32_t *d = c->ex_d + 3 * (size_t)k;
            acc[0] = wadd(acc[0], wmul(w, d[0]));
            acc[1] = wadd(acc[1], wmul(w, d[1]));
            acc[2] = wadd(acc[2], wmul(w, d[2]));
        }
        int64_t D[3];
        for (int i = 0; i < 3; i++)
            D[i] = wadd((int64_t)((uint64_t)(int64_t)c->rest[3 * (size_t)v + i] << up),
                        round_shift(acc[i], efb));
        /* 2. 蒙皮：Σ w_j (R_j D 舍入到 Q20 + t_j)，再舍入到 Q12。 */
        int64_t s[3] = { 0, 0, 0 };
        for (int k = 0; k < 4; k++) {
            int64_t wk = c->sk_w[4 * (size_t)v + k];
            if (wk <= 0)
                continue;
            uint32_t b = (uint32_t)c->sk_idx[4 * (size_t)v + k];
            const int32_t *r = x->rot + 9 * (size_t)b;
            const int32_t *t = x->trans + 3 * (size_t)b;
            for (int i = 0; i < 3; i++) {
                int64_t p30 = wadd(wadd(wmul(r[3 * i], D[0]), wmul(r[3 * i + 1], D[1])),
                                   wmul(r[3 * i + 2], D[2]));
                int64_t p20 = wadd(round_shift(p30, to_trans), t[i]);
                s[i] = wadd(s[i], wmul(wk, p20));
            }
        }
        for (int i = 0; i < 3; i++) {
            int64_t raw = round_shift(s[i], total);
            if (raw < INT16_MIN) {
                raw = INT16_MIN;
                sat++;
            } else if (raw > INT16_MAX) {
                raw = INT16_MAX;
                sat++;
            }
            x->out[3 * (size_t)v + i] = (int16_t)raw;
        }
    }
    x->sat[tid] = sat;
}

int sru_cage_update(sru_cage_t *c, const uint32_t *weights_q16, uint32_t nexpr,
                    const int32_t *rot_q14, const int32_t *trans_q20, uint32_t nbones,
                    int16_t *cage_out, uint32_t *saturated)
{
    if (!c || !cage_out)
        return rt_fail("参数为空");
    if (nexpr > c->nexpr)
        return rt_fail("表情权重 %u 个，多于资产的 %u 个", nexpr, c->nexpr);
    if (nexpr && !weights_q16)
        return rt_fail("weights_q16 为空");
    if (nbones < c->nbones)
        return rt_fail("蒙皮矩阵 %u 行，资产至少要 %u 行", nbones, c->nbones);
    if (c->nbones && (!rot_q14 || !trans_q20))
        return rt_fail("rot_q14 / trans_q20 为空");
    memset(c->wbuf, 0, (size_t)c->nexpr * sizeof(uint32_t));
    if (nexpr)
        memcpy(c->wbuf, weights_q16, (size_t)nexpr * sizeof(uint32_t));
    upd_ctx_t x;
    memset(&x, 0, sizeof(x));
    x.c = c;
    x.rot = rot_q14;
    x.trans = trans_q20;
    x.out = cage_out;
    pool_run(&c->pool, upd_job, &x);
    if (saturated) {
        uint32_t s = 0;
        for (int i = 0; i < c->pool.n; i++)
            s += x.sat[i];
        *saturated = s;
    }
    return 0;
}

/* ---------------------------------------------------------------- 模板展开 */

typedef struct st_ctx {
    sru_cage_t *c;
    int32_t    *out;                /* 展开到 P × 16 × 3（sru_cage_stencils） */
    int         err[MAX_THREADS];
} st_ctx_t;

/* 唯一行：Σ w · cage（int64 精确），再 round_div(2^sfb)，写进 uval（x, y, z, 0）。 */
static void st_job(void *vctx, int tid, int nthr)
{
    st_ctx_t *x = vctx;
    sru_cage_t *c = x->c;
    uint32_t lo, hi;
    split_range(c->n_urow, tid, nthr, &lo, &hi);
    const int32_t *g = c->cage4;
    const uint32_t *term = c->ur_term;
    const unsigned sfb = c->sfb;
    int err = 0;
    for (uint32_t u = lo; u < hi; u++) {
        uint32_t k0 = c->ur_off[u], k1 = c->ur_off[u + 1];
        int64_t acc[4];
#ifdef __AVX2__
        /* 每项一次：(x, y, z, 0) 符号扩展到 4 个 64 位通道，乘权重（_mm256_mul_epi32 是
         * 低 32 位有符号相乘得 64 位，精确），64 位累加。两路累加器错开依赖。 */
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        uint32_t k = k0;
        for (; k + 1 < k1; k += 2) {
            uint32_t u0 = term[k], u1 = term[k + 1];
            __m256i v0 = _mm256_cvtepi32_epi64(
                _mm_loadu_si128((const __m128i *)(g + 4 * (size_t)(u0 & 0xFFFFu))));
            __m256i v1 = _mm256_cvtepi32_epi64(
                _mm_loadu_si128((const __m128i *)(g + 4 * (size_t)(u1 & 0xFFFFu))));
            a0 = _mm256_add_epi64(a0, _mm256_mul_epi32(
                v0, _mm256_set1_epi64x((int64_t)(int16_t)(u0 >> 16))));
            a1 = _mm256_add_epi64(a1, _mm256_mul_epi32(
                v1, _mm256_set1_epi64x((int64_t)(int16_t)(u1 >> 16))));
        }
        if (k < k1) {
            uint32_t u0 = term[k];
            __m256i v0 = _mm256_cvtepi32_epi64(
                _mm_loadu_si128((const __m128i *)(g + 4 * (size_t)(u0 & 0xFFFFu))));
            a0 = _mm256_add_epi64(a0, _mm256_mul_epi32(
                v0, _mm256_set1_epi64x((int64_t)(int16_t)(u0 >> 16))));
        }
        _mm256_storeu_si256((__m256i *)acc, _mm256_add_epi64(a0, a1));
#else
        acc[0] = acc[1] = acc[2] = acc[3] = 0;
        for (uint32_t k = k0; k < k1; k++) {
            uint32_t t = term[k];
            const int32_t *src = g + 4 * (size_t)(t & 0xFFFFu);
            int64_t w = (int16_t)(t >> 16);
            acc[0] += w * src[0];
            acc[1] += w * src[1];
            acc[2] += w * src[2];
        }
#endif
        int32_t *o = c->uval + 4 * (size_t)u;
        for (int i = 0; i < 3; i++) {
            int64_t r = round_div_pow2(acc[i], sfb);
            if (r < INT32_MIN || r > INT32_MAX)
                err = 1;
            o[i] = (int32_t)r;
        }
        o[3] = 0;
    }
    x->err[tid] = err;
}

/* 展开：第 r 个控制点 = 源（mode 0 是 cage4，否则 uval）的第 row_map[r] 行。 */
static void st_expand_job(void *vctx, int tid, int nthr)
{
    st_ctx_t *x = vctx;
    sru_cage_t *c = x->c;
    uint32_t lo, hi;
    split_range(c->P * 16, tid, nthr, &lo, &hi);
    const int32_t *src = c->mode == 0 ? c->cage4 : c->uval;
    for (size_t r = lo; r < hi; r++) {
        const int32_t *s = src + 4 * (size_t)c->row_map[r];
        x->out[3 * r] = s[0];
        x->out[3 * r + 1] = s[1];
        x->out[3 * r + 2] = s[2];
    }
}

static void cage_to4(sru_cage_t *c, const int16_t *cage)
{
    for (uint32_t v = 0; v < c->V; v++) {
        c->cage4[4 * (size_t)v + 0] = cage[3 * (size_t)v + 0];
        c->cage4[4 * (size_t)v + 1] = cage[3 * (size_t)v + 1];
        c->cage4[4 * (size_t)v + 2] = cage[3 * (size_t)v + 2];
        c->cage4[4 * (size_t)v + 3] = 0;
    }
}

/* 算唯一行（mode 0 只把笼顶点转成 4 个一组）；之后第 r 个控制点在 stencil_src(c) + 4 row_map[r]。 */
static int run_stencils(sru_cage_t *c, const int16_t *cage)
{
    cage_to4(c, cage);
    if (c->mode == 0)
        return 0;
    st_ctx_t x;
    memset(&x, 0, sizeof(x));
    x.c = c;
    pool_run(&c->pool, st_job, &x);
    for (int i = 0; i < c->pool.n; i++)
        if (x.err[i])
            return rt_fail("模板展开的结果超出 int32");
    return 0;
}

static inline const int32_t *stencil_src(const sru_cage_t *c)
{
    return c->mode == 0 ? c->cage4 : c->uval;
}

int sru_cage_stencils(sru_cage_t *c, const int16_t *cage, int32_t *ctrl_out)
{
    if (!c || !cage || (c->P && !ctrl_out))
        return rt_fail("参数为空");
    if (run_stencils(c, cage))
        return -1;
    st_ctx_t x;
    memset(&x, 0, sizeof(x));
    x.c = c;
    x.out = ctrl_out;
    pool_run(&c->pool, st_expand_job, &x);
    return 0;
}


/* ---------------------------------------------------------------- 视图变换 */

/*
 * golden.view_transform 的 CPU 分支是 np.rint(acc.astype(f8) / 4096)：先把 int64 转成双精度
 * （|acc| < 2^53 时精确），除以 2^12 是精确的二进制缩放，再「半到偶」取整。|acc| < 2^53 时
 * 与下面的整数做法逐位相同；更大的 acc（实际资产远到不了）照 numpy 的步骤走双精度，
 * 保证任何输入都与金模型一致。
 */
static inline int64_t view_round(int64_t acc)
{
    const int64_t lim = (int64_t)1 << 53;
    if (acc > -lim && acc < lim) {
        int64_t q = acc >> VIEW_FRAC_BITS;                 /* 向负无穷 */
        int64_t r = acc & ((1 << VIEW_FRAC_BITS) - 1);
        int64_t half = 1 << (VIEW_FRAC_BITS - 1);
        if (r > half || (r == half && (q & 1)))
            q++;
        return q;
    }
    double d = (double)acc / (double)(1 << VIEW_FRAC_BITS);
    return (int64_t)__builtin_rint(d);
}

typedef struct view_ctx {
    const int32_t  *in;
    const int32_t  *src4;
    const uint32_t *map;
    int32_t        *out;
    uint32_t        n;
    int64_t         m[12];
    int             fast;           /* 每行 |m0|+|m1|+|m2| < 2^22：int32 输入的 |acc| < 2^53 */
    int             err[MAX_THREADS];
} view_ctx_t;

static inline const int32_t *view_src(const view_ctx_t *x, size_t i)
{
    return x->map ? x->src4 + 4 * (size_t)x->map[i] : x->in + 3 * i;
}

static void view_job(void *vctx, int tid, int nthr)
{
    view_ctx_t *x = vctx;
    uint32_t lo, hi;
    split_range(x->n, tid, nthr, &lo, &hi);
    const int64_t *m = x->m;
    int err = 0;
    if (x->fast) {
        /* |acc| < 2^53 有保证：整数「半到偶」写成无分支的 (acc + 2047 + 奇偶位) >> 12。 */
#ifdef __AVX2__
        /* 一个点一次：4 个 64 位通道是视图矩阵的 3 行（第 4 个通道为 0）。矩阵元素
         * |m| < 2^22、输入是 int32，所以 _mm256_mul_epi32（低 32 位有符号相乘得 64 位）精确。
         * 算术右移用「加 2^62 偏置、逻辑右移、减 2^50」代替（|t| < 2^53，不会溢出）。 */
        const __m256i c0 = _mm256_setr_epi64x(m[0], m[4], m[8], 0);
        const __m256i c1 = _mm256_setr_epi64x(m[1], m[5], m[9], 0);
        const __m256i c2 = _mm256_setr_epi64x(m[2], m[6], m[10], 0);
        const __m256i tr = _mm256_setr_epi64x(m[3], m[7], m[11], 0);
        const __m256i half_m1 = _mm256_set1_epi64x((1 << (VIEW_FRAC_BITS - 1)) - 1);
        const __m256i one = _mm256_set1_epi64x(1);
        const __m256i bias = _mm256_set1_epi64x((int64_t)1 << 62);
        const __m256i unbias = _mm256_set1_epi64x((int64_t)1 << (62 - VIEW_FRAC_BITS));
        const __m256i i32max = _mm256_set1_epi64x(INT32_MAX);
        const __m256i i32min = _mm256_set1_epi64x(INT32_MIN);
        const __m256i pick = _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0);
        const __m128i mask3 = _mm_setr_epi32(-1, -1, -1, 0);
        __m256i bad = _mm256_setzero_si256();
        for (size_t i = lo; i < hi; i++) {
            const int32_t *p = view_src(x, i);
            __m256i acc = _mm256_add_epi64(
                _mm256_add_epi64(_mm256_mul_epi32(_mm256_set1_epi64x(p[0]), c0),
                                 _mm256_mul_epi32(_mm256_set1_epi64x(p[1]), c1)),
                _mm256_mul_epi32(_mm256_set1_epi64x(p[2]), c2));
            __m256i par = _mm256_and_si256(_mm256_srli_epi64(acc, VIEW_FRAC_BITS), one);
            __m256i t = _mm256_add_epi64(_mm256_add_epi64(acc, half_m1), par);
            __m256i q = _mm256_sub_epi64(
                _mm256_srli_epi64(_mm256_add_epi64(t, bias), VIEW_FRAC_BITS), unbias);
            __m256i o = _mm256_add_epi64(q, tr);
            bad = _mm256_or_si256(bad, _mm256_or_si256(_mm256_cmpgt_epi64(o, i32max),
                                                       _mm256_cmpgt_epi64(i32min, o)));
            __m128i lo32 = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(o, pick));
            _mm_maskstore_epi32((int *)(x->out + 3 * i), mask3, lo32);
        }
        x->err[tid] = !_mm256_testz_si256(bad, bad);
        return;
#endif
        for (size_t i = lo; i < hi; i++) {
            const int32_t *p = view_src(x, i);
            int64_t px = p[0], py = p[1], pz = p[2];
            for (int r = 0; r < 3; r++) {
                int64_t acc = px * m[4 * r] + py * m[4 * r + 1] + pz * m[4 * r + 2];
                int64_t q = (acc + ((1 << (VIEW_FRAC_BITS - 1)) - 1) +
                             ((acc >> VIEW_FRAC_BITS) & 1)) >> VIEW_FRAC_BITS;
                int64_t o = wadd(q, m[4 * r + 3]);
                err |= (o < INT32_MIN) | (o > INT32_MAX);
                x->out[3 * i + r] = (int32_t)o;
            }
        }
        x->err[tid] = err;
        return;
    }
    for (size_t i = lo; i < hi; i++) {
        const int32_t *p = view_src(x, i);
        int64_t px = p[0], py = p[1], pz = p[2];
        for (int r = 0; r < 3; r++) {
            int64_t acc = wadd(wadd(wmul(px, m[4 * r]), wmul(py, m[4 * r + 1])),
                               wmul(pz, m[4 * r + 2]));
            int64_t o = wadd(view_round(acc), m[4 * r + 3]);
            if (o < INT32_MIN || o > INT32_MAX)
                err = 1;
            x->out[3 * i + r] = (int32_t)o;
        }
    }
    x->err[tid] = err;
}

/* 输入二选一：in（n × 3），或 src4 + map（第 i 点是 src4 + 4 × map[i]）。 */
static int run_view(sru_cage_t *c, const int32_t *in, const int32_t *src4, const uint32_t *map,
                    uint32_t n, const int64_t view[16], int32_t *out)
{
    view_ctx_t x;
    memset(&x, 0, sizeof(x));
    x.in = in;
    x.src4 = src4;
    x.map = map;
    x.out = out;
    x.n = n;
    memcpy(x.m, view, sizeof(x.m));
    x.fast = 1;
    for (int r = 0; r < 3; r++) {
        uint64_t s = 0;
        for (int k = 0; k < 3; k++) {
            int64_t v = x.m[4 * r + k];
            if (v < -((int64_t)1 << 22) || v > ((int64_t)1 << 22))
                s = (uint64_t)1 << 22;
            else
                s += (uint64_t)(v < 0 ? -v : v);
        }
        if (s >= ((uint64_t)1 << 22))
            x.fast = 0;
    }
    pool_run(&c->pool, view_job, &x);
    for (int i = 0; i < c->pool.n; i++)
        if (x.err[i])
            return rt_fail("视图空间控制点超出 32 位有符号范围");
    return 0;
}

int sru_cage_view(sru_cage_t *c, const int32_t *ctrl, uint32_t n, const int64_t view[16],
                  int32_t *out)
{
    if (!c || (n && (!ctrl || !out)) || !view)
        return rt_fail("参数为空");
    return run_view(c, ctrl, NULL, NULL, n, view, out);
}

/* ---------------------------------------------------------------- 提交顺序 */

typedef struct ord_ctx {
    sru_cage_t    *c;
    const int32_t *cv;
} ord_ctx_t;

static void dmin_job(void *vctx, int tid, int nthr)
{
    ord_ctx_t *x = vctx;
    uint32_t lo, hi;
    split_range(x->c->P, tid, nthr, &lo, &hi);
    for (size_t p = lo; p < hi; p++) {
        const int32_t *q = x->cv + 48 * p;
        int64_t m = -(int64_t)q[2];
        for (int k = 1; k < 16; k++) {
            int64_t z = -(int64_t)q[3 * k + 2];
            if (z > m)
                m = z;
        }
        x->c->dmin[p] = m;
    }
}

/* 按 key 稳定归并排序 idx（键相同保持原顺序 = 面片号升序）。 */
static void merge_sort_by_key(uint32_t *idx, uint32_t *tmp, const int64_t *key, uint32_t n)
{
    for (uint32_t width = 1; width < n; width *= 2) {
        for (uint32_t i = 0; i < n; i += 2 * width) {
            uint32_t m = i + width < n ? i + width : n;
            uint32_t e = i + 2 * width < n ? i + 2 * width : n;
            uint32_t a = i, b = m, k = i;
            while (a < m && b < e)
                tmp[k++] = key[idx[b]] < key[idx[a]] ? idx[b++] : idx[a++];
            while (a < m)
                tmp[k++] = idx[a++];
            while (b < e)
                tmp[k++] = idx[b++];
        }
        memcpy(idx, tmp, (size_t)n * sizeof(uint32_t));
    }
}

static void run_order(sru_cage_t *c, const int32_t *cv, uint32_t buckets, uint32_t *order)
{
    uint32_t P = c->P;
    if (!P)
        return;
    ord_ctx_t x = { c, cv };
    pool_run(&c->pool, dmin_job, &x);
    int64_t mn = c->dmin[0], mx = c->dmin[0];
    for (uint32_t p = 1; p < P; p++) {
        if (c->dmin[p] < mn)
            mn = c->dmin[p];
        if (c->dmin[p] > mx)
            mx = c->dmin[p];
    }
    /* 与 depth_bucket_order 相同：lo = max(min, 1)，hi = max(max, lo + 1)，等宽 nb 桶。 */
    int64_t lo = mn > 1 ? mn : 1;
    int64_t hi = mx > lo + 1 ? mx : lo + 1;
    int64_t nb = buckets ? (int64_t)buckets : 64;
    int64_t step = floor_div(hi - lo + nb - 1, nb);
    if (step < 1)
        step = 1;
    int64_t bmin = INT64_MAX, bmax = INT64_MIN;
    for (uint32_t p = 0; p < P; p++) {
        int64_t a = c->dmin[p] - lo, b;
        if (step == 1)
            b = a;
        else if (a >= 0 && a <= (int64_t)UINT32_MAX && step <= (int64_t)UINT32_MAX)
            b = (int64_t)((uint32_t)a / (uint32_t)step);    /* 32 位除法快得多 */
        else
            b = floor_div(a, step);
        c->bkt[p] = b;
        if (b < bmin)
            bmin = b;
        if (b > bmax)
            bmax = b;
    }
    uint64_t range = (uint64_t)(bmax - bmin) + 1;
    if (range <= c->cnt_cap - 1) {
        /* 计数排序：桶内按面片号升序（输入就是升序扫描）。 */
        memset(c->cnt, 0, (size_t)(range + 1) * sizeof(uint32_t));
        for (uint32_t p = 0; p < P; p++)
            c->cnt[(size_t)(c->bkt[p] - bmin) + 1]++;
        for (uint64_t i = 0; i < range; i++)
            c->cnt[i + 1] += c->cnt[i];
        for (uint32_t p = 0; p < P; p++)
            order[c->cnt[(size_t)(c->bkt[p] - bmin)]++] = p;
    } else {
        /* 桶号跨度太大（例如大量面片在相机后面）：稳定排序，结果相同。 */
        for (uint32_t p = 0; p < P; p++)
            order[p] = p;
        merge_sort_by_key(order, c->tmp_u32, c->bkt, P);
    }
}

int sru_cage_order(sru_cage_t *c, const int32_t *ctrl_view, uint32_t buckets, uint32_t *order)
{
    if (!c || (c->P && (!ctrl_view || !order)))
        return rt_fail("参数为空");
    run_order(c, ctrl_view, buckets, order);
    return 0;
}

/* ---------------------------------------------------------------- 邻接表 */

/* 4 条边各 4 个控制点在 16 个里的位置：u0 / u1 / v0 / v1（stitch_stream._edge_points）。 */
static const uint8_t EDGE_PTS[4][4] = {
    { 0, 1, 2, 3 }, { 12, 13, 14, 15 }, { 0, 4, 8, 12 }, { 3, 7, 11, 15 },
};

static inline uint64_t mix64(uint64_t h)
{
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

/* 12 个整数的哈希（只用于分组；相等与否最终按逐字节比较）。 */
static inline uint64_t key_hash(const int32_t *key)
{
    uint64_t w[6];
    memcpy(w, key, sizeof(w));
#ifdef __SSE4_2__
    uint64_t a = 0x9E3779B9u, b = 0x85EBCA6Bu;
    a = _mm_crc32_u64(a, w[0]);
    b = _mm_crc32_u64(b, w[1]);
    a = _mm_crc32_u64(a, w[2]);
    b = _mm_crc32_u64(b, w[3]);
    a = _mm_crc32_u64(a, w[4]);
    b = _mm_crc32_u64(b, w[5]);
    return mix64(a | (b << 32));
#else
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < 6; i++)
        h = mix64(h ^ w[i]);
    return h;
#endif
}

/* 两个点按 (x, y, z) 字典序比较：-1 / 0 / 1。 */
static inline int cmp_pt(const int32_t *a, const int32_t *b)
{
    if (a[0] != b[0])
        return a[0] < b[0] ? -1 : 1;
    if (a[1] != b[1])
        return a[1] < b[1] ? -1 : 1;
    if (a[2] != b[2])
        return a[2] < b[2] ? -1 : 1;
    return 0;
}

typedef struct edge_ctx {
    sru_cage_t    *c;
    const int32_t *cv;
    uint32_t       bnd[MAX_THREADS + 1];            /* 项号的等分段界（编号用） */
    uint32_t       rc[MAX_THREADS][MAX_THREADS];    /* [线程][段] 新代表项个数 */
} edge_ctx_t;

/* 第一步（按面片并行）：规范化的 12 个整数、方向位、哈希。 */
static void ekey_job(void *vctx, int tid, int nthr)
{
    edge_ctx_t *x = vctx;
    sru_cage_t *c = x->c;
    uint32_t lo, hi;
    split_range(c->P, tid, nthr, &lo, &hi);
    for (size_t p = lo; p < hi; p++) {
        const int32_t *q = x->cv + 48 * p;
        uint8_t fl = 0;
        for (int s = 0; s < 4; s++) {
            const int32_t *pt[4];
            for (int k = 0; k < 4; k++)
                pt[k] = q + 3 * EDGE_PTS[s][k];
            /* 字典序比较正序 (P0 P1 P2 P3) 与反序 (P3 P2 P1 P0)：先比 P0 / P3，相同再比
             * P1 / P2（再往后是对称的）；正序 > 反序时取反序（_canon_edges 的 flip）。 */
            int d = cmp_pt(pt[0], pt[3]);
            if (!d)
                d = cmp_pt(pt[1], pt[2]);
            int f3 = (d > 0) * 3;           /* 反序时第 k 个点取 3 - k = k ^ 3 */
            size_t e = 4 * p + (size_t)s;
            int32_t *key = c->ekey + 12 * e;
            for (int k = 0; k < 4; k++)
                memcpy(key + 3 * k, pt[k ^ f3], 3 * sizeof(int32_t));
            int flip = f3 != 0;
            uint64_t h = key_hash(key);
            c->ehash[e] = h;
            /* 分区 = 哈希高 32 位映射到 [0, nthr)；表内槽位用低位，两者独立。 */
            c->epart[e] = (uint8_t)(((h >> 32) * (uint64_t)nthr) >> 32);
            fl |= (uint8_t)(flip << s);
        }
        c->eflip[p] = fl;
    }
}

/*
 * 第二步（按哈希分区并行，分区号 = 线程号）：每个线程按原顺序（面片号、再槽位）处理
 * 自己分区的项，组的代表 = 首次出现的项；同时数每组被几个不同面片用到（同一片的项
 * 相邻，比较「上一次计入的面片」即可）。分区之间没有共享数据；分组只看键是否相等，
 * 编号只看代表项的位置，所以结果与线程数无关。
 */
static void egroup_job(void *vctx, int tid, int nthr)
{
    edge_ctx_t *x = vctx;
    sru_cage_t *c = x->c;
    (void)nthr;
    const uint32_t N = 4 * c->P;
    const uint8_t *part = c->epart;
    uint32_t cnt = 0;
    for (uint32_t e = 0; e < N; e++)
        cnt += part[e] == (uint8_t)tid;
    uint32_t sz = 1;
    while (sz < 2 * cnt + 1)
        sz <<= 1;                   /* <= etab_tcap（cnt <= N） */
    /* 表项 = 哈希高 32 位 << 32 | (代表项号 + 1)，0 = 空；高位相同才比键。 */
    uint64_t *tab = c->etab + (size_t)tid * c->etab_tcap;
    memset(tab, 0, (size_t)sz * sizeof(uint64_t));
    const uint32_t mask = sz - 1;
    uint32_t *rc = x->rc[tid];      /* 新代表项落在第 r 段（编号用）的个数 */
    memset(rc, 0, sizeof(x->rc[tid]));
    int r = 0;
    for (uint32_t e = 0; e < N; e++) {
        if (part[e] != (uint8_t)tid)
            continue;
        while (e >= x->bnd[r + 1])
            r++;
        uint64_t h = c->ehash[e];
        uint64_t tag = h & 0xFFFFFFFF00000000ULL;
        const int32_t *key = c->ekey + 12 * (size_t)e;
        uint32_t slot = (uint32_t)h & mask;
        uint32_t rep;
        for (;;) {
            uint64_t v = tab[slot];
            if (!v) {
                tab[slot] = tag | (e + 1);
                rep = e;
                rc[r]++;
                c->ecnt_rep[e] = 0;
                c->elast_rep[e] = UINT32_MAX;
                break;
            }
            uint32_t g = (uint32_t)v - 1;
            if ((v & 0xFFFFFFFF00000000ULL) == tag &&
                !memcmp(c->ekey + 12 * (size_t)g, key, 48)) {
                rep = g;
                break;
            }
            slot = (slot + 1) & mask;
        }
        c->erep[e] = rep;
        uint32_t patch = e >> 2;
        if (c->elast_rep[rep] != patch) {
            c->elast_rep[rep] = patch;
            c->ecnt_rep[rep]++;
        }
    }
}

/*
 * 第三步：按首次出现编号 = 代表项按项号升序的名次。项号按线程数等分成段，第二步已数好
 * 每段有几个代表项（rc），段 tid 的起始编号就是前面各段的总数。
 */
static void erank_assign_job(void *vctx, int tid, int nthr)
{
    edge_ctx_t *x = vctx;
    sru_cage_t *c = x->c;
    uint32_t n = 0;
    for (int t = 0; t < nthr; t++)
        for (int r = 0; r < tid; r++)
            n += x->rc[t][r];
    uint32_t lo = x->bnd[tid], hi = x->bnd[tid + 1];
    for (uint32_t e = lo; e < hi; e++) {
        if (c->erep[e] == e) {
            c->ecount[n] = c->ecnt_rep[e];
            c->eid[e] = n++;
        }
    }
}

static void erank_fill_job(void *vctx, int tid, int nthr)
{
    edge_ctx_t *x = vctx;
    sru_cage_t *c = x->c;
    uint32_t lo, hi;
    split_range(4 * c->P, tid, nthr, &lo, &hi);
    for (uint32_t e = lo; e < hi; e++) {
        uint32_t r = c->erep[e];
        if (r != e)
            c->eid[e] = c->eid[r];
    }
}

static int run_edges(sru_cage_t *c, const int32_t *cv)
{
    c->n_edges = 0;
    if (!c->P)
        return 0;
    edge_ctx_t x;
    memset(&x, 0, sizeof(x));
    x.c = c;
    x.cv = cv;
    for (int t = 0; t <= c->pool.n; t++)
        x.bnd[t] = (uint32_t)(((uint64_t)4 * c->P * (uint64_t)t) / (uint64_t)c->pool.n);
    pool_run(&c->pool, ekey_job, &x);
    pool_run(&c->pool, egroup_job, &x);
    pool_run(&c->pool, erank_assign_job, &x);
    pool_run(&c->pool, erank_fill_job, &x);
    uint32_t n = 0;
    for (int t = 0; t < c->pool.n; t++)
        for (int r = 0; r < c->pool.n; r++)
            n += x.rc[t][r];
    c->n_edges = n;
    return 0;
}

int sru_cage_edges(sru_cage_t *c, const int32_t *ctrl_view, uint32_t *edge_id, uint8_t *flip_bits,
                   uint32_t *edge_count, uint32_t *n_edges)
{
    if (!c || (c->P && !ctrl_view))
        return rt_fail("参数为空");
    if (run_edges(c, ctrl_view))
        return -1;
    size_t N = 4 * (size_t)c->P;
    if (edge_id)
        memcpy(edge_id, c->eid, N * sizeof(uint32_t));
    if (flip_bits)
        memcpy(flip_bits, c->eflip, c->P);
    if (edge_count)
        memcpy(edge_count, c->ecount, (size_t)c->n_edges * sizeof(uint32_t));
    if (n_edges)
        *n_edges = c->n_edges;
    return 0;
}

/* ---------------------------------------------------------------- 打包 */

typedef struct pack_ctx {
    sru_cage_t *c;
    uint8_t    *out;
} pack_ctx_t;

static void pack_job(void *vctx, int tid, int nthr)
{
    pack_ctx_t *x = vctx;
    sru_cage_t *c = x->c;
    uint32_t lo, hi;
    split_range(c->P, tid, nthr, &lo, &hi);
    for (size_t i = lo; i < hi; i++) {
        uint32_t pid = c->order[i];
        const uint32_t *e = c->eid + 4 * (size_t)pid;
        uint64_t cnt[4];
        for (int s = 0; s < 4; s++) {
            uint32_t k = c->ecount[e[s]];
            cnt[s] = k < 7 ? k : 7;
        }
        uint64_t w0[8] = { 0 };
        w0[0] = (uint64_t)pid | ((uint64_t)e[0] << 16) | ((uint64_t)e[1] << 32) |
                ((uint64_t)e[2] << 48);
        w0[1] = (uint64_t)e[3] | ((uint64_t)c->eflip[pid] << 16) | (cnt[0] << 20) |
                (cnt[1] << 23) | (cnt[2] << 26) | (cnt[3] << 29);
        uint8_t *o = x->out + (size_t)SRU_PATCH_BYTES * i;
        memcpy(o, w0, sizeof(w0));             /* 小端主机：通道 k 的 8 字节就是小端 */
        memcpy(o + 64, c->cview + 48 * (size_t)pid, 48 * sizeof(int32_t));
    }
}

int sru_cage_patches(sru_cage_t *c, const int16_t *cage, const int64_t view[16],
                     uint32_t buckets, uint8_t *out, uint32_t *count, sru_patch_timing_t *t)
{
    if (!c || !cage || !view || (c->P && !out))
        return rt_fail("参数为空");
    if (c->P > SRU_MAX_PATCHES)
        return rt_fail("面片数 %u 超过 %u（面片号 14 位）", c->P, SRU_MAX_PATCHES);
    double t0 = now_s();
    if (run_stencils(c, cage))
        return -1;
    double t1 = now_s();
    if (run_view(c, NULL, stencil_src(c), c->row_map, c->P * 16, view, c->cview))
        return -1;
    double t2 = now_s();
    run_order(c, c->cview, buckets, c->order);
    double t3 = now_s();
    if (run_edges(c, c->cview))
        return -1;
    if (c->n_edges > 65536)
        return rt_fail("边数 %u 超过 65536（边号 16 位）", c->n_edges);
    double t4 = now_s();
    pack_ctx_t x = { c, out };
    if (c->P)
        pool_run(&c->pool, pack_job, &x);
    double t5 = now_s();
    if (count)
        *count = c->P;
    if (t) {
        t->stencils_s = t1 - t0;
        t->view_s = t2 - t1;
        t->order_s = t3 - t2;
        t->edges_s = t4 - t3;
        t->pack_s = t5 - t4;
    }
    return 0;
}
