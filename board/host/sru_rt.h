/*
 * sru_rt.h — SRU 主机运行时库（C11）
 *
 * 一句话：把「.sru 资产 → DDR 映像与核心的表 → 每帧根面片表 → 启动渲染 → 读回帧」
 * 封装成可重复调用的函数，供主机上的实时程序直接链接，Python 只在测试与对拍里经
 * ctypes 调用（sru/board/rt.py）。
 *
 * 分两层：
 *   资产（sru_asset_*）  纯离线计算，不碰设备：解析 .sru，排 DDR 映像
 *                         （与 sru/asset/ddrimage.py 的 build_image 逐字节相同），
 *                         算面片 → 材质表与材质表（与 tools/rtl/cases_shade.py 相同）。
 *   设备（sru_dev_*）     经 bar_access.h（KMDF 驱动 1.1 或离线模拟后端）访问外壳：
 *                         BAR0 寄存器、DMA 主机内存池、两路 DDR、渲染核心寄存器窗口。
 *
 * 约定：
 *   - 返回 int 的函数 0 表示成功，负数表示失败；失败原因用 sru_rt_last_error() 取。
 *   - DDR 地址：带 _word 的是 64 字节字地址，带 _byte 的是字节地址；ch 0 = A 路，1 = B 路。
 *   - 画面宽高不写死：帧的字节数按 SRU_FRAME_BYTES(w, h) 算；当前核心上限 800×600。
 *   - 线程：一个 sru_dev_t 只能在一个线程里用；错误串是每线程一份。
 *
 * DDR 布局（字地址，docs/board.md 3.11 节；与 docs/spec/shell-core-interface-v0.md 第 5 节的差别也写在那里）：
 *   A 路 0x000_1000 起   资产映像（默认 SRU_TEX_BASE；换基址就能多份资产常驻，M6.4）
 *   A 路 0x100_0000 起   每帧输入区：根面片表两个槽，各 0x1_0000 字（4 MiB = 16384 片 × 256 B）
 *   A 路 0x110_0000 起   帧缓冲两个槽，各 0x1_0000 字（核心把帧写在 A 路，FB_BASE 由主机切换）
 *   B 路 0x000_4000 起   G-buffer 载荷区（核心自用）
 */
#ifndef SRU_RT_H
#define SRU_RT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(SRU_RT_BUILD_DLL)
#define SRU_RT_API __declspec(dllexport)
#else
#define SRU_RT_API
#endif

#define SRU_RT_VERSION 0x00010000u          /* 0.1.0 */

/* ---------------------------------------------------------------- 常数 */

#define SRU_WORD_BYTES        64u
#define SRU_PATCH_BYTES       256u          /* 每个根面片 4 个字（sru/board/patchrec.py） */
#define SRU_MAX_PATCHES       16384u        /* 面片号 14 位 */
#define SRU_MAT_ROWS          64u
#define SRU_MAT_WORDS         8u            /* 材质行 256 位 */
#define SRU_PM_ROWS           16384u

#define SRU_TEX_BASE          0x0001000u    /* 默认资产映像的字地址（与仿真用例相同） */
#define SRU_PATCH_SLOT_BASE   0x1000000u    /* 每帧输入区：根面片表槽 0 */
#define SRU_PATCH_SLOT_WORDS  0x0010000u
#define SRU_FB_SLOT_BASE      0x1100000u    /* 帧缓冲槽 0（A 路） */
#define SRU_FB_SLOT_WORDS     0x0010000u
#define SRU_GBUF_BASE         0x0004000u    /* B 路 G-buffer 载荷区 */
#define SRU_SLOTS             2

#define SRU_FRAME_BYTES(w, h) ((uint32_t)(w) * (uint32_t)(h) * 4u)

/* 核心表号（sru/board/coreregs.py 的 TBL_*）。 */
enum { SRU_TBL_LUT = 0, SRU_TBL_RLUT, SRU_TBL_PM, SRU_TBL_MAT, SRU_TBL_S2L, SRU_TBL_L2S,
       SRU_TBL_RSQ };

/* CFG_SWITCH 的位。 */
#define SRU_SW_BSPLINE  (1u << 0)
#define SRU_SW_HIZ      (1u << 1)
#define SRU_SW_STITCH   (1u << 2)
#define SRU_SW_DISP     (1u << 3)
#define SRU_SW_OWNER    (1u << 4)
#define SRU_SW_COLOR    (1u << 5)

/* 最近一次失败的原因（本线程）；没有失败时是空串。 */
SRU_RT_API const char *sru_rt_last_error(void);
SRU_RT_API uint32_t    sru_rt_version(void);

/* ---------------------------------------------------------------- 资产（离线） */

typedef struct sru_asset sru_asset_t;

SRU_RT_API int  sru_asset_load(const char *path, sru_asset_t **out);
SRU_RT_API void sru_asset_free(sru_asset_t *a);

typedef struct sru_asset_info {
    uint32_t format_version;
    uint32_t num_ctrl;
    uint32_t num_patches;
    uint32_t patch_mode;          /* 0 = 16 索引；1 / 2 = 模板面片 */
    uint32_t num_materials;
    uint32_t has_bake;
    uint32_t has_disp_edge;
    uint32_t bake_color_bc1;      /* 颜色块在文件里是 BC1（读入时已解成 RGB565） */
    uint32_t ctrl_frac_bits;
    uint32_t stencil_frac_bits;
    uint32_t num_stencils;
} sru_asset_info_t;

SRU_RT_API int sru_asset_get_info(const sru_asset_t *a, sru_asset_info_t *info);

/* DDR 映像（build_image）：数据与各区的字偏移（相对映像起点）。 */
typedef struct sru_image {
    uint8_t *data;
    uint64_t bytes;               /* 64 的倍数；资产没有 BAKE 块时为 0 */
    uint32_t words;
    uint32_t dir_words;           /* 目录（每片 16 字节） */
    uint32_t step_words;          /* 位移步长表 */
    uint32_t bnd_word0;           /* 边界记录表 */
    uint32_t data_word0;          /* 贴图数据 */
} sru_image_t;

SRU_RT_API int  sru_asset_build_image(const sru_asset_t *a, sru_image_t *img);
SRU_RT_API void sru_image_free(sru_image_t *img);

/*
 * 核心的七张表。lut / rlut / s2l / l2s / rsq 是与资产无关的常数（rt_tables.h），
 * pm 与 mat 来自资产（sru_asset_tables）或由调用方自己填（例如茶壶的一行材质）。
 */
typedef struct sru_tables {
    uint32_t lut[256];
    uint32_t rlut[256];
    uint32_t pm[SRU_PM_ROWS];
    uint32_t mat[SRU_MAT_ROWS][SRU_MAT_WORDS];
    uint32_t s2l[256];
    uint32_t l2s[257];
    uint32_t rsq[256];
} sru_tables_t;

/* 只填常数表，pm / mat 清零。 */
SRU_RT_API void sru_tables_init(sru_tables_t *t);
/* 常数表 + 资产的面片 → 材质表与材质表（MATERIAL 块必须带 runtime 定点参数）。 */
SRU_RT_API int  sru_asset_tables(const sru_asset_t *a, sru_tables_t *t);

/* 资产在核心里的位置与开关（CFG_TEX_BASE / CFG_DIR_WORDS / CFG_BND_BASE 与三位开关）。 */
typedef struct sru_asset_cfg {
    uint32_t tex_base;            /* 映像起点字地址 */
    uint32_t dir_words;
    uint32_t bnd_base;            /* tex_base + bnd_word0 */
    uint32_t disp_en;
    uint32_t owner_en;
    uint32_t color_en;
} sru_asset_cfg_t;

/* 按映像算出放在 tex_base 时的配置（有 BAKE 时位移 / 颜色开；有共享边时属主复制开）。 */
SRU_RT_API int sru_asset_cfg(const sru_asset_t *a, const sru_image_t *img, uint32_t tex_base,
                             sru_asset_cfg_t *cfg);

/* ---------------------------------------------------------------- 每帧参数 */

/* 相机寄存器（整数，已量化；sru.core.quantize.quantize_camera 的结果）。 */
typedef struct sru_camera {
    uint32_t focal;               /* CAM_FOCAL，16 位 */
    uint32_t near16;              /* near * 16 */
    uint32_t near16_ctrl;         /* near * scale * 16（B 样条 scale = RT_BSPLINE_SCALE） */
    uint32_t width, height;
    uint32_t g_q4;                /* 切分密度 */
    uint32_t bspline;             /* 1 = B 样条面片（茶壶），0 = Bézier */
} sru_camera_t;

/* 着色配置（sru.shading.shade.Lights 的整数 + 画面参数）。 */
typedef struct sru_shade {
    int32_t  light_dir[3][3];     /* Q1.14，视图空间 */
    uint32_t light_w[3][3];       /* Q12，21 位 */
    int32_t  hemi_dir[3];         /* Q1.14 */
    uint32_t hemi_sky[3];         /* Q12，21 位 */
    uint32_t hemi_ground[3];
    uint32_t inv2f;               /* round(2^16 / (2 focal))，<= 256 */
    uint32_t width, height;
    uint32_t bg;                  /* 背景灰 */
    uint32_t unlit_eyes;
} sru_shade_t;

#define SRU_SHADE_WORDS 22
/* 着色配置按核心寄存器 LIGHT_DIR0 .. SHADE_UNLIT_EYES 的顺序打包（偏移 0x060 起每 4 字节一个）。 */
SRU_RT_API int sru_shade_pack(const sru_shade_t *s, uint32_t words[SRU_SHADE_WORDS]);

typedef struct sru_frame_cfg {
    sru_camera_t    cam;
    uint32_t        switches;     /* SRU_SW_*（bspline 位以 cam.bspline 为准） */
    sru_asset_cfg_t asset;
    uint32_t        gbuf_base;    /* 一般是 SRU_GBUF_BASE */
    sru_shade_t     shade;
} sru_frame_cfg_t;

/* ---------------------------------------------------------------- 设备 */

typedef struct sru_dev sru_dev_t;

typedef struct sru_dev_info {
    uint32_t shell_id;
    uint32_t dma_version;
    uint32_t ddr_status;
    uint32_t core_status;
    uint32_t core_id;             /* 核心 ID 寄存器 */
    uint32_t core_clk_hz;
    uint32_t lanes;
    uint32_t dma_chunk_bytes;
    uint32_t dma_chunks;
    int      link_speed, link_width;
} sru_dev_info_t;

/*
 * 打开设备：检查外壳 ID、DMA 版本、两路 DDR 已校准；分配 DMA 主机内存池并写块表；
 * 核心软复位一次（拉 CORE_CTRL[0] 再放开，清粘滞的 done 位）后检查核心 ID。
 */
SRU_RT_API int  sru_dev_open(sru_dev_t **out);
SRU_RT_API void sru_dev_close(sru_dev_t *d);
SRU_RT_API int  sru_dev_get_info(sru_dev_t *d, sru_dev_info_t *info);
SRU_RT_API int  sru_dev_core_reset(sru_dev_t *d);

/* BAR0 外壳寄存器与核心寄存器窗口（偏移是窗口内字节偏移，sru/board/coreregs.py）。 */
SRU_RT_API int sru_dev_shell_read(sru_dev_t *d, uint32_t off, uint32_t *v);
SRU_RT_API int sru_dev_shell_write(sru_dev_t *d, uint32_t off, uint32_t v);
SRU_RT_API int sru_dev_core_read(sru_dev_t *d, uint32_t off, uint32_t *v);
SRU_RT_API int sru_dev_core_write(sru_dev_t *d, uint32_t off, uint32_t v);

/* 任意长度的 DDR 读写（经暂存块分段 DMA）；字节地址与长度是 32 的倍数。 */
SRU_RT_API int sru_dev_ddr_write(sru_dev_t *d, int ch, uint64_t byte_addr, const void *src,
                                 uint64_t len);
SRU_RT_API int sru_dev_ddr_read(sru_dev_t *d, int ch, uint64_t byte_addr, void *dst,
                                uint64_t len);

/* 写一张表（rows × words_per_row 个 32 位字）。 */
SRU_RT_API int sru_dev_write_table(sru_dev_t *d, int sel, const uint32_t *rows, uint32_t nrows,
                                   uint32_t words_per_row);
SRU_RT_API int sru_dev_write_tables(sru_dev_t *d, const sru_tables_t *t);
/*
 * 换资产用（M6.4）：库记着片上七张表现在的内容，只写与之不同的行；*rows_written 可传 NULL。
 * pm_rows / mat_rows（0 = 整张）：这份资产只用得到面片表前 pm_rows 行（= 面片数，根面片表里的
 * 面片号都小于它）和材质表前 mat_rows 行（= 材质数），只比、只写这些行，其余行保持片上原样。
 * 第一次（或某张表被 sru_dev_write_table 单独写过、核心复位后）整张写。
 */
SRU_RT_API int sru_dev_update_tables(sru_dev_t *d, const sru_tables_t *t, uint32_t pm_rows,
                                     uint32_t mat_rows, uint32_t *rows_written);

/* 把映像 DMA 到 A 路 tex_base。 */
SRU_RT_API int sru_dev_load_image(sru_dev_t *d, const sru_image_t *img, uint32_t tex_base);

/* 资产一步装好：映像 + 七张表；cfg 返回资产配置（可传 NULL）。 */
SRU_RT_API int sru_dev_load_asset(sru_dev_t *d, const sru_asset_t *a, uint32_t tex_base,
                                  sru_asset_cfg_t *cfg);

/* 写每帧参数（相机、开关、资产基址、G-buffer 基址、着色配置）。verify = 1 时逐个读回核对。 */
SRU_RT_API int sru_dev_set_frame(sru_dev_t *d, const sru_frame_cfg_t *f, int verify);

/*
 * 根面片表的两个槽。sru_dev_patch_buf 给出槽在 DMA 主机内存里的缓冲（4 MiB，
 * 能装 16384 片），调用方直接往里写记录（sru/board/patchrec.py 的格式），再用
 * sru_dev_submit_patches 经 DMA 送进 A 路的槽。
 */
SRU_RT_API uint8_t *sru_dev_patch_buf(sru_dev_t *d, int slot);
SRU_RT_API int      sru_dev_submit_patches(sru_dev_t *d, int slot, uint32_t count);

typedef struct sru_frame_stats {
    uint32_t status;
    uint32_t clear_cycles, render_cycles, shade_cycles, frame_cycles;
    uint32_t quads, hiz_culled, seam_quads, tie_reads, color_loads, color_wait;
    double   host_wait_s;         /* 启动到看到完成的主机时间 */
    uint32_t polls;
} sru_frame_stats_t;

/* 启动一帧：PATCH_BASE / PATCH_COUNT / FB_BASE 指向槽，写 CTRL.start。 */
SRU_RT_API int sru_dev_start(sru_dev_t *d, int patch_slot, uint32_t count, int fb_slot);
/* 等这一帧完成（轮询 STATUS）；要求 done = 1、8 个粘滞错误位全 0。stats 可传 NULL。 */
SRU_RT_API int sru_dev_wait(sru_dev_t *d, double timeout_s, sru_frame_stats_t *stats);

/* 把帧缓冲槽读进 DMA 主机内存，返回指向它的指针（下一次读帧前有效）。 */
SRU_RT_API const uint8_t *sru_dev_read_frame(sru_dev_t *d, int fb_slot, uint32_t width,
                                             uint32_t height);

/* 计时（最近一次 DMA 的主机耗时，秒）。 */
SRU_RT_API double sru_dev_last_dma_s(sru_dev_t *d);

/* ================================================================ 动画（M6.2）
 *
 * 每帧：Motion State --(sru_skel_*，浮点段，rt_skel.c)--> 表情权重 Q16 + 蒙皮旋转 Q14 + 平移 Q20
 *       --(sru_cage_*，整数段，rt_cage.c)--> 笼顶点 Q12 --> 每片 16 个控制点 --> 视图变换
 *       --> 提交顺序 --> 邻接表 --> 根面片表（直接写进 sru_dev_patch_buf 的槽）。
 *
 * 浮点段以这份 C 实现为金模型（计划书已定事项第 58 条），Python 原实现（sru/rig/motion.py、
 * spring.py）按容差对拍；整数段与 Python 金模型（sru/rig/control_update.py、sru/core/golden.py、
 * sru/core/stitch_stream.py、sru/board/patchrec.py）逐位一致。
 */

/* ---------------------------------------------------------------- 浮点段 */

#define SRU_MOTION_DIMS 18

/* 一帧 Motion State（v0 18 维 + v1 可选 body / root；docs/spec/motion-state-v1.md）。 */
typedef struct sru_motion {
    double   dims[SRU_MOTION_DIMS];
    uint32_t has_body;
    double   body[6][6];          /* spine / neck / 左右上臂 / 左右下臂 …（照 motion.py 的 body 解释） */
    uint32_t has_root;
    double   root_position[3];
    double   root_euler[3];
} sru_motion_t;

typedef struct sru_skel sru_skel_t;

typedef struct sru_skel_info {
    uint32_t num_bones;           /* 蒙皮矩阵个数（rot / trans 的行数） */
    uint32_t num_expr;            /* 表情个数（weights 的长度，顺序同资产 EXPR 块） */
    uint32_t num_joints;          /* 摇摆关节 */
    uint32_t num_colliders;
} sru_skel_info_t;

SRU_RT_API int  sru_skel_create(const sru_asset_t *a, sru_skel_t **out);
SRU_RT_API void sru_skel_free(sru_skel_t *s);
SRU_RT_API int  sru_skel_get_info(const sru_skel_t *s, sru_skel_info_t *info);
/* 摇摆状态回到静止（SpringSimulator.reset）。 */
SRU_RT_API int  sru_skel_reset(sru_skel_t *s);
/*
 * 推进 dt 秒（拆成不超过 1/60 s 的子步；dt <= 0 只算姿态不推进），输出量化结果：
 *   weights_q16[num_expr]、rot_q14[num_bones * 9]（行优先 3×3）、trans_q20[num_bones * 3]。
 * use_spring = 0 时不做摇摆骨骼（pose_world @ ibm）。任一输出可传 NULL。
 */
SRU_RT_API int  sru_skel_advance(sru_skel_t *s, const sru_motion_t *m, double dt, int use_spring,
                                 uint32_t *weights_q16, int32_t *rot_q14, int32_t *trans_q20);
/* 诊断：当前摇摆关节末端位置（num_joints × 3，按关节拓扑序），与 Python 对拍用。 */
SRU_RT_API int  sru_skel_tails(const sru_skel_t *s, double *xyz, uint32_t n);
/* 诊断：最近一次 advance 的浮点蒙皮矩阵（num_bones × 16，行优先 4×4）。 */
SRU_RT_API int  sru_skel_skin_float(const sru_skel_t *s, double *mats, uint32_t n);

/* 片段（sru/data/clips/ 下的 .motion.json，格式同 sru/rig/clips.py）。 */
typedef struct sru_clip sru_clip_t;
SRU_RT_API int      sru_clip_load(const char *path, sru_clip_t **out);
SRU_RT_API void     sru_clip_free(sru_clip_t *c);
SRU_RT_API uint32_t sru_clip_frames(const sru_clip_t *c);
SRU_RT_API double   sru_clip_fps(const sru_clip_t *c);
SRU_RT_API int      sru_clip_frame(const sru_clip_t *c, uint32_t i, sru_motion_t *m);

/* ---------------------------------------------------------------- 整数段 */

typedef struct sru_cage sru_cage_t;

typedef struct sru_cage_info {
    uint32_t num_ctrl;            /* 笼顶点 V */
    uint32_t num_expr;
    uint32_t num_bones;           /* 蒙皮矩阵至少要有这么多行（最大骨骼号 + 1） */
    uint32_t num_patches;         /* P */
    uint32_t max_terms;           /* 每个控制点最多几项模板 */
    uint32_t threads;
} sru_cage_info_t;

/* threads <= 0：按处理器数自动取。 */
SRU_RT_API int  sru_cage_create(const sru_asset_t *a, int threads, sru_cage_t **out);
SRU_RT_API void sru_cage_free(sru_cage_t *c);
SRU_RT_API int  sru_cage_get_info(const sru_cage_t *c, sru_cage_info_t *info);

/* 控制点更新（control_update.update）：输出笼顶点 Q12（V × 3），saturated 可传 NULL。 */
SRU_RT_API int sru_cage_update(sru_cage_t *c, const uint32_t *weights_q16, uint32_t nexpr,
                               const int32_t *rot_q14, const int32_t *trans_q20, uint32_t nbones,
                               int16_t *cage_out, uint32_t *saturated);
/* 模板展开（golden.apply_stencils）：P × 16 × 3 个 Q12。 */
SRU_RT_API int sru_cage_stencils(sru_cage_t *c, const int16_t *cage, int32_t *ctrl_out);
/* 视图变换（golden.view_transform）：view 是 4×4 行优先（只用前 3 行），n 个点。 */
SRU_RT_API int sru_cage_view(sru_cage_t *c, const int32_t *ctrl, uint32_t n, const int64_t view[16],
                             int32_t *out);
/* 提交顺序（golden.depth_bucket_order，输入是视图空间控制点 P × 16 × 3）：order[P]。 */
SRU_RT_API int sru_cage_order(sru_cage_t *c, const int32_t *ctrl_view, uint32_t buckets,
                              uint32_t *order);
/* 邻接表（stitch_stream.edge_table，输入同上）：edge_id[P*4]、flip 位 [P]（槽 s 在 bit s）、
 * edge_count[*n_edges]（调用方给 P*4 项的空间）。 */
SRU_RT_API int sru_cage_edges(sru_cage_t *c, const int32_t *ctrl_view, uint32_t *edge_id,
                              uint8_t *flip_bits, uint32_t *edge_count, uint32_t *n_edges);

typedef struct sru_patch_timing {
    double stencils_s, view_s, order_s, edges_s, pack_s;
} sru_patch_timing_t;

/*
 * 整条整数段：笼顶点 → 根面片表（每片 256 字节，sru/board/patchrec.py 的格式，按提交顺序），
 * 写进 out（至少 P × 256 字节，一般就是 sru_dev_patch_buf）；*count = P。t 可传 NULL。
 */
SRU_RT_API int sru_cage_patches(sru_cage_t *c, const int16_t *cage, const int64_t view[16],
                                uint32_t buckets, uint8_t *out, uint32_t *count,
                                sru_patch_timing_t *t);

/* ================================================================ 轨道相机（rt_camera.c）
 *
 * sru_live 的鼠标视角（计划书已定事项第 68 条）。浮点相机 → Q12 视图矩阵（look_at +
 * quantize_camera）与视图空间灯光方向（viewer_lights，灯固定在世界里）；属主机浮点段，以 C 为准。
 */

typedef struct sru_orbit {
    double target[3];             /* 目标点（世界，米） */
    double distance;              /* 相机到目标点的距离 */
    double yaw_deg;               /* 绕 +Y：0 = 相机在目标点 +Z 方向 */
    double pitch_deg;             /* 仰角：正 = 相机在目标点上方 */
} sru_orbit_t;

SRU_RT_API int sru_camera_orbit_eye(const sru_orbit_t *o, double eye[3]);
/* look_at(eye, target, up = +Y) 再 rint(× 2^12)，行优先 4×4。 */
SRU_RT_API int sru_camera_view_q12(const double eye[3], const double target[3], int64_t view_q[16]);
/* 只改 shade 的 light_dir 与 hemi_dir（Q1.14，视图空间），其余字段不动。 */
SRU_RT_API int sru_camera_lights(const int64_t view_q[16], sru_shade_t *shade);
SRU_RT_API int sru_camera_orbit_frame(const sru_orbit_t *o, int64_t view_q[16], sru_shade_t *shade);

/* ================================================================ 面捕输入（M6.3，rt_face.c）
 *
 * 照 sru/rig/ipad.py 与 motion.py::arkit_to_motion 移植（计划书已定事项第 62 条）。
 * 解析与转换在 ASCII 报文、十进制数字的范围内与 Python 逐位一致（tests/test_host_face.py）。
 */

#define SRU_ARKIT_COUNT      52
#define SRU_LIVELINK_VERSION 6
#define SRU_LIVELINK_MH_VERSION 1         /* Live Link Face 1.5+ MetaHuman 实时包（小端） */
#define SRU_LIVELINK_PORT    11111
#define SRU_IFACIALMOCAP_PORT 49983

enum { SRU_FACE_AUTO = 0, SRU_FACE_LIVELINK = 1, SRU_FACE_IFACIALMOCAP = 2,
       SRU_FACE_LIVELINK_MH = 3 };

typedef struct sru_face_packet {
    double   arkit[SRU_ARKIT_COUNT];   /* 顺序同 motion.py 的 ARKIT_52；包里没有的项是 0 */
    double   head_deg[3];              /* yaw, pitch, roll（度） */
    uint32_t protocol;                 /* SRU_FACE_LIVELINK / _LIVELINK_MH / _IFACIALMOCAP */
    uint32_t has_seq;
    int64_t  seq;                      /* Live Link 的帧号，或 iFacialMocap 的 sru_meta 序号 */
    uint32_t has_sent;
    double   sent_ms;                  /* sru_meta 里发送端的 Unix 毫秒（只有模拟器发） */
    double   recv_ms;                  /* 收包线程收到的 Unix 毫秒（sru_face_parse 不填） */
} sru_face_packet_t;

typedef struct sru_face_stats {
    uint64_t packets;                  /* 解析成功的包 */
    uint64_t bad;                      /* 解析失败的包 */
    uint64_t seq_gaps;                 /* 序号跳过的个数（丢包） */
    uint64_t reordered;                /* 序号不大于上一个的包 */
} sru_face_stats_t;

/* ARKit 第 i 个系数的名字（i >= 52 返回 NULL）。 */
SRU_RT_API const char *sru_arkit_name(uint32_t i);
/* 解析一个 UDP 包。protocol = SRU_FACE_AUTO 时：第一个字节是 6 → Live Link ARKit v6；
 * 前两个字节是 01 00（且至少 4 字节）→ Live Link MetaHuman v1；其余按 iFacialMocap 文本。 */
SRU_RT_API int  sru_face_parse(const void *data, size_t n, int protocol, sru_face_packet_t *out);
/* ARKit → Motion State v0（18 维，结果按 float32 取整；camera 可传 NULL = 0）。 */
SRU_RT_API int  sru_face_to_motion(const sru_face_packet_t *p, const double camera[3],
                                   sru_motion_t *m);
/* 当前 Unix 时间（毫秒，系统精确时钟），与 Python time.time() * 1000 同一个时基。 */
SRU_RT_API double sru_wall_ms(void);

/* 收包线程：绑定 bind_addr:port（NULL = 0.0.0.0；port = 0 让系统挑，用 sru_face_rx_port 取），
 * 只保留最新一包。 */
typedef struct sru_face_rx sru_face_rx_t;
SRU_RT_API int      sru_face_rx_open(const char *bind_addr, uint16_t port, int protocol,
                                     sru_face_rx_t **out);
SRU_RT_API uint16_t sru_face_rx_port(const sru_face_rx_t *r);
/* 返回 1 = 有包（*p 是最新一包），0 = 还没收到过，负数 = 失败；p / st 可传 NULL。 */
SRU_RT_API int      sru_face_rx_latest(sru_face_rx_t *r, sru_face_packet_t *p,
                                       sru_face_stats_t *st);
SRU_RT_API void     sru_face_rx_close(sru_face_rx_t *r);

#ifdef __cplusplus
}
#endif

#endif
