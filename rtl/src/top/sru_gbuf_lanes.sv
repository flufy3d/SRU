`default_nettype none
// 多路填充顶层：一个前端、一个四边形级 Hi-Z、LANES 路填充。
// 端口与 `sru_gbuf_pipe` 相同（另加 LANES / TLOG / FIFO 深度参数与每路的统计输出），
// 整帧结果与 `sru_gbuf_pipe` 逐位一致；多路只改变「哪个四边形送给哪几路」与拍数。
//
// 结构：
//   sru_quad_front   根面片 → 微四边形（切分、分叉 / 汇合 FIFO、顶点法线、位移、属主复制、组装）；
//                    同一路顶点另外从旁听口 tap_* 送给 sru_stitch
//   sru_stitch       面片信息 pi_* + 顶点流 → 缝合三角形（与微四边形同格式，pad = 1）；
//                    位移后的属主复制经查询口 oq_* / or_* 向它查边
//   sru_rd_arb       位移级（主端口 0）与各路颜色级（主端口 1..LANES）共用一个 DDR 读口
//   sru_ddr_arb      各路 z-buffer 拆分单元（sru_zbuf_split）的 512 位载荷口共用一个
//                    G-buffer DDR 命令口（gd_*）；第 i 路基址 = cfg_gbuf_base + i*2^(LAW-3)
//   ── 合并（本文件）──
//   普通微四边形与缝合三角形轮流进 Hi-Z（与 `sru_gbuf_pipe` 相同）；选中的一条先打进
//   HZ_IN 寄存器（一项），包围盒的 min / max 从寄存器出发
//   sru_hiz          四边形级 Hi-Z 查询（重叠流水，稳定时每 4 拍收一条），
//                    cfg_hiz_en = 1 且 m_cull = 1 的丢掉
//   ── 分发（本文件）──
//   Hi-Z 输出先过两项寄存片（dsp_*，ready 只由寄存器给出），再两级掩码流水：
//   dpx_* 算像素包围盒（四角 min / max、>> 4、外扩、夹取），dmsk_* 算块坐标与
//   lane_mask；掩码寄存好之后才和每路 FIFO 的占用比较，决定压不压（细节见「分发流水线」）。
//   每一路前面一个同步 FIFO（深 QDEPTH 条四边形）；一个四边形的掩码里所有路的 FIFO
//   都有空位时，才把它同时压进这些 FIFO。空位按「当前占用 < QDEPTH」判，压缩与弹出
//   同拍时指针各自前进，占用不变。
//   sru_fill_lane x LANES  每一路只光栅化 / 只写分给它的 16x16 块（z-buffer 是
//                    sru_zbuf_split：片上有效位 / 深度 / 并列键，载荷在本路的 DDR 字区间）
//   ── Hi-Z 更新合并（本文件）──
//   每一路一个「写入被接受」事件 FIFO（深 UDEPTH），轮询送进 sru_hiz；FIFO 满时丢掉
//   这条事件并计入 stat_upd_dropped。为什么丢事件是安全的见下面的「Hi-Z 更新合并」。
//   ── 清空 / 读出（本文件）──
//   start_clear 转给所有路与 Hi-Z；start_dump 由本文件的读出状态机按行扫描顺序走每个
//   像素，用 sru_lane_map 算 (lane, addr)，从那一流的流式读口读，经一个小 FIFO 以
//   valid/ready 送出。m_addr = py * W + px，与 `sru_gbuf_pipe` 的读出流格式相同。
//
// 为什么掩码外的路不可能有这个四边形的片段（与广播接法结果相同的理由）：
//   1. 一个片段属于哪一路只由它的像素决定（sru_lane_map：(tx, ty) 决定 lane），与
//      四边形、路无关。所以「把四边形只送给掩码里的路」不会改变任何一路收到的
//      片段，只会少做无用的光栅化。
//   2. sru_quad_raster 只输出中心落在四边形包围盒内的像素：覆盖像素的中心
//      (px*16+8, py*16+8) 在四个角点的 Q4 坐标的 min / max 之间，所以
//      floor(minx/16) - 1 <= px <= floor(maxx/16)（y 同理）。本文件取
//      xmin = min(Q4) >> 4（算术右移 = 向下取整）、xmax = max(Q4) >> 4，再四边各
//      外扩 2 像素、夹到画面内，得到的像素范围一定包含光栅化真正输出的范围。
//   3. 掩码 = 这个像素范围覆盖到的每个块的 lane 的并集（块范围超过 4x4 时取全部路，
//      只会更大）。所以每个片段的像素所在的块在范围内，它的 lane 在掩码里。
//   4. 于是各路过滤后留下的片段并集 = 广播时所有路留下的片段并集；每一路自己的
//      z-buffer 只存自己的块，整帧读出与单路逐位相同。Hi-Z 在分发之前、按四边形
//      剔除，与单路时完全相同（开关 Hi-Z 输出不变）。
//
// 缝合（cfg_stitch_en = 1 时）：根面片流多带邻接表的三个字段 s_eid / s_flip / s_count，
//   与根面片进 sru_quad_front 的同一拍送进 sru_stitch 的面片信息队列（两边都 ready
//   才握手）。顶点从旁听口来，缝合单元忙时前端一起停，所以顶点不会丢。一帧的根面片
//   送完由 frame_flush 通知；等前端 busy 落下、根面片信息小队列排空再给 sru_stitch
//   一个单拍 flush。面片信息等前端报出这个根面片的事件（出了第一个子片 / 处理完一个
//   子片都没出）才送，被剔除的带 culled 位，详见下面「根面片信息的小队列」一段。
//   cfg_stitch_en = 0 时 tap_ready 恒 1、v_valid 恒 0、pi_valid 恒 0，端口行为与没有
//   缝合单元时逐拍相同（现有 gbuf_lanes* 用例的拍数不变）。
//
// 缝合三角形的 pad = 1 对分发掩码没有影响：sru_quad_raster 在 pad > 0 时把候选像素
//   左右各多扩 1 像素（padpx = (pad+8)/16 + 1 = 1），即
//     pxlo = ceil((minx-8)/16) - 1 >= floor(minx/16) - 1
//     pxhi = floor((maxx-8)/16) + 1 <= floor(maxx/16) + 1
//   本文件下面的掩码按 floor(min/16) 再外扩 2 像素，两边各多出至少 1 像素，所以普通
//   四边形与缝合三角形共用同一套包围盒计算，不需要按 pad 再外扩。
//
// keep = 0 的四边形：sru_quad_raster 对 !keep 直接丢整个四边形（不产生片段）。
//   所以分发时直接吃掉，不占任何路的 FIFO（普通四边形的坐标 / 属性已被组装单元写成 0，
//   缝合三角形保留原值但也不会被光栅化）；`slast` 在填充路里没有消费者（sru_fill_lane
//   的 s_slast 端口注明「本单元不用」），不会丢下游要用的标记。keep = 0 仍计入
//   stat_quads（与 sru_gbuf_pipe 同）。
//
// Hi-Z 更新合并（为什么 FIFO 满时丢掉事件不会让剔除变得不保守）：
//   块表的项是 (cnt, mx)：cnt 是记录到的 `first = 1` 事件数，mx 是记录到的写入深度
//   的最大值；块「有效」当且仅当 cnt == 块内像素数，有效块才参与剔除。
//   a. 一个像素在整个帧里恰好产生一条 first = 1 的事件（z-buffer 的 acc_first 是
//      「写之前像素是空的」，含前递）。如果某条 first = 1 被丢掉，cnt 就永远比块内
//      像素数少，这个块一直无效 —— 只会少剔。
//   b. 如果所有 first = 1 都记下了，mx >= 每个像素「第一次被接受」的深度。z-buffer
//      只接受让像素变近（或深度相等、载荷更小）的写入，所以之后任何一次被接受的
//      写入深度都 <= 该像素当时的深度 <= 它第一次被接受的深度 <= mx。也就是说
//      丢掉任何 first = 0 的事件都不会让 mx 小于块内某个像素的真实深度。
//   c. 结论：丢掉的事件只会让表更保守（块更少有效 / mx 更大），查询仍然只会「少剔」；
//      画面与不丢时逐位相同，只有拍数会差。stat_upd_dropped 报告丢了多少条。
//   d. 为什么不用反压：z-buffer 的 acc_* 是跟写口同拍的单拍事件，没有 ready（线上
//      不能反压）；反压片段的入口也不能收回已经在流水线里、已经决定要产生事件的
//      片段。所以在事件 FIFO 满时丢掉并计数是唯一自洽的办法。
//   e. sru_zbuf_split 的 acc_* 比 sru_zbuf 晚若干拍（写入在 S3 之后，并列回读赢的
//      更晚），但事件的语义没变：仍然每个赢的片段一拍、first = 写之前像素是空的、
//      深度是赢的那个深度。事件晚到只会让块表更旧（cnt 更小 / mx 更小），查询读到
//      的值仍然只会偏大，所以「只会少剔、不会剔错」的结论不变，画面与早到相同，
//      只有拍数可能差。idle 已经把新单元的在途写（busy 含 DDR 写 FIFO）与并列回读
//      算进去，也把 Hi-Z 的在途更新（upd_idle）算进去。
//
// 读出：start_dump 之后状态机从 (0, 0) 走到 (W-1, H-1)，按行扫描顺序每拍向目标
//   路的流式读口送一个像素地址（目标路能收时；输出 FIFO 满只反压结果，不会在字
//   中间停住发请求），结果按请求顺序从每路的 sm_* 回来，再按行扫描顺序压进一个深
//   OUTDEPTH 的 FIFO，按 valid/ready 送出。请求与输出是两条各自递增的扫描指针：
//   发出的像素按顺序进各路的槽 FIFO，输出指针走到哪个像素就从哪一路取它最早未取
//   的结果（每一路内部保序，所以正好是那个像素）。DDR 读在 sru_zbuf_split 内部
//   按 8 个像素一个字合并，多个字可以同时在途；读出拍数基本不随 DDR 读延迟变化。
//   LANES > 1 时读出地址就是 sru_lane_map 算出的那一路的路内地址（块优先排法）；
//   LANES = 1 时 sru_fill_lane 的 z-buffer 用的是行扫描地址 py * cam_width + px，
//   所以这一路直接用这个地址。调用方保证 start_dump 之前通路已经 idle（流式读口
//   只在空闲时有效，busy 含流式读口的槽与在途读）。
//
// idle：前端 busy、每一路的 busy、每路四边形 FIFO 非空、每路更新 FIFO 非空、
//   Hi-Z 的输入 / 在途输出 / 分发流水线 / 清空 / 更新落盘、读出状态机（含在途请求）
//   一起取反，再用 6 位计数器确认连续 64 拍都为真。cfg_stitch_en = 1 时还要算上缝合单元的 busy，并且
//   要求已经收到 frame_flush、flush 也已经发给缝合单元。zbuf_busy：所有路的 z-buffer
//   （新单元的 busy 含 DDR 写 FIFO 未排空与并列回读）、Hi-Z、读出状态机（语义同
//   `sru_gbuf_pipe`：清空 / 读出 / 流水线未空）。
//
// 同步高有效复位；没有上电初值；valid 不组合依赖同一通道的 ready；不用除法器。
// QDEPTH / UDEPTH / OUTDEPTH 必须是 2 的幂（环形指针用低位截断回绕）。

module sru_gbuf_lanes
    import sru_pkg::*;
#(
    parameter int NPIX     = 480000,
    parameter int AW       = 19,
    parameter int W        = 800,       // 画面宽
    parameter int H        = 600,       // 画面高
    parameter int LANES    = 4,         // 1、2、4
    parameter int TLOG     = 4,         // 块边长 = 2^TLOG 像素（与 sru_lane_map 一致）
    parameter int QDEPTH   = 8,         // 每一路的四边形 FIFO 深度（条）
    parameter int UDEPTH   = 16,        // 每一路的 Hi-Z 更新事件 FIFO 深度（条）
    parameter int OUTDEPTH = 16,        // 读出 FIFO 深度（条）
    parameter int SLOTS    = 2048,      // sru_stitch 的顶点存储器槽数
    parameter int PIQ      = 64         // sru_stitch 的面片信息 FIFO 深度
) (
    input  wire logic               clk,
    input  wire logic               rst,
    input  wire logic               lut_we,          // 倒数查找表写口：sru_dice_front、顶点投影、sru_gbuf_pack
    input  wire logic [7:0]         lut_addr,
    input  wire logic [9:0]         lut_wdata,
    input  wire logic               rlut_we,         // rsqrt 查找表写口：sru_normal_tan、sru_normalize_q14
    input  wire logic [7:0]         rlut_addr,
    input  wire logic [19:0]        rlut_wdata,
    input  wire logic [15:0]        cam_focal,
    input  wire logic [31:0]        cam_near16_ctrl, // near * scale * 16：选幂次时投影控制点用
    input  wire logic [31:0]        cam_near16,      // near * 16：投影采样点、判深度有效用
    input  wire logic [11:0]        cam_width,
    input  wire logic [11:0]        cam_height,
    input  wire logic [7:0]         cfg_g_q4,
    input  wire logic               cfg_bspline,
    input  wire logic               cfg_hiz_en,      // 一帧内保持不变：1 = Hi-Z 剔除生效，0 = 一级直通（cull = 0）
    input  wire logic               cfg_stitch_en,   // 一帧内保持不变：1 = 缝合三角形也进填充
    // 顶点位移（直通 sru_quad_front 里的 sru_vertex_disp）；cfg_disp_en = 0 时旁路，DDR 读口不动
    input  wire logic               cfg_disp_en,
    input  wire logic [24:0]        cfg_tex_base,
    input  wire logic [24:0]        cfg_dir_words,
    input  wire logic [24:0]        cfg_bnd_base,
    output logic                    rd_cmd_valid,
    input  wire logic               rd_cmd_ready,
    output logic [24:0]             rd_cmd_addr,
    output logic [6:0]              rd_cmd_len,
    input  wire logic               rd_dat_valid,
    output logic                    rd_dat_ready,
    input  wire logic [511:0]       rd_dat_data,
    input  wire logic               rd_dat_last,
    // G-buffer 的 DDR 命令口（每一路 sru_zbuf_split 的 512 位载荷区，与贴图读口分开）：
    // 各路经 sru_ddr_arb 共用。第 i 路的基址 = cfg_gbuf_base + i * 2^(LAW-3)，
    // 各路的字区间不重叠。
    input  wire logic [25:0]        cfg_gbuf_base,
    output logic                    gd_valid,
    input  wire logic               gd_ready,
    output logic                    gd_write,
    output logic [25:0]             gd_addr,
    output logic [511:0]            gd_wdata,
    output logic [63:0]             gd_be,
    input  wire logic               gd_rvalid,
    input  wire logic [511:0]       gd_rdata,
    output logic                    err_disp,        // 位移级的越界 / 步长超宽（粘滞）
    // 位移后公共边的属主复制（sru_quad_front 里的 sru_owner_buf 向 sru_stitch 查边）；
    // 只在 cfg_stitch_en = 1 且 cfg_disp_en = 1 时有意义，cfg_owner_en = 0 时旁路
    input  wire logic               cfg_owner_en,
    // 片段颜色（各路填充路里的 sru_frag_color）：1 = G-buffer 字的低 16 位是 RGB565。
    // 与顶点位移共用 cfg_tex_base / cfg_dir_words / cfg_bnd_base 和 DDR 读口（sru_rd_arb 仲裁）。
    input  wire logic               cfg_color_en,
    output logic [31:0]             st_color_loads,  // 各路颜色块装载次数之和
    output logic [31:0]             st_color_wait,   // 各路因装载挡住片段的拍数之和
    output logic                    err_owner,
    output logic [31:0]             st_owner_queries,
    output logic [31:0]             st_owner_edge,
    output logic [31:0]             st_owner_corner,
    output logic [31:0]             st_owner_wait,
    // 帧控制（单拍脉冲）
    input  wire logic               start_clear,     // 清空所有路的 z-buffer、Hi-Z 块表与 FIFO
    input  wire logic               start_dump,      // 读出整帧（调用方先等 idle）
    input  wire logic               frame_flush,     // 单拍：这一帧的根面片已经全部送完
    output logic                    zbuf_busy,       // 某一路 z-buffer / Hi-Z / 读出在忙
    output logic                    idle,            // 整条通路里没有数据，且已连续保持 64 拍
    output logic [31:0]             stat_quads,      // 进到 Hi-Z 这一级的四边形数（keep = 1）
    output logic [31:0]             stat_hiz_culled, // 被 Hi-Z 剔掉的四边形数（cfg_hiz_en = 1 时）
    output logic [31:0]             stat_seam_quads, // 送进填充的缝合三角形数
    output logic [31:0]             stat_lane_quads [LANES],   // 每一路收到的四边形数
    output logic [31:0]             stat_lane_frags [LANES],   // 每一路送进 z-buffer 的片段数
    output logic [31:0]             stat_upd_dropped,          // 更新 FIFO 满时丢掉的事件数
    output logic [31:0]             st_tie_reads,              // 各路并列回读次数之和
    // 上游：每个根面片一条（s_eid / s_flip / s_count 是邻接表，随面片一起送）
    input  wire logic               s_valid,
    output logic                    s_ready,
    input  wire logic [13:0]        s_pid,
    input  wire logic [4*16-1:0]    s_eid,           // 槽位 0 = u0，1 = u1，2 = v0，3 = v1
    input  wire logic [3:0]         s_flip,
    input  wire logic [4*3-1:0]     s_count,         // 各边被几个面片用到（饱和到 7）
    input  wire logic [48*32-1:0]   s_p,
    // 读出流：每个像素一条（m_addr = py * W + px）
    output logic                    m_valid,
    input  wire logic               m_ready,
    output logic [AW-1:0]           m_addr,
    output logic                    m_filled,
    output logic [27:0]             m_depth,
    output logic [63:0]             m_word,
    output logic                    m_last,
    // 错误标志（粘滞）
    output logic                    err_overflow,    // sru_patch_split 的栈溢出
    output logic                    err_range,       // sru_quad_assemble 的坐标越界
    output logic                    err_stitch       // sru_stitch 的四个错误标志汇总
);

    // start_clear 扇出：每组接收者一份寄存器副本（`(* preserve *)`，防止 Quartus 并回一个）。
    // 原来外壳整片编译里 sru_core 的 start_clear 直接扇到前端、Hi-Z、缝合、各路与本文件的
    // 计数器，走线两段各约 3 ns（docs/board.md 3.9 节）。各组同时晚一拍，彼此对齐。
    (* preserve *) logic             sc_front, sc_hiz, sc_stitch, sc_top;
    (* preserve *) logic [LANES-1:0] sc_lane;
    always_ff @(posedge clk) begin
        sc_front  <= start_clear;
        sc_hiz    <= start_clear;
        sc_stitch <= start_clear;
        sc_top    <= start_clear;
        sc_lane   <= {LANES{start_clear}};
    end


    localparam int DW    = 28;                       // z-buffer 深度位宽
    localparam int S     = (LANES == 1) ? 0 : (LANES / 2);   // sru_lane_map 的 S
    localparam int LAW   = sru_pkg::lane_law(W, H, TLOG, LANES);
    localparam int QCW   = $clog2(QDEPTH + 1);
    localparam int QAW   = (QDEPTH <= 1) ? 1 : $clog2(QDEPTH);
    localparam int UCW   = $clog2(UDEPTH + 1);
    localparam int UW    = 10 + 10 + DW + 1;         // {first, depth, y, x}
    localparam int OCW   = $clog2(OUTDEPTH + 1);
    localparam int OAW   = (OUTDEPTH <= 1) ? 1 : $clog2(OUTDEPTH);

    // 四边形 tag 的字段排法（与 sru_gbuf_pipe 逐位相同）：
    //   x / y（四个角点各 20 位）、d / u / v（各 4x32）、ext（4x48，法线）、
    //   pid(14)、local(8)、keep(1)、slast(1)、pad(4，普通四边形 0、缝合三角形 1)。
    localparam int HZ_X_LSB     = 0;
    localparam int HZ_Y_LSB     = HZ_X_LSB + 4*20;      // 80
    localparam int HZ_D_LSB     = HZ_Y_LSB + 4*20;      // 160
    localparam int HZ_U_LSB     = HZ_D_LSB + 4*32;      // 288
    localparam int HZ_V_LSB     = HZ_U_LSB + 4*32;      // 416
    localparam int HZ_EXT_LSB   = HZ_V_LSB + 4*32;      // 544
    localparam int HZ_PID_LSB   = HZ_EXT_LSB + 4*48;    // 736
    localparam int HZ_LOCAL_LSB = HZ_PID_LSB + 14;      // 750
    localparam int HZ_KEEP_LSB  = HZ_LOCAL_LSB + 8;     // 758
    localparam int HZ_SLAST_LSB = HZ_KEEP_LSB + 1;      // 759
    localparam int HZ_PAD_LSB   = HZ_SLAST_LSB + 1;     // 760
    localparam int HZ_TAG_W     = HZ_PAD_LSB + 4;       // 764

    // ---------------------------------------------------------------- 跨段信号
    // 这些信号被后面两段以上使用，先声明，避免依赖工具对「先用后声明」的宽容。

    // 缝合单元的控制信号（前端实例要用到 st_pi_ready / tap_ready，所以先声明）。
    logic             st_pi_valid, st_pi_ready;
    logic             root_first, root_cull;          // 前端的根面片事件
    localparam int    RQ = 4;                         // 根面片信息小队列（见下面的说明）
    logic [13:0]      rq_pid   [RQ];
    logic [4*16-1:0]  rq_eid   [RQ];
    logic [3:0]       rq_flip  [RQ];
    logic [4*3-1:0]   rq_count [RQ];
    logic [RQ-1:0]    rq_done, rq_culled;
    logic [1:0]       rq_wp, rq_ep, rq_rp;
    logic [2:0]       rq_cnt;
    wire logic        rq_full  = (rq_cnt == 3'(RQ));
    wire logic        rq_push  = cfg_stitch_en && s_valid && s_ready;
    wire logic        rq_event = cfg_stitch_en && (root_first || root_cull);
    wire logic        rq_pop   = st_pi_valid && st_pi_ready;
    assign st_pi_valid = cfg_stitch_en && (rq_cnt != 3'd0) && rq_done[rq_rp];
    logic             st_v_valid, st_v_ready;
    logic             st_m_valid, st_m_ready;
    logic             st_m_keep;
    logic [4*20-1:0]  st_m_x, st_m_y;
    logic [4*28-1:0]  st_m_d;
    logic [4*32-1:0]  st_m_u, st_m_v;
    logic [4*48-1:0]  st_m_ext;
    logic [13:0]      st_m_pid;
    logic [7:0]       st_m_local;
    logic             st_m_corner, st_m_pad;
    logic             st_busy;
    logic             st_err_full, st_err_lines, st_err_pi, st_err_pairq;
    logic             st_flush, st_frame_start;
    logic             front_s_ready;

    // 属主复制的查询口：前端（sru_owner_buf）→ 缝合单元
    logic               oq_valid, oq_ready;
    logic [15:0]        oq_eid;
    logic [4:0]         oq_e;
    logic [12:0]        oq_num0;
    logic               oq_flip;
    logic [5:0]         oq_n;
    logic               or_valid, or_ready;
    logic [4:0]         or_t;
    logic               or_hit;
    logic signed [19:0] or_x, or_y;
    logic [27:0]        or_d;
    logic               or_dvalid, or_last;

    // DDR 读口：前端位移级（主端口 0）与各路颜色级（主端口 1..LANES）经 sru_rd_arb 共用
    logic               fr_rd_cmd_valid, fr_rd_cmd_ready, fr_rd_dat_valid, fr_rd_dat_ready;
    logic [24:0]        fr_rd_cmd_addr;
    logic [6:0]         fr_rd_cmd_len;
    logic [LANES-1:0]   lane_rd_cmd_valid, lane_rd_cmd_ready;
    logic [LANES*25-1:0] lane_rd_cmd_addr;
    logic [LANES*7-1:0] lane_rd_cmd_len;
    logic [LANES-1:0]   lane_rd_dat_valid, lane_rd_dat_ready;
    logic [511:0]       ar_dat_data;
    logic               ar_dat_last;
    logic [15:0]        lane_color_loads [LANES];
    logic [31:0]        lane_color_wait  [LANES];

    // 旁听口（送进 sru_stitch 的顶点流）
    logic             tap_valid, tap_ready;
    logic [13:0]      tap_pid;
    logic [2:0]       tap_ku, tap_kv;
    logic [3:0]       tap_su, tap_sv;
    logic [7:0]       tap_iu, tap_iv;
    logic [4:0]       tap_ju, tap_jv;
    logic signed [19:0] tap_x, tap_y;
    logic [27:0]      tap_d;
    logic             tap_dvalid;
    logic [47:0]      tap_n;

    logic                    q_valid, q_ready;
    logic                    q_keep;
    logic [4*20-1:0]         q_x, q_y;
    logic [4*32-1:0]         q_d, q_u, q_v;
    logic [4*48-1:0]         q_ext;
    logic [13:0]             q_pid;
    logic [7:0]              q_local;
    logic                    q_slast;
    logic                    front_busy;

    logic                    hz_s_ready;
    logic                    hz_m_valid;
    logic                    hz_m_ready;
    logic                    hz_m_cull;
    logic [HZ_TAG_W-1:0]     hz_m_tag;
    logic                    hz_busy;
    logic                    hz_upd_idle;

    logic [LANES-1:0]        lq_push;
    logic [LANES-1:0]        lq_valid;
    logic [LANES-1:0]        lq_pop;
    logic [LANES-1:0]        lq_full;
    logic [HZ_TAG_W-1:0]     lq_dout [LANES];

    logic [LANES-1:0]        lane_s_ready;
    logic [LANES-1:0]        lane_busy;
    logic [LANES-1:0]        lane_zbuf_busy;
    logic [31:0]             lane_frags [LANES];
    logic [LANES-1:0]        lane_acc_valid;
    logic [LANES-1:0]        lane_acc_first;
    logic [DW-1:0]           lane_acc_depth [LANES];
    logic [9:0]              lane_acc_x     [LANES];
    logic [9:0]              lane_acc_y     [LANES];

    logic [LANES-1:0]        lane_sv_valid;
    logic [LAW-1:0]          lane_sv_addr  [LANES];
    logic [LANES-1:0]        lane_sv_ready;
    logic [LANES-1:0]        lane_sm_valid;
    logic [LANES-1:0]        lane_sm_ready;
    logic [LANES-1:0]        lane_sm_filled;
    logic [DW-1:0]           lane_sm_depth [LANES];
    logic [63:0]             lane_sm_word  [LANES];
    logic [31:0]             lane_tie_reads [LANES];

    // G-buffer 的 DDR 命令口：每一路一组，经 sru_ddr_arb 共用
    logic [LANES-1:0]        lane_gd_valid, lane_gd_ready, lane_gd_write;
    logic [LANES*26-1:0]     lane_gd_addr;
    logic [LANES*512-1:0]    lane_gd_wdata;
    logic [LANES*64-1:0]     lane_gd_be;
    logic [LANES-1:0]        lane_gd_rvalid;
    logic [511:0]            gbuf_rdata;           // 读数据广播给所有路（arb 的输出）

    logic [UW-1:0]           uf_ent [LANES][UDEPTH];
    logic [UCW-1:0]          uf_cnt [LANES];
    logic [LANES-1:0]        uf_pop;
    logic                    upd_valid;
    logic [1:0]              upd_sel;
    logic [1:0]              rr;

    wire logic [UW-1:0]      upd_word;
    wire logic               upd_first;
    wire logic [DW-1:0]      upd_depth;
    wire logic [9:0]         upd_y;
    wire logic [9:0]         upd_x;

    // ---------------------------------------------------------------- DDR 读口仲裁
    // 主端口 0 = 前端的位移级，1..LANES = 各路的颜色级；顺序 FIFO 保证数据按命令顺序回到
    // 对应的主端口（见 sru_rd_arb）。

    sru_rd_arb #(.N(LANES + 1)) u_rd_arb (
        .clk         (clk),
        .rst         (rst),
        .s_cmd_valid ({lane_rd_cmd_valid, fr_rd_cmd_valid}),
        .s_cmd_ready ({lane_rd_cmd_ready, fr_rd_cmd_ready}),
        .s_cmd_addr  ({lane_rd_cmd_addr, fr_rd_cmd_addr}),
        .s_cmd_len   ({lane_rd_cmd_len, fr_rd_cmd_len}),
        .s_dat_valid ({lane_rd_dat_valid, fr_rd_dat_valid}),
        .s_dat_ready ({lane_rd_dat_ready, fr_rd_dat_ready}),
        .s_dat_data  (ar_dat_data),
        .s_dat_last  (ar_dat_last),
        .m_cmd_valid (rd_cmd_valid),
        .m_cmd_ready (rd_cmd_ready),
        .m_cmd_addr  (rd_cmd_addr),
        .m_cmd_len   (rd_cmd_len),
        .m_dat_valid (rd_dat_valid),
        .m_dat_ready (rd_dat_ready),
        .m_dat_data  (rd_dat_data),
        .m_dat_last  (rd_dat_last)
    );

    // ---------------------------------------------------------------- G-buffer DDR 口仲裁
    // 每一路的 sru_zbuf_split 各有一个 DDR 命令口，这里是另一组端口（gd_*），与上面的
    // 贴图读口分开。轮转仲裁 + 顺序 FIFO（见 sru_ddr_arb），读数据按读命令顺序回到
    // 对应那一路。第 i 路的基址 = cfg_gbuf_base + i * 2^(LAW-3)（移位，每路的地址空间
    // 是 2^LAW 个像素 = 2^(LAW-3) 个 512 位字，NPIX <= 2^LAW，所以互不重叠）。

    sru_ddr_arb #(.N(LANES), .QD(16), .DAW(26)) u_gd_arb (
        .clk       (clk),
        .rst       (rst),
        .s_d_valid (lane_gd_valid),
        .s_d_ready (lane_gd_ready),
        .s_d_write (lane_gd_write),
        .s_d_addr  (lane_gd_addr),
        .s_d_wdata (lane_gd_wdata),
        .s_d_be    (lane_gd_be),
        .s_d_rvalid(lane_gd_rvalid),
        .s_d_rdata (gbuf_rdata),
        .m_d_valid (gd_valid),
        .m_d_ready (gd_ready),
        .m_d_write (gd_write),
        .m_d_addr  (gd_addr),
        .m_d_wdata (gd_wdata),
        .m_d_be    (gd_be),
        .m_d_rvalid(gd_rvalid),
        .m_d_rdata (gd_rdata)
    );

    // ---------------------------------------------------------------- 前端：根面片 → 微四边形

    sru_quad_front u_front (
        .clk             (clk),
        .rst             (rst),
        .lut_we          (lut_we),
        .lut_addr        (lut_addr),
        .lut_wdata       (lut_wdata),
        .rlut_we         (rlut_we),
        .rlut_addr       (rlut_addr),
        .rlut_wdata      (rlut_wdata),
        .cam_focal       (cam_focal),
        .cam_near16_ctrl (cam_near16_ctrl),
        .cam_near16      (cam_near16),
        .cam_width       (cam_width),
        .cam_height      (cam_height),
        .cfg_g_q4        (cfg_g_q4),
        .cfg_bspline     (cfg_bspline),
        .cfg_disp_en     (cfg_disp_en),
        .cfg_tex_base    (cfg_tex_base),
        .cfg_dir_words   (cfg_dir_words),
        .cfg_bnd_base    (cfg_bnd_base),
        .frame_start     (sc_front),
        .rd_cmd_valid    (fr_rd_cmd_valid),
        .rd_cmd_ready    (fr_rd_cmd_ready),
        .rd_cmd_addr     (fr_rd_cmd_addr),
        .rd_cmd_len      (fr_rd_cmd_len),
        .rd_dat_valid    (fr_rd_dat_valid),
        .rd_dat_ready    (fr_rd_dat_ready),
        .rd_dat_data     (ar_dat_data),
        .rd_dat_last     (ar_dat_last),
        .err_disp        (err_disp),
        .cfg_owner_en    (cfg_owner_en),
        .s_eid           (s_eid),
        .s_flip          (s_flip),
        .s_count         (s_count),
        .oq_valid        (oq_valid),
        .oq_ready        (oq_ready),
        .oq_eid          (oq_eid),
        .oq_e            (oq_e),
        .oq_num0         (oq_num0),
        .oq_flip         (oq_flip),
        .oq_n            (oq_n),
        .or_valid        (or_valid),
        .or_ready        (or_ready),
        .or_t            (or_t),
        .or_hit          (or_hit),
        .or_x            (or_x),
        .or_y            (or_y),
        .or_d            (or_d),
        .or_dvalid       (or_dvalid),
        .or_last         (or_last),
        .err_owner       (err_owner),
        .st_owner_queries(st_owner_queries),
        .st_owner_edge   (st_owner_edge),
        .st_owner_corner (st_owner_corner),
        .st_owner_wait   (st_owner_wait),
        .s_valid         (s_valid && (!cfg_stitch_en || !rq_full)),
        .s_ready         (front_s_ready),
        .s_pid           (s_pid),
        .s_p             (s_p),
        .m_valid         (q_valid),
        .m_ready         (q_ready),
        .m_keep          (q_keep),
        .m_x             (q_x),
        .m_y             (q_y),
        .m_d             (q_d),
        .m_u             (q_u),
        .m_v             (q_v),
        .m_ext           (q_ext),
        .m_pid           (q_pid),
        .m_local         (q_local),
        .m_slast         (q_slast),
        .tap_valid       (tap_valid),
        .tap_ready       (tap_ready),
        .tap_pid         (tap_pid),
        .tap_ku          (tap_ku),
        .tap_kv          (tap_kv),
        .tap_su          (tap_su),
        .tap_sv          (tap_sv),
        .tap_iu          (tap_iu),
        .tap_iv          (tap_iv),
        .tap_ju          (tap_ju),
        .tap_jv          (tap_jv),
        .tap_x           (tap_x),
        .tap_y           (tap_y),
        .tap_d           (tap_d),
        .tap_dvalid      (tap_dvalid),
        .tap_n           (tap_n),
        .busy            (front_busy),
        .root_first      (root_first),
        .root_cull       (root_cull),
        .err_overflow    (err_overflow),
        .err_range       (err_range)
    );

    // ---------------------------------------------------------------- 缝合单元
    // 面片信息流：与根面片进前端同一拍送；cfg_stitch_en = 0 时不送。
    // 顶点流：旁听口；cfg_stitch_en = 0 时 tap_ready 恒 1（前端逐拍行为不变）、v_valid 恒 0。

    assign tap_ready = cfg_stitch_en ? st_v_ready : 1'b1;

    assign st_v_valid  = cfg_stitch_en && tap_valid;
    assign s_ready     = cfg_stitch_en ? (front_s_ready && !rq_full)
                                       : front_s_ready;

    // 根面片信息的小队列（RQ 项）：根面片进前端时入队；前端报出这个根面片的事件
    // （root_first = 出了第一个子片，root_cull = 处理完一个子片都没出）时给队里最老的
    // 「还没有事件」的那一项记上结果；队头有了结果就送给缝合单元（带 culled 位）。
    // 前端的拆分单元一次只处理一个根面片、每个根面片恰好一个事件、事件按提交顺序来，
    // 所以事件与队列项一一对应。被接受的面片在第一个子片离开拆分单元时就送出，比它的
    // 第一个顶点到达缝合单元早得多（中间隔着面片设置、切分、投影）；被剔除的面片带
    // culled = 1，缝合单元不等顶点就处理它，所以连续被剔除的面片再多也不会把队列堵死。
    // 队列里最多是「前端入口寄存器里的 1 个 + 拆分单元里的 1 个 + 等缝合单元收的」，4 项够。
    always_ff @(posedge clk) begin
        if (rst || sc_top) begin
            rq_wp   <= '0;
            rq_ep   <= '0;
            rq_rp   <= '0;
            rq_cnt  <= '0;
            rq_done <= '0;
        end else begin
            if (rq_push) begin
                rq_pid[rq_wp]   <= s_pid;
                rq_eid[rq_wp]   <= s_eid;
                rq_flip[rq_wp]  <= s_flip;
                rq_count[rq_wp] <= s_count;
                rq_done[rq_wp]  <= 1'b0;
                rq_wp           <= rq_wp + 2'd1;
            end
            if (rq_event) begin
                rq_done[rq_ep]   <= 1'b1;
                rq_culled[rq_ep] <= root_cull;
                rq_ep            <= rq_ep + 2'd1;
            end
            if (rq_pop) rq_rp <= rq_rp + 2'd1;
            rq_cnt <= rq_cnt + (rq_push ? 3'd1 : 3'd0) - (rq_pop ? 3'd1 : 3'd0);
        end
    end

    // flush：收到 frame_flush 后等前端 busy 连续 64 拍为低、根面片信息队列排空，再给缝合
    // 单元一个单拍脉冲。旁听口没有 FIFO，前端空了就说明这一帧的顶点都已经交给缝合单元了；
    // busy 只覆盖各级的 valid / busy 与 FIFO 计数，投影、组装这些单元内部还有几级流水，
    // 所以要多等 64 拍（与单路顶层同一处理，原因见 sru_gbuf_pipe.sv）。
    logic flush_recv, flush_sent, flush_pulse;
    logic [5:0] flush_quiet_q;

    always_ff @(posedge clk) begin
        if (rst || sc_top) begin
            flush_recv    <= 1'b0;
            flush_sent    <= 1'b0;
            flush_pulse   <= 1'b0;
            flush_quiet_q <= 6'd0;
        end else begin
            flush_pulse <= 1'b0;
            if (frame_flush) flush_recv <= 1'b1;
            if (front_busy || (rq_cnt != 3'd0)) begin
                flush_quiet_q <= 6'd0;
            end else if (flush_quiet_q != 6'd63) begin
                flush_quiet_q <= flush_quiet_q + 6'd1;
            end
            if (flush_recv && !flush_sent && (flush_quiet_q == 6'd63)) begin
                flush_pulse <= 1'b1;
                flush_sent  <= 1'b1;
            end
        end
    end

    assign st_flush       = cfg_stitch_en && flush_pulse;
    assign st_frame_start = cfg_stitch_en && sc_stitch;

    sru_stitch #(.SLOTS(SLOTS), .PIQ(PIQ)) u_stitch (
        .clk         (clk),
        .rst         (rst),
        .pi_valid    (st_pi_valid),
        .pi_ready    (st_pi_ready),
        .pi_pid      (rq_pid[rq_rp]),
        .pi_eid      (rq_eid[rq_rp]),
        .pi_flip     (rq_flip[rq_rp]),
        .pi_count    (rq_count[rq_rp]),
        .pi_culled   (rq_culled[rq_rp]),
        .v_valid     (st_v_valid),
        .v_ready     (st_v_ready),
        .v_pid       (tap_pid),
        .v_ku        (tap_ku),
        .v_kv        (tap_kv),
        .v_su        (tap_su),
        .v_sv        (tap_sv),
        .v_iu        (tap_iu),
        .v_iv        (tap_iv),
        .v_ju        (tap_ju),
        .v_jv        (tap_jv),
        .v_x         (tap_x),
        .v_y         (tap_y),
        .v_d         (tap_d),
        .v_dvalid    (tap_dvalid),
        .v_n         (tap_n),
        .flush       (st_flush),
        .frame_start (st_frame_start),
        // 查询口：来自前端的 sru_owner_buf
        .oq_valid    (oq_valid),
        .oq_ready    (oq_ready),
        .oq_eid      (oq_eid),
        .oq_e        (oq_e),
        .oq_num0     (oq_num0),
        .oq_flip     (oq_flip),
        .oq_n        (oq_n),
        .or_valid    (or_valid),
        .or_ready    (or_ready),
        .or_t        (or_t),
        .or_hit      (or_hit),
        .or_x        (or_x),
        .or_y        (or_y),
        .or_d        (or_d),
        .or_dvalid   (or_dvalid),
        .or_last     (or_last),
        .busy        (st_busy),
        .m_valid     (st_m_valid),
        .m_ready     (st_m_ready),
        .m_keep      (st_m_keep),
        .m_x         (st_m_x),
        .m_y         (st_m_y),
        .m_d         (st_m_d),
        .m_u         (st_m_u),
        .m_v         (st_m_v),
        .m_ext       (st_m_ext),
        .m_pid       (st_m_pid),
        .m_local     (st_m_local),
        .m_corner    (st_m_corner),
        .m_pad       (st_m_pad),
        .err_full    (st_err_full),
        .err_lines   (st_err_lines),
        .err_pi      (st_err_pi),
        .err_pairq   (st_err_pairq),
        .st_pairs    (),
        .st_slots    (),
        .st_frame    ()
    );

    assign err_stitch = st_err_full | st_err_lines | st_err_pi | st_err_pairq;

    // ---------------------------------------------------------------- 第 4.5 级：两路合并 + 四边形级 Hi-Z
    // 四边形全部字段压进 sru_hiz 的 tag（TW = 764），由 sru_hiz 内部的小 FIFO 按顺序
// 存到输出那一拍；cfg_hiz_en = 0 时走一级寄存器直通。
    // 最后一组 4 位是 pad（普通四边形 0、缝合三角形 1），带到填充路的 s_pad。
    // 角点坐标是 20 位有符号 Q4；包围盒按算术右移 4 位换成像素坐标（负数也是向下取整）。
    // dmin 取四个角点深度的最小值，再按 z-buffer 的 28 位截短（keep = 1 时角点深度都在
    // [0, 2^28)，见下面的断言；缝合三角形的角点深度本来就只有 28 位）。

    // 普通微四边形（前端输出）
    wire logic [HZ_TAG_W-1:0] hz_q_tag;
    assign hz_q_tag[HZ_X_LSB     +: 4*20] = q_x;
    assign hz_q_tag[HZ_Y_LSB     +: 4*20] = q_y;
    assign hz_q_tag[HZ_D_LSB     +: 4*32] = q_d;
    assign hz_q_tag[HZ_U_LSB     +: 4*32] = q_u;
    assign hz_q_tag[HZ_V_LSB     +: 4*32] = q_v;
    assign hz_q_tag[HZ_EXT_LSB   +: 4*48] = q_ext;
    assign hz_q_tag[HZ_PID_LSB   +: 14]   = q_pid;
    assign hz_q_tag[HZ_LOCAL_LSB +: 8]    = q_local;
    assign hz_q_tag[HZ_KEEP_LSB]          = q_keep;
    assign hz_q_tag[HZ_SLAST_LSB]         = q_slast;
    assign hz_q_tag[HZ_PAD_LSB   +: 4]    = 4'd0;

    // 缝合三角形（缝合单元输出）：深度 28 位零扩展到 32 位（keep = 1 的顶点深度 < 2^28，
    // keep = 0 的三角形在光栅化里整片丢掉，扩展方式不影响画面）。
    wire logic [4*32-1:0] st_m_d32;
    assign st_m_d32 = {4'd0, st_m_d[3*28 +: 28], 4'd0, st_m_d[2*28 +: 28],
                       4'd0, st_m_d[1*28 +: 28], 4'd0, st_m_d[0*28 +: 28]};

    wire logic [HZ_TAG_W-1:0] hz_st_tag;
    assign hz_st_tag[HZ_X_LSB     +: 4*20] = st_m_x;
    assign hz_st_tag[HZ_Y_LSB     +: 4*20] = st_m_y;
    assign hz_st_tag[HZ_D_LSB     +: 4*32] = st_m_d32;
    assign hz_st_tag[HZ_U_LSB     +: 4*32] = st_m_u;
    assign hz_st_tag[HZ_V_LSB     +: 4*32] = st_m_v;
    assign hz_st_tag[HZ_EXT_LSB   +: 4*48] = st_m_ext;
    assign hz_st_tag[HZ_PID_LSB   +: 14]   = st_m_pid;
    assign hz_st_tag[HZ_LOCAL_LSB +: 8]    = st_m_local;
    assign hz_st_tag[HZ_KEEP_LSB]          = st_m_keep;
    assign hz_st_tag[HZ_SLAST_LSB]         = 1'b0;    // 填充路不用（与前端输出同格式占位）
    assign hz_st_tag[HZ_PAD_LSB   +: 4]    = 4'(st_m_pad);

    // 两路轮流：上一拍谁进了 Hi-Z，这一拍就优先另一路；只有一路有效时直接放行。
    // 选中的 tag 先打进 HZ_IN 寄存器，包围盒的 min / max 从寄存器出发：选择逻辑
    // （依赖前端的 m_valid、缝合的 m_valid 与 last_stitch）不再拼进 20 位比较链，
    // 那是 4 路布局里 14 级、−9.0 ns 的一条路径（docs/board.md 3.9 节）。
    logic hz_sel_stitch, last_stitch;

    wire logic pick_stitch = st_m_valid && (!q_valid || !last_stitch);
    wire logic pick_quad   = q_valid && (!st_m_valid || last_stitch);
    wire logic hz_s_valid  = pick_stitch || pick_quad;

    assign hz_sel_stitch = pick_stitch;

    wire logic [HZ_TAG_W-1:0] hz_s_tag = hz_sel_stitch ? hz_st_tag : hz_q_tag;

    logic                hz_in_valid;        // HZ_IN 级：选择结果
    logic [HZ_TAG_W-1:0] hz_in_tag;
    wire logic           hz_in_ready = !hz_in_valid || hz_s_ready;
    wire logic           hz_in_fire  = hz_s_valid && hz_in_ready;

    always_ff @(posedge clk) begin
        if (rst || sc_top) begin
            hz_in_valid <= 1'b0;
        end else if (hz_in_fire) begin
            hz_in_valid <= 1'b1;
        end else if (hz_in_valid && hz_s_ready) begin
            hz_in_valid <= 1'b0;
        end
    end

    always_ff @(posedge clk) begin
        if (hz_in_fire) hz_in_tag <= hz_s_tag;
    end

    assign q_ready    = hz_in_ready && pick_quad;
    assign st_m_ready = hz_in_ready && pick_stitch;

    always_ff @(posedge clk) begin
        if (rst) begin
            last_stitch <= 1'b0;
        end else if (hz_in_fire) begin
            last_stitch <= hz_sel_stitch;
        end
    end

    function automatic logic signed [19:0] min4_20(input logic signed [19:0] a,
                                                     input logic signed [19:0] b,
                                                     input logic signed [19:0] c,
                                                     input logic signed [19:0] d);
        logic signed [19:0] lo, hi;
        lo = (b < a) ? b : a;
        hi = (d < c) ? d : c;
        return (hi < lo) ? hi : lo;
    endfunction

    function automatic logic signed [19:0] max4_20(input logic signed [19:0] a,
                                                     input logic signed [19:0] b,
                                                     input logic signed [19:0] c,
                                                     input logic signed [19:0] d);
        logic signed [19:0] lo, hi;
        lo = (b > a) ? b : a;
        hi = (d > c) ? d : c;
        return (hi > lo) ? hi : lo;
    endfunction

    function automatic logic signed [31:0] min4_32(input logic signed [31:0] a,
                                                     input logic signed [31:0] b,
                                                     input logic signed [31:0] c,
                                                     input logic signed [31:0] d);
        logic signed [31:0] lo, hi;
        lo = (b < a) ? b : a;
        hi = (d < c) ? d : c;
        return (hi < lo) ? hi : lo;
    endfunction

    // 包围盒从 HZ_IN 寄存器算：四角的 min / max（两层比较）、算术右移 4 位 = 金模型的
    // `// 16`（Q4 → 像素，负数向下取整）。
    wire logic signed [19:0] hz_x0 = $signed(hz_in_tag[HZ_X_LSB + 0*20 +: 20]);
    wire logic signed [19:0] hz_x1 = $signed(hz_in_tag[HZ_X_LSB + 1*20 +: 20]);
    wire logic signed [19:0] hz_x2 = $signed(hz_in_tag[HZ_X_LSB + 2*20 +: 20]);
    wire logic signed [19:0] hz_x3 = $signed(hz_in_tag[HZ_X_LSB + 3*20 +: 20]);
    wire logic signed [19:0] hz_y0 = $signed(hz_in_tag[HZ_Y_LSB + 0*20 +: 20]);
    wire logic signed [19:0] hz_y1 = $signed(hz_in_tag[HZ_Y_LSB + 1*20 +: 20]);
    wire logic signed [19:0] hz_y2 = $signed(hz_in_tag[HZ_Y_LSB + 2*20 +: 20]);
    wire logic signed [19:0] hz_y3 = $signed(hz_in_tag[HZ_Y_LSB + 3*20 +: 20]);

    wire logic signed [19:0] hz_xmin = min4_20(hz_x0, hz_x1, hz_x2, hz_x3) >>> 4;
    wire logic signed [19:0] hz_xmax = max4_20(hz_x0, hz_x1, hz_x2, hz_x3) >>> 4;
    wire logic signed [19:0] hz_ymin = min4_20(hz_y0, hz_y1, hz_y2, hz_y3) >>> 4;
    wire logic signed [19:0] hz_ymax = max4_20(hz_y0, hz_y1, hz_y2, hz_y3) >>> 4;

    wire logic signed [31:0] hz_d0 = $signed(hz_in_tag[HZ_D_LSB + 0*32 +: 32]);
    wire logic signed [31:0] hz_d1 = $signed(hz_in_tag[HZ_D_LSB + 1*32 +: 32]);
    wire logic signed [31:0] hz_d2 = $signed(hz_in_tag[HZ_D_LSB + 2*32 +: 32]);
    wire logic signed [31:0] hz_d3 = $signed(hz_in_tag[HZ_D_LSB + 3*32 +: 32]);
    wire logic [DW-1:0]      hz_dmin = DW'(min4_32(hz_d0, hz_d1, hz_d2, hz_d3));

    sru_hiz #(.W(W), .H(H), .DW(DW), .TW(HZ_TAG_W)) u_hiz (
        .clk         (clk),
        .rst         (rst),
        .cfg_en      (cfg_hiz_en),
        .start_clear (sc_hiz),
        .busy        (hz_busy),
        .upd_idle    (hz_upd_idle),
        .upd_valid   (upd_valid),
        .upd_x       (upd_x),
        .upd_y       (upd_y),
        .upd_depth   (upd_depth),
        .upd_first   (upd_first),
        .s_valid     (hz_in_valid),
        .s_ready     (hz_s_ready),
        .s_tag       (hz_in_tag),
        .s_xmin      (hz_xmin),
        .s_xmax      (hz_xmax),
        .s_ymin      (hz_ymin),
        .s_ymax      (hz_ymax),
        .s_dmin      (hz_dmin),
        .m_valid     (hz_m_valid),
        .m_ready     (hz_m_ready),
        .m_tag       (hz_m_tag),
        .m_cull      (hz_m_cull)
    );

    wire logic hz_keep = hz_m_tag[HZ_KEEP_LSB];
    // 被剔掉：只看 keep = 1 的四边形（keep = 0 的本来就不进光栅化）。
    wire logic hz_drop = hz_m_valid && hz_m_cull && cfg_hiz_en && hz_keep;
    // keep = 0 与被剔除的四边形不进分发流水线，Hi-Z 输出这一拍直接吃掉（与原来相同，
    // 统计 stat_hiz_culled 也还在这一拍数，所以计数不受流水线影响）。
    wire logic hz_skip = hz_m_valid && (!hz_keep || hz_drop);

    // ---------------------------------------------------------------- 分发流水线
    // Hi-Z 输出 → 分派原来是纯组合的：dm_* 的 min / max、外扩、夹取、lane_mask 一路算到
    // disp_mask，再和 lq_full 比较出 hz_m_ready；从 sw_hiz_en 到 Hi-Z 的 s_ready 是
    // 22 级、−12.9 ns（docs/board.md 3.9 节）。现在拆成三级寄存器：
    //
    //   级 0（dsp_*）：两项寄存片。ready 只由寄存器 dsp_v1 给出，lq_full 的组合结果
    //                  不再进入 hz_m_ready；Hi-Z 的输出最多在这里等两拍。
    //   级 1（dpx_*）：四角 Q4 坐标的 min / max（两层比较）→ >> 4 → 外扩 2 像素 →
    //                  夹到画面内，得到像素包围盒的四个边界。
    //   级 2（dmsk_*）：块坐标、块数、wide、lane_mask。掩码寄存好之后才与 lq_full
    //                  比较（dmsk_push），决定这一拍压不压。
    //
    // 级间是 valid/ready：级 2 压不进去时只按住自己，级 1 / 级 0 依次被按住；hz_m_ready
    // 只看级 0 的空位，反压链不回到 Hi-Z。三级的组合深度：dsp 没有运算；dpx 是四角
    // min / max 的两层 20 位比较 → >> 4 → 外扩（22 位加）→ 夹取（比较 + 选择）；
    // dmsk 是 10 位加减、比较与 lane_mask 的与或。原来这些全在一条链上（22 级，含与
    // lq_full 的比较）。吞吐不变（下游有空位时每拍一条，级 2 每拍都能压）。
    //
    // 每路 FIFO 的满判断仍然是「占用 == QDEPTH」：级 2 在掩码寄存好、真正压之前才比较
    // lq_full，压不进去就保持，不预占，所以不需要提前一格的预留计数。多出来的只是三拍
    // 延迟；FIFO 的写入与占用更新在同一拍，占用不会超过 QDEPTH。
    //
    // 像素包围盒（与原来逐位相同）：四角 Q4 坐标的最小 / 最大 >> 4，四边外扩 2 像素
    // （盖住光栅化的 ceil((minx-8)/16) / floor((maxx-8)/16)，宁大勿小），夹到画面内，
    // 再换成块坐标。缝合三角形 pad = 1 时光栅化左右各多扩 1 像素，仍然落在「>> 4 再
    // 外扩 2」里（推导见文件头），所以这里不需要看 pad。块范围不超过 4x4 时掩码 =
    // 范围内每个块的 lane 的并集；超过时取全部路。

    function automatic logic [9:0] clip_pix(input logic signed [21:0] v, input int hi);
        if (v < 22'sd0) begin
            return 10'd0;
        end else if (int'(v) > hi) begin
            return 10'(hi);
        end else begin
            return 10'(v);
        end
    endfunction

    // lane = (tx + S * ty) mod LANES；LANES 是 2 的幂，用低位掩码代替取模。
    function automatic logic [LANES-1:0] lane_mask(input logic [9:0] tx0,
                                                     input logic [9:0] tx1,
                                                     input logic [9:0] ty0,
                                                     input logic [9:0] ty1,
                                                     input logic       wide);
        logic [LANES-1:0] m;
        int bx, by, idx;
        m = '0;
        if (wide) begin
            m = '1;
        end else begin
            for (by = 0; by < 4; by++) begin
                for (bx = 0; bx < 4; bx++) begin
                    if (((int'(ty0) + by) <= int'(ty1)) &&
                        ((int'(tx0) + bx) <= int'(tx1))) begin
                        idx = (int'(tx0) + bx + S * (int'(ty0) + by)) & (LANES - 1);
                        m[idx] = 1'b1;
                    end
                end
            end
        end
        return m;
    endfunction

    // 级 0：两项寄存片
    logic                dsp_v0, dsp_v1;
    logic [HZ_TAG_W-1:0] dsp_tag0, dsp_tag1;

    // 级 1：包围盒
    logic                dpx_valid;
    logic [HZ_TAG_W-1:0] dpx_tag;
    logic [9:0]          dpx_px0, dpx_px1, dpx_py0, dpx_py1;

    // 级 2：掩码
    logic                dmsk_valid;
    logic [HZ_TAG_W-1:0] dmsk_tag;
    logic [LANES-1:0]    dmsk_mask;

    wire logic dmsk_push  = (dmsk_mask & lq_full) == {LANES{1'b0}};
    wire logic dmsk_ready = !dmsk_valid || dmsk_push;
    wire logic dpx_ready  = !dpx_valid || dmsk_ready;
    wire logic dmsk_fire  = dmsk_valid && dmsk_push;
    wire logic dsp_pop    = dsp_v0 && dpx_ready;
    wire logic dsp_push   = hz_m_valid && hz_keep && !hz_drop && !dsp_v1;

    // hz_m_ready 只看寄存器 dsp_v1 与 keep / cull，不依赖 lq_full。
    assign hz_m_ready = hz_skip || !dsp_v1;
    assign lq_push    = dmsk_fire ? dmsk_mask : {LANES{1'b0}};

    // 级 1 的组合：四角 min / max（两层比较）→ >> 4 → 外扩 2 像素 → 夹取。
    wire logic signed [19:0] dpx_x0 = $signed(dsp_tag0[HZ_X_LSB + 0*20 +: 20]);
    wire logic signed [19:0] dpx_x1 = $signed(dsp_tag0[HZ_X_LSB + 1*20 +: 20]);
    wire logic signed [19:0] dpx_x2 = $signed(dsp_tag0[HZ_X_LSB + 2*20 +: 20]);
    wire logic signed [19:0] dpx_x3 = $signed(dsp_tag0[HZ_X_LSB + 3*20 +: 20]);
    wire logic signed [19:0] dpx_y0 = $signed(dsp_tag0[HZ_Y_LSB + 0*20 +: 20]);
    wire logic signed [19:0] dpx_y1 = $signed(dsp_tag0[HZ_Y_LSB + 1*20 +: 20]);
    wire logic signed [19:0] dpx_y2 = $signed(dsp_tag0[HZ_Y_LSB + 2*20 +: 20]);
    wire logic signed [19:0] dpx_y3 = $signed(dsp_tag0[HZ_Y_LSB + 3*20 +: 20]);

    wire logic signed [19:0] dpx_xmin = min4_20(dpx_x0, dpx_x1, dpx_x2, dpx_x3) >>> 4;
    wire logic signed [19:0] dpx_xmax = max4_20(dpx_x0, dpx_x1, dpx_x2, dpx_x3) >>> 4;
    wire logic signed [19:0] dpx_ymin = min4_20(dpx_y0, dpx_y1, dpx_y2, dpx_y3) >>> 4;
    wire logic signed [19:0] dpx_ymax = max4_20(dpx_y0, dpx_y1, dpx_y2, dpx_y3) >>> 4;

    wire logic signed [21:0] dpx_ex0 = {{2{dpx_xmin[19]}}, dpx_xmin} - 22'sd2;
    wire logic signed [21:0] dpx_ex1 = {{2{dpx_xmax[19]}}, dpx_xmax} + 22'sd2;
    wire logic signed [21:0] dpx_ey0 = {{2{dpx_ymin[19]}}, dpx_ymin} - 22'sd2;
    wire logic signed [21:0] dpx_ey1 = {{2{dpx_ymax[19]}}, dpx_ymax} + 22'sd2;

    wire logic [9:0] dpx_c_px0 = clip_pix(dpx_ex0, W - 1);
    wire logic [9:0] dpx_c_px1 = clip_pix(dpx_ex1, W - 1);
    wire logic [9:0] dpx_c_py0 = clip_pix(dpx_ey0, H - 1);
    wire logic [9:0] dpx_c_py1 = clip_pix(dpx_ey1, H - 1);

    // 级 2 的组合：块坐标、块数、wide、lane_mask。
    wire logic [9:0] dmsk_tx0 = dpx_px0 >> TLOG;
    wire logic [9:0] dmsk_tx1 = dpx_px1 >> TLOG;
    wire logic [9:0] dmsk_ty0 = dpx_py0 >> TLOG;
    wire logic [9:0] dmsk_ty1 = dpx_py1 >> TLOG;

    wire logic [9:0] dmsk_nx = dmsk_tx1 - dmsk_tx0 + 10'd1;
    wire logic [9:0] dmsk_ny = dmsk_ty1 - dmsk_ty0 + 10'd1;
    wire logic      dmsk_wide = (dmsk_nx > 10'd4) || (dmsk_ny > 10'd4);

    wire logic [LANES-1:0] dmsk_c_mask = lane_mask(dmsk_tx0, dmsk_tx1,
                                                   dmsk_ty0, dmsk_ty1, dmsk_wide);

    always_ff @(posedge clk) begin
        if (rst || sc_top) begin
            dsp_v0 <= 1'b0;
            dsp_v1 <= 1'b0;
        end else begin
            case ({dsp_push, dsp_pop})
                2'b10: begin
                    if (!dsp_v0) begin
                        dsp_v0   <= 1'b1;
                        dsp_tag0 <= hz_m_tag;
                    end else begin
                        dsp_v1   <= 1'b1;
                        dsp_tag1 <= hz_m_tag;
                    end
                end
                2'b01: begin
                    dsp_v0   <= dsp_v1;
                    dsp_tag0 <= dsp_tag1;
                    dsp_v1   <= 1'b0;
                end
                2'b11: begin
                    // 头被下游收走；还有一项就把它挪到头，新的一条接在队尾。
                    if (!dsp_v1) begin
                        dsp_tag0 <= hz_m_tag;
                    end else begin
                        dsp_tag0 <= dsp_tag1;
                        dsp_tag1 <= hz_m_tag;
                    end
                end
                default: ;
            endcase
        end
    end

    always_ff @(posedge clk) begin
        if (rst || sc_top) begin
            dpx_valid <= 1'b0;
        end else if (dsp_pop) begin
            dpx_valid <= 1'b1;
        end else if (dpx_valid && dmsk_ready) begin
            dpx_valid <= 1'b0;
        end
    end

    always_ff @(posedge clk) begin
        if (dsp_pop) begin
            dpx_tag <= dsp_tag0;
            dpx_px0 <= dpx_c_px0;
            dpx_px1 <= dpx_c_px1;
            dpx_py0 <= dpx_c_py0;
            dpx_py1 <= dpx_c_py1;
        end
    end

    always_ff @(posedge clk) begin
        if (rst || sc_top) begin
            dmsk_valid <= 1'b0;
        end else if (dpx_valid && dmsk_ready) begin
            dmsk_valid <= 1'b1;
        end else if (dmsk_fire) begin
            dmsk_valid <= 1'b0;
        end
    end

    always_ff @(posedge clk) begin
        if (dpx_valid && dmsk_ready) begin
            dmsk_tag  <= dpx_tag;
            dmsk_mask <= dmsk_c_mask;
        end
    end

    // ---------------------------------------------------------------- 每路四边形 FIFO
    // 环形缓冲 + 一个输出寄存器（first word fall through）：输出数据是寄存器，
    // valid 来自占用计数（也是寄存器），不组合读存储器。QDEPTH 是 2 的幂，指针用
    // 低位截断回绕。

    logic [HZ_TAG_W-1:0]     lq_mem  [LANES][QDEPTH];
    logic [QAW-1:0]          lq_wr   [LANES];
    logic [QAW-1:0]          lq_rd   [LANES];
    logic [QCW-1:0]          lq_cnt  [LANES];

    always_comb begin
        for (int i = 0; i < LANES; i++) begin
            lq_valid[i] = (lq_cnt[i] != 0);
            lq_full[i]  = (lq_cnt[i] == QCW'(QDEPTH));
            // 本路的填充单元能收一条时才弹一条。
            lq_pop[i]   = lq_valid[i] && lane_s_ready[i];
        end
    end

    always_ff @(posedge clk) begin
        if (rst || sc_top) begin
            for (int i = 0; i < LANES; i++) begin
                lq_wr[i]  <= '0;
                lq_rd[i]  <= '0;
                lq_cnt[i] <= '0;
            end
        end else begin
            for (int i = 0; i < LANES; i++) begin
                if (lq_push[i]) begin
                    lq_mem[i][lq_wr[i]] <= dmsk_tag;
                    lq_wr[i]            <= lq_wr[i] + 1'b1;
                end
                if (lq_pop[i]) begin
                    lq_rd[i] <= lq_rd[i] + 1'b1;
                end
                case ({lq_push[i], lq_pop[i]})
                    2'b10: begin
                        lq_cnt[i] <= lq_cnt[i] + 1'b1;
                        if (lq_cnt[i] == 0) lq_dout[i] <= dmsk_tag;
                    end
                    2'b01: begin
                        lq_cnt[i] <= lq_cnt[i] - 1'b1;
                        if (lq_cnt[i] > 1) lq_dout[i] <= lq_mem[i][lq_rd[i] + 1'b1];
                    end
                    2'b11: begin
                        // 占用不变：弹掉老头，新的一条接在队尾。
                        if (lq_cnt[i] == 1) begin
                            lq_dout[i] <= dmsk_tag;
                        end else if (lq_cnt[i] > 1) begin
                            lq_dout[i] <= lq_mem[i][lq_rd[i] + 1'b1];
                        end
                    end
                    default: ;
                endcase
            end
        end
    end

    // ---------------------------------------------------------------- 每一路填充

    genvar gi;
    generate
        for (gi = 0; gi < LANES; gi++) begin : g_lane
            // 本路的 DDR 字基址：每路 2^(LAW-3) 个字（= 2^LAW 个像素），用移位。
            wire logic [25:0] lane_gbuf_base = cfg_gbuf_base
                                               + (26'(gi) << (LAW - 3));

            sru_fill_lane #(.W(W), .H(H), .LANES(LANES), .LANE(gi), .TLOG(TLOG)) u_lane (
                .clk         (clk),
                .rst         (rst),
                .lut_we      (lut_we),
                .lut_addr    (lut_addr),
                .lut_wdata   (lut_wdata),
                .rlut_we     (rlut_we),
                .rlut_addr   (rlut_addr),
                .rlut_wdata  (rlut_wdata),
                .cam_width   (cam_width),
                .cam_height  (cam_height),
                .cfg_color_en (cfg_color_en),
                .cfg_tex_base (cfg_tex_base),
                .cfg_dir_words(cfg_dir_words),
                .cfg_bnd_base (cfg_bnd_base),
                .cfg_gbuf_base(lane_gbuf_base),
                .rd_cmd_valid (lane_rd_cmd_valid[gi]),
                .rd_cmd_ready (lane_rd_cmd_ready[gi]),
                .rd_cmd_addr  (lane_rd_cmd_addr[gi*25 +: 25]),
                .rd_cmd_len   (lane_rd_cmd_len[gi*7 +: 7]),
                .rd_dat_valid (lane_rd_dat_valid[gi]),
                .rd_dat_ready (lane_rd_dat_ready[gi]),
                .rd_dat_data  (ar_dat_data),
                .rd_dat_last  (ar_dat_last),
                .st_color_loads(lane_color_loads[gi]),
                .st_color_wait (lane_color_wait[gi]),
                .s_valid     (lq_valid[gi]),
                .s_ready     (lane_s_ready[gi]),
                .s_keep      (lq_dout[gi][HZ_KEEP_LSB]),
                .s_pad       (lq_dout[gi][HZ_PAD_LSB +: 4]),
                .s_x         (lq_dout[gi][HZ_X_LSB   +: 4*20]),
                .s_y         (lq_dout[gi][HZ_Y_LSB   +: 4*20]),
                .s_d         (lq_dout[gi][HZ_D_LSB   +: 4*32]),
                .s_u         (lq_dout[gi][HZ_U_LSB   +: 4*32]),
                .s_v         (lq_dout[gi][HZ_V_LSB   +: 4*32]),
                .s_ext       (lq_dout[gi][HZ_EXT_LSB +: 4*48]),
                .s_pid       (lq_dout[gi][HZ_PID_LSB +: 14]),
                .s_local     (lq_dout[gi][HZ_LOCAL_LSB +: 8]),
                .s_slast     (lq_dout[gi][HZ_SLAST_LSB]),
                .start_clear (sc_lane[gi]),
                .start_dump  (1'b0),          // 多路读出用流式读口 sv_* / sm_*
                .busy        (lane_busy[gi]),
                .zbuf_busy   (lane_zbuf_busy[gi]),
                .stat_frags  (lane_frags[gi]),
                .st_tie_reads(lane_tie_reads[gi]),
                .gd_valid    (lane_gd_valid[gi]),
                .gd_ready    (lane_gd_ready[gi]),
                .gd_write    (lane_gd_write[gi]),
                .gd_addr     (lane_gd_addr[gi*26 +: 26]),
                .gd_wdata    (lane_gd_wdata[gi*512 +: 512]),
                .gd_be       (lane_gd_be[gi*64 +: 64]),
                .gd_rvalid   (lane_gd_rvalid[gi]),
                .gd_rdata    (gbuf_rdata),
                .acc_valid   (lane_acc_valid[gi]),
                .acc_first   (lane_acc_first[gi]),
                .acc_depth   (lane_acc_depth[gi]),
                .acc_x       (lane_acc_x[gi]),
                .acc_y       (lane_acc_y[gi]),
                .m_valid     (),
                .m_ready     (1'b1),
                .m_addr      (),
                .m_filled    (),
                .m_depth     (),
                .m_word      (),
                .m_last      (),
                .sv_valid    (lane_sv_valid[gi]),
                .sv_ready    (lane_sv_ready[gi]),
                .sv_addr     (lane_sv_addr[gi]),
                .sm_valid    (lane_sm_valid[gi]),
                .sm_ready    (lane_sm_ready[gi]),
                .sm_filled   (lane_sm_filled[gi]),
                .sm_depth    (lane_sm_depth[gi]),
                .sm_payload  (lane_sm_word[gi]),
                .sv_busy     ()
            );
        end
    endgenerate

    // 每一路的颜色级统计（装载次数 16 位、等待拍数 32 位）在顶层按路求和。
    always_comb begin
        st_color_loads = 32'd0;
        st_color_wait  = 32'd0;
        st_tie_reads   = 32'd0;
        for (int i = 0; i < LANES; i++) begin
            st_color_loads = st_color_loads + 32'(lane_color_loads[i]);
            st_color_wait  = st_color_wait + lane_color_wait[i];
            st_tie_reads   = st_tie_reads + lane_tie_reads[i];
        end
    end

    // ---------------------------------------------------------------- Hi-Z 更新合并
    // 每一路一个事件 FIFO（移位寄存器，头部就是输出）。轮询指针 rr 从上一轮选中的
    // 下一路开始找非空的 FIFO；sru_hiz 每拍收一条。满时丢掉（安全性见文件头）。

    assign upd_word  = uf_ent[upd_sel][0];
    assign upd_first = upd_word[UW-1];
    assign upd_depth = upd_word[10 + 10 +: DW];
    assign upd_y     = upd_word[10 +: 10];
    assign upd_x     = upd_word[0 +: 10];

    always_comb begin
        upd_valid = 1'b0;
        upd_sel   = rr;
        for (int k = 0; k < LANES; k++) begin
            int idx;
            idx = (int'(rr) + k) & (LANES - 1);
            if (!upd_valid && (uf_cnt[idx] != 0)) begin
                upd_valid = 1'b1;
                upd_sel   = 2'(idx);
            end
        end
    end

    always_comb begin
        for (int i = 0; i < LANES; i++) begin
            // Hi-Z 清空期间不送；start_clear 会把 FIFO 一起清掉。
            uf_pop[i] = upd_valid && (upd_sel == 2'(i)) && !hz_busy;
        end
    end

    logic [LANES-1:0]      uf_push_ok;
    logic [31:0]           upd_drop_cnt;

    always_comb begin
        for (int i = 0; i < LANES; i++) begin
            // 满但本拍在弹时可以收：移位后队尾空出一格。
            uf_push_ok[i] = (uf_cnt[i] != UCW'(UDEPTH)) || uf_pop[i];
        end
        upd_drop_cnt = 32'd0;
        for (int i = 0; i < LANES; i++) begin
            if (lane_acc_valid[i] && !uf_push_ok[i]) upd_drop_cnt = upd_drop_cnt + 32'd1;
        end
    end

    always_ff @(posedge clk) begin
        if (rst || sc_top) begin
            for (int i = 0; i < LANES; i++) uf_cnt[i] <= '0;
        end else begin
            for (int i = 0; i < LANES; i++) begin
                if (uf_pop[i]) begin
                    for (int k = 0; k < UDEPTH - 1; k++) uf_ent[i][k] <= uf_ent[i][k+1];
                end
                if (lane_acc_valid[i] && uf_push_ok[i]) begin
                    // 同拍弹出时新的一条接在移位后的队尾（占用不变）；否则接在队尾。
                    uf_ent[i][uf_pop[i] ? (uf_cnt[i] - 1'b1) : uf_cnt[i]] <=
                        {lane_acc_first[i], lane_acc_depth[i], lane_acc_y[i], lane_acc_x[i]};
                end
                case ({lane_acc_valid[i] && uf_push_ok[i], uf_pop[i]})
                    2'b10:   uf_cnt[i] <= uf_cnt[i] + 1'b1;
                    2'b01:   uf_cnt[i] <= uf_cnt[i] - 1'b1;
                    default: ;
                endcase
            end
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            rr <= 2'd0;
        end else if (upd_valid && !hz_busy) begin
            rr <= (upd_sel + 1'b1) & 2'(LANES - 1);
        end
    end

    // ---------------------------------------------------------------- 整帧读出
    // 两条各自递增的行扫描指针：
    //   发请求：按 (0,0) → (W-1,H-1) 每拍把当前像素的路内地址送进目标路的流式读口
    //           （目标路能收时）。全局地址 = py * W + px。
    //   收结果：同样按行扫描顺序，走到哪个像素就从哪一路取它最早未取的结果（每一路
    //           内部按请求顺序返回，所以正好是那个像素），压进输出 FIFO。
    // 每路的流式读口内部按 8 个像素一个字合并 DDR 读、允许多个字在途；这里不再有
    // 「一次一个请求」的限制，也不需要在途请求的 lane / addr 记录。

    localparam logic [1:0] DS_IDLE = 2'd0;
    localparam logic [1:0] DS_RUN  = 2'd1;
    localparam logic [1:0] DS_TAIL = 2'd2;

    // 输出记录格式（LSB 起）：word(64) depth(28) filled(1) addr(AW)
    localparam int OUT_ADDR_LSB   = 64 + DW + 1;
    localparam int OUT_FILLED_LSB = 64 + DW;
    localparam int OUT_DEPTH_LSB  = 64;

    logic [1:0]              dstate;
    logic [11:0]             dump_px, dump_py;
    logic [AW-1:0]           dump_gaddr;            // 下一个要发的像素（全局）
    logic [11:0]             out_px, out_py;
    logic [AW-1:0]           out_gaddr;             // 下一个要收的像素（全局）
    logic                    dump_done;             // 全部像素都已发出
    logic                    out_done;              // 全部像素都已收进输出 FIFO
    logic [1:0]              map_lane;              // 发请求那一侧的 (lane, addr)
    logic [LAW-1:0]          map_addr;
    logic [1:0]              omap_lane;             // 收结果那一侧的 lane
    logic                    dump_issue;
    logic                    out_push;
    logic                    target_ready;

    // 发请求地址：LANES > 1 时用 sru_lane_map 的路内地址（块内连续，块按 (ty, k) 排）；
    // LANES = 1 时 sru_fill_lane 的 z-buffer 用的是行扫描地址 py * cam_width + px，
    // 与 sru_lane_map 的地址（块优先排法）不同，所以这里直接算行扫描地址。
    // 收结果只需要 lane：再算一遍输出指针的 lane。
    generate
        if (LANES == 1) begin : g_dump_addr_single
            assign map_lane  = 2'd0;
            assign omap_lane = 2'd0;
            assign map_addr  = LAW'(24'(dump_py) * 24'(cam_width) + 24'(dump_px));
        end else begin : g_dump_addr_multi
            sru_lane_map #(.W(W), .H(H), .TLOG(TLOG), .LANES(LANES)) u_dump_map (
                .x    (dump_px[9:0]),
                .y    (dump_py[9:0]),
                .lane (map_lane),
                .addr (map_addr)
            );
            sru_lane_map #(.W(W), .H(H), .TLOG(TLOG), .LANES(LANES)) u_out_map (
                .x    (out_px[9:0]),
                .y    (out_py[9:0]),
                .lane (omap_lane),
                .addr ()
            );
        end
    endgenerate

    for (gi = 0; gi < LANES; gi++) begin : g_sv_sel
        assign lane_sv_valid[gi] = dump_issue && (map_lane == 2'(gi));
        assign lane_sv_addr[gi]  = map_addr;
    end

    always_comb begin
        target_ready = 1'b0;
        for (int i = 0; i < LANES; i++) begin
            if (map_lane == 2'(i)) target_ready = lane_sv_ready[i];
        end
    end

    localparam int OUTW_REC = OUT_ADDR_LSB + AW;     // 112（AW = 19）

    logic [OCW-1:0]          out_cnt;
    logic [OUTW_REC-1:0]     out_dout;
    logic                    out_valid;
    logic                    out_pop;

    assign out_valid = (out_cnt != 0);
    assign out_pop   = out_valid && m_ready;

    assign m_valid  = out_valid;
    assign m_addr   = out_dout[OUT_ADDR_LSB +: AW];
    assign m_filled = out_dout[OUT_FILLED_LSB];
    assign m_depth  = out_dout[OUT_DEPTH_LSB +: DW];
    assign m_word   = out_dout[0 +: 64];
    assign m_last   = (out_dout[OUT_ADDR_LSB +: AW] == AW'(NPIX - 1));

    // 发请求：DS_RUN、还没发完、目标路能收。输出 FIFO 满时不在这里停（停了会
    // 在字中间停下、让这个字被释放后重取）；每路的字缓冲自然限制在途像素数。
    assign dump_issue = (dstate == DS_RUN) && !dump_done && !out_done
                        && target_ready;

    // 收结果：只从「输出指针当前所在的那一路」取；该路 head 就是当前像素。
    // 输出 FIFO 有空位时才收（满时反压一路的 sm_ready，读数据留在字缓冲里）。
    always_comb begin
        for (int i = 0; i < LANES; i++) begin
            lane_sm_ready[i] = (dstate != DS_IDLE) && (omap_lane == 2'(i))
                               && (int'(out_cnt) < OUTDEPTH);
        end
        out_push = lane_sm_valid[omap_lane] && lane_sm_ready[omap_lane];
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            dstate     <= DS_IDLE;
            dump_px    <= 12'd0;
            dump_py    <= 12'd0;
            dump_gaddr <= '0;
            dump_done  <= 1'b0;
            out_px     <= 12'd0;
            out_py     <= 12'd0;
            out_gaddr  <= '0;
            out_done   <= 1'b0;
        end else begin
            if (dump_issue) begin
                dump_gaddr <= dump_gaddr + 1'b1;
                if (dump_px == 12'(W - 1)) begin
                    dump_px <= 12'd0;
                    if (dump_py == 12'(H - 1)) begin
                        dump_done <= 1'b1;
                    end else begin
                        dump_py <= dump_py + 1'b1;
                    end
                end else begin
                    dump_px <= dump_px + 1'b1;
                end
            end
            if (out_push) begin
                out_gaddr <= out_gaddr + 1'b1;
                if (out_px == 12'(W - 1)) begin
                    out_px <= 12'd0;
                    if (out_py == 12'(H - 1)) begin
                        out_done <= 1'b1;
                    end else begin
                        out_py <= out_py + 1'b1;
                    end
                end else begin
                    out_px <= out_px + 1'b1;
                end
            end
            case (dstate)
                DS_IDLE: begin
                    if (start_dump) begin
                        dstate     <= DS_RUN;
                        dump_px    <= 12'd0;
                        dump_py    <= 12'd0;
                        dump_gaddr <= '0;
                        dump_done  <= 1'b0;
                        out_px     <= 12'd0;
                        out_py     <= 12'd0;
                        out_gaddr  <= '0;
                        out_done   <= 1'b0;
                    end
                end
                DS_RUN: begin
                    if (dump_done) dstate <= DS_TAIL;
                end
                DS_TAIL: begin
                    if (out_done && (out_cnt == 0)) dstate <= DS_IDLE;
                end
                default: dstate <= DS_IDLE;
            endcase
        end
    end

    // 输出 FIFO：与每路四边形 FIFO 同一种环形缓冲 + 输出寄存器。
    logic [OUTW_REC-1:0]     out_mem  [OUTDEPTH];
    logic [OAW-1:0]          out_wr;
    logic [OAW-1:0]          out_rd;
    logic [OCW-1:0]          out_cnt_r;
    logic [OUTW_REC-1:0]     out_dout_r;
    logic [OUTW_REC-1:0]     out_rec;

    assign out_cnt  = out_cnt_r;
    assign out_dout = out_dout_r;

    // 这一拍从目标路收到的记录（地址用输出指针的全局地址）。
    assign out_rec = {out_gaddr, lane_sm_filled[omap_lane],
                      lane_sm_depth[omap_lane], lane_sm_word[omap_lane]};

    always_ff @(posedge clk) begin
        if (rst) begin
            out_wr    <= '0;
            out_rd    <= '0;
            out_cnt_r <= '0;
        end else begin
            if (out_push) begin
                out_mem[out_wr] <= out_rec;
                out_wr          <= out_wr + 1'b1;
            end
            if (out_pop) begin
                out_rd <= out_rd + 1'b1;
            end
            case ({out_push, out_pop})
                2'b10: begin
                    out_cnt_r <= out_cnt_r + 1'b1;
                    if (out_cnt_r == 0) out_dout_r <= out_rec;
                end
                2'b01: begin
                    out_cnt_r <= out_cnt_r - 1'b1;
                    if (out_cnt_r > 1) out_dout_r <= out_mem[out_rd + 1'b1];
                end
                2'b11: begin
                    if (out_cnt_r == 1) begin
                        out_dout_r <= out_rec;
                    end else if (out_cnt_r > 1) begin
                        out_dout_r <= out_mem[out_rd + 1'b1];
                    end
                end
                default: ;
            endcase
        end
    end

    // ---------------------------------------------------------------- 统计
    // 帧开始时（start_clear）归零。stat_quads 数 hiz 输入握手且 keep = 1 的普通四边形；
    // stat_seam_quads 数进到 Hi-Z 这一级的缝合三角形（keep = 0 的也算，金模型的
    // qseam 统计同样含它们）。

    always_ff @(posedge clk) begin
        if (rst || sc_top) begin
            stat_quads       <= 32'd0;
            stat_hiz_culled  <= 32'd0;
            stat_seam_quads  <= 32'd0;
            stat_upd_dropped <= 32'd0;
            for (int i = 0; i < LANES; i++) begin
                stat_lane_quads[i] <= 32'd0;
                stat_lane_frags[i] <= 32'd0;
            end
        end else begin
            if (q_valid && q_ready && q_keep) begin
                stat_quads <= stat_quads + 32'd1;
            end
            if (st_m_valid && st_m_ready) begin
                stat_seam_quads <= stat_seam_quads + 32'd1;
            end
            if (hz_drop) begin
                stat_hiz_culled <= stat_hiz_culled + 32'd1;
            end
            if (upd_drop_cnt != 0) begin
                stat_upd_dropped <= stat_upd_dropped + upd_drop_cnt;
            end
            for (int i = 0; i < LANES; i++) begin
                if (lq_push[i]) stat_lane_quads[i] <= stat_lane_quads[i] + 32'd1;
                stat_lane_frags[i] <= lane_frags[i];
            end
        end
    end

    // synthesis translate_off
    // 与 sru_gbuf_pipe 相同的两条检查：块表尺寸是编译期常数；keep = 1 的四边形的
    // 角点深度必须能装进 28 位，否则 Hi-Z 的 dmin 截短后比较不再保守。
    // 另外检查 LANES = 1 时读出地址与 sru_fill_lane 用的 py * cam_width + px 一致，
    // 以及分发流水线不会把一条四边形压进已经满的 FIFO。
    always_ff @(posedge clk) begin
        if (!rst && hz_in_valid && hz_s_ready) begin
            if ((int'(cam_width) != W) || (int'(cam_height) != H)) begin
                $display("GBUF_LANES_HIZ_SIZE cam=%0dx%0d table=%0dx%0d",
                         cam_width, cam_height, W, H);
                $fatal(1);
            end
            if (hz_in_tag[HZ_KEEP_LSB] &&
                ((hz_d0 < 0) || (hz_d0 >= (1 << 28)) ||
                 (hz_d1 < 0) || (hz_d1 >= (1 << 28)) ||
                 (hz_d2 < 0) || (hz_d2 >= (1 << 28)) ||
                 (hz_d3 < 0) || (hz_d3 >= (1 << 28)))) begin
                $display("GBUF_LANES_HIZ_DEPTH d=%0d,%0d,%0d,%0d",
                         hz_d0, hz_d1, hz_d2, hz_d3);
                $fatal(1);
            end
        end
        if (!rst && dmsk_fire && ((dmsk_mask & lq_full) != {LANES{1'b0}})) begin
            $display("GBUF_LANES_LQ_OVERFLOW mask=%b full=%b", dmsk_mask, lq_full);
            $fatal(1);
        end
        if (!rst && dump_issue && (int'(map_addr) >= NPIX)) begin
            $display("GBUF_LANES_DUMP_ADDR map=%0d npix=%0d", map_addr, NPIX);
            $fatal(1);
        end
    end
    // synthesis translate_on

    // ---------------------------------------------------------------- busy / idle

    logic lane_busy_any;
    logic q_pending;
    logic u_pending;

    always_comb begin
        lane_busy_any = 1'b0;
        q_pending     = 1'b0;
        u_pending     = 1'b0;
        for (int i = 0; i < LANES; i++) begin
            lane_busy_any = lane_busy_any || lane_busy[i];
            q_pending     = q_pending || (lq_cnt[i] != 0);
            u_pending     = u_pending || (uf_cnt[i] != 0);
        end
    end

    logic zbuf_busy_any;

    always_comb begin
        zbuf_busy_any = 1'b0;
        for (int i = 0; i < LANES; i++) zbuf_busy_any = zbuf_busy_any || lane_zbuf_busy[i];
    end

    assign zbuf_busy = zbuf_busy_any || hz_busy || (dstate != DS_IDLE);

    // 分发流水线里有数据也算忙（否则 idle 会在最后几条四边形还没压进 FIFO 时拉高）。
    wire logic dsp_busy = hz_in_valid | dsp_v0 | dsp_v1 | dpx_valid | dmsk_valid;

    // 缝合打开时还算上缝合单元的 busy，并要求 frame_flush 已收到、flush 已发出。
    wire logic stitch_wait = cfg_stitch_en && (!flush_recv || !flush_sent || st_busy);
    wire logic pipe_busy = front_busy | lane_busy_any
                         | q_pending | u_pending
                         | dsp_busy
                         | hz_m_valid | !hz_s_ready
                         | hz_busy | !hz_upd_idle | stitch_wait
                         | (dstate != DS_IDLE);

    logic [5:0] idle_cnt;

    always_ff @(posedge clk) begin
        if (rst) begin
            idle_cnt <= 6'd0;
            idle     <= 1'b0;
        end else if (pipe_busy) begin
            idle_cnt <= 6'd0;
            idle     <= 1'b0;
        end else begin
            if (idle_cnt != 6'd63) idle_cnt <= idle_cnt + 6'd1;
            idle <= (idle_cnt == 6'd63);
        end
    end

endmodule
`default_nettype wire
