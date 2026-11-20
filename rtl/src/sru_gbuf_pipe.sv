`default_nettype none
// G-buffer 通路顶层：把已有单元串成「根面片 → 整帧深度 + 64 位 G-buffer 字」。
// 不含缝合（缝合扇形的硬件结构待定）。与 `sru_depth_pipe` 的区别只有：多了顶点法线一路、
// 片段法线归一化、G-buffer 打包，z-buffer 的载荷接成 64 位字（深度相等时按字裁决），
// 以及第二组查找表写口（rsqrt 表）。
//
// 数据流：
//   sru_dice_front   每个根面片 16 个视图空间控制点 → 每个采样点（标识 + 局部原点 + 位置 + 两个切向量）
//   ── 分叉（采样点在这里一分为二，两路都 ready 时才握手）──
//   位置一路  sru_vertex_q16 → sru_project → 亚像素坐标 px_sub / py_sub + dvalid
//   法线一路  sru_normal_tan  两个切向量 → 顶点法线 Q1.14（3 x 16 位）
//   ── 汇合（两个同步 FIFO，各深 64，都非空时同时弹出一条）──
//   sru_quad_assemble  EXTW = 48（附加数据 = 顶点法线）→ 微四边形（keep / x / y / d / u / v / 四个角点法线）
//   sru_hiz            四边形级 Hi-Z 查询（7 拍），cfg_hiz_en = 1 且 m_cull = 1 的丢掉
//   sru_quad_raster    覆盖判定 → 每个被覆盖像素
//   sru_quad_interp    NCH = 6（深度、u、v、nx、ny、nz）
//   sru_normalize_q14  插值后的法线归一化
//   sru_gbuf_pack      u8 / v8 + 八面体编码 → (深度, 64 位字)
//   sru_zbuf           字地址 = py * cam_width + px，深度取插值深度的低 28 位，载荷 = 64 位字
//
// Hi-Z 只是省工：被剔掉的四边形不可能赢任何像素，开关它不改变画面。四边形的全部数据
// （四个角点的 x / y / d / u / v / 法线、pid、local、keep、slast，共 760 位）放进
// sru_hiz 的 TW 里带过 7 拍的查询延迟，没有另加旁路 FIFO。cfg_hiz_en = 0 时四边形
// 照样走这一级（延迟一样），只是不丢。块表由 z-buffer 的 acc_* 更新（s_user 里带
// 像素的 (x, y)），帧开始时与 z-buffer 一起清空；两者都清完才开始收面片。
// 角点深度与 z-buffer 里存的深度同为 Q16：角点深度是 32 位有符号，片段深度取插值
// 结果的低 28 位（keep = 1 的四边形角点深度都在 [0, 2^28) 内，仿真里有断言）。
//
// 分叉 / 汇合的握手（这是本模块唯一自己写的流水线部分）：
//   分叉：`f_ready = r1p_ready && r1t_ready`；每一路的输入 valid 再与另一路的 ready 相与
//   （`r1p_s_valid = f_valid && r1t_ready`、`r1t_s_valid = f_valid && r1p_ready`），
//   所以只有两路同时 ready 时采样点才离开 sru_dice_front，不会出现一路收下、另一路丢掉的
//   情况。valid 只依赖另一路的 ready，不依赖自己这一路的 ready。
//   汇合：两个 FIFO 的读出都非空才 `as_s_valid`；`sru_quad_assemble` 的 s_ready 同时是
//   两个 FIFO 的读使能，所以弹出的永远是两路上序号相同的那一条。仿真里用断言查两路的
//   采样点标签（TAG2，含 pid / 子片号 / 行列号）逐条相同。
//
// 位置一路比法线一路长（11 + 14 级对 19 级，另有两级寄存器片），所以汇合 FIFO 深度 64
//   足够吸收差值；反压时两路一起停（两个 FIFO 都不弹），不会丢数据。
//
// 时序对齐：`sru_quad_interp` 的固定延迟 LAT = 24，px / py 由一条同样长度的延迟线带着走
//   （两者用同一个使能 ip_s_ready，所以逐拍对齐）。插值之后每个像素还要过
//   sru_normalize_q14（17 级）和 sru_gbuf_pack（11 级），像素地址与像素号放进这两级的
//   tag 里带过去，不再另加延迟线。
//
// idle：各级 valid、sru_dice_front 的 busy（内部拆分控制器）、两个 FIFO 的非空、
// z-buffer 的 busy、覆盖单元的状态（它没有 valid 输出的空档，用它的 s_ready 为低表示在忙）
// 全部或起来取反，再用 6 位计数器确认连续 64 拍都为真。
//
// 同步高有效复位；没有上电初值；valid 不组合依赖同一通道的 ready；不用除法器。

module sru_gbuf_pipe
    import sru_pkg::*;
#(
    parameter int NPIX = 480000,
    parameter int AW   = 19,
    parameter int W    = 800,        // 画面宽（Hi-Z 块表尺寸，编译期常数）
    parameter int H    = 600         // 画面高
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
    input  wire logic               cfg_hiz_en,      // 一帧内保持不变：1 = Hi-Z 剔除生效
    // 帧控制（单拍脉冲）
    input  wire logic               start_clear,     // 清空 z-buffer 与 Hi-Z 块表
    input  wire logic               start_dump,      // 读出深度图与 G-buffer（调用方先等 idle）
    output logic                    zbuf_busy,       // z-buffer 或 Hi-Z 在忙（清空 / 读出 / 流水线未空）
    output logic                    idle,            // 整条通路里没有数据，且已连续保持 64 拍
    output logic [31:0]             stat_quads,      // 进到 Hi-Z 这一级的四边形数（keep = 1）
    output logic [31:0]             stat_hiz_culled, // 被 Hi-Z 剔掉的四边形数（cfg_hiz_en = 1 时）
    // 上游：每个根面片一条
    input  wire logic               s_valid,
    output logic                    s_ready,
    input  wire logic [13:0]        s_pid,
    input  wire logic [48*32-1:0]   s_p,
    // 读出流：每个像素一条
    output logic                    m_valid,
    input  wire logic               m_ready,
    output logic [AW-1:0]           m_addr,
    output logic                    m_filled,
    output logic [27:0]             m_depth,
    output logic [63:0]             m_word,
    output logic                    m_last,
    // 错误标志（粘滞）
    output logic                    err_overflow,    // sru_patch_split 的栈溢出
    output logic                    err_range        // sru_quad_assemble 的坐标越界
);

    // ---------------------------------------------------------------- 位宽与字段排法

    // 采样点标签（第 2 级起带在流上）：54 位，LSB 起
    //   ju(5) jv(5) kv(3) ku(3) iv(8) iu(8) sv(4) su(4) pid(14)
    localparam int T2_JU_LSB  = 0;
    localparam int T2_JV_LSB  = 5;
    localparam int T2_KV_LSB  = 10;
    localparam int T2_KU_LSB  = 13;
    localparam int T2_IV_LSB  = 16;
    localparam int T2_IU_LSB  = 24;
    localparam int T2_SV_LSB  = 32;
    localparam int T2_SU_LSB  = 36;
    localparam int T2_PID_LSB = 40;
    localparam int TAG2_W     = 54;

    // 第 3 级（sru_project）的标签：{tag2, d_q(40)}，深度随采样点一起走，组装时要用。
    localparam int DQW      = 40;
    localparam int TAG3_W   = TAG2_W + DQW;         // 94

    // 四边形标签（sru_quad_raster 原样带到插值单元）：
    //   属性 [0 +: 768]，通道 ch、角点 i 在 [(ch*4 + i)*32 +: 32]（0 深度、1 u、2 v、3 nx、4 ny、5 nz）；
    //   pid 在最高 14 位。
    localparam int AW32     = 32;
    localparam int NCH      = 6;
    localparam int ATTR_W   = NCH * 4 * AW32;       // 768
    localparam int TAG_RW   = ATTR_W + 14;          // 782

    localparam int DW       = 28;                   // z-buffer 深度位宽
    localparam int LAT      = 24;                   // sru_quad_interp 的固定延迟（R1..R6 + div 18）

    // sru_normalize_q14 的标签（82 位，LSB 起）：low16(16) depth(28) pid(14) px(12) py(12)
    localparam int NZ_LOW16_LSB = 0;
    localparam int NZ_DEPTH_LSB = 16;
    localparam int NZ_PID_LSB   = 44;
    localparam int NZ_PX_LSB    = 58;
    localparam int NZ_PY_LSB    = 70;
    localparam int NZ_TAG_W     = 82;

    // sru_gbuf_pack 的标签（38 位，LSB 起）：pid(14) px(12) py(12)
    localparam int PK_PID_LSB = 0;
    localparam int PK_PX_LSB  = 14;
    localparam int PK_PY_LSB  = 26;
    localparam int PK_TAG_W   = 38;

    // ---------------------------------------------------------------- 第 1 级：切分前端

    logic                    f_valid, f_ready;
    logic [13:0]             f_pid;
    logic [3:0]              f_su, f_sv;
    logic [7:0]              f_iu, f_iv;
    logic [2:0]              f_ku, f_kv;
    logic [4:0]              f_ju, f_jv;
    logic                    f_last;
    logic [3*48-1:0]         f_origin;              // 48 位有符号，{z, y, x}
    logic [3*48-1:0]         f_pos;                 // 48 位有符号，相对局部原点
    logic [3*52-1:0]         f_du, f_dv;            // 52 位有符号，{z, y, x}
    logic                    f_busy;

    sru_dice_front u_front (
        .clk          (clk),
        .rst          (rst),
        .lut_we       (lut_we),
        .lut_addr     (lut_addr),
        .lut_wdata    (lut_wdata),
        .cam_focal    (cam_focal),
        .cam_near16   (cam_near16_ctrl),
        .cam_width    (cam_width),
        .cam_height   (cam_height),
        .cfg_g_q4     (cfg_g_q4),
        .cfg_bspline  (cfg_bspline),
        .s_valid      (s_valid),
        .s_ready      (s_ready),
        .s_pid        (s_pid),
        .s_p         (s_p),
        .m_valid      (f_valid),
        .m_ready      (f_ready),
        .m_pid        (f_pid),
        .m_su         (f_su),
        .m_sv         (f_sv),
        .m_iu         (f_iu),
        .m_iv         (f_iv),
        .m_ku         (f_ku),
        .m_kv         (f_kv),
        .m_ju         (f_ju),
        .m_jv         (f_jv),
        .m_last       (f_last),
        .m_origin     (f_origin),
        .m_pos        (f_pos),
        .m_du         (f_du),
        .m_dv         (f_dv),
        .err_overflow (err_overflow),
        .busy         (f_busy)
    );

    wire logic [TAG2_W-1:0]  f_tag;
    assign f_tag[T2_JU_LSB  +: 5]  = f_ju;
    assign f_tag[T2_JV_LSB  +: 5]  = f_jv;
    assign f_tag[T2_KV_LSB  +: 3]  = f_kv;
    assign f_tag[T2_KU_LSB  +: 3]  = f_ku;
    assign f_tag[T2_IV_LSB  +: 8]  = f_iv;
    assign f_tag[T2_IU_LSB  +: 8]  = f_iu;
    assign f_tag[T2_SV_LSB  +: 4]  = f_sv;
    assign f_tag[T2_SU_LSB  +: 4]  = f_su;
    assign f_tag[T2_PID_LSB +: 14] = f_pid;

    // ---------------------------------------------------------------- 分叉：位置一路 / 法线一路
    // 两路都 ready 时才从 sru_dice_front 取一条；每一路的 valid 再与另一路的 ready 相与。

    localparam int R1P_W = TAG2_W + 2 * 3 * 48;     // 342：{tag, origin, pos}
    localparam int R1T_W = TAG2_W + 2 * 3 * 52;     // 366：{tag, du, dv}

    logic               r1p_valid, r1p_s_ready, r1p_m_ready;
    logic [R1P_W-1:0]   r1p_data;
    logic               r1t_valid, r1t_s_ready, r1t_m_ready;
    logic [R1T_W-1:0]   r1t_data;

    assign f_ready = r1p_s_ready && r1t_s_ready;

    sru_stream_reg #(.W(R1P_W)) u_reg1p (
        .clk     (clk),
        .rst     (rst),
        .s_valid (f_valid && r1t_s_ready),
        .s_ready (r1p_s_ready),
        .s_data  ({f_tag, f_origin, f_pos}),
        .m_valid (r1p_valid),
        .m_ready (r1p_m_ready),
        .m_data  (r1p_data)
    );

    sru_stream_reg #(.W(R1T_W)) u_reg1t (
        .clk     (clk),
        .rst     (rst),
        .s_valid (f_valid && r1p_s_ready),
        .s_ready (r1t_s_ready),
        .s_data  ({f_tag, f_du, f_dv}),
        .m_valid (r1t_valid),
        .m_ready (r1t_m_ready),
        .m_data  (r1t_data)
    );

    // ---------------------------------------------------------------- 位置一路：采样点截短

    wire logic [TAG2_W-1:0]  vx_tag    = r1p_data[R1P_W-1 -: TAG2_W];
    wire logic [3*48-1:0]    vx_origin = r1p_data[2*3*48-1 -: 3*48];
    wire logic [3*48-1:0]    vx_pos    = r1p_data[3*48-1:0];

    logic                    vx_valid, vx_ready;
    logic [TAG2_W-1:0]       vx_m_tag;
    logic signed [39:0]      vx_x_q, vx_y_q, vx_d_q;

    sru_vertex_q16 #(.TW(TAG2_W)) u_vertex (
        .clk         (clk),
        .rst         (rst),
        .cfg_bspline (cfg_bspline),
        .s_valid     (r1p_valid),
        .s_ready     (r1p_m_ready),
        .s_tag       (vx_tag),
        .s_ku        (vx_tag[T2_KU_LSB +: 3]),
        .s_kv        (vx_tag[T2_KV_LSB +: 3]),
        .s_origin    (vx_origin),
        .s_pos       (vx_pos),
        .m_valid     (vx_valid),
        .m_ready     (vx_ready),
        .m_tag       (vx_m_tag),
        .m_x_q       (vx_x_q),
        .m_y_q       (vx_y_q),
        .m_d_q       (vx_d_q)
    );

    // ---------------------------------------------------------------- 位置一路：寄存器片 → 投影

    localparam int R2_W = TAG2_W + 3 * DQW;         // 174
    logic               r2_valid, r2_ready;
    logic [R2_W-1:0]    r2_data;

    sru_stream_reg #(.W(R2_W)) u_reg2 (
        .clk     (clk),
        .rst     (rst),
        .s_valid (vx_valid),
        .s_ready (vx_ready),
        .s_data  ({vx_m_tag, vx_x_q, vx_y_q, vx_d_q}),
        .m_valid (r2_valid),
        .m_ready (r2_ready),
        .m_data  (r2_data)
    );

    wire logic [TAG2_W-1:0]  pj_s_tag2 = r2_data[R2_W-1 -: TAG2_W];
    wire logic signed [39:0] pj_s_x    = r2_data[2*DQW +: DQW];
    wire logic signed [39:0] pj_s_y    = r2_data[DQW +: DQW];
    wire logic signed [39:0] pj_s_d    = r2_data[DQW-1:0];

    logic                    pj_valid;
    logic                    pj_m_ready_w;
    logic [TAG3_W-1:0]       pj_tag;
    logic signed [63:0]      pj_px_sub, pj_py_sub;
    logic                    pj_dvalid;

    sru_project #(.TW(TAG3_W)) u_project (
        .clk        (clk),
        .rst        (rst),
        .lut_we     (lut_we),
        .lut_addr   (lut_addr),
        .lut_wdata  (lut_wdata),
        .cam_focal  (cam_focal),
        .cam_near16 (cam_near16),
        .cam_width  (cam_width),
        .cam_height (cam_height),
        .s_valid    (r2_valid),
        .s_ready    (r2_ready),
        .s_tag      ({pj_s_tag2, pj_s_d}),
        .s_x        ({{24{pj_s_x[39]}}, pj_s_x}),   // 符号扩展到 64 位
        .s_y        ({{24{pj_s_y[39]}}, pj_s_y}),
        .s_d        ({{24{pj_s_d[39]}}, pj_s_d}),
        .m_valid    (pj_valid),
        .m_ready    (pj_m_ready_w),
        .m_tag      (pj_tag),
        .m_px_sub   (pj_px_sub),
        .m_py_sub   (pj_py_sub),
        .m_valid_px (),
        .m_dvalid   (pj_dvalid)
    );

    localparam int R3_W = TAG3_W + 2 * 64 + 1;      // 223
    logic               r3_valid, r3_ready;
    logic [R3_W-1:0]    r3_data;

    sru_stream_reg #(.W(R3_W)) u_reg3 (
        .clk     (clk),
        .rst     (rst),
        .s_valid (pj_valid),
        .s_ready (pj_m_ready_w),
        .s_data  ({pj_tag, pj_px_sub, pj_py_sub, pj_dvalid}),
        .m_valid (r3_valid),
        .m_ready (r3_ready),
        .m_data  (r3_data)
    );

    // ---------------------------------------------------------------- 位置一路：汇合 FIFO
    // 同步 FIFO，深度 64（寄存器组，组合读）。写口在 push 时写、读口只在 pop 时前进。

    localparam int FAW    = R3_W;                   // 223
    localparam int FDEPTH = 64;                     // 2 的幂
    localparam int FPW    = 6;                      // 指针位宽（log2(FDEPTH)）

    logic [FAW-1:0]    fa_mem [0:FDEPTH-1];
    logic [FPW-1:0]    fa_wp, fa_rp;
    logic [FPW:0]      fa_cnt;
    logic              fa_s_valid;
    logic [FAW-1:0]    fa_s_data;
    logic              fa_s_ready;
    logic              fa_m_valid;
    logic              fa_m_ready;
    logic [FAW-1:0]    fa_m_data;

    assign fa_s_ready = (fa_cnt != (FPW+1)'(FDEPTH));
    assign fa_m_valid = (fa_cnt != '0);
    assign fa_m_data  = fa_mem[fa_rp];

    wire logic fa_push = fa_s_valid && fa_s_ready;
    wire logic fa_pop  = fa_m_valid && fa_m_ready;

    assign fa_s_valid = r3_valid;
    assign fa_s_data  = r3_data;
    assign r3_ready   = fa_s_ready;

    always_ff @(posedge clk) begin
        if (rst) begin
            fa_wp  <= '0;
            fa_rp  <= '0;
            fa_cnt <= '0;
        end else begin
            if (fa_push) begin
                fa_mem[fa_wp] <= fa_s_data;
                fa_wp <= fa_wp + FPW'(1);
            end
            if (fa_pop) begin
                fa_rp <= fa_rp + FPW'(1);
            end
            fa_cnt <= fa_cnt + (fa_push ? (FPW+1)'(1) : '0)
                             - (fa_pop  ? (FPW+1)'(1) : '0);
        end
    end

    // ---------------------------------------------------------------- 法线一路：顶点法线

    wire logic [TAG2_W-1:0]  nt_tag_in = r1t_data[R1T_W-1 -: TAG2_W];
    wire logic [3*52-1:0]    nt_du     = r1t_data[2*3*52-1 -: 3*52];
    wire logic [3*52-1:0]    nt_dv     = r1t_data[3*52-1:0];

    logic                    nt_valid, nt_ready;
    logic [TAG2_W-1:0]       nt_tag;
    logic [3*16-1:0]         nt_n;

    sru_normal_tan #(.TW(TAG2_W), .W(52)) u_normal (
        .clk       (clk),
        .rst       (rst),
        .lut_we    (rlut_we),
        .lut_addr  (rlut_addr),
        .lut_wdata (rlut_wdata),
        .s_valid   (r1t_valid),
        .s_ready   (r1t_m_ready),
        .s_tag     (nt_tag_in),
        .s_du      (nt_du),
        .s_dv      (nt_dv),
        .m_valid   (nt_valid),
        .m_ready   (nt_ready),
        .m_tag     (nt_tag),
        .m_n       (nt_n)
    );

    // ---------------------------------------------------------------- 法线一路：汇合 FIFO

    localparam int FBW = TAG2_W + 3*16;             // 102

    logic [FBW-1:0]    fb_mem [0:FDEPTH-1];
    logic [FPW-1:0]    fb_wp, fb_rp;
    logic [FPW:0]      fb_cnt;
    logic              fb_s_valid;
    logic [FBW-1:0]    fb_s_data;
    logic              fb_s_ready;
    logic              fb_m_valid;
    logic              fb_m_ready;
    logic [FBW-1:0]    fb_m_data;

    assign fb_s_ready = (fb_cnt != (FPW+1)'(FDEPTH));
    assign fb_m_valid = (fb_cnt != '0);
    assign fb_m_data  = fb_mem[fb_rp];

    wire logic fb_push = fb_s_valid && fb_s_ready;
    wire logic fb_pop  = fb_m_valid && fb_m_ready;

    assign fb_s_valid = nt_valid;
    assign fb_s_data  = {nt_tag, nt_n};
    assign nt_ready   = fb_s_ready;

    always_ff @(posedge clk) begin
        if (rst) begin
            fb_wp  <= '0;
            fb_rp  <= '0;
            fb_cnt <= '0;
        end else begin
            if (fb_push) begin
                fb_mem[fb_wp] <= fb_s_data;
                fb_wp <= fb_wp + FPW'(1);
            end
            if (fb_pop) begin
                fb_rp <= fb_rp + FPW'(1);
            end
            fb_cnt <= fb_cnt + (fb_push ? (FPW+1)'(1) : '0)
                             - (fb_pop  ? (FPW+1)'(1) : '0);
        end
    end

    // ---------------------------------------------------------------- 汇合：微四边形组装

    wire logic [TAG3_W-1:0]  ja_r3 = fa_m_data[R3_W-1 -: TAG3_W];
    wire logic [TAG2_W-1:0]  ja_t2 = ja_r3[DQW +: TAG2_W];
    wire logic signed [63:0] ja_py = fa_m_data[1 +: 64];        // 记录排法 {tag3, px, py, dvalid}
    wire logic signed [63:0] ja_px = fa_m_data[1 + 64 +: 64];
    wire logic              ja_dv = fa_m_data[0];

    wire logic [TAG2_W-1:0]  jb_t2 = fb_m_data[FBW-1 -: TAG2_W];
    wire logic [3*16-1:0]    jb_n  = fb_m_data[3*16-1:0];

    // 两个 FIFO 都非空才交给组装单元；它的 s_ready 同时是两个 FIFO 的读使能。
    logic                    as_s_ready;
    logic                    as_valid;
    logic                    as_m_ready;
    logic [13:0]             as_pid;
    logic [7:0]              as_local;
    logic                    as_keep;
    logic [4*20-1:0]         as_x, as_y;
    logic [4*32-1:0]         as_d, as_u, as_v;
    logic [4*48-1:0]         as_ext;
    logic                    as_slast;

    wire logic join_valid = fa_m_valid && fb_m_valid;
    wire logic join_ready = as_s_ready;

    assign fa_m_ready = join_valid && join_ready;
    assign fb_m_ready = fa_m_ready;

    sru_quad_assemble #(.TW(14), .XW(20), .EXTW(48)) u_assemble (
        .clk       (clk),
        .rst       (rst),
        .s_valid   (join_valid),
        .s_ready   (as_s_ready),
        .s_tag     (ja_t2[T2_PID_LSB +: 14]),
        .s_ku      (ja_t2[T2_KU_LSB +: 3]),
        .s_kv      (ja_t2[T2_KV_LSB +: 3]),
        .s_su      (ja_t2[T2_SU_LSB +: 4]),
        .s_sv      (ja_t2[T2_SV_LSB +: 4]),
        .s_iu      (ja_t2[T2_IU_LSB +: 8]),
        .s_iv      (ja_t2[T2_IV_LSB +: 8]),
        .s_ju      (ja_t2[T2_JU_LSB +: 5]),
        .s_jv      (ja_t2[T2_JV_LSB +: 5]),
        .s_px_sub  (ja_px),
        .s_py_sub  (ja_py),
        .s_d_q     ($signed(ja_r3[DQW-1:0])),
        .s_dvalid  (ja_dv),
        .s_ext     (jb_n),
        .m_valid   (as_valid),
        .m_ready   (as_m_ready),
        .m_tag     (as_pid),
        .m_local   (as_local),
        .m_keep    (as_keep),
        .m_x       (as_x),
        .m_y       (as_y),
        .m_d       (as_d),
        .m_u       (as_u),
        .m_v       (as_v),
        .m_ext     (as_ext),
        .m_slast   (as_slast),
        .err_range (err_range)
    );

    // synthesis translate_off
    // 汇合时两路的采样点标签必须逐条相同（ju / jv / ku / kv / iu / iv / su / sv / pid）。
    always_ff @(posedge clk) begin
        if (!rst && join_valid && as_s_ready && (ja_t2 !== jb_t2)) begin
            $display("GBUF_PIPE_JOIN tag a=%h b=%h", ja_t2, jb_t2);
            $fatal(1);
        end
    end
    // synthesis translate_on

    // ---------------------------------------------------------------- 第 4.5 级：四边形级 Hi-Z
    // 四边形全部字段压进 sru_hiz 的 tag（TW = 760），随查询流水线一起走 7 拍。
    // 角点坐标是 20 位有符号 Q4；包围盒按算术右移 4 位换成像素坐标（与金模型的
    // `// 16` 相同，负数也是向下取整）。dmin 取四个角点深度的最小值，再按 z-buffer
    // 的 28 位截短（keep = 1 时角点深度都在 [0, 2^28)，见下面的断言）。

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
    localparam int HZ_TAG_W     = HZ_SLAST_LSB + 1;     // 760

    wire logic [HZ_TAG_W-1:0] hz_s_tag;
    assign hz_s_tag[HZ_X_LSB     +: 4*20] = as_x;
    assign hz_s_tag[HZ_Y_LSB     +: 4*20] = as_y;
    assign hz_s_tag[HZ_D_LSB     +: 4*32] = as_d;
    assign hz_s_tag[HZ_U_LSB     +: 4*32] = as_u;
    assign hz_s_tag[HZ_V_LSB     +: 4*32] = as_v;
    assign hz_s_tag[HZ_EXT_LSB   +: 4*48] = as_ext;
    assign hz_s_tag[HZ_PID_LSB   +: 14]   = as_pid;
    assign hz_s_tag[HZ_LOCAL_LSB +: 8]    = as_local;
    assign hz_s_tag[HZ_KEEP_LSB]          = as_keep;
    assign hz_s_tag[HZ_SLAST_LSB]         = as_slast;

    function automatic logic signed [19:0] min4_20(input logic signed [19:0] a,
                                                     input logic signed [19:0] b,
                                                     input logic signed [19:0] c,
                                                     input logic signed [19:0] d);
        logic signed [19:0] m;
        m = a;
        if (b < m) m = b;
        if (c < m) m = c;
        if (d < m) m = d;
        return m;
    endfunction

    function automatic logic signed [19:0] max4_20(input logic signed [19:0] a,
                                                     input logic signed [19:0] b,
                                                     input logic signed [19:0] c,
                                                     input logic signed [19:0] d);
        logic signed [19:0] m;
        m = a;
        if (b > m) m = b;
        if (c > m) m = c;
        if (d > m) m = d;
        return m;
    endfunction

    function automatic logic signed [31:0] min4_32(input logic signed [31:0] a,
                                                     input logic signed [31:0] b,
                                                     input logic signed [31:0] c,
                                                     input logic signed [31:0] d);
        logic signed [31:0] m;
        m = a;
        if (b < m) m = b;
        if (c < m) m = c;
        if (d < m) m = d;
        return m;
    endfunction

    wire logic signed [19:0] hz_x0 = $signed(as_x[0*20 +: 20]);
    wire logic signed [19:0] hz_x1 = $signed(as_x[1*20 +: 20]);
    wire logic signed [19:0] hz_x2 = $signed(as_x[2*20 +: 20]);
    wire logic signed [19:0] hz_x3 = $signed(as_x[3*20 +: 20]);
    wire logic signed [19:0] hz_y0 = $signed(as_y[0*20 +: 20]);
    wire logic signed [19:0] hz_y1 = $signed(as_y[1*20 +: 20]);
    wire logic signed [19:0] hz_y2 = $signed(as_y[2*20 +: 20]);
    wire logic signed [19:0] hz_y3 = $signed(as_y[3*20 +: 20]);

    // 算术右移 4 位 = 金模型的 `// 16`（Q4 → 像素）
    wire logic signed [19:0] hz_xmin = min4_20(hz_x0, hz_x1, hz_x2, hz_x3) >>> 4;
    wire logic signed [19:0] hz_xmax = max4_20(hz_x0, hz_x1, hz_x2, hz_x3) >>> 4;
    wire logic signed [19:0] hz_ymin = min4_20(hz_y0, hz_y1, hz_y2, hz_y3) >>> 4;
    wire logic signed [19:0] hz_ymax = max4_20(hz_y0, hz_y1, hz_y2, hz_y3) >>> 4;

    wire logic signed [31:0] hz_d0 = $signed(as_d[0*32 +: 32]);
    wire logic signed [31:0] hz_d1 = $signed(as_d[1*32 +: 32]);
    wire logic signed [31:0] hz_d2 = $signed(as_d[2*32 +: 32]);
    wire logic signed [31:0] hz_d3 = $signed(as_d[3*32 +: 32]);
    wire logic [DW-1:0]      hz_dmin = DW'(min4_32(hz_d0, hz_d1, hz_d2, hz_d3));

    logic                    hz_s_ready;
    logic                    hz_m_valid;
    logic                    hz_m_ready;
    logic                    hz_m_cull;
    logic [HZ_TAG_W-1:0]     hz_m_tag;
    logic                    hz_busy;
    logic                    hz_upd_idle;          // 没用到：zbuf 的 busy 已覆盖在途写入

    // z-buffer 的写入被接受事件（acc_*），在本文件后面接到 u_zbuf。
    logic             zb_acc_valid;
    logic             zb_acc_first;
    logic [DW-1:0]    zb_acc_depth;
    logic [19:0]      zb_acc_user;

    sru_hiz #(.W(W), .H(H), .DW(DW), .TW(HZ_TAG_W)) u_hiz (
        .clk         (clk),
        .rst         (rst),
        .start_clear (start_clear),
        .busy        (hz_busy),
        .upd_idle    (hz_upd_idle),
        .upd_valid   (zb_acc_valid),
        .upd_x       (zb_acc_user[9:0]),
        .upd_y       (zb_acc_user[19:10]),
        .upd_depth   (zb_acc_depth),
        .upd_first   (zb_acc_first),
        .s_valid     (as_valid),
        .s_ready     (hz_s_ready),
        .s_tag       (hz_s_tag),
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

    // 组装单元的 ready 就是 Hi-Z 的 ready。
    assign as_m_ready = hz_s_ready;

    // 丢掉的四边形直接吃掉 hiz 的输出；其余照原样交给光栅化单元。
    logic rt_s_ready;                 // 光栅化单元的 s_ready
    logic rt_s_valid;                 // 光栅化单元的 s_valid（剔除后的四边形不送）
    assign hz_m_ready = hz_drop || rt_s_ready;

    // ---------------------------------------------------------------- 统计
    // 帧开始时（start_clear）归零。stat_quads 数 hiz 输入握手且 keep = 1 的四边形。
    always_ff @(posedge clk) begin
        if (rst || start_clear) begin
            stat_quads      <= 32'd0;
            stat_hiz_culled <= 32'd0;
        end else begin
            if (as_valid && hz_s_ready && as_keep) begin
                stat_quads <= stat_quads + 32'd1;
            end
            if (hz_drop) begin
                stat_hiz_culled <= stat_hiz_culled + 32'd1;
            end
        end
    end

    // synthesis translate_off
    // keep = 1 的四边形四个角点深度必须都能装进 28 位无符号（z-buffer 的深度位宽），
    // 否则 Hi-Z 的 dmin 截短后与片段深度不是同一个量，比较就不再保守。
    // 另外块表尺寸是编译期常数：相机尺寸必须与 W / H 一致（不一致时表覆盖的画面不同）。
    always_ff @(posedge clk) begin
        if (!rst && as_valid && hz_s_ready) begin
            if ((int'(cam_width) != W) || (int'(cam_height) != H)) begin
                $display("GBUF_PIPE_HIZ_SIZE cam=%0dx%0d table=%0dx%0d",
                         cam_width, cam_height, W, H);
                $fatal(1);
            end
            if (as_keep && ((hz_d0 < 0) || (hz_d0 >= (1 << 28)) ||
                            (hz_d1 < 0) || (hz_d1 >= (1 << 28)) ||
                            (hz_d2 < 0) || (hz_d2 >= (1 << 28)) ||
                            (hz_d3 < 0) || (hz_d3 >= (1 << 28)))) begin
                $display("GBUF_PIPE_HIZ_DEPTH d=%0d,%0d,%0d,%0d",
                         hz_d0, hz_d1, hz_d2, hz_d3);
                $fatal(1);
            end
        end
    end
    // synthesis translate_on

    // ---------------------------------------------------------------- 第 5 级：覆盖判定

    wire logic [4*20-1:0] qd_x   = hz_m_tag[HZ_X_LSB   +: 4*20];
    wire logic [4*20-1:0] qd_y   = hz_m_tag[HZ_Y_LSB   +: 4*20];
    wire logic [4*32-1:0] qd_d   = hz_m_tag[HZ_D_LSB   +: 4*32];
    wire logic [4*32-1:0] qd_u   = hz_m_tag[HZ_U_LSB   +: 4*32];
    wire logic [4*32-1:0] qd_v   = hz_m_tag[HZ_V_LSB   +: 4*32];
    wire logic [4*48-1:0] qd_ext = hz_m_tag[HZ_EXT_LSB +: 4*48];
    wire logic [13:0]     qd_pid = hz_m_tag[HZ_PID_LSB +: 14];

    logic [TAG_RW-1:0]       quad_tag;

    genvar gk;
    generate
        for (gk = 0; gk < 4; gk++) begin : g_quad_tag
            assign quad_tag[(0*4 + gk)*AW32 +: AW32] = qd_d[gk*AW32 +: AW32];
            assign quad_tag[(1*4 + gk)*AW32 +: AW32] = qd_u[gk*AW32 +: AW32];
            assign quad_tag[(2*4 + gk)*AW32 +: AW32] = qd_v[gk*AW32 +: AW32];
            // 法线的三个分量是 16 位有符号 Q1.14，符号扩展到 32 位
            assign quad_tag[(3*4 + gk)*AW32 +: AW32] = {{16{qd_ext[gk*48 + 15]}},
                                                         qd_ext[gk*48 + 0 +: 16]};
            assign quad_tag[(4*4 + gk)*AW32 +: AW32] = {{16{qd_ext[gk*48 + 31]}},
                                                         qd_ext[gk*48 + 16 +: 16]};
            assign quad_tag[(5*4 + gk)*AW32 +: AW32] = {{16{qd_ext[gk*48 + 47]}},
                                                         qd_ext[gk*48 + 32 +: 16]};
        end
    endgenerate
    assign quad_tag[ATTR_W +: 14] = qd_pid;

    logic                    rt_valid, rt_ready;
    logic [TAG_RW-1:0]       rt_tag;
    logic [11:0]             rt_px, rt_py;
    logic                    rt_t1;
    logic signed [1:0]       rt_s1, rt_s2;
    logic signed [43:0]      rt_e01, rt_e12, rt_e23, rt_e30, rt_ed;

    assign rt_s_valid = hz_m_valid && !hz_drop;

    sru_quad_raster #(.TW(TAG_RW), .XW(20), .EW(44)) u_raster (
        .clk        (clk),
        .rst        (rst),
        .cam_width  (cam_width),
        .cam_height (cam_height),
        .s_valid    (rt_s_valid),
        .s_ready    (rt_s_ready),
        .s_tag      (quad_tag),
        .s_keep     (hz_m_tag[HZ_KEEP_LSB]),
        .s_pad      (4'd0),
        .s_x        (qd_x),
        .s_y        (qd_y),
        .m_valid    (rt_valid),
        .m_ready    (rt_ready),
        .m_tag      (rt_tag),
        .m_px       (rt_px),
        .m_py       (rt_py),
        .m_t1       (rt_t1),
        .m_s1       (rt_s1),
        .m_s2       (rt_s2),
        .m_e01      (rt_e01),
        .m_e12      (rt_e12),
        .m_e23      (rt_e23),
        .m_e30      (rt_e30),
        .m_ed       (rt_ed),
        .m_qlast    ()
    );

    // ---------------------------------------------------------------- 第 6 级：属性插值

    logic                    ip_s_ready;
    logic                    ip_valid, ip_ready;
    logic [NCH*AW32-1:0]     ip_val;
    logic [TAG_RW-1:0]       ip_tag;

    assign rt_ready = ip_s_ready;

    sru_quad_interp #(.TW(TAG_RW), .EW(44), .NCH(NCH), .AW(AW32)) u_interp (
        .clk     (clk),
        .rst     (rst),
        .s_valid (rt_valid),
        .s_ready (ip_s_ready),
        .s_tag   (rt_tag),
        .s_t1    (rt_t1),
        .s_s1    (rt_s1),
        .s_s2    (rt_s2),
        .s_e01   (rt_e01),
        .s_e12   (rt_e12),
        .s_e23   (rt_e23),
        .s_e30   (rt_e30),
        .s_ed    (rt_ed),
        .s_attr  (rt_tag[ATTR_W-1:0]),
        .m_valid (ip_valid),
        .m_ready (ip_ready),
        .m_tag   (ip_tag),
        .m_val   (ip_val)
    );

    // px / py 延迟线：与插值流水线同一个使能（插值单元的 s_ready），第 LAT 级与 m_valid 同拍。
    logic                    dly_valid [LAT];
    logic [11:0]             dly_px    [LAT];
    logic [11:0]             dly_py    [LAT];

    always_ff @(posedge clk) begin
        if (rst) begin
            for (int i = 0; i < LAT; i++) begin
                dly_valid[i] <= 1'b0;
                dly_px[i]    <= 12'd0;
                dly_py[i]    <= 12'd0;
            end
        end else if (ip_s_ready) begin
            dly_valid[0] <= rt_valid;
            dly_px[0]    <= rt_px;
            dly_py[0]    <= rt_py;
            for (int i = 1; i < LAT; i++) begin
                dly_valid[i] <= dly_valid[i-1];
                dly_px[i]    <= dly_px[i-1];
                dly_py[i]    <= dly_py[i-1];
            end
        end
    end

    // synthesis translate_off
    // 延迟线与插值输出必须逐拍对齐（LAT 不对或使能接错时立刻报出来）。
    always_ff @(posedge clk) begin
        if (!rst && (ip_valid !== dly_valid[LAT-1])) begin
            $display("GBUF_PIPE_ALIGN valid=%b dly=%b", ip_valid, dly_valid[LAT-1]);
            $fatal(1);
        end
    end
    // synthesis translate_on

    // ---------------------------------------------------------------- 片段后处理：u8 / v8
    // 金模型 `fill._pack_frame`：u8 = clip((u * 256 + 2^15) >> 16, 0, 255)，v8 同理。
    // u、v 是插值结果（32 位有符号），乘积与舍入项用 41 位有符号算，右移是算术右移。

    function automatic logic [7:0] clip8(input logic signed [40:0] v);
        if (v < 41'sd0) begin
            return 8'd0;
        end else if (v > 41'sd255) begin
            return 8'd255;
        end else begin
            return 8'(v);
        end
    endfunction

    wire logic signed [31:0] ip_u = $signed(ip_val[1*AW32 +: AW32]);
    wire logic signed [31:0] ip_v = $signed(ip_val[2*AW32 +: AW32]);

    wire logic signed [40:0] u8_pre = ({{9{ip_u[31]}}, ip_u} * 41'sd256 + 41'sd32768) >>> 16;
    wire logic signed [40:0] v8_pre = ({{9{ip_v[31]}}, ip_v} * 41'sd256 + 41'sd32768) >>> 16;

    wire logic [7:0] ip_u8 = clip8(u8_pre);
    wire logic [7:0] ip_v8 = clip8(v8_pre);

    wire logic [15:0] ip_low16  = {ip_u8, ip_v8};
    wire logic [27:0] ip_depth  = ip_val[DW-1:0];
    wire logic [13:0] ip_pid    = ip_tag[ATTR_W +: 14];

    wire logic signed [31:0] ip_nx = $signed(ip_val[3*AW32 +: AW32]);
    wire logic signed [31:0] ip_ny = $signed(ip_val[4*AW32 +: AW32]);
    wire logic signed [31:0] ip_nz = $signed(ip_val[5*AW32 +: AW32]);

    // ---------------------------------------------------------------- 第 7 级：片段法线归一化

    wire logic [NZ_TAG_W-1:0] nz_s_tag;
    assign nz_s_tag[NZ_LOW16_LSB +: 16] = ip_low16;
    assign nz_s_tag[NZ_DEPTH_LSB +: 28] = ip_depth;
    assign nz_s_tag[NZ_PID_LSB   +: 14] = ip_pid;
    assign nz_s_tag[NZ_PX_LSB    +: 12] = dly_px[LAT-1];
    assign nz_s_tag[NZ_PY_LSB    +: 12] = dly_py[LAT-1];

    logic                    nz_valid, nz_s_ready, nz_m_ready;
    logic [NZ_TAG_W-1:0]     nz_tag;
    logic [3*16-1:0]         nz_n;

    sru_normalize_q14 #(.TW(NZ_TAG_W), .W(32)) u_norm (
        .clk       (clk),
        .rst       (rst),
        .lut_we    (rlut_we),
        .lut_addr  (rlut_addr),
        .lut_wdata (rlut_wdata),
        .s_valid   (ip_valid),
        .s_ready   (nz_s_ready),
        .s_tag     (nz_s_tag),
        .s_vec     ({ip_nz, ip_ny, ip_nx}),
        .m_valid   (nz_valid),
        .m_ready   (nz_m_ready),
        .m_tag     (nz_tag),
        .m_n       (nz_n)
    );

    assign ip_ready = nz_s_ready;

    // ---------------------------------------------------------------- 第 8 级：G-buffer 打包

    wire logic [PK_TAG_W-1:0] pk_s_tag;
    assign pk_s_tag[PK_PID_LSB +: 14] = nz_tag[NZ_PID_LSB +: 14];
    assign pk_s_tag[PK_PX_LSB  +: 12] = nz_tag[NZ_PX_LSB  +: 12];
    assign pk_s_tag[PK_PY_LSB  +: 12] = nz_tag[NZ_PY_LSB  +: 12];

    logic                    pk_valid, pk_s_ready, pk_m_ready;
    logic [PK_TAG_W-1:0]     pk_tag;
    logic [27:0]             pk_depth;
    logic [63:0]             pk_word;

    sru_gbuf_pack #(.TW(PK_TAG_W)) u_pack (
        .clk       (clk),
        .rst       (rst),
        .lut_we    (lut_we),
        .lut_addr  (lut_addr),
        .lut_wdata (lut_wdata),
        .s_valid   (nz_valid),
        .s_ready   (pk_s_ready),
        .s_tag     (pk_s_tag),
        .s_depth   (nz_tag[NZ_DEPTH_LSB +: 28]),
        .s_n       ({nz_n[32 +: 16], nz_n[16 +: 16], nz_n[0 +: 16]}),
        .s_patch   (nz_tag[NZ_PID_LSB +: 14]),
        .s_low16   (nz_tag[NZ_LOW16_LSB +: 16]),
        .m_valid   (pk_valid),
        .m_ready   (pk_m_ready),
        .m_tag     (pk_tag),
        .m_depth   (pk_depth),
        .m_word    (pk_word)
    );

    assign nz_m_ready = pk_s_ready;

    // ---------------------------------------------------------------- 第 9 级：字地址与 z-buffer

    // addr = py * cam_width + px（12x12 乘法，结果不超过 2^20），与打包结果一起打一拍。
    wire logic [23:0] frag_addr_w = 24'(pk_tag[PK_PY_LSB +: 12]) * 24'(cam_width)
                                  + 24'(pk_tag[PK_PX_LSB +: 12]);

    logic             zb_s_ready;
    logic             frag_valid;
    logic [AW-1:0]    frag_addr;
    logic [DW-1:0]    frag_depth;
    logic [63:0]      frag_payload;
    logic [11:0]      frag_px;
    logic [11:0]      frag_py;

    wire logic frag_free = !frag_valid || zb_s_ready;

    assign pk_m_ready = frag_free;

    always_ff @(posedge clk) begin
        if (rst) begin
            frag_valid <= 1'b0;
        end else if (frag_free) begin
            frag_valid   <= pk_valid;
            frag_addr    <= frag_addr_w[AW-1:0];
            frag_depth   <= pk_depth;              // 插值深度的低 28 位
            frag_payload <= pk_word;
            frag_px      <= pk_tag[PK_PX_LSB +: 12];
            frag_py      <= pk_tag[PK_PY_LSB +: 12];
        end
    end

    // z-buffer 的写入被接受事件送进 Hi-Z 块表；s_user 带像素的 (x, y)（各 10 位）。
    wire logic zbuf_only_busy;

    sru_zbuf #(.AW(AW), .NPIX(NPIX), .DW(DW), .PW(64), .UW(20)) u_zbuf (
        .clk         (clk),
        .rst         (rst),
        .start_clear (start_clear),
        .start_dump  (start_dump),
        .busy        (zbuf_only_busy),
        .s_valid     (frag_valid),
        .s_ready     (zb_s_ready),
        .s_addr      (frag_addr),
        .s_depth     (frag_depth),
        .s_payload   (frag_payload),
        .s_user      ({frag_py[9:0], frag_px[9:0]}),
        .acc_valid   (zb_acc_valid),
        .acc_first   (zb_acc_first),
        .acc_depth   (zb_acc_depth),
        .acc_user    (zb_acc_user),
        .m_valid     (m_valid),
        .m_ready     (m_ready),
        .m_addr      (m_addr),
        .m_filled    (m_filled),
        .m_depth     (m_depth),
        .m_payload   (m_word),
        .m_last      (m_last),
        .rd_valid    (1'b0),
        .rd_addr     ('0)
    );

    // 清空时 zbuf 与 Hi-Z 一起清；两者都清完（busy 落下）才允许收面片。
    assign zbuf_busy = zbuf_only_busy || hz_busy;

    // ---------------------------------------------------------------- idle
    // 各级 valid + 拆分控制器 busy + 覆盖单元在忙（它的 s_ready 为低）+ FIFO 非空 + z-buffer busy
    // + Hi-Z 在清空 / 查询在途或输出未收。
    wire logic pipe_busy = f_valid | f_busy
                         | r1p_valid | r1t_valid | vx_valid | nt_valid
                         | r2_valid | pj_valid | r3_valid
                         | (fa_cnt != '0) | (fb_cnt != '0)
                         | as_valid | rt_valid | ip_valid
                         | nz_valid | pk_valid | frag_valid
                         | hz_m_valid | !hz_s_ready | !rt_s_ready
                         | m_valid | zbuf_busy;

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
