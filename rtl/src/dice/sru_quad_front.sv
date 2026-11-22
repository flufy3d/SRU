`default_nettype none
// 微四边形前端：根面片 → 切分 → 位置一路 / 法线一路 → 微四边形。
// 从 `sru_gbuf_pipe` 原样搬出，运算、位宽、流水级数与搬出前相同。
//
// 数据流：
//   sru_dice_front   每个根面片 16 个视图空间控制点 → 每个采样点（标识 + 局部原点 + 位置 + 两个切向量）
//   ── 分叉（采样点在这里一分为二，两路都 ready 时才握手）──
//   位置一路  sru_vertex_q16  → 视图空间位置 x_q / y_q / d_q（Q16）
//   法线一路  sru_normal_tan  两个切向量 → 顶点法线 Q1.14（3 x 16 位）
//   ── 汇合（两个同步 FIFO，各深 64，都非空时同时弹出一条）──
//   sru_vertex_disp   顶点位移级：按面片装载位移贴图与边界记录，沿法线位移
//                     （cfg_disp_en = 0 时旁路，位置原样通过、不发 DDR 读命令）
//   sru_project       → 亚像素坐标 px_sub / py_sub + dvalid
//   sru_quad_assemble  EXTW = 48（附加数据 = 顶点法线）→ 微四边形
//
// 位移要用法线，所以汇合在投影之前（2026-11-21 之前投影与法线并行、在组装前汇合）。
// 顶点的面片参数（位移级采样用）照 sru_quad_assemble 的式子：
//   u_q16 = (iu * 2^ku + ju) << (16 - su - ku)，v 同（su + ku <= 12，移位是精确的）。
//
// 输出是送给「一路填充」的微四边形流，字段分开列出（与原来打进 Hi-Z 的 tag 一一对应）：
//   m_keep、四个角点的 m_x / m_y（20 位有符号 Q4）、m_d（32 位有符号）、m_u / m_v（32 位有符号）、
//   m_ext（四个角点各 48 位，法线 {nz, ny, nx}，每个 16 位有符号 Q1.14）、m_pid、
//   m_local、m_slast。
//
// 旁听口 tap_*：内容就是送进 sru_quad_assemble 的那一路顶点（缝合单元 `sru_stitch` 的
// v_* 输入格式）。截法与组装单元入口逐位一致：x / y 取 s_px_sub / s_py_sub 的低 20 位
// （Q4 有符号），深度取 s_d_q 的低 28 位（z-buffer 的深度位宽；keep = 1 的顶点深度都在
// [0, 2^28) 内，由 sru_gbuf_pipe 的仿真断言检查）。握手照分叉那一段：组装单元的
// s_valid 与本口的 tap_ready 相与，本口的 tap_valid 与组装单元的 s_ready 相与，
// FIFO 只在两边都收下时弹出。tap_ready 接 1 时逐拍行为与没有旁听口时相同。
//
// 分叉 / 汇合的握手（原样）：
//   分叉：`f_ready = r1p_ready && r1t_ready`；每一路的输入 valid 再与另一路的 ready 相与
//   （`r1p_s_valid = f_valid && r1t_ready`、`r1t_s_valid = f_valid && r1p_ready`），
//   所以只有两路同时 ready 时采样点才离开 sru_dice_front，不会出现一路收下、另一路丢掉的
//   情况。valid 只依赖另一路的 ready，不依赖自己这一路的 ready。
//   汇合：两个 FIFO 的读出都非空才 `as_s_valid`；`sru_quad_assemble` 的 s_ready 同时是
//   两个 FIFO 的读使能，所以弹出的永远是两路上序号相同的那一条。仿真里用断言查两路的
//   采样点标签（TAG2，含 pid / 子片号 / 行列号）逐条相同。
//
// 位置一路（顶点截短 68 级 + u/v 两拍）比法线一路（35 级）长 35 级，汇合 FIFO 深度 64
// 足够吸收差值；反压时两路
//   一起停（两个 FIFO 都不弹），不会丢数据。
//
// busy：本级所有 valid、sru_dice_front 的 busy（内部拆分控制器）、两个 FIFO 的非空
//   全部或起来。上层用它和填充通路的 busy 一起判 idle。
//
// 同步高有效复位；没有上电初值；valid 不组合依赖同一通道的 ready；不用除法器。

module sru_quad_front (
    input  wire logic               clk,
    input  wire logic               rst,
    input  wire logic               lut_we,          // 倒数查找表写口：sru_dice_front、顶点投影
    input  wire logic [7:0]         lut_addr,
    input  wire logic [9:0]         lut_wdata,
    input  wire logic               rlut_we,         // rsqrt 查找表写口：sru_normal_tan
    input  wire logic [7:0]         rlut_addr,
    input  wire logic [19:0]        rlut_wdata,
    input  wire logic [15:0]        cam_focal,
    input  wire logic [31:0]        cam_near16_ctrl, // near * scale * 16：选幂次时投影控制点用
    input  wire logic [31:0]        cam_near16,      // near * 16：投影采样点、判深度有效用
    input  wire logic [11:0]        cam_width,
    input  wire logic [11:0]        cam_height,
    input  wire logic [7:0]         cfg_g_q4,
    input  wire logic               cfg_bspline,
    // 顶点位移（sru_vertex_disp）：cfg_disp_en = 0 时旁路，下面几个口都不起作用
    input  wire logic               cfg_disp_en,
    input  wire logic [24:0]        cfg_tex_base,
    input  wire logic [24:0]        cfg_dir_words,
    input  wire logic [24:0]        cfg_bnd_base,
    input  wire logic               frame_start,     // 单拍：位移级忘掉已装载的面片
    output logic                    rd_cmd_valid,    // DDR 读口（核心侧）
    input  wire logic               rd_cmd_ready,
    output logic [24:0]             rd_cmd_addr,
    output logic [6:0]              rd_cmd_len,
    input  wire logic               rd_dat_valid,
    output logic                    rd_dat_ready,
    input  wire logic [511:0]       rd_dat_data,
    input  wire logic               rd_dat_last,
    output logic                    err_disp,        // 位移级的越界 / 步长超宽（粘滞）
    // 位移后公共边的属主复制（sru_owner_buf）：cfg_owner_en = 0 时旁路，下面几个口都不起作用
    input  wire logic               cfg_owner_en,
    input  wire logic [4*16-1:0]    s_eid,           // 根面片的邻接表字段（与 s_valid 同拍）
    input  wire logic [3:0]         s_flip,
    input  wire logic [4*3-1:0]     s_count,
    output logic                    oq_valid,        // 向缝合单元查边（见 sru_stitch 的 oq_* / or_*）
    input  wire logic               oq_ready,
    output logic [15:0]             oq_eid,
    output logic [4:0]              oq_e,
    output logic [12:0]             oq_num0,
    output logic                    oq_flip,
    output logic [5:0]              oq_n,
    input  wire logic               or_valid,
    output logic                    or_ready,
    input  wire logic [4:0]         or_t,
    input  wire logic               or_hit,
    input  wire logic signed [19:0] or_x,
    input  wire logic signed [19:0] or_y,
    input  wire logic [27:0]        or_d,
    input  wire logic               or_dvalid,
    input  wire logic               or_last,
    output logic                    err_owner,       // 属主复制的错误（粘滞）
    output logic [31:0]             st_owner_queries,
    output logic [31:0]             st_owner_edge,
    output logic [31:0]             st_owner_corner,
    output logic [31:0]             st_owner_wait,
    // 上游：每个根面片一条
    input  wire logic               s_valid,
    output logic                    s_ready,
    input  wire logic [13:0]        s_pid,
    input  wire logic [48*32-1:0]   s_p,
    // 下游：每个微四边形一条
    output logic                    m_valid,
    input  wire logic               m_ready,
    output logic                    m_keep,
    output logic [4*20-1:0]         m_x,
    output logic [4*20-1:0]         m_y,
    output logic [4*32-1:0]         m_d,
    output logic [4*32-1:0]         m_u,
    output logic [4*32-1:0]         m_v,
    output logic [4*48-1:0]         m_ext,
    output logic [13:0]             m_pid,
    output logic [7:0]              m_local,
    output logic                    m_slast,
    // 旁听口：与送进 sru_quad_assemble 的同一路顶点（缝合单元用）
    output logic                    tap_valid,
    input  wire logic               tap_ready,
    output logic [13:0]             tap_pid,
    output logic [2:0]              tap_ku,
    output logic [2:0]              tap_kv,
    output logic [3:0]              tap_su,
    output logic [3:0]              tap_sv,
    output logic [7:0]              tap_iu,
    output logic [7:0]              tap_iv,
    output logic [4:0]              tap_ju,
    output logic [4:0]              tap_jv,
    output logic signed [19:0]      tap_x,          // Q4 有符号（低 20 位）
    output logic signed [19:0]      tap_y,
    output logic [27:0]             tap_d,          // Q16 深度（低 28 位）
    output logic                    tap_dvalid,
    output logic [47:0]             tap_n,          // {nz, ny, nx} 各 16 位有符号 Q1.14
    // 状态与错误（粘滞）
    output logic                    busy,            // 这一段里还有数据
    output logic                    root_first,      // 根面片事件，见 sru_dice_front（单拍）
    output logic                    root_cull,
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

    // 第 3 级（sru_project）的标签：{法线(48), tag2, d_q(40)}，深度与法线随采样点一起走，组装时要用。
    localparam int DQW      = 40;
    localparam int TAG3_W   = 17 + 48 + TAG2_W + DQW;   // 159：{笼顶点标志 + 顶点号, 法线, tag2, d_q}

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
        .busy         (f_busy),
        .root_first   (root_first),
        .root_cull    (root_cull)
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

    // ---------------------------------------------------------------- 位置一路：寄存器片 → 汇合 FIFO

    // U1：由子片标签算 u / v 的两个分项（各一次桶形移位，与顶点截短分成两拍）：
    //   u = (iu * 2^ku + ju) << (16 - su - ku) = (iu << (16 - su)) + (ju << (16 - su - ku))
    localparam int UVW  = 24;                       // 分项的中间宽度（最终值 <= 65536）
    localparam int U1_W = TAG2_W + 3 * DQW + 4 * UVW;
    logic               u1_valid, u1_ready;
    logic [U1_W-1:0]    u1_data;

    wire logic [4:0]    ux_shu = 5'd16 - {1'b0, vx_m_tag[T2_SU_LSB +: 4]};
    wire logic [4:0]    ux_shv = 5'd16 - {1'b0, vx_m_tag[T2_SV_LSB +: 4]};
    wire logic [UVW-1:0] ux_i = UVW'(vx_m_tag[T2_IU_LSB +: 8]) << ux_shu;
    wire logic [UVW-1:0] ux_j = UVW'(vx_m_tag[T2_JU_LSB +: 5])
                                << (ux_shu - {2'b0, vx_m_tag[T2_KU_LSB +: 3]});
    wire logic [UVW-1:0] ux_i_v = UVW'(vx_m_tag[T2_IV_LSB +: 8]) << ux_shv;
    wire logic [UVW-1:0] ux_j_v = UVW'(vx_m_tag[T2_JV_LSB +: 5])
                                  << (ux_shv - {2'b0, vx_m_tag[T2_KV_LSB +: 3]});

    sru_stream_reg #(.W(U1_W)) u_reg_u1 (
        .clk     (clk),
        .rst     (rst),
        .s_valid (vx_valid),
        .s_ready (vx_ready),
        .s_data  ({vx_m_tag, vx_x_q, vx_y_q, vx_d_q, ux_i, ux_j, ux_i_v, ux_j_v}),
        .m_valid (u1_valid),
        .m_ready (u1_ready),
        .m_data  (u1_data)
    );

    wire logic [TAG2_W-1:0]  u1_tag = u1_data[U1_W-1 -: TAG2_W];
    wire logic signed [39:0] u1_x   = u1_data[(4*UVW + 2*DQW) +: DQW];
    wire logic signed [39:0] u1_y   = u1_data[(4*UVW + DQW)     +: DQW];
    wire logic signed [39:0] u1_d   = u1_data[(4*UVW)           +: DQW];
    wire logic [UVW-1:0]     u1_i   = u1_data[(3*UVW) +: UVW];
    wire logic [UVW-1:0]     u1_j   = u1_data[(2*UVW) +: UVW];
    wire logic [UVW-1:0]     u1_iv  = u1_data[(UVW) +: UVW];
    wire logic [UVW-1:0]     u1_jv  = u1_data[0 +: UVW];

    localparam int R2_W = TAG2_W + 3 * DQW + 2 * 17;    // 208：{tag, x, y, d, u, v}
    logic               r2_valid, r2_ready;
    logic [R2_W-1:0]    r2_data;

    // U2：分项相加（一次加法），结果与顶点一起进 FIFO。
    sru_stream_reg #(.W(R2_W)) u_reg2 (
        .clk     (clk),
        .rst     (rst),
        .s_valid (u1_valid),
        .s_ready (u1_ready),
        .s_data  ({u1_tag, u1_x, u1_y, u1_d,
                   17'(u1_i + u1_j), 17'(u1_iv + u1_jv)}),
        .m_valid (r2_valid),
        .m_ready (r2_ready),
        .m_data  (r2_data)
    );

    // 位移级的输出（定义在后面「汇合」一段）：投影的输入
    logic                    vd_valid, vd_ready;
    logic signed [39:0]      vd_x, vd_y, vd_d;
    logic [TAG2_W+48-1:0]    vd_user;               // {tag2, 法线}
    logic                    vd_cvalid;
    logic [15:0]             vd_cvid;

    wire logic [TAG2_W-1:0]  pj_s_tag2 = vd_user[48 +: TAG2_W];
    wire logic [47:0]        pj_s_n    = vd_user[47:0];
    wire logic signed [39:0] pj_s_x    = vd_x;
    wire logic signed [39:0] pj_s_y    = vd_y;
    wire logic signed [39:0] pj_s_d    = vd_d;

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
        .s_valid    (vd_valid),
        .s_ready    (vd_ready),
        .s_tag      ({vd_cvalid, vd_cvid, pj_s_n, pj_s_tag2, pj_s_d}),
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

    localparam int R3_W = TAG3_W + 2 * 64 + 1;      // 288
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

    localparam int FAW    = R2_W;                   // 208：{tag2, x_q, y_q, d_q, u, v}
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

    assign fa_s_valid = r2_valid;
    assign fa_s_data  = r2_data;
    assign r2_ready   = fa_s_ready;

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

    // ---------------------------------------------------------------- 汇合：位置 + 法线 → 顶点位移级

    wire logic [TAG2_W-1:0]  jv_t2 = fa_m_data[R2_W-1 -: TAG2_W];
    wire logic signed [39:0] jv_x  = fa_m_data[(2*DQW + 2*17) +: DQW];
    wire logic signed [39:0] jv_y  = fa_m_data[(DQW + 2*17)     +: DQW];
    wire logic signed [39:0] jv_d  = fa_m_data[(2*17)           +: DQW];
    wire logic [16:0]        jv_u  = fa_m_data[17 +: 17];
    wire logic [16:0]        jv_v  = fa_m_data[0 +: 17];

    wire logic [TAG2_W-1:0]  jb_t2 = fb_m_data[FBW-1 -: TAG2_W];
    wire logic [3*16-1:0]    jb_n  = fb_m_data[3*16-1:0];

    wire logic join_valid = fa_m_valid && fb_m_valid;
    logic      vdi_ready;
    logic      vd_busy;

    // 汇合后先入寄存器（存储器读出的数据不直接进运算）：这一级只做连线，
    // 顶点位移级入口的截短比较从它的输出寄存器出发。
    localparam int JR_W = R2_W + 48;                // {tag, x, y, d, u, v, n}
    logic               jr_valid, jr_s_ready;
    logic [JR_W-1:0]    jr_data;

    sru_stream_reg #(.W(JR_W)) u_reg_join (
        .clk     (clk),
        .rst     (rst),
        .s_valid (join_valid),
        .s_ready (jr_s_ready),
        .s_data  ({jv_t2, jv_x, jv_y, jv_d, jv_u, jv_v, jb_n}),
        .m_valid (jr_valid),
        .m_ready (vdi_ready),
        .m_data  (jr_data)
    );

    assign fa_m_ready = join_valid && jr_s_ready;
    assign fb_m_ready = fa_m_ready;

    wire logic [TAG2_W-1:0]  js_t2 = jr_data[JR_W-1 -: TAG2_W];
    wire logic signed [39:0] js_x  = jr_data[(48 + 2*17 + 2*DQW) +: DQW];
    wire logic signed [39:0] js_y  = jr_data[(48 + 2*17 + DQW)     +: DQW];
    wire logic signed [39:0] js_d  = jr_data[(48 + 2*17)           +: DQW];
    wire logic [16:0]        js_u  = jr_data[(48 + 17) +: 17];
    wire logic [16:0]        js_v  = jr_data[48 +: 17];
    wire logic [47:0]        js_n  = jr_data[0 +: 48];

    sru_vertex_disp #(.UW(TAG2_W + 48)) u_vdisp (
        .clk          (clk),
        .rst          (rst),
        .cfg_disp_en  (cfg_disp_en),
        .cfg_tex_base (cfg_tex_base),
        .cfg_dir_words(cfg_dir_words),
        .cfg_bnd_base (cfg_bnd_base),
        .frame_start  (frame_start),
        .s_valid      (jr_valid),
        .s_ready      (vdi_ready),
        .s_pid        (js_t2[T2_PID_LSB +: 14]),
        .s_x          (js_x),
        .s_y          (js_y),
        .s_d          (js_d),
        .s_nx         ($signed(js_n[15:0])),
        .s_ny         ($signed(js_n[31:16])),
        .s_nz         ($signed(js_n[47:32])),
        .s_u          (js_u),
        .s_v          (js_v),
        .s_user       ({js_t2, js_n}),
        .m_valid      (vd_valid),
        .m_ready      (vd_ready),
        .m_x          (vd_x),
        .m_y          (vd_y),
        .m_d          (vd_d),
        .m_user       (vd_user),
        .m_cvalid     (vd_cvalid),
        .m_cvid       (vd_cvid),
        .rd_cmd_valid (rd_cmd_valid),
        .rd_cmd_ready (rd_cmd_ready),
        .rd_cmd_addr  (rd_cmd_addr),
        .rd_cmd_len   (rd_cmd_len),
        .rd_dat_valid (rd_dat_valid),
        .rd_dat_ready (rd_dat_ready),
        .rd_dat_data  (rd_dat_data),
        .rd_dat_last  (rd_dat_last),
        .busy         (vd_busy),
        .st_loads     (),
        .err_range    (err_disp)
    );

    // ---------------------------------------------------------------- 投影之后：微四边形组装

    wire logic [TAG3_W-1:0]  ja_r3 = r3_data[R3_W-1 -: TAG3_W];
    wire logic [TAG2_W-1:0]  ja_t2 = ja_r3[DQW +: TAG2_W];
    wire logic [47:0]        ja_n  = ja_r3[DQW + TAG2_W +: 48];
    wire logic signed [63:0] ja_py = r3_data[1 +: 64];          // 记录排法 {tag3, px, py, dvalid}
    wire logic signed [63:0] ja_px = r3_data[1 + 64 +: 64];
    wire logic              ja_dv = r3_data[0];

    // 投影后的寄存器片有数据才交给组装单元；它与旁听口都收下时才前进。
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

    // 属主复制：打开时投影后的顶点先进 sru_owner_buf（子片缓冲、角点表、向缝合单元查边），
    // 改写完再按原顺序放给组装单元与旁听口；关掉时原样直通（逐拍与没有它时相同）。
    wire logic               ja_cv  = ja_r3[DQW + TAG2_W + 48 + 16];
    wire logic [15:0]        ja_cid = ja_r3[DQW + TAG2_W + 48 +: 16];

    logic                    ob_s_ready;
    logic                    ob_valid;
    logic signed [63:0]      ob_x, ob_y;
    logic signed [39:0]      ob_d;
    logic                    ob_dvalid;
    logic [48+TAG2_W-1:0]    ob_user;
    logic                    ob_busy;

    sru_owner_buf #(.UW(48 + TAG2_W)) u_owner (
        .clk             (clk),
        .rst             (rst),
        .frame_start     (frame_start),
        .pw_valid        (s_valid && s_ready),
        .pw_pid          (s_pid),
        .pw_eid          (s_eid),
        .pw_flip         (s_flip),
        .pw_count        (s_count),
        .s_valid         (r3_valid && cfg_owner_en),
        .s_ready         (ob_s_ready),
        .s_pid           (ja_t2[T2_PID_LSB +: 14]),
        .s_ku            (ja_t2[T2_KU_LSB +: 3]),
        .s_kv            (ja_t2[T2_KV_LSB +: 3]),
        .s_su            (ja_t2[T2_SU_LSB +: 4]),
        .s_sv            (ja_t2[T2_SV_LSB +: 4]),
        .s_iu            (ja_t2[T2_IU_LSB +: 8]),
        .s_iv            (ja_t2[T2_IV_LSB +: 8]),
        .s_ju            (ja_t2[T2_JU_LSB +: 5]),
        .s_jv            (ja_t2[T2_JV_LSB +: 5]),
        .s_x             (ja_px),
        .s_y             (ja_py),
        .s_d             ($signed(ja_r3[DQW-1:0])),
        .s_dvalid        (ja_dv),
        .s_cvalid        (ja_cv),
        .s_cvid          (ja_cid),
        .s_user          ({ja_n, ja_t2}),
        .m_valid         (ob_valid),
        .m_ready         (as_s_ready && tap_ready),
        .m_x             (ob_x),
        .m_y             (ob_y),
        .m_d             (ob_d),
        .m_dvalid        (ob_dvalid),
        .m_user          (ob_user),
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
        .busy            (ob_busy),
        .err_owner       (err_owner),
        .st_queries      (st_owner_queries),
        .st_edge_fixed   (st_owner_edge),
        .st_corner_fixed (st_owner_corner),
        .st_wait_cycles  (st_owner_wait)
    );

    wire logic               src_valid = cfg_owner_en ? ob_valid : r3_valid;
    wire logic [TAG2_W-1:0]  src_t2 = cfg_owner_en ? ob_user[TAG2_W-1:0] : ja_t2;
    wire logic [47:0]        src_n  = cfg_owner_en ? ob_user[TAG2_W +: 48] : ja_n;
    wire logic signed [63:0] src_px = cfg_owner_en ? ob_x : ja_px;
    wire logic signed [63:0] src_py = cfg_owner_en ? ob_y : ja_py;
    wire logic signed [39:0] src_dq = cfg_owner_en ? ob_d : $signed(ja_r3[DQW-1:0]);
    wire logic               src_dv = cfg_owner_en ? ob_dvalid : ja_dv;

    wire logic asm_valid = src_valid;
    assign r3_ready = cfg_owner_en ? ob_s_ready : (as_s_ready && tap_ready);

    // 旁听口的握手（照分叉那一段）：组装单元收下时本口也能收，本口收下时组装单元
    // 也能收，两边同时成立才前进。tap_valid / tap_* 不组合依赖 tap_ready。
    assign tap_valid  = asm_valid && as_s_ready;
    assign tap_pid    = src_t2[T2_PID_LSB +: 14];
    assign tap_ku     = src_t2[T2_KU_LSB  +: 3];
    assign tap_kv     = src_t2[T2_KV_LSB  +: 3];
    assign tap_su     = src_t2[T2_SU_LSB  +: 4];
    assign tap_sv     = src_t2[T2_SV_LSB  +: 4];
    assign tap_iu     = src_t2[T2_IU_LSB  +: 8];
    assign tap_iv     = src_t2[T2_IV_LSB  +: 8];
    assign tap_ju     = src_t2[T2_JU_LSB  +: 5];
    assign tap_jv     = src_t2[T2_JV_LSB  +: 5];
    assign tap_x      = src_px[19:0];        // 与 sru_quad_assemble 的 s_px_sub[XW-1:0] 相同
    assign tap_y      = src_py[19:0];
    assign tap_d      = src_dq[27:0];        // 与 sru_quad_assemble 的 s_d_q[31:0] 同源
    assign tap_dvalid = src_dv;
    assign tap_n      = src_n;

    sru_quad_assemble #(.TW(14), .XW(20), .EXTW(48)) u_assemble (
        .clk       (clk),
        .rst       (rst),
        .s_valid   (asm_valid && tap_ready),
        .s_ready   (as_s_ready),
        .s_tag     (src_t2[T2_PID_LSB +: 14]),
        .s_ku      (src_t2[T2_KU_LSB +: 3]),
        .s_kv      (src_t2[T2_KV_LSB +: 3]),
        .s_su      (src_t2[T2_SU_LSB +: 4]),
        .s_sv      (src_t2[T2_SV_LSB +: 4]),
        .s_iu      (src_t2[T2_IU_LSB +: 8]),
        .s_iv      (src_t2[T2_IV_LSB +: 8]),
        .s_ju      (src_t2[T2_JU_LSB +: 5]),
        .s_jv      (src_t2[T2_JV_LSB +: 5]),
        .s_px_sub  (src_px),
        .s_py_sub  (src_py),
        .s_d_q     (src_dq),
        .s_dvalid  (src_dv),
        .s_ext     (src_n),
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

    assign as_m_ready = m_ready;

    assign m_valid = as_valid;
    assign m_keep  = as_keep;
    assign m_x     = as_x;
    assign m_y     = as_y;
    assign m_d     = as_d;
    assign m_u     = as_u;
    assign m_v     = as_v;
    assign m_ext   = as_ext;
    assign m_pid   = as_pid;
    assign m_local = as_local;
    assign m_slast = as_slast;

    // ---------------------------------------------------------------- busy

    assign busy = f_valid | f_busy
                | r1p_valid | r1t_valid | vx_valid | u1_valid | nt_valid
                | r2_valid | pj_valid | r3_valid
                | (fa_cnt != '0) | (fb_cnt != '0) | jr_valid | vd_valid | vd_busy
                | (cfg_owner_en & ob_busy)
                | as_valid;

    // synthesis translate_off
    // 汇合时两路的采样点标签必须逐条相同（ju / jv / ku / kv / iu / iv / su / sv / pid）。
    always_ff @(posedge clk) begin
        if (!rst && join_valid && (jv_t2 !== jb_t2)) begin
            $display("QUAD_FRONT_JOIN tag a=%h b=%h", jv_t2, jb_t2);
            $fatal(1);
        end
    end
    // synthesis translate_on

endmodule
`default_nettype wire
