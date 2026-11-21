`default_nettype none
// 切分前端顶层：把「基变换 -> 自适应拆分 -> 面片设置 -> 双层前向差分切分」串成一条流。
//
// 输入是每个根面片一条：片号 + 16 个视图空间控制点 P[a][b][c]（32 位有符号，排法同
// sru_bs2bz 的 s_p）。输出是每个采样点一条：子片标识 + 子片内行列号 + 局部原点 +
// 相对局部原点的位置与两个切向量。
//
// 连接（各级之间各插一个 sru_stream_reg 切时序）：
//   sru_bs2bz      s_bspline = cfg_bspline，tag = pid，输出 48 位 Bézier 控制点
//   sru_patch_split  → 每个被接受的子片：{pid, su, sv, iu, iv, ku, kv, origin, rel}
//   sru_patch_setup  s_ctrl = rel、s_ku/s_kv，tag = {origin, pid, su, sv, iu, iv}
//   sru_fd_dicer     同一个 tag 带到每个采样点
// 局部原点走标签而不是单独的通道：采样点无论经过多少拍，origin 与它自己的子片始终对齐。
// 本模块自己没有算术，只有连线和字段打包/拆包。
//
// 标签排法（TW = 3*48 + 14 + 4 + 4 + 8 + 8 = 182 位，以下偏移为 LSB）：
//   [7:0] iv、[15:8] iu、[19:16] sv、[23:20] su、[37:24] pid、[181:38] origin {z, y, x}
//
// 握手：全部走 valid/ready，各级的 valid 都是寄存器、不组合依赖同一通道的 ready；
// 唯一例外是 s_ready 走出 sru_bs2bz（它内部是 !rst && adv）。同步高有效复位；没有上电初值。

module sru_dice_front
    import sru_pkg::*;
(
    input  wire logic               clk,
    input  wire logic               rst,
    input  wire logic               lut_we,        // 倒数查找表写口（给拆分里的投影单元）
    input  wire logic [7:0]         lut_addr,
    input  wire logic [9:0]         lut_wdata,
    input  wire logic [15:0]        cam_focal,
    input  wire logic [31:0]        cam_near16,    // near * scale * 16
    input  wire logic [11:0]        cam_width,
    input  wire logic [11:0]        cam_height,
    input  wire logic [7:0]         cfg_g_q4,
    input  wire logic               cfg_bspline,   // 1 = 场景是 B 样条基（做基变换，scale = 36）；0 = Bézier
    // 上游：每个根面片一条
    input  wire logic               s_valid,
    output logic                    s_ready,
    input  wire logic [13:0]        s_pid,
    input  wire logic [48*32-1:0]   s_p,           // P[a][b][c]，32 位有符号，排法同 sru_bs2bz 的 s_p
    // 下游：每个采样点一条
    output logic                    m_valid,
    input  wire logic               m_ready,
    output logic [13:0]             m_pid,
    output logic [3:0]              m_su,
    output logic [3:0]              m_sv,
    output logic [7:0]              m_iu,
    output logic [7:0]              m_iv,
    output logic [2:0]              m_ku,
    output logic [2:0]              m_kv,
    output logic [4:0]              m_ju,          // 子片内的列号 0..2^ku（sru_fd_dicer 的 m_iu）
    output logic [4:0]              m_jv,          // 子片内的行号 0..2^kv
    output logic                    m_last,        // 该子片的最后一个采样点
    output logic [3*48-1:0]         m_origin,      // 该子片的局部原点 {z, y, x}
    output logic [3*DICER_REG_BITS-1:0] m_pos,     // 相对局部原点的位置（未加回原点），放大 fd_scale(ku, kv)
    output logic [3*DICER_TAN_BITS-1:0] m_du,
    output logic [3*DICER_TAN_BITS-1:0] m_dv,
    output logic                    err_overflow,  // 来自 sru_patch_split
    output logic                    busy,          // sru_patch_split 的 busy（有根面片正在处理）
    // 根面片事件（单拍，给缝合通路用；不用时悬空）。sru_patch_split 一次只处理一个根面片，
    // 每个根面片恰好出其中一个：root_first = 它的第一个子片离开拆分单元那一拍；
    // root_cull = 它处理完了而一个子片都没出（被剔除），在 busy 落下的那一拍。
    output logic                    root_first,
    output logic                    root_cull
);

    localparam int CW     = DICER_REG_BITS;         // 48：控制点 / 差分初值 / 位置
    localparam int CTRL_W = 48 * CW;                // 一片 16 个控制点
    localparam int PID_W  = 14;

    // 子片标签：{origin, pid, su, sv, iu, iv}
    localparam int TAG_IV_LSB   = 0;
    localparam int TAG_IU_LSB   = TAG_IV_LSB + 8;
    localparam int TAG_SV_LSB   = TAG_IU_LSB + 8;
    localparam int TAG_SU_LSB   = TAG_SV_LSB + 4;
    localparam int TAG_PID_LSB  = TAG_SU_LSB + 4;
    localparam int TAG_ORG_LSB  = TAG_PID_LSB + PID_W;
    localparam int TW           = TAG_ORG_LSB + 3 * CW;    // 182

    // 每个寄存器片的字宽。
    localparam int W1 = PID_W + CTRL_W;                    // {pid, pc}
    localparam int W2 = TW + 6 + CTRL_W;                   // {tag, ku, kv, rel}
    localparam int W3 = TW + 6 + CTRL_W;                   // {tag, ku, kv, d}

    // ---------------------------------------------------------------- 各级之间的信号

    logic                b_valid;
    logic                b_ready;
    logic [PID_W-1:0]    b_tag;
    logic [CTRL_W-1:0]   b_pc;

    logic                r1_valid;
    logic                r1_ready;
    logic [W1-1:0]       r1_in;
    logic [W1-1:0]       r1_data;

    logic                sp_valid;
    logic                sp_ready;
    logic [PID_W-1:0]    sp_pid;
    logic [3:0]          sp_su;
    logic [3:0]          sp_sv;
    logic [7:0]          sp_iu;
    logic [7:0]          sp_iv;
    logic [2:0]          sp_ku;
    logic [2:0]          sp_kv;
    logic [3*CW-1:0]     sp_origin;
    logic [CTRL_W-1:0]   sp_rel;

    logic                r2_valid;
    logic                r2_ready;
    logic [W2-1:0]       r2_in;
    logic [W2-1:0]       r2_data;

    logic                ps_valid;
    logic                ps_ready;
    logic [TW-1:0]       ps_tag;
    logic [2:0]          ps_ku;
    logic [2:0]          ps_kv;
    logic [CTRL_W-1:0]   ps_d;

    logic                r3_valid;
    logic                r3_ready;
    logic [W3-1:0]       r3_in;
    logic [W3-1:0]       r3_data;

    logic                       d_valid;
    logic                       d_ready;
    logic [TW-1:0]              d_tag;
    logic [4:0]                 d_ju;
    logic [4:0]                 d_jv;
    logic                       d_last;
    logic [3*CW-1:0]            d_pos;
    logic [3*DICER_TAN_BITS-1:0] d_du;
    logic [3*DICER_TAN_BITS-1:0] d_dv;
    logic [5:0]                 ku_kv_r;    // 本子片的 (ku, kv)，切分器收下子片时装入

    // ---------------------------------------------------------------- 第 1 级：基变换

    sru_bs2bz #(.TW(PID_W), .CW(CW)) u_bs2bz (
        .clk       (clk),
        .rst       (rst),
        .s_valid   (s_valid),
        .s_ready   (b_ready),
        .s_tag     (s_pid),
        .s_bspline (cfg_bspline),
        .s_p       (s_p),
        .m_valid   (b_valid),
        .m_ready   (r1_ready),
        .m_tag     (b_tag),
        .m_pc      (b_pc)
    );

    assign s_ready = b_ready;

    // ---------------------------------------------------------------- 寄存器片 1

    assign r1_in = {b_tag, b_pc};

    sru_stream_reg #(.W(W1)) u_reg1 (
        .clk     (clk),
        .rst     (rst),
        .s_valid (b_valid),
        .s_ready (r1_ready),
        .s_data  (r1_in),
        .m_valid (r1_valid),
        .m_ready (sp_ready),
        .m_data  (r1_data)
    );

    // ---------------------------------------------------------------- 第 2 级：自适应拆分

    sru_patch_split #(.CW(CW)) u_split (
        .clk          (clk),
        .rst          (rst),
        .lut_we       (lut_we),
        .lut_addr     (lut_addr),
        .lut_wdata    (lut_wdata),
        .cam_focal    (cam_focal),
        .cam_near16   (cam_near16),
        .cam_width    (cam_width),
        .cam_height   (cam_height),
        .cfg_g_q4     (cfg_g_q4),
        .s_valid      (r1_valid),
        .s_ready      (sp_ready),
        .s_pid        (r1_data[CTRL_W +: PID_W]),
        .s_ctrl       (r1_data[CTRL_W-1:0]),
        .m_valid      (sp_valid),
        .m_ready      (r2_ready),
        .m_pid        (sp_pid),
        .m_su         (sp_su),
        .m_sv         (sp_sv),
        .m_iu         (sp_iu),
        .m_iv         (sp_iv),
        .m_ku         (sp_ku),
        .m_kv         (sp_kv),
        .m_origin     (sp_origin),
        .m_rel        (sp_rel),
        .busy         (busy),
        .err_overflow (err_overflow)
    );

    // 根面片事件：root_emit = 当前根面片已经出过子片。拆分单元收下一个根面片时清零；
    // busy 至少高 16 拍（送控制点），所以 busy_d && !busy 每个根面片恰好出现一次，且出现时
    // root_emit 还是这个根面片的（下一个根面片最早在同一拍被收下，清零在下一个时钟沿）。
    logic root_emit, busy_d;
    always_ff @(posedge clk) begin
        if (rst) begin
            root_emit <= 1'b0;
            busy_d    <= 1'b0;
        end else begin
            busy_d <= busy;
            if (r1_valid && sp_ready)      root_emit <= 1'b0;
            else if (sp_valid && r2_ready) root_emit <= 1'b1;
        end
    end
    assign root_first = sp_valid && r2_ready && !root_emit;
    assign root_cull  = busy_d && !busy && !root_emit;

    // ---------------------------------------------------------------- 寄存器片 2

    assign r2_in = {sp_origin, sp_pid, sp_su, sp_sv, sp_iu, sp_iv,
                    sp_ku, sp_kv, sp_rel};

    sru_stream_reg #(.W(W2)) u_reg2 (
        .clk     (clk),
        .rst     (rst),
        .s_valid (sp_valid),
        .s_ready (r2_ready),
        .s_data  (r2_in),
        .m_valid (r2_valid),
        .m_ready (ps_ready),
        .m_data  (r2_data)
    );

    // ---------------------------------------------------------------- 第 3 级：面片设置

    sru_patch_setup #(.TW(TW)) u_setup (
        .clk     (clk),
        .rst     (rst),
        .s_valid (r2_valid),
        .s_ready (ps_ready),
        .s_tag   (r2_data[W2-1 -: TW]),
        .s_ku    (r2_data[CTRL_W+3 +: 3]),
        .s_kv    (r2_data[CTRL_W +: 3]),
        .s_ctrl  (r2_data[CTRL_W-1:0]),
        .m_valid (ps_valid),
        .m_ready (r3_ready),
        .m_tag   (ps_tag),
        .m_ku    (ps_ku),
        .m_kv    (ps_kv),
        .m_d     (ps_d)
    );

    // ---------------------------------------------------------------- 寄存器片 3

    assign r3_in = {ps_tag, ps_ku, ps_kv, ps_d};

    sru_stream_reg #(.W(W3)) u_reg3 (
        .clk     (clk),
        .rst     (rst),
        .s_valid (ps_valid),
        .s_ready (r3_ready),
        .s_data  (r3_in),
        .m_valid (r3_valid),
        .m_ready (d_ready),
        .m_data  (r3_data)
    );

    // ---------------------------------------------------------------- 第 4 级：切分

    sru_fd_dicer #(.TW(TW)) u_dicer (
        .clk     (clk),
        .rst     (rst),
        .s_valid (r3_valid),
        .s_ready (d_ready),
        .s_tag   (r3_data[W3-1 -: TW]),
        .s_ku    (r3_data[CTRL_W+3 +: 3]),
        .s_kv    (r3_data[CTRL_W +: 3]),
        .s_d     (r3_data[CTRL_W-1:0]),
        .m_valid (d_valid),
        .m_ready (m_ready),
        .m_tag   (d_tag),
        .m_iu    (d_ju),
        .m_iv    (d_jv),
        .m_last  (d_last),
        .m_pos   (d_pos),
        .m_du    (d_du),
        .m_dv    (d_dv)
    );

    assign m_valid  = d_valid;
    assign m_pid    = d_tag[TAG_PID_LSB +: PID_W];
    assign m_su     = d_tag[TAG_SU_LSB  +: 4];
    assign m_sv     = d_tag[TAG_SV_LSB  +: 4];
    assign m_iu     = d_tag[TAG_IU_LSB  +: 8];
    assign m_iv     = d_tag[TAG_IV_LSB  +: 8];
    // 切分器不输出 (ku, kv)：在它收下子片的那一拍（s_valid && s_ready）把上一级的
    // (ku, kv) 装进 6 位数据寄存器。上一级的数据在子片输出期间会被下一个子片替换，
    // 所以不能直接取。纯数据寄存器，不复位。
    always_ff @(posedge clk) begin
        if (r3_valid && d_ready) begin
            ku_kv_r <= {r3_data[CTRL_W+3 +: 3], r3_data[CTRL_W +: 3]};
        end
    end

    assign m_ku     = ku_kv_r[5:3];
    assign m_kv     = ku_kv_r[2:0];
    assign m_ju     = d_ju;
    assign m_jv     = d_jv;
    assign m_last   = d_last;
    assign m_origin = d_tag[TAG_ORG_LSB +: 3*CW];
    assign m_pos    = d_pos;
    assign m_du     = d_du;
    assign m_dv     = d_dv;

endmodule
`default_nettype wire
