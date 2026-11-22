`default_nettype none
// 深度通路顶层：把已有单元串成「根面片 → 深度图」。不含缝合（缝合扇形的硬件结构待定）。
//
// 数据流（每级之间用 sru_stream_reg 切开数据宽的通道）：
//   sru_dice_front   每个根面片 16 个视图空间控制点 → 每个采样点（子片标识 + 局部原点 + 位置）
//   sru_vertex_q16   加回局部原点、除以 fs_q → Q16 视图坐标 x / y / d
//   sru_project      Q16 → 亚像素坐标 px_sub / py_sub + 深度有效位（dvalid）
//   sru_quad_assemble  行 j 外层、列 i 内层的顶点流 → 微四边形（keep / x / y / d / u / v）
//   sru_quad_raster  覆盖判定（左上规则）→ 每个被覆盖像素
//   sru_quad_interp  重心权重插值（NCH = 3：深度、u、v）
//   sru_zbuf         字地址 = py * cam_width + px，深度取插值结果的低 28 位，载荷 0
//
// 地址乘法单独一级寄存器：px / py 由一条 72 拍的延迟线跟着 sru_quad_interp 走
// （与 tb_quad_fill 相同），乘法结果与插值深度那一拍一起打一拍，再送 z-buffer。
//
// 所有模块自己带 valid/ready 握手；本模块只打包 / 拆包字段，没有算术（地址乘法除外）。
// z-buffer 的读出流就是本模块的 m_*（不输出 64 位载荷）。
//
// idle：各级 valid、sru_dice_front 的 busy（内部拆分控制器）、z-buffer 的 busy、
// 覆盖单元的状态（它没有 valid 输出的空档，用它的 s_ready 为低表示在忙）全部或起来
// 取反，再用 6 位计数器确认连续 64 拍都为真。覆盖单元正在扫一个四边形时 m_valid 可能
// 一直是 0，只看 valid 会在扫完以前误报 idle，所以必须看它的 s_ready。
//
// 同步高有效复位；没有上电初值；valid 不组合依赖同一通道的 ready；不用除法器。

module sru_depth_pipe
    import sru_pkg::*;
#(
    parameter int NPIX = 480000,
    parameter int AW   = 19
) (
    input  wire logic               clk,
    input  wire logic               rst,
    input  wire logic               lut_we,          // 倒数查找表写口：同时写给 sru_dice_front 和顶点用的 sru_project
    input  wire logic [7:0]         lut_addr,
    input  wire logic [9:0]         lut_wdata,
    input  wire logic [15:0]        cam_focal,
    input  wire logic [31:0]        cam_near16_ctrl, // near * scale * 16：选幂次时投影控制点用
    input  wire logic [31:0]        cam_near16,      // near * 16：投影采样点、判深度有效用
    input  wire logic [11:0]        cam_width,
    input  wire logic [11:0]        cam_height,
    input  wire logic [7:0]         cfg_g_q4,
    input  wire logic               cfg_bspline,
    // 帧控制（单拍脉冲）
    input  wire logic               start_clear,     // 清空 z-buffer
    input  wire logic               start_dump,      // 读出深度图（调用方先等 idle）
    output logic                    zbuf_busy,       // sru_zbuf 的 busy
    output logic                    idle,            // 整条通路里没有数据，且已连续保持 64 拍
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
    //   属性 [0 +: 384]，通道 ch、角点 i 在 [(ch*4 + i)*32 +: 32]；pid 在最高 14 位。
    localparam int AW32     = 32;
    localparam int ATTR_W   = 3 * 4 * AW32;         // 384
    localparam int TAG_RW   = ATTR_W + 14;          // 398

    localparam int DW       = 28;                   // z-buffer 深度位宽
    localparam int LAT      = 72;                   // sru_quad_interp 的固定延迟（R1..R6 + div 66）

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
        .m_du         (),
        .m_dv         (),
        .err_overflow (err_overflow),
        .busy         (f_busy)
    );

    // ---------------------------------------------------------------- 寄存器片 1（→ 顶点截短）

    logic [TAG2_W-1:0]       f_tag;
    assign f_tag[T2_JU_LSB  +: 5]  = f_ju;
    assign f_tag[T2_JV_LSB  +: 5]  = f_jv;
    assign f_tag[T2_KV_LSB  +: 3]  = f_kv;
    assign f_tag[T2_KU_LSB  +: 3]  = f_ku;
    assign f_tag[T2_IV_LSB  +: 8]  = f_iv;
    assign f_tag[T2_IU_LSB  +: 8]  = f_iu;
    assign f_tag[T2_SV_LSB  +: 4]  = f_sv;
    assign f_tag[T2_SU_LSB  +: 4]  = f_su;
    assign f_tag[T2_PID_LSB +: 14] = f_pid;

    localparam int R1_W = TAG2_W + 2 * 3 * 48;      // 342
    logic               r1_valid, r1_ready;
    logic [R1_W-1:0]    r1_data;

    sru_stream_reg #(.W(R1_W)) u_reg1 (
        .clk     (clk),
        .rst     (rst),
        .s_valid (f_valid),
        .s_ready (f_ready),
        .s_data  ({f_tag, f_origin, f_pos}),
        .m_valid (r1_valid),
        .m_ready (r1_ready),
        .m_data  (r1_data)
    );

    // ---------------------------------------------------------------- 第 2 级：采样点截短

    wire logic [TAG2_W-1:0]  vx_tag = r1_data[R1_W-1 -: TAG2_W];
    wire logic [3*48-1:0]    vx_origin = r1_data[2*3*48-1 -: 3*48];
    wire logic [3*48-1:0]    vx_pos = r1_data[3*48-1:0];

    logic                    vx_valid, vx_ready;
    logic [TAG2_W-1:0]       vx_m_tag;
    logic signed [39:0]      vx_x_q, vx_y_q, vx_d_q;

    sru_vertex_q16 #(.TW(TAG2_W)) u_vertex (
        .clk         (clk),
        .rst         (rst),
        .cfg_bspline (cfg_bspline),
        .s_valid     (r1_valid),
        .s_ready     (r1_ready),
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

    // ---------------------------------------------------------------- 寄存器片 2（→ 投影）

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

    // ---------------------------------------------------------------- 第 3 级：透视投影

    wire logic [TAG2_W-1:0]          pj_s_tag2 = r2_data[R2_W-1 -: TAG2_W];
    wire logic signed [39:0]         pj_s_x    = r2_data[2*DQW +: DQW];
    wire logic signed [39:0]         pj_s_y    = r2_data[DQW +: DQW];
    wire logic signed [39:0]         pj_s_d    = r2_data[DQW-1:0];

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

    // ---------------------------------------------------------------- 寄存器片 3（→ 四边形组装）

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

    // ---------------------------------------------------------------- 第 4 级：微四边形组装

    wire logic [TAG3_W-1:0]  as_tag3  = r3_data[R3_W-1 -: TAG3_W];
    wire logic [TAG2_W-1:0]  as_tag2  = as_tag3[DQW +: TAG2_W];
    wire logic signed [63:0] as_py    = r3_data[1 +: 64];        // 记录排法 {tag3, px, py, dvalid}
    wire logic signed [63:0] as_px    = r3_data[1 + 64 +: 64];
    wire logic              as_dval   = r3_data[0];

    logic                    as_valid;
    logic                    as_m_ready;
    logic [13:0]             as_pid;
    logic [7:0]              as_local;
    logic                    as_keep;
    logic [4*20-1:0]         as_x, as_y;
    logic [4*32-1:0]         as_d, as_u, as_v;
    logic                    as_slast;

    sru_quad_assemble #(.TW(14), .XW(20)) u_assemble (
        .clk       (clk),
        .rst       (rst),
        .s_valid   (r3_valid),
        .s_ready   (r3_ready),
        .s_tag     (as_tag2[T2_PID_LSB +: 14]),
        .s_ku      (as_tag2[T2_KU_LSB +: 3]),
        .s_kv      (as_tag2[T2_KV_LSB +: 3]),
        .s_su      (as_tag2[T2_SU_LSB +: 4]),
        .s_sv      (as_tag2[T2_SV_LSB +: 4]),
        .s_iu      (as_tag2[T2_IU_LSB +: 8]),
        .s_iv      (as_tag2[T2_IV_LSB +: 8]),
        .s_ju      (as_tag2[T2_JU_LSB +: 5]),
        .s_jv      (as_tag2[T2_JV_LSB +: 5]),
        .s_px_sub  (as_px),
        .s_py_sub  (as_py),
        .s_d_q     ($signed(as_tag3[DQW-1:0])),
        .s_dvalid  (as_dval),
        .s_ext     ('0),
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
        .m_ext     (),
        .m_slast   (as_slast),
        .err_range (err_range)
    );

    // ---------------------------------------------------------------- 第 5 级：覆盖判定

    // 四边形标签：{pid, d0..d3, u0..u3, v0..v3}，属性区排法同 sru_quad_interp 的 s_attr。
    logic [TAG_RW-1:0]       quad_tag;

    genvar gk;
    generate
        for (gk = 0; gk < 4; gk++) begin : g_quad_tag
            assign quad_tag[(0*4 + gk)*AW32 +: AW32] = as_d[gk*AW32 +: AW32];
            assign quad_tag[(1*4 + gk)*AW32 +: AW32] = as_u[gk*AW32 +: AW32];
            assign quad_tag[(2*4 + gk)*AW32 +: AW32] = as_v[gk*AW32 +: AW32];
        end
    endgenerate
    assign quad_tag[ATTR_W +: 14] = as_pid;

    logic                    rt_valid, rt_ready;
    logic [TAG_RW-1:0]       rt_tag;
    logic [11:0]             rt_px, rt_py;
    logic                    rt_t1;
    logic signed [1:0]       rt_s1, rt_s2;
    logic signed [43:0]      rt_e01, rt_e12, rt_e23, rt_e30, rt_ed;

    sru_quad_raster #(.TW(TAG_RW), .XW(20), .EW(44)) u_raster (
        .clk        (clk),
        .rst        (rst),
        .cam_width  (cam_width),
        .cam_height (cam_height),
        .s_valid    (as_valid),
        .s_ready    (as_m_ready),
        .s_tag      (quad_tag),
        .s_keep     (as_keep),
        .s_pad      (4'd0),
        .s_x        (as_x),
        .s_y        (as_y),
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
    logic [3*AW32-1:0]       ip_val;

    assign rt_ready = ip_s_ready;

    sru_quad_interp #(.TW(TAG_RW), .EW(44), .NCH(3), .AW(AW32)) u_interp (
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
        .m_tag   (),
        .m_val   (ip_val)
    );

    // px / py 延迟线：与插值流水线同一个使能（插值单元的 s_ready = 全局 adv），
    // 第 LAT 级与 m_valid 同拍。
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

    // 延迟线与插值输出必须逐拍对齐（LAT 不对或使能接错时立刻报出来）。
    // synthesis translate_off
    always_ff @(posedge clk) begin
        if (!rst && (ip_valid !== dly_valid[LAT-1])) begin
            $display("DEPTH_PIPE_ALIGN valid=%b dly=%b", ip_valid, dly_valid[LAT-1]);
            $fatal(1);
        end
    end
    // synthesis translate_on

    // ---------------------------------------------------------------- 第 7 级：字地址与 z-buffer

    // addr = py * cam_width + px（12x12 乘法，结果不超过 2^20）。乘法与它前面那一级
    // 寄存器（延迟线）之间只有这一个乘法，乘法结果和插值深度一起打一拍。
    wire logic [23:0] frag_addr_w = 24'(dly_py[LAT-1]) * 24'(cam_width)
                                  + 24'(dly_px[LAT-1]);

    logic             zb_s_ready;
    logic             frag_valid;
    logic [AW-1:0]    frag_addr;
    logic [DW-1:0]    frag_depth;

    wire logic frag_free = !frag_valid || zb_s_ready;

    assign ip_ready = frag_free;

    always_ff @(posedge clk) begin
        if (rst) begin
            frag_valid <= 1'b0;
        end else if (frag_free) begin
            frag_valid <= ip_valid;
            frag_addr  <= frag_addr_w[AW-1:0];
            frag_depth <= ip_val[DW-1:0];          // 插值深度的低 28 位
        end
    end

    sru_zbuf #(.AW(AW), .NPIX(NPIX), .DW(DW), .PW(64)) u_zbuf (
        .clk         (clk),
        .rst         (rst),
        .start_clear (start_clear),
        .start_dump  (start_dump),
        .busy        (zbuf_busy),
        .s_valid     (frag_valid),
        .s_ready     (zb_s_ready),
        .s_addr      (frag_addr),
        .s_depth     (frag_depth),
        .s_payload   (64'd0),
        .s_user      ('0),
        .m_valid     (m_valid),
        .m_ready     (m_ready),
        .m_addr      (m_addr),
        .m_filled    (m_filled),
        .m_depth     (m_depth),
        .m_payload   (),
        .m_last      (m_last),
        .rd_valid    (1'b0),
        .rd_addr     ('0)
    );

    // ---------------------------------------------------------------- idle
    // 各级 valid + 拆分控制器 busy + 覆盖单元在忙（它的 s_ready 为低）+ z-buffer busy。
    wire logic pipe_busy = f_valid | f_busy
                         | r1_valid | vx_valid
                         | r2_valid | pj_valid
                         | r3_valid | as_valid
                         | rt_valid | ip_valid | frag_valid
                         | m_valid | zbuf_busy
                         | !as_m_ready;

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
