`default_nettype none
// G-buffer 通路顶层：把「前端」「四边形级 Hi-Z」「一路填充」串成
// 「根面片 → 整帧深度 + 64 位 G-buffer 字」。不含缝合（缝合扇形的硬件结构待定）。
//
// 拆分后的结构（本文件只做连接与 Hi-Z 的查询 / 丢弃逻辑）：
//   sru_quad_front   根面片 → 微四边形（切分、分叉 / 汇合 FIFO、顶点法线、组装）
//   sru_hiz          四边形级 Hi-Z 查询（7 拍），cfg_hiz_en = 1 且 m_cull = 1 的丢掉
//   sru_fill_lane    一路填充（覆盖判定、插值、法线归一化、G-buffer 打包、z-buffer），
//                    这里固定 LANES = 1，地址 = py * cam_width + px，项数 W * H。
//
// 数据流与拆分前相同：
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
// idle：前端 busy、填充路 busy、Hi-Z 的在途输出与清空 / 查询状态一起取反，再用 6 位
// 计数器确认连续 64 拍都为真。两个子模块的 busy 覆盖了拆分前逐项列出的 valid 与 FIFO。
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

    localparam int DW = 28;                          // z-buffer 深度位宽

    // ---------------------------------------------------------------- 前端：根面片 → 微四边形

    logic                    q_valid, q_ready;
    logic                    q_keep;
    logic [4*20-1:0]         q_x, q_y;
    logic [4*32-1:0]         q_d, q_u, q_v;
    logic [4*48-1:0]         q_ext;
    logic [13:0]             q_pid;
    logic [7:0]              q_local;
    logic                    q_slast;
    logic                    front_busy;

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
        .s_valid         (s_valid),
        .s_ready         (s_ready),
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
        .busy            (front_busy),
        .err_overflow    (err_overflow),
        .err_range       (err_range)
    );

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
    assign hz_s_tag[HZ_X_LSB     +: 4*20] = q_x;
    assign hz_s_tag[HZ_Y_LSB     +: 4*20] = q_y;
    assign hz_s_tag[HZ_D_LSB     +: 4*32] = q_d;
    assign hz_s_tag[HZ_U_LSB     +: 4*32] = q_u;
    assign hz_s_tag[HZ_V_LSB     +: 4*32] = q_v;
    assign hz_s_tag[HZ_EXT_LSB   +: 4*48] = q_ext;
    assign hz_s_tag[HZ_PID_LSB   +: 14]   = q_pid;
    assign hz_s_tag[HZ_LOCAL_LSB +: 8]    = q_local;
    assign hz_s_tag[HZ_KEEP_LSB]          = q_keep;
    assign hz_s_tag[HZ_SLAST_LSB]         = q_slast;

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

    wire logic signed [19:0] hz_x0 = $signed(q_x[0*20 +: 20]);
    wire logic signed [19:0] hz_x1 = $signed(q_x[1*20 +: 20]);
    wire logic signed [19:0] hz_x2 = $signed(q_x[2*20 +: 20]);
    wire logic signed [19:0] hz_x3 = $signed(q_x[3*20 +: 20]);
    wire logic signed [19:0] hz_y0 = $signed(q_y[0*20 +: 20]);
    wire logic signed [19:0] hz_y1 = $signed(q_y[1*20 +: 20]);
    wire logic signed [19:0] hz_y2 = $signed(q_y[2*20 +: 20]);
    wire logic signed [19:0] hz_y3 = $signed(q_y[3*20 +: 20]);

    // 算术右移 4 位 = 金模型的 `// 16`（Q4 → 像素）
    wire logic signed [19:0] hz_xmin = min4_20(hz_x0, hz_x1, hz_x2, hz_x3) >>> 4;
    wire logic signed [19:0] hz_xmax = max4_20(hz_x0, hz_x1, hz_x2, hz_x3) >>> 4;
    wire logic signed [19:0] hz_ymin = min4_20(hz_y0, hz_y1, hz_y2, hz_y3) >>> 4;
    wire logic signed [19:0] hz_ymax = max4_20(hz_y0, hz_y1, hz_y2, hz_y3) >>> 4;

    wire logic signed [31:0] hz_d0 = $signed(q_d[0*32 +: 32]);
    wire logic signed [31:0] hz_d1 = $signed(q_d[1*32 +: 32]);
    wire logic signed [31:0] hz_d2 = $signed(q_d[2*32 +: 32]);
    wire logic signed [31:0] hz_d3 = $signed(q_d[3*32 +: 32]);
    wire logic [DW-1:0]      hz_dmin = DW'(min4_32(hz_d0, hz_d1, hz_d2, hz_d3));

    logic                    hz_s_ready;
    logic                    hz_m_valid;
    logic                    hz_m_ready;
    logic                    hz_m_cull;
    logic [HZ_TAG_W-1:0]     hz_m_tag;
    logic                    hz_busy;
    logic                    hz_upd_idle;          // 没用到：zbuf 的 busy 已覆盖在途写入

    // z-buffer 的写入被接受事件（acc_*），来自填充路。
    logic             zb_acc_valid;
    logic             zb_acc_first;
    logic [DW-1:0]    zb_acc_depth;
    logic [9:0]       zb_acc_x;
    logic [9:0]       zb_acc_y;

    sru_hiz #(.W(W), .H(H), .DW(DW), .TW(HZ_TAG_W)) u_hiz (
        .clk         (clk),
        .rst         (rst),
        .start_clear (start_clear),
        .busy        (hz_busy),
        .upd_idle    (hz_upd_idle),
        .upd_valid   (zb_acc_valid),
        .upd_x       (zb_acc_x),
        .upd_y       (zb_acc_y),
        .upd_depth   (zb_acc_depth),
        .upd_first   (zb_acc_first),
        .s_valid     (q_valid),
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

    // 前端的 ready 就是 Hi-Z 的 ready。
    assign q_ready = hz_s_ready;

    // ---------------------------------------------------------------- 填充路：LANES = 1

    logic             lane_s_ready;
    logic             lane_busy;
    logic             lane_zbuf_busy;
    logic [31:0]      lane_stat_frags;   // 单路时没有对外口，留着给调试看
    logic [AW-1:0]    lane_m_addr;

    sru_fill_lane #(.W(W), .H(H), .LANES(1), .LANE(0), .TLOG(4)) u_lane (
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
        .s_valid     (hz_m_valid && !hz_drop),
        .s_ready     (lane_s_ready),
        .s_keep      (hz_keep),
        .s_x         (hz_m_tag[HZ_X_LSB   +: 4*20]),
        .s_y         (hz_m_tag[HZ_Y_LSB   +: 4*20]),
        .s_d         (hz_m_tag[HZ_D_LSB   +: 4*32]),
        .s_u         (hz_m_tag[HZ_U_LSB   +: 4*32]),
        .s_v         (hz_m_tag[HZ_V_LSB   +: 4*32]),
        .s_ext       (hz_m_tag[HZ_EXT_LSB +: 4*48]),
        .s_pid       (hz_m_tag[HZ_PID_LSB +: 14]),
        .s_local     (hz_m_tag[HZ_LOCAL_LSB +: 8]),
        .s_slast     (hz_m_tag[HZ_SLAST_LSB]),
        .start_clear (start_clear),
        .start_dump  (start_dump),
        .busy        (lane_busy),
        .zbuf_busy   (lane_zbuf_busy),
        .stat_frags  (lane_stat_frags),
        .acc_valid   (zb_acc_valid),
        .acc_first   (zb_acc_first),
        .acc_depth   (zb_acc_depth),
        .acc_x       (zb_acc_x),
        .acc_y       (zb_acc_y),
        .m_valid     (m_valid),
        .m_ready     (m_ready),
        .m_addr      (lane_m_addr),
        .m_filled    (m_filled),
        .m_depth     (m_depth),
        .m_word      (m_word),
        .m_last      (m_last),
        .rd_valid    (1'b0),
        .rd_addr     ('0),
        .rd_ack      (),
        .rd_filled   (),
        .rd_depth    (),
        .rd_payload  ()
    );

    // 丢掉的四边形直接吃掉 hiz 的输出；其余照原样交给填充路。
    assign hz_m_ready = hz_drop || lane_s_ready;
    assign m_addr     = lane_m_addr;

    // 清空时 zbuf 与 Hi-Z 一起清；两者都清完（busy 落下）才允许收面片。
    assign zbuf_busy = lane_zbuf_busy || hz_busy;

    // ---------------------------------------------------------------- 统计
    // 帧开始时（start_clear）归零。stat_quads 数 hiz 输入握手且 keep = 1 的四边形。
    always_ff @(posedge clk) begin
        if (rst || start_clear) begin
            stat_quads      <= 32'd0;
            stat_hiz_culled <= 32'd0;
        end else begin
            if (q_valid && hz_s_ready && q_keep) begin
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
        if (!rst && q_valid && hz_s_ready) begin
            if ((int'(cam_width) != W) || (int'(cam_height) != H)) begin
                $display("GBUF_PIPE_HIZ_SIZE cam=%0dx%0d table=%0dx%0d",
                         cam_width, cam_height, W, H);
                $fatal(1);
            end
            if (q_keep && ((hz_d0 < 0) || (hz_d0 >= (1 << 28)) ||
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

    // ---------------------------------------------------------------- idle
    // 前端 busy + 填充路 busy + Hi-Z 的在途输出 / 清空 / 查询状态。
    // 填充路的 busy 含它自己的 z-buffer，Hi-Z 的 busy 单独加在这里。
    wire logic pipe_busy = front_busy | lane_busy
                         | hz_m_valid | !hz_s_ready
                         | hz_busy;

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
