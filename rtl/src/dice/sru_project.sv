`default_nettype none
// 透视投影单元：截短的视图坐标 x、y（Q16）与深度 d（Q16）→ 亚像素坐标 + 有效位，
// 逐位对齐金模型 sru.core.golden.project。
//
// 金模型的算术（全 int64，超出 64 位按 2^64 回绕，二进制补码）：
//   (r, s)  = reciprocal(d)                       d <= 0 或 d >= 2^28 时 r = 0、s = 1
//   dvalid  = (d > 0) && (d < 2^28) && (d > near*16)
//   term_x  = floor((focal * x * 16 * r + 2^(s-1)) / 2^s)   （floor 除法 = 算术右移）
//   term_y  = floor((focal * y * 16 * r + 2^(s-1)) / 2^s)
//   px_sub  = (width // 2) * 16 + term_x
//   py_sub  = (height // 2) * 16 - term_y
//   valid   = dvalid && 0 <= px_sub/16 < width && 0 <= py_sub/16 < height
// 本模块把每一步都做成 64 位有符号/无符号回绕运算，所以数值再大也与金模型逐位相同。
//
// 结构（每级寄存器之间最多一层宽运算）：
//   P0  输入寄存器：x、y、d 与 tag（把上游的长组合路径切开）。
//   P1  深度判据 d_pos / d_small / dvalid，以及送进倒数单元的 d（一次比较 + 二选一）。
//   倒数单元 sru_recip（14 级）原样实例化；d 只在 (0, 2^28) 内送原值，否则送 0。
//   x、y、dvalid、用户 tag 打包进 sru_recip 的 tag 带过这 14 级，保证与 (r, s) 对齐。
//   之后 11 级：
//     R1 乘法第一层：p = (focal*16) * x 的三个分片（x 按 24/24/16 位切），y 同；
//     R2 加法第一层：s01 = p0 + (p1 << 24)；
//     R3 加法第二层：A = s01 + (p2 << 48)                    （A = focal*x*16 mod 2^64）；
//     R4 乘法第二层：q = A 的三个分片（24/24/16 位）乘 r；
//     R5 加法第三层：t01 = q0 + (q1 << 24)，half = 2^(s-1)；
//     R6 加法第四层：(q2 << 48) + half；
//     R7 加法第五层：S = t01 + T（和先按 64 位回绕）；
//     R8 算术右移：term = S >>> s；
//     R9 像素：px_sub = 中心 + term_x，py_sub = 中心 - term_y；
//     R10 像素坐标（算术右移 4）与 valid 比较；
//     R11 输出寄存器（px_sub / py_sub / valid / dvalid / tag）。
//   整条流水线 27 拍延迟（输入 2 + 倒数 14 + 这里 11）、II = 1。
//
// 乘法拆级（rtl/README.md 编码约定第 7 条，单个 `*` 的操作数 <= 27x27）：
//   第一层 6 个：20x24、20x24、20x16（x 路）+ 同三组（y 路）；
//   第二层 6 个：24x25、24x25、16x25（x 路）+ 同三组（y 路）。
//   每级寄存器之间只有一层乘法或一层加法。
//
// 握手：整条流水线共用一个全局使能 en = !m_valid || m_ready（s_ready = en）。
//   s_valid 在 P0 寄存，之后与 en 一起推进；en = 0 时倒数单元内部可能还能推进，
//   但送进去的 s_valid 是 0 与寄存器，不会把上游保持着的记录重复吃进去。
//   同步高有效复位；没有上电初值；valid 拉高后保持到握手、数据不变；valid 不组合依赖 ready。
//   相机参数准静态：有数据在流水线里时不变。

module sru_project #(parameter int TW = 32) (
    input  wire logic               clk,
    input  wire logic               rst,
    // 倒数查找表写口，直通给内部的 sru_recip
    input  wire logic               lut_we,
    input  wire logic [7:0]         lut_addr,
    input  wire logic [9:0]         lut_wdata,
    // 相机参数（准静态：有数据在流水线里时不变）
    input  wire logic [15:0]        cam_focal,     // 焦距，像素，无符号
    input  wire logic [31:0]        cam_near16,    // near * 16，无符号（调用方算好）
    input  wire logic [11:0]        cam_width,     // 像素
    input  wire logic [11:0]        cam_height,
    // 上游
    input  wire logic               s_valid,
    output logic                    s_ready,
    input  wire logic [TW-1:0]      s_tag,
    input  wire logic signed [63:0] s_x,          // Q16，有符号
    input  wire logic signed [63:0] s_y,          // Q16，有符号
    input  wire logic signed [63:0] s_d,          // Q16，有符号
    // 下游
    output logic                    m_valid,
    input  wire logic               m_ready,
    output logic [TW-1:0]           m_tag,
    output logic signed [63:0]      m_px_sub,     // Q4 亚像素，有符号
    output logic signed [63:0]      m_py_sub,     // Q4 亚像素，有符号
    output logic                    m_valid_px,   // 金模型返回的 valid
    output logic                    m_dvalid       // 只有深度条件
);

    // 送进 sru_recip 的 tag 布局（LSB 起）：y(64) | x(64) | dvalid(1) | 用户 tag(TW)
    localparam int TW_RCP = TW + 129;

    // ---- 全局使能 ----
    wire logic en;
    assign en      = !m_valid || m_ready;
    assign s_ready = en;

    // ---- P0：输入寄存器 ----
    logic               p0_valid;
    logic [TW-1:0]      p0_tag;
    logic signed [63:0] p0_x, p0_y, p0_d;

    // ---- P1：深度判据与送进倒数单元的 d ----
    logic        d_pos;        // d > 0
    logic        d_small;      // d < 2^28（RECIP_INPUT_MAX_BITS）
    logic [27:0] d_rcp;
    wire logic signed [63:0] near16_s;
    wire logic               dvalid_in;

    assign d_pos     = (p0_d > 64'sd0);
    assign d_small   = (p0_d < 64'sd268_435_456);
    assign d_rcp     = (d_pos && d_small) ? p0_d[27:0] : 28'd0;
    assign near16_s  = $signed({32'd0, cam_near16});
    assign dvalid_in = d_pos && d_small && (p0_d > near16_s);

    logic               p1_valid;
    logic [TW-1:0]      p1_tag;
    logic signed [63:0] p1_x, p1_y;
    logic               p1_dvalid;
    logic [27:0]        p1_drcp;

    always_ff @(posedge clk) begin
        if (rst) begin
            p0_valid <= 1'b0;
            p1_valid <= 1'b0;
        end else if (en) begin
            p0_valid <= s_valid;
            p0_tag   <= s_tag;
            p0_x     <= s_x;
            p0_y     <= s_y;
            p0_d     <= s_d;

            p1_valid  <= p0_valid;
            p1_tag    <= p0_tag;
            p1_x      <= p0_x;
            p1_y      <= p0_y;
            p1_dvalid <= dvalid_in;
            p1_drcp   <= d_rcp;
        end
    end

    // ---- 倒数单元：x、y、dvalid、tag 放在 tag 里带过 14 级 ----
    logic              rcp_valid;
    logic              rcp_ready;
    logic [TW_RCP-1:0] rcp_tag_in;
    logic [TW_RCP-1:0] rcp_tag;
    logic [24:0]       rcp_r;
    logic [5:0]        rcp_s;

    assign rcp_tag_in = {p1_tag, p1_dvalid, p1_x, p1_y};

    sru_recip #(.TW(TW_RCP)) u_recip (
        .clk       (clk),
        .rst       (rst),
        .lut_we    (lut_we),
        .lut_addr  (lut_addr),
        .lut_wdata (lut_wdata),
        .s_valid   (p1_valid && en),
        .s_ready   (rcp_ready),
        .s_tag     (rcp_tag_in),
        .s_d       (p1_drcp),
        .m_valid   (rcp_valid),
        .m_ready   (en),
        .m_tag     (rcp_tag),
        .m_r       (rcp_r),
        .m_s       (rcp_s)
    );

    // ---- 倒数单元输出解包 ----
    wire logic [63:0]   rcp_y;
    wire logic [63:0]   rcp_x;
    wire logic          rcp_dvalid;
    wire logic [TW-1:0] rcp_usr;
    assign rcp_y      = rcp_tag[0 +: 64];
    assign rcp_x      = rcp_tag[64 +: 64];
    assign rcp_dvalid = rcp_tag[128];
    assign rcp_usr    = rcp_tag[129 +: TW];

    // ---- R1：乘法第一层。focal * 16 是 20 位；x、y 各按 24/24/16 位切分片 ----
    // A = focal * x * 16 mod 2^64 = p0 + (p1 << 24) + (p2 << 48)。
    wire logic [19:0] focal16;
    assign focal16 = {cam_focal, 4'd0};             // focal * 16，20 位无符号

    wire logic [43:0] fx0, fx1;                     // 20 x 24 -> 44 位
    wire logic [35:0] fx2;                          // 20 x 16 -> 36 位
    wire logic [43:0] fy0, fy1;
    wire logic [35:0] fy2;

    assign fx0 = focal16 * rcp_x[23:0];
    assign fx1 = focal16 * rcp_x[47:24];
    assign fx2 = focal16 * rcp_x[63:48];
    assign fy0 = focal16 * rcp_y[23:0];
    assign fy1 = focal16 * rcp_y[47:24];
    assign fy2 = focal16 * rcp_y[63:48];

    logic             v1;
    logic [TW-1:0]    tag1;
    logic             dv1;
    logic [24:0]      r1;                           // 倒数尾数，24 位（信号 25 位）
    logic [5:0]       s1;                           // 移位数
    logic [43:0]      px1_0, px1_1, py1_0, py1_1;
    logic [35:0]      px1_2, py1_2;

    always_ff @(posedge clk) begin
        if (rst) begin
            v1 <= 1'b0;
        end else if (en) begin
            v1    <= rcp_valid;
            tag1  <= rcp_usr;
            dv1   <= rcp_dvalid;
            r1    <= rcp_r;
            s1    <= rcp_s;
            px1_0 <= fx0;
            px1_1 <= fx1;
            px1_2 <= fx2;
            py1_0 <= fy0;
            py1_1 <= fy1;
            py1_2 <= fy2;
        end
    end

    // ---- R2：加法第一层，s01 = p0 + (p1 << 24)；p2 << 48 只是移位，一起寄存 ----
    wire logic [63:0] sx2_01, sy2_01, sx2_2, sy2_2;
    assign sx2_01 = 64'(px1_0) + (64'(px1_1) << 24);
    assign sy2_01 = 64'(py1_0) + (64'(py1_1) << 24);
    assign sx2_2  = 64'(px1_2) << 48;
    assign sy2_2  = 64'(py1_2) << 48;

    logic             v2;
    logic [TW-1:0]    tag2;
    logic             dv2;
    logic [24:0]      r2;
    logic [5:0]       s2;
    logic [63:0]      xa2, ya2, xb2, yb2;

    always_ff @(posedge clk) begin
        if (rst) begin
            v2 <= 1'b0;
        end else if (en) begin
            v2   <= v1;
            tag2 <= tag1;
            dv2  <= dv1;
            r2   <= r1;
            s2   <= s1;
            xa2  <= sx2_01;
            ya2  <= sy2_01;
            xb2  <= sx2_2;
            yb2  <= sy2_2;
        end
    end

    // ---- R3：加法第二层，A = focal*x*16 mod 2^64 ----
    wire logic [63:0] ax3, ay3;
    assign ax3 = xa2 + xb2;
    assign ay3 = ya2 + yb2;

    logic             v3;
    logic [TW-1:0]    tag3;
    logic             dv3;
    logic [24:0]      r3;
    logic [5:0]       s3;
    logic [63:0]      axr3, ayr3;                   // A，低 64 位

    always_ff @(posedge clk) begin
        if (rst) begin
            v3 <= 1'b0;
        end else if (en) begin
            v3   <= v2;
            tag3 <= tag2;
            dv3  <= dv2;
            r3   <= r2;
            s3   <= s2;
            axr3 <= ax3;
            ayr3 <= ay3;
        end
    end

    // ---- R4：乘法第二层，q = A 的分片（24/24/16 位）乘 r（25 位） ----
    wire logic [49:0] qx0, qx1, qy0, qy1;           // 24 x 25 -> 49 位
    wire logic [41:0] qx2, qy2;                     // 16 x 25 -> 41 位

    assign qx0 = 49'(axr3[23:0]  * r3);
    assign qx1 = 49'(axr3[47:24] * r3);
    assign qx2 = 41'(axr3[63:48] * r3);
    assign qy0 = 49'(ayr3[23:0]  * r3);
    assign qy1 = 49'(ayr3[47:24] * r3);
    assign qy2 = 41'(ayr3[63:48] * r3);

    logic             v4;
    logic [TW-1:0]    tag4;
    logic             dv4;
    logic [5:0]       s4;
    logic [49:0]      xq4_0, xq4_1, yq4_0, yq4_1;
    logic [41:0]      xq4_2, yq4_2;

    always_ff @(posedge clk) begin
        if (rst) begin
            v4 <= 1'b0;
        end else if (en) begin
            v4    <= v3;
            tag4  <= tag3;
            dv4   <= dv3;
            s4    <= s3;
            xq4_0 <= qx0;
            xq4_1 <= qx1;
            xq4_2 <= qx2;
            yq4_0 <= qy0;
            yq4_1 <= qy1;
            yq4_2 <= qy2;
        end
    end

    // ---- R5：加法第三层：t01 = q0 + (q1 << 24)，half = 2^(s-1) ----
    wire logic [63:0] half5;
    assign half5 = 64'(1) << (s4 - 6'd1);

    wire logic [63:0] xt5, yt5;
    assign xt5 = 64'(xq4_0) + (64'(xq4_1) << 24);
    assign yt5 = 64'(yq4_0) + (64'(yq4_1) << 24);
    wire logic [63:0] xq2s5, yq2s5;
    assign xq2s5 = 64'(xq4_2) << 48;
    assign yq2s5 = 64'(yq4_2) << 48;

    logic             v5;
    logic [TW-1:0]    tag5;
    logic             dv5;
    logic [5:0]       s5;
    logic [63:0]      xtr5, ytr5, xtail5, ytail5, halfr5;

    always_ff @(posedge clk) begin
        if (rst) begin
            v5 <= 1'b0;
        end else if (en) begin
            v5    <= v4;
            tag5  <= tag4;
            dv5   <= dv4;
            s5    <= s4;
            xtr5  <= xt5;
            ytr5  <= yt5;
            xtail5 <= xq2s5;
            ytail5 <= yq2s5;
            halfr5 <= half5;
        end
    end

    // ---- R6：加法第四层：T = t01 + ((q2 << 48) + half) ----
    wire logic [63:0] xu6, yu6;
    assign xu6 = xtail5 + halfr5;
    assign yu6 = ytail5 + halfr5;

    logic             v6;
    logic [TW-1:0]    tag6;
    logic             dv6;
    logic [5:0]       s6;
    logic [63:0]      xtr6, ytr6, xur6, yur6;

    always_ff @(posedge clk) begin
        if (rst) begin
            v6 <= 1'b0;
        end else if (en) begin
            v6   <= v5;
            tag6 <= tag5;
            dv6  <= dv5;
            s6   <= s5;
            xtr6 <= xtr5;
            ytr6 <= ytr5;
            xur6 <= xu6;
            yur6 <= yu6;
        end
    end

    // ---- R7：加法第五层：S = T + 2^(s-1)（按 64 位回绕） ----
    wire logic [63:0] xs7, ys7;
    assign xs7 = xtr6 + xur6;
    assign ys7 = ytr6 + yur6;

    logic             v7;
    logic [TW-1:0]    tag7;
    logic             dv7;
    logic [5:0]       s7;
    logic [63:0]      xsum7, ysum7;

    always_ff @(posedge clk) begin
        if (rst) begin
            v7 <= 1'b0;
        end else if (en) begin
            v7    <= v6;
            tag7  <= tag6;
            dv7   <= dv6;
            s7    <= s6;
            xsum7 <= xs7;
            ysum7 <= ys7;
        end
    end

    // ---- R8：算术右移，term = S >>> s ----
    wire logic signed [63:0] tx8, ty8;
    assign tx8 = $signed(xsum7) >>> s7;
    assign ty8 = $signed(ysum7) >>> s7;

    logic             v8;
    logic [TW-1:0]    tag8;
    logic             dv8;
    logic signed [63:0] tx8r, ty8r;

    always_ff @(posedge clk) begin
        if (rst) begin
            v8 <= 1'b0;
        end else if (en) begin
            v8   <= v7;
            tag8 <= tag7;
            dv8  <= dv7;
            tx8r <= tx8;
            ty8r <= ty8;
        end
    end

    // ---- R9：像素坐标 = 画面中心 ± term ----
    wire logic [15:0] center_x, center_y;
    assign center_x = {1'b0, cam_width[11:1],  4'd0};      // (width  // 2) << 4
    assign center_y = {1'b0, cam_height[11:1], 4'd0};      // (height // 2) << 4

    wire logic signed [63:0] pxs9, pys9;
    assign pxs9 = $signed({48'd0, center_x}) + tx8r;
    assign pys9 = $signed({48'd0, center_y}) - ty8r;

    logic             v9;
    logic [TW-1:0]    tag9;
    logic             dv9;
    logic signed [63:0] px9, py9;

    always_ff @(posedge clk) begin
        if (rst) begin
            v9 <= 1'b0;
        end else if (en) begin
            v9   <= v8;
            tag9 <= tag8;
            dv9  <= dv8;
            px9  <= pxs9;
            py9  <= pys9;
        end
    end

    // ---- R10：像素坐标（floor 除法 = 算术右移 4）与 valid 比较 ----
    wire logic signed [63:0] pxi10, pyi10;                 // 像素坐标
    assign pxi10 = px9 >>> 4;
    assign pyi10 = py9 >>> 4;

    wire logic signed [63:0] width10, height10;
    assign width10  = $signed({52'd0, cam_width});
    assign height10 = $signed({52'd0, cam_height});

    wire logic valid10;
    assign valid10 = dv9 && (pxi10 >= 64'sd0) && (pxi10 < width10)
                         && (pyi10 >= 64'sd0) && (pyi10 < height10);

    logic             v10;
    logic [TW-1:0]    tag10;
    logic             dv10;
    logic             vpx10;
    logic signed [63:0] px10, py10;

    always_ff @(posedge clk) begin
        if (rst) begin
            v10 <= 1'b0;
        end else if (en) begin
            v10  <= v9;
            tag10 <= tag9;
            dv10 <= dv9;
            vpx10 <= valid10;
            px10 <= px9;
            py10 <= py9;
        end
    end

    // ---- R11：输出寄存器 ----
    logic v11;

    always_ff @(posedge clk) begin
        if (rst) begin
            v11 <= 1'b0;
        end else if (en) begin
            v11        <= v10;
            m_tag      <= tag10;
            m_px_sub   <= px10;
            m_py_sub   <= py10;
            m_valid_px <= vpx10;
            m_dvalid   <= dv10;
        end
    end

    assign m_valid = v11;

endmodule
`default_nettype wire
