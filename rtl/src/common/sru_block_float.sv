`default_nettype none
// 块浮点截短：三分量整数向量 -> 16 有效位（含符号），逐位对齐金模型
// `sru.core.normal._block_float`（T = 16，`sru/core/normal.py`）。
//
// 对一个三分量向量 v（各分量 W 位有符号）：
//   maxabs = max(|v.x|, |v.y|, |v.z|)
//   sh     = clip(bitlen(maxabs) - 15, 0, 62)
//   sh == 0：原样输出
//   sh > 0 ：每个分量 c -> (c + sign(c) * 2^(sh-1)) >>> sh
// 右移是算术右移（向下取整），sign(0) = 0。注意这不是「半数远离零」：负分量
// 加上 -2^(sh-1) 再向下取整，和把绝对值舍入后取负差一（金模型如此，照抄）。
//
// 输出每个分量 17 位有符号：|out| 的上界是 2^15 + 1 = 32769。正侧最大
// (2^bl - 1 + 2^(sh-1)) >>> sh = 2^15（bl = sh + 15）；负侧
// (c - 2^(sh-1)) >>> sh 向下取整，最小 -32769。17 位有符号范围 [-65536, 65535]。
//
// 位宽（W <= 52）：bl <= 52、sh = bl - 15 <= 37（clip 到 62 的分支用不到）、
// half = 2^(sh-1) <= 2^36；|c| <= 2^(W-1)，和用 W+2 位（加 2^36 不会溢出 W 位有符号）。
//
// 流水线 5 级、II = 1（每级寄存器之间最多一层宽运算）：
//   S1  绝对值 |v.x| / |v.y| / |v.z|（有符号取负加一），同时寄存原始分量；
//   S2  maxabs = max(|v.x|, |v.y|, |v.z|)（两级比较）；
//   S3  位长 bitlen 与移位量 sh（优先级编码 + 窄减法）；
//   S4  half = 2^(sh-1)、按符号加减 half、加上分量（一次加法）；
//   S5  算术右移 sh，输出 17 位有符号。
// 各级共用一个使能 = m_ready：m_ready = 1 时每级都推进（valid 逐级寄存，s_ready = m_ready），
// 所以 II = 1、不攒数据。同步高有效复位，只复位 valid；没有上电初值。

module sru_block_float #(
    parameter int W  = 52,      // 输入分量位宽（有符号）
    parameter int TW = 32       // tag 位宽
) (
    input  wire logic             clk,
    input  wire logic             rst,
    // 上游
    input  wire logic             s_valid,
    output logic                  s_ready,
    input  wire logic [TW-1:0]    s_tag,
    input  wire logic [3*W-1:0]   s_v,       // {z, y, x}，各 W 位有符号
    // 下游
    output logic                  m_valid,
    input  wire logic             m_ready,
    output logic [TW-1:0]         m_tag,
    output logic signed [16:0]    m_vx,      // 17 位有符号，|值| <= 32769
    output logic signed [16:0]    m_vy,
    output logic signed [16:0]    m_vz
);

    localparam int SW = W + 2;      // 舍入和（|c| + 2^(sh-1)）的位宽

    // 整条流水线的推进条件（单独取名字说明它不是 valid 的函数）。
    wire logic en;
    assign en      = m_ready;
    assign s_ready = en;

    // ---- 三分量输入 ----
    wire logic signed [W-1:0] vx_in, vy_in, vz_in;
    assign vx_in = s_v[0   +: W];
    assign vy_in = s_v[W   +: W];
    assign vz_in = s_v[2*W +: W];

    // ---- S1：绝对值（W 位无符号；对 -2^(W-1) 的补码取负仍得到 2^(W-1) 的位型）----
    wire logic [W-1:0] ax_n, ay_n, az_n;
    assign ax_n = vx_in[W-1] ? (~vx_in + W'(1)) : vx_in;
    assign ay_n = vy_in[W-1] ? (~vy_in + W'(1)) : vy_in;
    assign az_n = vz_in[W-1] ? (~vz_in + W'(1)) : vz_in;

    logic            v1;
    logic [TW-1:0]   tag1;
    logic signed [W-1:0] r1x, r1y, r1z;
    logic [W-1:0]    a1x, a1y, a1z;

    // ---- S2：maxabs ----
    wire logic [W-1:0] maxmag_n;
    assign maxmag_n = (a1x >= a1y && a1x >= a1z) ? a1x : ((a1y >= a1z) ? a1y : a1z);

    logic            v2;
    logic [TW-1:0]   tag2;
    logic signed [W-1:0] r2x, r2y, r2z;
    logic [W-1:0]    maxmag2;

    // ---- S3：bitlen 与 sh ----
    logic [5:0] bl;
    always_comb begin
        bl = 6'd0;
        for (int i = 0; i < W; i++) begin
            if (maxmag2[i]) begin
                bl = 6'(i + 1);
            end
        end
    end

    // sh = clip(bitlen - 15, 0, 62)；W <= 52 时 bl - 15 <= 37，62 的上夹用不到。
    wire logic signed [7:0] sh_s;
    wire logic [5:0]        sh_n;
    assign sh_s = $signed({2'd0, bl}) - 8'sd15;
    assign sh_n = sh_s[7] ? 6'd0 : ((sh_s > 8'sd62) ? 6'd62 : 6'(sh_s));

    logic            v3;
    logic [TW-1:0]   tag3;
    logic signed [W-1:0] r3x, r3y, r3z;
    logic [5:0]      sh3;

    // ---- S4：half、按符号加减、加分量 ----
    // half = 2^(sh-1)，sh = 0 时为 0。
    wire logic [W+1:0] half_n;
    assign half_n = (sh3 == 6'd0) ? {SW{1'b0}} : (SW'(1) << (sh3 - 6'd1));

    wire logic signed [W+1:0] rx_n, ry_n, rz_n;
    assign rx_n = r3x[W-1] ? -$signed(half_n)
                            : ((r3x == {W{1'b0}}) ? {SW{1'b0}} : $signed(half_n));
    assign ry_n = r3y[W-1] ? -$signed(half_n)
                            : ((r3y == {W{1'b0}}) ? {SW{1'b0}} : $signed(half_n));
    assign rz_n = r3z[W-1] ? -$signed(half_n)
                            : ((r3z == {W{1'b0}}) ? {SW{1'b0}} : $signed(half_n));

    // 符号扩展成 W+2 位有符号（先赋值给 signed 线网，再做加法，保证 >>> 是算术右移）。
    wire logic signed [W+1:0] ex_n, ey_n, ez_n;
    assign ex_n = {{2{r3x[W-1]}}, r3x};
    assign ey_n = {{2{r3y[W-1]}}, r3y};
    assign ez_n = {{2{r3z[W-1]}}, r3z};

    wire logic signed [W+1:0] sx_n, sy_n, sz_n;
    assign sx_n = ex_n + rx_n;
    assign sy_n = ey_n + ry_n;
    assign sz_n = ez_n + rz_n;

    logic            v4;
    logic [TW-1:0]   tag4;
    logic signed [W+1:0] s4x, s4y, s4z;
    logic [5:0]      sh4;

    // ---- S5：算术右移，输出 17 位有符号 ----
    wire logic signed [16:0] bfx_n, bfy_n, bfz_n;
    assign bfx_n = s4x >>> sh4;
    assign bfy_n = s4y >>> sh4;
    assign bfz_n = s4z >>> sh4;

    logic            v5;
    logic [TW-1:0]   tag5;
    logic signed [16:0] o5x, o5y, o5z;

    always_ff @(posedge clk) begin
        if (rst) begin
            v1 <= 1'b0;
            v2 <= 1'b0;
            v3 <= 1'b0;
            v4 <= 1'b0;
            v5 <= 1'b0;
        end else if (en) begin
            v1   <= s_valid;
            tag1 <= s_tag;
            r1x  <= vx_in;
            r1y  <= vy_in;
            r1z  <= vz_in;
            a1x  <= ax_n;
            a1y  <= ay_n;
            a1z  <= az_n;

            v2   <= v1;
            tag2 <= tag1;
            r2x  <= r1x;
            r2y  <= r1y;
            r2z  <= r1z;
            maxmag2 <= maxmag_n;

            v3   <= v2;
            tag3 <= tag2;
            r3x  <= r2x;
            r3y  <= r2y;
            r3z  <= r2z;
            sh3  <= sh_n;

            v4   <= v3;
            tag4 <= tag3;
            s4x  <= sx_n;
            s4y  <= sy_n;
            s4z  <= sz_n;
            sh4  <= sh3;

            v5   <= v4;
            tag5 <= tag4;
            o5x  <= bfx_n;
            o5y  <= bfy_n;
            o5z  <= bfz_n;
        end
    end

    // 输出直接来自寄存器。
    assign m_valid = v5;
    assign m_tag   = tag5;
    assign m_vx    = o5x;
    assign m_vy    = o5y;
    assign m_vz    = o5z;

endmodule
`default_nettype wire
