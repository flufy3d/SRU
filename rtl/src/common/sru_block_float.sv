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
// 流水线 2 级、II = 1：
//   S1  求位长、移位量，寄存原始分量；
//   S2  做舍入右移，输出 17 位有符号。
// 两级共用一个使能 = m_ready：m_ready = 1 时每级都推进（valid 逐级寄存，s_ready = m_ready），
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

    // ---- 三分量、绝对值、位长、移位量（S1 的组合部分） ----
    wire logic signed [W-1:0] vx_in, vy_in, vz_in;
    assign vx_in = s_v[0   +: W];
    assign vy_in = s_v[W   +: W];
    assign vz_in = s_v[2*W +: W];

    // 绝对值（W 位无符号；对 -2^(W-1) 的补码取负仍得到 2^(W-1) 的位型）。
    wire logic [W-1:0] ax, ay, az;
    assign ax = vx_in[W-1] ? (~vx_in + W'(1)) : vx_in;
    assign ay = vy_in[W-1] ? (~vy_in + W'(1)) : vy_in;
    assign az = vz_in[W-1] ? (~vz_in + W'(1)) : vz_in;

    wire logic [W-1:0] maxmag;
    assign maxmag = (ax >= ay && ax >= az) ? ax : ((ay >= az) ? ay : az);

    logic [5:0] bl;                 // maxmag 的位长，0..W
    always_comb begin
        bl = 6'd0;
        for (int i = 0; i < W; i++) begin
            if (maxmag[i]) begin
                bl = 6'(i + 1);
            end
        end
    end

    // sh = clip(bitlen - 15, 0, 62)；W <= 52 时 bl - 15 <= 37，62 的上夹用不到。
    wire logic signed [7:0] sh_s;
    wire logic [5:0]        sh;
    assign sh_s = $signed({2'd0, bl}) - 8'sd15;
    assign sh   = sh_s[7] ? 6'd0 : ((sh_s > 8'sd62) ? 6'd62 : 6'(sh_s));

    // ---- S1 寄存器：原始分量 + 移位量 ----
    logic            v1;
    logic [TW-1:0]   tag1;
    logic signed [W-1:0] r1x, r1y, r1z;
    logic [5:0]      sh1;

    always_ff @(posedge clk) begin
        if (rst) begin
            v1 <= 1'b0;
        end else if (en) begin
            v1  <= s_valid;
            tag1 <= s_tag;
            r1x <= vx_in;
            r1y <= vy_in;
            r1z <= vz_in;
            sh1 <= sh;
        end
    end

    // ---- S2 的组合部分：舍入右移（先加 sign*2^(sh-1)，再算术右移） ----
    logic [W+1:0] half;             // 2^(sh-1)，sh = 0 时为 0
    always_comb begin
        half = {SW{1'b0}};
        if (sh1 != 6'd0) begin
            half = SW'(1) << (sh1 - 6'd1);
        end
    end

    wire logic signed [W+1:0] rx, ry, rz;
    assign rx = r1x[W-1] ? -$signed(half) : ((r1x == {W{1'b0}}) ? {SW{1'b0}} : $signed(half));
    assign ry = r1y[W-1] ? -$signed(half) : ((r1y == {W{1'b0}}) ? {SW{1'b0}} : $signed(half));
    assign rz = r1z[W-1] ? -$signed(half) : ((r1z == {W{1'b0}}) ? {SW{1'b0}} : $signed(half));

    // 符号扩展成 W+2 位有符号（先赋值给 signed 线网，再做加法，保证 >>> 是算术右移）。
    wire logic signed [W+1:0] ex, ey, ez;
    assign ex = {{2{r1x[W-1]}}, r1x};
    assign ey = {{2{r1y[W-1]}}, r1y};
    assign ez = {{2{r1z[W-1]}}, r1z};

    wire logic signed [W+1:0] sx, sy, sz;
    assign sx = ex + rx;
    assign sy = ey + ry;
    assign sz = ez + rz;

    // 算术右移后 |值| <= 32769，17 位有符号放得下（截断高位是精确的）。
    wire logic signed [16:0] bfx, bfy, bfz;
    assign bfx = sx >>> sh1;
    assign bfy = sy >>> sh1;
    assign bfz = sz >>> sh1;

    // ---- S2 寄存器：17 位有符号输出 ----
    logic            v2;
    logic [TW-1:0]   tag2;
    logic signed [16:0] o2x, o2y, o2z;

    always_ff @(posedge clk) begin
        if (rst) begin
            v2 <= 1'b0;
        end else if (en) begin
            v2   <= v1;
            tag2 <= tag1;
            o2x  <= bfx;
            o2y  <= bfy;
            o2z  <= bfz;
        end
    end

    // 输出直接来自寄存器。
    assign m_valid = v2;
    assign m_tag   = tag2;
    assign m_vx    = o2x;
    assign m_vy    = o2y;
    assign m_vz    = o2z;

endmodule
`default_nettype wire
