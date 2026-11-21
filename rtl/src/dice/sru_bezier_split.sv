`default_nettype none
// Bézier 子片对半拆分：用 de Casteljau 在 t = 1/2 处沿 u（axis = 0）或沿 v（axis = 1）
// 把一片 4x4x3 的整数 Bézier 控制点拆成 left / right 两片。逐位对齐金模型
// sru.core.patch.split_bezier_ctrl(ctrl, axis)。
//
// 沿拆分方向的一组 4 个控制点 P0..P3（axis = 0 时固定 b、c，a = 0..3；axis = 1 时固定 a、c，
// b = 0..3）：
//   L0 = P0
//   L1 = rdiv(P0 + P1, 2)
//   L2 = rdiv(P0 + 2*P1 + P2, 4)
//   L3 = rdiv(P0 + 3*P1 + 3*P2 + P3, 8)
//   R0 = L3
//   R1 = rdiv(P1 + 2*P2 + P3, 4)
//   R2 = rdiv(P2 + P3, 2)
//   R3 = P3
// rdiv(x, den) 是四舍五入、半数远离零：den = 2^k，x >= 0 时 (x + 2^(k-1)) >> k，
// x < 0 时 -((-x + 2^(k-1)) >> k)。金模型 _round_div_int 用的就是这一条。
//
// 位宽：中间和用 CW+4 位有符号。最坏情况 P0 + 3*P1 + 3*P2 + P3 的绝对值 < 8*2^(CW-1)
// = 2^(CW+2)，留一位余量。结果截回 CW 位（金模型保证拆分后的控制点不越界）。
// 常数乘法只用移位和加减：2x = x <<< 1，3x = 2x + x；没有乘法器，也没有除法器（除数只在
// 舍入那一行出现，是常量 2/4/8）。
//
// 两级流水线，每级一拍，II = 1，级间用全局使能 adv = !m_valid || m_ready 前进：
//   1) 按 axis 选出每组的 P0..P3，算出 5 个分子（P0+P1、P0+2P1+P2、P0+3P1+3P2+P3、
//      P1+2P2+P3、P2+P3），同时寄存 P0、P3 与 axis；
//   2) 舍入并写回 left / right 的 48 个位置。
// 一个子片 2 拍延迟，下游一直 ready 时每拍收一片。
// 握手：valid 拉高后保持到握手，数据不变；valid 不组合依赖 ready；同步高有效复位；没有上电初值。

module sru_bezier_split #(parameter int TW = 32, parameter int CW = 48) (
    input  wire logic               clk,
    input  wire logic               rst,
    // 上游：每次拆分一条
    input  wire logic               s_valid,
    output logic                    s_ready,
    input  wire logic [TW-1:0]      s_tag,     // 原样带到输出（记录号等）
    input  wire logic               s_axis,    // 0 = 沿 u 拆，1 = 沿 v 拆
    input  wire logic [48*CW-1:0]   s_ctrl,    // P[a][b][c]，CW 位有符号
    // 下游
    output logic                    m_valid,
    input  wire logic               m_ready,
    output logic [TW-1:0]           m_tag,
    output logic [48*CW-1:0]        m_left,    // 排法同 s_ctrl
    output logic [48*CW-1:0]        m_right
);

    // 中间和位宽：CW 位有符号的最坏 8 倍和还要留一位符号余量。
    localparam int SUM_W = CW + 4;

    // ---------------------------------------------------------------- 分组

    // 12 组 = (outer 0..3) x (c 0..2)。outer 是拆分方向之外的另一个参数：
    // axis = 0 时是 b，axis = 1 时是 a。p_sel[g][j] 是第 g 组沿拆分方向的第 j 个控制点。
    logic signed [CW-1:0] p_sel [12][4];

    always_comb begin
        int outer, c;
        for (int g = 0; g < 12; g++) begin
            outer = g / 3;
            c     = g % 3;
            for (int j = 0; j < 4; j++) begin
                if (s_axis) begin
                    // 沿 v 拆：固定 a = outer、c，b = j
                    p_sel[g][j] = s_ctrl[((outer*4 + j)*3 + c)*CW +: CW];
                end else begin
                    // 沿 u 拆：固定 b = outer、c，a = j
                    p_sel[g][j] = s_ctrl[((j*4 + outer)*3 + c)*CW +: CW];
                end
            end
        end
    end

    // CW 位有符号 -> SUM_W 位有符号
    function automatic logic signed [SUM_W-1:0] ext(
        input logic signed [CW-1:0] x
    );
        return {{(SUM_W-CW){x[CW-1]}}, x};
    endfunction

    // ---------------------------------------------------------------- 第 1 级：分子

    // num_a = P0 + P1；num_b = P0 + 2*P1 + P2；num_c = P0 + 3*P1 + 3*P2 + P3；
    // num_d = P1 + 2*P2 + P3；num_e = P2 + P3。3x = 2x + x，只用移位和加减。
    logic signed [SUM_W-1:0] num_a [12];
    logic signed [SUM_W-1:0] num_b [12];
    logic signed [SUM_W-1:0] num_c [12];
    logic signed [SUM_W-1:0] num_d [12];
    logic signed [SUM_W-1:0] num_e [12];

    always_comb begin
        logic signed [SUM_W-1:0] p0, p1, p2, p3;
        for (int g = 0; g < 12; g++) begin
            p0 = ext(p_sel[g][0]);
            p1 = ext(p_sel[g][1]);
            p2 = ext(p_sel[g][2]);
            p3 = ext(p_sel[g][3]);
            num_a[g] = p0 + p1;
            num_b[g] = p0 + (p1 <<< 1) + p2;
            num_c[g] = p0 + (p1 + (p1 <<< 1)) + (p2 + (p2 <<< 1)) + p3;
            num_d[g] = p1 + (p2 <<< 1) + p3;
            num_e[g] = p2 + p3;
        end
    end

    // ---------------------------------------------------------------- 流水线寄存器

    logic                       q1_valid;
    logic                       q1_axis;
    logic [TW-1:0]              q1_tag;
    logic signed [CW-1:0]       q1_p0 [12];
    logic signed [CW-1:0]       q1_p3 [12];
    logic signed [SUM_W-1:0]    q1_num_a [12];
    logic signed [SUM_W-1:0]    q1_num_b [12];
    logic signed [SUM_W-1:0]    q1_num_c [12];
    logic signed [SUM_W-1:0]    q1_num_d [12];
    logic signed [SUM_W-1:0]    q1_num_e [12];

    logic                       q2_valid;
    logic [TW-1:0]              q2_tag;
    logic signed [CW-1:0]       q2_left [4][4][3];
    logic signed [CW-1:0]       q2_right [4][4][3];

    // ---------------------------------------------------------------- 第 2 级：舍入

    // 四舍五入、半数远离零的除法，den = 2^k（k = 1、2、3）。k 在调用处是常数，
    // 综合后就是常量移位；移位用 >>>（算术右移），负数先取反再移位。
    function automatic logic signed [CW-1:0] rdiv(
        input logic signed [SUM_W-1:0] x,
        input logic [1:0]              k
    );
        logic signed [SUM_W-1:0] half;
        half = SUM_W'(1) <<< (k - 2'd1);
        if (x >= 0) return (x + half) >>> k;
        return -((-x + half) >>> k);
    endfunction

    // 第 2 级的 left：j = 0 是 P0，1/2/3 分别是 num_a/2、num_b/4、num_c/8。
    function automatic logic signed [CW-1:0] left_val(
        input int                      j,
        input logic signed [SUM_W-1:0] a,
        input logic signed [SUM_W-1:0] b,
        input logic signed [SUM_W-1:0] c,
        input logic signed [CW-1:0]    p0
    );
        case (j)
            0:       return p0;
            1:       return rdiv(a, 2'd1);
            2:       return rdiv(b, 2'd2);
            default: return rdiv(c, 2'd3);
        endcase
    endfunction

    // 第 2 级的 right：j = 0 是 L3 = R0，1/2 是 num_d/4、num_e/2，3 是 P3。
    function automatic logic signed [CW-1:0] right_val(
        input int                      j,
        input logic signed [SUM_W-1:0] c,
        input logic signed [SUM_W-1:0] d,
        input logic signed [SUM_W-1:0] e,
        input logic signed [CW-1:0]    p3
    );
        case (j)
            0:       return rdiv(c, 2'd3);
            1:       return rdiv(d, 2'd2);
            2:       return rdiv(e, 2'd1);
            default: return p3;
        endcase
    endfunction

    // 第 2 级的组合结果：按第 1 级寄存的 axis 把每组的 4 个结果放回 [a][b][c]。
    logic signed [CW-1:0] l_c [4][4][3];
    logic signed [CW-1:0] r_c [4][4][3];

    always_comb begin
        int outer, c;
        for (int g = 0; g < 12; g++) begin
            outer = g / 3;
            c     = g % 3;
            for (int j = 0; j < 4; j++) begin
                if (q1_axis) begin
                    // 沿 v 拆：结果放在 [a = outer][b = j][c]
                    l_c[outer][j][c] = left_val(j, q1_num_a[g], q1_num_b[g], q1_num_c[g], q1_p0[g]);
                    r_c[outer][j][c] = right_val(j, q1_num_c[g], q1_num_d[g], q1_num_e[g], q1_p3[g]);
                end else begin
                    // 沿 u 拆：结果放在 [a = j][b = outer][c]
                    l_c[j][outer][c] = left_val(j, q1_num_a[g], q1_num_b[g], q1_num_c[g], q1_p0[g]);
                    r_c[j][outer][c] = right_val(j, q1_num_c[g], q1_num_d[g], q1_num_e[g], q1_p3[g]);
                end
            end
        end
    end

    // ---------------------------------------------------------------- 握手与流水线

    wire logic adv;

    assign m_valid = q2_valid;
    assign adv     = !q2_valid || m_ready;   // 整条流水线一起前进（没有内部反压）
    assign s_ready = !rst && adv;
    assign m_tag   = q2_tag;

    always_ff @(posedge clk) begin
        if (rst) begin
            q1_valid <= 1'b0;
            q1_axis  <= 1'b0;
            q1_tag   <= '0;
            q2_valid <= 1'b0;
            q2_tag   <= '0;
        end else if (adv) begin
            q1_valid <= s_valid;
            q1_axis  <= s_axis;
            q1_tag   <= s_tag;
            q2_valid <= q1_valid;
            q2_tag   <= q1_tag;

            for (int g = 0; g < 12; g++) begin
                q1_p0[g]    <= p_sel[g][0];
                q1_p3[g]    <= p_sel[g][3];
                q1_num_a[g] <= num_a[g];
                q1_num_b[g] <= num_b[g];
                q1_num_c[g] <= num_c[g];
                q1_num_d[g] <= num_d[g];
                q1_num_e[g] <= num_e[g];
            end

            for (int a = 0; a < 4; a++) begin
                for (int b = 0; b < 4; b++) begin
                    for (int c = 0; c < 3; c++) begin
                        q2_left[a][b][c]  <= l_c[a][b][c];
                        q2_right[a][b][c] <= r_c[a][b][c];
                    end
                end
            end
        end
    end

    // m_left / m_right 的排法同 s_ctrl：Q[a][b][c] 在 [((a*4 + b)*3 + c)*CW +: CW]。
    genvar ga, gb, gc;
    generate
        for (ga = 0; ga < 4; ga++) begin : g_out_a
            for (gb = 0; gb < 4; gb++) begin : g_out_b
                for (gc = 0; gc < 3; gc++) begin : g_out_c
                    assign m_left[((ga*4 + gb)*3 + gc)*CW +: CW]  = q2_left[ga][gb][gc];
                    assign m_right[((ga*4 + gb)*3 + gc)*CW +: CW] = q2_right[ga][gb][gc];
                end
            end
        end
    endgenerate

endmodule
`default_nettype wire
