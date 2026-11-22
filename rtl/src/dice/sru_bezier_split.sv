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
// 常数乘法只用移位和加减：2x = x <<< 1，3x = x + (x <<< 1)；没有乘法器，也没有除法器
// （除数只在舍入那一行出现，是常量 2/4/8）。
//
// 五级流水线，每级一拍，II = 1，级间用全局使能 adv = !m_valid || m_ready 前进。
// 级间最多一层 CW+4 位的加法（或比较 / 二选一），一层的具体内容写在各段注释里：
//   I0 输入寄存：锁存 s_ctrl / s_axis / s_tag。状态机（sru_patch_split 里由 dec_su /
//      dec_sv / state 选出 s_ctrl 与 s_axis）到拆分单元的这一段因此只到 I0 的寄存器，
//      不再与求和串在一起。
//   N1 一级和：按 axis_r 选出每组的 P0..P3，算 a = P0+P1、e = P2+P3、b0 = P0+P2、
//      d0 = P1+P3、t = P1+P2、u = P0+P3；同时寄存 P0、P3（直通到输出）与 2*P1、2*P2。
//   N2 二级和 + 两处舍入：num_b = b0 + 2*P1、num_d = d0 + 2*P2、w = t + 2*t（= 3t）、
//      ra = rdiv(a, 2)、re = rdiv(e, 2)；u、P0、P3、ra、re 往下带。
//   N3 三级和 + 两处舍入：num_c = u + w、rb = rdiv(num_b, 4)、rd = rdiv(num_d, 4)；
//      ra、re、P0、P3 往下带。
//   N4 第四级（num_c 的舍入）+ 装配：rc = rdiv(num_c, 8)，把 8 个结果按 axis3 放回
//      [a][b][c]，写左 / 右两片输出寄存器。
// 一个子片 5 拍延迟，下游一直 ready 时每拍收一片。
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

    // 组数：(outer 0..3) x (c 0..2)。outer 是拆分方向之外的另一个参数：
    // axis = 0 时是 b，axis = 1 时是 a。每组沿拆分方向有 4 个控制点。
    localparam int NG = 12;

    // ---------------------------------------------------------------- I0：输入寄存

    logic [48*CW-1:0] ctrl_r;
    logic             axis_r;
    logic [TW-1:0]    tag_r;
    logic             v0;

    // ---------------------------------------------------------------- 第 1 级：分组与一级和

    // 从 ctrl_r 按 axis_r 选出每组的 P0..P3（一层二选一，不含算术）。
    logic signed [CW-1:0] p_sel [NG][4];

    always_comb begin
        int outer, cc;
        for (int g = 0; g < NG; g++) begin
            outer = g / 3;
            cc    = g % 3;
            for (int j = 0; j < 4; j++) begin
                if (axis_r) begin
                    // 沿 v 拆：固定 a = outer、c，b = j
                    p_sel[g][j] = ctrl_r[((outer*4 + j)*3 + cc)*CW +: CW];
                end else begin
                    // 沿 u 拆：固定 b = outer、c，a = j
                    p_sel[g][j] = ctrl_r[((j*4 + outer)*3 + cc)*CW +: CW];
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

    logic signed [SUM_W-1:0] n1_a   [NG];   // P0 + P1
    logic signed [SUM_W-1:0] n1_e   [NG];   // P2 + P3
    logic signed [SUM_W-1:0] n1_b0  [NG];   // P0 + P2
    logic signed [SUM_W-1:0] n1_d0  [NG];   // P1 + P3
    logic signed [SUM_W-1:0] n1_t   [NG];   // P1 + P2
    logic signed [SUM_W-1:0] n1_u   [NG];   // P0 + P3
    logic signed [CW-1:0]    n1_p0  [NG];   // 直通 L0
    logic signed [CW-1:0]    n1_p3  [NG];   // 直通 R3
    logic signed [SUM_W-1:0] n1_p1x2[NG];   // 2*P1（只是移位）
    logic signed [SUM_W-1:0] n1_p2x2[NG];   // 2*P2

    // ---------------------------------------------------------------- 第 2 级：二级和 + 2 处舍入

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

    logic signed [SUM_W-1:0] n2_numb[NG];   // P0 + 2*P1 + P2
    logic signed [SUM_W-1:0] n2_numd[NG];   // P1 + 2*P2 + P3
    logic signed [SUM_W-1:0] n2_w   [NG];   // 3*(P1 + P2)
    logic signed [SUM_W-1:0] n2_u   [NG];   // P0 + P3，往下带
    logic signed [CW-1:0]    n2_ra  [NG];   // rdiv(P0 + P1, 2)
    logic signed [CW-1:0]    n2_re  [NG];   // rdiv(P2 + P3, 2)
    logic signed [CW-1:0]    n2_p0  [NG];
    logic signed [CW-1:0]    n2_p3  [NG];

    // ---------------------------------------------------------------- 第 3 级：三级和 + 2 处舍入

    logic signed [SUM_W-1:0] n3_numc[NG];   // P0 + 3*P1 + 3*P2 + P3
    logic signed [CW-1:0]    n3_rb  [NG];   // rdiv(numb, 4)
    logic signed [CW-1:0]    n3_rd  [NG];   // rdiv(numd, 4)
    logic signed [CW-1:0]    n3_ra  [NG];
    logic signed [CW-1:0]    n3_re  [NG];
    logic signed [CW-1:0]    n3_p0  [NG];
    logic signed [CW-1:0]    n3_p3  [NG];

    // 轴与 tag 随流水线走
    logic          axis1, axis2, axis3;
    logic [TW-1:0] tag1, tag2, tag3;
    logic          v1, v2, v3;

    // ---------------------------------------------------------------- 第 4 级：装配

    logic signed [CW-1:0] rc_w [NG];        // rdiv(num_c, 8)
    logic signed [CW-1:0] l_w  [4][4][3];
    logic signed [CW-1:0] r_w  [4][4][3];

    always_comb begin
        int outer, cc;
        for (int g = 0; g < NG; g++) rc_w[g] = rdiv(n3_numc[g], 2'd3);
        for (int g = 0; g < NG; g++) begin
            outer = g / 3;
            cc    = g % 3;
            if (axis3) begin
                // 沿 v 拆：结果放在 [a = outer][b = j][c]
                l_w[outer][0][cc] = n3_p0[g];
                l_w[outer][1][cc] = n3_ra[g];
                l_w[outer][2][cc] = n3_rb[g];
                l_w[outer][3][cc] = rc_w[g];
                r_w[outer][0][cc] = rc_w[g];
                r_w[outer][1][cc] = n3_rd[g];
                r_w[outer][2][cc] = n3_re[g];
                r_w[outer][3][cc] = n3_p3[g];
            end else begin
                // 沿 u 拆：结果放在 [a = j][b = outer][c]
                l_w[0][outer][cc] = n3_p0[g];
                l_w[1][outer][cc] = n3_ra[g];
                l_w[2][outer][cc] = n3_rb[g];
                l_w[3][outer][cc] = rc_w[g];
                r_w[0][outer][cc] = rc_w[g];
                r_w[1][outer][cc] = n3_rd[g];
                r_w[2][outer][cc] = n3_re[g];
                r_w[3][outer][cc] = n3_p3[g];
            end
        end
    end

    // 输出寄存器（左 / 右两片）
    logic signed [CW-1:0] q_left [4][4][3];
    logic signed [CW-1:0] q_right [4][4][3];
    logic [TW-1:0]        q_tag;
    logic                 q_valid;

    // ---------------------------------------------------------------- 握手与流水线

    wire logic adv;

    assign m_valid = q_valid;
    assign adv     = !q_valid || m_ready;   // 整条流水线一起前进（没有内部反压）
    assign s_ready = !rst && adv;
    assign m_tag   = q_tag;

    always_ff @(posedge clk) begin
        if (rst) begin
            v0      <= 1'b0;
            v1      <= 1'b0;
            v2      <= 1'b0;
            v3      <= 1'b0;
            q_valid <= 1'b0;
            axis_r  <= 1'b0;
            axis1   <= 1'b0;
            axis2   <= 1'b0;
            axis3   <= 1'b0;
            tag_r   <= '0;
            tag1    <= '0;
            tag2    <= '0;
            tag3    <= '0;
            q_tag   <= '0;
        end else if (adv) begin
            // I0：输入寄存
            v0     <= s_valid;
            axis_r <= s_axis;
            tag_r  <= s_tag;
            ctrl_r <= s_ctrl;

            // N1：一级和
            v1    <= v0;
            axis1 <= axis_r;
            tag1  <= tag_r;
            for (int g = 0; g < NG; g++) begin
                n1_a[g]    <= ext(p_sel[g][0]) + ext(p_sel[g][1]);
                n1_e[g]    <= ext(p_sel[g][2]) + ext(p_sel[g][3]);
                n1_b0[g]   <= ext(p_sel[g][0]) + ext(p_sel[g][2]);
                n1_d0[g]   <= ext(p_sel[g][1]) + ext(p_sel[g][3]);
                n1_t[g]    <= ext(p_sel[g][1]) + ext(p_sel[g][2]);
                n1_u[g]    <= ext(p_sel[g][0]) + ext(p_sel[g][3]);
                n1_p0[g]   <= p_sel[g][0];
                n1_p3[g]   <= p_sel[g][3];
                n1_p1x2[g] <= ext(p_sel[g][1]) <<< 1;
                n1_p2x2[g] <= ext(p_sel[g][2]) <<< 1;
            end

            // N2：二级和 + rdiv(·, 2)
            v2    <= v1;
            axis2 <= axis1;
            tag2  <= tag1;
            for (int g = 0; g < NG; g++) begin
                n2_numb[g] <= n1_b0[g] + n1_p1x2[g];
                n2_numd[g] <= n1_d0[g] + n1_p2x2[g];
                n2_w[g]    <= n1_t[g] + (n1_t[g] <<< 1);
                n2_u[g]    <= n1_u[g];
                n2_ra[g]   <= rdiv(n1_a[g], 2'd1);
                n2_re[g]   <= rdiv(n1_e[g], 2'd1);
                n2_p0[g]   <= n1_p0[g];
                n2_p3[g]   <= n1_p3[g];
            end

            // N3：三级和 + rdiv(·, 4)
            v3    <= v2;
            axis3 <= axis2;
            tag3  <= tag2;
            for (int g = 0; g < NG; g++) begin
                n3_numc[g] <= n2_u[g] + n2_w[g];
                n3_rb[g]   <= rdiv(n2_numb[g], 2'd2);
                n3_rd[g]   <= rdiv(n2_numd[g], 2'd2);
                n3_ra[g]   <= n2_ra[g];
                n3_re[g]   <= n2_re[g];
                n3_p0[g]   <= n2_p0[g];
                n3_p3[g]   <= n2_p3[g];
            end

            // N4：rdiv(num_c, 8) 与装配
            q_valid <= v3;
            q_tag   <= tag3;
            for (int a = 0; a < 4; a++) begin
                for (int b = 0; b < 4; b++) begin
                    for (int c = 0; c < 3; c++) begin
                        q_left[a][b][c]  <= l_w[a][b][c];
                        q_right[a][b][c] <= r_w[a][b][c];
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
                    assign m_left[((ga*4 + gb)*3 + gc)*CW +: CW]  = q_left[ga][gb][gc];
                    assign m_right[((ga*4 + gb)*3 + gc)*CW +: CW] = q_right[ga][gb][gc];
                end
            end
        end
    endgenerate

endmodule
`default_nettype wire
