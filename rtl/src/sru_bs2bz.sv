`default_nettype none
// B 样条 -> Bézier 基变换：每片 4x4x3 个视图空间控制点 P[a][b][c]，逐分量算
//     pc = M * P * M^T
// M = BS2BZ_INT（sru.core.patch.BS2BZ_INT）：
//     [[1,4,1,0],
//      [0,4,2,0],
//      [0,2,4,0],
//      [0,1,4,1]]
// 先沿 a：E[i][b][c] = sum_a M[i][a] * P[a][b][c]；
// 再沿 b：pc[i][j][c] = sum_b M[j][b] * E[i][b][c]。
// 金模型 sru.core.fill.prepare / golden 里是 bspline_to_bezier_int(P * 36)：
// 乘 36 再整除 36 抵消，结果就是 M * P * M^T（放大 36 倍的 Bézier 控制点）。
// s_bspline = 0 时输入已经是 Bézier 控制点：原样符号扩展到 CW 位输出。
//
// 系数只有 1、2、4：只用移位和加法，没有乘法器。
// 中间和 IW = 40 位有符号：|P| < 2^31，每行系数和 6，两遍放大 36 倍 < 2^36，
// 40 位留有余量。输出按 CW 位有符号（默认 48 位，CW >= 32）。
//
// 两级流水线（沿 a、沿 b 各一级），每级一拍，II = 1，全局使能 adv = !m_valid || m_ready。
// 第 1 级同时寄存原始 P，s_bspline = 0 时在第 2 级原样输出。
// 握手：valid 拉高后保持到握手、数据不变；valid 不组合依赖 ready；
// 同步高有效复位；没有上电初值。

module sru_bs2bz #(parameter int TW = 32, parameter int CW = 48) (
    input  wire logic               clk,
    input  wire logic               rst,
    input  wire logic               s_valid,
    output logic                    s_ready,
    input  wire logic [TW-1:0]      s_tag,
    input  wire logic               s_bspline,   // 1 = 输入是 B 样条控制点，做变换；0 = 输入已是 Bézier，原样符号扩展输出
    input  wire logic [48*32-1:0]   s_p,         // P[a][b][c] 在 [((a*4 + b)*3 + c)*32 +: 32]，32 位有符号
    output logic                    m_valid,
    input  wire logic               m_ready,
    output logic [TW-1:0]           m_tag,
    output logic [48*CW-1:0]        m_pc         // pc[a][b][c] 在 [((a*4 + b)*3 + c)*CW +: CW]，CW 位有符号
);

    localparam int IW = 40;          // 中间和位宽（有符号）

    // 32 位有符号 -> IW 位有符号
    function automatic logic signed [IW-1:0] sext32(input logic signed [31:0] x);
        return {{(IW-32){x[31]}}, x};
    endfunction

    // ---------------------------------------------------------------- 输入字段

    logic signed [31:0] p_in [4][4][3];

    always_comb begin
        for (int a = 0; a < 4; a++) begin
            for (int b = 0; b < 4; b++) begin
                for (int c = 0; c < 3; c++) begin
                    p_in[a][b][c] = s_p[((a*4 + b)*3 + c)*32 +: 32];
                end
            end
        end
    end

    // ---------------------------------------------------------------- 第 1 级：沿 a

    // E[0] = P0 + 4*P1 +   P2
    // E[1] =      4*P1 + 2*P2
    // E[2] =      2*P1 + 4*P2
    // E[3] =   P1 + 4*P2 + P3
    // 4x = x <<< 2，2x = x <<< 1；没有乘法器。
    logic signed [IW-1:0] e_c [4][4][3];

    always_comb begin
        for (int b = 0; b < 4; b++) begin
            for (int c = 0; c < 3; c++) begin
                logic signed [IW-1:0] p0, p1, p2, p3;

                p0 = sext32(p_in[0][b][c]);
                p1 = sext32(p_in[1][b][c]);
                p2 = sext32(p_in[2][b][c]);
                p3 = sext32(p_in[3][b][c]);

                e_c[0][b][c] = p0 + (p1 <<< 2) + p2;
                e_c[1][b][c] =      (p1 <<< 2) + (p2 <<< 1);
                e_c[2][b][c] =      (p1 <<< 1) + (p2 <<< 2);
                e_c[3][b][c] = p1  + (p2 <<< 2) + p3;
            end
        end
    end

    logic                       q1_valid;
    logic [TW-1:0]              q1_tag;
    logic                       q1_bspline;
    logic signed [IW-1:0]       q1_e  [4][4][3];
    logic signed [IW-1:0]       q1_p  [4][4][3];   // 原样输出的 P（符号扩展后）

    // ---------------------------------------------------------------- 第 2 级：沿 b

    // pc[i][0][c] = E[i][0] + 4*E[i][1] +   E[i][2]
    // pc[i][1][c] =          4*E[i][1] + 2*E[i][2]
    // pc[i][2][c] =          2*E[i][1] + 4*E[i][2]
    // pc[i][3][c] =   E[i][1] + 4*E[i][2] + E[i][3]
    logic signed [IW-1:0] pc_c [4][4][3];

    always_comb begin
        for (int i = 0; i < 4; i++) begin
            for (int c = 0; c < 3; c++) begin
                logic signed [IW-1:0] e0, e1, e2, e3;

                e0 = q1_e[i][0][c];
                e1 = q1_e[i][1][c];
                e2 = q1_e[i][2][c];
                e3 = q1_e[i][3][c];

                pc_c[i][0][c] = e0 + (e1 <<< 2) + e2;
                pc_c[i][1][c] =      (e1 <<< 2) + (e2 <<< 1);
                pc_c[i][2][c] =      (e1 <<< 1) + (e2 <<< 2);
                pc_c[i][3][c] = e1  + (e2 <<< 2) + e3;
            end
        end
    end

    logic                       q2_valid;
    logic [TW-1:0]              q2_tag;
    logic signed [CW-1:0]       q2_pc [4][4][3];

    // ---------------------------------------------------------------- 握手与流水线

    wire logic adv;

    assign m_valid = q2_valid;
    assign adv     = !q2_valid || m_ready;   // 整条流水线一起前进（没有内部反压）
    assign s_ready = !rst && adv;
    assign m_tag   = q2_tag;

    always_ff @(posedge clk) begin
        if (rst) begin
            q1_valid   <= 1'b0;
            q1_tag     <= '0;
            q1_bspline <= 1'b0;
            q2_valid   <= 1'b0;
            q2_tag     <= '0;
        end else if (adv) begin
            q1_valid   <= s_valid;
            q1_tag     <= s_tag;
            q1_bspline <= s_bspline;
            q2_valid   <= q1_valid;
            q2_tag     <= q1_tag;

            for (int a = 0; a < 4; a++) begin
                for (int b = 0; b < 4; b++) begin
                    for (int c = 0; c < 3; c++) begin
                        q1_e[a][b][c] <= e_c[a][b][c];
                        q1_p[a][b][c] <= sext32(p_in[a][b][c]);
                        // CW 位有符号；signed 赋值按符号扩展
                        q2_pc[a][b][c] <= q1_bspline ? pc_c[a][b][c] : q1_p[a][b][c];
                    end
                end
            end
        end
    end

    // m_pc 的排法同 s_p：Q[a][b][c] 在 [((a*4 + b)*3 + c)*CW +: CW]。
    genvar ga, gb, gc;
    generate
        for (ga = 0; ga < 4; ga++) begin : g_out_a
            for (gb = 0; gb < 4; gb++) begin : g_out_b
                for (gc = 0; gc < 3; gc++) begin : g_out_c
                    assign m_pc[((ga*4 + gb)*3 + gc)*CW +: CW] = q2_pc[ga][gb][gc];
                end
            end
        end
    endgenerate

endmodule
`default_nettype wire
