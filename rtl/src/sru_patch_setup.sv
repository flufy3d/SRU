`default_nettype none
// 面片设置：一个子片的 16 个 Bézier 控制点（已减去局部原点）和两个方向的切分幂次 (ku, kv)
// -> 差分初值 d[i][j][c]，直接送给 sru_fd_dicer。逐位对齐金模型
// sru.core.patch.fd_init_state(rel, ku, kv, basis="bezier")。
//
// 金模型 d = (Mu @ P) @ Mv^T，Mu = fd_init_matrix(ku) @ BEZIER_M6，Mv 同理。它等价于先沿
// a（u）对每个 b 做一维变换 T_ku，再沿 b（v）对每个 i 做一维变换 T_kv。一维变换
// （输入 p0..p3，k 是该方向的幂次，输出 f, d1, d2, d3）：
//   a0 = 6*p0
//   a1 = 18*(p1 - p0)
//   a2 = 18*(p0 - 2*p1 + p2)
//   a3 = 6*(p3 - 3*p2 + 3*p1 - p0)
//   f  = a0 << (3*k)
//   d1 = (a1 << (2*k)) + (a2 << k) + a3
//   d2 = (a2 << (k+1)) + 6*a3
//   d3 = 6*a3
// 常数乘法只用移位加减：6x = 4x + 2x，18x = 16x + 2x，3x = 2x + x。
// 中间量 a0..a3 与 E 在移位之前比 48 位宽，统一用 64 位有符号；输出按 48 位截短
// （金模型保证最终 d 与递推寄存器都在 48 位有符号以内）。
//
// 四级流水线，每级一拍，级间用全局使能 adv = !m_valid || m_ready 前进：
//   1) 沿 a 算每个 (b,c) 的 a0..a3；2) 用 ku 算出 E[i][b][c]；
//   3) 沿 b 算每个 (i,c) 的 a0..a3；4) 用 kv 算出 d[i][j][c]。
// 一个子片 4 拍延迟，下游一直 ready 时每拍收一片。
// 握手：valid 拉高后保持到握手，数据不变；valid 不组合依赖 ready；同步高有效复位；没有上电初值。

module sru_patch_setup
    import sru_pkg::*;
#(parameter int TW = 32)                                 // 标签位宽（顶层串联时带局部原点与子片位置）
(
    input  wire logic                           clk,
    input  wire logic                           rst,
    // 上游：每个子片一条
    input  wire logic                           s_valid,
    output logic                                s_ready,
    input  wire logic [TW-1:0]                  s_tag,     // 原样带到输出（片号等）
    input  wire logic [2:0]                     s_ku,      // 1..4
    input  wire logic [2:0]                     s_kv,      // 1..4
    input  wire logic [48*48-1:0]               s_ctrl,    // P[a][b][c]，48 位有符号
    // 下游：接 sru_fd_dicer 的 s_*
    output logic                                m_valid,
    input  wire logic                           m_ready,
    output logic [TW-1:0]                       m_tag,
    output logic [2:0]                          m_ku,
    output logic [2:0]                          m_kv,
    output logic [48*DICER_REG_BITS-1:0]        m_d        // 排法与 sru_fd_dicer 的 s_d 相同
);

    // 中间量位宽：a0..a3 与 E 在移位前可能需要超过 48 位，用 64 位有符号。
    localparam int P_W = 64;

    // s_ctrl 的排法：P[a][b][c] 在 s_ctrl[((a*4 + b)*3 + c)*48 +: 48]，48 位有符号。
    wire logic signed [DICER_REG_BITS-1:0] p_in [4][4][3];

    genvar ga, gb, gc;
    generate
        for (ga = 0; ga < 4; ga++) begin : g_in_a
            for (gb = 0; gb < 4; gb++) begin : g_in_b
                for (gc = 0; gc < 3; gc++) begin : g_in_c
                    assign p_in[ga][gb][gc] =
                        s_ctrl[((ga*4 + gb)*3 + gc)*DICER_REG_BITS +: DICER_REG_BITS];
                end
            end
        end
    endgenerate

    // 48 位有符号 -> 64 位有符号
    function automatic logic signed [P_W-1:0] ext(
        input logic signed [DICER_REG_BITS-1:0] x
    );
        return {{(P_W-DICER_REG_BITS){x[DICER_REG_BITS-1]}}, x};
    endfunction

    // 6x = 4x + 2x
    function automatic logic signed [P_W-1:0] mul6(
        input logic signed [P_W-1:0] x
    );
        return (x <<< 2) + (x <<< 1);
    endfunction

    // 18x = 16x + 2x
    function automatic logic signed [P_W-1:0] mul18(
        input logic signed [P_W-1:0] x
    );
        return (x <<< 4) + (x <<< 1);
    endfunction

    // 一维变换的前半：4 个 Bézier 控制点 -> 6 倍幂基系数 a0..a3（还没乘 2^(3k)）。
    // 3x = 2x + x，只用移位和加减。
    function automatic void t_coeff(
        input  logic signed [P_W-1:0] p0,
        input  logic signed [P_W-1:0] p1,
        input  logic signed [P_W-1:0] p2,
        input  logic signed [P_W-1:0] p3,
        output logic signed [P_W-1:0] a0,
        output logic signed [P_W-1:0] a1,
        output logic signed [P_W-1:0] a2,
        output logic signed [P_W-1:0] a3
    );
        a0 = mul6(p0);
        a1 = mul18(p1 - p0);
        a2 = mul18(p0 - (p1 <<< 1) + p2);
        a3 = mul6(p3 - (p2 + (p2 <<< 1)) + (p1 + (p1 <<< 1)) - p0);
    endfunction

    // 一维变换的后半：a0..a3 -> (f, d1, d2, d3)，乘上 2^(3k)。sh1/sh2/sh3 是 k/2k/3k。
    function automatic void t_out(
        input  logic signed [P_W-1:0] a0,
        input  logic signed [P_W-1:0] a1,
        input  logic signed [P_W-1:0] a2,
        input  logic signed [P_W-1:0] a3,
        input  logic [3:0]            sh1,
        input  logic [3:0]            sh2,
        input  logic [3:0]            sh3,
        output logic signed [P_W-1:0] f,
        output logic signed [P_W-1:0] d1,
        output logic signed [P_W-1:0] d2,
        output logic signed [P_W-1:0] d3
    );
        f  = a0 <<< sh3;
        d1 = (a1 <<< sh2) + (a2 <<< sh1) + a3;
        d2 = (a2 <<< (sh1 + 4'd1)) + mul6(a3);
        d3 = mul6(a3);
    endfunction

    // ---------------------------------------------------------------- 第 1 级：沿 a 的前半变换

    // a_u[i][b][c]：第 1 级的组合结果，i = 0..3 对应 a0..a3
    logic signed [P_W-1:0] a_u [4][4][3];

    always_comb begin
        for (int b = 0; b < 4; b++) begin
            for (int c = 0; c < 3; c++) begin
                t_coeff(ext(p_in[0][b][c]), ext(p_in[1][b][c]),
                        ext(p_in[2][b][c]), ext(p_in[3][b][c]),
                        a_u[0][b][c], a_u[1][b][c], a_u[2][b][c], a_u[3][b][c]);
            end
        end
    end

    // ---------------------------------------------------------------- 流水线寄存器

    logic                       q1_valid, q2_valid, q3_valid, q4_valid;
    logic [TW-1:0]              q1_tag, q2_tag, q3_tag, q4_tag;
    logic [2:0]                 q1_ku, q1_kv, q2_ku, q2_kv, q3_ku, q3_kv, q4_ku, q4_kv;
    logic signed [P_W-1:0]      q1_a [4][4][3];   // [i][b][c]
    logic signed [P_W-1:0]      q2_e [4][4][3];   // [i][b][c]
    logic signed [P_W-1:0]      q3_a [4][4][3];   // [j][i][c]
    logic signed [DICER_REG_BITS-1:0] q4_d [4][4][3];  // [i][j][c]，48 位有符号

    // ---------------------------------------------------------------- 第 2 级：用 ku 算 E

    wire logic [3:0] u_sh1;   // k
    wire logic [3:0] u_sh2;   // 2k
    wire logic [3:0] u_sh3;   // 3k

    assign u_sh1 = {1'b0, q1_ku};
    assign u_sh2 = u_sh1 + u_sh1;
    assign u_sh3 = u_sh2 + u_sh1;

    // e_c[i][b][c]：第 2 级的组合结果
    logic signed [P_W-1:0] e_c [4][4][3];

    always_comb begin
        for (int b = 0; b < 4; b++) begin
            for (int c = 0; c < 3; c++) begin
                t_out(q1_a[0][b][c], q1_a[1][b][c], q1_a[2][b][c], q1_a[3][b][c],
                      u_sh1, u_sh2, u_sh3,
                      e_c[0][b][c], e_c[1][b][c], e_c[2][b][c], e_c[3][b][c]);
            end
        end
    end

    // ---------------------------------------------------------------- 第 3 级：沿 b 的前半变换

    // 前半变换与幂次无关，第 3 级只要控制点。

    // a_v[j][i][c]：第 3 级的组合结果，注意第一维是 j（沿 b 的差分阶）
    logic signed [P_W-1:0] a_v [4][4][3];

    always_comb begin
        for (int i = 0; i < 4; i++) begin
            for (int c = 0; c < 3; c++) begin
                t_coeff(q2_e[i][0][c], q2_e[i][1][c], q2_e[i][2][c], q2_e[i][3][c],
                        a_v[0][i][c], a_v[1][i][c], a_v[2][i][c], a_v[3][i][c]);
            end
        end
    end

    // ---------------------------------------------------------------- 第 4 级：用 kv 算 d

    wire logic [3:0] v_sh1;   // k
    wire logic [3:0] v_sh2;   // 2k
    wire logic [3:0] v_sh3;   // 3k

    assign v_sh1 = {1'b0, q3_kv};
    assign v_sh2 = v_sh1 + v_sh1;
    assign v_sh3 = v_sh2 + v_sh1;

    // d_c[i][j][c]：第 4 级的组合结果，64 位（寄存器里截到 48 位）
    logic signed [P_W-1:0] d_c [4][4][3];

    always_comb begin
        for (int i = 0; i < 4; i++) begin
            for (int c = 0; c < 3; c++) begin
                t_out(q3_a[0][i][c], q3_a[1][i][c], q3_a[2][i][c], q3_a[3][i][c],
                      v_sh1, v_sh2, v_sh3,
                      d_c[i][0][c], d_c[i][1][c], d_c[i][2][c], d_c[i][3][c]);
            end
        end
    end

    // ---------------------------------------------------------------- 握手与流水线

    wire logic adv;

    assign m_valid = q4_valid;
    assign adv     = !q4_valid || m_ready;   // 整条流水线一起前进（没有内部反压）
    assign s_ready = !rst && adv;
    assign m_tag   = q4_tag;
    assign m_ku    = q4_ku;
    assign m_kv    = q4_kv;

    always_ff @(posedge clk) begin
        if (rst) begin
            q1_valid <= 1'b0;
            q2_valid <= 1'b0;
            q3_valid <= 1'b0;
            q4_valid <= 1'b0;
            q1_tag   <= '0;
            q1_ku    <= '0;
            q1_kv    <= '0;
            q2_tag   <= '0;
            q2_ku    <= '0;
            q2_kv    <= '0;
            q3_tag   <= '0;
            q3_ku    <= '0;
            q3_kv    <= '0;
            q4_tag   <= '0;
            q4_ku    <= '0;
            q4_kv    <= '0;
        end else if (adv) begin
            q1_valid <= s_valid;
            q1_tag   <= s_tag;
            q1_ku    <= s_ku;
            q1_kv    <= s_kv;
            q2_valid <= q1_valid;
            q2_tag   <= q1_tag;
            q2_ku    <= q1_ku;
            q2_kv    <= q1_kv;
            q3_valid <= q2_valid;
            q3_tag   <= q2_tag;
            q3_ku    <= q2_ku;
            q3_kv    <= q2_kv;
            q4_valid <= q3_valid;
            q4_tag   <= q3_tag;
            q4_ku    <= q3_ku;
            q4_kv    <= q3_kv;

            for (int i = 0; i < 4; i++) begin
                for (int b = 0; b < 4; b++) begin
                    for (int c = 0; c < 3; c++) begin
                        q1_a[i][b][c] <= a_u[i][b][c];
                        q2_e[i][b][c] <= e_c[i][b][c];
                    end
                end
            end
            for (int j = 0; j < 4; j++) begin
                for (int i = 0; i < 4; i++) begin
                    for (int c = 0; c < 3; c++) begin
                        q3_a[j][i][c] <= a_v[j][i][c];
                    end
                end
            end
            for (int i = 0; i < 4; i++) begin
                for (int j = 0; j < 4; j++) begin
                    for (int c = 0; c < 3; c++) begin
                        // 截到 48 位有符号（金模型保证不越界，这里只丢高位）
                        q4_d[i][j][c] <= d_c[i][j][c][DICER_REG_BITS-1:0];
                    end
                end
            end
        end
    end

    // m_d 的排法：d[i][j][c] 在 m_d[((i*4 + j)*3 + c)*48 +: 48]，与 sru_fd_dicer 的 s_d 相同。
    genvar goi, goj, goc;
    generate
        for (goi = 0; goi < 4; goi++) begin : g_out_i
            for (goj = 0; goj < 4; goj++) begin : g_out_j
                for (goc = 0; goc < 3; goc++) begin : g_out_c
                    assign m_d[((goi*4 + goj)*3 + goc)*DICER_REG_BITS +: DICER_REG_BITS] =
                        q4_d[goi][goj][goc];
                end
            end
        end
    endgenerate

endmodule
`default_nettype wire
