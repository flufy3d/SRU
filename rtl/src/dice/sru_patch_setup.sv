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
// 为了每级只有一层加减，t_coeff 用相邻差：
//   d10 = p1 - p0，d21 = p2 - p1，d32 = p3 - p2
//   a1 = 18*d10，a2 = 18*(d21 - d10)，a3 = 6*((d32 - d21) - (d21 - d10))
// 与上面的式子逐项相同（整数加法的结合律）。
//
// 流水线 14 级，每级一拍，级间用全局使能 adv = !m_valid || m_ready 前进，每级寄存器之间
// 最多一层宽运算：
//   1) 沿 a 的差 d10/d21/d32 与 a0；
//   2) a1、d21-d10、d32-d21；
//   3) a2、它的差；
//   4) a3 与 6*a3；
//   5) 按 ku 做三次桶形移位（a0<<3k、a1<<2k、a2<<k、a2<<(k+1)）；
//   6) d1 的前两个和、d2 的和；
//   7) 沿 a 的四个输出 {f,d1,d2,d3}（E）；
//   8) 沿 b 的差与 a0；
//   9) a1、两个差；
//  10) a2、它的差；
//  11) a3 与 6*a3；
//  12) 按 kv 做三次桶形移位；
//  13) d1 的前两个和、d2 的和；
//  14) 沿 b 的四个输出，截到 48 位。
// 一个子片 14 拍延迟，下游一直 ready 时每拍收一片。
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

    // 6x = 4x + 2x；18x = 16x + 2x（各一次加法）。
    function automatic logic signed [P_W-1:0] mul6(
        input logic signed [P_W-1:0] x
    );
        return (x <<< 2) + (x <<< 1);
    endfunction

    function automatic logic signed [P_W-1:0] mul18(
        input logic signed [P_W-1:0] x
    );
        return (x <<< 4) + (x <<< 1);
    endfunction

    // ---------------------------------------------------------------- 第 1..7 级：沿 a
    // 第 1 级：差与 a0
    logic signed [P_W-1:0] s1_d10 [4][3];
    logic signed [P_W-1:0] s1_d21 [4][3];
    logic signed [P_W-1:0] s1_d32 [4][3];
    logic signed [P_W-1:0] s1_a0  [4][3];
    // 第 2 级：a1 与两个差
    logic signed [P_W-1:0] s2_a0 [4][3];
    logic signed [P_W-1:0] s2_a1 [4][3];
    logic signed [P_W-1:0] s2_f1 [4][3];
    logic signed [P_W-1:0] s2_f2 [4][3];
    // 第 3 级：a2 与它的差
    logic signed [P_W-1:0] s3_a0 [4][3];
    logic signed [P_W-1:0] s3_a1 [4][3];
    logic signed [P_W-1:0] s3_a2 [4][3];
    logic signed [P_W-1:0] s3_g  [4][3];
    // 第 4 级：a3 与 6*a3
    logic signed [P_W-1:0] s4_a0 [4][3];
    logic signed [P_W-1:0] s4_a1 [4][3];
    logic signed [P_W-1:0] s4_a2 [4][3];
    logic signed [P_W-1:0] s4_a3 [4][3];
    logic signed [P_W-1:0] s4_a36[4][3];
    // 第 5 级：按 ku 的移位
    logic signed [P_W-1:0] s5_s0 [4][3];
    logic signed [P_W-1:0] s5_s1 [4][3];
    logic signed [P_W-1:0] s5_s2 [4][3];
    logic signed [P_W-1:0] s5_s2b[4][3];
    logic signed [P_W-1:0] s5_a3 [4][3];
    logic signed [P_W-1:0] s5_a36[4][3];
    // 第 6 级：两个部分和
    logic signed [P_W-1:0] s6_s0 [4][3];
    logic signed [P_W-1:0] s6_u1 [4][3];
    logic signed [P_W-1:0] s6_d2 [4][3];
    logic signed [P_W-1:0] s6_a3 [4][3];
    logic signed [P_W-1:0] s6_a36[4][3];
    // 第 7 级：E = {f, d1, d2, d3}
    logic signed [P_W-1:0] s7_e [4][4][3];      // [i][b][c]

    // ---------------------------------------------------------------- 第 8..14 级：沿 b
    logic signed [P_W-1:0] s8_d10 [4][3];
    logic signed [P_W-1:0] s8_d21 [4][3];
    logic signed [P_W-1:0] s8_d32 [4][3];
    logic signed [P_W-1:0] s8_a0  [4][3];
    logic signed [P_W-1:0] s9_a0 [4][3];
    logic signed [P_W-1:0] s9_a1 [4][3];
    logic signed [P_W-1:0] s9_f1 [4][3];
    logic signed [P_W-1:0] s9_f2 [4][3];
    logic signed [P_W-1:0] s10_a0 [4][3];
    logic signed [P_W-1:0] s10_a1 [4][3];
    logic signed [P_W-1:0] s10_a2 [4][3];
    logic signed [P_W-1:0] s10_g  [4][3];
    logic signed [P_W-1:0] s11_a0 [4][3];
    logic signed [P_W-1:0] s11_a1 [4][3];
    logic signed [P_W-1:0] s11_a2 [4][3];
    logic signed [P_W-1:0] s11_a3 [4][3];
    logic signed [P_W-1:0] s11_a36[4][3];
    logic signed [P_W-1:0] s12_s0 [4][3];
    logic signed [P_W-1:0] s12_s1 [4][3];
    logic signed [P_W-1:0] s12_s2 [4][3];
    logic signed [P_W-1:0] s12_s2b[4][3];
    logic signed [P_W-1:0] s12_a3 [4][3];
    logic signed [P_W-1:0] s12_a36[4][3];
    logic signed [P_W-1:0] s13_s0 [4][3];
    logic signed [P_W-1:0] s13_u1 [4][3];
    logic signed [P_W-1:0] s13_d2 [4][3];
    logic signed [P_W-1:0] s13_a3 [4][3];
    logic signed [P_W-1:0] s13_a36[4][3];
    logic signed [DICER_REG_BITS-1:0] s14_d [4][4][3];

    // ---------------------------------------------------------------- valid / tag / ku / kv
    logic        v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14;
    logic [TW-1:0] t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14;
    logic [5:0]  kq1, kq2, kq3, kq4, kq5, kq6, kq7;
    logic [5:0]  kq8, kq9, kq10, kq11, kq12, kq13, kq14;
    logic [3:0]  u_sh1, u_sh2, u_sh3;              // k / 2k / 3k
    logic [3:0]  v_sh1, v_sh2, v_sh3;

    // 第 5 级用的是第 4 级的 (ku, kv)，第 12 级用的是第 11 级的 (ku, kv)。
    assign u_sh1 = {1'b0, kq4[5:3]};
    assign u_sh2 = u_sh1 + u_sh1;
    assign u_sh3 = u_sh2 + u_sh1;
    assign v_sh1 = {1'b0, kq11[2:0]};
    assign v_sh2 = v_sh1 + v_sh1;
    assign v_sh3 = v_sh2 + v_sh1;

    // ---------------------------------------------------------------- 组合：两级各自的 t_coeff / t_out
    // 第 1..4 级：沿 a 的 t_coeff（输入 (b,c) 组）
    logic signed [P_W-1:0] d10_n [4][3];
    logic signed [P_W-1:0] d21_n [4][3];
    logic signed [P_W-1:0] d32_n [4][3];
    logic signed [P_W-1:0] a0_n  [4][3];
    logic signed [P_W-1:0] f1_n  [4][3];
    logic signed [P_W-1:0] f2_n  [4][3];
    logic signed [P_W-1:0] g_n   [4][3];

    always_comb begin
        for (int b = 0; b < 4; b++) begin
            for (int c = 0; c < 3; c++) begin
                d10_n[b][c] = ext(p_in[1][b][c]) - ext(p_in[0][b][c]);
                d21_n[b][c] = ext(p_in[2][b][c]) - ext(p_in[1][b][c]);
                d32_n[b][c] = ext(p_in[3][b][c]) - ext(p_in[2][b][c]);
                a0_n[b][c]  = mul6(ext(p_in[0][b][c]));
                f1_n[b][c]  = s1_d21[b][c] - s1_d10[b][c];
                f2_n[b][c]  = s1_d32[b][c] - s1_d21[b][c];
                g_n[b][c]   = s2_f2[b][c] - s2_f1[b][c];
            end
        end
    end

    // 第 5..7 级：沿 a 的 t_out
    logic signed [P_W-1:0] u1_n [4][3];
    logic signed [P_W-1:0] d2_n [4][3];
    logic signed [P_W-1:0] d1_n [4][3];
    always_comb begin
        for (int b = 0; b < 4; b++) begin
            for (int c = 0; c < 3; c++) begin
                u1_n[b][c] = s5_s1[b][c] + s5_s2[b][c];
                d2_n[b][c] = s5_s2b[b][c] + s5_a36[b][c];
                d1_n[b][c] = s6_u1[b][c] + s6_a3[b][c];
            end
        end
    end

    // 第 8..11 级：沿 b 的 t_coeff（输入 (i,c) 组）
    logic signed [P_W-1:0] b10_n [4][3];
    logic signed [P_W-1:0] b21_n [4][3];
    logic signed [P_W-1:0] b32_n [4][3];
    logic signed [P_W-1:0] bf1_n [4][3];
    logic signed [P_W-1:0] bf2_n [4][3];
    logic signed [P_W-1:0] bg_n  [4][3];

    always_comb begin
        for (int i = 0; i < 4; i++) begin
            for (int c = 0; c < 3; c++) begin
                b10_n[i][c] = s7_e[i][1][c] - s7_e[i][0][c];
                b21_n[i][c] = s7_e[i][2][c] - s7_e[i][1][c];
                b32_n[i][c] = s7_e[i][3][c] - s7_e[i][2][c];
                bf1_n[i][c] = s8_d21[i][c] - s8_d10[i][c];
                bf2_n[i][c] = s8_d32[i][c] - s8_d21[i][c];
                bg_n[i][c]  = s9_f2[i][c] - s9_f1[i][c];
            end
        end
    end

    // 第 12..14 级：沿 b 的 t_out
    logic signed [P_W-1:0] bu1_n [4][3];
    logic signed [P_W-1:0] bd2_n [4][3];
    logic signed [P_W-1:0] bd1_n [4][3];
    always_comb begin
        for (int i = 0; i < 4; i++) begin
            for (int c = 0; c < 3; c++) begin
                bu1_n[i][c] = s12_s1[i][c] + s12_s2[i][c];
                bd2_n[i][c] = s12_s2b[i][c] + s12_a36[i][c];
                bd1_n[i][c] = s13_u1[i][c] + s13_a3[i][c];
            end
        end
    end

    // ---------------------------------------------------------------- 流水线
    wire logic adv;
    assign m_valid = v14;
    assign adv     = !v14 || m_ready;   // 整条流水线一起前进（没有内部反压）
    assign s_ready = !rst && adv;
    assign m_tag   = t14;
    assign m_ku    = kq14[5:3];
    assign m_kv    = kq14[2:0];

    always_ff @(posedge clk) begin
        if (rst) begin
            v1 <= 1'b0;  v2 <= 1'b0;  v3 <= 1'b0;  v4 <= 1'b0;
            v5 <= 1'b0;  v6 <= 1'b0;  v7 <= 1'b0;  v8 <= 1'b0;
            v9 <= 1'b0;  v10 <= 1'b0; v11 <= 1'b0; v12 <= 1'b0;
            v13 <= 1'b0; v14 <= 1'b0;
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    for (int c = 0; c < 3; c++)
                        s14_d[i][j][c] <= '0;
        end else if (adv) begin
            // 第 1 级
            v1  <= s_valid;
            t1  <= s_tag;
            kq1 <= {s_ku, s_kv};
            for (int b = 0; b < 4; b++) begin
                for (int c = 0; c < 3; c++) begin
                    s1_d10[b][c] <= d10_n[b][c];
                    s1_d21[b][c] <= d21_n[b][c];
                    s1_d32[b][c] <= d32_n[b][c];
                    s1_a0[b][c]  <= a0_n[b][c];
                end
            end

            // 第 2 级
            v2  <= v1;
            t2  <= t1;
            kq2 <= kq1;
            for (int b = 0; b < 4; b++) begin
                for (int c = 0; c < 3; c++) begin
                    s2_a0[b][c] <= s1_a0[b][c];
                    s2_a1[b][c] <= mul18(s1_d10[b][c]);
                    s2_f1[b][c] <= f1_n[b][c];
                    s2_f2[b][c] <= f2_n[b][c];
                end
            end

            // 第 3 级
            v3  <= v2;
            t3  <= t2;
            kq3 <= kq2;
            for (int b = 0; b < 4; b++) begin
                for (int c = 0; c < 3; c++) begin
                    s3_a0[b][c] <= s2_a0[b][c];
                    s3_a1[b][c] <= s2_a1[b][c];
                    s3_a2[b][c] <= mul18(s2_f1[b][c]);
                    s3_g[b][c]  <= g_n[b][c];
                end
            end

            // 第 4 级
            v4  <= v3;
            t4  <= t3;
            kq4 <= kq3;
            for (int b = 0; b < 4; b++) begin
                for (int c = 0; c < 3; c++) begin
                    s4_a0[b][c]  <= s3_a0[b][c];
                    s4_a1[b][c]  <= s3_a1[b][c];
                    s4_a2[b][c]  <= s3_a2[b][c];
                    s4_a3[b][c]  <= mul6(s3_g[b][c]);
                end
            end

            // 第 5 级：按 ku 的桶形移位
            v5  <= v4;
            t5  <= t4;
            kq5 <= kq4;
            for (int b = 0; b < 4; b++) begin
                for (int c = 0; c < 3; c++) begin
                    s5_s0[b][c]  <= s4_a0[b][c] <<< u_sh3;
                    s5_s1[b][c]  <= s4_a1[b][c] <<< u_sh2;
                    s5_s2[b][c]  <= s4_a2[b][c] <<< u_sh1;
                    s5_s2b[b][c] <= s4_a2[b][c] <<< (u_sh1 + 4'd1);
                    s5_a3[b][c]  <= s4_a3[b][c];
                    s5_a36[b][c] <= mul6(s4_a3[b][c]);
                end
            end

            // 第 6 级
            v6 <= v5;
            t6 <= t5;
            kq6 <= kq5;
            for (int b = 0; b < 4; b++) begin
                for (int c = 0; c < 3; c++) begin
                    s6_s0[b][c]  <= s5_s0[b][c];
                    s6_u1[b][c]  <= u1_n[b][c];
                    s6_d2[b][c]  <= d2_n[b][c];
                    s6_a3[b][c]  <= s5_a3[b][c];
                    s6_a36[b][c] <= s5_a36[b][c];
                end
            end

            // 第 7 级：E = {f, d1, d2, d3}
            v7 <= v6;
            t7 <= t6;
            kq7 <= kq6;
            for (int b = 0; b < 4; b++) begin
                for (int c = 0; c < 3; c++) begin
                    s7_e[0][b][c] <= s6_s0[b][c];
                    s7_e[1][b][c] <= d1_n[b][c];
                    s7_e[2][b][c] <= s6_d2[b][c];
                    s7_e[3][b][c] <= s6_a36[b][c];
                end
            end

            // 第 8 级：沿 b 的差与 a0
            v8  <= v7;
            t8  <= t7;
            kq8 <= kq7;
            for (int i = 0; i < 4; i++) begin
                for (int c = 0; c < 3; c++) begin
                    s8_d10[i][c] <= b10_n[i][c];
                    s8_d21[i][c] <= b21_n[i][c];
                    s8_d32[i][c] <= b32_n[i][c];
                    s8_a0[i][c]  <= mul6(s7_e[i][0][c]);
                end
            end

            // 第 9 级
            v9  <= v8;
            t9  <= t8;
            kq9 <= kq8;
            for (int i = 0; i < 4; i++) begin
                for (int c = 0; c < 3; c++) begin
                    s9_a0[i][c] <= s8_a0[i][c];
                    s9_a1[i][c] <= mul18(s8_d10[i][c]);
                    s9_f1[i][c] <= bf1_n[i][c];
                    s9_f2[i][c] <= bf2_n[i][c];
                end
            end

            // 第 10 级
            v10  <= v9;
            t10  <= t9;
            kq10 <= kq9;
            for (int i = 0; i < 4; i++) begin
                for (int c = 0; c < 3; c++) begin
                    s10_a0[i][c] <= s9_a0[i][c];
                    s10_a1[i][c] <= s9_a1[i][c];
                    s10_a2[i][c] <= mul18(s9_f1[i][c]);
                    s10_g[i][c]  <= bg_n[i][c];
                end
            end

            // 第 11 级
            v11  <= v10;
            t11  <= t10;
            kq11 <= kq10;
            for (int i = 0; i < 4; i++) begin
                for (int c = 0; c < 3; c++) begin
                    s11_a0[i][c]  <= s10_a0[i][c];
                    s11_a1[i][c]  <= s10_a1[i][c];
                    s11_a2[i][c]  <= s10_a2[i][c];
                    s11_a3[i][c]  <= mul6(s10_g[i][c]);
                end
            end

            // 第 12 级：按 kv 的桶形移位
            v12  <= v11;
            t12  <= t11;
            kq12 <= kq11;
            for (int i = 0; i < 4; i++) begin
                for (int c = 0; c < 3; c++) begin
                    s12_s0[i][c]  <= s11_a0[i][c] <<< v_sh3;
                    s12_s1[i][c]  <= s11_a1[i][c] <<< v_sh2;
                    s12_s2[i][c]  <= s11_a2[i][c] <<< v_sh1;
                    s12_s2b[i][c] <= s11_a2[i][c] <<< (v_sh1 + 4'd1);
                    s12_a3[i][c]  <= s11_a3[i][c];
                    s12_a36[i][c] <= mul6(s11_a3[i][c]);
                end
            end

            // 第 13 级
            v13 <= v12;
            t13 <= t12;
            kq13 <= kq12;
            for (int i = 0; i < 4; i++) begin
                for (int c = 0; c < 3; c++) begin
                    s13_s0[i][c]  <= s12_s0[i][c];
                    s13_u1[i][c]  <= bu1_n[i][c];
                    s13_d2[i][c]  <= bd2_n[i][c];
                    s13_a3[i][c]  <= s12_a3[i][c];
                    s13_a36[i][c] <= s12_a36[i][c];
                end
            end

            // 第 14 级：截到 48 位
            v14 <= v13;
            t14 <= t13;
            kq14 <= kq13;
            for (int i = 0; i < 4; i++) begin
                for (int j = 0; j < 4; j++) begin
                    for (int c = 0; c < 3; c++) begin
                        if (j == 0)
                            s14_d[i][j][c] <= s13_s0[i][c][DICER_REG_BITS-1:0];
                        else if (j == 1)
                            s14_d[i][j][c] <= bd1_n[i][c][DICER_REG_BITS-1:0];
                        else if (j == 2)
                            s14_d[i][j][c] <= s13_d2[i][c][DICER_REG_BITS-1:0];
                        else
                            s14_d[i][j][c] <= s13_a36[i][c][DICER_REG_BITS-1:0];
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
                        s14_d[goi][goj][goc];
                end
            end
        end
    endgenerate

endmodule
`default_nettype wire
