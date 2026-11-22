`default_nettype none
// 精确向下取整除法器：m_quo = floor(s_num / s_den)，商是 NW 位有符号，除数是 DW 位无符号
// （调用方保证 > 0）。给微四边形填充的 interp 用：
//   one = (w01*a0 + w11*a1 + w21*a2 + half1) // den1     # 金模型 sru.core.fill._fill_quads
// 被除数有符号（法线分量可以为负），除数是正整数，商与 Python / numpy 的 `//` 一致
// （向下取整，不是向零取整）。
//
// 算法：对 |num| 做无符号的恢复余数长除法，从最高位起每位「余数左移一位、并入被除数的
// 下一位、试减」，共 NW 位；每级寄存器之间做 BITS_PER_STAGE 位商（NW 必须是它的倍数，
// 默认 1 位 = NW 级，64 位就是 64 级）。每级内部是 BITS_PER_STAGE 次逐位试减，没有除法器：
//   rem < den <= 2^DW - 1，t = rem*2 + bit 最大 2^DW+1 - 3，用 DW+1 位表示；
//   t >= den 时 t - den < den，仍在 DW 位以内。
// 2026-11-22 起默认每级一位：这块器件两个寄存器之间只放得下一层宽运算（一次减法 + 选择），
// 每级多试减一次就超。插值单元（NW = 64）延迟从 18 拍变成 66 拍，深度排序（NW = 36）
// 从 11 拍变成 38 拍；两处的调用方都已按新延迟改好。
//
// 最后一级换回有符号的向下取整（余数 rem 满足 0 <= rem < den）：
//   num >= 0：quo = Q
//   num <  0：rem == 0 ? -Q : -Q - 1        （-Q 与 -Q-1 都在模 2^NW 下算，位宽足够）
//   num = -2^(NW-1)、den = 1 时 Q = 2^(NW-1)，-Q 正好是 -2^(NW-1)，不溢出。
//
// 位宽：|num| 与商都是 NW 位无符号（-2^(NW-1) 的绝对值是 2^(NW-1)，装得下）；
// 余数是 DW 位无符号；tag 是 TW 位无符号。
//
// 流水线：输入捕获 1 级 + 长除法 NST 级 + 符号修正与输出 1 级，共 NST + 2 级
// （默认参数 NW = 64、每级 1 位时 66 拍延迟），II = 1，级间用全局使能 adv = !m_valid || m_ready
// 一起前进（模块内部没有反压）。每级只读上一级的**寄存器**，级间组合路径只有 BITS_PER_STAGE 次
// 逐位试减。
//
// s_den == 0 不在契约里（调用方保证不会出现），但为了不产生 X，按 1 处理。
// 握手：valid 拉高后保持到握手、其间数据不变；valid 不组合依赖 ready；同步高有效复位；
// 没有上电初值。

module sru_div_floor #(
    parameter int NW = 64,                    // 被除数位宽（有符号）
    parameter int DW = 32,                    // 除数位宽（无符号，> 0）
    parameter int TW = 32,
    parameter int BITS_PER_STAGE = 1          // 每级寄存器之间做几位商（NW 必须是它的倍数）
) (
    input  wire logic                 clk,
    input  wire logic                 rst,
    input  wire logic                 s_valid,
    output logic                      s_ready,
    input  wire logic [TW-1:0]        s_tag,
    input  wire logic signed [NW-1:0] s_num,
    input  wire logic [DW-1:0]        s_den,     // 调用方保证 > 0
    output logic                      m_valid,
    input  wire logic                 m_ready,
    output logic [TW-1:0]             m_tag,
    output logic signed [NW-1:0]      m_quo      // floor(s_num / s_den)
);

    localparam int NST = NW / BITS_PER_STAGE;   // 长除法的级数（默认 NW 级）

    // ---------------------------------------------------------------- 输入捕获之前

    logic [NW-1:0] in_mag;          // |num|（无符号 NW 位）
    logic          in_neg;          // num < 0
    logic [DW-1:0] in_den;          // 除数，0 按 1 处理

    always_comb begin
        logic [NW-1:0] u;
        u       = $unsigned(s_num);
        in_neg  = u[NW-1];
        in_mag  = in_neg ? (~u + {{(NW - 1) {1'b0}}, 1'b1}) : u;   // 取反加一 = 绝对值（模 2^NW）
        in_den  = (s_den == {DW{1'b0}}) ? {{(DW - 1) {1'b0}}, 1'b1} : s_den;
    end

    // ---------------------------------------------------------------- 第 0 级：输入捕获

    logic             p0_valid;
    logic [TW-1:0]    p0_tag;
    logic [NW-1:0]    p0_mag;
    logic [DW-1:0]    p0_den;
    logic             p0_neg;

    // ---------------------------------------------------------------- 第 1..NST 级：长除法

    // 一级 BITS_PER_STAGE 位：从余数 rem_in 和接下来的 BITS_PER_STAGE 个被除数位算商位
    // 和新余数。返回 {商位, 余数}（BITS_PER_STAGE + DW 位）。rem_in < den。
    function automatic logic [DW+BITS_PER_STAGE-1:0] div_step(
        input logic [DW-1:0]             rem_in,
        input logic [BITS_PER_STAGE-1:0] bits_in,
        input logic [DW-1:0]             den
    );
        logic [DW-1:0]             rem;
        logic [BITS_PER_STAGE-1:0] q;
        logic [DW:0]               t;
        logic [DW:0]               dif;
        rem = rem_in;
        q   = {BITS_PER_STAGE{1'b0}};
        for (int b = BITS_PER_STAGE - 1; b >= 0; b--) begin
            t    = {1'b0, rem} << 1;
            t[0] = bits_in[b];
            if (t >= {1'b0, den}) begin
                dif  = t - {1'b0, den};         // 结果 < den，DW 位装得下
                rem  = dif[DW-1:0];
                q[b] = 1'b1;
            end else begin
                rem = t[DW-1:0];
            end
        end
        return {q, rem};
    endfunction

    // 各级的寄存器。dv_sh 是剩下的被除数（每级左移 BITS_PER_STAGE 位，低 k*BITS_PER_STAGE 位
    // 恒为 0，综合会裁掉），dv_q 是已经算出的商位（左对齐累加）。
    logic             dv_valid [1:NST];
    logic [TW-1:0]    dv_tag   [1:NST];
    logic [DW-1:0]    dv_den   [1:NST];
    logic [NW-1:0]    dv_sh    [1:NST];
    logic [DW-1:0]    dv_rem   [1:NST];
    logic [NW-1:0]    dv_q     [1:NST];
    logic             dv_neg   [1:NST];

    // 各级寄存器要装的值（组合）。每级只读上一级的**寄存器**，所以级间组合路径就是
    // BITS_PER_STAGE 次逐位试减（第 1 级读 p0_*）。
    logic [NW-1:0]    st_sh    [1:NST];
    logic [DW-1:0]    st_rem   [1:NST];
    logic [NW-1:0]    st_q     [1:NST];

    always_comb begin
        logic [DW+BITS_PER_STAGE-1:0] step;
        // 第 1 级：余数从 0 开始，取被除数的最高 BITS_PER_STAGE 位
        step      = div_step({DW{1'b0}}, p0_mag[NW-1 -: BITS_PER_STAGE], p0_den);
        st_sh[1]  = p0_mag << BITS_PER_STAGE;
        st_rem[1] = step[DW-1:0];
        st_q[1]   = {{(NW - BITS_PER_STAGE) {1'b0}}, step[DW +: BITS_PER_STAGE]};
        // 第 2..NST 级：输入是上一级寄存器里的余数、剩下的被除数、商位
        for (int k = 2; k <= NST; k++) begin
            step      = div_step(dv_rem[k-1], dv_sh[k-1][NW-1 -: BITS_PER_STAGE], dv_den[k-1]);
            st_sh[k]  = dv_sh[k-1] << BITS_PER_STAGE;
            st_rem[k] = step[DW-1:0];
            st_q[k]   = {dv_q[k-1][NW-BITS_PER_STAGE-1:0], step[DW +: BITS_PER_STAGE]};
        end
    end

    // ---------------------------------------------------------------- 最后一级：符号修正

    logic [NW-1:0] fix_quo;

    always_comb begin
        logic [NW-1:0] q;
        q = dv_q[NST];
        if (!dv_neg[NST])
            fix_quo = q;                                       // num >= 0：商就是 Q
        else if (dv_rem[NST] == {DW{1'b0}})
            fix_quo = ~q + {{(NW - 1) {1'b0}}, 1'b1};           // 整除：-Q
        else
            fix_quo = ~q;                                      // 有余数：-Q - 1
    end

    logic             p2_valid;
    logic [TW-1:0]    p2_tag;
    logic [NW-1:0]    p2_quo;

    // ---------------------------------------------------------------- 握手与流水线

    wire logic adv;

    assign m_valid = p2_valid;
    assign adv     = !p2_valid || m_ready;   // 整条流水线一起前进（没有内部反压）
    assign s_ready = !rst && adv;
    assign m_tag   = p2_tag;
    assign m_quo   = $signed(p2_quo);

    always_ff @(posedge clk) begin
        if (rst) begin
            p0_valid <= 1'b0;
            p0_tag   <= '0;
            p2_valid <= 1'b0;
            p2_tag   <= '0;
            for (int k = 1; k <= NST; k++) dv_valid[k] <= 1'b0;
        end else if (adv) begin
            p0_valid <= s_valid;
            p0_tag   <= s_tag;
            p0_mag   <= in_mag;
            p0_den   <= in_den;
            p0_neg   <= in_neg;

            dv_valid[1] <= p0_valid;
            dv_tag[1]   <= p0_tag;
            dv_den[1]   <= p0_den;
            dv_sh[1]    <= st_sh[1];
            dv_rem[1]   <= st_rem[1];
            dv_q[1]     <= st_q[1];
            dv_neg[1]   <= p0_neg;
            for (int k = 2; k <= NST; k++) begin
                dv_valid[k] <= dv_valid[k-1];
                dv_tag[k]   <= dv_tag[k-1];
                dv_den[k]   <= dv_den[k-1];
                dv_sh[k]    <= st_sh[k];
                dv_rem[k]   <= st_rem[k];
                dv_q[k]     <= st_q[k];
                dv_neg[k]   <= dv_neg[k-1];
            end

            p2_valid <= dv_valid[NST];
            p2_tag   <= dv_tag[NST];
            p2_quo   <= fix_quo;
        end
    end

endmodule
`default_nettype wire
