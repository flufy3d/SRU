`default_nettype none
// 沿法线位移单元：顶点位置 + 法线 + 位移码值 → 位移后的位置。
// 逐位对齐金模型 `sru.core.displace.displace_q16`（从 `sru.core.fill.prepare`
// 的「位移（全整数）」一段抽出来的同一个函数）：
//
//   dq = (code - 128) * step            # Q16 米；zero = 128
//   x' = x + round_div(dq * nx, 2^14)   # Q16 视图坐标
//   y' = y + round_div(dq * ny, 2^14)
//   d' = d - round_div(dq * nz, 2^14)   # d 是深度 = -z，故法线 z 分量取负
//
// 输入 / 输出位宽（正式资产三个机位 800x600 实测，2026-11-21）：
//   x / y / d：有符号 40 位（sru_vertex_q16 的输出，XW = DW = 40）；
//   nx / ny / nz：有符号 16 位 Q1.14（sru_normal_tan 的输出），实测 -16385..16384；
//   code：无符号 8 位 0..255；step：有符号 SW 位，Q16 米 / 码值。
//   正式资产 16128 片的步长实测 1..8（需要 5 位有符号），默认 SW = 8：
//   值域 -128..127，对实测最大值留 16 倍余量。
//
// 舍入：round_div(·, 2^14) 是四舍五入、恰好一半时**远离零**，与
// `sru.core.golden.round_div` 相同。记 p = dq*n（PW 位有符号），这里算
//     mag = |p|                               （PW+1 位，p = -2^(PW-1) 也不溢出）
//     q   = (mag + 2^13) >>> 14
//     Δ   = p < 0 ? -q : q
// 与金模型逐项相同：
//   p >= 0：金模型 (p + 2^13) // 2^14，就是 q；
//   p < 0 ：金模型 -((-p + 2^13) // 2^14)，就是 -q；
//   恰好一半：mag = k*2^14 + 2^13，q = k+1，量值进位 → 两个符号都远离零；
//   其余：余数 < 2^13 不进位、> 2^13 进位，与四舍五入一致。
//
// 溢出：金模型的 Python 整数不溢出。正式资产实测位移量最大 782（Q16），
// 位移后 x/y/d 仍在 19 位有符号以内，远小于 40 位。RTL 用比 XW/DW 宽 2 位的
// 加法器算完整结果，超出输出位宽时不静默截断：粘滞标志 err_range 置位
// （只用低 XW/DW 位输出；正式数据下不会触发）。
//
// 乘法器（每级只放一层乘法）：
//   第 1 级  (code - 128) * step      1 个  9 x SW（默认 9 x 8）
//   第 2 级  dq * nx / ny / nz        3 个  DQW x 16（默认 17 x 16）
// 流水线 3 级、II = 1：
//   第 1 级  diff = code - 128、dq = diff * step，连同 x/y/d/法线/en/user 进寄存器；
//   第 2 级  p_x/p_y/p_z = dq * n，连同 x/y/d/en/user 进寄存器；
//   第 3 级  舍入（右移 14）、加法、溢出检查，结果进输出寄存器。
// 握手：全局使能 adv = !m_valid || m_ready（s_ready = !rst && adv），
//   valid 拉高后保持到握手、数据不变；valid 不组合依赖 ready。
// s_en = 0 时三级延迟不变，x/y/d 原样通过（第 3 级选择输入值，不做位移）。
// 同步高有效复位；只复位 valid 与 err_range，数据寄存器不复位；没有上电初值。

module sru_displace #(
    parameter int XW = 40,      // x / y 位宽（有符号）
    parameter int DW = 40,      // d 位宽（有符号，深度 = -z）
    parameter int SW = 8,       // step 位宽（有符号，Q16 米 / 码值）
    parameter int UW = 8        // user 位宽
) (
    input  wire logic                 clk,
    input  wire logic                 rst,          // 同步、高有效
    input  wire logic                 s_valid,
    output logic                      s_ready,
    input  wire logic signed [XW-1:0] s_x,
    input  wire logic signed [XW-1:0] s_y,
    input  wire logic signed [DW-1:0] s_d,
    input  wire logic signed [15:0]   s_nx,         // Q1.14
    input  wire logic signed [15:0]   s_ny,
    input  wire logic signed [15:0]   s_nz,
    input  wire logic [7:0]           s_code,       // 位移码值，zero = 128
    input  wire logic signed [SW-1:0] s_step,       // Q16 米 / 码值
    input  wire logic                 s_en,         // 0 = 不位移，原样通过
    input  wire logic [UW-1:0]        s_user,
    output logic                      m_valid,
    input  wire logic                 m_ready,
    output logic signed [XW-1:0]      m_x,
    output logic signed [XW-1:0]      m_y,
    output logic signed [DW-1:0]      m_d,
    output logic [UW-1:0]             m_user,
    output logic                      err_range     // 粘滞：结果超出输出位宽
);

    localparam int ZERO   = 128;                    // 位移码值的中性值
    localparam int SHIFT  = 14;                     // 法线 Q1.14
    localparam int HALF   = 1 << (SHIFT - 1);       // 2^13
    localparam int DIFFW  = 9;                      // code - 128：-128..127
    localparam logic signed [DIFFW-1:0] ZERO_S = DIFFW'(ZERO);
    localparam int DQW    = DIFFW + SW;             // dq = diff * step
    localparam int PW     = DQW + 16;               // p = dq * n（有符号乘积）
    localparam int DLW    = PW - SHIFT + 1;         // 舍入后的位移量（有符号）
    localparam int BIGW   = (XW > DW) ? ((XW > DLW) ? XW : DLW)
                                      : ((DW > DLW) ? DW : DLW);
    localparam int SUMW   = BIGW + 2;               // 加法器留 2 位（符号 + 进位）

    // ---------------------------------------------------------------- 第 1 级：dq
    logic signed [DIFFW-1:0] diff;
    logic signed [DQW-1:0]   dq_n;

    assign diff  = $signed({1'b0, s_code}) - ZERO_S;
    assign dq_n  = diff * s_step;                   // 9 x SW -> DQW 位有符号

    logic                    p1_valid;
    logic signed [DQW-1:0]   p1_dq;
    logic signed [XW-1:0]    p1_x, p1_y;
    logic signed [DW-1:0]    p1_d;
    logic signed [15:0]      p1_nx, p1_ny, p1_nz;
    logic                    p1_en;
    logic [UW-1:0]           p1_user;

    // ---------------------------------------------------------------- 第 2 级：dq * n
    logic signed [PW-1:0]    p2_px, p2_py, p2_pz;
    logic signed [XW-1:0]    p2_x, p2_y;
    logic signed [DW-1:0]    p2_d;
    logic                    p2_en;
    logic [UW-1:0]           p2_user;
    logic                    p2_valid;

    // ---------------------------------------------------------------- 第 3 级：舍入 + 加法
    // round_div(p, 2^14)：四舍五入、远离零（证明见文件头）。
    function automatic logic signed [DLW-1:0] round_q14(
        input logic signed [PW-1:0] p
    );
        logic signed [PW:0]  mag;                   // |p|，PW+1 位
        logic signed [PW:0]  biased;
        logic [PW-SHIFT:0]   qabs;                  // (|p| + 2^13) >>> 14
        logic signed [DLW-1:0] r;

        if (p[PW-1]) mag = -$signed({p[PW-1], p});  // 多留一位符号位再取负
        else         mag =  $signed({1'b0, p});
        biased = mag + (PW + 1)'(HALF);
        qabs   = (biased >>> SHIFT);
        r      = DLW'(qabs);                        // qabs <= 2^(PW-15)，DLW 装得下
        return p[PW-1] ? -r : r;
    endfunction

    logic signed [DLW-1:0] dx, dy, dz;
    logic signed [SUMW-1:0] sum_x, sum_y, sum_d;
    logic [SUMW-XW:0]       ext_x, ext_y;
    logic [SUMW-DW:0]       ext_d;
    logic                   ovf_x, ovf_y, ovf_d, ovf;

    assign dx = round_q14(p2_px);
    assign dy = round_q14(p2_py);
    assign dz = round_q14(p2_pz);

    assign sum_x = p2_x + dx;                       // 上下文把两边扩展到 SUMW 位
    assign sum_y = p2_y + dy;
    assign sum_d = p2_d - dz;                       // d 存的是深度：Δd = -Δz

    // 溢出判据：结果的高位（从输出符号位往上）全是符号扩展才放得下。
    assign ext_x = sum_x[SUMW-1:XW-1];
    assign ext_y = sum_y[SUMW-1:XW-1];
    assign ext_d = sum_d[SUMW-1:DW-1];
    assign ovf_x = !((ext_x == '0) || (&ext_x));
    assign ovf_y = !((ext_y == '0) || (&ext_y));
    assign ovf_d = !((ext_d == '0) || (&ext_d));
    assign ovf   = ovf_x | ovf_y | ovf_d;

    // s_en = 0：三级延迟不变，输出原值（不做位移，也不检查溢出）。
    logic signed [XW-1:0] out_x, out_y;
    logic signed [DW-1:0] out_d;
    logic                 out_ovf;

    always_comb begin
        if (p2_en) begin
            out_x   = XW'(sum_x);
            out_y   = XW'(sum_y);
            out_d   = DW'(sum_d);
            out_ovf = ovf;
        end else begin
            out_x   = p2_x;
            out_y   = p2_y;
            out_d   = p2_d;
            out_ovf = 1'b0;
        end
    end

    // ---------------------------------------------------------------- 握手与流水线

    wire logic adv;

    assign adv     = !m_valid || m_ready;            // m_valid 与 m_x/m_y/m_d 同拍
    assign s_ready = !rst && adv;

    always_ff @(posedge clk) begin
        if (rst) begin
            p1_valid  <= 1'b0;
            p2_valid  <= 1'b0;
            m_valid   <= 1'b0;
            err_range <= 1'b0;
        end else if (adv) begin
            p1_valid <= s_valid;
            p1_dq    <= dq_n;
            p1_x     <= s_x;
            p1_y     <= s_y;
            p1_d     <= s_d;
            p1_nx    <= s_nx;
            p1_ny    <= s_ny;
            p1_nz    <= s_nz;
            p1_en    <= s_en;
            p1_user  <= s_user;

            p2_valid <= p1_valid;
            p2_px    <= p1_dq * p1_nx;
            p2_py    <= p1_dq * p1_ny;
            p2_pz    <= p1_dq * p1_nz;
            p2_x     <= p1_x;
            p2_y     <= p1_y;
            p2_d     <= p1_d;
            p2_en    <= p1_en;
            p2_user  <= p1_user;

            m_x     <= out_x;
            m_y     <= out_y;
            m_d     <= out_d;
            m_user  <= p2_user;
            m_valid <= p2_valid;

            if (p2_valid && out_ovf) err_range <= 1'b1;
        end
    end

endmodule
`default_nettype wire
