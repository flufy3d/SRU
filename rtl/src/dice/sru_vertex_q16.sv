`default_nettype none
// 采样点截短单元：把切分器输出的采样点加回局部原点、除以 fs_q，得到 Q16 视图坐标。
// 逐位对齐金模型 `sru.core.fill.prepare` 里切分之后那三行（x_q / y_q / d_q）。
//
// 每个采样点三个分量（x、y、z），中间量全部 64 位有符号、按 2^64 回绕（与金模型的 int64 相同）：
//   fs    = 36 << (3*ku + 3*kv)             # ku, kv = 1..4，左移 6..24 位
//   raw_c = pos_c + origin_c * fs           # c = x, y, z
//   fs_q  = (fs >> 4) * sc                  # sc = 36（B 样条）或 1（Bézier）
//   x_q   = rdiv_he(raw_x, fs_q)
//   y_q   = rdiv_he(raw_y, fs_q)
//   d_q   = rdiv_he(-raw_z, fs_q)
// rdiv_he 是半到偶舍入的整数除法：q = floor(n/D)，r = n - q*D（0 <= r < D），
// 2r > D 或（2r == D 且 q 为奇数）时 q+1。
//
// 不用除法器：fs_q = m * 2^E，m 是奇数（sc = 1 时 m = 9、E = e；sc = 36 时 m = 81、E = e+2），
// e = 3*(ku+kv) - 2（4..22）。记 h = n >>> E（算术右移，= floor(n / 2^E)）、l = n 的低 E 位，
// q0 = floor(h / m)、rh = h - q0*m，则 r = rh*2^E + l。m 是奇数，所以
//   2r > D   <=>  2*rh > m，或（rh == (m-1)/2 且 l > 2^(E-1)）
//   2r == D  <=>  rh == (m-1)/2 且 l == 2^(E-1)
// 只剩「64 位有符号除以常数 9 或 81、商向下取整」：取 |h| 做 64 位无符号长除法
// （每拍只做一位「比较-减法」），再换回 floor 的商和余数：
//   h < 0 时 floor(h/m) = -(ceil(|h|/m)) = -(qabs + (rabs != 0))，rh = (rabs == 0) ? 0 : m - rabs。
// 乘 fs 只是 origin*36 = (origin<<5) + (origin<<2) 再左移 3*(ku+kv) 位；全模块没有乘法器和除法器。
//
// 位宽：中间量 64 位有符号，输出取结果的低 40 位（Q16 视图坐标，定点格式见
// docs/spec/fixed-point-v0.md）。
//
// 流水线 68 级，II = 1，级间用全局使能 adv = !m_valid || m_ready 一起前进（没有内部反压），
// 每级寄存器之间最多一层宽运算：
//   第 1 级    算 raw（乘 fs、加回原点，第三路取负）
//   第 2 级    h = raw >>> E（一次桶形移位）与低 E 位的掩码
//   第 3 级    |h|、符号、半到偶要用的两个位（第 E-1 位、低位是否全零）
//   第 4..67 级  长除法 64 级，每级一位「比较-减法」
//   第 68 级   换回有符号的 floor 商与余数，做半到偶舍入
// 握手：valid 拉高后保持到握手、其间数据不变；valid 不组合依赖 ready；同步高有效复位；
// 没有上电初值。

module sru_vertex_q16 #(parameter int TW = 32) (
    input  wire logic                 clk,
    input  wire logic                 rst,
    input  wire logic                 cfg_bspline,   // 1: sc = 36；0: sc = 1（准静态）
    input  wire logic                 s_valid,
    output logic                      s_ready,
    input  wire logic [TW-1:0]        s_tag,
    input  wire logic [2:0]           s_ku,
    input  wire logic [2:0]           s_kv,
    input  wire logic [3*48-1:0]      s_origin,      // {z, y, x}，48 位有符号
    input  wire logic [3*48-1:0]      s_pos,         // {z, y, x}，48 位有符号（相对局部原点）
    output logic                      m_valid,
    input  wire logic                 m_ready,
    output logic [TW-1:0]             m_tag,
    output logic signed [39:0]        m_x_q,         // Q16
    output logic signed [39:0]        m_y_q,         // Q16
    output logic signed [39:0]        m_d_q          // Q16 深度 = -z
);

    localparam int LANES = 3;       // 0 = x，1 = y，2 = z（输出取 -z 当深度）
    localparam int NDIV  = 64;      // 长除法的位数（被除数 64 位）

    // ---------------------------------------------------------------- 第 1 级：raw

    // fs_q 的分解 fs_q = m * 2^E（cfg_bspline 是准静态配置，直接参与组合）。
    logic [5:0]  cfg_shift;         // 3*(ku+kv)，6..24
    logic [5:0]  cfg_e;             // e = 3*(ku+kv) - 2，4..22
    logic [5:0]  cfg_E;             // E = e（sc = 1）或 e+2（sc = 36）
    logic [6:0]  cfg_m;             // m = 9 或 81
    logic [63:0] raw_c [LANES];     // 本拍的 raw（有符号 64 位，按 2^64 回绕）

    always_comb begin
        logic [5:0]          ksum;
        logic signed [63:0]  o, p, o36, prod, v;
        ksum      = {3'd0, s_ku} + {3'd0, s_kv};
        cfg_shift = ksum + {ksum[4:0], 1'b0};                 // ku + kv 的 3 倍
        cfg_e     = cfg_shift - 6'd2;
        cfg_E     = cfg_bspline ? (cfg_e + 6'd2) : cfg_e;
        cfg_m     = cfg_bspline ? 7'd81 : 7'd9;
        for (int c = 0; c < LANES; c++) begin
            o    = $signed(s_origin[c*48 +: 48]);
            p    = $signed(s_pos[c*48 +: 48]);
            o36  = (o <<< 5) + (o <<< 2);                     // origin * 36，没有乘法器
            prod = o36 <<< cfg_shift;                         // * 2^(3*(ku+kv))，按 2^64 回绕
            v    = p + prod;
            // 第三路输出深度，金模型算的是 rdiv_he(-z_raw, fs_q)
            raw_c[c] = (c == LANES - 1) ? (-v) : v;
        end
    end

    logic             p1_valid;
    logic [TW-1:0]    p1_tag;
    logic [5:0]       p1_E;
    logic [6:0]       p1_m;
    logic signed [63:0] p1_raw [LANES];

    // ---------------------------------------------------------------- 第 2 级：h、掩码
    logic [63:0]      p2_h   [LANES];
    logic [63:0]      p2_raw [LANES];
    logic [63:0]      p2_mask;
    logic [5:0]       p2_E;
    logic             p2_valid;
    logic [TW-1:0]    p2_tag;
    logic [6:0]       p2_m;

    // ---------------------------------------------------------------- 第 3 级：|h|、符号、半到偶位
    logic [63:0]  s3_mag   [LANES];     // |h|（无符号 64 位；h = -2^63 时是 2^63，仍然装得下）
    logic         s3_neg   [LANES];     // h < 0
    logic         s3_bhalf [LANES];     // l 的第 E-1 位（1 表示 l >= 2^(E-1)）
    logic         s3_lownz [LANES];     // l 的低 E-1 位里有非零（l > 2^(E-1) 的判据之一）

    logic             p3_valid;
    logic [TW-1:0]    p3_tag;
    logic [6:0]       p3_m;
    logic [63:0]      p3_mag   [LANES];
    logic             p3_neg   [LANES];
    logic             p3_bhalf [LANES];
    logic             p3_lownz [LANES];

    // ---------------------------------------------------------------- 第 4..67 级：长除法（每级一位）
    // 每级只有一次「9 位比较 + 选择减法」，余数 8 位、商 40 位、被除数左移一位。
    logic             dv_valid [0:NDIV-1];
    logic [TW-1:0]    dv_tag   [0:NDIV-1];
    logic [6:0]       dv_m     [0:NDIV-1];
    logic [63:0]      dv_sh    [0:NDIV-1][LANES];
    logic [7:0]       dv_rem   [0:NDIV-1][LANES];
    logic [39:0]      dv_q     [0:NDIV-1][LANES];
    logic             dv_neg   [0:NDIV-1][LANES];
    logic             dv_bhalf [0:NDIV-1][LANES];
    logic             dv_lownz [0:NDIV-1][LANES];

    // 一位除法：输入余数、被除数的当前位、除数；输出 {商位, 新余数}。
    function automatic logic [8:0] div_bit(
        input logic [7:0] rem_in,
        input logic       bit_in,
        input logic [6:0] m
    );
        logic [8:0] t;
        t    = {1'b0, rem_in} << 1;
        t[0] = bit_in;
        if (t >= {2'd0, m}) return {1'b1, 8'(t - {2'd0, m})};
        else                return {1'b0, t[7:0]};
    endfunction

    logic [8:0] st_n [0:NDIV-1][LANES];     // 各级的组合结果

    always_comb begin
        for (int c = 0; c < LANES; c++) begin
            // 第 0 级：余数 0，取被除数最高位
            st_n[0][c] = div_bit(8'd0, p3_mag[c][63], p3_m);
            for (int i = 1; i < NDIV; i++)
                st_n[i][c] = div_bit(dv_rem[i-1][c], dv_sh[i-1][c][63], dv_m[i-1]);
        end
    end

    // ---------------------------------------------------------------- 第 68 级：舍入
    logic signed [39:0] s4_q [LANES];

    always_comb begin
        logic [39:0] qa;             // floor(h/m) 的低 40 位
        logic [7:0]  rh;             // 余数 0 <= rh < m
        logic [6:0]  half_m;         // (m-1)/2，即 rh 的半数比较点
        logic        inc;
        for (int c = 0; c < LANES; c++) begin
            half_m = (dv_m[NDIV-1] - 7'd1) >> 1;              // 4 或 40
            if (dv_neg[NDIV-1][c])                            // -(qabs + (rabs != 0))
                qa = ~dv_q[NDIV-1][c] + ((dv_rem[NDIV-1][c] == 8'd0) ? 40'd1 : 40'd0);
            else
                qa = dv_q[NDIV-1][c];
            if (dv_neg[NDIV-1][c])
                rh = (dv_rem[NDIV-1][c] == 8'd0) ? 8'd0
                                                 : ({1'b0, dv_m[NDIV-1]} - dv_rem[NDIV-1][c]);
            else
                rh = dv_rem[NDIV-1][c];
            // 半到偶：rh 超过一半就进位；正好一半时看 l（第 E-1 位与低 E-1 位）和商的奇偶。
            inc = (rh > {1'b0, half_m})
               || ((rh == {1'b0, half_m}) && dv_bhalf[NDIV-1][c]
                   && (dv_lownz[NDIV-1][c] || qa[0]));
            s4_q[c] = qa + (inc ? 40'd1 : 40'd0);
        end
    end

    logic signed [39:0] p4_x_q;
    logic signed [39:0] p4_y_q;
    logic signed [39:0] p4_d_q;
    logic               p4_valid;
    logic [TW-1:0]      p4_tag;

    // ---------------------------------------------------------------- 握手与流水线

    wire logic adv;

    assign m_valid = p4_valid;
    assign adv     = !p4_valid || m_ready;   // 整条流水线一起前进（没有内部反压）
    assign s_ready = !rst && adv;
    assign m_tag   = p4_tag;
    assign m_x_q   = p4_x_q;
    assign m_y_q   = p4_y_q;
    assign m_d_q   = p4_d_q;

    // 第 2 级的组合部分：h = raw >>> E、低 E 位的掩码
    logic [63:0] h_n [LANES];
    logic [63:0] mask_n;
    always_comb begin
        mask_n = (64'd1 << (p1_E - 6'd1)) - 64'd1;
        for (int c = 0; c < LANES; c++) h_n[c] = p1_raw[c] >>> p1_E;
    end

    // 第 3 级的组合部分：|h|、符号、半到偶位
    logic [63:0] mag_n   [LANES];
    logic        neg_n   [LANES];
    logic        bhalf_n [LANES];
    logic        lownz_n [LANES];
    always_comb begin
        for (int c = 0; c < LANES; c++) begin
            neg_n[c]   = p2_h[c][63];
            mag_n[c]   = p2_h[c][63] ? (~p2_h[c] + 64'd1) : p2_h[c];
            bhalf_n[c] = p2_raw[c][p2_E - 6'd1];
            lownz_n[c] = ((p2_raw[c] & p2_mask) != 64'd0);
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            p1_valid <= 1'b0;
            p2_valid <= 1'b0;
            p3_valid <= 1'b0;
            p4_valid <= 1'b0;
            for (int i = 0; i < NDIV; i++) dv_valid[i] <= 1'b0;
        end else if (adv) begin
            // 第 1 级
            p1_valid <= s_valid;
            p1_tag   <= s_tag;
            p1_E     <= cfg_E;
            p1_m     <= cfg_m;
            for (int c = 0; c < LANES; c++) p1_raw[c] <= raw_c[c];

            // 第 2 级
            p2_valid <= p1_valid;
            p2_tag   <= p1_tag;
            p2_m     <= p1_m;
            p2_E     <= p1_E;
            p2_mask  <= mask_n;
            for (int c = 0; c < LANES; c++) begin
                p2_h[c]   <= h_n[c];
                p2_raw[c] <= p1_raw[c];
            end

            // 第 3 级
            p3_valid <= p2_valid;
            p3_tag   <= p2_tag;
            p3_m     <= p2_m;
            for (int c = 0; c < LANES; c++) begin
                p3_mag[c]   <= mag_n[c];
                p3_neg[c]   <= neg_n[c];
                p3_bhalf[c] <= bhalf_n[c];
                p3_lownz[c] <= lownz_n[c];
            end

            // 第 4 级：长除法的第 0 位
            dv_valid[0] <= p3_valid;
            dv_tag[0]   <= p3_tag;
            dv_m[0]     <= p3_m;
            for (int c = 0; c < LANES; c++) begin
                dv_sh[0][c]    <= p3_mag[c] << 1;
                dv_rem[0][c]   <= st_n[0][c][7:0];
                dv_q[0][c]     <= {39'd0, st_n[0][c][8]};
                dv_neg[0][c]   <= p3_neg[c];
                dv_bhalf[0][c] <= p3_bhalf[c];
                dv_lownz[0][c] <= p3_lownz[c];
            end

            // 第 5..67 级：每位一级
            for (int i = 1; i < NDIV; i++) begin
                dv_valid[i] <= dv_valid[i-1];
                dv_tag[i]   <= dv_tag[i-1];
                dv_m[i]     <= dv_m[i-1];
                for (int c = 0; c < LANES; c++) begin
                    dv_sh[i][c]    <= dv_sh[i-1][c] << 1;
                    dv_rem[i][c]   <= st_n[i][c][7:0];
                    dv_q[i][c]     <= {dv_q[i-1][c][38:0], st_n[i][c][8]};
                    dv_neg[i][c]   <= dv_neg[i-1][c];
                    dv_bhalf[i][c] <= dv_bhalf[i-1][c];
                    dv_lownz[i][c] <= dv_lownz[i-1][c];
                end
            end

            // 第 68 级：舍入
            p4_valid <= dv_valid[NDIV-1];
            p4_tag   <= dv_tag[NDIV-1];
            p4_x_q   <= s4_q[0];
            p4_y_q   <= s4_q[1];
            p4_d_q   <= s4_q[2];
        end
    end

endmodule
`default_nettype wire
