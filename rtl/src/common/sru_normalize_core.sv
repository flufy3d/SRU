`default_nettype none
// 法线归一化核心：三分量整数 c -> 单位法线（Q1.14，三个 16 位有符号），
// 逐位对齐金模型 `sru.core.normal.normal_from_tangents` 与
// `sru.core.fill._normalize_q14` 共用的那一段：
//
//   mag2 = c.x^2 + c.y^2 + c.z^2
//   mag2 == 0：输出 (0, 0, 16384)
//   (y, s) = rsqrt_unit(mag2)                       （sru_rsqrt，18 级）
//   den_exp = s - 14                                （金模型保证 > 0：s >= 31）
//   num = c * y
//   out = (num + sign(num) * 2^(den_exp-1)) >>> den_exp   （算术右移 = 向下取整；sign(0) = 0）
//
// 注意归一化的舍入也是「加带符号的半个再向下取整」，不是半数远离零：
// num < 0 时加 -2^(den_exp-1) 再向下取整，和取绝对值舍入后取负差一。照金模型。
//
// 位宽（CW = 32）：
//   |c| <= 2^30 + 2^15 < 2^31（叉乘右移 1 位后的界；块浮点输出绝对值 <= 32769）；
//   c^2 < 2^61，三项和 < 3*2^60 < 2^62，直接接 sru_rsqrt 的 63 位 s_x；
//   y < 2^19，num = c*y < 2^49（52 位有符号）；den_exp ∈ [17, 36]（mag2 = 0 时 s = 0，
//   den_exp 取 6 位回绕值 50，乘 0 后照样输出 0，最后再把 z 覆盖成 16384）；
//   |out| <= 16385，16 位有符号放得下。
//
// 平方的乘法拆级（rtl/README.md 编码约定第 7 条：单个 `*` 的操作数 <= 27x27）：
//   32x32 拆成 16 位两半，用绝对值（无符号）算，三个 16x16：
//     |c| = hi*2^16 + lo，c^2 = hi^2*2^32 + 2*hi*lo*2^16 + lo^2
//   每级只放一层乘法，乘积各占一个 DSP 块；乘法器的输入、输出都是寄存器。
//
// 流水线 28 级、II = 1（每级一组寄存器，整条流水线共用一个全局使能
// en = !m_valid || m_ready，s_ready = en），每级寄存器之间最多一层宽运算：
//   C0  |c|（有符号取负加一）；
//   C1  平方的 9 个乘积（三分量 x 三个），同时寄存 c；
//   C2  拼回 c^2 的三级加法（hh*2^32 + ll、再加 hl*2^17、三项和）；
//   C3  把 c 和「mag2 == 0」标志一起塞进 rsqrt 的 tag；
//   RS  rsqrt 18 级（sru_rsqrt 原样实例化，tag 带 c，输出时与 y、s 对齐）；
//   C4  num = c * y（3 个 32x20 乘法）进寄存器；
//   C5  带符号的半个 2^(den_exp-1)（桶形移位 + 按 num 的符号加减）进寄存器；
//   C6  num + 带符号的半个（一次加法）进寄存器；
//   C7  算术右移、输出寄存器。
// rsqrt 的 s_valid 与 en 相与：en = 0 时它内部可能还能推进，但没有新数据进去。
//
// 同步高有效复位；只复位 valid，数据寄存器不复位；没有上电初值。
// 查找表由主机经 lut_* 写口写入（直通给 sru_rsqrt），写入时流水线里没有数据。

module sru_normalize_core #(
    parameter int TW = 32,      // tag 位宽
    parameter int CW = 32       // 三分量各自的位宽（有符号）
) (
    input  wire logic            clk,
    input  wire logic            rst,
    // rsqrt 查找表写口，直通给内部的 sru_rsqrt
    input  wire logic            lut_we,
    input  wire logic [7:0]      lut_addr,
    input  wire logic [19:0]     lut_wdata,
    // 上游
    input  wire logic            s_valid,
    output logic                 s_ready,
    input  wire logic [TW-1:0]   s_tag,
    input  wire logic [3*CW-1:0] s_c,       // {z, y, x}，各 CW 位有符号
    // 下游
    output logic                 m_valid,
    input  wire logic            m_ready,
    output logic [TW-1:0]        m_tag,
    output logic [3*16-1:0]      m_n        // {z, y, x}，各 16 位有符号 Q1.14
);

    localparam int LO   = CW / 2;           // 绝对值低半的位宽（CW = 32 时为 16）
    localparam int HI   = CW - LO;          // 绝对值高半的位宽
    localparam int SQW  = 2 * CW;           // c^2 的位宽
    localparam int NUMW = CW + 20;          // num = c*y 的位宽（y < 2^19，20 位有符号）
    localparam int TW_RS = TW + 3*CW + 1;   // rsqrt 的 tag：{用户 tag, deg, c_z, c_y, c_x}

    // ---- 全局使能 ----
    wire logic en;
    assign en      = !m_valid || m_ready;
    assign s_ready = en;

    // ---- 输入分量 ----
    wire logic signed [CW-1:0] c_in_x, c_in_y, c_in_z;
    assign c_in_x = s_c[0    +: CW];
    assign c_in_y = s_c[CW   +: CW];
    assign c_in_z = s_c[2*CW +: CW];

    // ---- C0：绝对值（CW 位无符号）----
    wire logic [CW-1:0] mag_n_x, mag_n_y, mag_n_z;
    assign mag_n_x = c_in_x[CW-1] ? (~c_in_x + CW'(1)) : c_in_x;
    assign mag_n_y = c_in_y[CW-1] ? (~c_in_y + CW'(1)) : c_in_y;
    assign mag_n_z = c_in_z[CW-1] ? (~c_in_z + CW'(1)) : c_in_z;

    logic                v0;
    logic [TW-1:0]       tag0;
    logic signed [CW-1:0] c0x, c0y, c0z;
    logic [CW-1:0]       mag_x, mag_y, mag_z;

    // ---- C1：三个 16x16 乘积（hi^2、hi*lo、lo^2）----
    wire logic [HI-1:0] hix, hiy, hiz;
    wire logic [LO-1:0] lox, loy, loz;
    assign hix = mag_x[CW-1:LO];
    assign hiy = mag_y[CW-1:LO];
    assign hiz = mag_z[CW-1:LO];
    assign lox = mag_x[LO-1:0];
    assign loy = mag_y[LO-1:0];
    assign loz = mag_z[LO-1:0];

    wire logic [2*HI-1:0]   hh_x, hh_y, hh_z;
    wire logic [HI+LO-1:0]  hl_x, hl_y, hl_z;
    wire logic [2*LO-1:0]   ll_x, ll_y, ll_z;
    assign hh_x = hix * hix;
    assign hh_y = hiy * hiy;
    assign hh_z = hiz * hiz;
    assign hl_x = hix * lox;
    assign hl_y = hiy * loy;
    assign hl_z = hiz * loz;
    assign ll_x = lox * lox;
    assign ll_y = loy * loy;
    assign ll_z = loz * loz;

    logic                v1;
    logic [TW-1:0]       tag1;
    logic signed [CW-1:0] c1x, c1y, c1z;
    logic [2*HI-1:0]     p1hh_x, p1hh_y, p1hh_z;
    logic [HI+LO-1:0]    p1hl_x, p1hl_y, p1hl_z;
    logic [2*LO-1:0]     p1ll_x, p1ll_y, p1ll_z;

    // ---- C2：拼回 c^2（三级加法）----
    wire logic [SQW-1:0] t_x, t_y, t_z;             // hh*2^32 + ll
    assign t_x = ({{(SQW-2*HI){1'b0}}, p1hh_x} << (2*LO)) + {{(SQW-2*LO){1'b0}}, p1ll_x};
    assign t_y = ({{(SQW-2*HI){1'b0}}, p1hh_y} << (2*LO)) + {{(SQW-2*LO){1'b0}}, p1ll_y};
    assign t_z = ({{(SQW-2*HI){1'b0}}, p1hh_z} << (2*LO)) + {{(SQW-2*LO){1'b0}}, p1ll_z};

    logic                v2;
    logic [TW-1:0]       tag2;
    logic signed [CW-1:0] c2x, c2y, c2z;
    logic [SQW-1:0]      t2_x, t2_y, t2_z;
    logic [HI+LO-1:0]    hl2_x, hl2_y, hl2_z;

    wire logic [SQW-1:0] sq_x, sq_y, sq_z;          // + hl*2^17
    assign sq_x = t2_x + ({{(SQW-(HI+LO)){1'b0}}, hl2_x} << (LO+1));
    assign sq_y = t2_y + ({{(SQW-(HI+LO)){1'b0}}, hl2_y} << (LO+1));
    assign sq_z = t2_z + ({{(SQW-(HI+LO)){1'b0}}, hl2_z} << (LO+1));

    logic                v3;
    logic [TW-1:0]       tag3;
    logic signed [CW-1:0] c3x, c3y, c3z;
    logic [SQW-1:0]      sq3_x, sq3_y, sq3_z;

    wire logic [SQW-1:0] psum;                      // sq_x + sq_y
    assign psum = sq3_x + sq3_y;

    logic                v4;
    logic [TW-1:0]       tag4;
    logic signed [CW-1:0] c4x, c4y, c4z;
    logic [SQW-1:0]      psum4, sq4_z;

    // ---- C3：mag2、deg、rsqrt 的 tag ----
    wire logic [62:0] mag2;
    assign mag2 = psum4[62:0] + sq4_z[62:0];

    wire logic deg_c;
    assign deg_c = (mag2 == 63'd0);

    logic             v5;
    logic [62:0]      mag2_5;
    logic [TW_RS-1:0] tag_rs;

    always_ff @(posedge clk) begin
        if (rst) begin
            v0 <= 1'b0;
            v1 <= 1'b0;
            v2 <= 1'b0;
            v3 <= 1'b0;
            v4 <= 1'b0;
            v5 <= 1'b0;
        end else if (en) begin
            // C0
            v0    <= s_valid;
            tag0  <= s_tag;
            c0x   <= c_in_x;
            c0y   <= c_in_y;
            c0z   <= c_in_z;
            mag_x <= mag_n_x;
            mag_y <= mag_n_y;
            mag_z <= mag_n_z;

            // C1
            v1     <= v0;
            tag1   <= tag0;
            c1x    <= c0x;
            c1y    <= c0y;
            c1z    <= c0z;
            p1hh_x <= hh_x;
            p1hh_y <= hh_y;
            p1hh_z <= hh_z;
            p1hl_x <= hl_x;
            p1hl_y <= hl_y;
            p1hl_z <= hl_z;
            p1ll_x <= ll_x;
            p1ll_y <= ll_y;
            p1ll_z <= ll_z;

            // C2a
            v2   <= v1;
            tag2 <= tag1;
            c2x  <= c1x;
            c2y  <= c1y;
            c2z  <= c1z;
            t2_x <= t_x;
            t2_y <= t_y;
            t2_z <= t_z;
            hl2_x <= p1hl_x;
            hl2_y <= p1hl_y;
            hl2_z <= p1hl_z;

            // C2b
            v3   <= v2;
            tag3 <= tag2;
            c3x  <= c2x;
            c3y  <= c2y;
            c3z  <= c2z;
            sq3_x <= sq_x;
            sq3_y <= sq_y;
            sq3_z <= sq_z;

            // C2c
            v4   <= v3;
            tag4 <= tag3;
            c4x  <= c3x;
            c4y  <= c3y;
            c4z  <= c3z;
            psum4  <= psum;
            sq4_z  <= sq3_z;

            // C3
            v5     <= v4;
            mag2_5 <= mag2;
            tag_rs <= {tag4, deg_c, c4z, c4y, c4x};
        end
    end

    // ---- RS：倒数平方根单元（18 级），c 和 deg 跟着 tag 走 ----
    logic             rs_valid;
    logic             rs_ready;
    logic [TW_RS-1:0] rs_tag;
    logic [19:0]      rs_y;
    logic [5:0]       rs_s;

    sru_rsqrt #(.TW(TW_RS)) u_rsqrt (
        .clk       (clk),
        .rst       (rst),
        .lut_we    (lut_we),
        .lut_addr  (lut_addr),
        .lut_wdata (lut_wdata),
        .s_valid   (v5 && en),
        .s_ready   (rs_ready),
        .s_tag     (tag_rs),
        .s_x       (mag2_5),
        .m_valid   (rs_valid),
        .m_ready   (en),
        .m_tag     (rs_tag),
        .m_y       (rs_y),
        .m_s       (rs_s)
    );

    // ---- C4：num = c * y ----
    wire logic signed [CW-1:0] c5x, c5y, c5z;
    assign c5x = rs_tag[0    +: CW];
    assign c5y = rs_tag[CW   +: CW];
    assign c5z = rs_tag[2*CW +: CW];
    wire logic        deg5_c;
    assign deg5_c = rs_tag[3*CW];
    wire logic [TW-1:0] usr5;
    assign usr5 = rs_tag[3*CW+1 +: TW];

    // sru_rsqrt 的 y < 2^19，按 20 位有符号看是正数，乘法才按有符号做。
    wire logic signed [19:0] ys;
    assign ys = rs_y;

    wire logic signed [NUMW-1:0] numx, numy, numz;
    assign numx = c5x * ys;
    assign numy = c5y * ys;
    assign numz = c5z * ys;

    // den_exp = s - 14，s ∈ [31, 50]；mag2 = 0 时 s = 0，6 位回绕成 50（乘 0 后无害）。
    wire logic [5:0] den_c;
    assign den_c = 6'(rs_s) - 6'd14;

    logic                 v6;
    logic [TW-1:0]        tag6;
    logic                 deg6;
    logic [5:0]           den6;
    logic signed [NUMW-1:0] num6x, num6y, num6z;

    always_ff @(posedge clk) begin
        if (rst) begin
            v6 <= 1'b0;
        end else if (en) begin
            v6   <= rs_valid;
            tag6 <= usr5;
            deg6 <= deg5_c;
            den6 <= den_c;
            num6x <= numx;
            num6y <= numy;
            num6z <= numz;
        end
    end

    // ---- C5：带符号的半个 ----
    wire logic [NUMW-1:0] half_n;
    assign half_n = NUMW'(1) << (den6 - 6'd1);

    wire logic signed [NUMW:0] addx_n, addy_n, addz_n;
    assign addx_n = (num6x > 0) ? $signed({1'b0, half_n})
                 : (num6x < 0) ? -$signed({1'b0, half_n}) : {(NUMW+1){1'b0}};
    assign addy_n = (num6y > 0) ? $signed({1'b0, half_n})
                 : (num6y < 0) ? -$signed({1'b0, half_n}) : {(NUMW+1){1'b0}};
    assign addz_n = (num6z > 0) ? $signed({1'b0, half_n})
                 : (num6z < 0) ? -$signed({1'b0, half_n}) : {(NUMW+1){1'b0}};

    logic                 v7;
    logic [TW-1:0]        tag7;
    logic                 deg7;
    logic [5:0]           den7;
    logic signed [NUMW:0] add7x, add7y, add7z;
    logic signed [NUMW-1:0] num7x, num7y, num7z;

    // ---- C6：num + 带符号的半个 ----
    wire logic signed [NUMW:0] extx_n, exty_n, extz_n;
    assign extx_n = {{1{num6x[NUMW-1]}}, num6x};
    assign exty_n = {{1{num6y[NUMW-1]}}, num6y};
    assign extz_n = {{1{num6z[NUMW-1]}}, num6z};

    wire logic signed [NUMW:0] sumx_n, sumy_n, sumz_n;
    assign sumx_n = extx_n + addx_n;
    assign sumy_n = exty_n + addy_n;
    assign sumz_n = extz_n + addz_n;

    logic                 v8;
    logic [TW-1:0]        tag8;
    logic                 deg8;
    logic [5:0]           den8;
    logic signed [NUMW:0] sum8x, sum8y, sum8z;

    // ---- C7：算术右移、输出寄存器 ----
    wire logic signed [NUMW:0] shx, shy, shz;
    assign shx = sum8x >>> den8;
    assign shy = sum8y >>> den8;
    assign shz = sum8z >>> den8;

    logic v9;

    always_ff @(posedge clk) begin
        if (rst) begin
            v7 <= 1'b0;
            v8 <= 1'b0;
            v9 <= 1'b0;
        end else if (en) begin
            // C5
            v7   <= v6;
            tag7 <= tag6;
            deg7 <= deg6;
            den7 <= den6;
            add7x <= addx_n;
            add7y <= addy_n;
            add7z <= addz_n;
            num7x <= num6x;
            num7y <= num6y;
            num7z <= num6z;
            // C6
            v8   <= v7;
            tag8 <= tag7;
            deg8 <= deg7;
            den8 <= den7;
            sum8x <= num7x + add7x;
            sum8y <= num7y + add7y;
            sum8z <= num7z + add7z;
            // C7
            v9       <= v8;
            m_tag    <= tag8;
            m_n[15:0]  <= shx[15:0];
            m_n[31:16] <= shy[15:0];
            // mag2 = 0：金模型输出 (0, 0, 16384)。
            m_n[47:32] <= deg8 ? 16'sd16384 : shz[15:0];
        end
    end

    assign m_valid = v9;

endmodule
`default_nettype wire
