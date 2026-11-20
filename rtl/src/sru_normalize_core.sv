`default_nettype none
// 法线归一化核心：三分量整数 c -> 单位法线（Q1.14，三个 16 位有符号），
// 逐位对齐金模型 `sru.core.normal.normal_from_tangents` 与
// `sru.core.fill._normalize_q14` 共用的那一段：
//
//   mag2 = c.x^2 + c.y^2 + c.z^2
//   mag2 == 0：输出 (0, 0, 16384)
//   (y, s) = rsqrt_unit(mag2)                       （sru_rsqrt，11 级）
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
//   每级只放一层乘法，乘积各占一个 DSP 块。
//
// 流水线 15 级、II = 1（每级一组寄存器，整条流水线共用一个全局使能
// en = !m_valid || m_ready，s_ready = en）：
//   C1 平方的 9 个乘积（三分量 x 三个），同时寄存 c；
//   C2 拼回 c^2、求和得 mag2，把 c 和「mag2 == 0」标志一起塞进 rsqrt 的 tag；
//   RS rsqrt 11 级（sru_rsqrt 原样实例化，tag 带 c，输出时与 y、s 对齐）；
//   C3 num = c * y（3 个 32x20 乘法）；
//   C4 舍入右移、输出寄存器。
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

    // 绝对值（CW 位无符号）。这里 |c| < 2^(CW-1)，所以不会和 -2^(CW-1) 的补码位型混淆。
    wire logic [CW-1:0] mag_x, mag_y, mag_z;
    assign mag_x = c_in_x[CW-1] ? (~c_in_x + CW'(1)) : c_in_x;
    assign mag_y = c_in_y[CW-1] ? (~c_in_y + CW'(1)) : c_in_y;
    assign mag_z = c_in_z[CW-1] ? (~c_in_z + CW'(1)) : c_in_z;

    wire logic [HI-1:0] hix, hiy, hiz;
    wire logic [LO-1:0] lox, loy, loz;
    assign hix = mag_x[CW-1:LO];
    assign hiy = mag_y[CW-1:LO];
    assign hiz = mag_z[CW-1:LO];
    assign lox = mag_x[LO-1:0];
    assign loy = mag_y[LO-1:0];
    assign loz = mag_z[LO-1:0];

    // 三个 16x16 乘积：hi^2、hi*lo、lo^2（都按无符号算，绝对值没有符号问题）。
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

    // ---- C1 寄存器：9 个乘积 + 三分量 c ----
    logic                v1;
    logic [TW-1:0]       tag1;
    logic signed [CW-1:0] c1x, c1y, c1z;
    logic [2*HI-1:0]     p1hh_x, p1hh_y, p1hh_z;
    logic [HI+LO-1:0]    p1hl_x, p1hl_y, p1hl_z;
    logic [2*LO-1:0]     p1ll_x, p1ll_y, p1ll_z;

    always_ff @(posedge clk) begin
        if (rst) begin
            v1 <= 1'b0;
        end else if (en) begin
            v1     <= s_valid;
            tag1   <= s_tag;
            c1x    <= c_in_x;
            c1y    <= c_in_y;
            c1z    <= c_in_z;
            p1hh_x <= hh_x;
            p1hh_y <= hh_y;
            p1hh_z <= hh_z;
            p1hl_x <= hl_x;
            p1hl_y <= hl_y;
            p1hl_z <= hl_z;
            p1ll_x <= ll_x;
            p1ll_y <= ll_y;
            p1ll_z <= ll_z;
        end
    end

    // ---- C2 的组合部分：拼回 c^2，三项求和 ----
    wire logic [SQW-1:0] ehh_x, ehl_x, ell_x;
    wire logic [SQW-1:0] ehh_y, ehl_y, ell_y;
    wire logic [SQW-1:0] ehh_z, ehl_z, ell_z;
    assign ehh_x = p1hh_x;                  // 无符号，高位补 0
    assign ehl_x = p1hl_x;
    assign ell_x = p1ll_x;
    assign ehh_y = p1hh_y;
    assign ehl_y = p1hl_y;
    assign ell_y = p1ll_y;
    assign ehh_z = p1hh_z;
    assign ehl_z = p1hl_z;
    assign ell_z = p1ll_z;

    wire logic [SQW-1:0] sq_x, sq_y, sq_z;
    assign sq_x = (ehh_x << (2*LO)) + (ehl_x << (LO+1)) + ell_x;
    assign sq_y = (ehh_y << (2*LO)) + (ehl_y << (LO+1)) + ell_y;
    assign sq_z = (ehh_z << (2*LO)) + (ehl_z << (LO+1)) + ell_z;

    // |c| < 2^31 时 c^2 < 2^62、三项和 < 3*2^60 < 2^62，63 位足够。
    wire logic [62:0] mag2;
    assign mag2 = sq_x[62:0] + sq_y[62:0] + sq_z[62:0];

    wire logic deg_c;
    assign deg_c = (mag2 == 63'd0);

    // ---- C2 寄存器：mag2、rsqrt 的 tag（带 c 和 deg） ----
    logic             v2;
    logic [62:0]      mag2_2;
    logic [TW_RS-1:0] tag_rs;

    always_ff @(posedge clk) begin
        if (rst) begin
            v2 <= 1'b0;
        end else if (en) begin
            v2     <= v1;
            mag2_2 <= mag2;
            tag_rs <= {tag1, deg_c, c1z, c1y, c1x};
        end
    end

    // ---- RS：倒数平方根单元（11 级），c 和 deg 跟着 tag 走 ----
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
        .s_valid   (v2 && en),
        .s_ready   (rs_ready),
        .s_tag     (tag_rs),
        .s_x       (mag2_2),
        .m_valid   (rs_valid),
        .m_ready   (en),
        .m_tag     (rs_tag),
        .m_y       (rs_y),
        .m_s       (rs_s)
    );

    // ---- C3 的组合部分：num = c * y ----
    wire logic signed [CW-1:0] c3x, c3y, c3z;
    assign c3x = rs_tag[0    +: CW];
    assign c3y = rs_tag[CW   +: CW];
    assign c3z = rs_tag[2*CW +: CW];
    wire logic        deg3_c;
    assign deg3_c = rs_tag[3*CW];
    wire logic [TW-1:0] usr3;
    assign usr3 = rs_tag[3*CW+1 +: TW];

    // sru_rsqrt 的 y < 2^19，按 20 位有符号看是正数，乘法才按有符号做。
    wire logic signed [19:0] ys;
    assign ys = rs_y;

    wire logic signed [NUMW-1:0] numx, numy, numz;
    assign numx = c3x * ys;
    assign numy = c3y * ys;
    assign numz = c3z * ys;

    // den_exp = s - 14，s ∈ [31, 50]；mag2 = 0 时 s = 0，6 位回绕成 50（乘 0 后无害）。
    wire logic [5:0] den_c;
    assign den_c = 6'(rs_s) - 6'd14;

    // ---- C3 寄存器：num、den_exp、deg、tag ----
    logic                 v3;
    logic [TW-1:0]        tag3;
    logic                 deg3;
    logic [5:0]           den3;
    logic signed [NUMW-1:0] num3x, num3y, num3z;

    always_ff @(posedge clk) begin
        if (rst) begin
            v3 <= 1'b0;
        end else if (en) begin
            v3   <= rs_valid;
            tag3 <= usr3;
            deg3 <= deg3_c;
            den3 <= den_c;
            num3x <= numx;
            num3y <= numy;
            num3z <= numz;
        end
    end

    // ---- C4 的组合部分：舍入右移 ----
    wire logic [NUMW-1:0] half_x, half_y, half_z;
    assign half_x = NUMW'(1) << (den3 - 6'd1);
    assign half_y = NUMW'(1) << (den3 - 6'd1);
    assign half_z = NUMW'(1) << (den3 - 6'd1);

    // sign(num)：正加半个、负减半个、零不加。
    wire logic signed [NUMW:0] addx, addy, addz;
    assign addx = (num3x > 0) ? $signed({1'b0, half_x})
                : (num3x < 0) ? -$signed({1'b0, half_x}) : {(NUMW+1){1'b0}};
    assign addy = (num3y > 0) ? $signed({1'b0, half_y})
                : (num3y < 0) ? -$signed({1'b0, half_y}) : {(NUMW+1){1'b0}};
    assign addz = (num3z > 0) ? $signed({1'b0, half_z})
                : (num3z < 0) ? -$signed({1'b0, half_z}) : {(NUMW+1){1'b0}};

    wire logic signed [NUMW:0] extx, exty, extz;
    assign extx = {{1{num3x[NUMW-1]}}, num3x};
    assign exty = {{1{num3y[NUMW-1]}}, num3y};
    assign extz = {{1{num3z[NUMW-1]}}, num3z};

    wire logic signed [NUMW:0] sumx, sumy, sumz;
    assign sumx = extx + addx;
    assign sumy = exty + addy;
    assign sumz = extz + addz;

    wire logic signed [NUMW:0] shx, shy, shz;
    assign shx = sumx >>> den3;
    assign shy = sumy >>> den3;
    assign shz = sumz >>> den3;

    // ---- C4 寄存器：输出直接来自寄存器 ----
    logic v4;

    always_ff @(posedge clk) begin
        if (rst) begin
            v4 <= 1'b0;
        end else if (en) begin
            v4       <= v3;
            m_tag    <= tag3;
            m_n[15:0]  <= shx[15:0];
            m_n[31:16] <= shy[15:0];
            // mag2 = 0：金模型输出 (0, 0, 16384)。
            m_n[47:32] <= deg3 ? 16'sd16384 : shz[15:0];
        end
    end

    assign m_valid = v4;

endmodule
`default_nettype wire
