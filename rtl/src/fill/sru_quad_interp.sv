`default_nettype none
// 微四边形属性插值单元（可见性一级：每个被覆盖像素的深度 / u / v）。
//
// 逐位对齐 `sru/core/fill.py::_fill_quads` 的 exact_interp 属性段（四角点各一组属性
// a0..a3，每个通道分开算）：
//   w01 = max(s1 *  e12, 0)   w11 = max(s1 * (-ed), 0)   w21 = max(s1 * e01, 0)
//   w02 = max(s2 *  e23, 0)   w22 = max(s2 * e30, 0)   w32 = max(s2 * ed, 0)
//   den1 = max(w01 + w11 + w21, 1)      den2 = max(w02 + w22 + w32, 1)
//   one  = (w01*a0 + w11*a1 + w21*a2 + den1//2) // den1     （t1 为真的像素）
//   two  = (w02*a0 + w22*a2 + w32*a3 + den2//2) // den2     （t2 为真的像素）
//   结果 = t1 ? one : two
// 硬件按 t1 只算被选中的那个三角形：t1 时 (wA, wB, wC, aA, aB, aC) =
// (w01, w11, w21, a0, a1, a2)，否则 (w02, w22, w32, a0, a2, a3)；den 同理只算一组。
// 属性只支持内建的深度、u、v（NCH 路同样的电路，以后加法线三路），不是通用插值器。
//
// 位宽（与金模型相同的整数语义）：
//   边函数 EW = 44 位有符号（覆盖单元保证在 43 位以内，取 44 位留余量；所以 w11 里的
//   -s_ed 不会在有符号 44 位里溢出）；
//   权重 = max(±边函数, 0) -> EW 位无符号（三个权重之和 < 2^45，den 用 EW+2 = 46 位）；
//   属性 AW = 32 位有符号；
//   乘积只保留低 64 位（乘加溢出按 2^64 回绕，与金模型的 int64 相同）；
//   除法 sru_div_floor #(.NW(64), .DW(46))（向下取整），结果取商的低 AW 位。
//
// 乘法：每个通道三组「EW 位无符号 × AW 位有符号」，每组拆 4 个部分积 ——
//   w = wlo + whi*2^SW（SW = EW/2 = 22），a = alo + ahi*2^AL（AL = AW/2 = 16，alo 无符号、
//   ahi 有符号），于是 w*a = wlo*alo + wlo*ahi*2^16 + whi*alo*2^22 + whi*ahi*2^38，
//   四个乘积都是 22x16（不超过 27x27，一个 DSP 一块），每通道 3x4 = 12 个乘法器、
//   三个通道共 36 个。每个乘积先零/符号扩展到 64 位再按常数移位（移位只是连线），
//   然后和 den//2 一起进 13 项（12 个部分积 + den//2）加法树。
//
// 流水线（II = 1）：算术段 R1..R6 共 6 拍，再接 sru_div_floor（每级一位，66 拍）：
//   R1 六个权重 + 按 t1 选三角形与三个角点属性
//   R2 12 个部分积；同时 wA+wB
//   R3 部分积两两相加（6 项）；den = max(wA+wB+wC, 1)
//   R4 6 项相加 -> 4 项，第 4 项是 den//2
//   R5 4 项 -> 2 项
//   R6 2 项 -> 被除数
//   DIV sru_div_floor（每级一位长除法，66 拍）-> 商的低 32 位
// 每级寄存器之间最多一层乘法或一层（两输入）加法。
//
// 输出缓冲与冻结（2026-11-23）：算术段与除法器都由使能 en 一起前进，en 是输出端
// skid 缓冲的 s_ready 寄存器。原来 en = !div_valid[0] || m_ready 是组合的，m_ready
// 要穿过一层选择再扇出到全部流水线寄存器（单独布局时差 0.39 ns、110 个终点）；
// 现在 m_ready 只到 skid 自己的使能（1 位寄存器），en 是寄存器输出，另外复制 ENC 份
// 分别驱动几个通道 / 共享链，把扇出摊开。skid 与 sru_stream_reg 同一结构（两项深度，
// 输出级 + 一级 skid），所以 latency 不是固定值：调用方必须按 valid 握手，不能按固定
// 拍数对齐（sru_fill_lane 已把像素坐标放进本单元的 tag，不再用延迟线）。
// 除法器（sru_div_floor）自己的使能是 !m_valid || m_ready，这里 m_ready = en，
// 并把它的 s_valid 也按 en 门控，所以冻结时除法器不会把同一笔输入收两遍。
//
// 同步、高有效复位；valid 链在复位里清零，数据寄存器不复位；没有上电初值。

module sru_quad_interp #(
    parameter int TW  = 32,
    parameter int EW  = 44,
    parameter int NCH = 3,       // 属性通道数（深度、u、v；以后加法线三路）
    parameter int AW  = 32       // 每个通道的位宽（有符号）
) (
    input  wire logic                   clk,
    input  wire logic                   rst,
    // 上游：每个被覆盖的像素一条（接 sru_quad_raster 的输出）
    input  wire logic                   s_valid,
    output logic                        s_ready,
    input  wire logic [TW-1:0]          s_tag,
    input  wire logic                   s_t1,
    input  wire logic signed [1:0]      s_s1,
    input  wire logic signed [1:0]      s_s2,
    input  wire logic signed [EW-1:0]   s_e01,
    input  wire logic signed [EW-1:0]   s_e12,
    input  wire logic signed [EW-1:0]   s_e23,
    input  wire logic signed [EW-1:0]   s_e30,
    input  wire logic signed [EW-1:0]   s_ed,
    input  wire logic [NCH*4*AW-1:0]    s_attr,    // 通道 ch、角点 i 的属性在 [(ch*4 + i)*AW +: AW]
    // 下游：每个像素一条
    output logic                        m_valid,
    input  wire logic                   m_ready,
    output logic [TW-1:0]               m_tag,
    output logic [NCH*AW-1:0]           m_val      // 通道 ch 的插值结果在 [ch*AW +: AW]
);

    // ---------------------------------------------------------------- 位宽
    localparam int DW  = EW + 2;      // 46：den（三个权重之和上界 < 2^45）
    localparam int SW  = EW / 2;      // 22：权重低半段（无符号）
    localparam int WH  = EW - SW;     // 22：权重高半段（无符号）
    localparam int AL  = AW / 2;      // 16：属性低半段（无符号）
    localparam int AH  = AW - AL;     // 16：属性高半段（有符号）
    localparam int P00 = SW + AL;     // 38：wlo*alo
    localparam int P01 = SW + AH;     // 38：wlo*ahi
    localparam int P10 = WH + AL;     // 38：whi*alo
    localparam int P11 = WH + AH;     // 38：whi*ahi
    localparam int NWD = 64;          // 乘积 / 被除数的位宽
    localparam int ENC = 8;           // 使能寄存器的份数（摊扇出）

    // ---------------------------------------------------------------- 组合：权重与三角形选择
    function automatic logic signed [EW-1:0] sscale(input logic signed [1:0] s,
                                                    input logic signed [EW-1:0] e);
        if (s == 2'sd1) return e;
        if (s == -2'sd1) return -e;
        return '0;
    endfunction

    // max(v, 0) 的 EW 位无符号表示。
    function automatic logic [EW-1:0] wpos(input logic signed [EW-1:0] v);
        return (v > 0) ? v : {EW{1'b0}};
    endfunction

    wire logic [EW-1:0] w01 = wpos(sscale(s_s1, s_e12));
    wire logic [EW-1:0] w11 = wpos(sscale(s_s1, -s_ed));
    wire logic [EW-1:0] w21 = wpos(sscale(s_s1, s_e01));
    wire logic [EW-1:0] w02 = wpos(sscale(s_s2, s_e23));
    wire logic [EW-1:0] w22 = wpos(sscale(s_s2, s_e30));
    wire logic [EW-1:0] w32 = wpos(sscale(s_s2, s_ed));

    wire logic [EW-1:0] wA_w = s_t1 ? w01 : w02;
    wire logic [EW-1:0] wB_w = s_t1 ? w11 : w22;
    wire logic [EW-1:0] wC_w = s_t1 ? w21 : w32;

    // ---------------------------------------------------------------- 乘法器（每级之间一层乘法）
    // 两个操作数先扩展到结果位宽再相乘：SystemVerilog 的 `*` 结果位宽是最大操作数位宽，
    // 直接在窄操作数上乘会丢掉高半段。
    function automatic logic signed [P00-1:0] mul_uu00(input logic [SW-1:0] w,
                                                       input logic [AL-1:0] a);
        logic signed [P00-1:0] x, y;
        x = $signed({{(P00-SW){1'b0}}, w});
        y = $signed({{(P00-AL){1'b0}}, a});
        return x * y;
    endfunction

    function automatic logic signed [P01-1:0] mul_us01(input logic [SW-1:0] w,
                                                       input logic signed [AH-1:0] a);
        logic signed [P01-1:0] x, y;
        x = $signed({{(P01-SW){1'b0}}, w});
        y = {{(P01-AH){a[AH-1]}}, a};
        return x * y;
    endfunction

    function automatic logic signed [P10-1:0] mul_uu10(input logic [WH-1:0] w,
                                                       input logic [AL-1:0] a);
        logic signed [P10-1:0] x, y;
        x = $signed({{(P10-WH){1'b0}}, w});
        y = $signed({{(P10-AL){1'b0}}, a});
        return x * y;
    endfunction

    function automatic logic signed [P11-1:0] mul_us11(input logic [WH-1:0] w,
                                                       input logic signed [AH-1:0] a);
        logic signed [P11-1:0] x, y;
        x = $signed({{(P11-WH){1'b0}}, w});
        y = {{(P11-AH){a[AH-1]}}, a};
        return x * y;
    endfunction

    // ---------------------------------------------------------------- R1：权重与选中的属性
    logic              r1_valid;
    logic [TW-1:0]     r1_tag;
    logic [EW-1:0]     r1_wA, r1_wB, r1_wC;

    // ---------------------------------------------------------------- R2：部分积与 wA+wB
    logic              r2_valid;
    logic [TW-1:0]     r2_tag;
    logic [EW:0]       r2_sab;        // 45 位：wA + wB（无符号）
    logic [EW-1:0]     r2_wC;

    // ---------------------------------------------------------------- R3..R6：den 与 valid / tag 链
    logic              r3_valid, r4_valid, r5_valid, r6_valid;
    logic [TW-1:0]     r3_tag, r4_tag, r5_tag, r6_tag;
    logic [DW-1:0]     r3_den, r4_den, r5_den, r6_den;

    wire logic [DW-1:0] den_w = {1'b0, r2_sab} + {{(DW-EW){1'b0}}, r2_wC};
    wire logic [DW-1:0] den_v = (den_w == {DW{1'b0}}) ? {{(DW-1){1'b0}}, 1'b1} : den_w;

    // ---------------------------------------------------------------- 握手与使能
    logic              div_valid [NCH];
    logic [TW-1:0]     div_tag   [NCH];
    logic signed [NWD-1:0] div_quo [NCH];

    // 输出缓冲的两个槽（out 就是 m_*）
    logic              out_valid;
    logic [TW-1:0]     out_tag;
    logic [NCH*AW-1:0] out_val;
    logic              skid_valid;
    logic [TW-1:0]     skid_tag;
    logic [NCH*AW-1:0] skid_val;

    // 输出缓冲的输入（除法器通道 0 的输出）。
    logic              sk_valid;
    logic [TW-1:0]     sk_tag;
    logic [NCH*AW-1:0] sk_val;
    logic              take;            // 出口这一拍取走一条
    logic [1:0]        occ_now;         // 两个槽里现有的条数
    logic [1:0]        occ_next;        // 下一拍的条数
    logic              room_w;          // 下一拍还放得下一条
    logic              en_now;          // 本拍收不收（= en[] 的值，由当前占用数直接算）

    assign take    = out_valid && m_ready;
    assign occ_now = 2'(out_valid) + 2'(skid_valid);
    assign en_now  = (occ_now < 2'd2);

    always_comb begin
        occ_next = occ_now;
        if (en_now && sk_valid && !take) occ_next = occ_now + 2'd1;
        if (take && !(en_now && sk_valid)) occ_next = occ_now - 2'd1;
    end

    // 使能：这一拍流水线前进 / 输出缓冲收一条。取「下一拍的占用数 < 2」，
    // 所以它恰好等于 (occ < 2)，既不丢数据也不多停一拍。
    // 复制 ENC 份（同一个 D 输入、同一个时钟，值必然相同），每份驱动一组寄存器，
    // 把扇出摊开：EN_SH 驱动共享链，EN_DIV 驱动除法器的 m_ready，
    // ENC-2 份分别驱动各通道的算术寄存器，最后一份就是 s_ready。
    logic              en [ENC];
    genvar ge;
    generate
        for (ge = 0; ge < ENC; ge++) begin : g_en
            always_ff @(posedge clk) begin
                if (rst) en[ge] <= 1'b0;
                else     en[ge] <= room_w;
            end
        end
    endgenerate

    localparam int EN_SH    = 6;      // 共享链（valid / tag / 权重 / den）
    localparam int EN_DIV   = 7;      // 除法器的 m_ready 与输入门控

    assign s_ready = en[0];
    assign room_w  = (occ_next < 2'd2);

    // ---------------------------------------------------------------- 各通道（电路完全相同）
    genvar gch;
    generate
        for (gch = 0; gch < NCH; gch++) begin : g_ch
            // 属性按 t1 选：(a0, a1, a2) 或 (a0, a2, a3)
            wire logic signed [AW-1:0] aA_w = $signed(s_attr[(gch*4 + 0)*AW +: AW]);
            wire logic signed [AW-1:0] aB_w = s_t1
                ? $signed(s_attr[(gch*4 + 1)*AW +: AW])
                : $signed(s_attr[(gch*4 + 2)*AW +: AW]);
            wire logic signed [AW-1:0] aC_w = s_t1
                ? $signed(s_attr[(gch*4 + 2)*AW +: AW])
                : $signed(s_attr[(gch*4 + 3)*AW +: AW]);

            // R1
            logic signed [AW-1:0] r1_a [3];

            // R2：三组乘积，各 4 个部分积
            logic signed [P00-1:0] r2_p00 [3];
            logic signed [P01-1:0] r2_p01 [3];
            logic signed [P10-1:0] r2_p10 [3];
            logic signed [P11-1:0] r2_p11 [3];

            // R3..R6：加法树
            logic signed [NWD-1:0] r3_s [6];
            logic signed [NWD-1:0] r4_s [4];
            logic signed [NWD-1:0] r5_s [2];
            logic signed [NWD-1:0] r6_num;

            // den // 2 的 64 位形式（R4 加进树里；den >= 1，右移是连线）
            wire logic signed [NWD-1:0] half_w =
                $signed({{(NWD-DW){1'b0}}, r3_den}) >>> 1;

            always_ff @(posedge clk) begin
                if (en[gch]) begin
                    r1_a[0] <= aA_w;
                    r1_a[1] <= aB_w;
                    r1_a[2] <= aC_w;
                end
            end

            // R1 里三个权重（供 4 个部分积取低 / 高半段）
            wire logic [EW-1:0] wsel [3];
            assign wsel[0] = r1_wA;
            assign wsel[1] = r1_wB;
            assign wsel[2] = r1_wC;

            always_ff @(posedge clk) begin
                if (en[gch]) begin
                    for (int k = 0; k < 3; k++) begin
                        r2_p00[k] <= mul_uu00(wsel[k][SW-1:0], r1_a[k][AL-1:0]);
                        r2_p01[k] <= mul_us01(wsel[k][SW-1:0], $signed(r1_a[k][AW-1:AL]));
                        r2_p10[k] <= mul_uu10(wsel[k][EW-1:SW], r1_a[k][AL-1:0]);
                        r2_p11[k] <= mul_us11(wsel[k][EW-1:SW], $signed(r1_a[k][AW-1:AL]));
                    end
                end
            end

            always_ff @(posedge clk) begin
                if (en[gch]) begin
                    r3_s[0] <= $signed({{(NWD-P00){1'b0}}, r2_p00[0]})
                             + ($signed({{(NWD-P01){r2_p01[0][P01-1]}}, r2_p01[0]}) <<< AL);
                    r3_s[1] <= $signed({{(NWD-P10){1'b0}}, r2_p10[0]})
                             + ($signed({{(NWD-P11){r2_p11[0][P11-1]}}, r2_p11[0]}) <<< (SW + AL));
                    r3_s[2] <= $signed({{(NWD-P00){1'b0}}, r2_p00[1]})
                             + ($signed({{(NWD-P01){r2_p01[1][P01-1]}}, r2_p01[1]}) <<< AL);
                    r3_s[3] <= $signed({{(NWD-P10){1'b0}}, r2_p10[1]})
                             + ($signed({{(NWD-P11){r2_p11[1][P11-1]}}, r2_p11[1]}) <<< (SW + AL));
                    r3_s[4] <= $signed({{(NWD-P00){1'b0}}, r2_p00[2]})
                             + ($signed({{(NWD-P01){r2_p01[2][P01-1]}}, r2_p01[2]}) <<< AL);
                    r3_s[5] <= $signed({{(NWD-P10){1'b0}}, r2_p10[2]})
                             + ($signed({{(NWD-P11){r2_p11[2][P11-1]}}, r2_p11[2]}) <<< (SW + AL));
                end
            end

            always_ff @(posedge clk) begin
                if (en[gch]) begin
                    r4_s[0] <= r3_s[0] + r3_s[1];
                    r4_s[1] <= r3_s[2] + r3_s[3];
                    r4_s[2] <= r3_s[4] + r3_s[5];
                    r4_s[3] <= half_w;
                    r5_s[0] <= r4_s[0] + r4_s[1];
                    r5_s[1] <= r4_s[2] + r4_s[3];
                    r6_num  <= r5_s[0] + r5_s[1];
                end
            end

            sru_div_floor #(.NW(NWD), .DW(DW), .TW(TW), .BITS_PER_STAGE(1)) u_div (
                .clk     (clk),
                .rst     (rst),
                .s_valid (r6_valid && en[EN_DIV]),
                .s_ready (),
                .s_tag   (r6_tag),
                .s_num   (r6_num),
                .s_den   (r6_den),
                .m_valid (div_valid[gch]),
                .m_ready (en[EN_DIV]),
                .m_tag   (div_tag[gch]),
                .m_quo   (div_quo[gch])
            );
        end
    endgenerate

    // ---------------------------------------------------------------- 流水线寄存器
    always_ff @(posedge clk) begin
        if (rst) begin
            r1_valid <= 1'b0;
            r2_valid <= 1'b0;
            r3_valid <= 1'b0;
            r4_valid <= 1'b0;
            r5_valid <= 1'b0;
            r6_valid <= 1'b0;
        end else if (en[EN_SH]) begin
            r1_valid <= s_valid;
            r1_tag   <= s_tag;
            r1_wA    <= wA_w;
            r1_wB    <= wB_w;
            r1_wC    <= wC_w;

            r2_valid <= r1_valid;
            r2_tag   <= r1_tag;
            r2_sab   <= {1'b0, r1_wA} + {1'b0, r1_wB};
            r2_wC    <= r1_wC;

            r3_valid <= r2_valid;
            r3_tag   <= r2_tag;
            r3_den   <= den_v;

            r4_valid <= r3_valid;
            r4_tag   <= r3_tag;
            r4_den   <= r3_den;

            r5_valid <= r4_valid;
            r5_tag   <= r4_tag;
            r5_den   <= r4_den;

            r6_valid <= r5_valid;
            r6_tag   <= r5_tag;
            r6_den   <= r5_den;
        end
    end

    // ---------------------------------------------------------------- 输出缓冲（两项深度）
    // 两个槽：out（就是 m_*）与 skid，出口取 out、入口先补 out 再补 skid。
    always_comb begin
        sk_valid = div_valid[0];
        sk_tag   = div_tag[0];
        for (int c = 0; c < NCH; c++) begin
            sk_val[c*AW +: AW] = div_quo[c][AW-1:0];
        end
    end

    logic        accept;

    assign accept = en[0] && sk_valid;

    logic            n_out_valid;
    logic [TW-1:0]   n_out_tag;
    logic [NCH*AW-1:0] n_out_val;
    logic            n_skid_valid;
    logic [TW-1:0]   n_skid_tag;
    logic [NCH*AW-1:0] n_skid_val;

    always_comb begin
        n_out_valid  = out_valid;
        n_out_tag    = out_tag;
        n_out_val    = out_val;
        n_skid_valid = skid_valid;
        n_skid_tag   = skid_tag;
        n_skid_val   = skid_val;
        // 出口
        if (take) n_out_valid = 1'b0;
        // skid 搬进 out
        if (skid_valid && (!out_valid || take)) begin
            n_out_valid  = 1'b1;
            n_out_tag    = skid_tag;
            n_out_val    = skid_val;
            n_skid_valid = 1'b0;
        end
        // 入口：先放 out，其次 skid
        if (accept) begin
            if (!n_out_valid) begin
                n_out_valid = 1'b1;
                n_out_tag   = sk_tag;
                n_out_val   = sk_val;
            end else begin
                n_skid_valid = 1'b1;
                n_skid_tag   = sk_tag;
                n_skid_val   = sk_val;
            end
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            out_valid  <= 1'b0;
            out_tag    <= '0;
            out_val    <= '0;
            skid_valid <= 1'b0;
            skid_tag   <= '0;
            skid_val   <= '0;
        end else begin
            out_valid  <= n_out_valid;
            out_tag    <= n_out_tag;
            out_val    <= n_out_val;
            skid_valid <= n_skid_valid;
            skid_tag   <= n_skid_tag;
            skid_val   <= n_skid_val;
        end
    end

    // ---------------------------------------------------------------- 输出
    assign m_valid = out_valid;
    assign m_tag   = out_tag;
    assign m_val   = out_val;

    // ---------------------------------------------------------------- 断言（仿真）
    // 各通道的除法器由同样的输入驱动，握手必须逐拍一致；不一致说明接线错了。
    // synthesis translate_off
    generate
        for (gch = 0; gch < NCH; gch++) begin : g_chk
            always_ff @(posedge clk) begin
                if (!rst && (div_valid[gch] !== div_valid[0])) begin
                    $display("QUAD_INTERP_HANDSHAKE valid ch=%0d %b != %b", gch,
                             div_valid[gch], div_valid[0]);
                    $fatal(1);
                end
            end
        end
    endgenerate
    // synthesis translate_on

endmodule
`default_nettype wire
