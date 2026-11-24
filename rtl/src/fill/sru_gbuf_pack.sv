`default_nettype none
// G-buffer 打包：八面体法线编码 + 64 位字拼装，逐位对齐金模型
// `sru.core.normal.oct_encode` 与 `sru.core.golden._pack_gbuffer`（规范 gbuffer-v0 0.2.0）。
//
// 金模型的算法（Q1.14 法线，三分量各 16 位有符号；深度 28 位无符号 Q16）：
//   l1 = |nx| + |ny| + |nz|；l1 == 0 时取 1
//   (r, s) = reciprocal(l1)                         1/l1 ≈ r / 2^s
//   ax = (|nx| * 255 * r + 2^(s-1)) >> s            （向下取整；非负，逻辑右移）
//   ay = (|ny| * 255 * r + 2^(s-1)) >> s
//   tx = sign(nx) * ax，ty = sign(ny) * ay
//   nz < 0 时用折叠前的 tx、ty：
//       tx' = sign(tx) * (255 - |ty|)，ty' = sign(ty) * (255 - |tx|)
//   tx、ty 各夹到 [-255, 255]
//   gdepth       = clip(depth >> 4, 0, 65535)
//   normal_field = (tx & 0x1FF) | ((ty & 0x1FF) << 9)
//   word         = (gdepth << 48) | (normal_field << 30) | (patch << 16) | low16
// l1 == 0 时不用真的改成 1：此时 |nx| = |ny| = |nz| = 0，倒数为 0 —— 任何 s >= 1
// 都有 (0 * r + 2^(s-1)) >> s = 0，与金模型取 l1 = 1 的结果相同。
// 折叠用的符号取的是**折叠前 tx / ty 的数值符号**（tx == 0 时为正），不是 nx / ny 的符号：
// ax 可能为 0 而 nx < 0，金模型按 `tx >= 0` 判符号，RTL 照此实现。
//
// 位宽统计（2026-11-20，`tools.rtl.cases_gbuf` 导出的全部真实法线 372240 条、
// 边界 222 条、随机 50000 条）：
//   l1 范围 1..49155（真实 16438..28382），位长 1..16；
//   (r, s) 取自 sru_recip：r 最大 2^24-1（真实最大 16722101），s = 23 + bl ∈ [24, 39]；
//   |n| * 255 最大 4178175（23 位，用 (x << 8) - x）；
//   乘积 |n|*255*r 最大 70_093_866_009_600 < 2^47；加 2^(s-1)（最大 2^38）后仍 < 2^47；
//   ax / ay 原始值（未夹）实测最大 255 / 255（真实 251 / 248）；
//   夹到 [-255, 255] 后正好占 9 位。
//
// 流水线 21 级、II = 1：内部倒数单元 sru_recip 原样实例化（14 级），
//   前面的组合逻辑算 |n|、l1 与 |n|*255，连同 depth / patch / low16 / 用户 tag /
//   符号位一起放进 sru_recip 的 tag 带过 14 级；之后 7 级（每级之间最多一层宽运算）：
//     M1 乘法：p = (|n| * 255) * r（两路，各 24x25 -> 48 位）；
//     M2 舍入与右移：a = (p + 2^(s-1)) >> s；
//     M3a 按 nx / ny 的符号取正负：tx = ±a；
//     M3b |tx| / |ty|（再一层取反加一）；
//     M3c d = 255 - |另一半|（一层减）；
//     M3d 下半球折叠：f = 折叠 ? (sign(tx) ? -d : d) : tx（一层取反加选择）；
//     M3e 夹到 [-255, 255] 并拼 64 位字（同时把 Q16 深度原样带出）并寄存输出。
//   M3a..M3d 原来挤在一级（取反 -> 取绝对值 -> 减 -> 折叠 -> 夹取，四层宽运算），
//   单独布局时差 0.85 ns，现在一层一级，延迟多 3 拍。
//   整条流水线共用一个全局使能 en = !m_valid || m_ready（s_ready = en）。
//   同步高有效复位；没有上电初值；valid 拉高后保持到握手、数据不变；valid 不组合依赖 ready。
//
// 查找表是 sru_recip 里的 256x10 同步读存储器，经 lut_* 写口写入（上层在复位之后、
// 开始送数据之前写满）。乘法器两个：24 x 25 位，都 <= 27x27，各映射一个 DSP 块。

module sru_gbuf_pack #(parameter int TW = 32) (
    input  wire logic            clk,
    input  wire logic            rst,
    // 倒数查找表写口，直通给内部的 sru_recip
    input  wire logic            lut_we,
    input  wire logic [7:0]      lut_addr,
    input  wire logic [9:0]      lut_wdata,
    // 上游
    input  wire logic            s_valid,
    output logic                 s_ready,
    input  wire logic [TW-1:0]   s_tag,
    input  wire logic [27:0]     s_depth,      // Q16 深度，无符号
    input  wire logic [3*16-1:0] s_n,          // {nz, ny, nx}，各 16 位有符号 Q1.14
    input  wire logic [13:0]     s_patch,
    input  wire logic [15:0]     s_low16,
    // 下游
    output logic                 m_valid,
    input  wire logic            m_ready,
    output logic [TW-1:0]        m_tag,
    output logic [27:0]          m_depth,      // 原样带出（z-buffer 比较用完整深度）
    output logic [63:0]          m_word
);

    // 送进 sru_recip 的 tag 布局（LSB 起）：nz_neg(1) | ny_neg(1) | nx_neg(1) |
    //   ay255(24) | ax255(24) | low16(16) | patch(14) | depth(28) | 用户 tag(TW)
    localparam int TW_RCP = TW + 28 + 14 + 16 + 24 + 24 + 3;

    // ---- 全局使能 ----
    wire logic en;
    assign en      = !m_valid || m_ready;
    assign s_ready = en;

    // ---- 输入组合逻辑：|n|、l1、|n| * 255、符号位 ----
    wire logic signed [16:0] nxs;              // 17 位有符号（放得下 -(-32768)）
    wire logic signed [16:0] nys;
    wire logic signed [16:0] nzs;
    assign nxs = $signed(s_n[15:0]);
    assign nys = $signed(s_n[31:16]);
    assign nzs = $signed(s_n[47:32]);

    wire logic [16:0] na_x;                    // |nx|，0..16385
    wire logic [16:0] na_y;
    wire logic [16:0] na_z;
    assign na_x = nxs[16] ? 17'(17'sd0 - nxs) : 17'(nxs);
    assign na_y = nys[16] ? 17'(17'sd0 - nys) : 17'(nys);
    assign na_z = nzs[16] ? 17'(17'sd0 - nzs) : 17'(nzs);

    wire logic [16:0] l1;                      // |nx|+|ny|+|nz|，0..49155
    assign l1 = na_x + na_y + na_z;

    // |n| * 255 = (|n| << 8) - |n|，最大 16385 * 255 = 4_178_175（23 位）
    wire logic [23:0] a255x;
    wire logic [23:0] a255y;
    assign a255x = (24'(na_x) << 8) - 24'(na_x);
    assign a255y = (24'(na_y) << 8) - 24'(na_y);

    wire logic nx_neg;                         // nx < 0（用于 tx 的符号）
    wire logic ny_neg;
    wire logic nz_neg;                         // nz < 0（下半球折叠）
    assign nx_neg = nxs[16];
    assign ny_neg = nys[16];
    assign nz_neg = nzs[16];

    // ---- 倒数单元：|n|、|n|*255、depth/patch/low16/用户 tag 与符号位放进 tag 带过 14 级 ----
    logic              rcp_valid;
    logic              rcp_ready;
    logic [TW_RCP-1:0] rcp_tag_in;
    logic [TW_RCP-1:0] rcp_tag;
    logic [24:0]       rcp_r;
    logic [5:0]        rcp_s;

    assign rcp_tag_in = {nz_neg, ny_neg, nx_neg, a255y, a255x,
                         s_low16, s_patch, s_depth, s_tag};

    sru_recip #(.TW(TW_RCP)) u_recip (
        .clk       (clk),
        .rst       (rst),
        .lut_we    (lut_we),
        .lut_addr  (lut_addr),
        .lut_wdata (lut_wdata),
        .s_valid   (s_valid && en),
        .s_ready   (rcp_ready),
        .s_tag     (rcp_tag_in),
        .s_d       (28'(l1)),
        .m_valid   (rcp_valid),
        .m_ready   (en),
        .m_tag     (rcp_tag),
        .m_r       (rcp_r),
        .m_s       (rcp_s)
    );

    // ---- 倒数单元输出解包 ----
    wire logic [TW-1:0] t_usr;
    wire logic [27:0]   t_depth;
    wire logic [13:0]   t_patch;
    wire logic [15:0]   t_low16;
    wire logic [23:0]   t_a255x;
    wire logic [23:0]   t_a255y;
    wire logic        t_nx_neg;
    wire logic        t_ny_neg;
    wire logic        t_nz_neg;

    assign t_usr    = rcp_tag[0 +: TW];
    assign t_depth  = rcp_tag[TW +: 28];
    assign t_patch  = rcp_tag[TW + 28 +: 14];
    assign t_low16  = rcp_tag[TW + 42 +: 16];
    assign t_a255x  = rcp_tag[TW + 58 +: 24];
    assign t_a255y  = rcp_tag[TW + 82 +: 24];
    assign t_nx_neg = rcp_tag[TW + 106];
    assign t_ny_neg = rcp_tag[TW + 107];
    assign t_nz_neg = rcp_tag[TW + 108];

    // ---- M1：乘法，p = (|n| * 255) * r ----
    // 操作数 24 x 25 位；实际 |n|*255 < 2^23、r < 2^24，乘积 < 2^47（48 位够）。
    wire logic [47:0] px;
    wire logic [47:0] py;
    assign px = t_a255x * rcp_r;
    assign py = t_a255y * rcp_r;

    logic             v1;
    logic [TW-1:0]    tag1;
    logic [27:0]      dep1;
    logic [13:0]      pat1;
    logic [15:0]      low1;
    logic             ngx1, ngy1, ngz1;
    logic [5:0]       s1;
    logic [47:0]      px1, py1;

    always_ff @(posedge clk) begin
        if (rst) begin
            v1 <= 1'b0;
        end else if (en) begin
            v1   <= rcp_valid;
            tag1 <= t_usr;
            dep1 <= t_depth;
            pat1 <= t_patch;
            low1 <= t_low16;
            ngx1 <= t_nx_neg;
            ngy1 <= t_ny_neg;
            ngz1 <= t_nz_neg;
            s1   <= rcp_s;
            px1  <= px;
            py1  <= py;
        end
    end

    // ---- M2：舍入并右移，a = (p + 2^(s-1)) >> s ----
    // 舍入项 2^(s-1)：l1 只有 16 位，s = 23 + l1 的位长 <= 39，所以 < 2^38；
    // 和 < 2^47 + 2^38 < 2^48（49 位够），右移后 <= 2^25。
    wire logic [48:0] half1;
    wire logic [48:0] sumx2;
    wire logic [48:0] sumy2;
    assign half1 = 49'(1) << (s1 - 6'd1);
    assign sumx2 = 49'(px1) + half1;
    assign sumy2 = 49'(py1) + half1;

    logic             v2;
    logic [TW-1:0]    tag2;
    logic [27:0]      dep2;
    logic [13:0]      pat2;
    logic [15:0]      low2;
    logic             ngx2, ngy2, ngz2;
    logic [24:0]      ax2, ay2;

    always_ff @(posedge clk) begin
        if (rst) begin
            v2 <= 1'b0;
        end else if (en) begin
            v2   <= v1;
            tag2 <= tag1;
            dep2 <= dep1;
            pat2 <= pat1;
            low2 <= low1;
            ngx2 <= ngx1;
            ngy2 <= ngy1;
            ngz2 <= ngz1;
            ax2  <= sumx2 >> s1;               // 逻辑右移：非负，向下取整
            ay2  <= sumy2 >> s1;
        end
    end

    // ---- M3a：符号，tx = ngx ? -a : a（一层取反加选择）----
    // tx / ty 先按 nx / ny 的符号取正负；折叠用折叠前的数值符号（tx >= 0 视为正）。
    logic             v3;
    logic [TW-1:0]    tag3;
    logic [27:0]      dep3;
    logic [13:0]      pat3;
    logic [15:0]      low3;
    logic             ngz3;
    logic signed [25:0] txs3, tys3;

    always_ff @(posedge clk) begin
        if (rst) begin
            v3 <= 1'b0;
        end else if (en) begin
            v3   <= v2;
            tag3 <= tag2;
            dep3 <= dep2;
            pat3 <= pat2;
            low3 <= low2;
            ngz3 <= ngz2;
            txs3 <= ngx2 ? -$signed({1'b0, ax2}) : $signed({1'b0, ax2});
            tys3 <= ngy2 ? -$signed({1'b0, ay2}) : $signed({1'b0, ay2});
        end
    end

    // ---- M3b：|tx| / |ty|（折叠要用另一半的模）----
    logic             v4;
    logic [TW-1:0]    tag4;
    logic [27:0]      dep4;
    logic [13:0]      pat4;
    logic [15:0]      low4;
    logic             ngz4;
    logic signed [25:0] txs4, tys4;
    logic [25:0]      absx4, absy4;

    always_ff @(posedge clk) begin
        if (rst) begin
            v4 <= 1'b0;
        end else if (en) begin
            v4   <= v3;
            tag4 <= tag3;
            dep4 <= dep3;
            pat4 <= pat3;
            low4 <= low3;
            ngz4 <= ngz3;
            txs4 <= txs3;
            tys4 <= tys3;
            absx4 <= txs3[25] ? 26'(26'sd0 - txs3) : 26'(txs3);
            absy4 <= tys3[25] ? 26'(26'sd0 - tys3) : 26'(tys3);
        end
    end

    // ---- M3c：d = 255 - |另一半| ----
    // 可负（原始 a 可能到 256，此时 d = -1）；折叠结果 = sign(t) * d。
    logic             v5;
    logic [TW-1:0]    tag5;
    logic [27:0]      dep5;
    logic [13:0]      pat5;
    logic [15:0]      low5;
    logic             ngz5;
    logic signed [25:0] txs5, tys5;
    logic signed [26:0] dx5, dy5;

    always_ff @(posedge clk) begin
        if (rst) begin
            v5 <= 1'b0;
        end else if (en) begin
            v5   <= v4;
            tag5 <= tag4;
            dep5 <= dep4;
            pat5 <= pat4;
            low5 <= low4;
            ngz5 <= ngz4;
            txs5 <= txs4;
            tys5 <= tys4;
            dx5  <= 27'sd255 - $signed({1'b0, absy4});
            dy5  <= 27'sd255 - $signed({1'b0, absx4});
        end
    end

    // ---- M3d：下半球折叠（一层取反加选择）----
    logic             v6;
    logic [TW-1:0]    tag6;
    logic [27:0]      dep6;
    logic [13:0]      pat6;
    logic [15:0]      low6;
    logic signed [26:0] fx6, fy6;

    always_ff @(posedge clk) begin
        if (rst) begin
            v6 <= 1'b0;
        end else if (en) begin
            v6   <= v5;
            tag6 <= tag5;
            dep6 <= dep5;
            pat6 <= pat5;
            low6 <= low5;
            fx6  <= ngz5 ? (txs5[25] ? -dx5 : dx5) : $signed(txs5);
            fy6  <= ngz5 ? (tys5[25] ? -dy5 : dy5) : $signed(tys5);
        end
    end

    // 夹到 [-255, 255]，结果正好是有符号 9 位能表示的范围。
    function automatic logic signed [9:0] clip255(input logic signed [26:0] v);
        if (v > 27'sd255) begin
            return 10'sd255;
        end else if (v < -27'sd255) begin
            return -10'sd255;
        end else begin
            return 10'(v);
        end
    endfunction

    // ---- M3e/M4：夹取、拼 64 位字并寄存输出 ----
    // gdepth：depth >> 4 超过 65535 时饱和到 0xFFFF，等价于 depth >= 2^20。
    wire logic signed [9:0] tx6;
    wire logic signed [9:0] ty6;
    assign tx6 = clip255(fx6);
    assign ty6 = clip255(fy6);

    wire logic [15:0] gdepth;
    assign gdepth = (dep6[27:20] != 8'd0) ? 16'hFFFF : dep6[19:4];

    wire logic [17:0] nfield;
    assign nfield = {ty6[8:0], tx6[8:0]};

    wire logic [63:0] word6;
    assign word6 = {gdepth, nfield, pat6, low6};

    logic v7;

    always_ff @(posedge clk) begin
        if (rst) begin
            v7 <= 1'b0;
        end else if (en) begin
            v7      <= v6;
            m_tag   <= tag6;
            m_depth <= dep6;
            m_word  <= word6;
        end
    end

    assign m_valid = v7;

endmodule
`default_nettype wire
