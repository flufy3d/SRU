`default_nettype none
// 顶点法线：两个切向量 -> 单位法线（Q1.14），逐位对齐金模型
// `sru.core.normal.normal_from_tangents`。
//
// 金模型的算法：
//   a = block_float(du)；b = block_float(dv)                      （各分量 17 位有符号）
//   cx = a.y*b.z - a.z*b.y；cy = a.z*b.x - a.x*b.z；cz = a.x*b.y - a.y*b.x
//   每个分量右移 1 位（r = 1），舍入是「半数远离零」：
//     c >= 0：(c + 1) >>> 1；c < 0：-((|c| + 1) >>> 1)
//   n = normalize_core(cx, cy, cz)                                 （sru_normalize_core）
// 两个切向量是 sru_fd_dicer 的 m_du / m_dv（52 位有符号，{z, y, x}）。
//
// 位宽：
//   |块浮点输出| <= 32769（见 sru_block_float）；
//   |叉乘分量| <= 2 * 32769 * 32768 = 2^31 + 2^16 < 2^32 → 34 位有符号寄存器，值放得下；
//   右移 1 位后 |c| <= 2^30 + 2^15 < 2^31 → 32 位有符号，正好是归一化核心的输入。
//
// 乘法（每个乘一个 DSP 块，每级只放一层乘法）：
//   叉乘 6 个 17x17；归一化核心 9 个 16x16（平方）+ 3 个 32x20（num）；
//   核心里的 sru_rsqrt 另有 9 个（两次牛顿各 4 个 + 奇数指数修正 1 个）。
//
// 流水线 19 级、II = 1：块浮点 2 级 + 叉乘 1 级 + 右移 1 级 + 归一化核心 15 级。
// 握手：全局使能 en = !m_valid || m_ready（s_ready = en），块浮点和核心都按 en 推进；
//   上一级的 valid 拉高后保持到握手、数据不变；valid 不组合依赖 ready。
// 同步高有效复位；只复位 valid；没有上电初值。查找表经 lut_* 写口写入。

module sru_normal_tan #(
    parameter int TW = 32,      // tag 位宽
    parameter int W  = 52       // 切向量分量位宽（有符号）
) (
    input  wire logic             clk,
    input  wire logic             rst,
    // rsqrt 查找表写口，直通给 sru_normalize_core
    input  wire logic             lut_we,
    input  wire logic [7:0]       lut_addr,
    input  wire logic [19:0]      lut_wdata,
    // 上游
    input  wire logic             s_valid,
    output logic                  s_ready,
    input  wire logic [TW-1:0]    s_tag,
    input  wire logic [3*W-1:0]   s_du,      // {z, y, x}，各 W 位有符号
    input  wire logic [3*W-1:0]   s_dv,
    // 下游
    output logic                  m_valid,
    input  wire logic             m_ready,
    output logic [TW-1:0]         m_tag,
    output logic [3*16-1:0]       m_n        // {z, y, x}，各 16 位有符号 Q1.14
);

    localparam int CW = 32;     // 归一化核心的输入位宽

    // ---- 全局使能 ----
    wire logic en;
    assign en      = !m_valid || m_ready;
    assign s_ready = en;

    // ---- 块浮点截短：两个切向量各一个（各 2 级） ----
    logic             bu_valid, bv_valid;
    logic             bu_ready, bv_ready;
    logic [TW-1:0]    bu_tag, bv_tag;
    logic signed [16:0] bux, buy, buz;
    logic signed [16:0] bvx, bvy, bvz;

    sru_block_float #(.W(W), .TW(TW)) u_bf_du (
        .clk     (clk),
        .rst     (rst),
        .s_valid (s_valid),
        .s_ready (bu_ready),        // = en，与 s_ready 相同
        .s_tag   (s_tag),
        .s_v     (s_du),
        .m_valid (bu_valid),
        .m_ready (en),
        .m_tag   (bu_tag),
        .m_vx    (bux),
        .m_vy    (buy),
        .m_vz    (buz)
    );

    sru_block_float #(.W(W), .TW(TW)) u_bf_dv (
        .clk     (clk),
        .rst     (rst),
        .s_valid (s_valid),
        .s_ready (bv_ready),        // = en，与 s_ready 相同
        .s_tag   (s_tag),
        .s_v     (s_dv),
        .m_valid (bv_valid),
        .m_ready (en),
        .m_tag   (bv_tag),
        .m_vx    (bvx),
        .m_vy    (bvy),
        .m_vz    (bvz)
    );

    // ---- 叉乘：6 个 17x17 乘法，乘积 34 位有符号（每级一层乘法） ----
    wire logic signed [33:0] p_uyvz, p_uzvy, p_uzvx, p_uxvz, p_uxvy, p_uyvx;
    assign p_uyvz = buy * bvz;
    assign p_uzvy = buz * bvy;
    assign p_uzvx = buz * bvx;
    assign p_uxvz = bux * bvz;
    assign p_uxvy = bux * bvy;
    assign p_uyvx = buy * bvx;

    logic               vx;
    logic [TW-1:0]      tagx;
    logic signed [33:0] q1, q2, q3, q4, q5, q6;

    always_ff @(posedge clk) begin
        if (rst) begin
            vx <= 1'b0;
        end else if (en) begin
            vx   <= bu_valid;
            tagx <= bu_tag;
            q1   <= p_uyvz;
            q2   <= p_uzvy;
            q3   <= p_uzvx;
            q4   <= p_uxvz;
            q5   <= p_uxvy;
            q6   <= p_uyvx;
        end
    end

    // ---- 右移 1 位（半数远离零），寄存成 32 位有符号 ----
    wire logic signed [33:0] cx34, cy34, cz34;
    assign cx34 = q1 - q2;
    assign cy34 = q3 - q4;
    assign cz34 = q5 - q6;

    // 绝对值（34 位无符号）：取负用补码，|cx| < 2^32 不会混淆。
    wire logic [33:0] cxmag, cymag, czmag;
    assign cxmag = cx34[33] ? (~cx34 + 34'(1)) : cx34;
    assign cymag = cy34[33] ? (~cy34 + 34'(1)) : cy34;
    assign czmag = cz34[33] ? (~cz34 + 34'(1)) : cz34;

    // c >= 0：(c + 1) >>> 1；c < 0：-((|c| + 1) >>> 1)。两种都是半数远离零。
    wire logic signed [33:0] cxr, cyr, czr;
    assign cxr = cx34[33] ? -$signed((cxmag + 34'(1)) >>> 1) : ((cx34 + 34'sd1) >>> 1);
    assign cyr = cy34[33] ? -$signed((cymag + 34'(1)) >>> 1) : ((cy34 + 34'sd1) >>> 1);
    assign czr = cz34[33] ? -$signed((czmag + 34'(1)) >>> 1) : ((cz34 + 34'sd1) >>> 1);

    logic               vy;
    logic [TW-1:0]      tagy;
    logic signed [31:0] cx2, cy2, cz2;

    always_ff @(posedge clk) begin
        if (rst) begin
            vy <= 1'b0;
        end else if (en) begin
            vy   <= vx;
            tagy <= tagx;
            cx2  <= cxr[31:0];      // |值| < 2^31，截断高位是精确的
            cy2  <= cyr[31:0];
            cz2  <= czr[31:0];
        end
    end

    // ---- 归一化核心（15 级） ----
    logic core_ready;

    sru_normalize_core #(.TW(TW), .CW(CW)) u_core (
        .clk       (clk),
        .rst       (rst),
        .lut_we    (lut_we),
        .lut_addr  (lut_addr),
        .lut_wdata (lut_wdata),
        .s_valid   (vy),
        .s_ready   (core_ready),
        .s_tag     (tagy),
        .s_c       ({cz2, cy2, cx2}),
        .m_valid   (m_valid),
        .m_ready   (m_ready),
        .m_tag     (m_tag),
        .m_n       (m_n)
    );

endmodule
`default_nettype wire
