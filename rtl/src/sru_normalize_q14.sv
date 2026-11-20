`default_nettype none
// 片段法线归一化：插值后的法线 -> 单位法线（Q1.14），逐位对齐金模型
// `sru.core.fill._normalize_q14`。
//
// 金模型的算法：
//   n = normalize_core(block_float(vec))
// 其中 normalize_core 与 `sru.core.normal.normal_from_tangents` 的后半段相同
// （mag2 = |v|^2、rsqrt、num = v*y、右移 s-14 位），见 sru_normalize_core。
//
// 位宽：
//   块浮点输出各分量 17 位有符号（|值| <= 32769）；
//   |v|^2 <= 3*32769^2 < 2^32，接核心的 63 位 mag2 绰绰有余；
//   |out| <= 16385，16 位有符号放得下。
//
// 乘法：块浮点 0 个；归一化核心 9 个 16x16（平方）+ 3 个 32x20（num）；
//   核心里的 sru_rsqrt 另有 9 个（两次牛顿各 4 个 + 奇数指数修正 1 个）。
//
// 流水线 17 级、II = 1：块浮点 2 级 + 归一化核心 15 级。
// 握手：全局使能 en = !m_valid || m_ready（s_ready = en）。
// 同步高有效复位；只复位 valid；没有上电初值。查找表经 lut_* 写口写入。

module sru_normalize_q14 #(
    parameter int TW = 32,      // tag 位宽
    parameter int W  = 32       // 输入分量位宽（有符号）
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
    input  wire logic [3*W-1:0]   s_vec,     // {z, y, x}，各 W 位有符号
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

    // ---- 块浮点截短（2 级） ----
    logic               bf_valid;
    logic               bf_ready;
    logic [TW-1:0]      bf_tag;
    logic signed [16:0] bfx, bfy, bfz;

    sru_block_float #(.W(W), .TW(TW)) u_bf (
        .clk     (clk),
        .rst     (rst),
        .s_valid (s_valid),
        .s_ready (bf_ready),        // = en，与 s_ready 相同
        .s_tag   (s_tag),
        .s_v     (s_vec),
        .m_valid (bf_valid),
        .m_ready (en),
        .m_tag   (bf_tag),
        .m_vx    (bfx),
        .m_vy    (bfy),
        .m_vz    (bfz)
    );

    // ---- 归一化核心（15 级） ----
    // 块浮点输出 17 位有符号，核心的输入分量是 32 位：符号扩展到 CW 位再拼。
    wire logic signed [CW-1:0] cx_ext, cy_ext, cz_ext;
    assign cx_ext = {{(CW-17){bfx[16]}}, bfx};
    assign cy_ext = {{(CW-17){bfy[16]}}, bfy};
    assign cz_ext = {{(CW-17){bfz[16]}}, bfz};

    logic core_ready;

    sru_normalize_core #(.TW(TW), .CW(CW)) u_core (
        .clk       (clk),
        .rst       (rst),
        .lut_we    (lut_we),
        .lut_addr  (lut_addr),
        .lut_wdata (lut_wdata),
        .s_valid   (bf_valid),
        .s_ready   (core_ready),
        .s_tag     (bf_tag),
        .s_c       ({cz_ext, cy_ext, cx_ext}),
        .m_valid   (m_valid),
        .m_ready   (m_ready),
        .m_tag     (m_tag),
        .m_n       (m_n)
    );

endmodule
`default_nettype wire
