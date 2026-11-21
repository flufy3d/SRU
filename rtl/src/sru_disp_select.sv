`default_nettype none
// 顶点位移来源选择：角点样本 / 边列样本 / 内部贴图采样 → 位移码值与步长。
//
// 逐位对齐金模型 `sru.core.fill._shared_edge_samples`（以及它调用的
// `_sample_edge_col`、`_CORNER_LUT`）。每个面片在设置时装入一条 128 字节的
// 边界记录（两个 64 字节 DDR 字），顶点流过时按 Q16 参数 vu / vv 选择来源：
//
//   角点（vu 与 vv 都在边界）       -> 该角点的顶点样本（码值 + 步长）
//   只在 u 边界（槽位 0 / 1）       -> 边列，沿边参数 t = vv
//   只在 v 边界（槽位 2 / 3）       -> 边列，沿边参数 t = vu
//   内部                            -> 贴图采样 code_in / 面片步长 step_in
//
// 边界判据与金模型相同：`bu = (vu <= 0) | (vu >= 65535)`，`bv` 同理；
// 所以 Q16 的 1 端 65536 与 65535 都算边界。角点下标照 `_CORNER_LUT`：
// 行 = v 是否在 1 端、列 = u 是否在 1 端，0=(u0,v0)、1=(u0,v1)、
// 2=(u1,v1)、3=(u1,v0)。
//
// 记录字节布局（`rec[8*i +: 8]` 是第 i 字节，由上层按 DDR 字顺序装入）：
//   0..63   4 条边各 16 字节边列样本，槽位 0..3 = u0 / u1 / v0 / v1；
//           按边列规范方向原样存，不足 16 个的补 0
//   64..67  每条边的标志：[2:0] 长度 log2（0..4），[3] 方向位，[4] 有效
//   68..71  每条边的步长（无符号 8 位；无效边为 1）
//   72..75  4 个角点的码值
//   76..79  4 个角点的步长
//
// 边列采样（全整数）：
//   t' = flip ? 65536 - t : t，t = clip(t', 0, 65535)
//   p  = t * (len - 1)                  len - 1 只有 0/1/3/7/15，用移位减法
//   i0 = p >> 16，i1 = min(i0 + 1, len - 1)，f = p & 65535
//   q  = (c0 * 65536 + (c1 - c0) * f) >> 16
// 方向位为真、且 t = 0 时 t' = 65536，裁剪后取 65535，与金模型逐位相同。
//
// 位宽：vu / vv 17 位无符号（0..65536）；t 16 位；p 20 位；
// c0 / c1 8 位；f 16 位；`(c1 - c0)` 9 位有符号；乘积 25 位有符号；
// c0*65536 + 乘积 26 位有符号；输出码值 8 位、步长 SW 位有符号。
// 记录里的步长是无符号 8 位；正式资产边步长 1..4、顶点步长 1..2，
// 都在 SW = 8 位有符号的范围内。
//
// 流水线 3 级、II = 1：
//   第 1 级  边界分类、槽位、t / p / i0 / i1 / f，连同角点样本、标志、
//            code_in / step_in / user 进寄存器（只做移位、减法、比较）；
//   第 2 级  16 选 1 边列样本 c0 / c1 单独进寄存器（只做选择，不做算术）；
//   第 3 级  一个 9x17 乘法器（第二个操作数只有低 16 位有效）算插值，
//            选角点 / 边 / 内部，结果进输出寄存器。
// 内部顶点与边界顶点延迟相同；记录装载由上层保证与顶点流不同时发生。
// 同步高有效复位；记录寄存器不复位，valid 链复位；没有上电初值。
// 握手：adv = !m_valid || m_ready，s_ready = !rst && adv；
// valid 拉高后保持到握手、数据不变；valid 不组合依赖同一通道的 ready。

module sru_disp_select #(
    parameter int SW = 8,       // step 位宽（有符号，Q16 米 / 码值）
    parameter int UW = 8        // user 位宽
) (
    input  wire logic                 clk,
    input  wire logic                 rst,          // 同步、高有效
    // 当前面片的边界记录：面片设置时装入，一拍一个 64 字节 DDR 字。
    input  wire logic                 rec_we,
    input  wire logic                 rec_half,     // 0 = 低 64 字节，1 = 高 64 字节
    input  wire logic [511:0]         rec_data,
    // 顶点流
    input  wire logic                 s_valid,
    output logic                      s_ready,
    input  wire logic [16:0]          s_vu,         // Q16 参数 0..65536
    input  wire logic [16:0]          s_vv,
    input  wire logic [7:0]           s_code,       // 内部顶点的贴图采样码值
    input  wire logic signed [SW-1:0] s_step,       // 面片步长
    input  wire logic [UW-1:0]        s_user,
    output logic                      m_valid,
    input  wire logic                 m_ready,
    output logic [7:0]                m_code,
    output logic signed [SW-1:0]      m_step,
    output logic [UW-1:0]             m_user
);

    localparam logic [16:0] ONE17  = 17'd65536;     // Q16 的 1.0
    localparam logic [16:0] LAST17 = 17'd65535;     // 边界判据 / t 的上限

    // ---------------------------------------------------------------- 记录寄存器
    // 1024 位 = 128 字节；rec[8*i +: 8] 是记录的第 i 字节。数据寄存器不复位。
    logic [1023:0] rec;

    always_ff @(posedge clk) begin
        if (rec_we) begin
            if (rec_half) rec[1023:512] <= rec_data;
            else          rec[511:0]   <= rec_data;
        end
    end

    // 把记录拆成便于可变下标选择的字节数组。只是连线，综合成 128 个 8 位抽头。
    logic [7:0] e0 [0:15];
    logic [7:0] e1 [0:15];
    logic [7:0] e2 [0:15];
    logic [7:0] e3 [0:15];
    logic [7:0] efl [0:3];
    logic [7:0] est [0:3];
    logic [7:0] cc  [0:3];
    logic [7:0] cs  [0:3];

    always_comb begin
        for (int k = 0; k < 16; k++) begin
            e0[k] = rec[8 * (16 * 0 + k) +: 8];
            e1[k] = rec[8 * (16 * 1 + k) +: 8];
            e2[k] = rec[8 * (16 * 2 + k) +: 8];
            e3[k] = rec[8 * (16 * 3 + k) +: 8];
        end
        for (int s = 0; s < 4; s++) begin
            efl[s] = rec[8 * (64 + s) +: 8];
            est[s] = rec[8 * (68 + s) +: 8];
            cc[s]  = rec[8 * (72 + s) +: 8];
            cs[s]  = rec[8 * (76 + s) +: 8];
        end
    end

    // ---------------------------------------------------------------- 第 1 级：分类与地址
    logic        bu, bv, u1, v1, corner, u_edge, v_edge, bnd;
    logic [1:0]  side;
    logic [16:0] t_raw, t_flip;
    logic [15:0] t;
    logic [2:0]  llog;
    logic [4:0]  len5;
    logic [3:0]  lenm1;
    logic [19:0] paddr;
    logic [3:0]  i0, i1, i1p;
    logic [15:0] frac;
    logic [7:0]  eflag, estep_sel;
    logic [1:0]  corner_idx;
    logic [7:0]  ccode_sel, cstep_sel;

    assign bu = (s_vu <= 17'd0) || (s_vu >= LAST17);
    assign bv = (s_vv <= 17'd0) || (s_vv >= LAST17);
    assign u1 = (s_vu >= LAST17);
    assign v1 = (s_vv >= LAST17);
    assign corner = bu && bv;
    assign u_edge = bu && !bv;
    assign v_edge = bv && !bu;
    assign bnd    = bu || bv;

    // 槽位：0/1 = u=0/u=1（沿 v），2/3 = v=0/v=1（沿 u）。
    assign side = u_edge ? {1'b0, u1} : {1'b1, v1};

    assign eflag = efl[side];
    assign llog  = eflag[2:0];
    assign len5  = 5'd1 << llog;
    assign lenm1 = len5[3:0] - 4'd1;                // 0/1/3/7/15，不用乘法器

    // 沿边参数：u 边用 vv，v 边用 vu；方向位翻转后裁到 0..65535。
    assign t_raw  = u_edge ? s_vv : s_vu;
    assign t_flip = eflag[3] ? (ONE17 - t_raw) : t_raw;
    assign t      = (t_flip >= LAST17) ? 16'd65535 : t_flip[15:0];

    logic [19:0] t_shift;

    assign t_shift = {4'b0, t} << llog;             // t * 2^L，<= 65535 * 16
    assign paddr = t_shift - {4'b0, t};             // t * (len - 1)，移位减法
    assign i0    = paddr[19:16];
    assign i1p   = i0 + 4'd1;
    assign i1    = (i1p > lenm1) ? lenm1 : i1p;     // min(i0 + 1, len - 1)
    assign frac  = paddr[15:0];

    assign estep_sel = est[side];
    assign corner_idx = v1 ? (u1 ? 2'd2 : 2'd1) : (u1 ? 2'd3 : 2'd0);
    assign ccode_sel = cc[corner_idx];
    assign cstep_sel = cs[corner_idx];

    logic                 p1_valid;
    logic [1:0]           p1_side;
    logic [3:0]           p1_i0, p1_i1;
    logic [15:0]          p1_frac;
    logic                 p1_corner, p1_bnd, p1_ev;
    logic [7:0]           p1_estep, p1_ccode, p1_cstep;
    logic [7:0]           p1_code;
    logic signed [SW-1:0] p1_step;
    logic [UW-1:0]        p1_user;

    // ---------------------------------------------------------------- 第 2 级：16 选 1
    logic [7:0] mux_c0, mux_c1;

    always_comb begin
        case (p1_side)
            2'd0: begin mux_c0 = e0[p1_i0]; mux_c1 = e0[p1_i1]; end
            2'd1: begin mux_c0 = e1[p1_i0]; mux_c1 = e1[p1_i1]; end
            2'd2: begin mux_c0 = e2[p1_i0]; mux_c1 = e2[p1_i1]; end
            default: begin mux_c0 = e3[p1_i0]; mux_c1 = e3[p1_i1]; end
        endcase
    end

    logic                 p2_valid;
    logic [7:0]           p2_c0, p2_c1;
    logic [15:0]          p2_frac;
    logic                 p2_corner, p2_bnd, p2_ev;
    logic [7:0]           p2_estep, p2_ccode, p2_cstep;
    logic [7:0]           p2_code;
    logic signed [SW-1:0] p2_step;
    logic [UW-1:0]        p2_user;

    // ---------------------------------------------------------------- 第 3 级：插值与选择
    logic signed [8:0]  diff;
    logic signed [24:0] prod;                       // 9 位有符号 x 17 位（16 位有效）
    logic signed [25:0] num;                        // c0*65536 + prod
    logic [7:0]         edge_code;
    logic [7:0]         out_code;
    logic signed [SW-1:0] out_step;

    assign diff = $signed({1'b0, p2_c1}) - $signed({1'b0, p2_c0});
    assign prod = diff * $signed({1'b0, p2_frac});
    assign num  = ($signed({1'b0, p2_c0}) <<< 16) + prod;
    assign edge_code = 8'(num >>> 16);              // 数学上 0..255

    always_comb begin
        if (p2_corner) begin
            out_code = p2_ccode;
            out_step = SW'(p2_cstep);
        end else if (p2_bnd) begin
            if (p2_ev) begin
                out_code = edge_code;
                out_step = SW'(p2_estep);
            end else begin
                out_code = 8'd128;                  // 无效边：码值 128、步长 1
                out_step = SW'(1);
            end
        end else begin
            out_code = p2_code;
            out_step = p2_step;
        end
    end

    // ---------------------------------------------------------------- 握手与流水线
    logic adv;

    assign adv     = !m_valid || m_ready;
    assign s_ready = !rst && adv;

    always_ff @(posedge clk) begin
        if (rst) begin
            p1_valid <= 1'b0;
            p2_valid <= 1'b0;
            m_valid  <= 1'b0;
        end else if (adv) begin
            p1_valid <= s_valid;
            p1_side  <= side;
            p1_i0    <= i0;
            p1_i1    <= i1;
            p1_frac  <= frac;
            p1_corner <= corner;
            p1_bnd   <= bnd;
            p1_ev    <= eflag[4];
            p1_estep <= estep_sel;
            p1_ccode <= ccode_sel;
            p1_cstep <= cstep_sel;
            p1_code  <= s_code;
            p1_step  <= s_step;
            p1_user  <= s_user;

            p2_valid <= p1_valid;
            p2_c0    <= mux_c0;
            p2_c1    <= mux_c1;
            p2_frac  <= p1_frac;
            p2_corner <= p1_corner;
            p2_bnd   <= p1_bnd;
            p2_ev    <= p1_ev;
            p2_estep <= p1_estep;
            p2_ccode <= p1_ccode;
            p2_cstep <= p1_cstep;
            p2_code  <= p1_code;
            p2_step  <= p1_step;
            p2_user  <= p1_user;

            m_code  <= out_code;
            m_step  <= out_step;
            m_user  <= p2_user;
            m_valid <= p2_valid;
        end
    end

endmodule
`default_nettype wire
