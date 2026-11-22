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
// 流水线 13 级、II = 1，每级寄存器之间最多一层宽运算：
//   D0  输入寄存器：vu / vv / code / step / user（与上游隔开）。
//   D1  边界分类、槽位、角点下标、边标志 / 步长 / 角点样本的 4 选 1、t 的来源。
//   D2  t' = flip ? 65536 - t : t（一次减法）。
//   D3  t = clip(t', 0, 65535)（一次比较 + 二选一）。
//   D4  t * 2^log2(len)（桶形移位）。
//   D5  p = t * (len - 1)（一次减法）。
//   D6  i0 = p >> 16、i1p = i0 + 1、f = p 的低 16 位。
//   D7  i1 = min(i1p, len - 1)（一次比较 + 二选一）。
//   D8  16 选 1 边列样本 c0 / c1（只做选择）。
//   D9  c1 - c0。
//   D10 乘 f（乘法器输入、输出都是寄存器）。
//   D11 加 c0 * 65536（算术右移 16 仍是连线）。
//   D12 选角点 / 边 / 内部，m_code / m_step / m_user 进输出寄存器。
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

    // ---------------------------------------------------------------- 握手
    logic adv;
    assign adv     = !m_valid || m_ready;
    assign s_ready = !rst && adv;

    // ---------------------------------------------------------------- 流水级
    // 随顶点走的字段（不参与算术的部分整包寄存器）。
    typedef struct packed {
        logic [7:0]           estep;
        logic [7:0]           ccode;
        logic [7:0]           cstep;
        logic [7:0]           code;
        logic signed [SW-1:0] step;
        logic [UW-1:0]        user;
    } tail_t;

    // 分类结果 + 边列长度 + 方向位（D1 起带在流上）。
    typedef struct packed {
        logic       corner;
        logic       bnd;
        logic       ev;
        logic       flip;
        logic [1:0] side;
        logic [2:0] llog;
        logic [3:0] lenm1;
    } cls_t;

    // D0：输入寄存器
    logic        p0_valid;
    logic [16:0] vu0, vv0;
    tail_t       tail0;

    // D1
    logic        p1_valid;
    cls_t        p1_cls;
    logic [16:0] p1_t;
    tail_t       p1_tail;
    // D2
    logic        p2_valid;
    cls_t        p2_cls;
    logic [16:0] p2_tflip;
    tail_t       p2_tail;
    // D3
    logic        p3_valid;
    cls_t        p3_cls;
    logic [15:0] p3_t;
    tail_t       p3_tail;
    // D4
    logic        p4_valid;
    cls_t        p4_cls;
    logic [19:0] p4_tshift;
    logic [15:0] p4_t;
    tail_t       p4_tail;
    // D5
    logic        p5_valid;
    cls_t        p5_cls;
    logic [19:0] p5_paddr;
    tail_t       p5_tail;
    // D6
    logic        p6_valid;
    cls_t        p6_cls;
    logic [3:0]  p6_i0, p6_i1p;
    logic [15:0] p6_frac;
    tail_t       p6_tail;
    // D7
    logic        p7_valid;
    cls_t        p7_cls;
    logic [3:0]  p7_i0, p7_i1;
    logic [15:0] p7_frac;
    tail_t       p7_tail;
    // D8
    logic        p8_valid;
    cls_t        p8_cls;
    logic [7:0]  p8_c0, p8_c1;
    logic [15:0] p8_frac;
    tail_t       p8_tail;
    // D9
    logic        p9_valid;
    cls_t        p9_cls;
    logic signed [8:0] p9_diff;
    logic [7:0]  p9_c0;
    logic [15:0] p9_frac;
    tail_t       p9_tail;
    // D10
    logic        p10_valid;
    cls_t        p10_cls;
    logic signed [24:0] p10_prod;
    logic [7:0]  p10_c0;
    tail_t       p10_tail;
    // D11
    logic        p11_valid;
    cls_t        p11_cls;
    logic signed [25:0] p11_num;
    tail_t       p11_tail;

    // ---------------------------------------------------------------- 组合：D1 的分类
    logic        bu, bv, u1, v1, corner, u_edge, bnd;
    logic [1:0]  side;
    logic [16:0] t_raw;
    logic [7:0]  eflag, estep_sel;
    logic [1:0]  corner_idx;
    logic [7:0]  ccode_sel, cstep_sel;
    logic [2:0]  llog;
    logic [4:0]  len5;
    logic [3:0]  lenm1;

    assign bu      = (vu0 <= 17'd0) || (vu0 >= LAST17);
    assign bv      = (vv0 <= 17'd0) || (vv0 >= LAST17);
    assign u1      = (vu0 >= LAST17);
    assign v1      = (vv0 >= LAST17);
    assign corner  = bu && bv;
    assign u_edge  = bu && !bv;
    assign bnd     = bu || bv;

    // 槽位：0/1 = u=0/u=1（沿 v），2/3 = v=0/v=1（沿 u）。
    assign side    = u_edge ? {1'b0, u1} : {1'b1, v1};
    assign eflag   = efl[side];
    assign llog    = eflag[2:0];
    assign len5    = 5'd1 << llog;
    assign lenm1   = len5[3:0] - 4'd1;              // 0/1/3/7/15，不用乘法器

    // 沿边参数：u 边用 vv，v 边用 vu。
    assign t_raw   = u_edge ? vv0 : vu0;

    assign estep_sel  = est[side];
    assign corner_idx = v1 ? (u1 ? 2'd2 : 2'd1) : (u1 ? 2'd3 : 2'd0);
    assign ccode_sel  = cc[corner_idx];
    assign cstep_sel  = cs[corner_idx];

    // ---------------------------------------------------------------- D0..D12
    always_ff @(posedge clk) begin
        if (adv) begin
            // D0
            vu0        <= s_vu;
            vv0        <= s_vv;
            tail0.estep <= 8'd0;
            tail0.ccode <= 8'd0;
            tail0.cstep <= 8'd0;
            tail0.code  <= s_code;
            tail0.step  <= s_step;
            tail0.user  <= s_user;

            // D0 的 valid（与 vu0 / vv0 同拍）
            p0_valid <= s_valid;
            // D1：分类、槽位、角点样本、边标志
            p1_valid <= p0_valid;
            p1_cls.corner <= corner;
            p1_cls.bnd    <= bnd;
            p1_cls.ev     <= eflag[4];
            p1_cls.flip   <= eflag[3];
            p1_cls.side   <= side;
            p1_cls.llog   <= llog;
            p1_cls.lenm1  <= lenm1;
            p1_t          <= t_raw;
            p1_tail.estep <= estep_sel;
            p1_tail.ccode <= ccode_sel;
            p1_tail.cstep <= cstep_sel;
            p1_tail.code  <= tail0.code;
            p1_tail.step  <= tail0.step;
            p1_tail.user  <= tail0.user;

            // D2：t' = flip ? 65536 - t : t
            p2_valid <= p1_valid;
            p2_cls   <= p1_cls;
            p2_tflip <= p1_cls.flip ? (ONE17 - p1_t) : p1_t;
            p2_tail  <= p1_tail;

            // D3：t = clip(t', 0, 65535)
            p3_valid <= p2_valid;
            p3_cls   <= p2_cls;
            p3_t     <= (p2_tflip >= LAST17) ? 16'd65535 : p2_tflip[15:0];
            p3_tail  <= p2_tail;

            // D4：t * 2^log2(len)
            p4_valid  <= p3_valid;
            p4_cls    <= p3_cls;
            p4_tshift <= {4'b0, p3_t} << p3_cls.llog;
            p4_t      <= p3_t;
            p4_tail   <= p3_tail;

            // D5：p = t * (len - 1)
            p5_valid <= p4_valid;
            p5_cls   <= p4_cls;
            p5_paddr <= p4_tshift - {4'b0, p4_t};
            p5_tail  <= p4_tail;

            // D6：i0 / i1p / f
            p6_valid <= p5_valid;
            p6_cls   <= p5_cls;
            p6_i0    <= p5_paddr[19:16];
            p6_i1p   <= p5_paddr[19:16] + 4'd1;
            p6_frac  <= p5_paddr[15:0];
            p6_tail  <= p5_tail;

            // D7：i1 = min(i1p, len - 1)
            p7_valid <= p6_valid;
            p7_cls   <= p6_cls;
            p7_i0    <= p6_i0;
            p7_i1    <= (p6_i1p > p6_cls.lenm1) ? p6_cls.lenm1 : p6_i1p;
            p7_frac  <= p6_frac;
            p7_tail  <= p6_tail;

            // D8：16 选 1
            p8_valid <= p7_valid;
            p8_cls   <= p7_cls;
            case (p7_cls.side)
                2'd0: begin
                    p8_c0 <= e0[p7_i0]; p8_c1 <= e0[p7_i1];
                end
                2'd1: begin
                    p8_c0 <= e1[p7_i0]; p8_c1 <= e1[p7_i1];
                end
                2'd2: begin
                    p8_c0 <= e2[p7_i0]; p8_c1 <= e2[p7_i1];
                end
                default: begin
                    p8_c0 <= e3[p7_i0]; p8_c1 <= e3[p7_i1];
                end
            endcase
            p8_frac <= p7_frac;
            p8_tail <= p7_tail;

            // D9：c1 - c0
            p9_valid <= p8_valid;
            p9_cls   <= p8_cls;
            p9_diff  <= $signed({1'b0, p8_c1}) - $signed({1'b0, p8_c0});
            p9_c0    <= p8_c0;
            p9_frac  <= p8_frac;
            p9_tail  <= p8_tail;

            // D10：乘 f
            p10_valid <= p9_valid;
            p10_cls   <= p9_cls;
            p10_prod  <= p9_diff * $signed({1'b0, p9_frac});
            p10_c0    <= p9_c0;
            p10_tail  <= p9_tail;

            // D11：加 c0 * 65536
            p11_valid <= p10_valid;
            p11_cls   <= p10_cls;
            p11_num   <= ($signed({1'b0, p10_c0}) <<< 16) + p10_prod;
            p11_tail  <= p10_tail;

            // D12：选来源、输出寄存器
            m_valid <= p11_valid;
            if (p11_cls.corner) begin
                m_code <= p11_tail.ccode;
                m_step <= SW'(p11_tail.cstep);
            end else if (p11_cls.bnd) begin
                if (p11_cls.ev) begin
                    m_code <= 8'(p11_num >>> 16);
                    m_step <= SW'(p11_tail.estep);
                end else begin
                    m_code <= 8'd128;               // 无效边：码值 128、步长 1
                    m_step <= SW'(1);
                end
            end else begin
                m_code <= p11_tail.code;
                m_step <= p11_tail.step;
            end
            m_user <= p11_tail.user;
        end
    end

endmodule
`default_nettype wire
