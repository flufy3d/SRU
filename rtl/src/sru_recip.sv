`default_nettype none
// 倒数单元：256 项查找表 + 2 次牛顿迭代，逐位对齐金模型 sru.core.golden.reciprocal。
//
// 输入 d 是正的 Q16 深度（28 位无符号，0 表示无效）；输出 (r, s)，1/d ≈ r / 2^s：
//   bl         = d 的位长（1..28）
//   shift_down = bl - 24                                             （-23..4）
//   m          = shift_down >= 0 ? d >> shift_down : d << -shift_down （24 位，最高位为 1，Q23）
//   idx        = m[22:15]                                            （8 位）
//   r          = LUT[idx] << 14                                      （24 位）
//   重复 2 次：u = (m * r) >> 23，r = (r * (2^25 - u)) >> 24         （都是向下取整）
//   s          = 47 + shift_down                                     （24..51）
//   d == 0 时输出 r = 0、s = 1。
//
// 流水线 7 级、II = 1：每级一组寄存器，整条流水线共用一个全局使能
// en = !m_valid || m_ready（s_ready = en）。各级：
//   S1 求位长、归一化得 m、算 shift_down 与 s；
//   S2 同步读查找表：读地址取自 S1 的寄存器（m1[22:15]），读数据在 S2 寄存，r = LUT << 14；
//   S3 第一次牛顿的第一乘 p = m * r（48 位），r 同时带到 S4；
//   S4 u = p[47:23]、factor = 2^25 - u，第二乘 r * factor，取 [47:24] 得第一次牛顿后的 r；
//   S5 第二次牛顿的第一乘 p = m * r（48 位），r 同时带到 S6；
//   S6 再求 u、factor，第二乘 r * factor，取 [47:24] 得第二次牛顿后的 r；
//   S7 输出寄存器（d == 0 时改成 r = 0、s = 1）。
// 每级最多一个乘法，操作数 24x24 或 24x25（都 ≤ 27x27，各映射一个 DSP 块）。
// 右移都写成乘积高位的下标切片，避免赋值上下文把高位提前截掉；与金模型的 >> 一样向下取整。
//
// 位宽（对全部 m ∈ [2^23, 2^24) 和规定的查找表穷举得到）：m ∈ [2^23, 2^24)、r ≤ 2^24-1、
//   u ≤ 16809854、factor = 2^25 - u ∈ [16744578, 16825344]（25 位），
//   所以 m_r 的 25 位够用（r 实际只占 24 位），两个乘积都 < 2^48。
// 查找表是 256x10 的同步读存储器，没有初值（不写 initial、不写 $readmemh），只能经 lut_* 写口
// 写入；上层在复位之后、开始送数据之前写满，写入时流水线里没有数据。
// 同步高有效复位；没有上电初值；valid 拉高后保持到握手、数据不变；valid 不组合依赖 ready。

module sru_recip #(parameter int TW = 32) (
    input  wire logic            clk,
    input  wire logic            rst,
    // 查找表写口
    input  wire logic            lut_we,
    input  wire logic [7:0]      lut_addr,
    input  wire logic [9:0]      lut_wdata,
    // 上游
    input  wire logic            s_valid,
    output logic                 s_ready,
    input  wire logic [TW-1:0]   s_tag,     // 原样带到输出
    input  wire logic [27:0]     s_d,       // Q16 深度，无符号；0 表示无效
    // 下游
    output logic                 m_valid,
    input  wire logic            m_ready,
    output logic [TW-1:0]        m_tag,
    output logic [24:0]          m_r,       // 尾数倒数（无符号，实际占 24 位）
    output logic [5:0]           m_s        // 移位数
);

    // ---- 查找表：256 x 10，同步读、单独写口，没有初值 ----
    logic [9:0] lut_mem [0:255];

    always_ff @(posedge clk) begin
        if (lut_we) begin
            lut_mem[lut_addr] <= lut_wdata;
        end
    end

    // ---- 全局使能 ----
    wire logic en;
    assign en      = !m_valid || m_ready;
    assign s_ready = en;

    // ---- S1 的组合部分：位长、归一化、移位数 ----
    logic [5:0] bl;                    // d 的位长，0..28（d = 0 时为 0）
    always_comb begin
        bl = 6'd0;
        for (int i = 0; i < 28; i++) begin
            if (s_d[i]) begin
                bl = 6'(i + 1);
            end
        end
    end

    wire logic signed [5:0] sd;        // shift_down = bl - 24，-24..4（d = 0 时为 -24）
    wire logic [4:0]        smag;      // |shift_down|，0..24
    wire logic [27:0]       dsh;       // 归一化中间值；左移结果 < 2^24，只取低 24 位
    wire logic [23:0]       m_norm;    // 归一化尾数，Q23，[2^23, 2^24)
    wire logic [5:0]        s_norm;    // 移位数 = 47 + shift_down，23..51（d = 0 时不用）

    assign sd     = $signed(bl) - 6'sd24;   // 有符号减，0 - 24 得 -24
    assign smag   = sd[5] ? 5'(-sd) : 5'(sd[4:0]);
    assign dsh    = (sd >= 0) ? (s_d >> smag) : (s_d << smag);
    assign m_norm = dsh[23:0];
    assign s_norm = 6'(47 + sd);

    // ---- 流水线寄存器 ----
    // S1：归一化尾数、移位数、d == 0 标志
    logic            v1;
    logic [TW-1:0]   tag1;
    logic [23:0]     m1;               // 归一化尾数，Q23
    logic [5:0]      s1;               // 移位数
    logic            z1;               // d == 0

    // S2：查表结果
    logic            v2;
    logic [TW-1:0]   tag2;
    logic [23:0]     m2;
    logic [5:0]      s2;
    logic            z2;
    logic [23:0]     r2;               // LUT[idx] << 14，24 位

    // S3：第一次牛顿的第一乘
    logic            v3;
    logic [TW-1:0]   tag3;
    logic [23:0]     m3;
    logic [5:0]      s3;
    logic            z3;
    logic [23:0]     ra3;              // 本次牛顿的输入 r，24 位
    logic [47:0]     pa3;              // m * r，48 位

    // S4：第一次牛顿的第二乘的结果
    logic            v4;
    logic [TW-1:0]   tag4;
    logic [23:0]     m4;
    logic [5:0]      s4;
    logic            z4;
    logic [23:0]     rb4;              // 第一次牛顿后的 r，24 位

    // S5：第二次牛顿的第一乘
    logic            v5;
    logic [TW-1:0]   tag5;
    logic [5:0]      s5;
    logic            z5;
    logic [23:0]     rb5;              // 第一次牛顿后的 r 带过来
    logic [47:0]     pc5;              // m * r，48 位

    // S6：第二次牛顿的第二乘的结果
    logic            v6;
    logic [TW-1:0]   tag6;
    logic [5:0]      s6;
    logic            z6;
    logic [23:0]     rb6;              // 第二次牛顿后的 r，24 位

    // S7：输出
    logic            v7;
    logic [TW-1:0]   tag7;
    logic [5:0]      s7;
    logic            z7;
    logic [23:0]     r7;               // 尾数倒数，24 位

    // u = (m * r) >> 23：直接取 48 位乘积的高 25 位，向下取整（与金模型的 >> 一致）。
    wire logic [24:0] u4;
    wire logic [24:0] u6;
    // 第二乘的乘积，49 位（24 x 25）。
    wire logic [48:0] pb4;
    wire logic [48:0] pd6;
    // factor = 2^25 - u，25 位（u ≤ 2^25-1 时非负）。
    wire logic [24:0] f4;
    wire logic [24:0] f6;

    function automatic logic [24:0] newton_factor(input logic [24:0] u);
        logic [25:0] diff;
        diff = 26'd33_554_432 - 26'(u);            // 2^25 - u，先算 26 位再截
        return diff[24:0];
    endfunction

    assign u4  = pa3[47:23];
    assign f4  = newton_factor(u4);
    assign pb4 = ra3 * f4;                         // 24 x 25 -> 49 位（实际 < 2^48）
    assign u6  = pc5[47:23];
    assign f6  = newton_factor(u6);
    assign pd6 = rb5 * f6;                         // 24 x 25 -> 49 位（实际 < 2^48）

    always_ff @(posedge clk) begin
        if (rst) begin
            v1 <= 1'b0;
        end else if (en) begin
            v1   <= s_valid;
            tag1 <= s_tag;
            m1   <= m_norm;
            s1   <= s_norm;
            z1   <= (s_d == 28'd0);
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            v2 <= 1'b0;
        end else if (en) begin
            v2   <= v1;
            tag2 <= tag1;
            m2   <= m1;
            s2   <= s1;
            z2   <= z1;
            r2   <= {lut_mem[m1[22:15]], 14'd0};   // 同步读：读地址是 S1 的寄存器
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            v3 <= 1'b0;
        end else if (en) begin
            v3   <= v2;
            tag3 <= tag2;
            m3   <= m2;
            s3   <= s2;
            z3   <= z2;
            ra3  <= r2;
            pa3  <= m2 * r2;                        // 24 x 24 -> 48 位（不溢出）
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            v4 <= 1'b0;
        end else if (en) begin
            v4   <= v3;
            tag4 <= tag3;
            m4   <= m3;
            s4   <= s3;
            z4   <= z3;
            rb4  <= pb4[47:24];                     // 向下取整（与金模型的 >> 一致）
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            v5 <= 1'b0;
        end else if (en) begin
            v5   <= v4;
            tag5 <= tag4;
            s5   <= s4;
            z5   <= z4;
            rb5  <= rb4;
            pc5  <= m4 * rb4;                       // 24 x 24 -> 48 位（不溢出）
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            v6 <= 1'b0;
        end else if (en) begin
            v6   <= v5;
            tag6 <= tag5;
            s6   <= s5;
            z6   <= z5;
            rb6  <= pd6[47:24];                     // 向下取整
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            v7 <= 1'b0;
        end else if (en) begin
            v7   <= v6;
            tag7 <= tag6;
            s7   <= s6;
            z7   <= z6;
            r7   <= rb6;
        end
    end

    // 输出直接来自寄存器；d == 0 时改写成 r = 0、s = 1。
    assign m_valid = v7;
    assign m_tag   = tag7;
    assign m_r     = z7 ? 25'd0 : {1'b0, r7};
    assign m_s     = z7 ? 6'd1  : s7;

endmodule
`default_nettype wire
