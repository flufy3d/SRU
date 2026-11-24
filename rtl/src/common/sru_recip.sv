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
// 流水线 14 级、II = 1：每级一组寄存器，整条流水线共用一个全局使能
// en = !m_valid || m_ready（s_ready = en），每级寄存器之间最多一层宽运算：
//   S1  求位长 bl（28 位优先级编码）；
//   S2  由 bl 算 shift_down / 移位量 / s（窄逻辑）；
//   S3  归一化得 m = d >> shift_down 或 d << -shift_down（一次桶形移位）；
//   S4  同步读查找表：读地址取自 S3 的寄存器（m1[22:15]），读数据在 S4 寄存；
//   S5  查找表输出寄存器 r4 -> r5（读出的数据先打一拍再进乘法器，让综合把这一级
//       并进 DSP 的输入寄存器）；
//   S6  第一次牛顿的第一乘 p = m * r（48 位）；
//   S7  u = p[47:23]、factor = 2^25 - u（26 位减法）；
//   S8  第二乘 r * factor（49 位）；
//   S9  取 [47:24] 得第一次牛顿后的 r；
//   S10 第二次牛顿的第一乘 p = m * r（48 位）；
//   S11 u、factor；
//   S12 第二乘 r * factor；
//   S13 取 [47:24] 得第二次牛顿后的 r；
//   S14 输出寄存器（d == 0 时改成 r = 0、s = 1）。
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

    // ---- S1：位长 ----
    logic [5:0] bl;                    // d 的位长，0..28（d = 0 时为 0）
    always_comb begin
        bl = 6'd0;
        for (int i = 0; i < 28; i++) begin
            if (s_d[i]) begin
                bl = 6'(i + 1);
            end
        end
    end

    logic            v1;
    logic [TW-1:0]   tag1;
    logic [5:0]      bl1;
    logic [27:0]     d1;

    // ---- S2：shift_down / 移位量 / s ----
    wire logic signed [5:0] sd;        // shift_down = bl - 24，-24..4（d = 0 时为 -24）
    wire logic [4:0]        smag;      // |shift_down|，0..24
    wire logic [5:0]        s_norm;    // 移位数 = 47 + shift_down，23..51（d = 0 时不用）
    wire logic              z_c;       // d == 0

    assign sd     = $signed(bl1) - 6'sd24;   // 有符号减，0 - 24 得 -24
    assign smag   = sd[5] ? 5'(-sd) : 5'(sd[4:0]);
    assign s_norm = 6'(47 + sd);
    assign z_c    = (bl1 == 6'd0);

    logic            v2;
    logic [TW-1:0]   tag2;
    logic [4:0]      smag2;
    logic            down2;
    logic [5:0]      s2;
    logic            z2;
    logic [27:0]     d2;

    // ---- S3：归一化尾数 ----
    wire logic [27:0] dsh;
    assign dsh = down2 ? (d2 >> smag2) : (d2 << smag2);
    wire logic [23:0] m_norm;
    assign m_norm = dsh[23:0];

    logic            v3;
    logic [TW-1:0]   tag3;
    logic [23:0]     m1;
    logic [5:0]      s3;
    logic            z3;

    // ---- S4：查表（同步读） ----
    logic            v4;
    logic [TW-1:0]   tag4;
    logic [23:0]     m2;
    logic [5:0]      s4;
    logic            z4;
    logic [23:0]     r4;               // LUT[idx] << 14，24 位

    // ---- S5：查表输出寄存器（读出先进这一级，再进乘法器） ----
    logic            v5;
    logic [TW-1:0]   tag5;
    logic [23:0]     m3;
    logic [5:0]      s5;
    logic            z5;
    logic [23:0]     r5;

    // ---- S6：第一次牛顿的第一乘 ----
    logic            v6;
    logic [TW-1:0]   tag6;
    logic [23:0]     m4;
    logic [5:0]      s6;
    logic            z6;
    logic [23:0]     ra6;              // 本次牛顿的输入 r，24 位
    logic [47:0]     pa6;              // m * r，48 位

    // ---- S7：u、factor ----
    logic            v7;
    logic [TW-1:0]   tag7;
    logic [23:0]     m5;
    logic [5:0]      s7;
    logic            z7;
    logic [23:0]     ra7;
    logic [24:0]     f7;

    // ---- S8：第一次牛顿的第二乘 ----
    logic            v8;
    logic [TW-1:0]   tag8;
    logic [23:0]     m6;
    logic [5:0]      s8;
    logic            z8;
    logic [48:0]     pb8;              // r * factor

    // ---- S9：第一次牛顿后的 r ----
    logic            v9;
    logic [TW-1:0]   tag9;
    logic [23:0]     m7;
    logic [5:0]      s9;
    logic            z9;
    logic [23:0]     rb9;

    // ---- S10：第二次牛顿的第一乘 ----
    logic            v10;
    logic [TW-1:0]   tag10;
    logic [5:0]      s10;
    logic            z10;
    logic [23:0]     ra10;
    logic [47:0]     pa10;

    // ---- S11：u、factor ----
    logic            v11;
    logic [TW-1:0]   tag11;
    logic [5:0]      s11;
    logic            z11;
    logic [23:0]     ra11;
    logic [24:0]     f11;

    // ---- S12：第二次牛顿的第二乘 ----
    logic            v12;
    logic [TW-1:0]   tag12;
    logic [5:0]      s12;
    logic            z12;
    logic [48:0]     pb12;

    // ---- S13：第二次牛顿后的 r ----
    logic            v13;
    logic [TW-1:0]   tag13;
    logic [5:0]      s13;
    logic            z13;
    logic [23:0]     rb13;

    // ---- S14：输出 ----
    logic            v14;
    logic [TW-1:0]   tag14;
    logic [5:0]      s14;
    logic            z14;
    logic [23:0]     r14;

    // u = (m * r) >> 23：直接取 48 位乘积的高 25 位，向下取整（与金模型的 >> 一致）。
    wire logic [24:0] u7_n;
    wire logic [24:0] u11_n;
    assign u7_n  = pa6[47:23];
    assign u11_n = pa10[47:23];

    // factor = 2^25 - u，25 位（u ≤ 2^25-1 时非负）。
    wire logic [25:0] fdiff7;
    wire logic [25:0] fdiff11;
    assign fdiff7  = 26'd33_554_432 - 26'(u7_n);
    assign fdiff11 = 26'd33_554_432 - 26'(u11_n);

    always_ff @(posedge clk) begin
        if (rst) begin
            v1  <= 1'b0;
            v2  <= 1'b0;
            v3  <= 1'b0;
            v4  <= 1'b0;
            v5  <= 1'b0;
            v6  <= 1'b0;
            v7  <= 1'b0;
            v8  <= 1'b0;
            v9  <= 1'b0;
            v10 <= 1'b0;
            v11 <= 1'b0;
            v12 <= 1'b0;
            v13 <= 1'b0;
            v14 <= 1'b0;
        end else if (en) begin
            // S1
            v1  <= s_valid;
            tag1 <= s_tag;
            bl1 <= bl;
            d1  <= s_d;

            // S2
            v2    <= v1;
            tag2  <= tag1;
            smag2 <= smag;
            down2 <= !sd[5];
            s2    <= s_norm;
            z2    <= z_c;
            d2    <= d1;

            // S3
            v3   <= v2;
            tag3 <= tag2;
            m1   <= m_norm;
            s3   <= s2;
            z3   <= z2;

            // S4
            v4   <= v3;
            tag4 <= tag3;
            m2   <= m1;
            s4   <= s3;
            z4   <= z3;
            r4   <= {lut_mem[m1[22:15]], 14'd0};   // 同步读：读地址是 S3 的寄存器

            // S5：查表输出寄存器（r4 不动，下一拍才进乘法器）
            v5   <= v4;
            tag5 <= tag4;
            m3   <= m2;
            s5   <= s4;
            z5   <= z4;
            r5   <= r4;

            // S6
            v6   <= v5;
            tag6 <= tag5;
            m4   <= m3;
            s6   <= s5;
            z6   <= z5;
            ra6  <= r5;
            pa6  <= m3 * r5;                        // 24 x 24 -> 48 位（不溢出）

            // S7
            v7   <= v6;
            tag7 <= tag6;
            m5   <= m4;
            s7   <= s6;
            z7   <= z6;
            ra7  <= ra6;
            f7   <= fdiff7[24:0];

            // S8
            v8   <= v7;
            tag8 <= tag7;
            m6   <= m5;
            s8   <= s7;
            z8   <= z7;
            pb8  <= ra7 * f7;                       // 24 x 25 -> 49 位（实际 < 2^48）

            // S9
            v9   <= v8;
            tag9 <= tag8;
            m7   <= m6;
            s9   <= s8;
            z9   <= z8;
            rb9  <= pb8[47:24];                     // 向下取整（与金模型的 >> 一致）

            // S10
            v10  <= v9;
            tag10 <= tag9;
            s10  <= s9;
            z10  <= z9;
            ra10 <= rb9;
            pa10 <= m7 * rb9;                       // 24 x 24 -> 48 位（不溢出）

            // S11
            v11  <= v10;
            tag11 <= tag10;
            s11  <= s10;
            z11  <= z10;
            ra11 <= ra10;
            f11  <= fdiff11[24:0];

            // S12
            v12  <= v11;
            tag12 <= tag11;
            s12  <= s11;
            z12  <= z11;
            pb12 <= ra11 * f11;

            // S13
            v13  <= v12;
            tag13 <= tag12;
            s13  <= s12;
            z13  <= z12;
            rb13 <= pb12[47:24];

            // S14
            v14  <= v13;
            tag14 <= tag13;
            s14  <= s13;
            z14  <= z13;
            r14  <= rb13;
        end
    end

    // 输出直接来自寄存器；d == 0 时改写成 r = 0、s = 1。
    assign m_valid = v14;
    assign m_tag   = tag14;
    assign m_r     = z14 ? 25'd0 : {1'b0, r14};
    assign m_s     = z14 ? 6'd1  : s14;

endmodule
`default_nettype wire
