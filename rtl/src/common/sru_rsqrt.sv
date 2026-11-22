`default_nettype none
// 倒数平方根单元：256 项查找表 + 2 次牛顿迭代，逐位对齐金模型 sru.core.normal._rsqrt_unit。
//
// 输入 x 是 63 位无符号正整数（0 表示无效）；输出 (y, s)，1/sqrt(x) ≈ y / 2^s：
//   fl    = x 的位长 - 1（x = 0 时为 0）
//   e     = fl - 24                                                （-24..38）
//   e < 0：m = x << -e，然后 e = 0；e >= 0：m = x >> e               （m ∈ [2^24, 2^25)，25 位）
//   idx   = (m >> 16) & 0xFF = m[23:16]                            （8 位）
//   y     = LUT[idx]                                               （19 位，表项 < 2^19）
//   重复 2 次：t = (m * y * y) >> 38
//              factor = (3 << 24) - t
//              y = (y * factor) >> 25                              （都是向下取整）
//   e 为奇数时：y = (y * 370728) >> 19                              （370728 = round(2^19 / sqrt(2))）
//   s     = 31 + (e >> 1)                                          （31..50）
//   x == 0 时输出 y = 0、s = 0。
//
// 流水线 18 级、II = 1：每级一组寄存器，整条流水线共用一个全局使能
// en = !m_valid || m_ready（s_ready = en），每级寄存器之间最多一层宽运算：
//   S1  求位长 bl（63 位优先级编码）；
//   S2  由 bl 算 e / 移位量 / s / 奇偶 / 无效标志（都是窄逻辑）；
//   S3  归一化得 m = x >> e 或 x << -e（一次桶形移位）；
//   S4  同步读查找表：读地址取自 S3 的寄存器（m1[23:16]），读数据在 S4 寄存；
//   S5  第一次牛顿的 y² = y * y（20x20）；
//   S6  m * y² 拆成两个部分积：m * y²[37:19] 与 m * y²[18:0]（25x19 各一个）；
//   S7  部分积拼回 63 位和；
//   S8  取 [62:38] 得 t；factor = 3·2^24 - t（26 位减法）；
//   S9  y * factor（20x26）；
//   S10 乘积右移 25 位得第一次牛顿后的 y（20 位）；
//   S11 第二次牛顿的 y²；
//   S12 第二次牛顿的 m * y² 两个部分积；
//   S13 部分积拼回 63 位和；
//   S14 t、factor；
//   S15 y * factor；
//   S16 乘积右移 25 位得第二次牛顿后的 y；
//   S17 e 为奇数时乘 370728（20x19）；
//   S18 右移 19 位并与 y 选择，输出寄存器（x == 0 时改成 y = 0、s = 0）。
// 每级最多一个乘法。y² 与 m·y² 的部分积各映射一个 DSP 块（操作数都 ≤ 27x27）；
// y·factor 是 20x26，也 ≤ 27x27。右移都写成乘积高位的下标切片，避免赋值上下文把高位
// 提前截掉；与金模型的 >> 一样向下取整。
//
// 位宽（对全部 m ∈ [2^24, 2^25) 的每个查找表项抽 2000 个 m、含区间两端，共 512000 个，
// 用金模型整数算法穷举统计）：
//   m ∈ [2^24, 2^25)（25 位）；
//   y 的取值：查找表最大 523777，两次牛顿后最大 524287 = 2^19 - 1（20 位够，19 位也够）；
//   y² < 2^38（38 位，20 位操作数的乘积第 39、38 位恒为 0，所以按 19 位拆两半不丢位）；
//   m·y² < 2^63（63 位），其中每个部分积 < 2^44（44 位）；
//   t ≤ 16809935（25 位），factor = 3·2^24 - t ∈ [33521713, 33587121]（26 位，t < 3·2^24
//   所以 factor 恒为正）；
//   y·factor < 2^44（45 位），y·370728 < 2^39（39 位）。
// 查找表是 256x20 的同步读存储器，没有初值（不写 initial、不写 $readmemh），只能经 lut_* 写口
// 写入；上层在复位之后、开始送数据之前写满，写入时流水线里没有数据。表项必须 < 2^19
// （金模型生成的表最大 523777），这是本模块位宽推导的前提。
// 同步高有效复位；没有上电初值；valid 拉高后保持到握手、数据不变；valid 不组合依赖 ready。

module sru_rsqrt #(parameter int TW = 32) (
    input  wire logic            clk,
    input  wire logic            rst,
    // 查找表写口（256 x 20 位）
    input  wire logic            lut_we,
    input  wire logic [7:0]      lut_addr,
    input  wire logic [19:0]     lut_wdata,
    // 上游
    input  wire logic            s_valid,
    output logic                 s_ready,
    input  wire logic [TW-1:0]   s_tag,     // 原样带到输出
    input  wire logic [62:0]     s_x,       // 无符号；0 表示无效
    // 下游
    output logic                 m_valid,
    input  wire logic            m_ready,
    output logic [TW-1:0]        m_tag,
    output logic [19:0]          m_y,       // 尾数倒数（无符号，< 2^19）
    output logic [5:0]           m_s        // 移位数
);

    // ---- 查找表：256 x 20，同步读、单独写口，没有初值 ----
    logic [19:0] lut_mem [0:255];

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
    logic [5:0] bl;                    // x 的位长，0..63（x = 0 时为 0）
    always_comb begin
        bl = 6'd0;
        for (int i = 0; i < 63; i++) begin
            if (s_x[i]) begin
                bl = 6'(i + 1);
            end
        end
    end

    logic            v1;
    logic [TW-1:0]   tag1;
    logic [5:0]      bl1;
    logic [62:0]     x1;

    // ---- S2：e、移位量、s、奇偶、无效 ----
    wire logic signed [6:0] e;
    wire logic [5:0]        shr;
    wire logic [5:0]        shl;
    wire logic [6:0]        e2;
    wire logic [5:0]        s_norm;
    wire logic              odd_c;
    wire logic              z_c;

    assign e      = $signed({1'b0, bl1}) - 7'sd25;
    assign shr    = 6'(e[5:0]);
    assign shl    = 6'(25 - bl1);
    assign e2     = e[6] ? 7'd0 : e;
    assign s_norm = 6'(31 + (e2 >> 1));
    assign odd_c  = e2[0];
    assign z_c    = (bl1 == 6'd0);

    logic            v2;
    logic [TW-1:0]   tag2;
    logic [5:0]      shr2, shl2;
    logic            e_neg2;
    logic [5:0]      s2;
    logic            odd2;
    logic            z2;
    logic [62:0]     x2;

    // ---- S3：归一化尾数 ----
    wire logic [24:0] m_norm;
    assign m_norm = e_neg2 ? (25'(x2[24:0]) << shl2) : 25'(x2 >> shr2);

    logic            v3;
    logic [TW-1:0]   tag3;
    logic [24:0]     m1;
    logic [5:0]      s3;
    logic            odd3;
    logic            z3;

    // ---- S4：查表 ----
    logic            v4;
    logic [TW-1:0]   tag4;
    logic [24:0]     m2;
    logic [5:0]      s4;
    logic            odd4;
    logic            z4;
    logic [19:0]     y4;               // 查找表表项

    // ---- S5：y² ----
    logic            v5;
    logic [TW-1:0]   tag5;
    logic [24:0]     m3;
    logic [5:0]      s5;
    logic            odd5;
    logic            z5;
    logic [19:0]     y5;
    logic [39:0]     ys5;              // y * y

    // ---- S6：m * y² 的两个部分积 ----
    logic            v6;
    logic [TW-1:0]   tag6;
    logic [24:0]     m4;
    logic [5:0]      s6;
    logic            odd6;
    logic            z6;
    logic [19:0]     y6;
    logic [43:0]     ph6, pl6;

    // ---- S7：部分积拼回 63 位和 ----
    logic            v7;
    logic [TW-1:0]   tag7;
    logic [24:0]     m5;
    logic [5:0]      s7;
    logic            odd7;
    logic            z7;
    logic [19:0]     y7;
    logic [62:0]     sum7;

    // ---- S8：t、factor ----
    logic            v8;
    logic [TW-1:0]   tag8;
    logic [5:0]      s8;
    logic            odd8;
    logic            z8;
    logic [19:0]     y8;
    logic [25:0]     f8;

    // ---- S9：y * factor ----
    logic            v9;
    logic [TW-1:0]   tag9;
    logic [24:0]     m7;
    logic [5:0]      s9;
    logic            odd9;
    logic            z9;
    logic [19:0]     y9;
    logic [45:0]     yf9;

    // ---- S10：第一次牛顿后的 y ----
    logic            v10;
    logic [TW-1:0]   tag10;
    logic [24:0]     m8;
    logic [5:0]      s10;
    logic            odd10;
    logic            z10;
    logic [19:0]     y10;

    // ---- S11：第二次牛顿的 y² ----
    logic            v11;
    logic [TW-1:0]   tag11;
    logic [24:0]     m9;
    logic [5:0]      s11;
    logic            odd11;
    logic            z11;
    logic [19:0]     y11;
    logic [39:0]     ys11;

    // ---- S12：第二次牛顿的部分积 ----
    logic            v12;
    logic [TW-1:0]   tag12;
    logic [24:0]     m6;
    logic [5:0]      s12;
    logic            odd12;
    logic            z12;
    logic [19:0]     y12;
    logic [43:0]     ph12, pl12;

    // ---- S13：部分积和 ----
    logic            v13;
    logic [TW-1:0]   tag13;
    logic [5:0]      s13;
    logic            odd13;
    logic            z13;
    logic [19:0]     y13;
    logic [62:0]     sum13;

    // ---- S14：t、factor ----
    logic            v14;
    logic [TW-1:0]   tag14;
    logic [5:0]      s14;
    logic            odd14;
    logic            z14;
    logic [19:0]     y14;
    logic [25:0]     f14;

    // ---- S15：y * factor ----
    logic            v15;
    logic [TW-1:0]   tag15;
    logic [5:0]      s15;
    logic            odd15;
    logic            z15;
    logic [19:0]     y15;
    logic [45:0]     yf15;

    // ---- S16：第二次牛顿后的 y ----
    logic            v16;
    logic [TW-1:0]   tag16;
    logic [5:0]      s16;
    logic            odd16;
    logic            z16;
    logic [19:0]     y16;

    // ---- S17：奇数指数的乘法 ----
    logic            v17;
    logic [TW-1:0]   tag17;
    logic [5:0]      s17;
    logic            odd17;
    logic            z17;
    logic [19:0]     y17;
    logic [38:0]     yo17;

    // ---- S18：选择与输出 ----
    logic            v18;
    logic [TW-1:0]   tag18;
    logic [5:0]      s18;
    logic            z18;
    logic [19:0]     y18;

    // 部分积拼回：sum = (ph << 19) + pl
    wire logic [62:0] sum5_n;
    assign sum5_n = ({19'd0, ph6} << 19) + {19'd0, pl6};
    wire logic [62:0] sum13_n;
    assign sum13_n = ({19'd0, ph12} << 19) + {19'd0, pl12};

    // t = sum >> 38，即取 [62:38]（向下取整）；factor = (3 << 24) - t。
    wire logic [24:0] t8_n;
    wire logic [25:0] f_n8;
    assign t8_n  = sum7[62:38];
    assign f_n8  = 26'd50_331_648 - 26'(t8_n);
    wire logic [24:0] t14_n;
    wire logic [25:0] f_n14;
    assign t14_n = sum13[62:38];
    assign f_n14 = 26'd50_331_648 - 26'(t14_n);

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
            v15 <= 1'b0;
            v16 <= 1'b0;
            v17 <= 1'b0;
            v18 <= 1'b0;
        end else if (en) begin
            // S1
            v1  <= s_valid;
            tag1 <= s_tag;
            bl1 <= bl;
            x1  <= s_x;

            // S2
            v2     <= v1;
            tag2   <= tag1;
            shr2   <= shr;
            shl2   <= shl;
            e_neg2 <= e[6];
            s2     <= s_norm;
            odd2   <= odd_c;
            z2     <= z_c;
            x2     <= x1;

            // S3
            v3   <= v2;
            tag3 <= tag2;
            m1   <= m_norm;
            s3   <= s2;
            odd3 <= odd2;
            z3   <= z2;

            // S4
            v4   <= v3;
            tag4 <= tag3;
            m2   <= m1;
            s4   <= s3;
            odd4 <= odd3;
            z4   <= z3;
            y4   <= lut_mem[m1[23:16]];

            // S5
            v5   <= v4;
            tag5 <= tag4;
            m3   <= m2;
            s5   <= s4;
            odd5 <= odd4;
            z5   <= z4;
            y5   <= y4;
            ys5  <= y4 * y4;                             // 20 x 20 -> 40 位

            // S6
            v6   <= v5;
            tag6 <= tag5;
            m4   <= m3;
            s6   <= s5;
            odd6 <= odd5;
            z6   <= z5;
            y6   <= y5;
            ph6  <= m3 * ys5[37:19];                     // 25 x 19 -> 44 位
            pl6  <= m3 * ys5[18:0];

            // S7
            v7   <= v6;
            tag7 <= tag6;
            m5   <= m4;
            s7   <= s6;
            odd7 <= odd6;
            z7   <= z6;
            y7   <= y6;
            sum7 <= sum5_n;

            // S8
            v8   <= v7;
            tag8 <= tag7;
            m6   <= m5;
            s8   <= s7;
            odd8 <= odd7;
            z8   <= z7;
            y8   <= y7;
            f8   <= f_n8;

            // S9
            v9   <= v8;
            tag9 <= tag8;
            m7   <= m6;
            s9   <= s8;
            odd9 <= odd8;
            z9   <= z8;
            y9   <= y8;
            yf9  <= y8 * f8;                             // 20 x 26 -> 46 位

            // S10
            v10  <= v9;
            tag10 <= tag9;
            m8   <= m7;
            s10  <= s9;
            odd10 <= odd9;
            z10  <= z9;
            y10  <= yf9[44:25];                          // >> 25，向下取整

            // S11
            v11  <= v10;
            tag11 <= tag10;
            m9   <= m8;
            s11  <= s10;
            odd11 <= odd10;
            z11  <= z10;
            y11  <= y10;
            ys11 <= y10 * y10;

            // S12
            v12  <= v11;
            tag12 <= tag11;
            s12  <= s11;
            odd12 <= odd11;
            z12  <= z11;
            y12  <= y11;
            ph12 <= m9 * ys11[37:19];
            pl12 <= m9 * ys11[18:0];

            // S13
            v13  <= v12;
            tag13 <= tag12;
            s13  <= s12;
            odd13 <= odd12;
            z13  <= z12;
            y13  <= y12;
            sum13 <= sum13_n;

            // S14
            v14  <= v13;
            tag14 <= tag13;
            s14  <= s13;
            odd14 <= odd13;
            z14  <= z13;
            y14  <= y13;
            f14  <= f_n14;

            // S15
            v15  <= v14;
            tag15 <= tag14;
            s15  <= s14;
            odd15 <= odd14;
            z15  <= z14;
            y15  <= y14;
            yf15 <= y14 * f14;

            // S16
            v16  <= v15;
            tag16 <= tag15;
            s16  <= s15;
            odd16 <= odd15;
            z16  <= z15;
            y16  <= yf15[44:25];

            // S17
            v17  <= v16;
            tag17 <= tag16;
            s17  <= s16;
            odd17 <= odd16;
            z17  <= z16;
            y17  <= y16;
            yo17 <= 20'(y16) * 19'd370_728;              // 370728 = round(2^19 / sqrt(2))

            // S18：乘 1/sqrt(2) 时 >> 19，向下取整；x == 0 时输出 y = 0、s = 0。
            v18  <= v17;
            tag18 <= tag17;
            s18  <= s17;
            z18  <= z17;
            y18  <= odd17 ? yo17[38:19] : y17;
        end
    end

    assign m_valid = v18;
    assign m_tag   = tag18;
    assign m_y     = z18 ? 20'd0 : y18;
    assign m_s     = z18 ? 6'd0  : s18;

endmodule
`default_nettype wire
