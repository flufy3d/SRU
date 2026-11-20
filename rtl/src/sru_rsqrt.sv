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
// 流水线 11 级、II = 1：每级一组寄存器，整条流水线共用一个全局使能
// en = !m_valid || m_ready（s_ready = en）。各级：
//   S1 求位长、归一化得 m、算 e（小于 0 时置 0）、s、奇偶标志；
//   S2 同步读查找表：读地址取自 S1 的寄存器（m1[23:16]），读数据在 S2 寄存；
//   S3 第一次牛顿的 y² = y * y（20x20）；
//   S4 m * y² 拆成两个部分积：m * y²[37:19] 与 m * y²[18:0]（25x19 各一个）；
//   S5 部分积拼回 63 位和，取 [62:38] 得 t；factor = 3·2^24 - t；y * factor（20x26）；
//   S6 乘积右移 25 位得第一次牛顿后的 y（20 位）；
//   S7 第二次牛顿的 y²；
//   S8 第二次牛顿的 m * y² 两个部分积；
//   S9 第二次牛顿的 t、factor、y * factor；
//   S10 乘积右移 25 位得第二次牛顿后的 y；
//   S11 e 为奇数时乘 370728 再右移 19 位；输出寄存器（x == 0 时改成 y = 0、s = 0）。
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

    // ---- S1 的组合部分：位长、归一化、移位数 ----
    logic [5:0] bl;                    // x 的位长，0..63（x = 0 时为 0）
    always_comb begin
        bl = 6'd0;
        for (int i = 0; i < 63; i++) begin
            if (s_x[i]) begin
                bl = 6'(i + 1);
            end
        end
    end

    wire logic signed [6:0] e;         // fl - 24 = bl - 25，-25..38（x = 0 时为 -25）
    wire logic [5:0]        shr;       // e >= 0 时的右移量，0..38
    wire logic [5:0]        shl;       // e < 0 时的左移量 25 - bl，1..25
    wire logic [6:0]        e2;        // e < 0 时置 0，0..38
    wire logic [24:0]       m_norm;    // 归一化尾数，[2^24, 2^25)
    wire logic [5:0]        s_norm;    // 移位数 = 31 + e2 / 2，31..50
    wire logic              odd1_c;    // e2 为奇数：输出还要乘 1/sqrt(2)
    wire logic              z_c;       // x == 0

    assign e    = $signed({1'b0, bl}) - 7'sd25;
    assign shr  = 6'(e[5:0]);
    assign shl  = 6'(25 - bl);
    assign e2   = e[6] ? 7'd0 : e;
    // e >= 0：x 有 bl 位，右移 bl - 25 位后正好 25 位，最高位为 1；
    // e < 0：x < 2^24，左移 25 - bl 位后最高位落在第 24 位，25 位内不丢位。
    assign m_norm = e[6] ? (25'(s_x[24:0]) << shl) : 25'(s_x >> shr);
    assign s_norm = 6'(31 + (e2 >> 1));
    assign odd1_c = e2[0];
    assign z_c    = (s_x == 63'd0);

    // ---- 流水线寄存器 ----
    // S1：归一化尾数、移位数、奇偶 / 无效标志
    logic            v1;
    logic [TW-1:0]   tag1;
    logic [24:0]     m1;               // 归一化尾数，[2^24, 2^25)
    logic [5:0]      s1;               // 移位数
    logic            odd1;
    logic            z1;

    // S2：查表结果
    logic            v2;
    logic [TW-1:0]   tag2;
    logic [24:0]     m2;
    logic [5:0]      s2;
    logic            odd2;
    logic            z2;
    logic [19:0]     y2;               // 查找表表项

    // S3：y²
    logic            v3;
    logic [TW-1:0]   tag3;
    logic [24:0]     m3;
    logic [5:0]      s3;
    logic            odd3;
    logic            z3;
    logic [19:0]     y3;               // 本次牛顿的输入 y
    logic [39:0]     ys3;              // y * y（y < 2^19，第 39、38 位恒为 0）

    // S4：m * y² 的两个部分积
    logic            v4;
    logic [TW-1:0]   tag4;
    logic [24:0]     m4;
    logic [5:0]      s4;
    logic            odd4;
    logic            z4;
    logic [19:0]     y4;
    logic [43:0]     ph4;              // m * y²[37:19]，44 位
    logic [43:0]     pl4;              // m * y²[18:0]，44 位

    // S5：t、factor、y * factor
    logic            v5;
    logic [TW-1:0]   tag5;
    logic [24:0]     m5;
    logic [5:0]      s5;
    logic            odd5;
    logic            z5;
    logic [45:0]     yf5;              // y * factor，实测 < 2^44

    // S6：第一次牛顿后的 y
    logic            v6;
    logic [TW-1:0]   tag6;
    logic [24:0]     m6;
    logic [5:0]      s6;
    logic            odd6;
    logic            z6;
    logic [19:0]     y6;

    // S7：第二次牛顿的 y²
    logic            v7;
    logic [TW-1:0]   tag7;
    logic [24:0]     m7;
    logic [5:0]      s7;
    logic            odd7;
    logic            z7;
    logic [19:0]     y7;
    logic [39:0]     ys7;

    // S8：第二次牛顿的两个部分积
    logic            v8;
    logic [TW-1:0]   tag8;
    logic [24:0]     m8;
    logic [5:0]      s8;
    logic            odd8;
    logic            z8;
    logic [19:0]     y8;
    logic [43:0]     ph8;
    logic [43:0]     pl8;

    // S9：第二次牛顿的 t、factor、y * factor
    logic            v9;
    logic [TW-1:0]   tag9;
    logic [5:0]      s9;
    logic            odd9;
    logic            z9;
    logic [45:0]     yf9;

    // S10：第二次牛顿后的 y
    logic            v10;
    logic [TW-1:0]   tag10;
    logic [5:0]      s10;
    logic            odd10;
    logic            z10;
    logic [19:0]     y10;

    // S11：奇数指数时的 1/sqrt(2) 修正
    logic            v11;
    logic [TW-1:0]   tag11;
    logic [5:0]      s11;
    logic            z11;
    logic [19:0]     y11;

    // m * y² = (m * y²_hi) << 19 + (m * y²_lo)：63 位和（实测 < 2^63），
    // t = 和 >> 38，即取 [62:38]（向下取整）。
    wire logic [62:0] sum5;
    wire logic [24:0] t5;
    wire logic [25:0] f5;
    wire logic [62:0] sum9;
    wire logic [24:0] t9;
    wire logic [25:0] f9;
    // 奇数指数时的乘法：y * 370728，39 位。
    wire logic [38:0] yo11;

    assign sum5 = ({19'd0, ph4} << 19) + {19'd0, pl4};
    assign t5   = sum5[62:38];
    assign f5   = 26'd50_331_648 - 26'(t5);          // (3 << 24) - t，26 位
    assign sum9 = ({19'd0, ph8} << 19) + {19'd0, pl8};
    assign t9   = sum9[62:38];
    assign f9   = 26'd50_331_648 - 26'(t9);
    assign yo11 = y10 * 19'd370_728;                  // 370728 = round(2^19 / sqrt(2))

    always_ff @(posedge clk) begin
        if (rst) begin
            v1 <= 1'b0;
        end else if (en) begin
            v1   <= s_valid;
            tag1 <= s_tag;
            m1   <= m_norm;
            s1   <= s_norm;
            odd1 <= odd1_c;
            z1   <= z_c;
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
            odd2 <= odd1;
            z2   <= z1;
            y2   <= lut_mem[m1[23:16]];                  // 同步读：读地址是 S1 的寄存器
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
            odd3 <= odd2;
            z3   <= z2;
            y3   <= y2;
            ys3  <= y2 * y2;                             // 20 x 20 -> 40 位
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
            odd4 <= odd3;
            z4   <= z3;
            y4   <= y3;
            ph4  <= m3 * ys3[37:19];                // 25 x 19 -> 44 位
            pl4  <= m3 * ys3[18:0];                 // 25 x 19 -> 44 位
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            v5 <= 1'b0;
        end else if (en) begin
            v5   <= v4;
            tag5 <= tag4;
            m5   <= m4;
            s5   <= s4;
            odd5 <= odd4;
            z5   <= z4;
            yf5  <= y4 * f5;                             // 20 x 26 -> 46 位
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            v6 <= 1'b0;
        end else if (en) begin
            v6   <= v5;
            tag6 <= tag5;
            m6   <= m5;
            s6   <= s5;
            odd6 <= odd5;
            z6   <= z5;
            y6   <= yf5[44:25];                          // >> 25，向下取整
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            v7 <= 1'b0;
        end else if (en) begin
            v7   <= v6;
            tag7 <= tag6;
            m7   <= m6;
            s7   <= s6;
            odd7 <= odd6;
            z7   <= z6;
            y7   <= y6;
            ys7  <= y6 * y6;
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            v8 <= 1'b0;
        end else if (en) begin
            v8   <= v7;
            tag8 <= tag7;
            m8   <= m7;
            s8   <= s7;
            odd8 <= odd7;
            z8   <= z7;
            y8   <= y7;
            ph8  <= m7 * ys7[37:19];
            pl8  <= m7 * ys7[18:0];
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            v9 <= 1'b0;
        end else if (en) begin
            v9   <= v8;
            tag9 <= tag8;
            s9   <= s8;
            odd9 <= odd8;
            z9   <= z8;
            yf9  <= y8 * f9;                             // 20 x 26 -> 46 位
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            v10 <= 1'b0;
        end else if (en) begin
            v10   <= v9;
            tag10 <= tag9;
            s10   <= s9;
            odd10 <= odd9;
            z10   <= z9;
            y10   <= yf9[44:25];
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            v11 <= 1'b0;
        end else if (en) begin
            v11   <= v10;
            tag11 <= tag10;
            s11   <= s10;
            z11   <= z10;
            y11   <= odd10 ? yo11[38:19] : y10;           // 乘 1/sqrt(2)：>> 19，向下取整
        end
    end

    // 输出直接来自寄存器；x == 0 时输出 y = 0、s = 0。
    assign m_valid = v11;
    assign m_tag   = tag11;
    assign m_y     = z11 ? 20'd0 : y11;
    assign m_s     = z11 ? 6'd0  : s11;

endmodule
`default_nettype wire
