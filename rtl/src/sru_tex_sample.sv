`default_nettype none
// 贴图采样单元：片上贴图块缓冲 + 4 抽头双线性，三个 KIND 之一。
// 金模型是 sru/core/texfetch.py：地址逐式照 disp_addr / alpha_addr / color_addr，
// 混合逐式照 disp_blend / alpha_blend / color_blend，结果与 disp_sample /
// alpha_sample / color_sample_565 逐位相同。
//
// 一、地址（KIND 0 位移、1 alpha、2 颜色）
//
//   KIND 0：p = t * 63（22 位，t 是 16 位 Q16 坐标，0..65535），i0 = p >> 16，
//           f = p[15:0]（Q16 权重），i1 = min(i0 + 1, 63)。
//           注意 t 已经是 16 位，金模型的 clip(t, 0, 65535) 不起作用。
//   KIND 1：t8 = t >> 8（0..255），之后与 KIND 2 同。
//   KIND 2：p = t8 * 64（14 位），i0 = p >> 8，f = p[7:0]（Q8 权重），
//           i1 = min(i0 + 1, 63)。u8 = s_u[7:0]，高 8 位忽略。
//   块内下标照 texfetch._tile_axis：(i * L) >> 6，L = 1 << lvl（2 的幂），
//   所以就是 i >> (6 - lvl)，一个桶形移位，没有乘法器、没有除法。
//
//   四个抽头的块内下标只差 0 或 1（这是「每个存储体每拍最多读一次」的前提）：
//     i1 有两种来源：i1 = i0（钳制）时两个下标相同；否则 i1 = i0 + 1。
//     记 r = (i0 * L) mod 64，则
//       ((i1 * L) >> 6) - ((i0 * L) >> 6) = ((i0 * L + L) >> 6) - ((i0 * L) >> 6)
//                                          = (r + L) >> 6。
//     等级 0..6 对应 1 <= L <= 64，而 0 <= r <= 63，所以 r + L <= 127 < 128，
//     差只能是 0 或 1。（L = 1 时 r = 0，差恒 0。）v 方向同一个式子。
//   于是四个抽头的 (iv 最低位, iu 最低位) 两两组合最多各出现一次：四个抽头最多占
//   4 个体，每个体最多一个（两个抽头落在同一个纹素时它们本来就在同一个体、同一个
//   地址，共用一个读口）。
//
// 二、存储体
//
//   4 个体，按 (iv 最低位, iu 最低位) 分；体内地址 {iv[5:1], iu[5:1]}（10 位，与等级
//   无关，最大 64×64 时寻址 1024 项）。每个体 1024 × DW 位，一个同步写口（装载）、
//   一个同步读口（采样）。写数据和读地址都不带复位、不写上电初值。
//   装载：iv = ld_idx >> lvl、iu = ld_idx & (L - 1)，一拍一个纹素，无反压。
//   装载与采样不同拍（上层保证：流水里还有采样时不装载），测试平台有断言。
//   一次采样的 4 个体读地址由下式选：体 (vp, up) 的地址取四个抽头里
//   iv 奇偶 = vp、iu 奇偶 = up 的那一个（这样的抽头至多一个，且同体抽头必同纹素）。
//
// 三、混合
//
//   金模型是 a*(Q - f) + b*f；这里写成 a*Q + (b - a)*f，代数上相同，每次线性插值
//   只用一个乘法器：u 方向两次、v 方向一次，位移 3 个、alpha 3 个、颜色每通道 3 个。
//   位宽（有符号，见各信号声明）：
//     位移  (b-a) 9 位 × fu 16 位（表达式里补 1 位符号位）；top/bot 25 位；
//           (bot-top) 26 位 × fv 16 位；和 42 位，算术右移 32。
//     alpha (b-a) 9 位 × fu 8 位；top/bot 17 位；(bot-top) 18 位 × fv 8 位；
//           和 26 位，算术右移 16。
//     颜色  r/b 通道 (b-a) 6 位、g 通道 7 位，× fu 8 位；top/bot 15 位；
//           (bot-top) 16 位 × fv 8 位；和 24 位，算术右移 16。每通道一次 >>16。
//
//   最后的 >> 32 / >> 16 作用在有符号和上（算术右移）。和恒非负：把 a*Q + (b-a)*f
//   展开就是 a*(Q-f) + b*f，四个抽头都是非负的 8/16 位码值、权重在 0..Q-1，
//   所以 top、bot、最后的和都是非负量的凸组合（分子）——中间项 (b-a)*f 可以是负数，
//   但它与 a*Q 的和恰好等于非负的插值中间量，且不超出上面声明的位宽。
//   因此算术右移与金模型对非负 int64 做 >> 相同。
//
// 四、流水（4 级，II = 1）
//
//   A 地址：算 4 个体读地址、四个抽头的体号、权重、user，连同 valid 打一拍；
//            体的读地址在这一级进寄存器（ra_q）。
//   B 读体：同步读出的 4 个体数据（rd_q）、A 的体号 → 抽头，u 方向混合。
//   C      v 方向混合（top/bot、fv 在这一级）。
//   D 输出寄存器：m_valid / m_data / m_user。
//   整体反压：m_ready = 0 时整条流水停住，s_ready = m_ready | ~m_valid，
//   各级寄存器共用使能 pipe_adv。valid 拉高后保持到握手、数据不变；
//   valid 不组合依赖 m_ready（m_valid 是寄存器）。
//
//   复位：同步、低有效（端口名按接口定义写成 rst_n）。只有 valid 在复位时清零，
//   数据寄存器不复位（docs/rtl.md 第 3 节第 2 条）。
module sru_tex_sample #(
    parameter int KIND = 0,                       // 0 位移、1 alpha、2 颜色
    parameter int UW   = 8,                       // 随采样带过去的用户字段宽度
    localparam int DW  = (KIND == 2) ? 16 : 8,    // 纹素位宽
    localparam int FW  = (KIND == 0) ? 16 : 8     // 权重位宽（Q16 / Q8）
) (
    input  wire logic            clk,
    input  wire logic            rst_n,           // 同步、低有效
    // 装载口：按行优先写一片贴图块，一拍一个纹素，无反压
    input  wire logic            ld_valid,
    input  wire logic [2:0]      ld_lvl,          // 等级 log2(L)，0..6
    input  wire logic [11:0]     ld_idx,          // 块内行优先下标 iv * L + iu
    input  wire logic [DW-1:0]   ld_data,
    // 采样请求
    input  wire logic            s_valid,
    output logic                 s_ready,
    input  wire logic [2:0]      s_lvl,
    input  wire logic [15:0]     s_u,
    input  wire logic [15:0]     s_v,
    input  wire logic [UW-1:0]   s_user,
    // 结果
    output logic                 m_valid,
    input  wire logic            m_ready,
    output logic [DW-1:0]        m_data,
    output logic [UW-1:0]        m_user
);

    localparam int AW = 10;                       // 体内地址位宽
    localparam int NB = 1 << AW;                  // 每体项数（32 × 32 个纹素）

    // ------------------------------------------------------------ 地址
    // 稠密下标 i0/i1（0..63）与权重 f。
    logic [5:0]    iu0, iu1, iv0, iv1;
    logic [FW-1:0] fu, fv;

    generate
        if (KIND == 0) begin : g_addr_disp
            logic [21:0] pu, pv;
            assign pu  = (22'(s_u) << 6) - 22'(s_u);       // t * 63 = (t << 6) - t
            assign pv  = (22'(s_v) << 6) - 22'(s_v);
            assign iu0 = 6'(pu >> 16);                     // 0..62
            assign iv0 = 6'(pv >> 16);
            assign fu  = pu[15:0];                         // Q16 权重
            assign fv  = pv[15:0];
            assign iu1 = (iu0 == 6'd63) ? 6'd63 : (iu0 + 6'd1);
            assign iv1 = (iv0 == 6'd63) ? 6'd63 : (iv0 + 6'd1);
        end else begin : g_addr_frag
            logic [7:0]  u8, v8;
            logic [13:0] pu, pv;
            // KIND 1：Q16 坐标先取高 8 位（金模型的 clip(t,0,65535) >> 8）；
            // KIND 2：低 8 位就是 u8 / v8，高 8 位忽略。
            assign u8  = (KIND == 2) ? s_u[7:0] : s_u[15:8];
            assign v8  = (KIND == 2) ? s_v[7:0] : s_v[15:8];
            assign pu  = 14'(u8) << 6;                     // t8 * 64
            assign pv  = 14'(v8) << 6;
            assign iu0 = 6'(pu >> 8);                      // 0..63
            assign iv0 = 6'(pv >> 8);
            assign fu  = pu[7:0];                          // Q8 权重
            assign fv  = pv[7:0];
            assign iu1 = (iu0 == 6'd63) ? 6'd63 : (iu0 + 6'd1);
            assign iv1 = (iv0 == 6'd63) ? 6'd63 : (iv0 + 6'd1);
        end
    endgenerate

    // 块内下标：i >> (6 - lvl)，即 (i * L) >> 6。
    logic [2:0] sh;
    logic [5:0] tiu0, tiu1, tiv0, tiv1;
    assign sh   = 3'd6 - s_lvl;
    assign tiu0 = iu0 >> sh;
    assign tiu1 = iu1 >> sh;
    assign tiv0 = iv0 >> sh;
    assign tiv1 = iv1 >> sh;

    // 体 (vp, up) 的读地址：四个抽头里奇偶匹配的那一个（至多一个）。
    function automatic logic [AW-1:0] bank_ra(input logic [5:0] iv_a,
                                              input logic [5:0] iv_b,
                                              input logic [5:0] iu_a,
                                              input logic [5:0] iu_b,
                                              input logic       vp,
                                              input logic       up);
        logic [5:0] ivs, ius;
        ivs = (iv_a[0] == vp) ? iv_a : iv_b;
        ius = (iu_a[0] == up) ? iu_a : iu_b;
        return {ivs[5:1], ius[5:1]};
    endfunction

    logic [AW-1:0] ra_mux [0:3];
    assign ra_mux[0] = bank_ra(tiv0, tiv1, tiu0, tiu1, 1'b0, 1'b0);
    assign ra_mux[1] = bank_ra(tiv0, tiv1, tiu0, tiu1, 1'b0, 1'b1);
    assign ra_mux[2] = bank_ra(tiv0, tiv1, tiu0, tiu1, 1'b1, 1'b0);
    assign ra_mux[3] = bank_ra(tiv0, tiv1, tiu0, tiu1, 1'b1, 1'b1);

    // 四个抽头的体号：a00 = (iv0,iu0)、a10 = (iv0,iu1)、a01 = (iv1,iu0)、a11 = (iv1,iu1)。
    logic [1:0] ba00, ba10, ba01, ba11;
    assign ba00 = {tiv0[0], tiu0[0]};
    assign ba10 = {tiv0[0], tiu1[0]};
    assign ba01 = {tiv1[0], tiu0[0]};
    assign ba11 = {tiv1[0], tiu1[0]};

    // ------------------------------------------------------------ 装载地址
    logic [11:0]   ld_mask;
    logic [5:0]    ld_iv, ld_iu;
    logic [1:0]    ld_bank;
    logic [AW-1:0] ld_addr;

    assign ld_mask = 12'((12'd1 << ld_lvl) - 12'd1);   // L - 1
    assign ld_iv   = 6'(ld_idx >> ld_lvl);             // iv = idx >> lvl
    assign ld_iu   = 6'(ld_idx & ld_mask);             // iu = idx & (L - 1)
    assign ld_bank = {ld_iv[0], ld_iu[0]};
    assign ld_addr = {ld_iv[5:1], ld_iu[5:1]};

    // ------------------------------------------------------------ 握手与流水控制
    logic pipe_adv;
    logic accept;
    assign pipe_adv = !m_valid || m_ready;
    assign s_ready  = pipe_adv;
    assign accept   = s_valid && s_ready;

    // 存储体：4 × 1024 项，每体一个同步写口、一个同步读口（读地址、读数据各一拍）。
    wire [DW-1:0] rd_bank [0:3];

    generate
        for (genvar g = 0; g < 4; g++) begin : g_mem
            logic [DW-1:0] mem [0:NB-1];       // 不带复位、不上电初值
            logic [AW-1:0] ra_q;               // 读地址寄存器
            logic [DW-1:0] rd_q;               // 读数据寄存器

            always_ff @(posedge clk) begin
                if (ld_valid && (ld_bank == 2'(g))) begin
                    mem[ld_addr] <= ld_data;
                end
            end

            always_ff @(posedge clk) begin
                if (pipe_adv) begin
                    ra_q <= ra_mux[g];
                end
            end

            always_ff @(posedge clk) begin
                if (pipe_adv) begin
                    rd_q <= mem[ra_q];
                end
            end

            assign rd_bank[g] = rd_q;
        end
    endgenerate

    // 第 A 级寄存器：抽头体号、权重、user。
    logic [1:0]    ba00_a, ba10_a, ba01_a, ba11_a;
    logic [FW-1:0] fu_a, fv_a;
    logic [UW-1:0] user_a;

    // 第 B 级寄存器：体号、权重、user 再打一拍（rd_q 与它们同拍有效）。
    logic [1:0]    ba00_b, ba10_b, ba01_b, ba11_b;
    logic [FW-1:0] fu_b, fv_b;
    logic [UW-1:0] user_b;

    // 第 C 级寄存器：u 方向混合结果之外还有 fv、user。
    logic [FW-1:0] fv_c;
    logic [UW-1:0] user_c;

    always_ff @(posedge clk) begin
        if (pipe_adv) begin
            ba00_a <= ba00;
            ba10_a <= ba10;
            ba01_a <= ba01;
            ba11_a <= ba11;
            fu_a   <= fu;
            fv_a   <= fv;
            user_a <= s_user;

            ba00_b <= ba00_a;
            ba10_b <= ba10_a;
            ba01_b <= ba01_a;
            ba11_b <= ba11_a;
            fu_b   <= fu_a;
            fv_b   <= fv_a;
            user_b <= user_a;

            fv_c   <= fv_b;
            user_c <= user_b;
        end
    end

    // ------------------------------------------------------------ valid 流水
    logic v_a, v_b, v_c;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            v_a     <= 1'b0;
            v_b     <= 1'b0;
            v_c     <= 1'b0;
            m_valid <= 1'b0;
        end else if (pipe_adv) begin
            v_a     <= accept;
            v_b     <= v_a;
            v_c     <= v_b;
            m_valid <= v_c;
        end
    end

    // ------------------------------------------------------------ 混合（第 B、C、D 级）
    generate
        if (KIND == 0) begin : g_blend_disp
            // 8 位纹素、Q16 权重。u 方向：top/bot 25 位有符号；v 方向：26 × 16 → 42 位。
            logic [DW-1:0]     a00, a10, a01, a11;
            logic signed [8:0] du0, du1;
            logic signed [16:0] fu_s;
            logic signed [24:0] p10, p11, top_n, bot_n;
            logic signed [24:0] a00_ext, a01_ext;
            logic signed [16:0] fv_s;
            logic signed [25:0] dv_c;
            logic signed [41:0] prod, top_ext, sum;

            assign a00 = rd_bank[ba00_b];
            assign a10 = rd_bank[ba10_b];
            assign a01 = rd_bank[ba01_b];
            assign a11 = rd_bank[ba11_b];

            assign a00_ext = $signed({1'b0, a00});
            assign a01_ext = $signed({1'b0, a01});
            assign du0     = $signed({1'b0, a10}) - $signed({1'b0, a00});
            assign du1     = $signed({1'b0, a11}) - $signed({1'b0, a01});
            assign fu_s    = $signed({1'b0, fu_b});        // 16 位权重补 1 位符号位

            // top = a00*Q16 + (a10 - a00)*fu
            assign p10   = du0 * fu_s;                     // 9 × 16 → 25 位
            assign p11   = du1 * fu_s;
            assign top_n = (a00_ext <<< 16) + p10;
            assign bot_n = (a01_ext <<< 16) + p11;

            logic signed [24:0] top_d, bot_d;              // 第 C 级
            always_ff @(posedge clk) begin
                if (pipe_adv) begin
                    top_d <= top_n;
                    bot_d <= bot_n;
                end
            end

            // sum = top*Q16 + (bot - top)*fv；和恒非负，算术右移与金模型相同。
            assign fv_s    = $signed({1'b0, fv_c});
            assign dv_c    = bot_d - top_d;                // 26 位
            assign prod    = dv_c * fv_s;                  // 26 × 16 → 42 位
            assign top_ext = top_d;
            assign sum     = (top_ext <<< 16) + prod;

            always_ff @(posedge clk) begin
                if (pipe_adv) begin
                    m_data <= DW'(sum >>> 32);
                end
            end
        end else if (KIND == 1) begin : g_blend_alpha
            // 8 位纹素、Q8 权重。top/bot 17 位；v 方向 18 × 8 → 26 位。
            logic [DW-1:0]      a00, a10, a01, a11;
            logic signed [8:0]  du0, du1, fu_s, fv_s;
            logic signed [16:0] p10, p11, top_n, bot_n;
            logic signed [16:0] a00_ext, a01_ext;
            logic signed [17:0] dv_c;
            logic signed [25:0] prod, top_ext, sum;

            assign a00 = rd_bank[ba00_b];
            assign a10 = rd_bank[ba10_b];
            assign a01 = rd_bank[ba01_b];
            assign a11 = rd_bank[ba11_b];

            assign a00_ext = $signed({1'b0, a00});
            assign a01_ext = $signed({1'b0, a01});
            assign du0     = $signed({1'b0, a10}) - $signed({1'b0, a00});
            assign du1     = $signed({1'b0, a11}) - $signed({1'b0, a01});
            assign fu_s    = $signed({1'b0, fu_b});

            assign p10   = du0 * fu_s;                     // 9 × 8 → 17 位
            assign p11   = du1 * fu_s;
            assign top_n = (a00_ext <<< 8) + p10;
            assign bot_n = (a01_ext <<< 8) + p11;

            logic signed [16:0] top_d, bot_d;              // 第 C 级
            always_ff @(posedge clk) begin
                if (pipe_adv) begin
                    top_d <= top_n;
                    bot_d <= bot_n;
                end
            end

            assign fv_s    = $signed({1'b0, fv_c});
            assign dv_c    = bot_d - top_d;                // 18 位
            assign prod    = dv_c * fv_s;                  // 18 × 8 → 26 位
            assign top_ext = top_d;
            assign sum     = (top_ext <<< 8) + prod;

            always_ff @(posedge clk) begin
                if (pipe_adv) begin
                    m_data <= DW'(sum >>> 16);
                end
            end
        end else begin : g_blend_color
            // RGB565、Q8 权重。按通道插值（避免打包整数的进位串色）。
            // r：位 15:11（5 位）；g：位 10:5（6 位）；b：位 4:0（5 位）。
            logic [DW-1:0]      a00, a10, a01, a11;
            logic signed [14:0] top_n [0:2];
            logic signed [14:0] bot_n [0:2];
            logic signed [14:0] top_d [0:2];
            logic signed [14:0] bot_d [0:2];
            logic signed [23:0] sum   [0:2];

            assign a00 = rd_bank[ba00_b];
            assign a10 = rd_bank[ba10_b];
            assign a01 = rd_bank[ba01_b];
            assign a11 = rd_bank[ba11_b];

            for (genvar ch = 0; ch < 3; ch++) begin : g_ch
                localparam int CSH = (ch == 0) ? 11 : (ch == 1) ? 5 : 0;
                localparam int CWD = (ch == 1) ? 6 : 5;

                logic [CWD-1:0]      c00, c10, c01, c11;
                logic signed [CWD:0] du0, du1;          // 6 / 7 位
                logic signed [8:0]   fu_s, fv_s;
                logic signed [14:0]  p10, p11, a00_ext, a01_ext;
                logic signed [15:0]  dv_d;
                logic signed [23:0]  prod, top_ext;

                assign c00 = CWD'(a00 >> CSH);
                assign c10 = CWD'(a10 >> CSH);
                assign c01 = CWD'(a01 >> CSH);
                assign c11 = CWD'(a11 >> CSH);

                assign a00_ext = $signed({1'b0, c00});
                assign a01_ext = $signed({1'b0, c01});
                assign du0     = $signed({1'b0, c10}) - $signed({1'b0, c00});
                assign du1     = $signed({1'b0, c11}) - $signed({1'b0, c01});
                assign fu_s    = $signed({1'b0, fu_b});

                assign p10    = du0 * fu_s;                 // 6/7 × 8 → 14/15 位
                assign p11    = du1 * fu_s;
                assign top_n[ch] = (a00_ext <<< 8) + p10;
                assign bot_n[ch] = (a01_ext <<< 8) + p11;

                // 第 C 级（与上面的 u 混合同拍推送）
                assign fv_s   = $signed({1'b0, fv_c});
                assign dv_d   = bot_d[ch] - top_d[ch];      // 16 位
                assign prod   = dv_d * fv_s;                // 16 × 8 → 24 位
                assign top_ext = top_d[ch];
                assign sum[ch] = (top_ext <<< 8) + prod;
            end

            always_ff @(posedge clk) begin
                if (pipe_adv) begin
                    top_d[0] <= top_n[0];
                    bot_d[0] <= bot_n[0];
                    top_d[1] <= top_n[1];
                    bot_d[1] <= bot_n[1];
                    top_d[2] <= top_n[2];
                    bot_d[2] <= bot_n[2];
                    m_data <= {5'(sum[0] >>> 16), 6'(sum[1] >>> 16), 5'(sum[2] >>> 16)};
                end
            end
        end
    endgenerate

    // 第 C 级寄存器（fv、user）在第 B→C 的沿上打拍，与 top_d / bot_d 对齐；
    // m_user 与 m_data 同拍（第 D 级）。
    always_ff @(posedge clk) begin
        if (pipe_adv) begin
            m_user <= user_c;
        end
    end

endmodule
`default_nettype wire
