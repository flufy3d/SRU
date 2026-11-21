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
//   四个抽头的块内下标只差 0 或 1（这是按字装载的依据）：
//     i1 有两种来源：i1 = i0（钳制）时两个下标相同；否则 i1 = i0 + 1。
//     记 r = (i0 * L) mod 64，则
//       ((i1 * L) >> 6) - ((i0 * L) >> 6) = ((i0 * L + L) >> 6) - ((i0 * L) >> 6)
//                                          = (r + L) >> 6。
//     等级 0..6 对应 1 <= L <= 64，而 0 <= r <= 63，所以 r + L <= 127 < 128，
//     差只能是 0 或 1。（L = 1 时 r = 0，差恒 0。）v 方向同一个式子。
//
// 二、装载口与存储：按字号的奇偶分两块
//
//   DDR 里一块贴图是行优先、从字边界开始的连续 512 位字（sru/asset/ddrimage.py）：
//   位移 / alpha 每字 64 个 8 位纹素，颜色每字 32 个 RGB565（每个 2 字节小端）。
//   纹素的块内线性下标 idx = iv * L + iu（texfetch.texel_index），字号
//   w = idx >> SH，字内位置 off = idx & (TPW - 1)，其中
//     KIND 0/1：SH = 6、TPW = 64（一个 8 位纹素占 1 字节）；
//     KIND 2  ：SH = 5、TPW = 32（一个 RGB565 占 2 字节小端）。
//   装载口一拍收一个字：ld_word 是块内字号（位移 / alpha 0..63，颜色 0..127），
//   ld_data 是 512 位字，字节 0 在 [7:0]。纹素字节在字里的位置就是上面 off 的字节位置，
//   所以不需要知道等级——等级只在采样时决定 idx 怎么算。
//
//   两块存储器：偶数号字一块、奇数号字一块，体内地址 w >> 1。每块深度 = 最大字数的
//   一半（位移 / alpha 32，颜色 64），宽 512 位；一个写口 + 两个同步读口。
//   装载与采样不同拍（上层保证：流水里还有采样时不装载），所以写口与读口不会冲突，
//   综合时可以用真双口 RAM、装载时借用其中一个读口的写功能。
//
//   为什么每块两个读口够用（每块最多 2 个不同的字）：
//   四个线性下标是 base、base+du、base+dv、base+du+dv，其中
//     du = iu1 - iu0 ∈ {0, 1}，dv = (iv1 - iv0) * L ∈ {0, L}（iv1 = iv0 或 iv0+1）。
//   同一行的两个下标差 du <= 1，字号差 0 或 1（相邻字，一偶一奇）。分四种情况：
//     1. dv = 0（iv1 = iv0）：四个下标只有 base、base+du 两种，字号最多两个相邻字。
//     2. 0 < dv < TPW：四个下标落在 [base, base+dv+1] 里，区间长度 dv+1 <= TPW，
//        最多落在两个字里（一偶一奇）。
//     3. dv = TPW（位移 / alpha 的 L = 64、颜色的 L = 32）：第二行 = 第一行 + TPW，
//        字号恰好 +1。第一行最多 {W, W+1}，全部落在 {W, W+1, W+2}：每种奇偶最多 2 个。
//     4. dv = 2 * TPW（颜色 L = 64）：第二行字号 +2（奇偶不变）。第一行最多 {W, W+1}，
//        全部落在 {W, W+1, W+2, W+3}：偶数号、奇数号各最多 2 个。
//   所以两块存储器各最多 2 个不同的字，两个读口够用；两个抽头同字时它们本来就在
//   同一个体的同一个地址，共用一个读口（口 0 取该体里第一个抽头的字，口 1 取第一个
//   不同的字，抽头按字号是否等于口 0 的字选口）。
//   tests/test_rtl_tex_sample.py 对所有等级、所有 (iv0, iu0) 穷举验证这件事。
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
// 四、流水（5 级，II = 1）
//
//   A 地址：四个线性下标 → 字号、字内位置、两个体的四个读地址、每个抽头的读口；
//           读地址进寄存器。
//   B 读字：两块存储器各两个同步读口，512 位读数据进寄存器。
//   C 选纹素：每个抽头先在 4 个读口里选字（4:1 × 512 位），再按字内位置选纹素
//           （位移 / alpha 64 选 1 的 8 位，颜色 32 选 1 的 16 位）；选纹素的
//           多路器单独一级，不与读存储器、乘法器同拍。
//   D u 方向混合（top/bot）。
//   E v 方向混合 + 输出寄存器：m_valid / m_data / m_user。
//   整体反压：m_ready = 0 时整条流水停住，s_ready = m_ready | ~m_valid，
//   各级寄存器共用使能 pipe_adv。valid 拉高后保持到握手、数据不变；
//   valid 不组合依赖 m_ready（m_valid 是寄存器）。
//
//   复位：同步、高有效（与仓库其余模块一致）。只有 valid 在复位时清零，
//   数据寄存器不复位（docs/rtl.md 第 3 节第 2 条）。
module sru_tex_sample #(
    parameter int KIND = 0,                       // 0 位移、1 alpha、2 颜色
    parameter int UW   = 8,                       // 随采样带过去的用户字段宽度
    localparam int DW  = (KIND == 2) ? 16 : 8,    // 纹素位宽
    localparam int FW  = (KIND == 0) ? 16 : 8     // 权重位宽（Q16 / Q8）
) (
    input  wire logic            clk,
    input  wire logic            rst,             // 同步、高有效
    // 装载口：一拍收 DDR 的一个 512 位字，无反压
    input  wire logic            ld_valid,
    input  wire logic [6:0]      ld_word,         // 块内字号：位移/alpha 0..63，颜色 0..127
    input  wire logic [511:0]    ld_data,         // 小端：字节 0 在 [7:0]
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

    // 每字的纹素数 TPW = 2^SH；字内位置的位宽 = SH；纹素字节数的 log2 = TLOG。
    localparam int SH   = (KIND == 2) ? 5 : 6;
    localparam int TPW  = 1 << SH;
    localparam int TLOG = (KIND == 2) ? 4 : 3;    // 8 位纹素 -> 3，RGB565 -> 4
    // 最大字数 NW（位移 / alpha 64，颜色 128），每块深度 NB = NW / 2。
    localparam int NW   = (KIND == 2) ? 128 : 64;
    localparam int NB   = NW / 2;
    localparam int WA   = $clog2(NB);             // 体内地址位宽（5 / 6）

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

    // 四个抽头的块内线性下标 idx = iv * L + iu（texfetch.texel_index）。
    logic [11:0] idx00, idx10, idx01, idx11;
    assign idx00 = (12'(tiv0) << s_lvl) + 12'(tiu0);
    assign idx10 = (12'(tiv0) << s_lvl) + 12'(tiu1);
    assign idx01 = (12'(tiv1) << s_lvl) + 12'(tiu0);
    assign idx11 = (12'(tiv1) << s_lvl) + 12'(tiu1);

    // 字号与字内位置。
    logic [6:0] w00, w10, w01, w11;
    logic [5:0] of00, of10, of01, of11;
    assign w00  = 7'(idx00 >> SH);
    assign w10  = 7'(idx10 >> SH);
    assign w01  = 7'(idx01 >> SH);
    assign w11  = 7'(idx11 >> SH);
    assign of00 = 6'(idx00 & 12'(TPW - 1));
    assign of10 = 6'(idx10 & 12'(TPW - 1));
    assign of01 = 6'(idx01 & 12'(TPW - 1));
    assign of11 = 6'(idx11 & 12'(TPW - 1));

    // 体内地址 = 字号 >> 1（去掉奇偶位）。
    logic [WA-1:0] wa00, wa10, wa01, wa11;
    assign wa00 = WA'(w00 >> 1);
    assign wa10 = WA'(w10 >> 1);
    assign wa01 = WA'(w01 >> 1);
    assign wa11 = WA'(w11 >> 1);

    // ------------------------------------------------------------ 每体的两个读口
    // 抽头顺序固定为 a00 = (iv0,iu0)、a10 = (iv0,iu1)、a01 = (iv1,iu0)、a11 = (iv1,iu1)。
    logic [6:0]    tw   [0:3];
    logic [5:0]    toff [0:3];
    logic [WA-1:0] twa  [0:3];
    assign tw[0]   = w00;
    assign tw[1]   = w10;
    assign tw[2]   = w01;
    assign tw[3]   = w11;
    assign toff[0] = of00;
    assign toff[1] = of10;
    assign toff[2] = of01;
    assign toff[3] = of11;
    assign twa[0]  = wa00;
    assign twa[1]  = wa10;
    assign twa[2]  = wa01;
    assign twa[3]  = wa11;

    logic [6:0]    ev_p0w, od_p0w;                // 口 0 的字号（给抽头选口用）
    logic [WA-1:0] ev_p0a, ev_p1a;                // 偶数体的两个读地址
    logic [WA-1:0] od_p0a, od_p1a;                // 奇数体的两个读地址

    always_comb begin
        ev_p0w = 7'd0;
        ev_p0a = '0;
        ev_p1a = '0;
        od_p0w = 7'd0;
        od_p0a = '0;
        od_p1a = '0;
        // 口 0：该体里第一个抽头的字（抽头按 00、10、01、11 的固定顺序）。
        if      (tw[0][0] == 1'b0) begin ev_p0w = tw[0]; ev_p0a = twa[0]; end
        else if (tw[1][0] == 1'b0) begin ev_p0w = tw[1]; ev_p0a = twa[1]; end
        else if (tw[2][0] == 1'b0) begin ev_p0w = tw[2]; ev_p0a = twa[2]; end
        else if (tw[3][0] == 1'b0) begin ev_p0w = tw[3]; ev_p0a = twa[3]; end
        if      (tw[0][0] == 1'b1) begin od_p0w = tw[0]; od_p0a = twa[0]; end
        else if (tw[1][0] == 1'b1) begin od_p0w = tw[1]; od_p0a = twa[1]; end
        else if (tw[2][0] == 1'b1) begin od_p0w = tw[2]; od_p0a = twa[2]; end
        else if (tw[3][0] == 1'b1) begin od_p0w = tw[3]; od_p0a = twa[3]; end
        // 口 1：该体里第一个与口 0 不同的字（没有就空着，地址 0 的数据不用）。
        if      ((tw[0][0] == 1'b0) && (tw[0] != ev_p0w)) ev_p1a = twa[0];
        else if ((tw[1][0] == 1'b0) && (tw[1] != ev_p0w)) ev_p1a = twa[1];
        else if ((tw[2][0] == 1'b0) && (tw[2] != ev_p0w)) ev_p1a = twa[2];
        else if ((tw[3][0] == 1'b0) && (tw[3] != ev_p0w)) ev_p1a = twa[3];
        if      ((tw[0][0] == 1'b1) && (tw[0] != od_p0w)) od_p1a = twa[0];
        else if ((tw[1][0] == 1'b1) && (tw[1] != od_p0w)) od_p1a = twa[1];
        else if ((tw[2][0] == 1'b1) && (tw[2] != od_p0w)) od_p1a = twa[2];
        else if ((tw[3][0] == 1'b1) && (tw[3] != od_p0w)) od_p1a = twa[3];
    end

    // 抽头选口：{体号, 口号}；字号等于该体口 0 的字就用口 0（同字共用一个读口）。
    function automatic logic [1:0] tap_sel(input logic [6:0] w,
                                           input logic [6:0] ev0,
                                           input logic [6:0] od0);
        return {w[0], (w == (w[0] ? od0 : ev0)) ? 1'b0 : 1'b1};
    endfunction

    logic [1:0] tsel [0:3];
    assign tsel[0] = tap_sel(w00, ev_p0w, od_p0w);
    assign tsel[1] = tap_sel(w10, ev_p0w, od_p0w);
    assign tsel[2] = tap_sel(w01, ev_p0w, od_p0w);
    assign tsel[3] = tap_sel(w11, ev_p0w, od_p0w);

    // ------------------------------------------------------------ 存储体
    // 两块：偶数号字、奇数号字。每块 NB x 512 位，一个写口 + 两个同步读口。
    logic [511:0] mem_ev [0:NB-1];
    logic [511:0] mem_od [0:NB-1];

    always_ff @(posedge clk) begin
        if (ld_valid) begin
            if (ld_word[0] == 1'b0) begin
                mem_ev[WA'(ld_word >> 1)] <= ld_data;
            end else begin
                mem_od[WA'(ld_word >> 1)] <= ld_data;
            end
        end
    end

    // ------------------------------------------------------------ 握手与流水控制
    logic pipe_adv;
    logic accept;
    assign pipe_adv = !m_valid || m_ready;
    assign s_ready  = pipe_adv;
    assign accept   = s_valid && s_ready;

    // 第 A 级：读地址、抽头选口、字内位置、权重、user。
    logic [WA-1:0] ev_p0a_a, ev_p1a_a, od_p0a_a, od_p1a_a;
    logic [1:0]    tsel_a [0:3];
    logic [5:0]    toff_a [0:3];
    logic [FW-1:0] fu_a, fv_a;
    logic [UW-1:0] user_a;

    // 第 B 级：512 位读数据、选口、字内位置、权重、user。
    logic [511:0] ev_p0d, ev_p1d, od_p0d, od_p1d;
    logic [1:0]   tsel_b [0:3];
    logic [5:0]   toff_b [0:3];
    logic [FW-1:0] fu_b, fv_b;
    logic [UW-1:0] user_b;

    // 第 C 级：选出的四个纹素、权重、user。
    logic [DW-1:0] tex_c [0:3];
    logic [FW-1:0] fu_c, fv_c;
    logic [UW-1:0] user_c;

    // 第 D 级：u 方向混合结果（top_d / bot_d 的位宽按 KIND 在下面声明）。
    logic [FW-1:0] fv_d;
    logic [UW-1:0] user_d;

    always_ff @(posedge clk) begin
        if (pipe_adv) begin
            ev_p0a_a <= ev_p0a;
            ev_p1a_a <= ev_p1a;
            od_p0a_a <= od_p0a;
            od_p1a_a <= od_p1a;
            tsel_a[0] <= tsel[0];
            tsel_a[1] <= tsel[1];
            tsel_a[2] <= tsel[2];
            tsel_a[3] <= tsel[3];
            toff_a[0] <= toff[0];
            toff_a[1] <= toff[1];
            toff_a[2] <= toff[2];
            toff_a[3] <= toff[3];
            fu_a     <= fu;
            fv_a     <= fv;
            user_a   <= s_user;

            tsel_b[0] <= tsel_a[0];
            tsel_b[1] <= tsel_a[1];
            tsel_b[2] <= tsel_a[2];
            tsel_b[3] <= tsel_a[3];
            toff_b[0] <= toff_a[0];
            toff_b[1] <= toff_a[1];
            toff_b[2] <= toff_a[2];
            toff_b[3] <= toff_a[3];
            fu_b      <= fu_a;
            fv_b      <= fv_a;
            user_b    <= user_a;

            fu_c   <= fu_b;
            fv_c   <= fv_b;
            user_c <= user_b;

            fv_d   <= fv_c;
            user_d <= user_c;
        end
    end

    // 读数据寄存器：与读地址同拍推进（读地址在第 A 级、读数据在这里打一拍），
    // 单独一个 always_ff，便于推断成同步读口。
    always_ff @(posedge clk) begin
        if (pipe_adv) begin
            ev_p0d <= mem_ev[ev_p0a_a];
            ev_p1d <= mem_ev[ev_p1a_a];
            od_p0d <= mem_od[od_p0a_a];
            od_p1d <= mem_od[od_p1a_a];
        end
    end

    // ------------------------------------------------------------ 第 C 级：选纹素
    // 四个读口按 {体号, 口号} 编号：0 = 偶/口0、1 = 偶/口1、2 = 奇/口0、3 = 奇/口1。
    logic [511:0] rw [0:3];
    assign rw[0] = ev_p0d;
    assign rw[1] = ev_p1d;
    assign rw[2] = od_p0d;
    assign rw[3] = od_p1d;

    logic [511:0] wsel  [0:3];
    logic [8:0]   boff  [0:3];
    logic [DW-1:0] tex_n [0:3];

    genvar t;
    generate
        for (t = 0; t < 4; t++) begin : g_tap
            assign wsel[t] = rw[tsel_b[t]];
            assign boff[t] = 9'(toff_b[t]) << TLOG;     // 字内字节位置
            assign tex_n[t] = wsel[t][boff[t] +: DW];   // 64:1（8 位）或 32:1（16 位）
        end
    endgenerate

    always_ff @(posedge clk) begin
        if (pipe_adv) begin
            tex_c[0] <= tex_n[0];
            tex_c[1] <= tex_n[1];
            tex_c[2] <= tex_n[2];
            tex_c[3] <= tex_n[3];
        end
    end

    // ------------------------------------------------------------ valid 流水（5 级）
    logic v_a, v_b, v_c, v_d;

    always_ff @(posedge clk) begin
        if (rst) begin
            v_a     <= 1'b0;
            v_b     <= 1'b0;
            v_c     <= 1'b0;
            v_d     <= 1'b0;
            m_valid <= 1'b0;
        end else if (pipe_adv) begin
            v_a     <= accept;
            v_b     <= v_a;
            v_c     <= v_b;
            v_d     <= v_c;
            m_valid <= v_d;
        end
    end

    // ------------------------------------------------------------ 混合（第 C/D/E 级）
    generate
        if (KIND == 0) begin : g_blend_disp
            // 8 位纹素、Q16 权重。u 方向：top/bot 25 位有符号；v 方向：26 × 16 → 42 位。
            logic [DW-1:0]      a00, a10, a01, a11;
            logic signed [8:0]  du0, du1;
            logic signed [16:0] fu_s;
            logic signed [24:0] p10, p11, top_n, bot_n;
            logic signed [24:0] a00_ext, a01_ext;
            logic signed [16:0] fv_s;
            logic signed [25:0] dv_c;
            logic signed [41:0] prod, top_ext, sum;

            assign a00 = tex_c[0];
            assign a10 = tex_c[1];
            assign a01 = tex_c[2];
            assign a11 = tex_c[3];

            assign a00_ext = $signed({1'b0, a00});
            assign a01_ext = $signed({1'b0, a01});
            assign du0     = $signed({1'b0, a10}) - $signed({1'b0, a00});
            assign du1     = $signed({1'b0, a11}) - $signed({1'b0, a01});
            assign fu_s    = $signed({1'b0, fu_c});        // 16 位权重补 1 位符号位

            // top = a00*Q16 + (a10 - a00)*fu
            assign p10   = du0 * fu_s;                     // 9 × 16 → 25 位
            assign p11   = du1 * fu_s;
            assign top_n = (a00_ext <<< 16) + p10;
            assign bot_n = (a01_ext <<< 16) + p11;

            logic signed [24:0] top_d, bot_d;              // 第 D 级
            always_ff @(posedge clk) begin
                if (pipe_adv) begin
                    top_d <= top_n;
                    bot_d <= bot_n;
                end
            end

            // sum = top*Q16 + (bot - top)*fv；和恒非负，算术右移与金模型相同。
            assign fv_s    = $signed({1'b0, fv_d});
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

            assign a00 = tex_c[0];
            assign a10 = tex_c[1];
            assign a01 = tex_c[2];
            assign a11 = tex_c[3];

            assign a00_ext = $signed({1'b0, a00});
            assign a01_ext = $signed({1'b0, a01});
            assign du0     = $signed({1'b0, a10}) - $signed({1'b0, a00});
            assign du1     = $signed({1'b0, a11}) - $signed({1'b0, a01});
            assign fu_s    = $signed({1'b0, fu_c});

            assign p10   = du0 * fu_s;                     // 9 × 8 → 17 位
            assign p11   = du1 * fu_s;
            assign top_n = (a00_ext <<< 8) + p10;
            assign bot_n = (a01_ext <<< 8) + p11;

            logic signed [16:0] top_d, bot_d;              // 第 D 级
            always_ff @(posedge clk) begin
                if (pipe_adv) begin
                    top_d <= top_n;
                    bot_d <= bot_n;
                end
            end

            assign fv_s    = $signed({1'b0, fv_d});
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

            assign a00 = tex_c[0];
            assign a10 = tex_c[1];
            assign a01 = tex_c[2];
            assign a11 = tex_c[3];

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
                assign fu_s    = $signed({1'b0, fu_c});

                assign p10    = du0 * fu_s;                 // 6/7 × 8 → 14/15 位
                assign p11    = du1 * fu_s;
                assign top_n[ch] = (a00_ext <<< 8) + p10;
                assign bot_n[ch] = (a01_ext <<< 8) + p11;

                // 第 D 级（与上面的 u 混合同拍推送）
                assign fv_s   = $signed({1'b0, fv_d});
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

    // m_user 与 m_data 同拍（第 E 级）。
    always_ff @(posedge clk) begin
        if (pipe_adv) begin
            m_user <= user_d;
        end
    end

endmodule
`default_nettype wire
