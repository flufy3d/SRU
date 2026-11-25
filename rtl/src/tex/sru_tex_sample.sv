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
// 四、流水（16 级，II = 1；每级寄存器之间最多一层宽运算）
//
//   R0  输入寄存器：等级、坐标、user（与上游隔开，上游的移位 / 加法不进来）。
//   R1  p = t * 63（KIND 0，(t << 6) - t 一次减法）或 t8 << 6（KIND 1/2，连线）。
//   R2  i0 = p >> 16（或 >> 8）、i1 = min(i0 + 1, 63)、权重 f = p 的低位。
//   R3  块内下标 i >> (6 - lvl)：一次桶形移位。
//   R4  v 方向再左移 lvl：一次桶形移位。
//   R5  idx = (iv << lvl) + iu：一次加法（字号、字内位置只是连线切片）。
//   R6  两个体的四个读地址与每个抽头的读口：只比较 7 位字号、窄二选一。
//   R7  存储器同步读，读数据进寄存器。
//   R8  按字内位置从每个读口的 512 位里选出纹素字节（512:1，每抽头每口一份）。
//   R9  按抽头选口（4:1）得到四个纹素。
//   R10 u 方向的差 (b - a) 与 a*Q 的底数，三个通道并行。
//   R11 u 方向乘 fu（乘法器输入、输出都是寄存器）。
//   R12 u 方向加 a*Q：top / bot 进寄存器。
//   R13 v 方向的差 (bot - top)。
//   R14 v 方向乘 fv。
//   R15 v 方向加 top*Q、算术右移，m_data / m_user / m_valid 进输出寄存器。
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

    // ------------------------------------------------------------ 握手与流水控制
    logic pipe_adv;
    logic accept;
    assign pipe_adv = !m_valid || m_ready;
    assign s_ready  = pipe_adv;
    assign accept   = s_valid && s_ready;

    // ------------------------------------------------------------ 各级寄存器
    // R0
    logic [2:0]    lvl0;
    logic [15:0]   u0, v0;
    logic [UW-1:0] user0;
    // R1
    logic [21:0]   pu1, pv1;
    logic [2:0]    lvl1;
    // R2
    logic [5:0]    iu0_2, iu1_2, iv0_2, iv1_2;
    logic [FW-1:0] fu2, fv2;
    logic [2:0]    sh2;
    logic [2:0]    lvl2;
    // R3
    logic [5:0]    tiu0_3, tiu1_3, tiv0_3, tiv1_3;
    logic [FW-1:0] fu3, fv3;
    logic [2:0]    lvl3;
    // R4
    logic [11:0]   tv0l_4, tv1l_4;
    logic [5:0]    tiu0_4, tiu1_4;
    logic [FW-1:0] fu4, fv4;
    // R5
    logic [6:0]    w5  [0:3];
    logic [5:0]    of5 [0:3];
    logic [FW-1:0] fu5, fv5;
    // R6
    logic [WA-1:0] ev_p0a6, ev_p1a6, od_p0a6, od_p1a6;
    logic [1:0]    tsel6 [0:3];
    logic [5:0]    toff6 [0:3];
    logic [FW-1:0] fu6, fv6;
    // R7
    logic [511:0]  ev_p0d, ev_p1d, od_p0d, od_p1d;
    logic [1:0]    tsel7 [0:3];
    logic [5:0]    toff7 [0:3];
    logic [FW-1:0] fu7, fv7;
    // R8
    logic [DW-1:0] byte8 [0:3][0:3];
    logic [1:0]    tsel8 [0:3];
    logic [FW-1:0] fu8, fv8;
    // R9
    logic [DW-1:0] tex9 [0:3];
    logic [FW-1:0] fu9, fv9;
    // user 延迟线（每级一份）
    logic [UW-1:0] user1, user2, user3, user4, user5, user6, user7, user8, user9;
    // 混合各级的公共寄存器（三个 KIND 分支共用）
    logic [FW-1:0] fu10, fv10, fv11, fv12, fv13;
    logic [UW-1:0] user10, user11, user12, user13, user14;

    // ------------------------------------------------------------ 存储器
    // 两块：偶数号字、奇数号字。每块 NB x 512 位，一个写口 + 两个同步读口。
    // 浅而宽（NB 项 × 512 位）：放 MLAB。4 路核心布局时 M20K 用到 100%（2026-11-25），这类存储器每个占 13 块 M20K 却只有 3 万位。
    (* ramstyle = "MLAB" *) logic [511:0] mem_ev [0:NB-1];
    (* ramstyle = "MLAB" *) logic [511:0] mem_od [0:NB-1];

    always_ff @(posedge clk) begin
        if (ld_valid) begin
            if (ld_word[0] == 1'b0) begin
                mem_ev[WA'(ld_word >> 1)] <= ld_data;
            end else begin
                mem_od[WA'(ld_word >> 1)] <= ld_data;
            end
        end
    end

    // 四个读口按 {体号, 口号} 编号：0 = 偶/口0、1 = 偶/口1、2 = 奇/口0、3 = 奇/口1。
    logic [511:0] rw_n [0:3];
    assign rw_n[0] = ev_p0d;
    assign rw_n[1] = ev_p1d;
    assign rw_n[2] = od_p0d;
    assign rw_n[3] = od_p1d;

    // ------------------------------------------------------------ R1..R4 的地址
    // R1：p = t * 63（KIND 0）或 t8 << 6（KIND 1/2）
    logic [21:0] pu_n, pv_n;

    generate
        if (KIND == 0) begin : g_p_disp
            assign pu_n = (22'(u0) << 6) - 22'(u0);         // t * 63 = (t << 6) - t
            assign pv_n = (22'(v0) << 6) - 22'(v0);
        end else begin : g_p_frag
            logic [7:0] u8, v8;
            assign u8 = (KIND == 2) ? u0[7:0] : u0[15:8];
            assign v8 = (KIND == 2) ? v0[7:0] : v0[15:8];
            assign pu_n = {8'd0, u8} << 6;                  // t8 * 64
            assign pv_n = {8'd0, v8} << 6;
        end
    endgenerate

    // R2：i0 / i1 / 权重
    logic [5:0]    iu0_n, iu1_n, iv0_n, iv1_n;
    logic [FW-1:0] fu_n, fv_n;

    generate
        if (KIND == 0) begin : g_i_disp
            assign iu0_n = 6'(pu1 >> 16);                   // 0..62
            assign iv0_n = 6'(pv1 >> 16);
            assign fu_n  = pu1[15:0];                       // Q16 权重
            assign fv_n  = pv1[15:0];
        end else begin : g_i_frag
            assign iu0_n = 6'(pu1 >> 8);                    // 0..63
            assign iv0_n = 6'(pv1 >> 8);
            assign fu_n  = pu1[7:0];                        // Q8 权重
            assign fv_n  = pv1[7:0];
        end
    endgenerate
    assign iu1_n = (iu0_n == 6'd63) ? 6'd63 : (iu0_n + 6'd1);
    assign iv1_n = (iv0_n == 6'd63) ? 6'd63 : (iv0_n + 6'd1);

    // R5 的组合部分：idx = (iv << lvl) + iu
    logic [11:0] idx_n [0:3];
    assign idx_n[0] = tv0l_4 + 12'(tiu0_4);
    assign idx_n[1] = tv0l_4 + 12'(tiu1_4);
    assign idx_n[2] = tv1l_4 + 12'(tiu0_4);
    assign idx_n[3] = tv1l_4 + 12'(tiu1_4);

    // ------------------------------------------------------------ R6：两个体的读口
    // 抽头顺序固定为 a00 = (iv0,iu0)、a10 = (iv0,iu1)、a01 = (iv1,iu0)、a11 = (iv1,iu1)。
    logic [6:0]    tw   [0:3];
    logic [WA-1:0] twa  [0:3];
    assign tw[0] = w5[0];
    assign tw[1] = w5[1];
    assign tw[2] = w5[2];
    assign tw[3] = w5[3];
    for (genvar gt = 0; gt < 4; gt++) begin : g_twa
        assign twa[gt] = WA'(w5[gt] >> 1);
    end

    logic [6:0]    ev_p0w_n, od_p0w_n;
    logic [WA-1:0] ev_p0a_n, ev_p1a_n, od_p0a_n, od_p1a_n;

    always_comb begin
        ev_p0w_n = 7'd0;
        ev_p0a_n = '0;
        ev_p1a_n = '0;
        od_p0w_n = 7'd0;
        od_p0a_n = '0;
        od_p1a_n = '0;
        // 口 0：该体里第一个抽头的字（抽头按 00、10、01、11 的固定顺序）。
        if      (tw[0][0] == 1'b0) begin ev_p0w_n = tw[0]; ev_p0a_n = twa[0]; end
        else if (tw[1][0] == 1'b0) begin ev_p0w_n = tw[1]; ev_p0a_n = twa[1]; end
        else if (tw[2][0] == 1'b0) begin ev_p0w_n = tw[2]; ev_p0a_n = twa[2]; end
        else if (tw[3][0] == 1'b0) begin ev_p0w_n = tw[3]; ev_p0a_n = twa[3]; end
        if      (tw[0][0] == 1'b1) begin od_p0w_n = tw[0]; od_p0a_n = twa[0]; end
        else if (tw[1][0] == 1'b1) begin od_p0w_n = tw[1]; od_p0a_n = twa[1]; end
        else if (tw[2][0] == 1'b1) begin od_p0w_n = tw[2]; od_p0a_n = twa[2]; end
        else if (tw[3][0] == 1'b1) begin od_p0w_n = tw[3]; od_p0a_n = twa[3]; end
        // 口 1：该体里第一个与口 0 不同的字（没有就空着，地址 0 的数据不用）。
        if      ((tw[0][0] == 1'b0) && (tw[0] != ev_p0w_n)) ev_p1a_n = twa[0];
        else if ((tw[1][0] == 1'b0) && (tw[1] != ev_p0w_n)) ev_p1a_n = twa[1];
        else if ((tw[2][0] == 1'b0) && (tw[2] != ev_p0w_n)) ev_p1a_n = twa[2];
        else if ((tw[3][0] == 1'b0) && (tw[3] != ev_p0w_n)) ev_p1a_n = twa[3];
        if      ((tw[0][0] == 1'b1) && (tw[0] != od_p0w_n)) od_p1a_n = twa[0];
        else if ((tw[1][0] == 1'b1) && (tw[1] != od_p0w_n)) od_p1a_n = twa[1];
        else if ((tw[2][0] == 1'b1) && (tw[2] != od_p0w_n)) od_p1a_n = twa[2];
        else if ((tw[3][0] == 1'b1) && (tw[3] != od_p0w_n)) od_p1a_n = twa[3];
    end

    // 抽头选口：{体号, 口号}；字号等于该体口 0 的字就用口 0（同字共用一个读口）。
    function automatic logic [1:0] tap_sel(input logic [6:0] w,
                                           input logic [6:0] ev0,
                                           input logic [6:0] od0);
        return {w[0], (w == (w[0] ? od0 : ev0)) ? 1'b0 : 1'b1};
    endfunction

    logic [1:0] tsel_n [0:3];
    assign tsel_n[0] = tap_sel(tw[0], ev_p0w_n, od_p0w_n);
    assign tsel_n[1] = tap_sel(tw[1], ev_p0w_n, od_p0w_n);
    assign tsel_n[2] = tap_sel(tw[2], ev_p0w_n, od_p0w_n);
    assign tsel_n[3] = tap_sel(tw[3], ev_p0w_n, od_p0w_n);

    // ------------------------------------------------------------ R0..R9 寄存器
    always_ff @(posedge clk) begin
        if (pipe_adv) begin
            // R0
            lvl0  <= s_lvl;
            u0    <= s_u;
            v0    <= s_v;
            user0 <= s_user;
            // R1
            pu1   <= pu_n;
            pv1   <= pv_n;
            lvl1  <= lvl0;
            user1 <= user0;
            // R2
            iu0_2 <= iu0_n;
            iu1_2 <= iu1_n;
            iv0_2 <= iv0_n;
            iv1_2 <= iv1_n;
            fu2   <= fu_n;
            fv2   <= fv_n;
            sh2   <= 3'd6 - lvl1;
            lvl2  <= lvl1;
            user2 <= user1;
            // R3
            tiu0_3 <= iu0_2 >> sh2;
            tiu1_3 <= iu1_2 >> sh2;
            tiv0_3 <= iv0_2 >> sh2;
            tiv1_3 <= iv1_2 >> sh2;
            fu3    <= fu2;
            fv3    <= fv2;
            lvl3   <= lvl2;
            user3  <= user2;
            // R4
            tv0l_4 <= 12'(tiv0_3) << lvl3;
            tv1l_4 <= 12'(tiv1_3) << lvl3;
            tiu0_4 <= tiu0_3;
            tiu1_4 <= tiu1_3;
            fu4    <= fu3;
            fv4    <= fv3;
            user4  <= user3;
            // R5
            for (int t = 0; t < 4; t++) begin
                w5[t]  <= 7'(idx_n[t] >> SH);
                of5[t] <= 6'(idx_n[t] & 12'(TPW - 1));
            end
            fu5   <= fu4;
            fv5   <= fv4;
            user5 <= user4;
            // R6
            ev_p0a6 <= ev_p0a_n;
            ev_p1a6 <= ev_p1a_n;
            od_p0a6 <= od_p0a_n;
            od_p1a6 <= od_p1a_n;
            for (int t = 0; t < 4; t++) begin
                tsel6[t] <= tsel_n[t];
                toff6[t] <= of5[t];
            end
            fu6   <= fu5;
            fv6   <= fv5;
            user6 <= user5;
            // R7：同步读，读地址是 R6 的寄存器
            ev_p0d <= mem_ev[ev_p0a6];
            ev_p1d <= mem_ev[ev_p1a6];
            od_p0d <= mem_od[od_p0a6];
            od_p1d <= mem_od[od_p1a6];
            for (int t = 0; t < 4; t++) begin
                tsel7[t] <= tsel6[t];
                toff7[t] <= toff6[t];
            end
            fu7   <= fu6;
            fv7   <= fv6;
            user7 <= user6;
            // R8：按字内位置选纹素字节（每个读口一份）
            for (int t = 0; t < 4; t++) begin
                for (int p = 0; p < 4; p++)
                    byte8[t][p] <= rw_n[p][(9'(toff7[t]) << TLOG) +: DW];
                tsel8[t] <= tsel7[t];
            end
            fu8   <= fu7;
            fv8   <= fv7;
            user8 <= user7;
            // R9：按抽头选口
            for (int t = 0; t < 4; t++) tex9[t] <= byte8[t][tsel8[t]];
            fu9   <= fu8;
            fv9   <= fv8;
            user9 <= user8;
        end
    end

    // ------------------------------------------------------------ 混合（R10..R15）
    generate
        if (KIND == 0) begin : g_blend_disp
            // 8 位纹素、Q16 权重。u 方向 top/bot 25 位有符号；v 方向 26 × 16 → 42 位。
            logic signed [8:0]  du0_10, du1_10;
            logic signed [24:0] a00e_10, a01e_10, a00e_11, a01e_11;
            logic signed [16:0] fu10s;
            logic signed [24:0] p10_11, p11_11, top12, bot12, top13, top14;
            logic signed [16:0] fv13s;
            logic signed [25:0] dv13, dv13_n;
            logic signed [41:0] prod14, top15e, sum15;

            assign fu10s  = $signed({1'b0, fu10});
            assign fv13s  = $signed({1'b0, fv13});
            assign dv13_n = bot12 - top12;
            assign top15e = top14;
            assign sum15  = (top15e <<< 16) + prod14;

            always_ff @(posedge clk) begin
                if (pipe_adv) begin
                    // R10
                    du0_10  <= $signed({1'b0, tex9[1]}) - $signed({1'b0, tex9[0]});
                    du1_10  <= $signed({1'b0, tex9[3]}) - $signed({1'b0, tex9[2]});
                    a00e_10 <= $signed({1'b0, tex9[0]});
                    a01e_10 <= $signed({1'b0, tex9[2]});
                    fu10    <= fu9;
                    fv10    <= fv9;
                    user10  <= user9;
                    // R11
                    p10_11  <= du0_10 * fu10s;
                    p11_11  <= du1_10 * fu10s;
                    a00e_11 <= a00e_10;
                    a01e_11 <= a01e_10;
                    fv11    <= fv10;
                    user11  <= user10;
                    // R12
                    top12 <= (a00e_11 <<< 16) + p10_11;
                    bot12 <= (a01e_11 <<< 16) + p11_11;
                    fv12  <= fv11;
                    user12 <= user11;
                    // R13
                    dv13  <= dv13_n;
                    top13 <= top12;
                    fv13  <= fv12;
                    user13 <= user12;
                    // R14
                    prod14 <= dv13 * fv13s;
                    top14  <= top13;
                    user14 <= user13;
                    // R15
                    m_data <= DW'(sum15 >>> 32);
                    m_user <= user14;
                end
            end
        end else if (KIND == 1) begin : g_blend_alpha
            // 8 位纹素、Q8 权重。top/bot 17 位；v 方向 18 × 8 → 26 位。
            logic signed [8:0]  du0_10, du1_10;
            logic signed [16:0] a00e_10, a01e_10, a00e_11, a01e_11;
            logic signed [8:0]  fu10s;
            logic signed [16:0] p10_11, p11_11, top12, bot12, top13, top14;
            logic signed [8:0]  fv13s;
            logic signed [17:0] dv13, dv13_n;
            logic signed [25:0] prod14, top15e, sum15;

            assign fu10s  = $signed({1'b0, fu10});
            assign fv13s  = $signed({1'b0, fv13});
            assign dv13_n = bot12 - top12;
            assign top15e = top14;
            assign sum15  = (top15e <<< 8) + prod14;

            always_ff @(posedge clk) begin
                if (pipe_adv) begin
                    du0_10  <= $signed({1'b0, tex9[1]}) - $signed({1'b0, tex9[0]});
                    du1_10  <= $signed({1'b0, tex9[3]}) - $signed({1'b0, tex9[2]});
                    a00e_10 <= $signed({1'b0, tex9[0]});
                    a01e_10 <= $signed({1'b0, tex9[2]});
                    fu10    <= fu9;
                    fv10    <= fv9;
                    user10  <= user9;
                    p10_11  <= du0_10 * fu10s;
                    p11_11  <= du1_10 * fu10s;
                    a00e_11 <= a00e_10;
                    a01e_11 <= a01e_10;
                    fv11    <= fv10;
                    user11  <= user10;
                    top12 <= (a00e_11 <<< 8) + p10_11;
                    bot12 <= (a01e_11 <<< 8) + p11_11;
                    fv12  <= fv11;
                    user12 <= user11;
                    dv13  <= dv13_n;
                    top13 <= top12;
                    fv13  <= fv12;
                    user13 <= user12;
                    prod14 <= dv13 * fv13s;
                    top14  <= top13;
                    user14 <= user13;
                    m_data <= DW'(sum15 >>> 16);
                    m_user <= user14;
                end
            end
        end else begin : g_blend_color
            // RGB565、Q8 权重。按通道插值（避免打包整数的进位串色）。
            // r：位 15:11（5 位）；g：位 10:5（6 位）；b：位 4:0（5 位）。
            logic [5:0]  cw [0:2][0:3];                 // 各通道的纹素，宽 6 位（g 用满）
            logic signed [8:0]  du0_10 [0:2];
            logic signed [8:0]  du1_10 [0:2];
            logic signed [14:0] a00e_10 [0:2];
            logic signed [14:0] a01e_10 [0:2];
            logic signed [14:0] a00e_11 [0:2];
            logic signed [14:0] a01e_11 [0:2];
            logic signed [14:0] p10_11 [0:2];
            logic signed [14:0] p11_11 [0:2];
            logic signed [14:0] top12 [0:2];
            logic signed [14:0] bot12 [0:2];
            logic signed [14:0] top13 [0:2];
            logic signed [14:0] top14 [0:2];
            logic signed [15:0] dv13   [0:2];
            logic signed [15:0] dv13_n [0:2];
            logic signed [23:0] prod14 [0:2];
            logic signed [8:0]  fu10s, fv13s;
            logic signed [23:0] top15e [0:2];
            logic signed [23:0] sum15  [0:2];

            assign fu10s = $signed({1'b0, fu10});
            assign fv13s = $signed({1'b0, fv13});

            for (genvar ch = 0; ch < 3; ch++) begin : g_ch
                localparam int CSH = (ch == 0) ? 11 : (ch == 1) ? 5 : 0;
                localparam int CWD = (ch == 1) ? 6 : 5;

                assign cw[ch][0] = CWD'(tex9[0] >> CSH);
                assign cw[ch][1] = CWD'(tex9[1] >> CSH);
                assign cw[ch][2] = CWD'(tex9[2] >> CSH);
                assign cw[ch][3] = CWD'(tex9[3] >> CSH);

                assign top15e[ch]  = top14[ch];
                assign sum15[ch]   = (top15e[ch] <<< 8) + prod14[ch];
                assign dv13_n[ch]  = bot12[ch] - top12[ch];
            end

            always_ff @(posedge clk) begin
                if (pipe_adv) begin
                    fu10   <= fu9;
                    fv10   <= fv9;
                    user10 <= user9;
                    for (int ch = 0; ch < 3; ch++) begin
                        // R10
                        du0_10[ch]  <= $signed({1'b0, cw[ch][1]})
                                     - $signed({1'b0, cw[ch][0]});
                        du1_10[ch]  <= $signed({1'b0, cw[ch][3]})
                                     - $signed({1'b0, cw[ch][2]});
                        a00e_10[ch] <= $signed({1'b0, cw[ch][0]});
                        a01e_10[ch] <= $signed({1'b0, cw[ch][2]});
                        // R11
                        p10_11[ch]  <= du0_10[ch] * fu10s;
                        p11_11[ch]  <= du1_10[ch] * fu10s;
                        a00e_11[ch] <= a00e_10[ch];
                        a01e_11[ch] <= a01e_10[ch];
                        // R12
                        top12[ch]   <= (a00e_11[ch] <<< 8) + p10_11[ch];
                        bot12[ch]   <= (a01e_11[ch] <<< 8) + p11_11[ch];
                        // R13
                        dv13[ch]    <= dv13_n[ch];
                        top13[ch]   <= top12[ch];
                        // R14
                        prod14[ch]  <= dv13[ch] * fv13s;
                        top14[ch]   <= top13[ch];
                    end
                    fv11   <= fv10;
                    user11 <= user10;
                    fv12   <= fv11;
                    user12 <= user11;
                    fv13   <= fv12;
                    user13 <= user12;
                    user14 <= user13;
                    // R15
                    m_data <= {5'(sum15[0] >>> 16), 6'(sum15[1] >>> 16),
                               5'(sum15[2] >>> 16)};
                    m_user <= user14;
                end
            end
        end
    endgenerate

    // ------------------------------------------------------------ valid 流水（16 级）
    logic vld0, vld1, vld2, vld3, vld4, vld5, vld6, vld7, vld8, vld9,
          vld10, vld11, vld12, vld13, vld14;

    always_ff @(posedge clk) begin
        if (rst) begin
            vld0    <= 1'b0;
            vld1    <= 1'b0;
            vld2    <= 1'b0;
            vld3    <= 1'b0;
            vld4    <= 1'b0;
            vld5    <= 1'b0;
            vld6    <= 1'b0;
            vld7    <= 1'b0;
            vld8    <= 1'b0;
            vld9    <= 1'b0;
            vld10   <= 1'b0;
            vld11   <= 1'b0;
            vld12   <= 1'b0;
            vld13   <= 1'b0;
            vld14   <= 1'b0;
            m_valid <= 1'b0;
        end else if (pipe_adv) begin
            vld0    <= accept;
            vld1    <= vld0;
            vld2    <= vld1;
            vld3    <= vld2;
            vld4    <= vld3;
            vld5    <= vld4;
            vld6    <= vld5;
            vld7    <= vld6;
            vld8    <= vld7;
            vld9    <= vld8;
            vld10   <= vld9;
            vld11   <= vld10;
            vld12   <= vld11;
            vld13   <= vld12;
            vld14   <= vld13;
            m_valid <= vld14;
        end
    end

endmodule
`default_nettype wire
