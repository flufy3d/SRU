`default_nettype none
// 自适应拆分控制器：一个根面片（16 个 Bézier 控制点 + 片号）进去，这个面片最终被接受的
// 全部子片一条一条出来。逐位对齐金模型 `sru.core.fill.prepare` 的拆分循环（默认路径：
// force_ks = None、max_k = None、chord_q4 = 0、cull_backface = False、order = None）。
//
// 金模型按层整批计算，本模块用一个有界的栈深度优先一个一个处理。两边接受的子片逐位相同，
// 先后顺序也相同（金模型算完后按拆分路径排成本模块的出栈顺序，对拍按顺序比较）：
// 只拆一个方向时先低半后高半；两个方向都拆时是 (L,v0) (R,v1) (R,v0) (L,v1)。
// **这个顺序是契约**：缝合与位移后公共边的「先到的一侧」都依赖它，改压栈顺序要同步改金模型。
//
// 每个工作项的判定（工作项 = 控制点 pc[4][4][3] + su, sv, iu, iv；根片 su = sv = iu = iv = 0）：
//   (visible, crossing, ku_need, kv_need) = sru_k_select(pc)
//   !visible || crossing -> 丢弃
//   ku_sub = clamp(ku_need, 1, KC)，kv_sub = clamp(kv_need, 1, KC)          KC = 4
//   origin[c] = (min_16 pc[.][.][c] + max_16 pc[.][.][c]) >>> 1            （算术右移）
//   bw_exceed = max_48 |pc - origin| >= bw_thresh(ku_sub, kv_sub)          （位宽阈值表）
//   ku_gt = ku_need > KC，kv_gt = kv_need > KC，su_ok = su < SMD，sv_ok = sv < SMD   SMD = 8
//   su_d = ku_gt && su_ok，sv_d = kv_gt && sv_ok
//   extra_bw = bw_exceed && !(ku_gt || kv_gt)
//   su_bw = (extra_bw && su_ok) || (bw_exceed && sv_d && !su_d && su_ok)
//   sv_bw = (extra_bw && !su_ok && sv_ok) || (bw_exceed && su_d && !sv_d && sv_ok)
//   split_u = su_d || su_bw，split_v = sv_d || sv_bw
//   都不拆 -> 接受（输出 ku_sub/kv_sub/origin/rel）；否则按 split_u / split_v 拆。
// 拆分一律走 `sru_bezier_split`（de Casteljau，t = 1/2），两个方向都拆时先 u、再对 L、R
// 各拆 v，与 `patch.split_bezier_ctrl` 的取法一致。
//
// 结构（一次一个工作项的状态机）。每一处「宽运算」单独占一拍，寄存器之间最多一层加法 /
// 比较；判定结果先寄存一拍，下一拍才用它装 48 位的输出寄存器：
//   ST_IDLE   等上游根面片，收下后 busy 置位
//   ST_FEED   把当前工作项的控制点送进 sru_k_select（它占 16 拍），等最后一点握手
//   ST_KWAIT  等 sru_k_select 的结果；同时把 clamp 后的 ku / kv 与「位宽超限」寄存下来
//             （位宽阈值是查表 + 一层 50 位比较，这一拍做完）
//   ST_EVAL   判定：只剩几层与 / 或，把 dec_accept / dec_su / dec_sv 三个判定位寄存下来
//   ST_LOAD   用上一拍寄存的判定装输出寄存器（m_rel 的 48 位减法在这一拍，使能已寄存）
//             或按判定进拆分 / 丢弃；栈的预读也在这里（丢弃分支）与 ST_OUT 发起
//   ST_OUT    等下游 ready
//   ST_NEXT   栈空就结束这个根面片（busy 清零），否则弹栈：上一拍已经预读过栈顶，
//             这一拍直接把读出的工作项装进当前项并回 ST_FEED
//   ST_SPL_A/AW   第 1 次拆分（都拆时沿 u，只拆一个方向时沿那个方向）
//   ST_SPL_B/BW   都拆时沿 v 拆 L
//   ST_SPL_C/CW   都拆时沿 v 拆 R（顺手押 R0）
//   ST_PUSH_R1    押 R1
// 一个工作项的拍数：FEED 16 + 投影与选幂次流水线 20 + EVAL/LOAD 2 + 分支
// （接受 ~3、丢弃 ~2、拆分 ~13）。实测数字见 docs/rtl.md。
//
// origin / max|pc-origin| 用 12 级寄存器算，每级之间只有一层 48–50 位比较或加法：
//   P1  每分量 16 个控制点两两取 min / max           -> mn2_r / mx2_r
//   P2  4 个一组再取一次                             -> mn4_r / mx4_r
//   P3  2 个一组                                     -> mn8_r / mx8_r
//   P4  合到 1 个                                     -> mn_r / mx_r
//   P5  origin = (min + max) >>> 1                   -> org_r
//   P6  48 个 |pc - origin|                          -> abs_r
//   P7  48 -> 24                                     -> am24_r
//   P8  24 -> 12                                     -> am12_r
//   P9  12 -> 6                                      -> am6_r
//   P10  6 -> 3                                      -> am3_r
//   P11  3 -> 2                                      -> am2_r
//   P12  2 -> 1                                      -> max_abs_r
// cur_ctrl 变化到 ST_EVAL 至少隔 16（ST_FEED）拍以上，12 级在 ST_EVAL 之前早就稳定，
// 所以多出来的级数不改变任何一拍的行为。本模块自己没有乘法器，也没有除法器（只有 >> 1
// 和 bw_thresh 的查表）。
//
// 栈：STACK_DEPTH 项，每项 = 控制点（48*CW 位）+ {su, sv, iu, iv}（24 位）。
// 深度优先时每拆一次最多把 3 个兄弟留在栈里、自己带着 1 个继续往下；拆分最多 16 层
// （u、v 各 8 层，每次至少加深一个方向），所以栈里最多 3*16 = 48 项，加上手上正在处理的
// 那一项共 49 < STACK_DEPTH = 64。压栈时栈已满说明设计有错：置 err_overflow（粘滞到复位）。
//
// 栈存储按 Intel 的简单双口推断模板写：一个写口、同步读。写口的数据与使能都是寄存器
// （push_fire / push_word_r，比 push_req / push_word_w 晚一拍），所以「判定 -> 写口」
// 这一段只有一层寄存器的连线。预读在 ST_OUT / 丢弃前的 ST_LOAD 这一拍发起（地址 sp-1），
// 下一拍 ST_NEXT 直接用，不再单独占一拍。读改写的前递不需要（读只发生在不写的拍上）。
//
// 握手：s_ready 只在 ST_IDLE（栈空、没有工作项在途）为高，所以同一个根面片的子片一定在
// 收下一个根面片之前处理完。m_valid 是寄存器，不组合依赖 m_ready；valid 拉高后保持到
// 握手、数据不变。sru_k_select 与 sru_bezier_split 的 m_ready 恒为 1，它们的内部流水线
// 因此不会反压。同步高有效复位；没有上电初值；数据寄存器不复位。

`include "sru_bw_thresh.svh"

module sru_patch_split #(parameter int CW = 48, parameter int STACK_DEPTH = 64) (
    input  wire logic               clk,
    input  wire logic               rst,
    // 倒数查找表写口，直通给 sru_k_select
    input  wire logic               lut_we,
    input  wire logic [7:0]         lut_addr,
    input  wire logic [9:0]         lut_wdata,
    // 准静态参数，直通给 sru_k_select
    input  wire logic [15:0]        cam_focal,
    input  wire logic [31:0]        cam_near16,
    input  wire logic [11:0]        cam_width,
    input  wire logic [11:0]        cam_height,
    input  wire logic [7:0]         cfg_g_q4,
    // 上游：每个根面片一条
    input  wire logic               s_valid,
    output logic                    s_ready,
    input  wire logic [13:0]        s_pid,
    input  wire logic [48*CW-1:0]   s_ctrl,        // P[a][b][c] 在 [((a*4 + b)*3 + c)*CW +: CW]
    // 下游：每个被接受的子片一条
    output logic                    m_valid,
    input  wire logic               m_ready,
    output logic [13:0]             m_pid,
    output logic [3:0]              m_su,          // 0..8
    output logic [3:0]              m_sv,
    output logic [7:0]              m_iu,          // 0..255
    output logic [7:0]              m_iv,
    output logic [2:0]              m_ku,          // 1..4
    output logic [2:0]              m_kv,
    output logic [3*CW-1:0]         m_origin,      // [c*CW +: CW]，c = 0/1/2 是 x/y/z
    output logic [48*CW-1:0]        m_rel,         // 排法同 s_ctrl（pc - origin，CW 位有符号）
    // 状态
    output logic                    busy,          // 有根面片正在处理（栈非空或有工作项在途）
    output logic                    err_overflow   // 栈溢出，粘滞到复位（设计正确时永远为 0）
);

    localparam int KC  = 4;        // 每方向切分幂次上限（golden.K_CAP）
    localparam int SMD = 8;        // 每方向拆分深度上限（golden.SPLIT_MAX_DEPTH）

    localparam int CTRL_W  = 48 * CW;
    localparam int META_W  = 24;                    // {su[3:0], sv[3:0], iu[7:0], iv[7:0]}
    localparam int WORD_W  = CTRL_W + META_W;
    localparam int SPW     = $clog2(STACK_DEPTH + 1);
    localparam int SUM_W   = CW + 2;                // min/max/origin/abs 的中间位宽（有符号）

    // ---------------------------------------------------------------- 当前工作项
    // 声明放在控制点解包之前（解包用 cur_ctrl）。
    logic [CTRL_W-1:0] cur_ctrl;      // 当前工作项的控制点（手里那一片）
    logic [META_W-1:0] cur_meta;      // {su, sv, iu, iv}
    logic [CTRL_W-1:0] hold_ctrl;     // 都拆时暂存 R，之后暂存 R1
    logic [META_W-1:0] hold_meta;     // R1 的 {su, sv, iu, iv}
    logic [13:0]       pid_r;         // 根面片号，处理一个根面片期间不变

    // ---------------------------------------------------------------- 控制点解包
    // P[a][b][c] 在 [((a*4 + b)*3 + c)*CW +: CW]。
    logic signed [CW-1:0] cur_pc [4][4][3];

    genvar ga, gb, gc;
    generate
        for (ga = 0; ga < 4; ga++) begin : g_pa
            for (gb = 0; gb < 4; gb++) begin : g_pb
                for (gc = 0; gc < 3; gc++) begin : g_pc
                    assign cur_pc[ga][gb][gc] = cur_ctrl[((ga*4 + gb)*3 + gc)*CW +: CW];
                end
            end
        end
    endgenerate

    // ---------------------------------------------------------------- 状态机状态
    localparam logic [3:0]
        ST_IDLE    = 4'd0,
        ST_FEED    = 4'd1,
        ST_KWAIT   = 4'd2,
        ST_EVAL    = 4'd3,
        ST_LOAD    = 4'd4,
        ST_OUT     = 4'd5,
        ST_NEXT    = 4'd6,
        ST_SPL_A   = 4'd7,
        ST_SPL_AW  = 4'd8,
        ST_SPL_B   = 4'd9,
        ST_SPL_BW  = 4'd10,
        ST_SPL_C   = 4'd11,
        ST_SPL_CW  = 4'd12,
        ST_PUSH_R1 = 4'd13;

    logic [3:0] state;

    wire logic [3:0] cur_su = cur_meta[23:20];
    wire logic [3:0] cur_sv = cur_meta[19:16];
    wire logic [7:0] cur_iu = cur_meta[15:8];
    wire logic [7:0] cur_iv = cur_meta[7:0];

    // 子片的 (su, sv, iu, iv)：拆 u 时 su+1、iu*2（+1 给右半），拆 v 时 sv+1、iv*2（+1）。
    // 只有 su < SMD 才会拆 u，所以 su <= 7、iu <= 127，iu*2+1 <= 255 放得下 8 位。
    wire logic [3:0] su_p1 = cur_su + 4'd1;
    wire logic [3:0] sv_p1 = cur_sv + 4'd1;
    wire logic [7:0] iu_p2 = {cur_iu[6:0], 1'b0};
    wire logic [7:0] iv_p2 = {cur_iv[6:0], 1'b0};

    // 判定结果（ST_EVAL 寄存，ST_LOAD 用）。声明放在栈之前：栈的预读条件要用到它们。
    logic       dec_accept;
    logic       dec_su;
    logic       dec_sv;

    // ---------------------------------------------------------------- 栈
    // 每项 {su, sv, iu, iv, 控制点}。一个写口（数据和使能都是寄存器）、同步读。
    (* ramstyle = "MLAB" *) logic [WORD_W-1:0] st_word [STACK_DEPTH];   // 浅而宽，不占 M20K（2026-11-25）
    logic [SPW-1:0]    sp;            // 栈里的项数（0..STACK_DEPTH）

    logic                  push_req;     // 本拍算出的「下一拍写栈」
    logic [WORD_W-1:0]     push_word_w;
    logic                  push_fire;    // 这一拍写栈
    logic [WORD_W-1:0]     push_word_r;

    logic [WORD_W-1:0] rd_word;

    always_ff @(posedge clk) begin
        // 栈满时由主状态机置 err_overflow；这里连写口都不碰（越界写是设计错误）。
        if (push_fire && sp < SPW'(STACK_DEPTH)) begin
            st_word[sp] <= push_word_r;
        end
    end

    // 同步读（预读）：弹栈前的 ST_OUT / 丢弃前的 ST_LOAD 这一拍发起，下一拍 ST_NEXT 用。
    // 这两个状态都不写栈、也不改 sp，所以地址 sp-1 稳定。
    wire logic pop_pref;
    assign pop_pref = (state == ST_OUT)
                   || (state == ST_LOAD && !dec_accept && !dec_su && !dec_sv);

    always_ff @(posedge clk) begin
        if (pop_pref && sp != '0) begin
            rd_word <= st_word[sp - 1'b1];
        end
    end

    // ---------------------------------------------------------------- 选切分幂次
    logic        k_s_ready;
    logic        k_m_valid;
    logic        k_visible;
    logic        k_crossing;
    logic [4:0]  k_ku_need;
    logic [4:0]  k_kv_need;

    wire logic k_s_valid = (state == ST_FEED);

    sru_k_select #(.TW(1), .CW(CW)) u_ksel (
        .clk        (clk),
        .rst        (rst),
        .lut_we     (lut_we),
        .lut_addr   (lut_addr),
        .lut_wdata  (lut_wdata),
        .cam_focal  (cam_focal),
        .cam_near16 (cam_near16),
        .cam_width  (cam_width),
        .cam_height (cam_height),
        .cfg_g_q4   (cfg_g_q4),
        .s_valid    (k_s_valid),
        .s_ready    (k_s_ready),
        .s_tag      (1'b0),
        .s_ctrl     (cur_ctrl),
        .m_valid    (k_m_valid),
        .m_ready    (1'b1),
        .m_tag      (),
        .m_maxdu    (),
        .m_maxdv    (),
        .m_visible  (k_visible),
        .m_crossing (k_crossing),
        .m_ku_need  (k_ku_need),
        .m_kv_need  (k_kv_need)
    );

    // 选切分幂次的结果，锁存到判定用
    // ST_KWAIT 那一拍同时把「clamp 后的 ku/kv」与「位宽超限」算好寄存（位宽阈值表 + 一层
    // 50 位比较），ST_EVAL 只剩几层与 / 或，判定结果再寄存一拍给 ST_LOAD 用。
    logic       k_visible_r;
    logic       k_crossing_r;
    logic [4:0] k_need_u;
    logic [4:0] k_need_v;
    logic [2:0] ku_sub_r;          // clamp(ku_need, 1, KC)
    logic [2:0] kv_sub_r;
    logic       bw_exceed_r;       // max_abs_r >= bw_thresh(ku_sub, kv_sub)

    // ---------------------------------------------------------------- origin / max|pc-origin|
    function automatic logic signed [CW-1:0] min2s(input logic signed [CW-1:0] x,
                                                   input logic signed [CW-1:0] y);
        return (y < x) ? y : x;
    endfunction
    function automatic logic signed [CW-1:0] max2s(input logic signed [CW-1:0] x,
                                                   input logic signed [CW-1:0] y);
        return (y > x) ? y : x;
    endfunction
    function automatic logic [SUM_W-1:0] max2u(input logic [SUM_W-1:0] x,
                                               input logic [SUM_W-1:0] y);
        return (y > x) ? y : x;
    endfunction

    function automatic logic signed [SUM_W-1:0] sext(input logic signed [CW-1:0] v);
        return {{(SUM_W-CW){v[CW-1]}}, v};
    endfunction

    logic signed [CW-1:0] mn2_r [3][4][2];  // P1：每行的 (2k, 2k+1)
    logic signed [CW-1:0] mx2_r [3][4][2];
    logic signed [CW-1:0] mn4_r [3][4];     // P2：4 个一组
    logic signed [CW-1:0] mx4_r [3][4];
    logic signed [CW-1:0] mn8_r [3][2];     // P3：8 个一组
    logic signed [CW-1:0] mx8_r [3][2];
    logic signed [CW-1:0] mn_r  [3];        // P4：16 个
    logic signed [CW-1:0] mx_r  [3];
    logic signed [CW-1:0] org_r [3];        // P5：origin[c] = (min + max) >>> 1（向下取整）
    logic        [SUM_W-1:0] abs_r  [48];   // P6：|pc - origin|，无符号
    logic        [SUM_W-1:0] am24_r [24];   // P7
    logic        [SUM_W-1:0] am12_r [12];   // P8
    logic        [SUM_W-1:0] am6_r  [6];    // P9
    logic        [SUM_W-1:0] am3_r  [3];    // P10
    logic        [SUM_W-1:0] am2_r  [2];    // P11
    logic        [SUM_W-1:0] max_abs_r;     // P12：max_48 |pc - origin|，无符号

    // origin（min + max 会超 CW 位，先扩到 SUM_W 位再算术右移一位）。
    wire logic signed [SUM_W-1:0] org_w [3];
    generate
        for (ga = 0; ga < 3; ga++) begin : g_org
            assign org_w[ga] = (sext(mn_r[ga]) + sext(mx_r[ga])) >>> 1;
        end
    endgenerate

    wire logic [SUM_W-1:0] abs_w [48];
    generate
        for (ga = 0; ga < 4; ga++) begin : g_abs_a
            for (gb = 0; gb < 4; gb++) begin : g_abs_b
                for (gc = 0; gc < 3; gc++) begin : g_abs_c
                    wire logic signed [SUM_W-1:0] d;
                    assign d = sext(cur_pc[ga][gb][gc]) - sext(org_r[gc]);
                    assign abs_w[((ga*4 + gb)*3 + gc)] = d[SUM_W-1] ? (SUM_W'(0) - SUM_W'(d)) : SUM_W'(d);
                end
            end
        end
    endgenerate

    always_ff @(posedge clk) begin
        for (int c = 0; c < 3; c++) begin
            for (int a = 0; a < 4; a++) begin
                for (int k = 0; k < 2; k++) begin
                    mn2_r[c][a][k] <= min2s(cur_pc[a][2*k][c], cur_pc[a][2*k + 1][c]);
                    mx2_r[c][a][k] <= max2s(cur_pc[a][2*k][c], cur_pc[a][2*k + 1][c]);
                end
                mn4_r[c][a] <= min2s(mn2_r[c][a][0], mn2_r[c][a][1]);
                mx4_r[c][a] <= max2s(mx2_r[c][a][0], mx2_r[c][a][1]);
            end
            mn8_r[c][0] <= min2s(mn4_r[c][0], mn4_r[c][1]);
            mn8_r[c][1] <= min2s(mn4_r[c][2], mn4_r[c][3]);
            mx8_r[c][0] <= max2s(mx4_r[c][0], mx4_r[c][1]);
            mx8_r[c][1] <= max2s(mx4_r[c][2], mx4_r[c][3]);
            mn_r[c] <= min2s(mn8_r[c][0], mn8_r[c][1]);
            mx_r[c] <= max2s(mx8_r[c][0], mx8_r[c][1]);
            org_r[c] <= org_w[c][CW-1:0];
        end
        for (int i = 0; i < 48; i++) begin
            abs_r[i] <= abs_w[i];
        end
        for (int i = 0; i < 24; i++) begin
            am24_r[i] <= max2u(abs_r[i*2], abs_r[i*2 + 1]);
        end
        for (int i = 0; i < 12; i++) begin
            am12_r[i] <= max2u(am24_r[i*2], am24_r[i*2 + 1]);
        end
        for (int i = 0; i < 6; i++) begin
            am6_r[i] <= max2u(am12_r[i*2], am12_r[i*2 + 1]);
        end
        for (int i = 0; i < 3; i++) begin
            am3_r[i] <= max2u(am6_r[i*2], am6_r[i*2 + 1]);
        end
        am2_r[0] <= max2u(am3_r[0], am3_r[1]);
        am2_r[1] <= am3_r[2];
        max_abs_r <= max2u(am2_r[0], am2_r[1]);
    end

    // 仿真自检：ST_EVAL 那一拍，流水线给出的 origin / max_abs 必须等于对当前控制点直接
    // 算出来的值（现有用例很少触发位宽判据，画面对拍查不出这里算错）。
    // synthesis translate_off
    always_ff @(posedge clk) begin
        if (!rst && state == ST_EVAL) begin
            automatic logic signed [CW-1:0]    ref_mn, ref_mx;
            automatic logic signed [SUM_W-1:0] ref_org [3];
            automatic logic signed [SUM_W-1:0] ref_d;
            automatic logic        [SUM_W-1:0] ref_abs, ref_max;
            ref_max = '0;
            for (int c = 0; c < 3; c++) begin
                ref_mn = cur_pc[0][0][c];
                ref_mx = cur_pc[0][0][c];
                for (int a = 0; a < 4; a++) begin
                    for (int b = 0; b < 4; b++) begin
                        if (cur_pc[a][b][c] < ref_mn) ref_mn = cur_pc[a][b][c];
                        if (cur_pc[a][b][c] > ref_mx) ref_mx = cur_pc[a][b][c];
                    end
                end
                ref_org[c] = (sext(ref_mn) + sext(ref_mx)) >>> 1;
                if (org_r[c] !== ref_org[c][CW-1:0])
                    $error("sru_patch_split: origin[%0d] 与直接计算不符", c);
            end
            for (int a = 0; a < 4; a++) begin
                for (int b = 0; b < 4; b++) begin
                    for (int c = 0; c < 3; c++) begin
                        ref_d   = sext(cur_pc[a][b][c]) - ref_org[c];
                        ref_abs = ref_d[SUM_W-1] ? (SUM_W'(0) - SUM_W'(ref_d)) : SUM_W'(ref_d);
                        if (ref_abs > ref_max) ref_max = ref_abs;
                    end
                end
            end
            if (max_abs_r !== ref_max)
                $error("sru_patch_split: max_abs 与直接计算不符");
        end
    end
    // synthesis translate_on

    // ---------------------------------------------------------------- 判定
    // ku_sub / kv_sub = clamp(ku_need, 1, KC)
    function automatic logic [2:0] clamp_k(input logic [4:0] k);
        if (k < 5'd1) return 3'd1;
        if (k > 5'(KC)) return 3'(KC);
        return k[2:0];
    endfunction

    // 位宽判据 bw_exceed_r 与 clamp 后的 ku_sub_r / kv_sub_r 都是 ST_KWAIT 寄存的
    // （阈值查表 + 一层 50 位比较在那一拍做完），ST_EVAL 这里只剩几层与 / 或。
    wire logic ku_gt_w = (k_need_u > 5'(KC));    // k_need > KC
    wire logic kv_gt_w = (k_need_v > 5'(KC));
    wire logic su_ok_w = (cur_su < 4'(SMD));
    wire logic sv_ok_w = (cur_sv < 4'(SMD));

    wire logic su_d_w = ku_gt_w && su_ok_w;      // 密度不足 -> 拆 u
    wire logic sv_d_w = kv_gt_w && sv_ok_w;      // 密度不足 -> 拆 v
    wire logic extra_bw_w = bw_exceed_r && !(ku_gt_w || kv_gt_w);

    wire logic su_bw_w = (extra_bw_w && su_ok_w)
                       || (bw_exceed_r && sv_d_w && !su_d_w && su_ok_w);
    wire logic sv_bw_w = (extra_bw_w && !su_ok_w && sv_ok_w)
                       || (bw_exceed_r && su_d_w && !sv_d_w && sv_ok_w);

    // 不可见或跨近平面的工作项直接丢弃（金模型的 keep = visible & ~crossing）
    wire logic live_w = k_visible_r && !k_crossing_r;

    wire logic split_u_w = live_w && (su_d_w || su_bw_w);
    wire logic split_v_w = live_w && (sv_d_w || sv_bw_w);
    wire logic accept_w  = live_w && !(su_d_w || su_bw_w || sv_d_w || sv_bw_w);

    // ---------------------------------------------------------------- 拆分单元
    logic              spl_s_ready;
    logic              spl_m_valid;
    logic [CTRL_W-1:0] spl_m_left;
    logic [CTRL_W-1:0] spl_m_right;

    wire logic spl_s_valid = (state == ST_SPL_A) || (state == ST_SPL_B) || (state == ST_SPL_C);
    // 第 1 次拆分：只拆一个方向时沿那个方向；两个方向都拆时先沿 u（金模型同序）。
    // sru_bezier_split 的入口有寄存器，所以这里的选择 mux 只到它的 I0。
    wire logic spl_s_axis  = (state == ST_SPL_A) ? (dec_sv && !dec_su) : 1'b1;
    wire logic [CTRL_W-1:0] spl_s_ctrl = (state == ST_SPL_C) ? hold_ctrl : cur_ctrl;

    sru_bezier_split #(.TW(1), .CW(CW)) u_split (
        .clk     (clk),
        .rst     (rst),
        .s_valid (spl_s_valid),
        .s_ready (spl_s_ready),
        .s_tag   (1'b0),
        .s_axis  (spl_s_axis),
        .s_ctrl  (spl_s_ctrl),
        .m_valid (spl_m_valid),
        .m_ready (1'b1),
        .m_tag   (),
        .m_left  (spl_m_left),
        .m_right (spl_m_right)
    );

    // ---------------------------------------------------------------- 压栈数据
    // 压栈一律「留一个在手上、把其余兄弟压栈」：一次拆分最多压 3 项。
    // 写口的使能与数据都先寄存一拍（push_fire / push_word_r），判定位不直接到存储器。
    always_comb begin
        push_req    = 1'b0;
        push_word_w = '0;
        if (state == ST_SPL_AW && spl_m_valid) begin
            if (!(dec_su && dec_sv)) begin
                push_req = 1'b1;
                if (dec_su) begin
                    // 只拆 u：压右半
                    push_word_w = {su_p1, cur_sv, iu_p2 + 8'd1, cur_iv, spl_m_right};
                end else begin
                    // 只拆 v：压右半
                    push_word_w = {cur_su, sv_p1, cur_iu, iv_p2 + 8'd1, spl_m_right};
                end
            end
        end else if (state == ST_SPL_BW && spl_m_valid) begin
            // 都拆：L 沿 v 拆完，压 L1，L0 留在手上
            push_req    = 1'b1;
            push_word_w = {cur_su, sv_p1, cur_iu, cur_iv + 8'd1, spl_m_right};
        end else if (state == ST_SPL_CW && spl_m_valid) begin
            // 都拆：R 沿 v 拆完，压 R0（iu = 2*iu + 1）
            push_req    = 1'b1;
            push_word_w = {cur_su, cur_sv, cur_iu + 8'd1, cur_iv, spl_m_left};
        end else if (state == ST_PUSH_R1) begin
            push_req    = 1'b1;
            push_word_w = {hold_meta, hold_ctrl};
        end
    end

    // ---------------------------------------------------------------- 输出（寄存器）
    logic m_valid_r;
    assign m_valid = m_valid_r;

    // ---------------------------------------------------------------- 主状态机
    always_ff @(posedge clk) begin
        if (rst) begin
            state        <= ST_IDLE;
            sp           <= '0;
            busy         <= 1'b0;
            err_overflow <= 1'b0;
            m_valid_r    <= 1'b0;
            pid_r        <= '0;
            cur_meta     <= '0;
            hold_meta    <= '0;
            k_visible_r  <= 1'b0;
            k_crossing_r <= 1'b0;
            k_need_u     <= '0;
            k_need_v     <= '0;
            ku_sub_r     <= 3'd1;
            kv_sub_r     <= 3'd1;
            bw_exceed_r  <= 1'b0;
            dec_accept   <= 1'b0;
            dec_su       <= 1'b0;
            dec_sv       <= 1'b0;
            push_fire    <= 1'b0;
            push_word_r  <= '0;
        end else begin
            push_fire   <= push_req;
            push_word_r <= push_word_w;

            case (state)
                ST_IDLE: begin
                    if (s_valid) begin
                        cur_ctrl <= s_ctrl;
                        cur_meta <= '0;          // 根片 su = sv = iu = iv = 0
                        pid_r    <= s_pid;
                        busy     <= 1'b1;
                        state    <= ST_FEED;
                    end
                end

                ST_FEED: begin
                    // sru_k_select 第 15 个点握手时收下整条记录
                    if (k_s_ready) state <= ST_KWAIT;
                end

                ST_KWAIT: begin
                    if (k_m_valid) begin
                        k_visible_r  <= k_visible;
                        k_crossing_r <= k_crossing;
                        k_need_u     <= k_ku_need;
                        k_need_v     <= k_kv_need;
                        ku_sub_r     <= clamp_k(k_ku_need);
                        kv_sub_r     <= clamp_k(k_kv_need);
                        bw_exceed_r  <= (max_abs_r >=
                                         {2'b00, bw_thresh(clamp_k(k_ku_need), clamp_k(k_kv_need))});
                        state        <= ST_EVAL;
                    end
                end

                ST_EVAL: begin
                    // 只寄存判定；输出寄存器与拆分分支都在下一拍（ST_LOAD）用寄存的判定。
                    dec_accept <= accept_w;
                    dec_su     <= split_u_w;
                    dec_sv     <= split_v_w;
                    state      <= ST_LOAD;
                end

                ST_LOAD: begin
                    if (dec_accept) begin
                        m_pid    <= pid_r;
                        m_su     <= cur_su;
                        m_sv     <= cur_sv;
                        m_iu     <= cur_iu;
                        m_iv     <= cur_iv;
                        m_ku     <= ku_sub_r;
                        m_kv     <= kv_sub_r;
                        m_origin <= {org_r[2], org_r[1], org_r[0]};
                        for (int i = 0; i < 48; i++) begin
                            m_rel[i*CW +: CW] <= $signed(cur_ctrl[i*CW +: CW]) - org_r[i % 3];
                        end
                        m_valid_r <= 1'b1;
                        state     <= ST_OUT;
                    end else if (dec_su || dec_sv) begin
                        state <= ST_SPL_A;
                    end else begin
                        // 丢弃（不可见 / 跨近平面）
                        state <= ST_NEXT;
                    end
                end

                ST_OUT: begin
                    if (m_ready) begin
                        m_valid_r <= 1'b0;
                        state     <= ST_NEXT;
                    end
                end

                ST_NEXT: begin
                    if (sp == '0) begin
                        busy  <= 1'b0;
                        state <= ST_IDLE;
                    end else begin
                        // 弹栈：栈顶的读出在 ST_OUT（或丢弃前的 ST_LOAD）那一拍已经发起，
                        // 这一拍直接把读出的工作项装进当前项
                        sp       <= sp - 1'b1;
                        cur_ctrl <= rd_word[CTRL_W-1:0];
                        cur_meta <= rd_word[CTRL_W +: META_W];
                        state    <= ST_FEED;
                    end
                end

                ST_SPL_A: begin
                    if (spl_s_ready) state <= ST_SPL_AW;
                end

                ST_SPL_AW: begin
                    if (spl_m_valid) begin
                        if (dec_su && dec_sv) begin
                            // 都拆：先沿 u。L、R 各再沿 v 拆成两片。
                            cur_ctrl  <= spl_m_left;
                            hold_ctrl <= spl_m_right;
                            cur_meta  <= {su_p1, cur_sv, iu_p2, iv_p2};             // L
                            hold_meta <= {su_p1, cur_sv, iu_p2 + 8'd1, iv_p2};     // R
                            state     <= ST_SPL_B;
                        end else if (dec_su) begin
                            // 只拆 u：左半继续，右半压栈
                            cur_ctrl <= spl_m_left;
                            cur_meta <= {su_p1, cur_sv, iu_p2, cur_iv};
                            state    <= ST_FEED;
                        end else begin
                            // 只拆 v：左半继续，右半压栈
                            cur_ctrl <= spl_m_left;
                            cur_meta <= {cur_su, sv_p1, cur_iu, iv_p2};
                            state    <= ST_FEED;
                        end
                    end
                end

                ST_SPL_B: begin
                    if (spl_s_ready) state <= ST_SPL_BW;
                end

                ST_SPL_BW: begin
                    if (spl_m_valid) begin
                        // L 沿 v 拆成 L0、L1：L0 继续，L1 压栈
                        cur_ctrl <= spl_m_left;
                        cur_meta <= {cur_su, sv_p1, cur_iu, cur_iv};
                        state    <= ST_SPL_C;
                    end
                end

                ST_SPL_C: begin
                    if (spl_s_ready) state <= ST_SPL_CW;
                end

                ST_SPL_CW: begin
                    if (spl_m_valid) begin
                        // R 沿 v 拆成 R0、R1：R0 压栈（在 push_word_w 里），R1 下一拍压
                        hold_ctrl <= spl_m_right;
                        hold_meta <= {cur_su, cur_sv, cur_iu + 8'd1, cur_iv + 8'd1};
                        state     <= ST_PUSH_R1;
                    end
                end

                ST_PUSH_R1: begin
                    state <= ST_FEED;
                end

                default: state <= ST_IDLE;
            endcase

            // 写栈（push_fire 比 push_req 晚一拍）；满了就是设计错误。
            if (push_fire) begin
                if (sp == SPW'(STACK_DEPTH)) begin
                    err_overflow <= 1'b1;
                end else begin
                    sp <= sp + 1'b1;
                end
            end
        end
    end

    // s_ready：只在 idle（栈空、没有工作项在途）时收新的根面片
    assign s_ready = !rst && (state == ST_IDLE);

endmodule
`default_nettype wire
