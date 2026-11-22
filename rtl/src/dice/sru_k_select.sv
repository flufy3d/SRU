`default_nettype none
// 选切分幂次单元：一个子片的 16 个 Bézier 控制点（视图空间，Q12 乘了 scale）逐个投影到
// 屏幕，按相邻控制点的屏幕间距（L∞，像素）算两个方向各需要的切分幂次，同时判定这个子片
// 是否可见、是否跨近平面。逐位对齐金模型：
//   sru.core.golden._estimate_lengths_batch  （maxdu / maxdv / visible / crossing）
//   sru.core.fill._ks_from_lengths           （g_q4 目标间距 -> 幂次，只走 target_g 一支）
//
// 金模型的算法（pc[a][b] 是控制点，a 沿 u、b 沿 v，展平时 idx = a*4 + b）：
//   x = pc.x << 4，y = pc.y << 4，d = (-pc.z) << 4      （64 位有符号，交给 sru_project）
//   (px_sub, py_sub, valid, dvalid) = project(x, y, d)   （near 用 near * scale）
//   px = px_sub >>> 4，py = py_sub >>> 4                （floor 除法 = 算术右移）
//   visible0 = 16 个点里有任意一个 dvalid；crossing = 16 个点里有任意一个 !dvalid
//   对 dvalid 的点：cx = clip(px, -65536, 65536)、cy 同理，取各自的最小 / 最大；
//   out_of_screen = (cx_max < 0) || (cx_min >= width) || (cy_max < 0) || (cy_min >= height)
//   visible = visible0 && !out_of_screen
//   maxdu = max over a=0..2, b=0..3（两点都 valid）的 max(|Δpx|, |Δpy|)，maxdv 同理换方向
//   !visible 时 maxdu = maxdv = 0
//   L = max(maxdu, 1)；ku = 满足 (g_q4 << k) >= L * 16 的最小 k（= ceil(log2(ceil(L*16/g)))，
//   所以不做除法）。kv 同理。
//
// 结构（每拍送一个点，子片之间不留空拍）：
//   前端：一个子片占上游 16 拍。第 0 个点直接从上一次给出的源数据里读（s_ready 仍然为低，
//     上游按 valid/ready 规则保持数据不变），第 15 个点才拉高 s_ready 收下整条记录。
//     这样控制点不需要 2304 位的输入缓存；点号在 tag 里带到后端。
//     F0 选点寄存（1 拍）：按点号从 s_ctrl 选出 x / y / d（含 << 4），与 tag 一起寄存。
//       这一级把 cur_ctrl（2304 位）-> 48 选 1 -> 移位 -> sru_project / sru_recip 第一级
//       寄存器的长路径切开：F0 之后到投影单元入口只剩寄存器的连线。
//   sru_project：16 个点依次进同一条 26 拍流水线（内部唯一的乘法器在倒数单元与这里）。
//   后端，从第 15 个点的投影结果起 5 级；级间最多一层 13–18 位比较或加法：
//     G1 逐点派生：像素坐标 px/py、四个分量的 |Δ|（与前 1 个点、前 4 个点）、clip 到
//        ±65536 的包围盒候选、这一对要不要计入的掩码。前 1 个点 / 前 4 个点来自一个
//        4 项的滑动窗口，所以不再需要 16 项的坐标数组。
//     G2 累加：u / v 两个方向的 max|Δx| 与 max|Δy|（四路各自一层比较）、包围盒的 min / max、
//        d_any 与 crossing。max(maxdu) = max(max|Δx|, max|Δy|)，所以分量分开累加再合。
//     S  收尾：visible（四个 18 位比较）、max(max|Δx|, max|Δy|)，寄存。
//     K1 幂次比较：18 个 (g << k) >= L*16 的比较结果，只寄存、不编码。
//     K2 幂次编码：18 位优先级编码成 ku / kv（5 位窄逻辑），连同 maxdu / maxdv / visible /
//        crossing / tag 一起装输出寄存器。
//   延迟 = 16（送点）+ 1（F0）+ 26（sru_project）+ 5（后端）= 48 拍；
//   下游一直 ready 时平均每个子片 16 拍（<= 18 的验收线）。
//
// 握手：整条流水线共用一个全局使能 en = !m_valid || m_ready，与 sru_project 相同；
//   s_ready = en && feeding && 第 15 个点。F0 在 en 为 0 时保持，所以空拍不会把上游
//   保持着的记录重复吃进。F0 的 valid 是寄存器，第 15 个点选进 F0 的那一拍就可以收下
//   整条记录（16 个点都已进流水线）。
//   同步高有效复位；没有上电初值；valid 拉高后保持到握手、数据不变；valid 不组合依赖
//   同一通道的 ready。相机参数与 cfg_g_q4 准静态：有数据在流水线里时不变。
//   本模块没有乘法器：位宽换算全是移位与比较。

module sru_k_select #(parameter int TW = 32, parameter int CW = 48) (
    input  wire logic               clk,
    input  wire logic               rst,
    // 倒数查找表写口，直通给内部的 sru_project
    input  wire logic               lut_we,
    input  wire logic [7:0]         lut_addr,
    input  wire logic [9:0]         lut_wdata,
    // 准静态参数
    input  wire logic [15:0]        cam_focal,     // 焦距，像素，无符号
    input  wire logic [31:0]        cam_near16,    // near * scale * 16，无符号
    input  wire logic [11:0]        cam_width,     // 像素
    input  wire logic [11:0]        cam_height,
    input  wire logic [7:0]         cfg_g_q4,      // 目标间距，Q4，1..255
    // 上游：每个子片一条
    input  wire logic               s_valid,
    output logic                    s_ready,
    input  wire logic [TW-1:0]      s_tag,
    input  wire logic [48*CW-1:0]   s_ctrl,        // P[a][b][c] 在 [((a*4+b)*3+c)*CW +: CW]
    // 下游：每个子片一条
    output logic                    m_valid,
    input  wire logic               m_ready,
    output logic [TW-1:0]           m_tag,
    output logic [12:0]             m_maxdu,       // 像素，无符号
    output logic [12:0]             m_maxdv,
    output logic                    m_visible,
    output logic                    m_crossing,
    output logic [4:0]              m_ku_need,
    output logic [4:0]              m_kv_need
);

    // ---- 全局使能（与 sru_project 一致） ----
    wire logic en;
    assign en = !m_valid || m_ready;

    // ---- 控制点解包：P[a][b][c] 在 [((a*4+b)*3+c)*CW +: CW]，CW 位有符号 ----
    // 用一张解包数组按点号取，避免索引里出现乘法。
    wire logic signed [CW-1:0] ctrl_arr [48];
    genvar gi;
    generate
        for (gi = 0; gi < 48; gi++) begin : g_ctrl
            assign ctrl_arr[gi] = s_ctrl[gi*CW +: CW];
        end
    endgenerate

    // ---- 点号 / tag ----
    localparam int TW_P = TW + 5;    // sru_project 的 tag：用户 tag（TW）| last(1) | 点号(4)

    logic                 feeding;   // 正在送这个子片的点
    logic [3:0]           idx;       // 当前要送的点号 0..15
    logic [TW-1:0]        last_tag;  // 第 15 个点对应的子片 tag

    wire logic [3:0]      pt_sel;
    wire logic            pt_last;
    wire logic [5:0]      pt_base;   // 点号 * 3
    wire logic [TW_P-1:0] pt_tag;

    assign pt_sel  = feeding ? idx : 4'd0;
    assign pt_last = (pt_sel == 4'd15);
    assign pt_base = {1'b0, pt_sel, 1'b0} + {2'b00, pt_sel};    // 2*点号 + 点号 = 3*点号
    assign pt_tag  = {s_tag, pt_last, pt_sel};

    // 48 位（CW）有符号扩展到 64 位再左移 4（金模型的 x << 4，结果在 64 位内不溢出）
    function automatic logic signed [63:0] shift4(input logic signed [CW-1:0] v);
        logic signed [63:0] e;
        e = {{(64 - CW){v[CW-1]}}, v};
        shift4 = e <<< 4;
    endfunction

    // ---- F0：选点寄存（打断 2304 位控制点 -> 选点 -> 投影单元入口的长路径） ----
    logic                 f0_valid;
    logic [TW_P-1:0]      f0_tag;
    logic signed [63:0]   f0_x, f0_y, f0_d;

    assign s_ready = en && feeding && (idx == 4'd15);

    always_ff @(posedge clk) begin
        if (rst) begin
            feeding  <= 1'b0;
            idx      <= 4'd0;
            f0_valid <= 1'b0;
        end else if (en) begin
            // 上游保持住记录，所以 s_valid 为高就一直往后送点；第 15 个点选完就收下整条记录。
            f0_valid <= s_valid;
            f0_tag   <= pt_tag;
            f0_x     <= shift4(ctrl_arr[pt_base + 6'd0]);
            f0_y     <= shift4(ctrl_arr[pt_base + 6'd1]);
            f0_d     <= -shift4(ctrl_arr[pt_base + 6'd2]);   // d = (-pc.z) << 4
            if (s_ready && s_valid) begin
                // 第 15 个点送完，整条记录收下；下一拍就能从子片的下一个记录开始。
                feeding <= 1'b0;
                idx     <= 4'd0;
            end else if (s_valid) begin
                // 一个点选进 F0：推进点号；第 0 个点（idle）之后开始 feeding。
                feeding <= 1'b1;
                idx     <= idx + 4'd1;
            end
        end
    end

    // ---- sru_project ----
    logic                prj_ready;
    logic                prj_valid;
    logic [TW_P-1:0]     prj_tag_out;
    logic signed [63:0]  prj_px_sub;
    logic signed [63:0]  prj_py_sub;
    logic                prj_vpx;
    logic                prj_dvalid;

    sru_project #(.TW(TW_P)) u_project (
        .clk        (clk),
        .rst        (rst),
        .lut_we     (lut_we),
        .lut_addr   (lut_addr),
        .lut_wdata  (lut_wdata),
        .cam_focal  (cam_focal),
        .cam_near16 (cam_near16),
        .cam_width  (cam_width),
        .cam_height (cam_height),
        .s_valid    (f0_valid && en),
        .s_ready    (prj_ready),
        .s_tag      (f0_tag),
        .s_x        (f0_x),
        .s_y        (f0_y),
        .s_d        (f0_d),
        .m_valid    (prj_valid),
        .m_ready    (en),
        .m_tag      (prj_tag_out),
        .m_px_sub   (prj_px_sub),
        .m_py_sub   (prj_py_sub),
        .m_valid_px (prj_vpx),
        .m_dvalid   (prj_dvalid)
    );

    // ---- 投影结果解包：{用户 tag, last, 点号} ----
    wire logic [TW-1:0] p_utag;
    wire logic          p_last;
    wire logic [3:0]    p_idx;
    assign p_utag = prj_tag_out[5 +: TW];
    assign p_last = prj_tag_out[4];
    assign p_idx  = prj_tag_out[3:0];

    always_ff @(posedge clk) begin
        if (en && prj_valid && p_last) last_tag <= p_utag;
    end

    // ---- G1：逐点派生 ----
    // px = px_sub >>> 4（floor），与旧实现一致取 [16:4]；clip 到 [-65536, 65536]。
    wire logic signed [63:0] pxi, pyi;
    assign pxi = prj_px_sub >>> 4;
    assign pyi = prj_py_sub >>> 4;

    wire logic signed [17:0] cx_w, cy_w;
    assign cx_w = (pxi < -64'sd65536) ? -18'sd65536 :
                  (pxi >  64'sd65536) ?  18'sd65536 : pxi[17:0];
    assign cy_w = (pyi < -64'sd65536) ? -18'sd65536 :
                  (pyi >  64'sd65536) ?  18'sd65536 : pyi[17:0];

    // 当前点的 13 位像素坐标（无效时 0，与旧实现相同）
    wire logic [12:0] px13, py13;
    assign px13 = prj_vpx ? prj_px_sub[16:4] : 13'd0;
    assign py13 = prj_vpx ? prj_py_sub[16:4] : 13'd0;

    // 最近 4 个点的像素坐标与 valid：win[0] 是前 1 个点（v 方向配对），win[3] 是前 4 个点
    // （u 方向配对）。跨子片时旧值不会被用到：两端的 valid 掩码已经排除。
    logic [12:0] win_x [4];
    logic [12:0] win_y [4];
    logic [3:0]  win_v;              // bit0 是前 1 个点的 valid

    // |a - b|，13 位（|Δ| <= 4094）
    function automatic logic [12:0] absdiff(input logic [12:0] a, input logic [12:0] b);
        logic signed [14:0] d;
        d = $signed({2'b00, a}) - $signed({2'b00, b});
        absdiff = d[14] ? (13'd0 - d[12:0]) : d[12:0];
    endfunction

    logic                g1_valid, g1_dvalid, g1_last;
    logic [3:0]          g1_idx;
    logic [12:0]         g1_axu, g1_ayu, g1_axv, g1_ayv;
    logic                g1_mu, g1_mv;      // u / v 方向这一对要不要计入
    logic signed [17:0]  g1_cx, g1_cy;

    always_ff @(posedge clk) begin
        if (en) begin
            g1_valid <= prj_valid;
            if (prj_valid) begin
                win_x[0] <= px13;  win_y[0] <= py13;
                win_x[1] <= win_x[0];  win_y[1] <= win_y[0];
                win_x[2] <= win_x[1];  win_y[2] <= win_y[1];
                win_x[3] <= win_x[2];  win_y[3] <= win_y[2];
                win_v    <= {win_v[2:0], prj_vpx};

                g1_axu <= absdiff(px13, win_x[3]);
                g1_ayu <= absdiff(py13, win_y[3]);
                g1_axv <= absdiff(px13, win_x[0]);
                g1_ayv <= absdiff(py13, win_y[0]);
                // u 方向的配对是 idx-4 与 idx（两侧都要 valid），v 方向是 idx-1 与 idx。
                g1_mu  <= (p_idx >= 4'd4) && win_v[3] && prj_vpx;
                g1_mv  <= (p_idx[1:0] != 2'd0) && win_v[0] && prj_vpx;
                g1_cx  <= cx_w;
                g1_cy  <= cy_w;
                g1_idx <= p_idx;
                g1_last  <= p_last;
                g1_dvalid <= prj_dvalid;
            end
        end
    end

    // ---- G2：累加 ----
    // maxdu = max over u 方向配对的 max(|Δpx|, |Δpy|)，等于 max(max|Δpx|, max|Δpy|)，
    // 所以两个分量分开累加，到 S 级再合。
    logic        [12:0]  acc_axu, acc_ayu, acc_axv, acc_ayv;
    logic signed [17:0]  cx_min, cx_max, cy_min, cy_max;   // dvalid 点的屏幕包围盒
    logic                d_any;                            // 有任意一个 dvalid（visible0）
    logic                cross_q;                          // 有任意一个 !dvalid（crossing）
    logic                g2_last;
    logic                d_seen;

    assign d_seen = d_any && (g1_idx != 4'd0);

    always_ff @(posedge clk) begin
        if (rst) begin
            d_any   <= 1'b0;
            cross_q <= 1'b0;
            acc_axu <= 13'd0;
            acc_ayu <= 13'd0;
            acc_axv <= 13'd0;
            acc_ayv <= 13'd0;
            g2_last <= 1'b0;
        end else if (en) begin
            g2_last <= 1'b0;
            if (g1_valid) begin
                if (g1_idx == 4'd0) begin
                    acc_axu <= 13'd0;
                    acc_ayu <= 13'd0;
                    acc_axv <= 13'd0;
                    acc_ayv <= 13'd0;
                    d_any   <= 1'b0;
                    cross_q <= !g1_dvalid;
                end else begin
                    if (g1_mu && g1_axu > acc_axu) acc_axu <= g1_axu;
                    if (g1_mu && g1_ayu > acc_ayu) acc_ayu <= g1_ayu;
                    if (g1_mv && g1_axv > acc_axv) acc_axv <= g1_axv;
                    if (g1_mv && g1_ayv > acc_ayv) acc_ayv <= g1_ayv;
                    cross_q <= cross_q || !g1_dvalid;
                end
                if (g1_dvalid) begin
                    if (!d_seen) begin
                        cx_min <= g1_cx;
                        cx_max <= g1_cx;
                        cy_min <= g1_cy;
                        cy_max <= g1_cy;
                    end else begin
                        if (g1_cx < cx_min) cx_min <= g1_cx;
                        if (g1_cx > cx_max) cx_max <= g1_cx;
                        if (g1_cy < cy_min) cy_min <= g1_cy;
                        if (g1_cy > cy_max) cy_max <= g1_cy;
                    end
                    d_any <= 1'b1;
                end
                g2_last <= g1_last;
            end
        end
    end

    // ---- S：可见性与两个方向的最大间距 ----
    // 画面边界，18 位有符号（与 clip 后的包围盒同宽）
    wire logic signed [17:0] width_s, height_s;
    assign width_s  = $signed({6'd0, cam_width});
    assign height_s = $signed({6'd0, cam_height});

    wire logic out_of_screen;
    wire logic visible_w;
    assign out_of_screen = (cx_max < 18'sd0) || (cx_min >= width_s)
                        || (cy_max < 18'sd0) || (cy_min >= height_s);
    assign visible_w = d_any && !out_of_screen;

    logic             s_valid_r;
    logic [12:0]      s_du, s_dv;                 // 未按 visible 清零
    logic             s_visible, s_crossing;
    logic [TW-1:0]    s_tag_q;


    always_ff @(posedge clk) begin
        if (rst) begin
            s_valid_r <= 1'b0;
        end else if (en) begin
            s_valid_r <= g2_last;
            if (g2_last) begin
                s_du       <= (acc_axu > acc_ayu) ? acc_axu : acc_ayu;
                s_dv       <= (acc_axv > acc_ayv) ? acc_axv : acc_ayv;
                s_visible  <= visible_w;
                s_crossing <= cross_q;
                s_tag_q    <= last_tag;
            end
        end
    end

    // ---- K1：间距 -> 18 个幂次比较 ----
    // L = max(maxdu, 1)，maxdu = visible ? du : 0，所以 L = visible ? max(du, 1) : 1。
    // 比较 (g_q4 << k) >= L*16 只走 target_g 一支；maxdu <= 4094，L*16 <= 65504，k <= 17。
    wire logic [12:0] lu_w, lv_w;
    wire logic [16:0] need_u, need_v;
    assign lu_w   = (s_visible && (s_du != 13'd0)) ? s_du : 13'd1;
    assign lv_w   = (s_visible && (s_dv != 13'd0)) ? s_dv : 13'd1;
    assign need_u = {lu_w, 4'b0000};
    assign need_v = {lv_w, 4'b0000};

    logic [17:0] ge_u, ge_v;
    genvar gk;
    generate
        for (gk = 0; gk < 18; gk++) begin : g_ge
            assign ge_u[gk] = ({18'd0, cfg_g_q4} << gk) >= {9'd0, need_u};
            assign ge_v[gk] = ({18'd0, cfg_g_q4} << gk) >= {9'd0, need_v};
        end
    endgenerate

    logic             k_valid;
    logic [17:0]      k_ge_u, k_ge_v;
    logic [12:0]      k_maxdu, k_maxdv;
    logic             k_visible, k_crossing;
    logic [TW-1:0]    k_tag;

    always_ff @(posedge clk) begin
        if (rst) begin
            k_valid <= 1'b0;
        end else if (en) begin
            k_valid <= s_valid_r;
            if (s_valid_r) begin
                k_ge_u    <= ge_u;
                k_ge_v    <= ge_v;
                k_maxdu   <= s_visible ? s_du : 13'd0;
                k_maxdv   <= s_visible ? s_dv : 13'd0;
                k_visible <= s_visible;
                k_crossing <= s_crossing;
                k_tag     <= s_tag_q;
            end
        end
    end

    // ---- K2：优先级编码 + 输出寄存器 ----
    // 最小的 k 满足 ge[k]；cfg_g_q4 = 0 时一个都不满足，ku = 0（与金模型一致）。
    logic [4:0] ku_w, kv_w;

    always_comb begin
        ku_w = 5'd0;
        for (int k = 17; k >= 0; k--) begin
            if (k_ge_u[k]) ku_w = 5'(k);
        end
        kv_w = 5'd0;
        for (int k = 17; k >= 0; k--) begin
            if (k_ge_v[k]) kv_w = 5'(k);
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            m_valid <= 1'b0;
        end else if (en) begin
            if (k_valid) begin
                m_valid    <= 1'b1;
                m_tag      <= k_tag;
                m_maxdu    <= k_maxdu;
                m_maxdv    <= k_maxdv;
                m_visible  <= k_visible;
                m_crossing <= k_crossing;
                m_ku_need  <= ku_w;
                m_kv_need  <= kv_w;
            end else if (m_ready) begin
                m_valid <= 1'b0;
            end
        end
    end

endmodule
`default_nettype wire
