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
// 结构（每拍握手一个点，子片之间不留空拍）：
//   前端：一个子片占上游 16 拍。第 0 个点直接从上一次给出的源数据里读（s_ready 仍然为低，
//     上游按 valid/ready 规则保持数据不变），第 15 个点才拉高 s_ready 收下整条记录。
//     这样控制点不需要 2304 位的输入缓存；点号在 tag 里带到后端。
//   sru_project：16 个点依次进同一条 14 拍流水线（内部唯一的乘法器在倒数单元与这里）。
//   后端：
//     G  收集：逐点写 px/py/valid 数组（16 项）、更新 dvalid 的包围盒与两个「任意」标志。
//     S1 收到第 16 个点的下一拍，从数组算 24 个相邻间距（12 个沿 u、12 个沿 v）、
//       可见性、crossing，寄存。
//     S2 再下一拍按 (g_q4 << k) >= L*16 算 ku_need / kv_need，寄存到输出。
//   下游一直 ready 时平均每个子片 16 拍（<= 18 的验收线）；延迟 = 16 + 14 + 3 拍。
//
// 握手：整条流水线共用一个全局使能 en = !m_valid || m_ready，与 sru_project 相同；
//   s_ready = en && project.s_ready && feeding && 第 15 个点。
//   s_valid 进 sru_project 时与 en 相与，空拍不会被重复吃进。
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

    wire logic signed [63:0] pt_x, pt_y, pt_d;
    assign pt_x = shift4(ctrl_arr[pt_base + 6'd0]);
    assign pt_y = shift4(ctrl_arr[pt_base + 6'd1]);
    assign pt_d = -shift4(ctrl_arr[pt_base + 6'd2]);   // d = (-pc.z) << 4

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
        .s_valid    (s_valid && en),
        .s_ready    (prj_ready),
        .s_tag      (pt_tag),
        .s_x        (pt_x),
        .s_y        (pt_y),
        .s_d        (pt_d),
        .m_valid    (prj_valid),
        .m_ready    (en),
        .m_tag      (prj_tag_out),
        .m_px_sub   (prj_px_sub),
        .m_py_sub   (prj_py_sub),
        .m_valid_px (prj_vpx),
        .m_dvalid   (prj_dvalid)
    );

    // 第 15 个点才收下整条记录；前面的点用上游保持住的数据直接送，不用输入缓存。
    assign s_ready = en && prj_ready && feeding && (idx == 4'd15);

    always_ff @(posedge clk) begin
        if (rst) begin
            feeding <= 1'b0;
            idx     <= 4'd0;
        end else if (en) begin
            if (s_ready && s_valid) begin
                // 第 15 个点送完，整条记录收下；下一拍就能从子片的下一个记录开始。
                feeding <= 1'b0;
                idx     <= 4'd0;
            end else if (s_valid && prj_ready) begin
                // 一个点进了 sru_project：推进点号；第 0 个点（idle）之后开始 feeding。
                feeding <= 1'b1;
                idx     <= idx + 4'd1;
            end
        end
    end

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

    // ---- G：逐点收集 ----
    logic [12:0] px_q [16];        // 像素坐标，只有 valid 的点有意义（0..4094）
    logic [12:0] py_q [16];
    logic [15:0] valid_q;          // 每个点一个 valid 位（idx 位）
    logic        d_any;            // 有任意一个 dvalid（visible0）
    logic        cross_q;          // 有任意一个 !dvalid（crossing）
    logic signed [17:0] cx_min, cx_max;    // dvalid 点的屏幕包围盒，已 clip 到 ±65536
    logic signed [17:0] cy_min, cy_max;

    // 像素坐标 px = px_sub >>> 4（floor）；clip 到 [-65536, 65536]
    wire logic signed [63:0] pxi, pyi;
    assign pxi = prj_px_sub >>> 4;
    assign pyi = prj_py_sub >>> 4;

    wire logic signed [17:0] cx_w, cy_w;
    assign cx_w = (pxi < -64'sd65536) ? -18'sd65536 :
                  (pxi >  64'sd65536) ?  18'sd65536 : pxi[17:0];
    assign cy_w = (pyi < -64'sd65536) ? -18'sd65536 :
                  (pyi >  64'sd65536) ?  18'sd65536 : pyi[17:0];

    wire logic d_seen;             // 本子片在这一点之前已经有 dvalid 点
    assign d_seen = d_any && (p_idx != 4'd0);

    always_ff @(posedge clk) begin
        if (rst) begin
            d_any   <= 1'b0;
            cross_q <= 1'b0;
        end else if (en && prj_valid) begin
            px_q[p_idx]    <= prj_vpx ? prj_px_sub[16:4] : 13'd0;
            py_q[p_idx]    <= prj_vpx ? prj_py_sub[16:4] : 13'd0;
            valid_q[p_idx] <= prj_vpx;

            if (p_idx == 4'd0) d_any <= 1'b0;
            if (prj_dvalid) begin
                if (!d_seen) begin
                    cx_min <= cx_w;
                    cx_max <= cx_w;
                    cy_min <= cy_w;
                    cy_max <= cy_w;
                end else begin
                    if (cx_w < cx_min) cx_min <= cx_w;
                    if (cx_w > cx_max) cx_max <= cx_w;
                    if (cy_w < cy_min) cy_min <= cy_w;
                    if (cy_w > cy_max) cy_max <= cy_w;
                end
                d_any <= 1'b1;
            end

            cross_q <= (p_idx == 4'd0) ? (!prj_dvalid) : (cross_q || !prj_dvalid);
        end
    end

    // ---- S1：24 个相邻间距、可见性 ----
    // 两个控制点都 valid 时取 max(|Δpx|, |Δpy|)；点都是画面内的，13 位无符号够。
    function automatic logic [12:0] linf(
        input logic [12:0] x0, input logic [12:0] y0,
        input logic [12:0] x1, input logic [12:0] y1
    );
        logic signed [14:0] dx, dy;
        logic [14:0]        ax, ay;
        dx = $signed({2'b00, x1}) - $signed({2'b00, x0});
        dy = $signed({2'b00, y1}) - $signed({2'b00, y0});
        ax = (dx < 0) ? (15'd0 - 15'(dx)) : 15'(dx);
        ay = (dy < 0) ? (15'd0 - 15'(dy)) : 15'(dy);
        linf = (ax > ay) ? ax[12:0] : ay[12:0];
    endfunction

    function automatic logic [12:0] pair_metric(input int i0, input int i1);
        pair_metric = (valid_q[i0] && valid_q[i1])
                    ? linf(px_q[i0], py_q[i0], px_q[i1], py_q[i1]) : 13'd0;
    endfunction

    // 画面边界，18 位有符号（与 clip 后的包围盒同宽）
    wire logic signed [17:0] width_s, height_s;
    assign width_s  = $signed({6'd0, cam_width});
    assign height_s = $signed({6'd0, cam_height});

    wire logic out_of_screen;
    wire logic visible_w;
    assign out_of_screen = (cx_max < 18'sd0) || (cx_min >= width_s)
                        || (cy_max < 18'sd0) || (cy_min >= height_s);
    assign visible_w = d_any && !out_of_screen;

    logic [12:0] du_w, dv_w;
    logic [12:0] met;

    always_comb begin
        du_w = 13'd0;
        for (int a = 0; a < 3; a++) begin
            for (int b = 0; b < 4; b++) begin
                met = pair_metric(a*4 + b, (a+1)*4 + b);
                if (met > du_w) du_w = met;
            end
        end
        dv_w = 13'd0;
        for (int a = 0; a < 4; a++) begin
            for (int b = 0; b < 3; b++) begin
                met = pair_metric(a*4 + b, a*4 + (b+1));
                if (met > dv_w) dv_w = met;
            end
        end
    end

    // 收到第 16 个点的那一拍置 last_pulse，下一拍从完整的寄存器组算 S1。
    logic             last_pulse;
    logic             s1_valid;
    logic [12:0]      s1_maxdu, s1_maxdv;
    logic             s1_visible, s1_crossing;
    logic [TW-1:0]    s1_tag;

    always_ff @(posedge clk) begin
        if (rst) begin
            last_pulse <= 1'b0;
            s1_valid   <= 1'b0;
        end else if (en) begin
            last_pulse <= prj_valid && p_last;
            s1_valid   <= last_pulse;
            if (last_pulse) begin
                s1_maxdu    <= visible_w ? du_w : 13'd0;
                s1_maxdv    <= visible_w ? dv_w : 13'd0;
                s1_visible  <= visible_w;
                s1_crossing <= cross_q;
                s1_tag      <= last_tag;
            end
        end
    end

    // ---- S2：间距 -> 切分幂次 ----
    // L = max(maxdu, 1)；ku = 满足 (g_q4 << k) >= L * 16 的最小 k（= ceil(log2(ceil(L*16/g)))）。
    // maxdu <= 4094，L*16 <= 65504，k <= 17；循环从大到小写，最后一次写入就是最小 k。
    wire logic [12:0] lu_w, lv_w;
    wire logic [16:0] need_u, need_v;
    assign lu_w   = (s1_maxdu == 13'd0) ? 13'd1 : s1_maxdu;
    assign lv_w   = (s1_maxdv == 13'd0) ? 13'd1 : s1_maxdv;
    assign need_u = {lu_w, 4'b0000};
    assign need_v = {lv_w, 4'b0000};

    logic [4:0] ku_w, kv_w;

    always_comb begin
        ku_w = 5'd0;
        for (int k = 17; k >= 0; k--) begin
            if (({18'd0, cfg_g_q4} << k) >= {9'd0, need_u}) ku_w = 5'(k);
        end
        kv_w = 5'd0;
        for (int k = 17; k >= 0; k--) begin
            if (({18'd0, cfg_g_q4} << k) >= {9'd0, need_v}) kv_w = 5'(k);
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            m_valid <= 1'b0;
        end else if (en) begin
            if (s1_valid) begin
                m_valid    <= 1'b1;
                m_tag      <= s1_tag;
                m_maxdu    <= s1_maxdu;
                m_maxdv    <= s1_maxdv;
                m_visible  <= s1_visible;
                m_crossing <= s1_crossing;
                m_ku_need  <= ku_w;
                m_kv_need  <= kv_w;
            end else if (m_ready) begin
                m_valid <= 1'b0;
            end
        end
    end

endmodule
`default_nettype wire
