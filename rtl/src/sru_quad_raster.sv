`default_nettype none
// 微四边形覆盖单元（可见性一级的覆盖判定；属性插值是下一个任务）。
//
// 输入：一个微四边形（切分网格上相邻 2x2 采样点）的四个角点屏幕坐标（Q4 有符号，像素
// 中心在 px*16+8）、四个角点深度是否都有效、Q4 外扩量 pad（普通四边形 0，缝合扇形 1）。
// 输出：这个四边形覆盖到的每个像素一条（像素坐标 + 落在哪个三角形 + 五个边函数值），
// 按「先 py 后 px」的扫描顺序；m_qlast 标出该四边形输出的最后一条。
//
// 算法逐位对齐 `sru/core/fill.py::_fill_quads` 的默认路径（rule="exact_interp"、
// dilate_q4=0、grazing_q4=0、silhouette_q4=0、clip=False）：
//   s1 = sign((x1-x0)*(y2-y0) - (y1-y0)*(x2-x0))     三角形 P0 P1 P2 的朝向
//   s2 = sign((x2-x0)*(y3-y0) - (y2-y0)*(x3-x0))     三角形 P0 P2 P3
//   !keep 或 (s1 == 0 且 s2 == 0) -> 整个四边形丢弃
//   padpx = pad > 0 ? (pad+8)/16 + 1 : 0               pad=1 时是 1 个像素
//   pxlo = ceil((minx-8)/16) - padpx，pxhi = floor((maxx-8)/16) + padpx（y 同理），
//   再裁到 [0, W-1] / [0, H-1]，范围为空则丢弃
//   像素中心 (xc, yc)，E(A,B) = (bx-ax)*(yc-ay) - (by-ay)*(xc-ax)：
//     inside(E, s, A, B)：v = s*E；dx = bx-ax；dy = by-ay；
//       inc = (dy > 0) || (dy == 0 && dx < 0)
//       in  = (v > 0) || (v == 0 && inc)；pad > 0 时再加 v >= -pad*(|dx|+|dy|)
//     t1 = in(e01,s1,P0,P1) && in(e12,s1,P1,P2) && in(-ed,s1,P2,P0) && s1 != 0
//     t2 = in(ed, s2,P0,P2) && in(e23,s2,P2,P3) && in(e30,s2,P3,P0) && s2 != 0
//     t1 || t2 时输出该像素；m_t1 = t1（下一个任务的属性插值用第一个三角形）。
//
// 位宽：坐标 XW=20 位有符号（Q4）-> 坐标差 21 位 -> 乘积 42 位 -> 边函数 43 位以内；
// 端口 EW=44 留一位余量。|dx|+|dy| < 2^22，pad <= 15，所以 pad*(|dx|+|dy|) < 2^26，
// 用 26 位无符号。扫描阶段只有加、减、比较，没有乘法器。
//
// 结构（一个四边形一条，II 不保证 1；先求对，不求快）：
//   ST_IDLE  收四边形，锁存坐标与 tag / keep / pad
//   ST_B0    坐标差、包围盒、每条边的 (dx, dy, inc, |dx|+|dy|, dx*16, dy*16)
//   ST_B1    四个朝向乘积（21x21 有符号，各占一级寄存器）
//   ST_B2    s1 / s2（sign），两个都退化则丢弃
//   ST_EI    五条边的初值：每条 2 个 21x21 乘积（一级）-> 差（一级）；同时算
//            pad*(|dx|+|dy|)（4x22，一级）
//   ST_SCAN  每拍一个候选像素；边函数增量更新（px+1：E -= dy*16；换行：
//            E = 行首 + dx*16 再回到 pxlo），扫描阶段没有乘法器
//   ST_LAST  把最后一个被覆盖像素送出并标 m_qlast
//   ST_DRAIN 等下游收下最后一条，再回 ST_IDLE
// 一个四边形的拍数约 14 + 候选像素数 + 输入流空拍 / 下游反压的停顿。
// 乘法器共 7 个：4 个 21x21 有符号（两个朝向），2 个 21x21（边初值，逐条复用），
// 1 个 4x22 无符号（pad*(|dx|+|dy|)，逐条复用）；扫描阶段没有乘法器。
//
// m_qlast 用「延迟一拍」实现：被覆盖像素先进 pend，下一个被覆盖像素出现时把上一个送进
// out（qlast=0）；扫描结束时把 pend 送进 out（qlast=1）。out / pend 两级都有 valid，
// m_valid 直接来自寄存器，不组合依赖 m_ready。同步高有效复位；数据寄存器不复位。
module sru_quad_raster #(parameter int TW = 32, parameter int XW = 20, parameter int EW = 44) (
    input  wire logic                   clk,
    input  wire logic                   rst,
    // 准静态
    input  wire logic [11:0]            cam_width,
    input  wire logic [11:0]            cam_height,
    // 上游：每个四边形一条
    input  wire logic                   s_valid,
    output logic                        s_ready,
    input  wire logic [TW-1:0]          s_tag,
    input  wire logic                   s_keep,       // 四个角点深度都有效
    input  wire logic [3:0]             s_pad,        // Q4 外扩量（0 或 1）
    input  wire logic [4*XW-1:0]        s_x,          // x[i] 在 [i*XW +: XW]，XW 位有符号 Q4
    input  wire logic [4*XW-1:0]        s_y,
    // 下游：每个被覆盖的像素一条
    output logic                        m_valid,
    input  wire logic                   m_ready,
    output logic [TW-1:0]               m_tag,
    output logic [11:0]                 m_px,
    output logic [11:0]                 m_py,
    output logic                        m_t1,
    output logic signed [1:0]           m_s1,
    output logic signed [1:0]           m_s2,
    output logic signed [EW-1:0]        m_e01,
    output logic signed [EW-1:0]        m_e12,
    output logic signed [EW-1:0]        m_e23,
    output logic signed [EW-1:0]        m_e30,
    output logic signed [EW-1:0]        m_ed,
    output logic                        m_qlast
);

    // ---------------------------------------------------------------- 位宽
    localparam int BW  = XW + 1;      // 21：坐标差（Q4 有符号）
    localparam int PW  = 2 * BW;      // 42：两个坐标差的乘积（有符号）
    localparam int LW  = BW + 1;      // 22：|dx|+|dy|（无符号）
    localparam int PPW = LW + 4;      // 26：pad*(|dx|+|dy|)，pad <= 15（无符号）
    localparam int DW  = BW + 4;      // 25：dx*16 / dy*16（有符号）

    // ---------------------------------------------------------------- 锁存的输入
    logic signed [XW-1:0] cx [4];     // 四个角点屏幕坐标（Q4）
    logic signed [XW-1:0] cy [4];
    logic [TW-1:0] tag_r;
    logic          keep_r;
    logic [3:0]    pad_r;
    logic          padpos;            // pad > 0（inside 的外扩项才生效）

    // ---------------------------------------------------------------- 坐标差（B0 组合）
    wire logic signed [BW-1:0] d10x = cx[1] - cx[0];
    wire logic signed [BW-1:0] d10y = cy[1] - cy[0];
    wire logic signed [BW-1:0] d21x = cx[2] - cx[1];
    wire logic signed [BW-1:0] d21y = cy[2] - cy[1];
    wire logic signed [BW-1:0] d32x = cx[3] - cx[2];
    wire logic signed [BW-1:0] d32y = cy[3] - cy[2];
    wire logic signed [BW-1:0] d03x = cx[0] - cx[3];
    wire logic signed [BW-1:0] d03y = cy[0] - cy[3];
    wire logic signed [BW-1:0] d20x = cx[2] - cx[0];
    wire logic signed [BW-1:0] d20y = cy[2] - cy[0];
    wire logic signed [BW-1:0] d30x = cx[3] - cx[0];
    wire logic signed [BW-1:0] d30y = cy[3] - cy[0];

    // ---------------------------------------------------------------- 包围盒（B0 组合）
    function automatic logic signed [XW-1:0] min4(input logic signed [XW-1:0] a,
                                                  input logic signed [XW-1:0] b,
                                                  input logic signed [XW-1:0] c,
                                                  input logic signed [XW-1:0] d);
        logic signed [XW-1:0] m;
        m = a;
        if (b < m) m = b;
        if (c < m) m = c;
        if (d < m) m = d;
        return m;
    endfunction

    function automatic logic signed [XW-1:0] max4(input logic signed [XW-1:0] a,
                                                  input logic signed [XW-1:0] b,
                                                  input logic signed [XW-1:0] c,
                                                  input logic signed [XW-1:0] d);
        logic signed [XW-1:0] m;
        m = a;
        if (b > m) m = b;
        if (c > m) m = c;
        if (d > m) m = d;
        return m;
    endfunction

    wire logic signed [XW-1:0] mnx_w = min4(cx[0], cx[1], cx[2], cx[3]);
    wire logic signed [XW-1:0] mxx_w = max4(cx[0], cx[1], cx[2], cx[3]);
    wire logic signed [XW-1:0] mny_w = min4(cy[0], cy[1], cy[2], cy[3]);
    wire logic signed [XW-1:0] mxy_w = max4(cy[0], cy[1], cy[2], cy[3]);

    wire logic signed [BW-1:0] mnx_e = {{(BW-XW){mnx_w[XW-1]}}, mnx_w};
    wire logic signed [BW-1:0] mxx_e = {{(BW-XW){mxx_w[XW-1]}}, mxx_w};
    wire logic signed [BW-1:0] mny_e = {{(BW-XW){mny_w[XW-1]}}, mny_w};
    wire logic signed [BW-1:0] mxy_e = {{(BW-XW){mxy_w[XW-1]}}, mxy_w};

    // padpx = pad > 0 ? (pad+8)/16 + 1 : 0
    wire logic [1:0] padpx_w = (pad_r != 4'd0)
        ? ((({1'b0, pad_r} + 5'd8) >> 4) + 2'd1) : 2'd0;
    wire logic signed [BW-1:0] padv_w = {{(BW-2){1'b0}}, padpx_w};

    // ceil((min-8)/16) = (min+7) >>> 4；floor((max-8)/16) = (max-8) >>> 4。
    wire logic signed [BW-1:0] pxlo_t = ((mnx_e + 21'sd7) >>> 4) - padv_w;
    wire logic signed [BW-1:0] pxhi_t = ((mxx_e - 21'sd8) >>> 4) + padv_w;
    wire logic signed [BW-1:0] pylo_t = ((mny_e + 21'sd7) >>> 4) - padv_w;
    wire logic signed [BW-1:0] pyhi_t = ((mxy_e - 21'sd8) >>> 4) + padv_w;

    wire logic signed [BW-1:0] lastw_w =
        $signed({{(BW-12){1'b0}}, cam_width}) - 21'sd1;
    wire logic signed [BW-1:0] lasth_w =
        $signed({{(BW-12){1'b0}}, cam_height}) - 21'sd1;

    wire logic signed [BW-1:0] pxlo_w = (pxlo_t < 0) ? 21'sd0 : pxlo_t;
    wire logic signed [BW-1:0] pylo_w = (pylo_t < 0) ? 21'sd0 : pylo_t;
    wire logic signed [BW-1:0] pxhi_w = (pxhi_t > lastw_w) ? lastw_w : pxhi_t;
    wire logic signed [BW-1:0] pyhi_w = (pyhi_t > lasth_w) ? lasth_w : pyhi_t;
    wire logic box_empty_w = (pxhi_w < pxlo_w) || (pyhi_w < pylo_w);

    // ---------------------------------------------------------------- 边的描述（B0 组合）
    // k = 0: P0->P1 (e01)，1: P1->P2 (e12)，2: P2->P3 (e23)，3: P3->P0 (e30)，
    // 4: P0->P2 (ed)。t1 的第三条边是 -ed（P2->P0），方向与 inc 单独算。
    wire logic signed [BW-1:0] dw_dx [5];
    wire logic signed [BW-1:0] dw_dy [5];
    wire logic [LW-1:0]        dw_l1 [5];
    wire logic                 dw_inc [5];

    assign dw_dx[0] = d10x;
    assign dw_dy[0] = d10y;
    assign dw_dx[1] = d21x;
    assign dw_dy[1] = d21y;
    assign dw_dx[2] = d32x;
    assign dw_dy[2] = d32y;
    assign dw_dx[3] = d03x;
    assign dw_dy[3] = d03y;
    assign dw_dx[4] = d20x;
    assign dw_dy[4] = d20y;

    // A 点（边的起点）：P0, P1, P2, P3, P0。
    wire logic signed [BW-1:0] dw_ax [5];
    wire logic signed [BW-1:0] dw_ay [5];
    assign dw_ax[0] = cx[0];
    assign dw_ay[0] = cy[0];
    assign dw_ax[1] = cx[1];
    assign dw_ay[1] = cy[1];
    assign dw_ax[2] = cx[2];
    assign dw_ay[2] = cy[2];
    assign dw_ax[3] = cx[3];
    assign dw_ay[3] = cy[3];
    assign dw_ax[4] = cx[0];
    assign dw_ay[4] = cy[0];

    genvar gk;
    generate
        for (gk = 0; gk < 5; gk++) begin : g_edge_desc
            wire logic [BW-1:0] adx;
            wire logic [BW-1:0] ady;
            assign adx = dw_dx[gk][BW-1] ? (~dw_dx[gk] + 1'b1) : dw_dx[gk];
            assign ady = dw_dy[gk][BW-1] ? (~dw_dy[gk] + 1'b1) : dw_dy[gk];
            assign dw_l1[gk]  = {1'b0, adx} + {1'b0, ady};
            assign dw_inc[gk] = (dw_dy[gk] > 0)
                             || ((dw_dy[gk] == 0) && (dw_dx[gk] < 0));
        end
    endgenerate

    // t1 的第三条边是 -ed（P2->P0）：dx = -d20x、dy = -d20y 的含边界标志。
    wire logic dw_incn4 = (dw_dy[4] < 0) || ((dw_dy[4] == 0) && (dw_dx[4] > 0));

    // ---------------------------------------------------------------- 建立阶段的寄存器
    logic signed [BW-1:0] e_dx [5];
    logic signed [BW-1:0] e_dy [5];
    logic [LW-1:0]        e_l1 [5];
    logic [4:0]           e_inc;          // bit k
    logic                 e_incn4;
    logic signed [DW-1:0] e_dx16 [5];     // dx*16（换行用）
    logic signed [DW-1:0] e_dy16 [5];     // dy*16（同一行内每像素用）
    logic signed [BW-1:0] d30x_r, d30y_r;
    logic signed [BW-1:0] bpxlo, bpxhi, bpylo, bpyhi;

    // 四象限积（s1 / s2）：21x21 有符号 -> 42 位，各自一级寄存器。
    logic signed [PW-1:0] p1a, p1b, p2a, p2b;
    wire logic signed [EW-1:0] sd1 = p1a - p1b;
    wire logic signed [EW-1:0] sd2 = p2a - p2b;

    logic signed [1:0] s1_r, s2_r;

    function automatic logic signed [1:0] sgn(input logic signed [EW-1:0] v);
        if (v > 0) return 2'sd1;
        if (v < 0) return -2'sd1;
        return 2'sd0;
    endfunction

    // 边初值：dx*(yc-ay) - dy*(xc-ax)，两个乘积一级、差一级。
    logic signed [PW-1:0] ea_p, eb_p;
    logic [PPW-1:0]       padp_p;
    logic signed [EW-1:0] e_init [5];
    logic [PPW-1:0]       e_pad [5];
    logic [2:0]           bk;             // ST_EI 的 0..6

    wire logic signed [BW-1:0] sxc_w = (bpxlo <<< 4) + 21'sd8;
    wire logic signed [BW-1:0] syc_w = (bpylo <<< 4) + 21'sd8;

    // ---------------------------------------------------------------- 扫描
    logic signed [EW-1:0] e_cur [5];      // 当前像素处的五个边函数
    logic signed [EW-1:0] e_row [5];      // 本行 pxlo 处的值（换行时 + dx*16）
    logic signed [BW-1:0] px_cur, py_cur;

    // pad*(|dx|+|dy|) 的 44 位有符号形式（寄存器里的无符号值零扩展到正数）。
    wire logic signed [EW-1:0] pl1_0 = {{(EW-PPW){1'b0}}, e_pad[0]};
    wire logic signed [EW-1:0] pl1_1 = {{(EW-PPW){1'b0}}, e_pad[1]};
    wire logic signed [EW-1:0] pl1_2 = {{(EW-PPW){1'b0}}, e_pad[2]};
    wire logic signed [EW-1:0] pl1_3 = {{(EW-PPW){1'b0}}, e_pad[3]};
    wire logic signed [EW-1:0] pl1_4 = {{(EW-PPW){1'b0}}, e_pad[4]};

    function automatic logic signed [EW-1:0] sscale(input logic signed [1:0] s,
                                                    input logic signed [EW-1:0] e);
        if (s == 2'sd1) return e;
        if (s == -2'sd1) return -e;
        return '0;
    endfunction

    function automatic logic inside_f(input logic signed [EW-1:0] v,
                                      input logic inc_b,
                                      input logic signed [EW-1:0] padl1);
        logic r;
        r = (v > 0) || ((v == 0) && inc_b);
        if (padpos) r = r || (v >= -padl1);
        inside_f = r;
    endfunction

    wire logic signed [EW-1:0] v01 = sscale(s1_r, e_cur[0]);
    wire logic signed [EW-1:0] v12 = sscale(s1_r, e_cur[1]);
    wire logic signed [EW-1:0] vmd = sscale(s1_r, -e_cur[4]);   // -ed（P2->P0）
    wire logic signed [EW-1:0] vd2 = sscale(s2_r, e_cur[4]);
    wire logic signed [EW-1:0] v23 = sscale(s2_r, e_cur[2]);
    wire logic signed [EW-1:0] v30 = sscale(s2_r, e_cur[3]);

    wire logic t1_w = inside_f(v01, e_inc[0], pl1_0)
                   && inside_f(v12, e_inc[1], pl1_1)
                   && inside_f(vmd, e_incn4,   pl1_4)
                   && (s1_r != 2'sd0);
    wire logic t2_w = inside_f(vd2, e_inc[4], pl1_4)
                   && inside_f(v23, e_inc[2], pl1_2)
                   && inside_f(v30, e_inc[3], pl1_3)
                   && (s2_r != 2'sd0);
    wire logic covered_w = t1_w || t2_w;

    // ---------------------------------------------------------------- 输出（两级寄存器）
    logic              out_valid, out_qlast;
    logic              pend_valid;
    logic [TW-1:0]     out_tag, pend_tag;
    logic [11:0]       out_px, out_py, pend_px, pend_py;
    logic              out_t1, pend_t1;
    logic signed [1:0] out_s1, out_s2, pend_s1, pend_s2;
    logic signed [EW-1:0] out_e [5];
    logic signed [EW-1:0] pend_e [5];

    assign m_valid = out_valid;
    assign m_qlast = out_qlast;
    assign m_tag   = out_tag;
    assign m_px    = out_px;
    assign m_py    = out_py;
    assign m_t1    = out_t1;
    assign m_s1    = out_s1;
    assign m_s2    = out_s2;
    assign m_e01   = out_e[0];
    assign m_e12   = out_e[1];
    assign m_e23   = out_e[2];
    assign m_e30   = out_e[3];
    assign m_ed    = out_e[4];

    // out 有一个空位（没 valid 或被下游收下）才把 pend 往前挪。
    wire logic out_free_w = !out_valid || m_ready;
    wire logic stall_w   = covered_w && pend_valid && !out_free_w;

    // ---------------------------------------------------------------- 状态机
    localparam logic [3:0]
        ST_IDLE  = 4'd0,
        ST_B0    = 4'd1,
        ST_B1    = 4'd2,
        ST_B2    = 4'd3,
        ST_EI    = 4'd4,
        ST_SCAN  = 4'd5,
        ST_LAST  = 4'd6,
        ST_DRAIN = 4'd7;

    logic [3:0] state;

    assign s_ready = !rst && (state == ST_IDLE);

    // 扫描结束这一拍被覆盖（或被覆盖过）就把 pend 作为最后一条送出。
    wire logic pend_next_w = covered_w ? 1'b1 : pend_valid;

    always_ff @(posedge clk) begin
        if (rst) begin
            state      <= ST_IDLE;
            out_valid  <= 1'b0;
            out_qlast  <= 1'b0;
            pend_valid <= 1'b0;
            bk         <= 3'd0;
            s1_r       <= 2'sd0;
            s2_r       <= 2'sd0;
        end else begin
            case (state)
                ST_IDLE: begin
                    if (s_valid) begin
                        for (int i = 0; i < 4; i++) begin
                            cx[i] <= $signed(s_x[i*XW +: XW]);
                            cy[i] <= $signed(s_y[i*XW +: XW]);
                        end
                        tag_r  <= s_tag;
                        keep_r <= s_keep;
                        pad_r  <= s_pad;
                        state  <= ST_B0;
                    end
                end

                ST_B0: begin
                    for (int k = 0; k < 5; k++) begin
                        e_dx[k]   <= dw_dx[k];
                        e_dy[k]   <= dw_dy[k];
                        e_l1[k]   <= dw_l1[k];
                        e_dx16[k] <= {dw_dx[k], 4'b0000};
                        e_dy16[k] <= {dw_dy[k], 4'b0000};
                        e_inc[k]  <= dw_inc[k];
                    end
                    e_incn4 <= dw_incn4;
                    d30x_r  <= d30x;
                    d30y_r  <= d30y;
                    bpxlo   <= pxlo_w;
                    bpxhi   <= pxhi_w;
                    bpylo   <= pylo_w;
                    bpyhi   <= pyhi_w;
                    padpos  <= (s_pad != 4'd0);
                    if (!keep_r || box_empty_w) begin
                        state <= ST_IDLE;
                    end else begin
                        state <= ST_B1;
                    end
                end

                ST_B1: begin
                    p1a <= e_dx[0] * e_dy[4];     // d10x * d20y
                    p1b <= e_dy[0] * e_dx[4];     // d10y * d20x
                    p2a <= e_dx[4] * d30y_r;      // d20x * d30y
                    p2b <= e_dy[4] * d30x_r;      // d20y * d30x
                    state <= ST_B2;
                end

                ST_B2: begin
                    s1_r <= sgn(sd1);
                    s2_r <= sgn(sd2);
                    if ((sd1 == '0) && (sd2 == '0)) begin
                        state <= ST_IDLE;         // 两个三角形都退化
                    end else begin
                        bk    <= 3'd0;
                        state <= ST_EI;
                    end
                end

                ST_EI: begin
                    // 登记上一条边的初值（乘积 -> 差）与外扩阈值
                    if ((bk > 3'd0) && (bk <= 3'd5)) begin
                        e_init[bk-3'd1] <= ea_p - eb_p;
                        e_pad[bk-3'd1]  <= padp_p;
                    end
                    if (bk < 3'd5) begin
                        // 21x21 有符号乘积；pad（4 位）x |dx|+|dy|（22 位）
                        ea_p   <= e_dx[bk] * (syc_w - dw_ay[bk]);
                        eb_p   <= e_dy[bk] * (sxc_w - dw_ax[bk]);
                        padp_p <= pad_r * e_l1[bk];
                        bk     <= bk + 3'd1;
                    end else if (bk == 3'd5) begin
                        bk    <= 3'd6;
                    end else begin
                        // 五条边都算完了：装进扫描寄存器
                        for (int k = 0; k < 5; k++) begin
                            e_cur[k] <= e_init[k];
                            e_row[k] <= e_init[k];
                        end
                        px_cur <= bpxlo;
                        py_cur <= bpylo;
                        state  <= ST_SCAN;
                    end
                end

                ST_SCAN: begin
                    // 下游收下了就清 out（后面如果同拍补一条，以补的为准）
                    if (out_valid && m_ready) out_valid <= 1'b0;

                    if (!stall_w) begin
                        if (covered_w) begin
                            if (pend_valid) begin
                                // 上一个被覆盖像素确定后面还有，qlast = 0
                                out_valid <= 1'b1;
                                out_qlast <= 1'b0;
                                out_tag   <= pend_tag;
                                out_px    <= pend_px;
                                out_py    <= pend_py;
                                out_t1    <= pend_t1;
                                out_s1    <= pend_s1;
                                out_s2    <= pend_s2;
                                for (int k = 0; k < 5; k++) out_e[k] <= pend_e[k];
                            end
                            pend_valid <= 1'b1;
                            pend_tag   <= tag_r;
                            pend_px    <= px_cur[11:0];
                            pend_py    <= py_cur[11:0];
                            pend_t1    <= t1_w;
                            pend_s1    <= s1_r;
                            pend_s2    <= s2_r;
                            for (int k = 0; k < 5; k++) pend_e[k] <= e_cur[k];
                        end

                        if (px_cur == bpxhi) begin
                            if (py_cur == bpyhi) begin
                                state <= pend_next_w ? ST_LAST : ST_DRAIN;
                            end else begin
                                py_cur <= py_cur + 21'sd1;
                                px_cur <= bpxlo;
                                for (int k = 0; k < 5; k++) begin
                                    e_cur[k] <= e_row[k] + e_dx16[k];
                                    e_row[k] <= e_row[k] + e_dx16[k];
                                end
                            end
                        end else begin
                            px_cur <= px_cur + 21'sd1;
                            for (int k = 0; k < 5; k++) e_cur[k] <= e_cur[k] - e_dy16[k];
                        end
                    end
                end

                ST_LAST: begin
                    // pend 一定是这个四边形最后一个被覆盖像素
                    if (out_free_w) begin
                        out_valid <= 1'b1;
                        out_qlast <= 1'b1;
                        out_tag   <= pend_tag;
                        out_px    <= pend_px;
                        out_py    <= pend_py;
                        out_t1    <= pend_t1;
                        out_s1    <= pend_s1;
                        out_s2    <= pend_s2;
                        for (int k = 0; k < 5; k++) out_e[k] <= pend_e[k];
                        pend_valid <= 1'b0;
                        state      <= ST_DRAIN;
                    end
                end

                ST_DRAIN: begin
                    if (!out_valid) begin
                        state <= ST_IDLE;
                    end else if (m_ready) begin
                        out_valid <= 1'b0;
                        state     <= ST_IDLE;
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
`default_nettype wire
