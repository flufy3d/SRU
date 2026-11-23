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
// 结构（一个四边形一条，II 不保证 1；先求对，不求快）。每一处宽运算单独占一拍，
// 两个寄存器之间只有一层 21–44 位的加 / 减 / 比较或一个乘法器；扫描阶段每拍一个
// 候选像素，行内步进仍然是一拍一个。
//   ST_IDLE  收四边形，锁存坐标与 tag / keep / pad（s_ready 只在 idle 为高）
//   ST_D0    10 个坐标差（21 位减）+ pad+8
//   ST_D1    包围盒第 1 层（4 个坐标两两取 min / max）+ 每条边的 |dx|、|dy|
//            + 四个朝向乘积（21x21 有符号，各进一个乘法器）+ padpx
//   ST_D2    包围盒第 2 层（两个 min / max）+ 每条边的 |dx|+|dy|、inc
//            + 两个朝向乘积相减 + 夹取用的常数偏移（7-padpx*16、padpx*16-8）
//   ST_D3    ceil / floor 到像素格（min/max 加偏移再右移 4，一层加）；s1 / s2 = sign
//   ST_D4    夹到 [0, W-1] / [0, H-1]；空包围盒 / 退化 / !keep 的直接丢弃；
//            否则把边的描述装进扫描寄存器（dx、dy、|dx|+|dy|、inc、dx*16）
//   ST_EI    五条边的初值 D42 = dx*(yc-ay) - dy*(xc-ax)：第 0 拍算 5 组被减数
//            （syc-ay、sxc-ax），第 1..5 拍每条边两个 21x21 乘法（乘 pad 复用同一拍），
//            第 6 拍减出初值并装载扫描寄存器
//   ST_SCAN  每拍一个候选像素；SA 一级算六个「在内部」判定位，SB 一级合成 t1 / t2 /
//            是否被覆盖；边函数增量更新（px+1：E -= dy*16；换行：E = 行首 + dx*16）
//   ST_SDRAIN 扫描发完最后一条像素后把 SA / SB 排空；排空同一拍若 pend 里还有最后
//            一个被覆盖像素，直接送出并标 m_qlast
//   ST_DRAIN 等下游收下最后一条，再回 ST_IDLE
// 一个四边形的拍数约 12 + 候选像素数 + 输入流空拍 / 下游反压的停顿。
//
// 夹到屏幕用的是「把偏移并进那一层加」的办法：ceil((min-8)/16) - padpx
// = (min + 7 - 16*padpx) >> 4，frac((max-8)/16) + padpx = (max + 16*padpx - 8) >> 4，
// 16*padpx 只跟 pad 有关，在 ST_D2 就算好，所以包围盒到像素格只花一层 21 位加。
// 乘法器共 7 个：4 个 21x21 有符号（朝向），2 个 21x21（边初值，逐条复用），
// 1 个 4x22 无符号（pad*(|dx|+|dy|)，逐条复用）；扫描阶段没有乘法器。
//
// 「在内部」判定用一个比较加一个二选一：s = ±1 时不需要先算 v = s*E，而是把比较的
// 对象按 s 换掉（s = 1 时是 E 与 0 / -padl1 比，s = -1 时是 E 与 0 / +padl1 比），
// 所以 e_cur 到判定位之间没有一级 44 位取反。反向的那条边（P2->P0）把 s1 取反即可。
//
// m_qlast 用「延迟一拍」实现：被覆盖像素先进 pend，下一个被覆盖像素出现时把上一个送进
// out（qlast=0）；扫描结束时把 pend 送进 out（qlast=1）。out / pend 两级都有 valid，
// m_valid 直接来自寄存器，不组合依赖 m_ready。s1 / s2 / tag 在一个四边形里是常数，
// 不跟着 SA / SB 走，直接从四边形寄存器取。同步高有效复位；数据寄存器不复位。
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
    logic [TW-1:0]        tag_r;
    logic                 keep_r;
    logic [3:0]           pad_r;

    // ---------------------------------------------------------------- D0：坐标差
    // k = 0: P0->P1 (e01)，1: P1->P2 (e12)，2: P2->P3 (e23)，3: P3->P0 (e30)，
    // 4: P0->P2 (ed)。t1 的第三条边是 -ed（P2->P0），用 s1 取反表示。
    logic signed [BW-1:0] dx_r [5];
    logic signed [BW-1:0] dy_r [5];
    logic signed [BW-1:0] d30x_r, d30y_r;
    logic [4:0]           psum_r;     // pad + 8

    // ---------------------------------------------------------------- D1：包围盒第 1 层、|dx|/|dy|、朝向乘积
    logic signed [XW-1:0] mn2x_r [2], mx2x_r [2];
    logic signed [XW-1:0] mn2y_r [2], mx2y_r [2];
    logic [BW-1:0]        adx_r [5];
    logic [BW-1:0]        ady_r [5];
    logic signed [PW-1:0] p1a_r, p1b_r, p2a_r, p2b_r;
    logic [1:0]           padv_r;      // pad > 0 ? (pad+8)/16 + 1 : 0

    // ---------------------------------------------------------------- D2：包围盒第 2 层、边长、朝向差
    logic signed [XW-1:0] mnx_r, mxx_r, mny_r, mxy_r;
    logic [LW-1:0]        l1_r [5];
    logic [4:0]           inc_r;
    logic                 incn4_r;
    logic signed [EW-1:0] sd1_r, sd2_r;
    logic signed [BW-1:0] pofflo_r, poffhi_r;   // 7 - 16*padpx、16*padpx - 8

    // ---------------------------------------------------------------- D3：像素格、s1 / s2
    logic signed [BW-1:0] ulx_r, uhx_r, uly_r, uhy_r;
    logic signed [1:0]    s1_r, s2_r;

    // ---------------------------------------------------------------- 扫描阶段
    logic signed [BW-1:0] bpxlo, bpxhi, bpylo, bpyhi;
    logic signed [BW-1:0] sxc_r, syc_r;      // 第一个像素的中心（Q4）
    logic                 padpos_r;
    logic signed [BW-1:0] e_dx [5];
    logic signed [BW-1:0] e_dy [5];
    logic [LW-1:0]        e_l1 [5];
    logic [4:0]           e_inc;
    logic                 e_incn4;
    logic signed [DW-1:0] e_dx16 [5];        // dx*16（换行用）
    logic signed [DW-1:0] e_dy16 [5];        // dy*16（同一行内每像素用）
    logic signed [EW-1:0] e_padl [5];        // +pad*(|dx|+|dy|)
    logic signed [EW-1:0] e_padn [5];        // -pad*(|dx|+|dy|)

    // EI 的中间寄存器
    logic signed [BW-1:0] ayd_r [5];         // yc - ay
    logic signed [BW-1:0] axd_r [5];         // xc - ax
    logic signed [PW-1:0] eap_r [5];
    logic signed [PW-1:0] ebp_r [5];
    logic [PPW-1:0]       padp_r [5];
    logic [2:0]           ei_cnt;

    // 当前像素的边函数与行首值
    logic signed [EW-1:0] e_cur [5];
    logic signed [EW-1:0] e_row [5];
    logic signed [BW-1:0] px_cur, py_cur;

    // SA：六个「在内部」判定位
    logic                 sa_valid;
    logic [11:0]          sa_px, sa_py;
    logic signed [EW-1:0] sa_e [5];
    logic [5:0]           sa_in;

    // SB：t1 / t2 / 是否覆盖
    logic                 sb_valid, sb_covered, sb_t1;
    logic [11:0]          sb_px, sb_py;
    logic signed [EW-1:0] sb_e [5];

    // ---------------------------------------------------------------- 输出（两级寄存器）
    logic              out_valid, out_qlast, out_t1_q;
    logic              pend_valid, pend_t1;
    logic [11:0]       out_px, out_py, pend_px, pend_py;
    logic signed [EW-1:0] out_e [5];
    logic signed [EW-1:0] pend_e [5];

    assign m_valid = out_valid;
    assign m_qlast = out_qlast;
    assign m_tag   = tag_r;
    assign m_px    = out_px;
    assign m_py    = out_py;
    assign m_t1    = out_t1_q;
    assign m_s1    = s1_r;
    assign m_s2    = s2_r;
    assign m_e01   = out_e[0];
    assign m_e12   = out_e[1];
    assign m_e23   = out_e[2];
    assign m_e30   = out_e[3];
    assign m_ed    = out_e[4];

    // ---------------------------------------------------------------- 组合：坐标差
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

    // padpx = pad > 0 ? (pad+8)/16 + 1 : 0；psum 在 D0 算好，这里只剩一层加与选择
    wire logic [1:0] padpx_w = (psum_r != 5'd8) ? ((psum_r >> 4) + 2'd1) : 2'd0;

    // ---------------------------------------------------------------- 组合：包围盒第 1、2 层
    function automatic logic signed [XW-1:0] min2(input logic signed [XW-1:0] a,
                                                  input logic signed [XW-1:0] b);
        return (b < a) ? b : a;
    endfunction

    function automatic logic signed [XW-1:0] max2(input logic signed [XW-1:0] a,
                                                  input logic signed [XW-1:0] b);
        return (b > a) ? b : a;
    endfunction

    // ---------------------------------------------------------------- 组合：边的描述
    // |dx| / |dy|（D1 用，一层取反加选择）与 inc（D2 用，一层比较）
    wire logic [BW-1:0] adx_w [5];
    wire logic [BW-1:0] ady_w [5];
    wire logic          inc_w [5];
    genvar gk;
    generate
        for (gk = 0; gk < 5; gk++) begin : g_edge_desc
            assign adx_w[gk] = dx_r[gk][BW-1] ? (~dx_r[gk] + 1'b1) : dx_r[gk];
            assign ady_w[gk] = dy_r[gk][BW-1] ? (~dy_r[gk] + 1'b1) : dy_r[gk];
            assign inc_w[gk] = (dy_r[gk] > 0)
                            || ((dy_r[gk] == 0) && (dx_r[gk] < 0));
        end
    endgenerate

    // t1 的第三条边是 -ed（P2->P0）：dy = -d20y、dx = -d20x 的含边界标志。
    wire logic incn4_w = (dy_r[4] < 0) || ((dy_r[4] == 0) && (dx_r[4] > 0));

    // 算术右移 4（函数里做，避免 >>> 被无符号上下文带成逻辑右移）
    function automatic logic signed [BW-1:0] shr4(input logic signed [BW-1:0] v);
        logic signed [BW-1:0] r;
        r = v >>> 4;
        return r;
    endfunction

    // sign(v)：2 位有符号（一级比较）
    function automatic logic signed [1:0] sgn(input logic signed [EW-1:0] v);
        if (v > 0) return 2'sd1;
        if (v < 0) return -2'sd1;
        return 2'sd0;
    endfunction

    // ---------------------------------------------------------------- 组合：像素格与夹取
    // 注意：>>> 的左操作数是「上下文决定」的，混进无符号表达式会退化成逻辑右移，
    // 所以移位先单独算成有符号的线（D3 里用 <<< 前也一样要小心）。
    wire logic signed [BW-1:0] ulx_s = ulx_r;      // 已经是像素格（未夹）
    wire logic signed [BW-1:0] uhx_s = uhx_r;
    wire logic signed [BW-1:0] uly_s = uly_r;
    wire logic signed [BW-1:0] uhy_s = uhy_r;

    wire logic signed [BW-1:0] pxlo_w = (ulx_s < 0) ? 21'sd0 : ulx_s;
    wire logic signed [BW-1:0] pylo_w = (uly_s < 0) ? 21'sd0 : uly_s;
    wire logic signed [BW-1:0] lastw_w = $signed({{(BW-12){1'b0}}, cam_width}) - 21'sd1;
    wire logic signed [BW-1:0] lasth_w = $signed({{(BW-12){1'b0}}, cam_height}) - 21'sd1;
    wire logic signed [BW-1:0] pxhi_w = (uhx_s > lastw_w) ? lastw_w : uhx_s;
    wire logic signed [BW-1:0] pyhi_w = (uhy_s > lasth_w) ? lasth_w : uhy_s;
    // 空包围盒直接从「未夹」的值判，与 pxhi_c < pxlo_c 等价（省掉夹取后面那一层比较）
    wire logic box_empty_w = (uhx_s < ulx_s) || (uhx_s < 21'sd0)
                          || (ulx_s > lastw_w)
                          || (uhy_s < uly_s) || (uhy_s < 21'sd0)
                          || (uly_s > lasth_w);
    wire logic drop_w = !keep_r || box_empty_w || ((s1_r == 2'sd0) && (s2_r == 2'sd0));

    // ---------------------------------------------------------------- 组合：在内部（比较 + 二选一）
    // v = s*E；s = 1 时判 E > 0 / E >= -padl1，s = -1 时判 E < 0 / E <= +padl1。
    function automatic logic inside_s(input logic signed [1:0] s,
                                      input logic signed [EW-1:0] e,
                                      input logic inc_b,
                                      input logic signed [EW-1:0] padn,
                                      input logic signed [EW-1:0] padp,
                                      input logic padpos);
        if (s == 2'sd1) begin
            return (e > 0) || ((e == 0) && inc_b) || (padpos && (e >= padn));
        end else if (s == -2'sd1) begin
            return (e < 0) || ((e == 0) && inc_b) || (padpos && (e <= padp));
        end else begin
            return 1'b0;
        end
    endfunction

    wire logic [5:0] in_w;
    assign in_w[0] = inside_s(s1_r,  e_cur[0], e_inc[0], e_padn[0], e_padl[0], padpos_r);
    assign in_w[1] = inside_s(s1_r,  e_cur[1], e_inc[1], e_padn[1], e_padl[1], padpos_r);
    assign in_w[2] = inside_s(-s1_r, e_cur[4], e_incn4,  e_padn[4], e_padl[4], padpos_r);
    assign in_w[3] = inside_s(s2_r,  e_cur[4], e_inc[4], e_padn[4], e_padl[4], padpos_r);
    assign in_w[4] = inside_s(s2_r,  e_cur[2], e_inc[2], e_padn[2], e_padl[2], padpos_r);
    assign in_w[5] = inside_s(s2_r,  e_cur[3], e_inc[3], e_padn[3], e_padl[3], padpos_r);

    wire logic t1_w = sa_in[0] && sa_in[1] && sa_in[2] && (s1_r != 2'sd0);
    wire logic t2_w = sa_in[3] && sa_in[4] && sa_in[5] && (s2_r != 2'sd0);
    wire logic cov_w = t1_w || t2_w;

    // ---------------------------------------------------------------- 输出 / 扫描控制
    wire logic out_free_w = !out_valid || m_ready;
    wire logic sb_hit_w   = sb_valid && sb_covered;
    wire logic adv_w      = !sb_hit_w || !pend_valid || out_free_w;

    // ---------------------------------------------------------------- 状态机
    localparam logic [3:0]
        ST_IDLE   = 4'd0,
        ST_D0     = 4'd1,
        ST_D1     = 4'd2,
        ST_D2     = 4'd3,
        ST_D3     = 4'd4,
        ST_D4     = 4'd5,
        ST_EI     = 4'd6,
        ST_SCAN   = 4'd7,
        ST_SDRAIN = 4'd8,
        ST_DRAIN  = 4'd9;

    logic [3:0] state;

    assign s_ready = !rst && (state == ST_IDLE);

    always_ff @(posedge clk) begin
        if (rst) begin
            state      <= ST_IDLE;
            out_valid  <= 1'b0;
            out_qlast  <= 1'b0;
            out_t1_q   <= 1'b0;
            pend_valid <= 1'b0;
            pend_t1    <= 1'b0;
            s1_r       <= 2'sd0;
            s2_r       <= 2'sd0;
            sa_valid   <= 1'b0;
            sb_valid   <= 1'b0;
            sb_covered <= 1'b0;
            sb_t1      <= 1'b0;
            padpos_r   <= 1'b0;
            ei_cnt     <= 3'd0;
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
                        state  <= ST_D0;
                    end
                end

                ST_D0: begin
                    dx_r[0] <= d10x;
                    dy_r[0] <= d10y;
                    dx_r[1] <= d21x;
                    dy_r[1] <= d21y;
                    dx_r[2] <= d32x;
                    dy_r[2] <= d32y;
                    dx_r[3] <= d03x;
                    dy_r[3] <= d03y;
                    dx_r[4] <= d20x;
                    dy_r[4] <= d20y;
                    d30x_r  <= d30x;
                    d30y_r  <= d30y;
                    psum_r  <= {1'b0, pad_r} + 5'd8;
                    state   <= ST_D1;
                end

                ST_D1: begin
                    mn2x_r[0] <= min2(cx[0], cx[1]);
                    mn2x_r[1] <= min2(cx[2], cx[3]);
                    mx2x_r[0] <= max2(cx[0], cx[1]);
                    mx2x_r[1] <= max2(cx[2], cx[3]);
                    mn2y_r[0] <= min2(cy[0], cy[1]);
                    mn2y_r[1] <= min2(cy[2], cy[3]);
                    mx2y_r[0] <= max2(cy[0], cy[1]);
                    mx2y_r[1] <= max2(cy[2], cy[3]);
                    for (int k = 0; k < 5; k++) begin
                        adx_r[k] <= adx_w[k];
                        ady_r[k] <= ady_w[k];
                    end
                    padv_r  <= padpx_w;
                    p1a_r   <= dx_r[0] * dy_r[4];     // d10x * d20y
                    p1b_r   <= dy_r[0] * dx_r[4];     // d10y * d20x
                    p2a_r   <= dx_r[4] * d30y_r;      // d20x * d30y
                    p2b_r   <= dy_r[4] * d30x_r;      // d20y * d30x
                    state   <= ST_D2;
                end

                ST_D2: begin
                    mnx_r <= min2(mn2x_r[0], mn2x_r[1]);
                    mxx_r <= max2(mx2x_r[0], mx2x_r[1]);
                    mny_r <= min2(mn2y_r[0], mn2y_r[1]);
                    mxy_r <= max2(mx2y_r[0], mx2y_r[1]);
                    for (int k = 0; k < 5; k++) begin
                        l1_r[k]  <= {1'b0, adx_r[k]} + {1'b0, ady_r[k]};
                        inc_r[k] <= inc_w[k];
                    end
                    incn4_r <= incn4_w;
                    sd1_r <= $signed({{(EW-PW){p1a_r[PW-1]}}, p1a_r})
                           - $signed({{(EW-PW){p1b_r[PW-1]}}, p1b_r});
                    sd2_r <= $signed({{(EW-PW){p2a_r[PW-1]}}, p2a_r})
                           - $signed({{(EW-PW){p2b_r[PW-1]}}, p2b_r});
                    // 把夹取用的偏移并进下一层加：min + (7-16pady) >> 4、max + (16pad-8) >> 4
                    pofflo_r <= 21'sd7 - $signed({1'b0, padv_r, 4'b0000});
                    poffhi_r <= $signed({1'b0, padv_r, 4'b0000}) - 21'sd8;
                    state <= ST_D3;
                end

                ST_D3: begin
                    ulx_r <= shr4(mnx_r + pofflo_r);
                    uhx_r <= shr4(mxx_r + poffhi_r);
                    uly_r <= shr4(mny_r + pofflo_r);
                    uhy_r <= shr4(mxy_r + poffhi_r);
                    s1_r  <= sgn(sd1_r);
                    s2_r  <= sgn(sd2_r);
                    state <= ST_D4;
                end

                ST_D4: begin
                    // 夹到屏幕、决定丢弃，同时把扫描要用的寄存器都装好
                    bpxlo <= pxlo_w;
                    bpxhi <= pxhi_w;
                    bpylo <= pylo_w;
                    bpyhi <= pyhi_w;
                    sxc_r <= (pxlo_w <<< 4) + 21'sd8;
                    syc_r <= (pylo_w <<< 4) + 21'sd8;
                    padpos_r <= (pad_r != 4'd0);
                    for (int k = 0; k < 5; k++) begin
                        e_dx[k]   <= dx_r[k];
                        e_dy[k]   <= dy_r[k];
                        e_l1[k]   <= l1_r[k];
                        e_inc[k]  <= inc_r[k];
                        e_dx16[k] <= {dx_r[k], 4'b0000};
                        e_dy16[k] <= {dy_r[k], 4'b0000};
                    end
                    e_incn4 <= incn4_r;
                    if (drop_w) begin
                        state <= ST_IDLE;
                    end else begin
                        ei_cnt <= 3'd0;
                        state  <= ST_EI;
                    end
                end

                ST_EI: begin
                    // 第 0 拍：五组被减数（yc-ay、xc-ax，各一层减）
                    if (ei_cnt == 3'd0) begin
                        // A 点（边的起点）：P0, P1, P2, P3, P0
                        ayd_r[0] <= syc_r - cy[0];
                        axd_r[0] <= sxc_r - cx[0];
                        ayd_r[1] <= syc_r - cy[1];
                        axd_r[1] <= sxc_r - cx[1];
                        ayd_r[2] <= syc_r - cy[2];
                        axd_r[2] <= sxc_r - cx[2];
                        ayd_r[3] <= syc_r - cy[3];
                        axd_r[3] <= sxc_r - cx[3];
                        ayd_r[4] <= syc_r - cy[0];
                        axd_r[4] <= sxc_r - cx[0];
                        ei_cnt <= 3'd1;
                    end else if (ei_cnt <= 3'd5) begin
                        // 第 1..5 拍：每条边两个 21x21 乘法（乘 pad 复用同一拍）
                        eap_r[ei_cnt - 3'd1]  <= e_dx[ei_cnt - 3'd1] * ayd_r[ei_cnt - 3'd1];
                        ebp_r[ei_cnt - 3'd1]  <= e_dy[ei_cnt - 3'd1] * axd_r[ei_cnt - 3'd1];
                        padp_r[ei_cnt - 3'd1] <= pad_r * e_l1[ei_cnt - 3'd1];
                        ei_cnt <= ei_cnt + 3'd1;
                    end else begin
                        // 第 6 拍：初值 = 两个乘积之差，装进扫描寄存器
                        for (int k = 0; k < 5; k++) begin
                            e_cur[k] <= eap_r[k] - ebp_r[k];
                            e_row[k] <= eap_r[k] - ebp_r[k];
                            e_padl[k] <= $signed({{(EW-PPW){1'b0}}, padp_r[k]});
                            e_padn[k] <= -$signed({{(EW-PPW){1'b0}}, padp_r[k]});
                        end
                        px_cur <= bpxlo;
                        py_cur <= bpylo;
                        state  <= ST_SCAN;
                    end
                end

                ST_SCAN: begin
                    if (out_valid && m_ready) out_valid <= 1'b0;
                    if (adv_w) begin
                        // SA / SB 两级流水前进，本拍发出的像素进 SA
                        sa_valid <= 1'b1;
                        sa_px    <= px_cur[11:0];
                        sa_py    <= py_cur[11:0];
                        sa_in    <= in_w;
                        for (int k = 0; k < 5; k++) sa_e[k] <= e_cur[k];

                        sb_valid   <= sa_valid;
                        sb_covered <= cov_w;
                        sb_t1      <= t1_w;
                        sb_px      <= sa_px;
                        sb_py      <= sa_py;
                        for (int k = 0; k < 5; k++) sb_e[k] <= sa_e[k];

                        if (sb_hit_w) begin
                            if (pend_valid) begin
                                // 上一个被覆盖像素确定后面还有，qlast = 0
                                out_valid <= 1'b1;
                                out_qlast <= 1'b0;
                                out_t1_q  <= pend_t1;
                                out_px    <= pend_px;
                                out_py    <= pend_py;
                                for (int k = 0; k < 5; k++) out_e[k] <= pend_e[k];
                            end
                            pend_valid <= 1'b1;
                            pend_t1    <= sb_t1;
                            pend_px    <= sb_px;
                            pend_py    <= sb_py;
                            for (int k = 0; k < 5; k++) pend_e[k] <= sb_e[k];
                        end

                        if (px_cur == bpxhi) begin
                            if (py_cur == bpyhi) begin
                                state <= ST_SDRAIN;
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

                ST_SDRAIN: begin
                    if (out_valid && m_ready) out_valid <= 1'b0;
                    if (adv_w) begin
                        sa_valid <= 1'b0;
                        sb_valid   <= sa_valid;
                        sb_covered <= cov_w;
                        sb_t1      <= t1_w;
                        sb_px      <= sa_px;
                        sb_py      <= sa_py;
                        for (int k = 0; k < 5; k++) sb_e[k] <= sa_e[k];

                        if (sb_hit_w) begin
                            if (pend_valid) begin
                                out_valid <= 1'b1;
                                out_qlast <= 1'b0;
                                out_t1_q  <= pend_t1;
                                out_px    <= pend_px;
                                out_py    <= pend_py;
                                for (int k = 0; k < 5; k++) out_e[k] <= pend_e[k];
                            end
                            pend_valid <= 1'b1;
                            pend_t1    <= sb_t1;
                            pend_px    <= sb_px;
                            pend_py    <= sb_py;
                            for (int k = 0; k < 5; k++) pend_e[k] <= sb_e[k];
                        end

                        if (!sa_valid && !sb_valid) begin
                            // 排空这一拍把 pend 作为最后一条送出。
                            // out 这一拍已经空出来或被收下时才能装。
                            if (pend_valid && out_free_w) begin
                                out_valid <= 1'b1;
                                out_qlast <= 1'b1;
                                out_t1_q  <= pend_t1;
                                out_px    <= pend_px;
                                out_py    <= pend_py;
                                for (int k = 0; k < 5; k++) out_e[k] <= pend_e[k];
                                pend_valid <= 1'b0;
                                state      <= ST_DRAIN;
                            end else if (!pend_valid) begin
                                state <= ST_DRAIN;
                            end
                        end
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
