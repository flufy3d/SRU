`default_nettype none
// 四边形级 Hi-Z 剔除单元：边写边维护的 8x8 块深度表 + 四边形包围盒查询。
//
// 块表定义（与金模型的差别见下面的「为什么保守」）：
//   画面 W x H，块 8 x 8，块表 BW x BH = ceil(W/8) x ceil(H/8) 项，块地址 =
//   by * BW + bx（乘常数用移位加，见 row_base）。每项两项内容：
//     cnt  7 位  这个块里已经被 z-buffer 接受过的不同像素数（0..64，饱和）
//     mx   DW 位 这个块里被接受过的写入的深度最大值（cnt == 0 的项视为 0）
//   更新事件（一条写入被 z-buffer 接受时来一条）：(x, y, depth, first)，first
//   = 该像素原来是空的。cnt += first（饱和到 64），mx = max(mx, depth)。
//   一个块「有效」<=> cnt == 这个块在画面内的像素数。默认 800x600 下恒为 64；
//   W / H 不是 8 的倍数时边缘块更少（由 blk_pixels 按 W、H 算，不写死 64）。
//
// 查询（每个微四边形一条）：给四个角点像素坐标的 xmin/xmax/ymin/ymax（Q4 坐标
// // 16，20 位有符号）与四个角点深度的最小值 dmin（DW 位无符号），判据与
// sru/core/fill.py::_quad_cull_mask 逐式相同：
//   x0 = clip(xmin - 2, 0, BW*8 - 1)，x1 = clip(xmax + 2, 0, BW*8 - 1)，y 同理；
//   bx0 = x0 >> 3，bx1 = x1 >> 3，by0 = y0 >> 3，by1 = y1 >> 3；
//   wide = (bx1 - bx0 > 1) || (by1 - by0 > 1)；
//   blk  = max(T[by0][bx0], T[by0][bx1], T[by1][bx0], T[by1][bx1])，无效块为 +inf；
//   cull = !wide && (blk < dmin)。（严格小于才剔除，深度相等不剔除。）
//
// 为什么保守（不会剔错）：
//   z-buffer 只接受让它变近（或相等）的写入，所以一个块写满（cnt 达到画面内像素
//   数）以后，被接受的写入只会让像素变近或不变，mx 写满那一刻已经 >= 块内每个
//   像素的深度，之后不会再增大：mx >= 块内每个像素的当前深度。查询因为这四条
//   原因读到的值只会偏大、不会偏小，于是只会「少剔」：
//     1. 没写满的块一律当无效（那里 mx 只是下界都算不上，因为还有空像素）；
//     2. 写满的那一次更新里 cnt 与 mx 在同一个时钟沿一起落盘，不会出现「cnt 说
//        满了、mx 还是旧的」的中间状态；
//     3. 与更新并发的查询可能读到旧若干拍的表（更新最多 3 条在途），旧表里
//        cnt 只会更小（更可能无效）、mx 只会更小？——不，mx 也是「写满那一刻的
//        最大值」的旧值，同样只可能比现在的小或相等，所以任何旧值都 >= 写满时
//        的真实最大深度 >= 当时每个像素的深度；而像素在变近，块内深度上界不会
//        变大，mx 便一直 >= 当前每个像素的深度。upd_idle = 1 时表里是全部更新
//        之后的值，不旧。
//     4. 它比金模型「按真实深度重建的块最大值」大或相等（金模型每桶扫整帧，
//        硬件不做），所以本单元的剔除集合是金模型剔除集合的子集。
//
// 存储器：两份同样的表 qmem / umem，各 NB 项 x (CW + DW) 位，共用一个写口；
//   一份给更新的读-改-写读（umem），一份给查询读（qmem），同一个时钟沿同时写。
//   按 Intel 推荐的简单双口模板写：每块存储器一个同步写口，读口是「地址寄存器
//   + 数据寄存器」（读延迟 2 拍），没有初值、不写 initial、不写 $readmemh；
//   清空由状态机逐项写 0。默认尺寸下 7500 项 x 35 位 x 2 份。
//
// 周期：
//   更新：每拍最多一条，从握手到落盘 3 拍（第 1 拍地址进读口，第 2 拍读数据
//         回来并比较，第 3 拍写回）。连续任意多拍打同一个块都正确：比较时把
//         写回级（上一拍的结果）与影子（再上一拍的结果）按地址前递过来，覆盖
//         了全部还没落盘的写入（更早的已经在读数据里）。影子只在有前一条更新
//         时有效，所以不会把已经落盘的结果重复累加（cnt 的加法不幂等）。
//   查询：一条查询一次做完（II 约 11 拍）：接受 → 夹取 / 块坐标 → 4 个块地址与
//         画面内像素数 → 4 拍顺序读（读延迟 1 拍）→ 4 拍捕获（比较 + 取大）→
//         4 个最大值合成 → 与 dmin 比较 → 输出。每级寄存器之间只有一层 20–28 位
//         比较或加法，地址计算（原来 clip + row_base 在一拍）拆成两级。
//         下游是填充路，每拍四边形之间的间隔远大于 11 拍，查询不成为吞吐瓶颈。
//   清空：start_clear 后逐项写 0，NB 拍，期间 busy = 1、s_ready = 0；上游保证
//         清空期间不来更新、也没有查询在途（流水线排空后才开始写 0）。
//
// 同步高有效复位；没有上电初值；valid 拉高后保持到握手、数据不变；valid 不
// 组合依赖 ready；没有除法、取模。

module sru_hiz #(
    parameter int W  = 800,          // 画面宽（像素）
    parameter int H  = 600,          // 画面高（像素）
    parameter int DW = 28,           // 深度位宽（无符号 Q16）
    parameter int TW = 32            // 查询 tag 位宽
) (
    input  wire logic                 clk,
    input  wire logic                 rst,
    input  wire logic                 start_clear,   // 单拍脉冲：清空块表（每帧开始一次）
    output logic                      busy,          // 正在清空；期间 s_ready = 0，更新事件不许来
    output logic                      upd_idle,      // 没有在途的更新（全部已落盘，查询能读到）
    // 更新事件：不能反压，每拍最多一条，可以连续任意多拍、可以连续打同一个块
    input  wire logic                 upd_valid,
    input  wire logic [9:0]           upd_x,
    input  wire logic [9:0]           upd_y,
    input  wire logic [DW-1:0]        upd_depth,
    input  wire logic                 upd_first,
    // 查询流
    input  wire logic                 s_valid,
    output logic                      s_ready,
    input  wire logic [TW-1:0]        s_tag,
    input  wire logic signed [19:0]   s_xmin,
    input  wire logic signed [19:0]   s_xmax,
    input  wire logic signed [19:0]   s_ymin,
    input  wire logic signed [19:0]   s_ymax,
    input  wire logic [DW-1:0]        s_dmin,
    output logic                      m_valid,
    input  wire logic                 m_ready,
    output logic [TW-1:0]             m_tag,
    output logic                      m_cull
);

    // ---------------------------------------------------------------- 尺寸 / 表项
    localparam int BW   = (W + 7) >> 3;                 // 块列数 ceil(W/8)
    localparam int BH   = (H + 7) >> 3;                 // 块行数 ceil(H/8)
    localparam int NB   = BW * BH;                      // 块表项数
    localparam int AW   = (NB > 1) ? $clog2(NB) : 1;    // 块地址位宽
    localparam int CW   = 7;                            // cnt 位宽（0..64）
    localparam int EW   = CW + DW;                      // 表项 {cnt, mx}
    localparam int XMAX = BW * 8 - 1;                   // 块表覆盖的列范围
    localparam int YMAX = BH * 8 - 1;                   // 块表覆盖的行范围
    // 一个整块（8x8）的像素数；cnt 的饱和上界（防止上游重复报 first 时计满后回绕）
    localparam logic [CW-1:0] CNT_MAX = CW'(64);

    localparam logic ST_IDLE  = 1'b0;
    localparam logic ST_CLEAR = 1'b1;

    // 控制状态：IDLE = 正常服务更新与查询；CLEAR = 逐项写 0
    logic state;

    // ---------------------------------------------------------------- 工具函数
    // by * BW：BW 是常数，按位拆成移位相加（不用乘法器、不用除法 / 取模）。
    function automatic logic [AW-1:0] row_base(input logic [9:0] by);
        logic [AW-1:0] acc;
        acc = '0;
        for (int b = 0; b < 10; b++) begin
            if (((BW >> b) & 1) != 0) begin
                acc = acc + (AW'(by) << b);
            end
        end
        return acc;
    endfunction

    // 这个块在画面内的像素数（边缘块少）：x 方向 min(8, W - 8*bx)，y 方向同理。
    function automatic logic [CW-1:0] blk_pixels(input logic [9:0] bx,
                                                 input logic [9:0] by);
        int remx, remy, nx, ny;
        remx = W - (int'(bx) << 3);
        remy = H - (int'(by) << 3);
        nx = (remx >= 8) ? 8 : remx;
        ny = (remy >= 8) ? 8 : remy;
        return CW'(nx * ny);
    endfunction

    // ---------------------------------------------------------------- 表存储器
    logic [EW-1:0] umem [0:NB-1];           // 更新读-改-写读的一份
    logic [EW-1:0] qmem [0:NB-1];           // 查询读的一份

    logic          we;
    logic [AW-1:0] wa;
    logic [EW-1:0] wd;

    always_ff @(posedge clk) begin
        if (we) begin
            umem[wa] <= wd;
            qmem[wa] <= wd;
        end
    end

    // ---------------------------------------------------------------- 更新通路
    logic [9:0]    u_bx, u_by;
    logic [AW-1:0] u_addr;
    logic          upd_accept;

    assign u_bx       = upd_x >> 3;
    assign u_by       = upd_y >> 3;
    assign u_addr     = row_base(u_by) + AW'(u_bx);
    // 清空期间不收更新（上游协议保证清空期间不来更新；这里再挡一道，免得和
    // 清空写口打架）。
    assign upd_accept = upd_valid && (state == ST_IDLE);

    logic [AW-1:0] u_ra_q;                  // 更新读口地址寄存器
    logic [EW-1:0] u_rd_q;                  // 更新读口数据寄存器（读延迟 2 拍）

    always_ff @(posedge clk) begin
        if (rst) begin
            u_ra_q <= '0;
        end else if (upd_accept) begin
            u_ra_q <= u_addr;
        end
    end

    always_ff @(posedge clk) begin
        u_rd_q <= umem[u_ra_q];
    end

    // 流水：A = 已握手、地址进读口（存深度与 first），B = 读数据这一拍，W = 写回
    logic          u_vA;
    logic [AW-1:0] u_aA;
    logic [DW-1:0] u_dA;
    logic          u_fA;

    logic          u_vB;
    logic [AW-1:0] u_aB;
    logic [DW-1:0] u_dB;
    logic          u_fB;

    logic          u_vW;                    // 本拍写口上的结果有效（下一沿落盘）
    logic [AW-1:0] u_aW;
    logic [CW-1:0] u_cW;
    logic [DW-1:0] u_mW;

    logic          u_vS;                    // 影子：再前一拍的结果
    logic [AW-1:0] u_aS;
    logic [CW-1:0] u_cS;
    logic [DW-1:0] u_mS;

    // 取「当前值」：存储器读数据，同地址的在途结果优先（W 比 S 新）
    logic [CW-1:0] cur_cnt;
    logic [DW-1:0] cur_mx;
    logic          use_w;
    logic          use_s;
    logic [CW-1:0] new_cnt;
    logic [DW-1:0] new_mx;
    logic [CW:0]   sum_cnt;                 // cnt + first，最多 65

    always_comb begin
        cur_cnt = u_rd_q[EW-1 -: CW];
        cur_mx  = u_rd_q[DW-1:0];
        use_w   = u_vW && (u_aW == u_aB);
        use_s   = !use_w && u_vS && (u_aS == u_aB);
        if (use_w) begin
            cur_cnt = u_cW;
            cur_mx  = u_mW;
        end else if (use_s) begin
            cur_cnt = u_cS;
            cur_mx  = u_mS;
        end
        if (cur_cnt == CW'(0)) begin
            cur_mx = '0;                    // cnt == 0 的项 mx 视为 0
        end
        sum_cnt = {1'b0, cur_cnt} + {{CW{1'b0}}, u_fB};
        new_cnt = (sum_cnt > {1'b0, CNT_MAX}) ? CNT_MAX : sum_cnt[CW-1:0];
        new_mx  = (u_dB > cur_mx) ? u_dB : cur_mx;
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            u_vA <= 1'b0;
            u_vB <= 1'b0;
            u_vW <= 1'b0;
            u_vS <= 1'b0;
        end else begin
            u_vA <= upd_accept;
            u_aA <= u_addr;
            u_dA <= upd_depth;
            u_fA <= upd_first;

            u_vB <= u_vA;
            u_aB <= u_aA;
            u_dB <= u_dA;
            u_fB <= u_fA;

            u_vW <= u_vB;
            u_aW <= u_aB;
            u_cW <= new_cnt;
            u_mW <= new_mx;

            // 影子只在不做清空时跟随写回级；清空时清掉，免得上一轮的 cnt 被
            // 当成还没落盘的结果重复累加。
            if (state == ST_IDLE) begin
                u_vS <= u_vW;
                u_aS <= u_aW;
                u_cS <= u_cW;
                u_mS <= u_mW;
            end else begin
                u_vS <= 1'b0;
            end
        end
    end

    // 在途更新计数（握手 +1、落盘 -1），最多 3 条
    logic [2:0] inflight;

    always_ff @(posedge clk) begin
        if (rst) begin
            inflight <= 3'd0;
        end else begin
            case ({upd_accept, u_vW})
                2'b10:   inflight <= inflight + 3'd1;
                2'b01:   inflight <= inflight - 3'd1;
                default: inflight <= inflight;
            endcase
        end
    end

    assign upd_idle = (inflight == 3'd0);

    // ---------------------------------------------------------------- 查询通路
    // 一次处理一条查询：地址计算两级、4 次读与 4 次捕获、4 个最大值合成、与 dmin
    // 比较各占一级。每级之间只有一层 20–28 位运算。
    typedef enum logic [3:0] {
        Q_IDLE = 4'd0,
        Q_CLIP = 4'd1,      // 外扩 2 像素、夹取、块坐标
        Q_ADDR = 4'd2,      // 4 个块地址与画面内像素数
        Q_RD0  = 4'd3,
        Q_RD1  = 4'd4,
        Q_RD2  = 4'd5,
        Q_RD3  = 4'd6,
        Q_CAP3 = 4'd7,      // 等第 4 个读数据
        Q_COMB = 4'd8,      // 4 个最大值合成
        Q_CULL = 4'd9,      // 与 dmin 比较
        Q_OUT  = 4'd10
    } qstate_e;

    qstate_e qst;

    // 接受时锁存
    logic signed [19:0] q_xmin, q_xmax, q_ymin, q_ymax;
    logic [DW-1:0]      q_dmin;
    logic [TW-1:0]      q_tag;

    // CLIP 级
    logic [9:0]    q_bx0, q_bx1, q_by0, q_by1;
    logic          q_wide;

    // ADDR 级：4 个块地址由寄存器 q_bx* / q_by* 组合算（row_base 是常数乘法 + 加法），
    // 直接进读口地址寄存器；画面内像素数打进寄存器给捕获级用。
    wire logic [AW-1:0] q_qa0 = row_base(q_by0) + AW'(q_bx0);
    wire logic [AW-1:0] q_qa1 = row_base(q_by0) + AW'(q_bx1);
    wire logic [AW-1:0] q_qa2 = row_base(q_by1) + AW'(q_bx0);
    wire logic [AW-1:0] q_qa3 = row_base(q_by1) + AW'(q_bx1);
    logic [CW-1:0] q_qf0, q_qf1, q_qf2, q_qf3;

    // 4 个块的捕获（下面各一项：cnt 是否等于画面内像素数、mx）
    logic          c_ok0, c_ok1, c_ok2, c_ok3;
    logic [DW-1:0] c_mx0, c_mx1, c_mx2, c_mx3;

    // 合成
    logic          comb_ok;
    logic [DW-1:0] comb_mx;

    logic [AW-1:0] q_ra_d;
    logic [AW-1:0] q_ra_q;
    logic [EW-1:0] q_rd_q;

    assign s_ready = (qst == Q_IDLE) && (!m_valid || m_ready);

    // 外扩 2 像素、夹进块表覆盖的范围（组合，只在 Q_CLIP 前的接受级用一次）
    function automatic logic [9:0] clip10(input int v, input int hi);
        int w;
        w = v;
        if (w < 0) w = 0;
        if (w > hi) w = hi;
        return 10'(w);
    endfunction

    // 读口地址：4 次读依次发射
    always_comb begin
        q_ra_d = q_ra_q;
        case (qst)
            Q_ADDR:  q_ra_d = q_qa0;
            Q_RD0:   q_ra_d = q_qa1;
            Q_RD1:   q_ra_d = q_qa2;
            Q_RD2:   q_ra_d = q_qa3;
            default: ;
        endcase
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            q_ra_q <= '0;
        end else begin
            q_ra_q <= q_ra_d;
        end
    end

    always_ff @(posedge clk) begin
        q_rd_q <= qmem[q_ra_q];
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            qst     <= Q_IDLE;
            m_valid <= 1'b0;
            m_tag   <= '0;
            m_cull  <= 1'b0;
        end else begin
            if (m_valid && m_ready) m_valid <= 1'b0;

            case (qst)
                Q_IDLE: begin
                    if (s_valid && s_ready) begin
                        q_xmin <= s_xmin;
                        q_xmax <= s_xmax;
                        q_ymin <= s_ymin;
                        q_ymax <= s_ymax;
                        q_dmin <= s_dmin;
                        q_tag  <= s_tag;
                        qst    <= Q_CLIP;
                    end
                end

                Q_CLIP: begin
                    // 外扩 2 像素后夹到块表范围，换成块坐标
                    q_bx0  <= clip10(int'(q_xmin) - 2, XMAX) >> 3;
                    q_bx1  <= clip10(int'(q_xmax) + 2, XMAX) >> 3;
                    q_by0  <= clip10(int'(q_ymin) - 2, YMAX) >> 3;
                    q_by1  <= clip10(int'(q_ymax) + 2, YMAX) >> 3;
                    qst <= Q_ADDR;
                end

                Q_ADDR: begin
                    // 有符号比较：xmin > xmax 这种非法输入也按「不宽」处理，与模型一致
                    q_wide <= ((int'(q_bx1) - int'(q_bx0)) > 1) ||
                              ((int'(q_by1) - int'(q_by0)) > 1);
                    q_qf0 <= blk_pixels(q_bx0, q_by0);
                    q_qf1 <= blk_pixels(q_bx1, q_by0);
                    q_qf2 <= blk_pixels(q_bx0, q_by1);
                    q_qf3 <= blk_pixels(q_bx1, q_by1);
                    qst   <= Q_RD0;
                end

                Q_RD0: qst <= Q_RD1;     // q_ra_d 已发 read0
                Q_RD1: begin
                    // read0 的数据这一拍在 q_rd_q
                    c_ok0 <= (q_rd_q[EW-1 -: CW] == q_qf0);
                    c_mx0 <= q_rd_q[DW-1:0];
                    qst   <= Q_RD2;
                end
                Q_RD2: begin
                    c_ok1 <= (q_rd_q[EW-1 -: CW] == q_qf1);
                    c_mx1 <= q_rd_q[DW-1:0];
                    qst   <= Q_RD3;
                end
                Q_RD3: begin
                    c_ok2 <= (q_rd_q[EW-1 -: CW] == q_qf2);
                    c_mx2 <= q_rd_q[DW-1:0];
                    qst   <= Q_CAP3;
                end
                Q_CAP3: begin
                    c_ok3 <= (q_rd_q[EW-1 -: CW] == q_qf3);
                    c_mx3 <= q_rd_q[DW-1:0];
                    qst   <= Q_COMB;
                end

                Q_COMB: begin
                    comb_ok <= c_ok0 && c_ok1 && c_ok2 && c_ok3;
                    comb_mx <= (c_mx0 > c_mx1 ? c_mx0 : c_mx1) >
                               (c_mx2 > c_mx3 ? c_mx2 : c_mx3)
                               ? (c_mx0 > c_mx1 ? c_mx0 : c_mx1)
                               : (c_mx2 > c_mx3 ? c_mx2 : c_mx3);
                    qst <= Q_CULL;
                end

                Q_CULL: begin
                    m_valid <= 1'b1;
                    m_tag   <= q_tag;
                    m_cull  <= comb_ok && (comb_mx < q_dmin) && !q_wide;
                    qst     <= Q_OUT;
                end

                default: begin      // Q_OUT
                    if (m_ready) qst <= Q_IDLE;
                end
            endcase
        end
    end

    // ---------------------------------------------------------------- 清空
    logic [AW-1:0] clear_addr;
    logic          clr_we;

    assign clr_we = (state == ST_CLEAR) && (inflight == 3'd0);
    assign busy   = (state != ST_IDLE);

    // 写口：清空优先（清空只在更新流水排空后进行，两者不同拍）
    assign we = clr_we || u_vW;
    assign wa = clr_we ? clear_addr : u_aW;
    assign wd = clr_we ? '0 : {u_cW, u_mW};

    always_ff @(posedge clk) begin
        if (rst) begin
            state      <= ST_IDLE;
            clear_addr <= '0;
        end else begin
            case (state)
                ST_IDLE: begin
                    if (start_clear) begin
                        state      <= ST_CLEAR;
                        clear_addr <= '0;
                    end
                end
                ST_CLEAR: begin
                    if (inflight == 3'd0) begin
                        clear_addr <= clear_addr + AW'(1);
                        if (int'(clear_addr) == NB - 1) begin
                            state <= ST_IDLE;
                        end
                    end
                end
                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
`default_nettype wire
