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
//   像素的深度，之后不会再增大：mx >= 块内每个像素的当前深度。查询读到的是一个
//   块在某一拍的表项，导致它只会偏大、不会偏小，于是只会「少剔」：
//     1. 没写满的块一律当无效（那里 mx 只是「被接受过的写入的最大值」，还有空
//        像素，连上界都不是）；
//     2. 写满的那一次更新里 cnt 与 mx 在同一个时钟沿一起落盘，不会出现「cnt 说
//        满了、mx 还是旧的」的中间状态；
//     3. 与更新并发的查询可能读到旧若干拍的表（更新最多 3 条在途，查询读口比
//        写口晚 2 拍看到写入）。任何一个旧表项都是某次写入后的完整 (cnt, mx) 对：
//        cnt 只会更小（更可能无效），而当 cnt == 画面内像素数时，那个旧的 mx 也
//        是「写满那一刻」或之后的值，同样 >= 当时块内每个像素的深度，而像素在
//        变近，块内深度上界不会变大，所以 mx 便一直 >= 当前每个像素的深度。
//        更新永远不会让 mx 变小，所以旧值不会比现在的值更「危险」。
//     4. 一条查询的 4 次读分布在 4 拍里（不是同一拍），而且与更早 / 更晚的查询
//        交替进行：4 个块可能取自 4 个不同的时刻。逐块看，每个读到的表项都满足
//        上面第 3 条（mx >= 该块当时所有像素的深度 >= 该块现在的所有像素的深度），
//        判据（四个块都有效、取最大值、与 dmin 比较）都只依赖「每块的 mx 是
//        当前深度的上界」这一点，块与块之间取自不同时刻不影响结论。所以仍然只会
//        少剔、不会剔错。upd_idle = 1 时表里是全部更新之后的值，不旧。
//     5. 它比金模型「按真实深度重建的块最大值」大或相等（金模型每桶扫整帧，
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
//   查询（cfg_en = 1）：重叠的流水，稳定时每 4 拍收一条（查询存储器只有一个读
//         口，一条查询读 4 个块，4 拍一条是这个结构的上限）。各级：
//           A    接受（锁存四个坐标与 dmin，tag 压进 tag FIFO）
//           CLIP 外扩 2 像素、夹取（一拍）
//           BLK  块坐标、wide、4 个块的画面内像素数（一拍）
//           ADDR 4 个块地址（一拍）
//           RD   4 拍顺序读，每拍发一个块地址（地址寄存器 + 数据寄存器共两拍）；
//                捕获时比 cnt、取 mx 的最大值（每拍一层 7 位比较 + 一层 28 位取大）
//           CMP  四块都有效判断、最大值与 dmin 比较、wide（一拍）
//           OUT  输出寄存器，等 m_ready
//         前 4 级用一条整体推进使能 adv：读级正在读（ph = 0..2）或输出端没空时
//         停住，读级空出来那一拍（ph = 3）整条一起前进。所以前一条在捕获 / 合成
//         / 比较 / 输出时，后一条已经在读。m_ready = 0 时整条流水停住，不丢不重
//         复；tag 不跟着每一级走，按接受顺序存进 tag FIFO，输出那一拍取出，
//         所以输出顺序 = 输入顺序。中止（清空）前上游保证没有查询在途。
//         每级寄存器之间只有一层 20–28 位比较或加法（地址计算拆成 BLK / ADDR
//         两级）。
//   查询（cfg_en = 0）：不读块表，四边形经一级寄存器直通，每拍一个，cull 恒 0。
//         cfg_en 只在帧之间变化（帧中途变会把直通寄存器里那一条丢掉）。
//         更新事件照旧处理（与 cfg_en = 1 时相同）。
//   清空：start_clear 后逐项写 0，NB 拍，期间 busy = 1、s_ready = 0；上游保证
//         清空开始时流水线已经空了（没有查询在途），清空期间也不来更新。
//
// tag FIFO：深度 TDEPTH = 16。在途的查询最多 8 条（A / CLIP / BLK / ADDR 各一条、
//   读级一条、CMP 前的 fin 一条、结果 FIFO 两条），所以 8 项就够，留一倍余量；
//   仿真里有溢出断言。按 Intel 简单双口模板推断成浅存储器（TDEPTH x TW 位），
//   输出先进一级寄存器再用。
//
// 同步高有效复位；没有上电初值；valid 拉高后保持到握手、数据不变；valid 不
// 组合依赖 ready；没有除法、取模。

module sru_hiz #(
    parameter int W       = 800,     // 画面宽（像素）
    parameter int H       = 600,     // 画面高（像素）
    parameter int DW      = 28,      // 深度位宽（无符号 Q16）
    parameter int TW      = 32,      // 查询 tag 位宽
    parameter int TDEPTH  = 16       // tag FIFO 深度（在途查询最多 8 条；16 是 2 的幂，留一倍余量）
) (
    input  wire logic                 clk,
    input  wire logic                 rst,
    input  wire logic                 cfg_en,        // 1 = 查询流水线；0 = 一级寄存器直通（cull = 0）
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
    // tag FIFO 的指针 / 计数位宽
    localparam int TAW = (TDEPTH > 1) ? $clog2(TDEPTH) : 1;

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

    // 外扩 / 夹取到块表覆盖的范围，返回 10 位无符号像素坐标（0..BW*8-1）。
    function automatic logic [9:0] clip10(input int v, input int hi);
        int w;
        w = v;
        if (w < 0) w = 0;
        if (w > hi) w = hi;
        return 10'(w);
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

    // ---------------------------------------------------------------- tag FIFO
    // 按接受顺序存 tag，输出那一拍取出（输出顺序 = 输入顺序）。深度 TDEPTH；
    // 在途查询最多 7 条（见模块头），仿真里有溢出断言。读口是同步读 + 一级输出
    // 寄存器（tag_dout），两次取出至少隔 4 拍，来得及。
    logic [TW-1:0]    tag_mem [0:TDEPTH-1];
    logic [TAW-1:0]   tag_wp;
    logic [TAW-1:0]   tag_rp;
    logic [TAW:0]     tag_cnt;
    logic             tag_wr;
    logic             tag_pop;
    logic [TW-1:0]    tag_dout;

    always_ff @(posedge clk) begin
        if (tag_wr) begin
            tag_mem[tag_wp] <= s_tag;
        end
        // 取出这一拍照常给 m_tag 用的是 tag_dout（当前头）；同一拍照就把下一项预读
        // 进来，这样结果 FIFO 里两条连着出队（背靠背两拍）时 tag 也跟得上。
        tag_dout <= tag_mem[tag_pop ? (tag_rp + TAW'(1)) : tag_rp];
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            tag_wp  <= '0;
            tag_rp  <= '0;
            tag_cnt <= '0;
        end else begin
            if (tag_wr)  tag_wp <= tag_wp + TAW'(1);
            if (tag_pop) tag_rp <= tag_rp + TAW'(1);
            case ({tag_wr, tag_pop})
                2'b10:   tag_cnt <= tag_cnt + 1'b1;
                2'b01:   tag_cnt <= tag_cnt - 1'b1;
                default: ;
            endcase
        end
    end

    // ---------------------------------------------------------------- 查询流水线
    // 级：A（接受）→ CLIP（外扩 2 像素、夹取）→ BLK（块坐标、wide、块内像素数）
    //     → ADDR（4 个块地址）→ RD 4 拍（捕获 + 取大）→ CMP（合成 + 与 dmin
    //     比较）→ OUT。前四级整体推进（使能 adv），读级每 4 拍收一条。

    // 读级：rd_v 有效时每拍发一个块地址，ph = 该发第几个块（0..3）。
    // 读级的输入在收下一条的那一拍从 ADDR 级锁存（ADDR 级同一拍被下一条覆盖）。
    logic        rd_v;
    logic [1:0]  ph;
    logic [AW-1:0] rd_a0, rd_a1, rd_a2, rd_a3;
    logic [CW-1:0] rd_f0, rd_f1, rd_f2, rd_f3;
    logic          rd_wide;
    logic [DW-1:0] rd_dmin;

    // ADDR 级（读级的输入端）的寄存器
    logic        addr_v;
    logic [AW-1:0] addr_a0, addr_a1, addr_a2, addr_a3;
    logic [CW-1:0] addr_f0, addr_f1, addr_f2, addr_f3;
    logic          addr_wide;
    logic [DW-1:0] addr_dmin;

    // 结果：CMP 前的 fin 级、两条的结果 FIFO（r0 是头）+ 输出寄存器
    logic          fin_v;
    logic          fin_wide;
    logic [DW-1:0] fin_dmin;
    logic          r0_v;
    logic          r0_cull;
    logic          r1_v;
    logic          r1_cull;

    logic          q_m_valid;
    logic [TW-1:0] q_m_tag;
    logic          q_m_cull;

    // 合成（四块都有效且取大）与 dmin 比较；fin 级那一拍用
    wire logic     cull_c;

    // 结果通路容量 = 输出寄存器 + r0 + r1 三条。qpend（读级收下到输出握手之间
    // 的条数）<= 2 时再收一条，最坏情况正好占满三条：一条已在输出寄存器上、
    // 一条在 r0 / r1、一条还在读级。正常时每 4 拍一次输出握手落在读级收下一条
    // 的那些拍上，qpend 稳定在 2，吞吐不受影响；m_ready = 0 时 qpend 到 3 就
    // 停住，整条流水一起停。
    wire logic m_free   = (!q_m_valid || m_ready);
    wire logic m_hs     = q_m_valid && m_ready;
    wire logic r0_pop   = r0_v && m_free;   // 头搬进输出寄存器
    logic [2:0] qpend;                      // 读级里 / 结果通路里的查询条数
    wire logic out_ok   = (qpend <= 3'd2);
    // 读级空出来那一拍（ph == 3）可以收下一条
    wire logic rd_free  = (!rd_v) || (ph == 2'd3);
    // 前四级整体推进；读级每 4 拍才为 1，输出端挡住时整条停住。清空期间、
    // cfg_en = 0（直通）时不动。
    wire logic adv      = cfg_en && (state == ST_IDLE) && rd_free && out_ok;
    wire logic rd_take  = adv && addr_v;

    // tag FIFO 写入 = 接受一条查询（cfg_en = 1 且不在清空里）
    wire logic q_s_ready = adv;

    // ---------------------------------------------------------------- A 级
    logic signed [19:0] a_xmin, a_xmax, a_ymin, a_ymax;
    logic [DW-1:0]      a_dmin;
    logic               a_v;

    // ---------------------------------------------------------------- CLIP 级
    logic [9:0]    clip_x0, clip_x1, clip_y0, clip_y1;
    logic [DW-1:0] clip_dmin;
    logic          clip_v;

    // ---------------------------------------------------------------- BLK 级
    logic [9:0]    blk_bx0, blk_bx1, blk_by0, blk_by1;
    logic          blk_wide;
    logic [CW-1:0] blk_f0, blk_f1, blk_f2, blk_f3;
    logic [DW-1:0] blk_dmin;
    logic          blk_v;

    // ---------------------------------------------------------------- 读级 / 捕获
    // ctx1 与读口地址寄存器同拍；ctx2 与读数据寄存器同拍（对齐）。
    logic          ctx1_v;
    logic [1:0]    ctx1_idx;
    logic [CW-1:0] ctx1_full;
    logic          ctx1_wide;
    logic [DW-1:0] ctx1_dmin;

    logic          ctx2_v;
    logic [1:0]    ctx2_idx;
    logic [CW-1:0] ctx2_full;
    logic          ctx2_wide;
    logic [DW-1:0] ctx2_dmin;

    logic          acc_ok;                  // 前面几块的 cnt 都等于画面内像素数
    logic [DW-1:0] acc_mx;                  // 前面几块 mx 的最大值

    logic [AW-1:0] q_ra_d;
    logic [AW-1:0] q_ra_q;
    logic [EW-1:0] q_rd_q;

    // 读口地址：ph 选 4 个块地址之一；不在读时保持
    always_comb begin
        q_ra_d = q_ra_q;
        if (rd_v) begin
            case (ph)
                2'd0:    q_ra_d = rd_a0;
                2'd1:    q_ra_d = rd_a1;
                2'd2:    q_ra_d = rd_a2;
                default: q_ra_d = rd_a3;
            endcase
        end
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

    // 捕获这一拍的数据对应的块号 / 画面内像素数 / dmin / wide
    wire logic [CW-1:0] cap_full = ctx2_full;
    wire logic          cap_ok   = (q_rd_q[EW-1 -: CW] == cap_full);
    wire logic [DW-1:0] cap_mx   = q_rd_q[DW-1:0];

    // ---------------------------------------------------------------- 前四级推进
    always_ff @(posedge clk) begin
        if (rst) begin
            a_v     <= 1'b0;
            clip_v  <= 1'b0;
            blk_v   <= 1'b0;
            addr_v  <= 1'b0;
        end else if (adv) begin
            // A 级：接受
            a_v    <= s_valid;
            a_xmin <= s_xmin;
            a_xmax <= s_xmax;
            a_ymin <= s_ymin;
            a_ymax <= s_ymax;
            a_dmin <= s_dmin;

            // CLIP 级：外扩 2 像素、夹到块表范围
            clip_v  <= a_v;
            clip_x0 <= clip10(int'(a_xmin) - 2, XMAX);
            clip_x1 <= clip10(int'(a_xmax) + 2, XMAX);
            clip_y0 <= clip10(int'(a_ymin) - 2, YMAX);
            clip_y1 <= clip10(int'(a_ymax) + 2, YMAX);
            clip_dmin <= a_dmin;

            // BLK 级：块坐标、wide、块内像素数
            blk_v    <= clip_v;
            blk_bx0  <= clip_x0 >> 3;
            blk_bx1  <= clip_x1 >> 3;
            blk_by0  <= clip_y0 >> 3;
            blk_by1  <= clip_y1 >> 3;
            // 有符号比较：xmin > xmax 这种非法输入也按「不宽」处理，与模型一致
            blk_wide <= ((int'(clip_x1 >> 3) - int'(clip_x0 >> 3)) > 1) ||
                        ((int'(clip_y1 >> 3) - int'(clip_y0 >> 3)) > 1);
            blk_f0   <= blk_pixels(clip_x0 >> 3, clip_y0 >> 3);
            blk_f1   <= blk_pixels(clip_x1 >> 3, clip_y0 >> 3);
            blk_f2   <= blk_pixels(clip_x0 >> 3, clip_y1 >> 3);
            blk_f3   <= blk_pixels(clip_x1 >> 3, clip_y1 >> 3);
            blk_dmin <= clip_dmin;

            // ADDR 级：4 个块地址
            addr_v    <= blk_v;
            addr_a0   <= row_base(blk_by0) + AW'(blk_bx0);
            addr_a1   <= row_base(blk_by0) + AW'(blk_bx1);
            addr_a2   <= row_base(blk_by1) + AW'(blk_bx0);
            addr_a3   <= row_base(blk_by1) + AW'(blk_bx1);
            addr_f0   <= blk_f0;
            addr_f1   <= blk_f1;
            addr_f2   <= blk_f2;
            addr_f3   <= blk_f3;
            addr_wide <= blk_wide;
            addr_dmin <= blk_dmin;
        end
    end

    // ---------------------------------------------------------------- 读级推进
    // rd_v 有效时每拍发一个块地址；ph == 3 那一拍收下一条（rd_take），否则排空。
    // ctx1 跟着地址走，ctx2 跟着读数据走（读延迟 2 拍）。
    always_ff @(posedge clk) begin
        if (rst) begin
            rd_v      <= 1'b0;
            ph        <= 2'd0;
            ctx1_v    <= 1'b0;
            ctx2_v    <= 1'b0;
            acc_ok    <= 1'b0;
            acc_mx    <= '0;
            fin_v     <= 1'b0;
            r0_v      <= 1'b0;
            r0_cull   <= 1'b0;
            r1_v      <= 1'b0;
            r1_cull   <= 1'b0;
            qpend     <= 3'd0;
            q_m_valid <= 1'b0;
            q_m_cull  <= 1'b0;
            q_m_tag   <= '0;
        end else begin
            // 读级相位
            if (rd_v) begin
                if (ph != 2'd3) begin
                    ph <= ph + 2'd1;
                end else if (rd_take) begin
                    ph <= 2'd0;             // 下一条接着读
                end else begin
                    rd_v <= 1'b0;           // 排空
                end
            end else if (rd_take) begin
                rd_v <= 1'b1;
                ph   <= 2'd0;
            end

            // 收下一条时把 4 个地址 / 块内像素数 / 标志锁进读级
            if (rd_take) begin
                rd_a0   <= addr_a0;
                rd_a1   <= addr_a1;
                rd_a2   <= addr_a2;
                rd_a3   <= addr_a3;
                rd_f0   <= addr_f0;
                rd_f1   <= addr_f1;
                rd_f2   <= addr_f2;
                rd_f3   <= addr_f3;
                rd_wide <= addr_wide;
                rd_dmin <= addr_dmin;
            end

            // ctx1 与读口地址寄存器同拍；ctx2 与读数据同拍
            ctx1_v    <= rd_v;
            ctx1_idx  <= ph;
            ctx1_full <= (ph == 2'd0) ? rd_f0 :
                         (ph == 2'd1) ? rd_f1 :
                         (ph == 2'd2) ? rd_f2 : rd_f3;
            ctx1_wide <= rd_wide;
            ctx1_dmin <= rd_dmin;

            ctx2_v    <= ctx1_v;
            ctx2_idx  <= ctx1_idx;
            ctx2_full <= ctx1_full;
            ctx2_wide <= ctx1_wide;
            ctx2_dmin <= ctx1_dmin;

            // 捕获 + 取大：每拍一层 7 位比较 + 一层 28 位取大
            if (ctx2_v) begin
                if (ctx2_idx == 2'd0) begin
                    acc_ok  <= cap_ok;
                    acc_mx  <= cap_mx;
                end else begin
                    acc_ok  <= acc_ok && cap_ok;
                    acc_mx  <= (cap_mx > acc_mx) ? cap_mx : acc_mx;
                end
            end

            // 第 4 个块捕获的那一拍之后，fin 级给出 dmin / wide；下一拍比较
            if (ctx2_v && (ctx2_idx == 2'd3)) begin
                fin_v    <= 1'b1;
                fin_wide <= ctx2_wide;
                fin_dmin <= ctx2_dmin;
            end else begin
                fin_v    <= 1'b0;
            end

            // CMP：合成（四块都有效且取大）与 dmin 比较，压进结果 FIFO
            // （r0 是头；同一拍卸旧装新，两条都在途时进 r1）
            if (r0_pop) begin
                if (r1_v) begin
                    r0_v    <= 1'b1;
                    r0_cull <= r1_cull;
                    r1_v    <= fin_v;
                    r1_cull <= cull_c;
                end else begin
                    r0_v    <= fin_v;
                    r0_cull <= cull_c;
                    r1_v    <= 1'b0;
                end
            end else if (fin_v) begin
                if (!r0_v) begin
                    r0_v    <= 1'b1;
                    r0_cull <= cull_c;
                end else begin
                    r1_v    <= 1'b1;
                    r1_cull <= cull_c;
                end
            end

            // 头的 cull 搬进输出寄存器，同时取 tag
            if (r0_pop) begin
                q_m_valid <= 1'b1;
                q_m_cull  <= r0_cull;
                q_m_tag   <= tag_dout;
            end else if (q_m_valid && m_ready) begin
                q_m_valid <= 1'b0;
            end

            // 在途查询计数：读级收一条 +1，输出握手 -1
            case ({rd_take, m_hs})
                2'b10:   qpend <= qpend + 3'd1;
                2'b01:   qpend <= qpend - 3'd1;
                default: ;
            endcase
        end
    end

    assign tag_wr  = q_s_ready && s_valid;
    assign tag_pop = r0_pop;
    assign cull_c  = acc_ok && (acc_mx < fin_dmin) && !fin_wide;

    // ---------------------------------------------------------------- cfg_en = 0 直通
    // 一级寄存器：每拍一个，不读块表，cull 恒 0。cfg_en 只在帧之间变化。
    logic          bp_v;
    logic [TW-1:0] bp_tag;

    always_ff @(posedge clk) begin
        if (rst) begin
            bp_v <= 1'b0;
        end else if (!cfg_en) begin
            if (s_valid && (!bp_v || m_ready)) begin
                bp_v   <= 1'b1;
                bp_tag <= s_tag;
            end else if (bp_v && m_ready) begin
                bp_v <= 1'b0;
            end
        end
    end

    assign s_ready = cfg_en ? q_s_ready : ((state == ST_IDLE) && (!bp_v || m_ready));
    assign m_valid = cfg_en ? q_m_valid : bp_v;
    assign m_cull  = cfg_en ? q_m_cull  : 1'b0;
    assign m_tag   = cfg_en ? q_m_tag   : bp_tag;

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

    // synthesis translate_off
    // tag FIFO 深度：在途查询最多 8 条（模块头），TDEPTH = 16 留了一倍余量；
    // 结果 FIFO 溢出也是设计错误。
    always_ff @(posedge clk) begin
        if (!rst && tag_wr && (tag_cnt == (TAW+1)'(TDEPTH))) begin
            $display("HIZ_TAG_OVERFLOW cnt=%0d", tag_cnt);
            $fatal(1);
        end
        if (!rst && fin_v && !r0_pop && r0_v && r1_v) begin
            $display("HIZ_RES_OVERWRITE pend=%0d", qpend);
            $fatal(1);
        end
        if (!rst && (qpend > 3'd3)) begin
            $display("HIZ_PEND_RANGE pend=%0d", qpend);
            $fatal(1);
        end
    end
    // synthesis translate_on

endmodule
`default_nettype wire
