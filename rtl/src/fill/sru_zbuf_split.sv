`default_nettype none
// z-buffer 读-改-写单元（片上只留有效位、深度、并列键，64 位载荷放 DDR）。
//
// 裁决键仍然是（Q16 深度, 64 位 G-buffer 字）的字典序，规则见
// docs/spec/gbuffer-v0.md「裁决规则」、sru/core/zbuffer.py：
//   1. 像素为空，或（深度, 并列键）严格小于当前值：新片段赢，不读 DDR；
//   2. （深度, 并列键）严格大于当前值：新片段输；
//   3. 深度与并列键都相等：停住上游，等在途的写都被 DDR 口收下，回读旧载荷，
//      按整个 64 位载荷无符号比较，新的严格小才赢（相等不写）。
// 并列键 = 载荷的 [KMSB -: KW]（默认 [47:40]）。载荷的 [63:KMSB+1]（默认
// [63:48]）是深度的截短副本 clip(depth >> 4, 0, 65535)，深度相等时必然相等，
// 所以深度相等时载荷的大小先由并列键决定。**本单元与 sru_zbuf 结果相同的前提
// 是：深度相等的两个片段，载荷 [63:KMSB+1] 也相等。** 真实 G-buffer 字满足这个
// 前提（sru/core/golden.py::_pack_gbuffer）；仿真向量也按这个前提造，导出时核对。
// 不满足前提的输入会让本单元的结果与 sru_zbuf 不同，这是调用方违约，不是本单元的
// 裁决规则有变化。
//
// 存储器：一块 NPIX x (1 + DW + KW) 位的片上存储器，按 Intel 推荐模板写成简单的
// 双口（一个同步写口、一个同步读口，读延迟 2 拍 = 地址寄存器 ra_q + 数据寄存器
// rd_q，没有初值、不写 initial、不写 $readmemh）。
// 读地址选择：ra_q 的下一拍值由 mux 给出，mux 的「保持」分支取 ra_hold（ra_q 的
// 副本寄存器），所以存储器的读地址口是由 ra_q 直接驱动的纯寄存器，前面没有反馈的
// 选择逻辑；写地址 / 写数据 / 写使能也只来自寄存器（清空那一支的使能 clr_en 是
// 寄存器）。不依赖器件读写同址行为。
//
// 片段流水线（II = 1，没有并列且 DDR 不反压时每拍收一个片段）：
//   第 t   拍：握手，ra_q <= 本片段地址，片段进 P1；
//   第 t+1 拍：P1（纯寄存器，等存储器读数据）；
//   第 t+2 拍：P2（纯寄存器，rd_q 到了但还没用——读数据后面先过一级寄存器 rd_v，
//              读数据到比较之间因此没有选择逻辑）；
//   第 t+3 拍：P3，rd_v 是本片段的存储器旧值；与三个「在途赢家」一起做比较，
//              判定（赢 / 输 / 并列 / 空像素）进寄存器；
//   第 t+4 拍：P4，赢家的 (有效位, 深度, 键) 写片上存储器，同时把 (地址, 载荷)
//              推进 DDR 写 FIFO，并给出 acc_* 事件。
// 两个寄存器之间只剩：P3 的 4 个 36 位字典序比较（并行）+ 一层与 / 或，或者 P4 的
// 一次 36 位写。前递不再「选出一个当前值」（那要多级 2 选 1 再比较），而是并行比较
// 后合并判定位：把当前值看成所有在途赢家的最小值，赢 = 比每一个都小；输 = 比某一个
// 大；并列 = 既不是赢也不是输。输的片段值不会小于当前值，所以把它算进来不改变结果。
// 三个在途赢家是：sh1（上一拍刚写进存储器的）、sh2（上上拍的）、P4 级（这一拍正在写
// 的）。rd_v 只包含第 t+3 拍以前已经落盘的写入（<= t 的片段），所以这三拍都要前递。
//
// 并列的处理（冻结 + 重放）：
//   P3 发现（深度, 键）与当前值完全相等时（tie_now，组合信号）：
//     - 这一拍 s_ready 还是 1（下一拍才拉低，由寄存的 next_ready 给出），所以在途的
//       还有 P2、P1 各一个，以及本拍刚握手进来的一个，共 3 个，按顺序搬进 3 项重放
//       队列 rq_*；并列片段本身在下一拍（tie_fire，寄存的并列使能）搬进 tie_*；
//     - tie_fire 那一拍：清掉 P1..P4 与前递影子，P4 里更早的那个片段（输赢已定）
//       已经在上一拍写盘；
//     - 等 S3 的写落盘、DDR 写 FIFO 全部被 DDR 口收下（这时同一个口上先握手的
//       写对后握手的读可见，所以回读一定看到该像素的最新载荷）；
//     - 发一条 DDR 读命令，取回 512 位字，按 addr[2:0] 选出旧载荷，单独一拍比较；
//     - 新的严格小就写片上（深度、键不变也照写）并推一条 DDR 写命令、发 acc 事件；
//       否则什么都不写；
//     - 回到空闲，把重放队列里的片段按原顺序每拍一个重新送进流水线（重新读片上
//       存储器），队列空之前 s_ready = 0；所以冻结后再继续时流水线里没有用旧值
//       比较的片段；连续几拍写同一像素、中间夹着并列也正确。
//   重放队列深度 3 的依据：并列在 P3 发现、tie_fire 在下一拍，中间这一拍上游最多
//   再握手一个，加上 P2 / P1 各一个，正好 3 个。重放期间队列先于第一个重放片段走到
//   P3 排空（3 项、每拍注入一个，第一次到 P3 是注入后第 3 拍），所以重放途中再遇到
//   并列时队列一定是空的，不会丢片段（仿真断言核对）。
//   并列回读期间 busy = 1，start_clear / start_dump 不接收。
//
// DDR 口（核心时钟，命令口 + 读数据口）：
//   一个字 512 位 = 8 个像素的载荷；像素 addr 在字 addr >> 3 的第 addr[2:0] 个
//   8 字节里（低地址在低位）。写一个像素 = 一条 d_write = 1 的命令，d_be 只有
//   对应那 8 个字节为 1；读 = d_write = 0，读整个字。d_addr = cfg_base + (addr >> 3)。
//   读数据不能反压，按读命令的顺序返回；同一口上命令按握手顺序生效。
//   写命令经 WQ 深的同步 FIFO 送出。s_ready 是寄存器输出，「快满」用寄存器里的
//   wf_count 与在途片段数提前两拍算好（wf_ok_q，留 4 格余量），不在握手那一拍现算
//   （原来 wf_count 直接进存储器的写使能，单独布局时差 1.47 ns）。
//   在途最多 4 + 3 + 1 = 8 个，所以最坏情况下 FIFO 也不会溢出（仿真断言另抓真溢出）。
//
// 清空：start_clear 后等流水线排空（含 DDR 写 FIFO 排空），再逐地址写全 0
//   （有效位 0），不碰 DDR；期间 s_ready = 0。
// 读出 m_*：start_dump 后按地址递增每像素一条。片上按 8 个一组读 (有效位, 深度)，
//   每 8 个像素发一条 DDR 读命令取回 512 位载荷；输出 FIFO（16 条）吸收下游反压，
//   读命令只在有地方放这条字的数据时才发（双缓冲，最多领先一个字的取数）。
//   空像素 m_filled = 0、m_depth = m_payload = 0（DDR 里那 8 个字节可能是垃圾，
//   必须在这里屏蔽）。start_dump 只在空闲且流水线空时接收。
// 随机读口：rd_valid / rd_ready / rd_addr 请求，rd_ack 单拍应答，带
//   rd_filled / rd_depth / rd_payload；一次一个请求，延迟不固定。空像素直接答，
//   不读 DDR。只在 busy = 0 且没有片段在送时用；处理期间 s_ready = 0，避免和
//   片段流抢片上读口。
//
// 写入被接受事件 acc_*：语义与 sru_zbuf 相同——每个赢的片段一拍，acc_first 是该
//   像素原来是空的（算上前递），acc_depth / acc_user 是赢的片段的值。并列后赢的
//   也发一拍（在比较完整个载荷之后）。拍位置与 sru_zbuf 不同。
//
// 同步高有效复位；valid 拉高后保持到握手、数据不变；valid 不组合依赖 ready；
// s_ready 是寄存器输出；不用乘法器。

module sru_zbuf_split #(
    parameter int AW   = 19,          // 像素地址位宽
    parameter int NPIX = 480000,      // 像素数（<= 2^AW）
    parameter int DW   = 28,          // 深度位宽（无符号 Q16）
    parameter int PW   = 64,          // 载荷位宽（G-buffer 字）
    parameter int UW   = 1,           // 附带数据位宽（s_user / acc_user）
    parameter int KW   = 8,           // 并列键位宽
    parameter int KMSB = 47,          // 并列键最高位在载荷里的位置（[KMSB -: KW]）
    parameter int DAW  = 26,          // DDR 字地址位宽
    parameter int WQ   = 16           // DDR 写命令 FIFO 深度
) (
    input  wire logic            clk,
    input  wire logic            rst,
    // 控制：单拍脉冲；只在空闲、流水线空、没有并列 / 随机读时接收
    input  wire logic            start_clear,   // 开始清空；期间 s_ready = 0
    input  wire logic            start_dump,    // 开始读出
    output logic                 busy,          // 清空 / 读出 / 并列 / 流水线或写 FIFO 未空
    // 片段流
    input  wire logic            s_valid,
    output logic                 s_ready,
    input  wire logic [AW-1:0]   s_addr,
    input  wire logic [DW-1:0]   s_depth,
    input  wire logic [PW-1:0]   s_payload,
    input  wire logic [UW-1:0]   s_user,
    // 写入被接受事件：单拍
    output logic                 acc_valid,
    output logic                 acc_first,
    output logic [DW-1:0]        acc_depth,
    output logic [UW-1:0]        acc_user,
    // 读出流：每个像素一条，按地址递增
    output logic                 m_valid,
    input  wire logic            m_ready,
    output logic [AW-1:0]        m_addr,
    output logic                 m_filled,
    output logic [DW-1:0]        m_depth,
    output logic [PW-1:0]        m_payload,
    output logic                 m_last,
    // 随机读口：握手请求，单拍 rd_ack
    input  wire logic            rd_valid,
    output logic                 rd_ready,
    input  wire logic [AW-1:0]   rd_addr,
    output logic                 rd_ack,
    output logic                 rd_filled,
    output logic [DW-1:0]        rd_depth,
    output logic [PW-1:0]        rd_payload,
    // DDR 口
    input  wire logic [DAW-1:0]  cfg_base,      // 载荷区第一个字的字地址
    output logic                 d_valid,
    input  wire logic            d_ready,
    output logic                 d_write,
    output logic [DAW-1:0]       d_addr,
    output logic [511:0]         d_wdata,
    output logic [63:0]          d_be,
    input  wire logic            d_rvalid,
    input  wire logic [511:0]    d_rdata
);

    localparam int MEMW   = 1 + DW + KW;             // {有效位, 深度, 键}
    localparam int NWORDS = (NPIX + 7) / 8;          // DDR 字数
    localparam int WW     = $clog2(NWORDS + 1);      // 字计数位宽
    localparam int OFD    = 16;                      // 读出输出 FIFO 深度（条）
    localparam int RQD    = 3;                       // 重放队列深度（在途片段数）

    localparam logic [3:0] ST_IDLE     = 4'd0;
    localparam logic [3:0] ST_CLEAR    = 4'd1;
    localparam logic [3:0] ST_DUMP     = 4'd2;
    localparam logic [3:0] ST_TIE_WAIT = 4'd3;
    localparam logic [3:0] ST_TIE_REQ  = 4'd4;
    localparam logic [3:0] ST_TIE_DATA = 4'd5;
    localparam logic [3:0] ST_TIE_CMP  = 4'd6;
    localparam logic [3:0] ST_TIE_CMP2 = 4'd7;
    localparam logic [3:0] ST_TIE_DEC  = 4'd8;

    localparam logic [2:0] RF_IDLE = 3'd0;
    localparam logic [2:0] RF_MEM1 = 3'd1;
    localparam logic [2:0] RF_MEM2 = 3'd2;
    localparam logic [2:0] RF_MEM3 = 3'd3;
    localparam logic [2:0] RF_REQ  = 3'd4;
    localparam logic [2:0] RF_DATA = 3'd5;
    localparam logic [2:0] RF_ACK  = 3'd6;

    // ---------------------------------------------------------------- 信号
    logic [3:0]      state;
    logic [2:0]      rf_state;

    logic [MEMW-1:0] mem [0:NPIX-1];
    logic [AW-1:0]   ra_q;
    logic [AW-1:0]   ra_hold;
    logic [AW-1:0]   ra_sel;
    logic [MEMW-1:0] rd_q;
    logic [MEMW-1:0] rd_v;           // 读数据寄存器（读数据到比较之间的一级）
    logic            we;
    logic [AW-1:0]   wa;
    logic [MEMW-1:0] wd;

    logic [AW-1:0]   ac_a;          // 本拍进流水线的片段（外部或重放队列）
    logic [DW-1:0]   ac_d;
    logic [KW-1:0]   ac_k;
    logic [PW-1:0]   ac_p;
    logic [UW-1:0]   ac_u;
    logic [AW-1:0]   dump_ra;
    logic            dump_issue;
    logic            rf_issue;

    logic            accept;
    logic            inj;           // 从重放队列注入
    logic            take_ext;      // 从上游握手
    logic            pipe_empty;    // 流水线（不含重放队列）空
    logic            rq_empty;
    logic            rf_busy;

    // P1..P4（P1 等读数据、P2 等读数据寄存器、P3 比较、P4 写）
    logic            v1, v2, v3, v4;
    logic [AW-1:0]   a1, a2, a3, a4;
    logic [DW-1:0]   d1, d2, d3, d4;
    logic [KW-1:0]   k1, k2, k3, k4;
    logic [PW-1:0]   p1, p2, p3, p4;
    logic [UW-1:0]   u1, u2, u3, u4;
    logic            w4;            // P4 的片段赢了（写存储器的使能）
    logic            af4;           // P4 的片段让空像素第一次被写

    // 前递影子：最近两次写进存储器的赢家（rd_v 还看不到）
    logic            sh1_v;
    logic [AW-1:0]   sh1_a;
    logic [DW-1:0]   sh1_d;
    logic [KW-1:0]   sh1_k;
    logic            sh2_v;
    logic [AW-1:0]   sh2_a;
    logic [DW-1:0]   sh2_d;
    logic [KW-1:0]   sh2_k;

    // 重放队列：rq_*[0] 最老
    logic [RQD-1:0]  rq_v;
    logic [AW-1:0]   rq_a [0:RQD-1];
    logic [DW-1:0]   rq_d [0:RQD-1];
    logic [KW-1:0]   rq_k [0:RQD-1];
    logic [PW-1:0]   rq_p [0:RQD-1];
    logic [UW-1:0]   rq_u [0:RQD-1];

    // 并列片段
    logic            tie_v;
    logic [AW-1:0]   tie_a;
    logic [DW-1:0]   tie_d;
    logic [KW-1:0]   tie_k;
    logic [PW-1:0]   tie_p;
    logic [UW-1:0]   tie_u;

    logic [AW-1:0]   wf_a [0:WQ-1];
    logic [PW-1:0]   wf_p [0:WQ-1];
    logic [4:0]      wf_head;
    logic [4:0]      wf_tail;
    logic [5:0]      wf_count;
    logic            wf_empty;
    logic            wf_pop;
    logic            push_norm;
    logic            push_tie;
    logic            push_wf;

    logic [AW-1:0]   rf_a;
    logic            rf_filled_q;
    logic [DW-1:0]   rf_depth_q;
    logic [PW-1:0]   rf_payload_q;

    logic [511:0]    tie_word;
    logic [PW-1:0]   tie_old_q;
    logic            tie_win_q;

    logic [AW-1:0]   clear_addr;
    logic            clr_en;

    logic [WW-1:0]   df_word;
    logic [WW-1:0]   fw;
    logic [WW-1:0]   dp_word;
    logic [3:0]      fstep;
    logic [2:0]      pstep;
    logic            fetch_busy;
    logic            push_busy;
    logic            info_done;
    logic            ddr_req;
    logic            dump_wait;
    logic [1:0]      slot_free;
    logic [1:0]      slot_ready;
    logic [1:0]      dbuf_ok;
    logic [DW:0]     ibuf [0:1][0:7];
    logic [PW-1:0]   dbuf [0:1][0:7];

    logic [AW-1:0]   of_addr [0:OFD-1];
    logic            of_filled [0:OFD-1];
    logic [DW-1:0]   of_depth [0:OFD-1];
    logic [PW-1:0]   of_payload [0:OFD-1];
    logic [4:0]      of_head;
    logic [4:0]      of_tail;
    logic [5:0]      of_count;
    logic            of_full;
    logic            of_advance;
    logic            of_push;
    logic            of_pop;
    logic [AW-1:0]   of_pix;
    logic            of_filled_in;
    logic [DW-1:0]   of_depth_in;
    logic [PW-1:0]   of_payload_in;

    // 比较
    logic            m_rd, m_sh1, m_sh2, m_wr;
    logic            lt_rd, gt_rd, lt_sh1, gt_sh1, lt_sh2, gt_sh2, lt_wr, gt_wr;
    logic            win_w, gt_w, tie_w, first_w;
    logic            tie_now;       // 组合的并列判定（只用来提前一拍拉低 s_ready）
    logic            tie_fire;      // 寄存后的并列使能

    logic            cmd_wr;
    logic            cmd_tie;
    logic            cmd_dump;
    logic            cmd_rd;
    logic [2:0]      wr_lane;
    logic [AW-1:0]   acc_addr;

    // 在途片段数（可能产生写命令的片段）：P1..P4 + 重放队列 + 并列片段
    logic [2:0]      pipe_cnt;
    logic [2:0]      rq_cnt;
    logic [4:0]      inflight;
    logic            next_ready;
    logic            wf_ok_q;

    // ---------------------------------------------------------------- 片上存储器
    always_ff @(posedge clk) begin
        if (we) begin
            mem[wa] <= wd;
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            ra_q    <= '0;
            ra_hold <= '0;
        end else begin
            ra_q    <= ra_sel;
            ra_hold <= ra_q;
        end
    end

    always_ff @(posedge clk) begin
        rd_q <= mem[ra_q];
    end

    // 读数据寄存器：存储器的输出先进这一级，后面的选择 / 比较只读它。
    always_ff @(posedge clk) begin
        rd_v <= rd_q;
    end

    // ---------------------------------------------------------------- 读口选择
    // 「保持」分支用 ra_hold（ra_q 的副本），存储器的读地址口因此没有反馈 mux。
    always_comb begin
        if (state == ST_DUMP) begin
            ra_sel = dump_issue ? dump_ra : ra_hold;
        end else if (rf_issue) begin
            ra_sel = rd_addr;
        end else if (state == ST_IDLE) begin
            ra_sel = ac_a;
        end else begin
            ra_sel = ra_hold;
        end
    end

    // ---------------------------------------------------------------- 组合判据
    assign rq_empty = (rq_v == {RQD{1'b0}});
    assign rf_busy  = (rf_state != RF_IDLE);
    assign wf_empty = (wf_count == 6'd0);

    // 本拍的片段来源：重放队列优先（队列非空时 s_ready 为 0）。
    // tie_fire 那一拍流水线被清掉，所以既不注入也不握手（s_ready 那时已经是 0，
    // 这里把重放队列的注入也挡住，否则那一拍注入的片段会丢）。
    assign inj      = (state == ST_IDLE) && !tie_fire && rq_v[0];
    assign take_ext = s_valid && s_ready;
    assign accept   = (state == ST_IDLE) && !tie_fire && (inj || take_ext);

    assign ac_a = inj ? rq_a[0] : s_addr;
    assign ac_d = inj ? rq_d[0] : s_depth;
    assign ac_k = inj ? rq_k[0] : s_payload[KMSB -: KW];
    assign ac_p = inj ? rq_p[0] : s_payload;
    assign ac_u = inj ? rq_u[0] : s_user;

    assign pipe_cnt = 3'(v1) + 3'(v2) + 3'(v3) + 3'(v4);
    assign rq_cnt   = 3'(rq_v[0]) + 3'(rq_v[1]) + 3'(rq_v[2]);
    assign inflight = 5'(pipe_cnt) + 5'(rq_cnt) + 5'(tie_v);

    // 「快满」标志：只用寄存器算（wf_count、各 valid），提前一拍算好、留 4 格余量。
    // 提前一拍意味着判据里要算上这一拍可能握手进来的一条，再加两格给下一拍。
    always_ff @(posedge clk) begin
        if (rst) begin
            wf_ok_q <= 1'b0;
        end else begin
            wf_ok_q <= ((wf_count + 6'(inflight) + 6'(take_ext) + 6'd4) <= 6'(WQ));
        end
    end

    // s_ready 是寄存器输出：本拍收不收由上一拍的判据决定。
    // tie_now 也要算进来：并列这一拍 s_ready 还是 1，下一拍必须已经是 0，否则下一拍
    // 上游握手进来的片段会和重放队列的注入抢入口。
    // tie_fire 也要算：那一拍流水线要清掉，握手进来会丢片段（s_ready 是上一拍的判据，
    // 所以要看的是「下一拍会不会清流水线」）。
    assign next_ready = (state == ST_IDLE) && !tie_fire && !tie_now
                        && rq_empty && !rf_busy && wf_ok_q;

    always_ff @(posedge clk) begin
        if (rst) begin
            s_ready <= 1'b1;
        end else begin
            s_ready <= next_ready;
        end
    end

    assign pipe_empty = !v1 && !v2 && !v3 && !v4 && wf_empty;
    assign busy = (state != ST_IDLE) || !pipe_empty || !rq_empty;

    assign of_full    = (of_count == 6'(OFD));
    assign of_advance = push_busy && !of_full;
    assign of_push    = of_advance && (int'(of_pix) < NPIX);
    assign of_pop     = m_valid && m_ready;

    // ---------------------------------------------------------------- 清空写使能（寄存器）
    // 原来 = (state == ST_CLEAR) && pipe_empty 直接进存储器的写使能（wf_count -> 写口
    // 差 1.47 ns）；现在先打一拍，写地址 / 数据都还是寄存器。
    always_ff @(posedge clk) begin
        if (rst) begin
            clr_en <= 1'b0;
        end else begin
            clr_en <= (state == ST_CLEAR) && pipe_empty;
        end
    end

    // 清空 / 读出只在空闲、流水线空、没有重放 / 随机读时开始；两者同时只做清空。
    logic clear_start_ok;
    logic dump_start_ok;
    assign clear_start_ok = (state == ST_IDLE) && start_clear && pipe_empty
                            && rq_empty && !rf_busy;
    assign dump_start_ok  = (state == ST_IDLE) && start_dump && !start_clear
                            && pipe_empty && rq_empty && !rf_busy
                            && (of_count == 6'd0);

    // ---------------------------------------------------------------- 前递与比较（P3）
    // 逐候选做字典序比较；候选 = rd_v（片上读数据）、sh1、sh2、P4（这一拍在写）。
    function automatic logic less_dk(input logic [DW-1:0] d, input logic [KW-1:0] k,
                                     input logic [DW-1:0] cd, input logic [KW-1:0] ck);
        return (d < cd) || ((d == cd) && (k < ck));
    endfunction

    function automatic logic greater_dk(input logic [DW-1:0] d, input logic [KW-1:0] k,
                                        input logic [DW-1:0] cd, input logic [KW-1:0] ck);
        return (d > cd) || ((d == cd) && (k > ck));
    endfunction

    always_comb begin
        m_rd  = rd_v[MEMW-1];
        m_sh1 = sh1_v && (sh1_a == a3);
        m_sh2 = sh2_v && (sh2_a == a3);
        m_wr  = v4 && w4 && (a4 == a3);

        lt_rd  = less_dk(d3, k3, rd_v[KW +: DW], rd_v[KW-1:0]);
        gt_rd  = greater_dk(d3, k3, rd_v[KW +: DW], rd_v[KW-1:0]);
        lt_sh1 = less_dk(d3, k3, sh1_d, sh1_k);
        gt_sh1 = greater_dk(d3, k3, sh1_d, sh1_k);
        lt_sh2 = less_dk(d3, k3, sh2_d, sh2_k);
        gt_sh2 = greater_dk(d3, k3, sh2_d, sh2_k);
        lt_wr  = less_dk(d3, k3, d4, k4);
        gt_wr  = greater_dk(d3, k3, d4, k4);

        win_w = (!m_rd || lt_rd) && (!m_sh1 || lt_sh1)
             && (!m_sh2 || lt_sh2) && (!m_wr || lt_wr);
        gt_w  = (m_rd && gt_rd) || (m_sh1 && gt_sh1)
             || (m_sh2 && gt_sh2) || (m_wr && gt_wr);
        tie_w   = !win_w && !gt_w;
        first_w = !(m_rd || m_sh1 || m_sh2 || m_wr);
        tie_now = v3 && tie_w;
    end

    // ---------------------------------------------------------------- 片段流水线
    always_ff @(posedge clk) begin
        if (rst) begin
            v1   <= 1'b0;
            v2   <= 1'b0;
            v3   <= 1'b0;
            v4   <= 1'b0;
            w4   <= 1'b0;
            af4  <= 1'b0;
            sh1_v <= 1'b0;
            sh2_v <= 1'b0;
            tie_fire <= 1'b0;
        end else if (tie_fire) begin
            // 并列：把 P1..P4 清掉，P2 / P1 / 本拍握手进来的三条已经在上一拍搬进
            // 重放队列（见下面的 rq_* 赋值），并列片段本身在 tie_* 里。
            v1  <= 1'b0;
            v2  <= 1'b0;
            v3  <= 1'b0;
            v4  <= 1'b0;
            w4  <= 1'b0;
            af4 <= 1'b0;
            sh1_v <= 1'b0;
            sh2_v <= 1'b0;
            tie_fire <= 1'b0;
        end else begin
            v1 <= accept;
            v2 <= v1;
            v3 <= v2;
            v4 <= v3;
            w4  <= v3 && win_w;
            af4 <= v3 && win_w && first_w;
            tie_fire <= tie_now;

            // 前递影子：每拍往前挪一格，写入的那一格存刚写的赢家。
            sh2_v <= sh1_v;
            sh2_a <= sh1_a;
            sh2_d <= sh1_d;
            sh2_k <= sh1_k;
            if (v4 && w4) begin
                sh1_v <= 1'b1;
                sh1_a <= a4;
                sh1_d <= d4;
                sh1_k <= k4;
            end else begin
                sh1_v <= 1'b0;
            end
            if (state != ST_IDLE) begin
                sh1_v <= 1'b0;
                sh2_v <= 1'b0;
            end

            a1 <= ac_a;
            d1 <= ac_d;
            k1 <= ac_k;
            p1 <= ac_p;
            u1 <= ac_u;

            a2 <= a1;
            d2 <= d1;
            k2 <= k1;
            p2 <= p1;
            u2 <= u1;

            a3 <= a2;
            d3 <= d2;
            k3 <= k2;
            p3 <= p2;
            u3 <= u2;

            a4 <= a3;
            d4 <= d3;
            k4 <= k3;
            p4 <= p3;
            u4 <= u3;
        end
    end

    // ---------------------------------------------------------------- 并列：在途三条压紧进队列
    // 三个来源按到达顺序是 v2（最老）、v1、本拍握手的（最年轻）。压紧成 rq[0..]，
    // 空的不占位（重放期间注入速率因此是每拍一个，队列先于第一个重放片段排空）。
    logic [1:0]  nq_s0, nq_s1;
    logic [2:0]  nq_v;
    logic [AW-1:0] nq_a [0:RQD-1];
    logic [DW-1:0] nq_d [0:RQD-1];
    logic [KW-1:0] nq_k [0:RQD-1];
    logic [PW-1:0] nq_p [0:RQD-1];
    logic [UW-1:0] nq_u [0:RQD-1];

    always_comb begin
        // 每个槽取自哪个来源：0 = v2，1 = v1，2 = 本拍握手的
        nq_v[0] = v2 | v1 | accept;
        nq_v[1] = (v2 & (v1 | accept)) | (v1 & accept);
        nq_v[2] = v2 & v1 & accept;
        if (v2)                    nq_s0 = 2'd0;
        else if (v1)               nq_s0 = 2'd1;
        else                       nq_s0 = 2'd2;
        if (v2 & v1)               nq_s1 = 2'd1;
        else                       nq_s1 = 2'd2;
        for (int i = 0; i < RQD; i++) begin
            nq_a[i] = '0; nq_d[i] = '0; nq_k[i] = '0; nq_p[i] = '0; nq_u[i] = '0;
        end
        // 槽 0
        if (nq_s0 == 2'd0) begin
            nq_a[0] = a2; nq_d[0] = d2; nq_k[0] = k2; nq_p[0] = p2; nq_u[0] = u2;
        end else if (nq_s0 == 2'd1) begin
            nq_a[0] = a1; nq_d[0] = d1; nq_k[0] = k1; nq_p[0] = p1; nq_u[0] = u1;
        end else begin
            nq_a[0] = ac_a; nq_d[0] = ac_d; nq_k[0] = ac_k; nq_p[0] = ac_p; nq_u[0] = ac_u;
        end
        // 槽 1
        if (nq_s1 == 2'd1) begin
            nq_a[1] = a1; nq_d[1] = d1; nq_k[1] = k1; nq_p[1] = p1; nq_u[1] = u1;
        end else begin
            nq_a[1] = ac_a; nq_d[1] = ac_d; nq_k[1] = ac_k; nq_p[1] = ac_p; nq_u[1] = ac_u;
        end
        // 槽 2：三条都在时是最年轻的
        nq_a[2] = ac_a; nq_d[2] = ac_d; nq_k[2] = ac_k; nq_p[2] = ac_p; nq_u[2] = ac_u;
    end

    // ---------------------------------------------------------------- 并列 / 重放寄存器
    always_ff @(posedge clk) begin
        if (rst) begin
            tie_v <= 1'b0;
            rq_v  <= '0;
        end else begin
            if (tie_fire) begin
                tie_v <= 1'b1;
                tie_a <= a4;
                tie_d <= d4;
                tie_k <= k4;
                tie_p <= p4;
                tie_u <= u4;
            end else begin
                if (state == ST_TIE_DEC) begin
                    tie_v <= 1'b0;
                end
                if ((state == ST_IDLE) && !rq_empty && !tie_now && !tie_fire) begin
                    rq_v[0] <= rq_v[1];
                    rq_v[1] <= rq_v[2];
                    rq_v[2] <= 1'b0;
                    rq_a[0] <= rq_a[1]; rq_d[0] <= rq_d[1]; rq_k[0] <= rq_k[1];
                    rq_p[0] <= rq_p[1]; rq_u[0] <= rq_u[1];
                    rq_a[1] <= rq_a[2]; rq_d[1] <= rq_d[2]; rq_k[1] <= rq_k[2];
                    rq_p[1] <= rq_p[2]; rq_u[1] <= rq_u[2];
                end
            end
            // 并列那一拍（tie_now）已经在途的三条按到达顺序搬进队列：P2 最老、P1 次之、
            // 本拍刚握手的最年轻。**要压紧**（空的不占位），否则下一个重放片段到 P3
            // 之前队列还没排空，途中再遇到并列就会把还没重放的片段冲掉。
            if (tie_now && !tie_fire) begin
                rq_v <= nq_v;
                rq_a[0] <= nq_a[0]; rq_d[0] <= nq_d[0]; rq_k[0] <= nq_k[0];
                rq_p[0] <= nq_p[0]; rq_u[0] <= nq_u[0];
                rq_a[1] <= nq_a[1]; rq_d[1] <= nq_d[1]; rq_k[1] <= nq_k[1];
                rq_p[1] <= nq_p[1]; rq_u[1] <= nq_u[1];
                rq_a[2] <= nq_a[2]; rq_d[2] <= nq_d[2]; rq_k[2] <= nq_k[2];
                rq_p[2] <= nq_p[2]; rq_u[2] <= nq_u[2];
            end
        end
    end

    // ---------------------------------------------------------------- 写入被接受事件
    always_comb begin
        acc_valid = 1'b0;
        acc_first = 1'b0;
        acc_depth = d4;
        acc_user  = u4;
        acc_addr  = a4;
        if (state == ST_TIE_DEC) begin
            acc_valid = tie_win_q;
            acc_first = 1'b0;
            acc_depth = tie_d;
            acc_user  = tie_u;
            acc_addr  = tie_a;
        end else if (state == ST_IDLE) begin
            acc_valid = v4 && w4;
            acc_first = af4;
        end
    end

    // ---------------------------------------------------------------- 片上写口
    assign push_norm = v4 && w4;
    assign push_tie  = (state == ST_TIE_DEC) && tie_win_q;
    assign push_wf   = push_norm || push_tie;

    always_comb begin
        we = 1'b0;
        wa = '0;
        wd = '0;
        if (clr_en) begin
            we = 1'b1;
            wa = clear_addr;
            wd = '0;
        end else if (push_tie) begin
            we = 1'b1;
            wa = tie_a;
            wd = {1'b1, tie_d, tie_k};
        end else if (push_norm) begin
            we = 1'b1;
            wa = a4;
            wd = {1'b1, d4, k4};
        end
    end

    // ---------------------------------------------------------------- DDR 写 FIFO
    always_ff @(posedge clk) begin
        if (rst) begin
            wf_head  <= 5'd0;
            wf_tail  <= 5'd0;
            wf_count <= 6'd0;
        end else begin
            if (push_wf) begin
                wf_a[wf_tail[3:0]] <= push_tie ? tie_a : a4;
                wf_p[wf_tail[3:0]] <= push_tie ? tie_p : p4;
                wf_tail <= (wf_tail == 5'(WQ - 1)) ? 5'd0 : wf_tail + 5'd1;
            end
            if (wf_pop) begin
                wf_head <= (wf_head == 5'(WQ - 1)) ? 5'd0 : wf_head + 5'd1;
            end
            wf_count <= wf_count + 6'(push_wf) - 6'(wf_pop);
        end
    end

    // ---------------------------------------------------------------- DDR 命令口
    assign wr_lane = wf_a[wf_head[3:0]][2:0];

    always_comb begin
        cmd_wr   = 1'b0;
        cmd_tie  = 1'b0;
        cmd_dump = 1'b0;
        cmd_rd   = 1'b0;
        d_valid  = 1'b0;
        d_write  = 1'b0;
        d_addr   = '0;
        d_wdata  = '0;
        d_be     = '0;
        if (state == ST_TIE_REQ) begin
            cmd_tie = 1'b1;
            d_valid = 1'b1;
            d_addr  = cfg_base + DAW'(tie_a >> 3);
        end else if ((state == ST_DUMP) && ddr_req) begin
            cmd_dump = 1'b1;
            d_valid  = 1'b1;
            d_addr   = cfg_base + DAW'(fw);
        end else if (rf_state == RF_REQ) begin
            cmd_rd  = 1'b1;
            d_valid = 1'b1;
            d_addr  = cfg_base + DAW'(rf_a >> 3);
        end else if (!wf_empty) begin
            cmd_wr  = 1'b1;
            d_valid = 1'b1;
            d_write = 1'b1;
            d_addr  = cfg_base + DAW'(wf_a[wf_head[3:0]] >> 3);
            d_wdata[64*wr_lane +: 64] = wf_p[wf_head[3:0]];
            d_be   = 64'hFF << (8*wr_lane);
        end
    end

    assign wf_pop = cmd_wr && d_ready;

    // ---------------------------------------------------------------- 读出：取数
    assign of_pix = (AW'(dp_word) << 3) | AW'(pstep);

    assign dump_issue = fetch_busy && (fstep < 4'd8)
                        && (int'(dump_ra) < NPIX);
    assign dump_ra = (AW'(fw) << 3) | AW'(fstep[2:0]);

    always_comb begin
        of_filled_in  = ibuf[dp_word[0]][pstep][DW];
        of_depth_in   = ibuf[dp_word[0]][pstep][DW-1:0];
        of_payload_in = of_filled_in ? dbuf[dp_word[0]][pstep] : '0;
    end

    // 读数据寄存器后的流水分 3 拍：rd_q（读命令后 2 拍）-> rd_v（3 拍）。
    // 所以 ibuf 的捕获窗口从 fstep = 3 开始（第 k 个地址在 fstep = k 发出）。
    wire logic [3:0] cap_idx = fstep - 4'd3;

    always_ff @(posedge clk) begin
        if (rst) begin
            df_word    <= '0;
            fw         <= '0;
            dp_word    <= '0;
            fstep      <= 4'd0;
            pstep      <= 3'd0;
            fetch_busy <= 1'b0;
            push_busy  <= 1'b0;
            info_done  <= 1'b0;
            ddr_req    <= 1'b0;
            dump_wait  <= 1'b0;
            slot_free  <= 2'b11;
            slot_ready <= 2'b00;
            dbuf_ok    <= 2'b00;
        end else if (dump_start_ok) begin
            df_word    <= '0;
            fw         <= '0;
            dp_word    <= '0;
            fstep      <= 4'd0;
            pstep      <= 3'd0;
            fetch_busy <= 1'b0;
            push_busy  <= 1'b0;
            info_done  <= 1'b0;
            ddr_req    <= 1'b0;
            dump_wait  <= 1'b0;
            slot_free  <= 2'b11;
            slot_ready <= 2'b00;
            dbuf_ok    <= 2'b00;
        end else begin
            // ---- 取数：片上 8 个 (有效位, 深度) + 一条 DDR 读命令 ----
            if (!fetch_busy) begin
                if ((state == ST_DUMP) && pipe_empty && (int'(df_word) < NWORDS)
                    && slot_free[df_word[0]]) begin
                    fetch_busy <= 1'b1;
                    fw         <= df_word;
                    df_word    <= df_word + 1'b1;
                    fstep      <= 4'd0;
                    info_done  <= 1'b0;
                    ddr_req    <= 1'b1;
                    dump_wait  <= 1'b0;
                    slot_free[df_word[0]] <= 1'b0;
                end
            end else begin
                if (fstep < 4'd11) begin
                    fstep <= fstep + 1'b1;
                end
                if ((fstep >= 4'd3) && (fstep < 4'd11)) begin
                    ibuf[fw[0]][cap_idx[2:0]] <= {rd_v[MEMW-1], rd_v[KW +: DW]};
                end
                if (fstep == 4'd10) begin
                    info_done <= 1'b1;
                end
                if (info_done && dbuf_ok[fw[0]]) begin
                    fetch_busy <= 1'b0;
                    slot_ready[fw[0]] <= 1'b1;
                end
            end

            if (cmd_dump && d_ready) begin
                ddr_req   <= 1'b0;
                dump_wait <= 1'b1;
            end

            if (d_rvalid && (state == ST_DUMP) && dump_wait) begin
                for (int i = 0; i < 8; i++) begin
                    dbuf[fw[0]][i] <= d_rdata[64*i +: 64];
                end
                dbuf_ok[fw[0]] <= 1'b1;
                dump_wait      <= 1'b0;
            end

            // ---- 输出：每 8 个像素一组，下游可反压 ----
            if (!push_busy) begin
                if (slot_ready[dp_word[0]]) begin
                    push_busy <= 1'b1;
                    pstep     <= 3'd0;
                end
            end else if (of_advance) begin
                pstep <= pstep + 1'b1;
                if (pstep == 3'd7) begin
                    push_busy <= 1'b0;
                    slot_ready[dp_word[0]] <= 1'b0;
                    slot_free[dp_word[0]]  <= 1'b1;
                    dbuf_ok[dp_word[0]]    <= 1'b0;
                    dp_word <= dp_word + 1'b1;
                end
            end
        end
    end

    // ---------------------------------------------------------------- 读出：输出 FIFO
    always_ff @(posedge clk) begin
        if (rst) begin
            of_head  <= 5'd0;
            of_tail  <= 5'd0;
            of_count <= 6'd0;
        end else begin
            if (of_push) begin
                of_addr[of_tail[3:0]]    <= of_pix;
                of_filled[of_tail[3:0]]  <= of_filled_in;
                of_depth[of_tail[3:0]]   <= of_depth_in;
                of_payload[of_tail[3:0]] <= of_payload_in;
                of_tail <= (of_tail == 5'(OFD - 1)) ? 5'd0 : of_tail + 5'd1;
            end
            if (of_pop) begin
                of_head <= (of_head == 5'(OFD - 1)) ? 5'd0 : of_head + 5'd1;
            end
            of_count <= of_count + 6'(of_push) - 6'(of_pop);
        end
    end

    assign m_valid   = (of_count != 6'd0);
    assign m_addr    = of_addr[of_head[3:0]];
    assign m_filled  = of_filled[of_head[3:0]];
    assign m_depth   = of_depth[of_head[3:0]];
    assign m_payload = of_payload[of_head[3:0]];
    assign m_last    = m_valid && (of_addr[of_head[3:0]] == AW'(NPIX - 1));

    // ---------------------------------------------------------------- 随机读口
    assign rd_ready = (state == ST_IDLE) && pipe_empty && rq_empty && !rf_busy
                      && !start_clear && !start_dump;
    assign rf_issue = rd_valid && rd_ready;

    assign rd_ack     = (rf_state == RF_ACK);
    assign rd_filled  = rf_filled_q;
    assign rd_depth   = rf_depth_q;
    assign rd_payload = rf_payload_q;

    always_ff @(posedge clk) begin
        if (rst) begin
            rf_state     <= RF_IDLE;
            rf_filled_q  <= 1'b0;
            rf_depth_q   <= '0;
            rf_payload_q <= '0;
        end else begin
            case (rf_state)
                RF_IDLE: begin
                    if (rf_issue) begin
                        rf_a       <= rd_addr;
                        rf_state   <= RF_MEM1;
                    end
                end
                RF_MEM1: begin
                    rf_state <= RF_MEM2;
                end
                RF_MEM2: begin
                    rf_state <= RF_MEM3;
                end
                RF_MEM3: begin
                    if (rd_v[MEMW-1]) begin
                        rf_filled_q <= 1'b1;
                        rf_depth_q  <= rd_v[KW +: DW];
                        rf_state    <= RF_REQ;
                    end else begin
                        rf_filled_q  <= 1'b0;
                        rf_depth_q   <= '0;
                        rf_payload_q <= '0;
                        rf_state     <= RF_ACK;
                    end
                end
                RF_REQ: begin
                    if (d_ready) begin
                        rf_state <= RF_DATA;
                    end
                end
                RF_DATA: begin
                    if (d_rvalid) begin
                        rf_payload_q <= d_rdata[64*rf_a[2:0] +: 64];
                        rf_state     <= RF_ACK;
                    end
                end
                RF_ACK: begin
                    rf_state <= RF_IDLE;
                end
                default: rf_state <= RF_IDLE;
            endcase
        end
    end

    // ---------------------------------------------------------------- 并列回读
    always_ff @(posedge clk) begin
        if (rst) begin
            tie_old_q <= '0;
            tie_win_q <= 1'b0;
        end else begin
            if (state == ST_TIE_CMP) begin
                tie_old_q <= tie_word[64*tie_a[2:0] +: 64];
            end
            if (state == ST_TIE_CMP2) begin
                tie_win_q <= (tie_p < tie_old_q);
            end
        end
    end

    // ---------------------------------------------------------------- 状态机
    always_ff @(posedge clk) begin
        if (rst) begin
            state      <= ST_IDLE;
            clear_addr <= '0;
        end else begin
            case (state)
                ST_IDLE: begin
                    if (tie_fire) begin
                        state <= ST_TIE_WAIT;
                    end else if (clear_start_ok) begin
                        state      <= ST_CLEAR;
                        clear_addr <= '0;
                    end else if (dump_start_ok) begin
                        state <= ST_DUMP;
                    end
                end
                ST_CLEAR: begin
                    if (clr_en) begin
                        clear_addr <= clear_addr + 1'b1;
                        if (int'(clear_addr) == NPIX - 1) begin
                            state <= ST_IDLE;
                        end
                    end
                end
                ST_DUMP: begin
                    if ((int'(dp_word) == NWORDS) && (of_count == 6'd0)
                        && !fetch_busy && !push_busy) begin
                        state <= ST_IDLE;
                    end
                end
                ST_TIE_WAIT: begin
                    if (pipe_empty) begin
                        state <= ST_TIE_REQ;
                    end
                end
                ST_TIE_REQ: begin
                    if (d_ready) begin
                        state <= ST_TIE_DATA;
                    end
                end
                ST_TIE_DATA: begin
                    if (d_rvalid) begin
                        tie_word <= d_rdata;
                        state    <= ST_TIE_CMP;
                    end
                end
                ST_TIE_CMP: begin
                    state <= ST_TIE_CMP2;
                end
                ST_TIE_CMP2: begin
                    state <= ST_TIE_DEC;
                end
                ST_TIE_DEC: begin
                    state <= ST_IDLE;
                end
                default: state <= ST_IDLE;
            endcase
        end
    end

    // ---------------------------------------------------------------- 仿真断言
    // synthesis translate_off
    always_ff @(posedge clk) begin
        if (!rst) begin
            if (wf_count > 6'(WQ)) begin
                $display("ZBUF_SPLIT_WF_OVF count=%0d depth=%0d", wf_count, WQ);
                $fatal(1);
            end
            if (inflight > 5'd8) begin
                $display("ZBUF_SPLIT_INFLIGHT n=%0d", inflight);
                $fatal(1);
            end
            if (tie_now && !tie_fire && (state != ST_IDLE)) begin
                $display("ZBUF_SPLIT_TIE_STATE state=%0d", state);
                $fatal(1);
            end
            if (tie_now && !tie_fire && (rq_v != {RQD{1'b0}})) begin
                $display("ZBUF_SPLIT_TIE_RQ_FULL v=%b", rq_v);
                $fatal(1);
            end
            if ((state == ST_CLEAR) && !pipe_empty) begin
                $display("ZBUF_SPLIT_CLEAR_BUSY");
                $fatal(1);
            end
        end
    end
    // synthesis translate_on

endmodule
`default_nettype wire
