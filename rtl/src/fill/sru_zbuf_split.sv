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
// rd_q，没有初值、不写 initial、不写 $readmemh）。不依赖器件读写同址行为：
// 与 sru_zbuf 一样用两级前递覆盖还没落盘的赢家。
//
// 片段流水线（II = 1，没有并列且 DDR 不反压时每拍收一个片段）：
//   第 t   拍：握手，ra_q <= 本片段地址，片段进 S1；
//   第 t+1 拍：S1；
//   第 t+2 拍：S2，rd_q 是本片段的存储器旧值，与前递值比较，定出 赢 / 输 / 并列；
//   第 t+3 拍：S3，赢家的 (有效位, 深度, 键) 写片上存储器，同时把 (地址, 载荷)
//              推进 DDR 写 FIFO，并给出 acc_* 事件。
// 比较只在 S2 做一层：28 位无符号深度比较 + 8 位键比较，结果进寄存器。要写回
// 的数据就是本片段自己的深度和键，不需要再选一次 28–36 位的值。前递用地址相等
// 选 28+8 位，地址相等是窄比较；64 位载荷的比较单独在 ST_TIE_CMP2 占一拍。
// 没有乘法器。
//
// 前递（2 级，与 sru_zbuf 相同）：
//   第 t+2 拍比较时，rd_q 只包含第 t+3 拍以前已经落盘的写入（≤ t-3 的片段）。
//   还没进存储器的只有 S3 里第 t-1 个片段（本拍末尾才写回）和影子寄存器里第 t-2
//   个片段（刚在同一个沿写入）。影子只在 S3 的片段赢了时更新，存的是该片段的
//   (深度, 键)；输了的片段不更新影子，因为没写存储器，更早的赢家与 rd_q 一致。
//
// 并列的处理（冻结 + 重放）：
//   S2 发现（深度, 键）与当前值完全相等时：
//     - 把并列片段搬进 tie_* 寄存器，把它后面已经在 S1 里的那一个片段搬进重放
//       寄存器 rp_*（并列那一拍 s_ready 组合拉低，所以后面不会有新的握手进来），
//       清掉 S1 / S2 / 影子；
//     - 等 S3 的写落盘、DDR 写 FIFO 全部被 DDR 口收下（这时同一个口上先握手的
//       写对后握手的读可见，所以回读一定看到该像素的最新载荷）；
//     - 发一条 DDR 读命令，取回 512 位字，按 addr[2:0] 选出旧载荷，单独一拍比较；
//     - 新的严格小就写片上（深度、键不变也照写）并推一条 DDR 写命令、发 acc 事件；
//       否则什么都不写；
//     - 回到空闲，把 rp_* 里的片段重新送进流水线（重新读片上存储器），然后才放开
//       上游。重放期间 s_ready = 0，所以冻结后再继续时流水线里没有用旧值比较的
//       片段；连续几拍写同一像素、中间夹着并列也正确。
//   并列回读期间 busy = 1，start_clear / start_dump 不接收。
//
// DDR 口（核心时钟，命令口 + 读数据口）：
//   一个字 512 位 = 8 个像素的载荷；像素 addr 在字 addr >> 3 的第 addr[2:0] 个
//   8 字节里（低地址在低位）。写一个像素 = 一条 d_write = 1 的命令，d_be 只有
//   对应那 8 个字节为 1；读 = d_write = 0，读整个字。d_addr = cfg_base + (addr >> 3)。
//   读数据不能反压，按读命令的顺序返回；同一口上命令按握手顺序生效。
//   写命令经 WQ 深的同步 FIFO 送出；s_ready 的快满判据是
//   wf_count + inflight + 1 <= WQ，inflight 是流水线里还没到 S3 的片段数，
//   所以最多再冒出 inflight+1 条写命令也不会溢出。FIFO 真的溢出时由仿真断言抓。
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
// 不用乘法器。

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
    localparam logic [2:0] RF_REQ  = 3'd3;
    localparam logic [2:0] RF_DATA = 3'd4;
    localparam logic [2:0] RF_ACK  = 3'd5;

    // ---------------------------------------------------------------- 信号
    logic [3:0]      state;
    logic [2:0]      rf_state;

    logic [MEMW-1:0] mem [0:NPIX-1];
    logic [AW-1:0]   ra_q;
    logic [AW-1:0]   ra_sel;
    logic [MEMW-1:0] rd_q;
    logic            we;
    logic [AW-1:0]   wa;
    logic [MEMW-1:0] wd;

    logic [AW-1:0]   frag_addr;
    logic [AW-1:0]   dump_ra;
    logic            dump_issue;
    logic            rf_issue;

    logic [3:0]      inflight;
    logic            accept;
    logic            take_ext;
    logic            pipe_empty;
    logic            rf_busy;

    logic            v1, v2, v3;
    logic [AW-1:0]   a1, a2, a3;
    logic [DW-1:0]   d1, d2, d3;
    logic [KW-1:0]   k1, k2, k3;
    logic [PW-1:0]   p1, p2, p3;
    logic [UW-1:0]   u1, u2, u3;
    logic            w3;
    logic            af3;
    logic            fv2;
    logic [AW-1:0]   fa2;
    logic [DW-1:0]   fd2;
    logic [KW-1:0]   fk2;

    logic            tie_v;
    logic [AW-1:0]   tie_a;
    logic [DW-1:0]   tie_d;
    logic [KW-1:0]   tie_k;
    logic [PW-1:0]   tie_p;
    logic [UW-1:0]   tie_u;

    logic            rp_v;
    logic [AW-1:0]   rp_a;
    logic [DW-1:0]   rp_d;
    logic [KW-1:0]   rp_k;
    logic [PW-1:0]   rp_p;
    logic [UW-1:0]   rp_u;

    logic [AW-1:0]   wf_a [0:WQ-1];
    logic [PW-1:0]   wf_p [0:WQ-1];
    int              wf_head;
    int              wf_tail;
    int              wf_count;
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
    logic            clr_we;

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
    int              of_head;
    int              of_tail;
    int              of_count;
    logic            of_full;
    logic            of_advance;
    logic            of_push;
    logic            of_pop;
    logic [AW-1:0]   of_pix;
    logic            of_filled_in;
    logic [DW-1:0]   of_depth_in;
    logic [PW-1:0]   of_payload_in;

    logic            cur_filled;
    logic [DW-1:0]   cur_d;
    logic [KW-1:0]   cur_k;
    logic            use_f1;
    logic            use_f2;
    logic            win;
    logic            tie_go;

    logic            cmd_wr;
    logic            cmd_tie;
    logic            cmd_dump;
    logic            cmd_rd;
    logic [2:0]      wr_lane;
    logic [AW-1:0]   acc_addr;

    // ---------------------------------------------------------------- 片上存储器
    always_ff @(posedge clk) begin
        if (we) begin
            mem[wa] <= wd;
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            ra_q <= '0;
        end else begin
            ra_q <= ra_sel;
        end
    end

    always_ff @(posedge clk) begin
        rd_q <= mem[ra_q];
    end

    // ---------------------------------------------------------------- 读口选择
    always_comb begin
        if (state == ST_DUMP) begin
            ra_sel = dump_issue ? dump_ra : ra_q;
        end else if (rf_issue) begin
            ra_sel = rd_addr;
        end else if (state == ST_IDLE) begin
            ra_sel = frag_addr;
        end else begin
            ra_sel = ra_q;
        end
    end

    // ---------------------------------------------------------------- 组合判据
    assign frag_addr = rp_v ? rp_a : s_addr;
    assign rf_busy   = (rf_state != RF_IDLE);
    assign wf_empty  = (wf_count == 0);

    assign take_ext = s_valid && s_ready;
    assign accept   = (state == ST_IDLE) && (rp_v || take_ext);

    // FIFO 余量：在途片段每个最多冒一条写命令，再加本拍新收的一条。
    assign s_ready = (state == ST_IDLE) && !rp_v && !rf_busy && !tie_go
                     && ((wf_count + int'(inflight) + 1) <= WQ);

    assign pipe_empty = !v1 && !v2 && !v3 && wf_empty;
    assign busy = (state != ST_IDLE) || !pipe_empty || rp_v;

    assign of_full    = (of_count == OFD);
    assign of_advance = push_busy && !of_full;
    assign of_push    = of_advance && (int'(of_pix) < NPIX);
    assign of_pop     = m_valid && m_ready;
    assign clr_we     = (state == ST_CLEAR) && pipe_empty;

    // 清空 / 读出只在空闲、流水线空、没有重放 / 随机读时开始；两者同时只做清空。
    logic clear_start_ok;
    logic dump_start_ok;
    assign clear_start_ok = (state == ST_IDLE) && start_clear && pipe_empty
                            && !rp_v && !rf_busy;
    assign dump_start_ok  = (state == ST_IDLE) && start_dump && !start_clear
                            && pipe_empty && !rp_v && !rf_busy
                            && (of_count == 0);

    // 取当前值：存储器读数据，同地址的在途赢家优先（S3 优先于影子）。
    always_comb begin
        cur_filled = rd_q[MEMW-1];
        cur_d      = rd_q[KW +: DW];
        cur_k      = rd_q[KW-1:0];
        use_f1     = v3 && w3 && (a3 == a2);
        use_f2     = !use_f1 && fv2 && (fa2 == a2);
        if (use_f1) begin
            cur_filled = 1'b1;
            cur_d      = d3;
            cur_k      = k3;
        end else if (use_f2) begin
            cur_filled = 1'b1;
            cur_d      = fd2;
            cur_k      = fk2;
        end
    end

    // 一层比较：28 位深度（加 8 位键）比较，结果进寄存器；不选 28–36 位的值。
    always_comb begin
        win    = 1'b0;
        tie_go = 1'b0;
        if (v2) begin
            if (!cur_filled) begin
                win = 1'b1;
            end else if (d2 < cur_d) begin
                win = 1'b1;
            end else if ((d2 == cur_d) && (k2 < cur_k)) begin
                win = 1'b1;
            end else if ((d2 == cur_d) && (k2 == cur_k)) begin
                tie_go = 1'b1;
            end
        end
    end

    // ---------------------------------------------------------------- 片段流水线
    always_ff @(posedge clk) begin
        if (rst) begin
            v1  <= 1'b0;
            v2  <= 1'b0;
            v3  <= 1'b0;
            w3  <= 1'b0;
            af3 <= 1'b0;
            fv2 <= 1'b0;
            inflight <= 4'd0;
        end else begin
            if (tie_go) begin
                // 并列：S2 进 tie_*，S1 进 rp_*，S1 / S2 / 影子清掉。
                v1  <= 1'b0;
                v2  <= 1'b0;
                v3  <= 1'b0;
                w3  <= 1'b0;
                af3 <= 1'b0;
                fv2 <= 1'b0;
            end else begin
                v1  <= accept;
                v2  <= v1;
                v3  <= v2;
                w3  <= v2 && win;
                af3 <= v2 && win && !cur_filled;
                if (v3 && w3) begin
                    fv2 <= 1'b1;
                    fa2 <= a3;
                    fd2 <= d3;
                    fk2 <= k3;
                end
                if (state != ST_IDLE) begin
                    fv2 <= 1'b0;
                end
            end

            a1 <= frag_addr;
            d1 <= rp_v ? rp_d : s_depth;
            k1 <= rp_v ? rp_k : s_payload[KMSB -: KW];
            p1 <= rp_v ? rp_p : s_payload;
            u1 <= rp_v ? rp_u : s_user;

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

            inflight <= inflight + (accept ? 4'd1 : 4'd0)
                        - (v3 ? 4'd1 : 4'd0)
                        - (tie_go ? 4'd1 : 4'd0)
                        - ((tie_go && v1) ? 4'd1 : 4'd0);
        end
    end

    // ---------------------------------------------------------------- 并列 / 重放寄存器
    always_ff @(posedge clk) begin
        if (rst) begin
            tie_v <= 1'b0;
            rp_v  <= 1'b0;
        end else begin
            if (tie_go) begin
                tie_v <= 1'b1;
                tie_a <= a2;
                tie_d <= d2;
                tie_k <= k2;
                tie_p <= p2;
                tie_u <= u2;
                rp_v  <= v1;
                if (v1) begin
                    rp_a <= a1;
                    rp_d <= d1;
                    rp_k <= k1;
                    rp_p <= p1;
                    rp_u <= u1;
                end
            end else begin
                if (state == ST_TIE_DEC) begin
                    tie_v <= 1'b0;
                end
                if (accept && rp_v) begin
                    rp_v <= 1'b0;
                end
            end
        end
    end

    // ---------------------------------------------------------------- 写入被接受事件
    always_comb begin
        acc_valid = 1'b0;
        acc_first = 1'b0;
        acc_depth = d3;
        acc_user  = u3;
        acc_addr  = a3;
        if (state == ST_TIE_DEC) begin
            acc_valid = tie_win_q;
            acc_first = 1'b0;
            acc_depth = tie_d;
            acc_user  = tie_u;
            acc_addr  = tie_a;
        end else if (state == ST_IDLE) begin
            acc_valid = v3 && w3;
            acc_first = af3;
        end
    end

    // ---------------------------------------------------------------- 片上写口
    assign push_norm = v3 && w3;
    assign push_tie  = (state == ST_TIE_DEC) && tie_win_q;
    assign push_wf   = push_norm || push_tie;

    always_comb begin
        we = 1'b0;
        wa = '0;
        wd = '0;
        if (clr_we) begin
            we = 1'b1;
            wa = clear_addr;
            wd = '0;
        end else if (push_tie) begin
            we = 1'b1;
            wa = tie_a;
            wd = {1'b1, tie_d, tie_k};
        end else if (push_norm) begin
            we = 1'b1;
            wa = a3;
            wd = {1'b1, d3, k3};
        end
    end

    // ---------------------------------------------------------------- DDR 写 FIFO
    always_ff @(posedge clk) begin
        if (rst) begin
            wf_head  <= 0;
            wf_tail  <= 0;
            wf_count <= 0;
        end else begin
            if (push_wf) begin
                wf_a[wf_tail] <= push_tie ? tie_a : a3;
                wf_p[wf_tail] <= push_tie ? tie_p : p3;
                wf_tail <= (wf_tail == WQ - 1) ? 0 : wf_tail + 1;
            end
            if (wf_pop) begin
                wf_head <= (wf_head == WQ - 1) ? 0 : wf_head + 1;
            end
            wf_count <= wf_count + (push_wf ? 1 : 0) - (wf_pop ? 1 : 0);
        end
    end

    // ---------------------------------------------------------------- DDR 命令口
    assign wr_lane = wf_a[wf_head][2:0];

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
            d_addr  = cfg_base + DAW'(wf_a[wf_head] >> 3);
            d_wdata[64*wr_lane +: 64] = wf_p[wf_head];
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
                if (fstep < 4'd10) begin
                    fstep <= fstep + 1'b1;
                end
                if ((fstep >= 4'd2) && (fstep < 4'd10)) begin
                    ibuf[fw[0]][fstep[2:0] - 3'd2] <= {rd_q[MEMW-1], rd_q[KW +: DW]};
                end
                if (fstep == 4'd9) begin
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
            of_head  <= 0;
            of_tail  <= 0;
            of_count <= 0;
        end else begin
            if (of_push) begin
                of_addr[of_tail]    <= of_pix;
                of_filled[of_tail]  <= of_filled_in;
                of_depth[of_tail]   <= of_depth_in;
                of_payload[of_tail] <= of_payload_in;
                of_tail <= (of_tail == OFD - 1) ? 0 : of_tail + 1;
            end
            if (of_pop) begin
                of_head <= (of_head == OFD - 1) ? 0 : of_head + 1;
            end
            of_count <= of_count + (of_push ? 1 : 0) - (of_pop ? 1 : 0);
        end
    end

    assign m_valid   = (of_count != 0);
    assign m_addr    = of_addr[of_head];
    assign m_filled  = of_filled[of_head];
    assign m_depth   = of_depth[of_head];
    assign m_payload = of_payload[of_head];
    assign m_last    = m_valid && (of_addr[of_head] == AW'(NPIX - 1));

    // ---------------------------------------------------------------- 随机读口
    assign rd_ready = (state == ST_IDLE) && pipe_empty && !rp_v && !rf_busy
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
                    if (rd_q[MEMW-1]) begin
                        rf_filled_q <= 1'b1;
                        rf_depth_q  <= rd_q[KW +: DW];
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
                    if (tie_go) begin
                        state <= ST_TIE_WAIT;
                    end else if (clear_start_ok) begin
                        state      <= ST_CLEAR;
                        clear_addr <= '0;
                    end else if (dump_start_ok) begin
                        state <= ST_DUMP;
                    end
                end
                ST_CLEAR: begin
                    if (pipe_empty) begin
                        clear_addr <= clear_addr + 1'b1;
                        if (int'(clear_addr) == NPIX - 1) begin
                            state <= ST_IDLE;
                        end
                    end
                end
                ST_DUMP: begin
                    if ((int'(dp_word) == NWORDS) && (of_count == 0)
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
            if (wf_count > WQ) begin
                $display("ZBUF_SPLIT_WF_OVF count=%0d depth=%0d", wf_count, WQ);
                $fatal(1);
            end
            if (inflight > 4'd3) begin
                $display("ZBUF_SPLIT_INFLIGHT n=%0d", inflight);
                $fatal(1);
            end
            if (tie_go && (state != ST_IDLE)) begin
                $display("ZBUF_SPLIT_TIE_STATE state=%0d", state);
                $fatal(1);
            end
            if (tie_v && (state == ST_IDLE)) begin
                $display("ZBUF_SPLIT_TIE_IDLE");
                $fatal(1);
            end
        end
    end
    // synthesis translate_on

endmodule
`default_nettype wire
