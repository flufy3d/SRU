`default_nettype none
// sru_dma_ddr：PCIe 硬核的两个 256 位 DMA 数据主端口与两路 DDR 的 H 口之间的桥。
//
// 端口与地址（docs/board.md 2.3 节）：
//   rdm_*：硬核读 DMA 主端口（把主机数据写进 FPGA），Avalon 写突发 1–16 拍，每拍 32 字节；
//   wrm_*：硬核写 DMA 主端口（把 FPGA 数据发给主机），读突发 1–16 拍，读数据流水返回；
//   a_* / b_*：两路 DDR 的 H 口，一条命令一个 512 位字（64 字节）。
//
// 地址：addr[30:0] 是路内字节地址，addr[31] 选路（0 = A，1 = B），addr[63:32] 忽略；
// 字地址 = addr[30:6]，addr[5] 选低半（0）/ 高半（1）。地址 32 字节对齐。
//
// 写方向（rdm → DDR）：
//   - 同一突发里相邻的低半、高半两拍合成一条全字写，be 各取两拍的 byteenable；
//   - 落单的半拍（从高半开始的第一拍、在低半结束的最后一拍、长度 1）发一条只带半边
//     掩码的写，另一半 be 为 0；落单低半拍若是突发最后一拍立刻发，否则等同一突发的
//     下一拍（一定是同一个字的高半）；
//   - 写命令先进 WCD 项的命令缓冲，rdm_waitrequest 由寄存器驱动；寄存器规则是
//     「下一拍缓冲占用 >= WCD-1 就挡住」，所以被接收的一拍（waitrequest 为低）一定
//     还有一个空位放它的命令，不会丢。下游一直 ready 时 waitrequest 恒低，每拍收
//     一拍数据，每两拍一条全字写。
//
// 读方向（wrm → DDR → 硬核）：
//   - 一条读突发覆盖 1–9 个字，每个覆盖到的字发一条 DDR 读；读回后按拍输出，同一个
//     字的两个半拍只读一次 DDR。首拍是高半时，第一个字只输出高半；末拍落在低半时，
//     最后一个字只输出低半。
//   - 在途读用深度 RQ 的记账 FIFO：每条已交给命令口（还没从 H 口取回数据）的字读压
//     一项 {路, 先出哪半, 是否两拍}。返回拍缓冲里还没送完的字另外计数，两者之和
//     （加上新突发要占的字数）到 RQ 就拉高 wrm_waitrequest。
//   - 读命令流水发出，不等数据回来；A、B 两路的读可以交替，数据严格按记账 FIFO 的
//     全局命令顺序取。r_ready 只在对头的路且返回拍缓冲放得下时才拉高，所以下游可以
//     反压，不丢数据；硬核一侧的 readdatavalid 只在我们有数据时给出，不会反过来被
//     下游挡住。
//   - 连续 16 拍读突发的稳态是每拍一个 readdatavalid（返回拍缓冲深 4 足够掩盖
//     「一个字两拍」与命令/返回流水之间的抖动）。
//
// 命令口：写、读共用每路的 c_*，每条路一个轮转仲裁器，输出寄存；c_valid 不组合依赖
// c_ready。对同一路，同一方向的命令保持接收顺序。
//
// 跨路突发：突发内 addr[31] 变了就置粘滞的 err_cross，这种突发的行为不保证（写命令
// 仍按各拍自己的地址落盘，读只读首拍所在的那路）。
//
// 复位：同步高有效，清空全部状态；与 sru_ddr_chan 的 h_rst 用同一个外壳复位（读在途
// 时单独复位本单元会丢 H 口返回顺序，见 docs/board.md 3.3 节）。
// 没有上电初值；可综合代码里没有 initial。
module sru_dma_ddr #(
    parameter int RQ     = 16,      // 在途读记账 FIFO 深度（条字读），>= 9
    parameter int WCD    = 4,       // 写命令缓冲深度，>= 3（= 2 时全速会被自己的 ready 挡住）
    parameter int BDEPTH = 4        // 读返回 256 位拍缓冲深度，2 的幂，>= 4
) (
    input  wire logic         clk,
    input  wire logic         rst,              // 同步高有效

    // 硬核读 DMA 主端口（主机 → FPGA；本单元是写从端）
    input  wire logic [63:0]  rdm_address,
    input  wire logic         rdm_write,
    input  wire logic [255:0] rdm_writedata,
    input  wire logic [31:0]  rdm_byteenable,
    input  wire logic [4:0]   rdm_burstcount,
    output logic              rdm_waitrequest,

    // 硬核写 DMA 主端口（FPGA → 主机；本单元是读从端）
    input  wire logic [63:0]  wrm_address,
    input  wire logic         wrm_read,
    input  wire logic [4:0]   wrm_burstcount,
    output logic              wrm_waitrequest,
    output logic [255:0]      wrm_readdata,
    output logic              wrm_readdatavalid,

    // H 口 A（0 路）
    output logic              a_c_valid,
    input  wire logic         a_c_ready,
    output logic              a_c_write,
    output logic [24:0]       a_c_addr,
    output logic [511:0]      a_c_wdata,
    output logic [63:0]       a_c_be,
    input  wire logic         a_r_valid,
    output logic              a_r_ready,
    input  wire logic [511:0] a_r_data,

    // H 口 B（1 路）
    output logic              b_c_valid,
    input  wire logic         b_c_ready,
    output logic              b_c_write,
    output logic [24:0]       b_c_addr,
    output logic [511:0]      b_c_wdata,
    output logic [63:0]       b_c_be,
    input  wire logic         b_r_valid,
    output logic              b_r_ready,
    input  wire logic [511:0] b_r_data,

    // 统计（复位清零，回绕）
    output logic [31:0]       st_wr_words,      // 发给下游的 DDR 写命令数
    output logic [31:0]       st_rd_words,      // 发给下游的 DDR 读命令数
    output logic              err_cross         // 粘滞：有突发跨了路边界
);

    localparam int WCW = 1 + 25 + 512 + 64;   // 写命令字 {port, addr, wdata, be}
    localparam int WCWP = $clog2(WCD + 1);
    localparam logic [WCWP-1:0] WCD_LIM = (WCD - 1);
    localparam int RQW = $clog2(RQ + 1);
    localparam logic [6:0] RQ_CAP = RQ;
    localparam int BDW = $clog2(BDEPTH);
    localparam int BDC = $clog2(BDEPTH + 1);
    localparam logic [BDC-1:0] BD_CAP = BDEPTH;

    // ------------------------------------------------------------------ 端口数组
    logic [1:0]   h_c_valid, h_c_ready, h_c_write;
    logic [24:0]  h_c_addr  [0:1];
    logic [511:0] h_c_wdata [0:1];
    logic [63:0]  h_c_be    [0:1];
    logic [1:0]   h_r_valid, h_r_ready;
    logic [511:0] h_r_data  [0:1];

    assign h_c_ready[0] = a_c_ready;
    assign h_c_ready[1] = b_c_ready;
    assign h_r_valid[0] = a_r_valid;
    assign h_r_valid[1] = b_r_valid;
    assign h_r_data[0]  = a_r_data;
    assign h_r_data[1]  = b_r_data;

    assign a_c_valid = h_c_valid[0];
    assign a_c_write = h_c_write[0];
    assign a_c_addr  = h_c_addr[0];
    assign a_c_wdata = h_c_wdata[0];
    assign a_c_be    = h_c_be[0];
    assign b_c_valid = h_c_valid[1];
    assign b_c_write = h_c_write[1];
    assign b_c_addr  = h_c_addr[1];
    assign b_c_wdata = h_c_wdata[1];
    assign b_c_be    = h_c_be[1];

    // ------------------------------------------------------------------ 写方向：拍跟踪
    logic [31:0] wb_addr;         // 下一拍在突发里的字节地址（只在突发中途有效）
    logic [4:0]  wb_rem;          // 当前突发还剩几拍（含当前这一拍）
    logic        wb_active;       // 突发中途
    logic        wb_path0;        // 本突发第一拍的 addr[31]

    logic [31:0] in_addr;
    logic [4:0]  in_rem;
    logic        in_first, in_half, in_last, in_cross;
    logic        accept_beat;

    assign in_addr  = wb_active ? wb_addr : rdm_address[31:0];
    assign in_rem   = wb_active ? wb_rem  : rdm_burstcount;
    assign in_first = !wb_active;
    assign in_half  = in_addr[5];
    assign in_last  = (in_rem == 5'd1);
    assign in_cross = !in_first && (in_addr[31] != wb_path0);

    assign accept_beat = rdm_write && !rdm_waitrequest;

    // ------------------------------------------------------------------ 写命令缓冲
    // 写命令缓冲只有 WCD（默认 4）项，用寄存器：被推断成 M20K 时「存储器读出 → 仲裁」是 PCIe 时钟域
    // 最差的路径（2026-11-25 外壳第三次编译，−0.56 ns）。
    (* ramstyle = "logic" *) logic [WCW-1:0]  wcmd_mem [0:WCD-1];
    logic [WCWP-1:0] wcmd_wp, wcmd_rp, wcmd_cnt;
    logic            wcmd_push, wcmd_pop, wcmd_v;
    logic [WCW-1:0]  wcmd_head;
    logic            wcmd_port;
    logic [24:0]     wcmd_addr;
    logic [511:0]    wcmd_data;
    logic [63:0]     wcmd_be;

    logic            pend_valid;      // 等高半的落单低半拍
    logic [255:0]    pend_data;
    logic [31:0]     pend_be;
    logic [24:0]     pend_addr;
    logic            pend_port;

    logic            merge_push;
    logic [WCW-1:0]  merge_entry;
    logic [24:0]     mg_addr;
    logic [511:0]    mg_data;
    logic [63:0]     mg_be;
    logic            mg_port;

    logic [WCWP-1:0] wcmd_cnt_next;

    assign wcmd_v    = (wcmd_cnt != '0);
    assign wcmd_head = wcmd_mem[wcmd_rp];
    assign wcmd_port = wcmd_head[WCW-1];
    assign wcmd_addr = wcmd_head[576 +: 25];
    assign wcmd_data = wcmd_head[64 +: 512];
    assign wcmd_be   = wcmd_head[0 +: 64];

    // 合并规则（只在同一突发内合并：低半之后等同一突发的下一拍）：
    //   高半 + 挂起的低半  → 全字写，低半用挂起的数据 / 掩码；
    //   高半、没有挂起     → 只写高半；
    //   低半、突发最后一拍 → 只写低半；
    //   低半、不是最后一拍 → 挂起，等下一拍。
    always_comb begin
        merge_push = 1'b0;
        merge_entry = '0;
        mg_addr = '0;
        mg_data = '0;
        mg_be   = '0;
        mg_port = 1'b0;
        if (accept_beat) begin
            if (!in_half && !in_last) begin
                // 挂起，本拍不产生命令
            end else if (!in_half) begin
                mg_port = in_addr[31];
                mg_addr = in_addr[30:6];
                mg_data = {256'd0, rdm_writedata};
                mg_be   = {32'd0, rdm_byteenable};
                merge_push = 1'b1;
            end else if (pend_valid && !in_first) begin
                mg_port = pend_port;
                mg_addr = pend_addr;
                mg_data = {rdm_writedata, pend_data};
                mg_be   = {rdm_byteenable, pend_be};
                merge_push = 1'b1;
            end else begin
                mg_port = in_addr[31];
                mg_addr = in_addr[30:6];
                mg_data = {rdm_writedata, 256'd0};
                mg_be   = {rdm_byteenable, 32'd0};
                merge_push = 1'b1;
            end
        end
        merge_entry = {mg_port, mg_addr, mg_data, mg_be};
    end

    assign wcmd_push = merge_push;

    // 下一拍的缓冲占用；waitrequest 用「留一项余量」：下一拍占用 >= WCD-1 就挡住。
    // 由此被接收的一拍看到的是占用 <= WCD-2，一定有位置放它的命令。
    always_comb begin
        wcmd_cnt_next = wcmd_cnt + (wcmd_push ? 1'b1 : 1'b0)
                                 - (wcmd_pop  ? 1'b1 : 1'b0);
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            rdm_waitrequest <= 1'b1;
        end else begin
            rdm_waitrequest <= (wcmd_cnt_next >= WCD_LIM);
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            wcmd_wp <= '0;
            wcmd_rp <= '0;
            wcmd_cnt <= '0;
        end else begin
            if (wcmd_push) begin
                wcmd_mem[wcmd_wp] <= merge_entry;
                wcmd_wp <= (wcmd_wp == WCWP'(WCD - 1)) ? '0 : wcmd_wp + 1'b1;
            end
            if (wcmd_pop) begin
                wcmd_rp <= (wcmd_rp == WCWP'(WCD - 1)) ? '0 : wcmd_rp + 1'b1;
            end
            wcmd_cnt <= wcmd_cnt_next;
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            wb_addr   <= '0;
            wb_rem    <= '0;
            wb_active <= 1'b0;
            wb_path0  <= 1'b0;
            pend_valid <= 1'b0;
            pend_data <= '0;
            pend_be   <= '0;
            pend_addr <= '0;
            pend_port <= 1'b0;
        end else if (accept_beat) begin
            if (in_first) begin
                wb_path0 <= in_addr[31];
            end
            if (in_last) begin
                wb_active <= 1'b0;
                wb_rem    <= '0;
            end else begin
                wb_active <= 1'b1;
                wb_rem    <= in_rem - 5'd1;
            end
            wb_addr <= in_addr + 32'd32;

            if (!in_half && !in_last) begin
                pend_valid <= 1'b1;
                pend_data  <= rdm_writedata;
                pend_be    <= rdm_byteenable;
                pend_addr  <= in_addr[30:6];
                pend_port  <= in_addr[31];
            end else begin
                pend_valid <= 1'b0;
            end
        end
    end

    // ------------------------------------------------------------------ 读方向：记账 FIFO
    // 记账队列只有 3 位宽，用寄存器：被推断成 M20K 时「存储器读出 → 选路 → 下游 FIFO 弹出」
    // 是 PCIe 时钟域最差的路径（2026-11-24 外壳第二次编译，−0.86 ns）。
    (* ramstyle = "logic" *) logic [2:0]      rq_mem [0:RQ-1];
    logic [RQW-1:0]  rq_wp, rq_rp, rq_cnt;
    logic            rq_push, rq_pop, rq_v;
    logic [2:0]      rq_head;
    logic            rd_port, rd_first_hi, rd_two;

    assign rq_v = (rq_cnt != '0);
    // 队头另存一份寄存器 rq_head（2026-11-25 外壳第四次编译：「rq_mem 十六选一 → 选路 → 取数 →
    // 通道返回 FIFO 弹出 → MLAB 读出」是 PCIe 时钟域最差的自有路径，−0.09 ns）。每拍按「弹不弹」
    // 在当前读位置和下一个读位置之间选，正被写入的那一项直接取新值。
    // （逻辑在下面「记账 FIFO 指针」处，rc_* 声明之后。）
    assign rd_port     = rq_head[2];
    assign rd_first_hi = rq_head[1];
    assign rd_two      = rq_head[0];

    // ------------------------------------------------------------------ 读返回拍缓冲
    logic [255:0]    bmem  [0:BDEPTH-1];
    logic            bflag [0:BDEPTH-1];    // 1 = 本拍是这个字的最后一拍
    logic [BDW-1:0]  bwp, brp;
    logic [BDC-1:0]  bcnt;
    logic [2:0]      buf_words;             // 缓冲里没送完的字数（0..BDEPTH）
    logic            beat_pop, accept_word, buf_room;
    logic [BDW-1:0]  bwp1;
    logic [BDC-1:0]  bcnt_avail, bcnt_need;
    logic [1:0]      beat_need, push_beats;

    assign beat_pop = (bcnt != '0);
    assign bwp1 = (bwp == BDW'(BDEPTH - 1)) ? '0 : bwp + 1'b1;
    assign beat_need = rd_two ? 2'd2 : 2'd1;
    assign push_beats = accept_word ? beat_need : 2'd0;
    assign bcnt_avail = bcnt - (beat_pop ? 1'b1 : 1'b0);
    assign bcnt_need = bcnt_avail + {1'b0, beat_need};
    assign buf_room = (bcnt_need <= BD_CAP);
    assign accept_word = rq_v && h_r_valid[rd_port] && buf_room;

    assign h_r_ready[0] = accept_word && !rd_port;
    assign h_r_ready[1] = accept_word &&  rd_port;
    assign a_r_ready = h_r_ready[0];
    assign b_r_ready = h_r_ready[1];

    assign wrm_readdatavalid = (bcnt != '0);
    assign wrm_readdata = bmem[brp];

    always_ff @(posedge clk) begin
        if (rst) begin
            bwp <= '0;
            brp <= '0;
            bcnt <= '0;
            buf_words <= '0;
        end else begin
            if (accept_word) begin
                if (rd_first_hi) begin
                    bmem[bwp] <= h_r_data[rd_port][511:256];
                end else begin
                    bmem[bwp] <= h_r_data[rd_port][255:0];
                end
                bflag[bwp] <= rd_two ? 1'b0 : 1'b1;
                if (rd_two) begin
                    if (rd_first_hi) begin
                        bmem[bwp1] <= h_r_data[rd_port][255:0];
                    end else begin
                        bmem[bwp1] <= h_r_data[rd_port][511:256];
                    end
                    bflag[bwp1] <= 1'b1;
                end
            end
            if (beat_pop) begin
                brp <= (brp == BDW'(BDEPTH - 1)) ? '0 : brp + 1'b1;
            end
            bwp <= bwp + push_beats;
            bcnt <= bcnt + {1'b0, push_beats} - (beat_pop ? 1'b1 : 1'b0);
            buf_words <= buf_words + (accept_word ? 1'b1 : 1'b0)
                                    - ((beat_pop && bflag[brp]) ? 1'b1 : 1'b0);
        end
    end

    // ------------------------------------------------------------------ 读突发分解
    logic        rb_active;
    logic [4:0]  rb_n;
    logic [5:0]  rb_inext;
    logic [24:0] rb_waddr;
    logic        rb_a5, rb_port;

    logic [5:0]  rb_left, rb_step;
    logic        rc_valid, rc_accept, rc_two, rc_first_hi, rc_port;
    logic [24:0] rc_addr;

    logic [5:0]  in_words6, in_n6;
    logic [25:0] rb_last_word;
    logic        rb_accept, rb_cross;
    logic [6:0]  rd_used;

    // 空闲时 wrm_burstcount 可能是 0；按 1 算，别让 waitrequest 空闲时为高。
    assign in_n6 = (wrm_burstcount == 5'd0) ? 6'd1 : {1'b0, wrm_burstcount};
    assign in_words6 = (({5'd0, wrm_address[5]} + in_n6 - 6'd1) >> 1) + 6'd1;
    assign rb_last_word = {1'b0, wrm_address[30:6]} + {20'd0, in_words6} - 26'd1;
    assign rb_cross = rb_last_word[25];

    // 在途读 = 记账 FIFO 占用 + 返回拍缓冲里没送完的字；有一条读突发在分解时也挡住新突发。
    // 新突发只要求至少一个空位；它的字随空位逐个发出，记账 FIFO 不会溢出。
    assign rd_used = {2'd0, rq_cnt} + {4'd0, buf_words};
    // 「还有空位」先寄存一拍（2026-11-25 外壳第四次编译：「buf_words → 求和 → 比较 → waitrequest →
    // 端口单元的寄存器使能」−0.07 ns）。寄存的值晚一拍，这一拍里在途数最多再加一，所以门槛收紧
    // 一格：在途 + 1 < RQ 才算有空位，等于记账 FIFO 少用一格。
    logic rd_room;
    always_ff @(posedge clk) begin
        if (rst) rd_room <= 1'b0;
        else     rd_room <= (rd_used + 7'd1) < RQ_CAP;
    end
    assign wrm_waitrequest = rb_active || !rd_room;

    assign rb_accept = wrm_read && !wrm_waitrequest;

    assign rc_valid = rb_active && rd_room;
    assign rc_port = rb_port;
    assign rc_addr = rb_waddr;
    assign rb_left = {1'b0, rb_n} - rb_inext;
    // 首拍是高半时第一个字只有一拍；其余每个字最多两拍（先低后高）。
    assign rc_two = ((rb_inext != 6'd0) || !rb_a5) && (rb_left >= 6'd2);
    assign rc_first_hi = rb_a5 ^ rb_inext[0];
    assign rb_step = rc_two ? 6'd2 : 6'd1;

    always_ff @(posedge clk) begin
        if (rst) begin
            rb_active <= 1'b0;
            rb_n      <= '0;
            rb_inext  <= '0;
            rb_waddr  <= '0;
            rb_a5     <= 1'b0;
            rb_port   <= 1'b0;
        end else if (rb_accept) begin
            rb_active <= 1'b1;
            rb_n      <= wrm_burstcount;
            rb_inext  <= '0;
            rb_waddr  <= wrm_address[30:6];
            rb_a5     <= wrm_address[5];
            rb_port   <= wrm_address[31];
        end else if (rc_accept) begin
            rb_inext <= rb_inext + rb_step;
            rb_waddr <= rb_waddr + 25'd1;
            if ((rb_inext + rb_step) >= {1'b0, rb_n}) begin
                rb_active <= 1'b0;
            end
        end
    end

    assign rq_push = rc_accept;
    assign rq_pop  = accept_word;

    logic [RQW-1:0]  rq_rp1;
    logic [2:0]      rq_new, rq_cand0, rq_cand1;
    assign rq_rp1   = (rq_rp == RQW'(RQ - 1)) ? '0 : rq_rp + 1'b1;
    assign rq_new   = {rc_port, rc_first_hi, rc_two};
    assign rq_cand0 = (rq_push && (rq_wp == rq_rp))  ? rq_new : rq_mem[rq_rp];
    assign rq_cand1 = (rq_push && (rq_wp == rq_rp1)) ? rq_new : rq_mem[rq_rp1];
    always_ff @(posedge clk) begin
        rq_head <= rq_pop ? rq_cand1 : rq_cand0;
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            rq_wp  <= '0;
            rq_rp  <= '0;
            rq_cnt <= '0;
        end else begin
            if (rq_push) begin
                rq_mem[rq_wp] <= {rc_port, rc_first_hi, rc_two};
                rq_wp <= (rq_wp == RQW'(RQ - 1)) ? '0 : rq_wp + 1'b1;
            end
            if (rq_pop) begin
                rq_rp <= (rq_rp == RQW'(RQ - 1)) ? '0 : rq_rp + 1'b1;
            end
            rq_cnt <= rq_cnt + (rq_push ? 1'b1 : 1'b0) - (rq_pop ? 1'b1 : 0);
        end
    end

    // ------------------------------------------------------------------ 命令口轮转仲裁
    logic [1:0]   arb_v;
    logic [1:0]   arb_wr;
    logic [24:0]  arb_addr  [0:1];
    logic [511:0] arb_wdata [0:1];
    logic [63:0]  arb_be    [0:1];
    logic [1:0]   arb_rr;
    logic [1:0]   arb_load, arb_take, arb_pick_wr;
    logic [1:0]   wr_avail, rd_avail, arb_rd_take;

    generate
        for (genvar p = 0; p < 2; p++) begin : g_arb
            assign wr_avail[p] = wcmd_v && (wcmd_port == 1'(p));
            assign rd_avail[p] = rc_valid && (rc_port  == 1'(p));
            assign arb_take[p] = arb_v[p] && h_c_ready[p];
            assign arb_load[p] = (wr_avail[p] || rd_avail[p]) && (!arb_v[p] || h_c_ready[p]);
            // 两路都请求时轮转；否则谁有就给谁。
            assign arb_pick_wr[p] = wr_avail[p] && (!rd_avail[p] || (arb_rr[p] == 1'b0));
            assign arb_rd_take[p] = arb_load[p] && !arb_pick_wr[p];
            assign h_c_valid[p] = arb_v[p];
            assign h_c_write[p] = arb_wr[p];
            assign h_c_addr[p]  = arb_addr[p];
            assign h_c_wdata[p] = arb_wdata[p];
            assign h_c_be[p]    = arb_be[p];
        end
    endgenerate

    assign wcmd_pop = (arb_load[0] && arb_pick_wr[0]) || (arb_load[1] && arb_pick_wr[1]);
    assign rc_accept = arb_rd_take[0] || arb_rd_take[1];

    always_ff @(posedge clk) begin
        if (rst) begin
            arb_v  <= 2'd0;
            arb_wr <= 2'd0;
            arb_rr <= 2'd0;
        end else begin
            for (int p = 0; p < 2; p++) begin
                if (arb_load[p]) begin
                    arb_v[p]  <= 1'b1;
                    arb_wr[p] <= arb_pick_wr[p];
                    arb_addr[p]  <= arb_pick_wr[p] ? wcmd_addr : rc_addr;
                    arb_wdata[p] <= arb_pick_wr[p] ? wcmd_data : 512'd0;
                    arb_be[p]    <= arb_pick_wr[p] ? wcmd_be   : 64'd0;
                    arb_rr[p] <= !arb_pick_wr[p];
                end else if (arb_take[p]) begin
                    arb_v[p] <= 1'b0;
                end
            end
        end
    end

    // ------------------------------------------------------------------ 统计 / 跨路标志
    // 增量先寄存一拍再加（计数晚一拍；2026-11-25 外壳第五次编译这条差 0.22 ns）。
    logic [1:0] wr_inc, rd_inc, wr_inc_q, rd_inc_q;

    assign wr_inc = {1'b0, (h_c_valid[1] && h_c_ready[1] &&  h_c_write[1])}
                  + {1'b0, (h_c_valid[0] && h_c_ready[0] &&  h_c_write[0])};
    assign rd_inc = {1'b0, (h_c_valid[1] && h_c_ready[1] && !h_c_write[1])}
                  + {1'b0, (h_c_valid[0] && h_c_ready[0] && !h_c_write[0])};

    always_ff @(posedge clk) begin
        if (rst) begin
            st_wr_words <= '0;
            st_rd_words <= '0;
            err_cross   <= 1'b0;
            wr_inc_q    <= '0;
            rd_inc_q    <= '0;
        end else begin
            wr_inc_q    <= wr_inc;
            rd_inc_q    <= rd_inc;
            st_wr_words <= st_wr_words + {30'd0, wr_inc_q};
            st_rd_words <= st_rd_words + {30'd0, rd_inc_q};
            if ((accept_beat && in_cross) || (rb_accept && rb_cross)) begin
                err_cross <= 1'b1;
            end
        end
    end

    // ------------------------------------------------------------------ 仿真检查
    // synthesis translate_off
    always_ff @(posedge clk) begin
        if (!rst) begin
            if (wcmd_push && (wcmd_cnt >= WCWP'(WCD))) begin
                $display("DMA_DDR_WCMD_OVF cnt=%0d", wcmd_cnt);
                $fatal(1);
            end
            if (rq_push && (rq_cnt == RQW'(RQ))) begin
                $display("DMA_DDR_RQ_OVF");
                $fatal(1);
            end
            if (accept_word && (bcnt_need > BD_CAP)) begin
                $display("DMA_DDR_BEAT_OVF");
                $fatal(1);
            end
            if (accept_beat && in_first && (rdm_burstcount == 5'd0)) begin
                $display("DMA_DDR_BURST_ZERO");
                $fatal(1);
            end
            if (accept_beat && in_last && !in_half && pend_valid) begin
                $display("DMA_DDR_PEND_AT_BURST_END");
                $fatal(1);
            end
        end
    end
    // synthesis translate_on

endmodule
`default_nettype wire
