`default_nettype none
// 突发读适配：上游的突发读口（起始字地址 + 字数减 1）→ 外壳 DDR 口的一条命令一个字。
//
// 上游（与 sru_rd_arb 的主端口一侧相同）：
//   `rd_cmd_valid / rd_cmd_ready` 命令，`rd_cmd_addr` 是这一串的第一个字地址，
//   `rd_cmd_len` 是「字数减 1」；数据 `rd_dat_valid / rd_dat_ready` 按命令的先后
//   顺序回来，每条突发的最后一个字带 `rd_dat_last`。
//
// 下游（外壳 DDR 口，只发读；`c_write` 由外面接 0）：
//   `c_valid / c_ready / c_addr` 一条命令一个字，地址逐字加 1；
//   `r_valid / r_ready / r_data` 读数据，按命令顺序返回，可以反压。
//
// 做法：
//   - 一条突发命令展开成 `len + 1` 条单字读。命令直接进一个深度 2 的小队列
//     （当前突发的剩余字 + 下一条命令），当前突发发完就地换下一条，不需要等数据回来，
//     所以稳态每拍一条读命令（包括连续的单字突发），也不在突发边界上留空拍。
//   - 在途字用一个 OUTSTANDING 深的「是不是 last」FIFO 记账：每发一条单字读压一位，
//     收到一个字弹一位。FIFO 满时停发读命令（`c_valid` 为 0），不丢、不受上游影响。
//   - 命令输出是一级寄存器（`c_valid / c_addr`），`c_valid` 不组合依赖 `c_ready`；
//     数据输出也是一级寄存器，`r_ready = 输出寄存器空 或 这一拍被上游收下`，
//     所以没有从 `r_valid` 到 `c_valid` 的组合路径，稳态每拍一个数据字。
//   - 上游可以在这条突发的数据还没回完时发下一条命令：命令队列深度 2 与 last FIFO
//     互不影响，`rd_cmd_ready` 也不看数据侧。
//
// 没有上电初值、没有 `initial`；控制寄存器（状态、valid、指针、计数）都由同步高有效
// 复位 `rst` 赋值，数据寄存器（`c_addr` 以外的输出数据）不复位。
module sru_rd_adapt #(
    parameter int OUTSTANDING = 32          // 在途读字数（last FIFO 深度）
) (
    input  wire logic         clk,
    input  wire logic         rst,

    // 上游：突发读口
    input  wire logic         rd_cmd_valid,
    output logic              rd_cmd_ready,
    input  wire logic [24:0]  rd_cmd_addr,
    input  wire logic [6:0]   rd_cmd_len,
    output logic              rd_dat_valid,
    input  wire logic         rd_dat_ready,
    output logic [511:0]      rd_dat_data,
    output logic              rd_dat_last,

    // 下游：DDR 口（只发读）
    output logic              c_valid,
    input  wire logic         c_ready,
    output logic [24:0]       c_addr,
    input  wire logic         r_valid,
    output logic              r_ready,
    input  wire logic [511:0] r_data
);

    localparam int CNTW = $clog2(OUTSTANDING + 1);
    localparam int PTRW = (OUTSTANDING <= 1) ? 1 : $clog2(OUTSTANDING);
    localparam int CQW  = 2;                          // 命令队列深度固定 2
    localparam int CQWW = 1;                          // 队列指针 1 位

    // ---- 命令队列（深度 2：下一条命令最多提前一条）----
    logic [24:0]  q_addr [0:CQW-1];
    logic [6:0]   q_len  [0:CQW-1];
    logic [CQWW-1:0] q_rp;
    logic [CQWW-1:0] q_wp;
    logic [1:0]   q_cnt;

    // ---- 当前正在展开的突发：还剩 cur_left 个字（1..127），cur_addr 是下一个字地址 ----
    logic         cur_active;
    logic [24:0]  cur_addr;
    logic [6:0]   cur_left;

    // ---- 命令输出寄存器 ----
    logic         c_valid_r;
    logic [24:0]  c_addr_r;

    // ---- 在途 last FIFO ----
    logic         last_mem [0:OUTSTANDING-1];
    logic [PTRW-1:0] lf_rp, lf_wp;
    logic [CNTW-1:0] lf_cnt;

    // ---- 读数据输出寄存器（一级弹性缓冲）----
    logic         wd_valid;
    logic [511:0] wd_data;
    logic         wd_last;

    // ------------------------------------------------------------------ 命令侧
    wire logic        src_cur;
    wire logic        src_head;
    wire logic [24:0] src_addr;
    wire logic [6:0]  src_last;
    wire logic        can_issue;
    wire logic        o_ready;
    wire logic        i_fire;
    wire logic        pop_cmd;

    assign src_cur  = cur_active;
    assign src_head = !cur_active && (q_cnt != 2'd0);
    assign src_addr = src_cur ? cur_addr : q_addr[q_rp];
    assign src_last = src_cur ? (cur_left == 7'd1) : (q_len[q_rp] == 7'd0);

    // 内部可发 + 命令输出寄存器这一拍能换条：稳态每拍一条。
    assign can_issue = (src_cur || src_head) && (lf_cnt != CNTW'(OUTSTANDING));
    assign o_ready   = !c_valid_r || c_ready;
    assign i_fire    = can_issue && o_ready;
    assign pop_cmd   = i_fire && !src_cur;           // 从队列头取出一条新命令

    assign rd_cmd_ready = (q_cnt != 2'd2) || pop_cmd;

    // 队列里还有空位（或这一拍正好空出）时收下一条命令；当前突发未发完时它排在后面。
    always_ff @(posedge clk) begin
        if (rst) begin
            q_rp <= '0;
            q_wp <= '0;
            q_cnt <= 2'd0;
            cur_active <= 1'b0;
            cur_addr   <= 25'd0;
            cur_left   <= 7'd0;
            c_valid_r  <= 1'b0;
            c_addr_r   <= 25'd0;
        end else begin
            // 命令输出寄存器：这一拍被收下就先清掉，随后 i_fire 可以装下一条。
            if (c_valid_r && c_ready) begin
                c_valid_r <= 1'b0;
            end
            if (i_fire) begin
                c_valid_r <= 1'b1;
                c_addr_r  <= src_addr;
            end

            // 当前突发的状态推进。
            if (i_fire) begin
                if (src_cur) begin
                    cur_addr <= cur_addr + 25'd1;
                    if (cur_left == 7'd1) begin
                        cur_active <= 1'b0;
                    end else begin
                        cur_left <= cur_left - 7'd1;
                    end
                end else begin
                    // 从队列头开始一条突发；第一条已经在这一拍发出。
                    if (q_len[q_rp] == 7'd0) begin
                        cur_active <= 1'b0;
                    end else begin
                        cur_active <= 1'b1;
                        cur_addr   <= q_addr[q_rp] + 25'd1;
                        cur_left   <= q_len[q_rp];
                    end
                end
            end

            // 队列指针与计数。
            if (pop_cmd) begin
                q_rp <= q_rp + CQWW'(1);
            end
            if (rd_cmd_valid && rd_cmd_ready) begin
                q_addr[q_wp] <= rd_cmd_addr;
                q_len[q_wp]  <= rd_cmd_len;
                q_wp         <= q_wp + CQWW'(1);
            end
            q_cnt <= q_cnt + (rd_cmd_valid && rd_cmd_ready ? 2'd1 : 2'd0)
                             - (pop_cmd ? 2'd1 : 2'd0);
        end
    end

    // ------------------------------------------------------------------ 数据侧
    assign r_ready      = !wd_valid || rd_dat_ready;
    assign rd_dat_valid = wd_valid;
    assign rd_dat_data  = wd_data;
    assign rd_dat_last  = wd_last;

    wire logic pop_data;
    assign pop_data = r_valid && r_ready;

    always_ff @(posedge clk) begin
        if (rst) begin
            lf_rp   <= '0;
            lf_wp   <= '0;
            lf_cnt  <= '0;
            wd_valid <= 1'b0;
            wd_last  <= 1'b0;
        end else begin
            // 数据输出寄存器被上游收下就先清掉；同一拍有新字装进来时下面重新置 1。
            if (wd_valid && rd_dat_ready) begin
                wd_valid <= 1'b0;
                wd_last  <= 1'b0;
            end
            if (pop_data) begin
                wd_valid <= 1'b1;
                wd_data  <= r_data;
                wd_last  <= last_mem[lf_rp];
            end

            // 在途 last FIFO。
            if (i_fire) begin
                last_mem[lf_wp] <= src_last;
                lf_wp <= (lf_wp == PTRW'(OUTSTANDING - 1)) ? '0 : lf_wp + PTRW'(1);
            end
            if (pop_data) begin
                lf_rp <= (lf_rp == PTRW'(OUTSTANDING - 1)) ? '0 : lf_rp + PTRW'(1);
            end
            lf_cnt <= lf_cnt + (i_fire ? CNTW'(1) : CNTW'(0))
                              - (pop_data ? CNTW'(1) : CNTW'(0));
        end
    end

    // ------------------------------------------------------------------ 输出
    assign c_valid = c_valid_r;
    assign c_addr  = c_addr_r;

endmodule
`default_nettype wire
