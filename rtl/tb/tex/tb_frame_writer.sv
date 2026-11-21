`default_nettype none
// 成品帧写出单元 sru_frame_writer 的测试平台。
//
// 一个参数化公共顶层 tb_frame_writer #(W, H)，文件末尾按画面尺寸例化三个顶层：
// tb_frame_writer_small（64x9）、tb_frame_writer_badlast（64x9）、
// tb_frame_writer_full（800x600）。用例在 tools/rtl/cases_frame_writer.py。
//
// 输入流 in：每个像素一条，字段 rgb（{R,G,B}）、last、base。last 只由向量给，
// 正常用例一帧最后一个像素为 1；frame_writer_badlast 用例的向量把某一帧提前一拍。
// base 在帧内不变，接到 DUT 的 cfg_base（DUT 在每帧第一个像素握手时采样）。
//
// 内带一个 DDR 写口模型：
//   - 命令、数据两个通道各用自己的 xorshift 按 +bp 随机拉低 ready；
//   - 命令进队列，数据字按命令的顺序和长度写进 mem[addr]；没有当前命令时
//     dat_ready 拉低等命令，所以数据先到也是等命令到了再收，不会错配；
//   - 每条命令检查地址不越界（mem 大小 MEM_WORDS）；每个数据字检查 dat_last
//     只在 len 指定的最后一个字上，否则 $fatal；
//   - 收下的命令另存一份，按顺序送给 cmd 输出流；
//   - 一帧结束（DUT 的 frame_done）后把 mem 里这一帧的 FRAME_WORDS 个字按地址顺序
//     送给 word 输出流。两路输出都用 vec_sink，带 +bp 随机反压。
//
// 像素流在帧结束的那一拍和 word 输出期间停住（valid/ready 都压 0），
// 保证输出的一定是刚写完的那一帧、base 也还是那一帧的。
//
// 对拍：cmd 流（addr、len）和 word 流（512 位字的序列）由金模型导出；
// 本测试平台不自己算期望值。结束时核对 err_count 与向量里实际的 s_last 位置是否一致，
// 打印 TB_STAT frames=<n> cmds=<n> words=<n> cycles=<n>。
//
// 时钟、复位与看门狗不直接用 tb_clkrst：800x600 两帧在 +bp 下超过它的 200 万拍默认
// 超时，而仿真入口不接受额外的 plusarg。这里复制同样的时序（10 ns、复位 8 拍、
// 在 negedge 释放），超时默认 1000 万拍，仍可用 +timeout=<拍数> 覆盖。
`include "in_vec.svh"
`include "cmd_vec.svh"
`include "word_vec.svh"

module tb_frame_writer #(
    parameter int W = 800,
    parameter int H = 600
) ();

    localparam int ROW_WORDS   = W / 16;
    localparam int FRAME_PIX   = W * H;
    localparam int FRAME_WORDS = ROW_WORDS * H;
    localparam int MEM_WORDS   = 1 << 17;
    localparam int CMQ         = 8;
    localparam int MONQ        = 8;
    localparam int HALF_NS     = 5;
    localparam int RST_CYCLES  = 8;

    // ---- 时钟、复位、周期计数、看门狗 ----
    logic            clk;
    logic            rst;
    longint unsigned cycle;
    longint unsigned timeout;

    initial begin
        clk = 1'b0;
        forever #(HALF_NS) clk = ~clk;
    end

    initial begin
        rst = 1'b1;
        repeat (RST_CYCLES) @(negedge clk);
        rst = 1'b0;
    end

    initial begin
        timeout = 64'd10_000_000;
        void'($value$plusargs("timeout=%d", timeout));
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            cycle <= 64'd0;
        end else begin
            cycle <= cycle + 64'd1;
            if (cycle >= timeout) begin
                $display("TB_TIMEOUT cycle=%0d", cycle);
                $fatal(1);
            end
        end
    end

    // ---- 随机反压 ----
    int          bp;
    int          seed_arg;
    logic [31:0] seed_cmd;
    logic [31:0] seed_dat;
    logic [31:0] rng_cmd;
    logic [31:0] rng_dat;
    logic        cmd_rand_ready;
    logic        dat_rand_ready;

    function automatic logic [31:0] xs(input logic [31:0] x);
        x = x ^ (x << 13);
        x = x ^ (x >> 17);
        x = x ^ (x << 5);
        return x;
    endfunction

    initial begin
        bp       = 50;
        seed_arg = 1;
        void'($value$plusargs("bp=%d", bp));
        void'($value$plusargs("seed=%d", seed_arg));
        seed_cmd = 32'(seed_arg) * 32'd2654435761 + 32'd17 * 32'd40503 + 32'd12345;
        seed_dat = 32'(seed_arg) * 32'd2246822519 + 32'd29 * 32'd40503 + 32'd12345;
        if (seed_cmd == 32'd0) seed_cmd = 32'd1;
        if (seed_dat == 32'd0) seed_dat = 32'd1;
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            cmd_rand_ready <= 1'b1;
            dat_rand_ready <= 1'b1;
            rng_cmd        <= seed_cmd;
            rng_dat        <= seed_dat;
        end else begin
            rng_cmd        <= xs(rng_cmd);
            rng_dat        <= xs(rng_dat);
            cmd_rand_ready <= ((rng_cmd % 32'd100) >= 32'(bp));
            dat_rand_ready <= ((rng_dat % 32'd100) >= 32'(bp));
        end
    end

    // ---- 像素源 ----
    logic             src_valid;
    logic             src_ready;
    logic [IN_RW-1:0] src_data;
    logic             src_done;

    vec_source #(.RB(IN_RB), .ARG("in"), .SALT(0)) src (
        .clk   (clk),
        .rst   (rst),
        .valid (src_valid),
        .ready (src_ready),
        .data  (src_data),
        .done  (src_done)
    );

    logic [23:0] rec_rgb;
    logic        rec_last;
    logic [24:0] rec_base;

    assign rec_rgb  = src_data[IN_RGB_LSB  +: 24];
    assign rec_last = src_data[IN_LAST_LSB];
    assign rec_base = src_data[IN_BASE_LSB +: 25];

    // ---- 被测模块 ----
    logic         s_valid, s_ready;
    logic [23:0]  s_rgb;
    logic         s_last;
    logic [24:0]  cfg_base;

    logic         wr_cmd_valid, wr_cmd_ready;
    logic [24:0]  wr_cmd_addr;
    logic [6:0]   wr_cmd_len;
    logic         wr_dat_valid, wr_dat_ready;
    logic [511:0] wr_dat_data;
    logic         wr_dat_last;
    logic         frame_done;
    logic         dut_busy;
    logic         dut_err;

    sru_frame_writer #(.W(W), .H(H)) dut (
        .clk          (clk),
        .rst          (rst),
        .cfg_base     (cfg_base),
        .s_valid      (s_valid),
        .s_ready      (s_ready),
        .s_rgb        (s_rgb),
        .s_last       (s_last),
        .wr_cmd_valid (wr_cmd_valid),
        .wr_cmd_ready (wr_cmd_ready),
        .wr_cmd_addr  (wr_cmd_addr),
        .wr_cmd_len   (wr_cmd_len),
        .wr_dat_valid (wr_dat_valid),
        .wr_dat_ready (wr_dat_ready),
        .wr_dat_data  (wr_dat_data),
        .wr_dat_last  (wr_dat_last),
        .frame_done   (frame_done),
        .busy         (dut_busy),
        .err_count    (dut_err)
    );

    // ---- 帧跟踪与像素源门控 ----
    logic [31:0] tb_pix;          // 当前帧内的像素号
    logic [24:0] frame_base_r;    // 当前/刚结束那帧的基址
    int          frame_count;
    logic        tb_bad_seen;     // 向量里的 s_last 位置有错
    logic        dump_active;
    logic        gating;
    logic        pix_fire;

    assign cfg_base = rec_base;
    assign gating   = frame_done || dump_active;
    assign s_valid  = src_valid && !gating;
    assign src_ready = s_ready && !gating;
    assign s_rgb    = rec_rgb;
    assign s_last   = rec_last;
    assign pix_fire = s_valid && s_ready;

    always_ff @(posedge clk) begin
        if (rst) begin
            tb_pix       <= 32'd0;
            frame_base_r <= 25'd0;
            frame_count  <= 0;
            tb_bad_seen  <= 1'b0;
        end else begin
            if (pix_fire) begin
                if (tb_pix == 32'd0) begin
                    frame_base_r <= rec_base;
                end
                tb_pix <= (tb_pix == FRAME_PIX - 1) ? 32'd0 : tb_pix + 32'd1;
                if (rec_last !== (tb_pix == FRAME_PIX - 1)) begin
                    tb_bad_seen <= 1'b1;
                end
            end
            if (frame_done) begin
                frame_count <= frame_count + 1;
            end
        end
    end

    // ---- DDR 写口模型 ----
    logic [511:0] mem [0:MEM_WORDS-1];

    logic [24:0] cmq_addr [0:CMQ-1];
    logic [6:0]  cmq_len  [0:CMQ-1];
    logic [2:0]  cmq_wr, cmq_rd;
    int          cmq_cnt;

    logic [24:0] mon_addr [0:MONQ-1];
    logic [6:0]  mon_len  [0:MONQ-1];
    logic [2:0]  mon_wr, mon_rd;
    int          mon_cnt;

    logic        cur_valid;
    logic [24:0] cur_addr;
    logic [6:0]  cur_len;
    int          cur_cnt;

    int          cmd_count;       // 命令通道握手数
    int          word_count;      // 数据通道握手数
    logic        mon_ready;       // cmd 输出流的接收端 ready

    assign wr_cmd_ready = cmd_rand_ready && (cmq_cnt < CMQ) && (mon_cnt < MONQ);
    assign wr_dat_ready = dat_rand_ready && cur_valid;

    always_ff @(posedge clk) begin
        int   n_cmq_cnt;
        int   n_mon_cnt;
        int   n_cur_cnt;
        logic n_cur_valid;

        if (rst) begin
            for (int i = 0; i < MEM_WORDS; i++) begin
                mem[i] <= '0;
            end
            cmq_wr      <= 3'd0;
            cmq_rd      <= 3'd0;
            cmq_cnt     <= 0;
            mon_wr      <= 3'd0;
            mon_rd      <= 3'd0;
            mon_cnt     <= 0;
            cur_valid   <= 1'b0;
            cur_addr    <= 25'd0;
            cur_len     <= 7'd0;
            cur_cnt     <= 0;
            cmd_count   <= 0;
            word_count  <= 0;
        end else begin
            n_cmq_cnt   = cmq_cnt;
            n_mon_cnt   = mon_cnt;
            n_cur_cnt   = cur_cnt;
            n_cur_valid = cur_valid;

            // 命令通道：进突发队列，同时进监视队列（给 cmd 输出流）。
            if (wr_cmd_valid && wr_cmd_ready) begin
                if (int'(wr_cmd_addr) + int'(wr_cmd_len) >= MEM_WORDS) begin
                    $display("TB_DDR_RANGE cmd addr=%0d len=%0d", wr_cmd_addr, wr_cmd_len);
                    $fatal(1);
                end
                cmq_addr[cmq_wr] <= wr_cmd_addr;
                cmq_len[cmq_wr]  <= wr_cmd_len;
                cmq_wr           <= (cmq_wr == CMQ - 1) ? 3'd0 : cmq_wr + 3'd1;
                n_cmq_cnt        = n_cmq_cnt + 1;

                mon_addr[mon_wr] <= wr_cmd_addr;
                mon_len[mon_wr]  <= wr_cmd_len;
                mon_wr           <= (mon_wr == MONQ - 1) ? 3'd0 : mon_wr + 3'd1;
                n_mon_cnt        = n_mon_cnt + 1;
                cmd_count        <= cmd_count + 1;
            end

            // 队列里有命令、当前没有突发：开始一个突发。
            // 用寄存的 cmq_cnt：本拍刚推进去的条目要下一拍才读到。
            if (!n_cur_valid && cmq_cnt > 0) begin
                cur_addr    <= cmq_addr[cmq_rd];
                cur_len     <= cmq_len[cmq_rd];
                cur_cnt     <= 0;
                n_cur_cnt   = 0;
                n_cur_valid = 1'b1;
                cmq_rd      <= (cmq_rd == CMQ - 1) ? 3'd0 : cmq_rd + 3'd1;
                n_cmq_cnt   = n_cmq_cnt - 1;
            end

            // 数据通道：按命令的长度写进 mem，检查 dat_last 的位置。
            if (wr_dat_valid && wr_dat_ready) begin
                if (!n_cur_valid) begin
                    $display("TB_DDR_NOCMD 数据字没有对应的命令");
                    $fatal(1);
                end
                if (wr_dat_last !== (n_cur_cnt == int'(cur_len))) begin
                    $display("TB_DDR_LAST addr=%0d len=%0d word=%0d last=%0d",
                             cur_addr, cur_len, n_cur_cnt, wr_dat_last);
                    $fatal(1);
                end
                if (int'(cur_addr) + n_cur_cnt >= MEM_WORDS) begin
                    $display("TB_DDR_RANGE dat addr=%0d word=%0d", cur_addr, n_cur_cnt);
                    $fatal(1);
                end
                mem[int'(cur_addr) + n_cur_cnt] <= wr_dat_data;
                word_count <= word_count + 1;
                if (n_cur_cnt == int'(cur_len)) begin
                    n_cur_valid = 1'b0;
                end else begin
                    n_cur_cnt = n_cur_cnt + 1;
                end
            end

            // 监视队列的输出（cmd 流）。用寄存的 mon_cnt：本拍刚推进去的条目
            // 下一拍才可能在 mon_rd 上。
            if ((mon_cnt > 0) && mon_ready) begin
                mon_rd    <= (mon_rd == MONQ - 1) ? 3'd0 : mon_rd + 3'd1;
                n_mon_cnt = n_mon_cnt - 1;
            end

            cmq_cnt   <= n_cmq_cnt;
            mon_cnt   <= n_mon_cnt;
            cur_cnt   <= n_cur_cnt;
            cur_valid <= n_cur_valid;
        end
    end

    // 存储器在复位期间清零（同一 always_ff 里写，避免两个进程驱动同一个变量）。

    // ---- cmd 输出流 ----
    logic [CMD_RW-1:0] cmd_rec;
    logic             cmd_sink_done;
    longint unsigned  cmd_sink_count;

    always_comb begin
        cmd_rec = '0;
        cmd_rec[CMD_ADDR_LSB +: CMD_ADDR_W] = mon_addr[mon_rd];
        cmd_rec[CMD_LEN_LSB  +: CMD_LEN_W]  = mon_len[mon_rd];
    end

    vec_sink #(.RB(CMD_RB), .ARG("cmd"), .SALT(1)) cmd_sink (
        .clk   (clk),
        .rst   (rst),
        .valid (mon_cnt > 0),
        .ready (mon_ready),
        .data  (cmd_rec),
        .done  (cmd_sink_done),
        .count (cmd_sink_count)
    );

    // ---- word 输出流：一帧结束后按地址顺序输出 ----
    logic              dump_valid;
    logic              dump_ready;
    logic [511:0]      dump_data;
    int                dump_pos;
    logic [24:0]       dump_base;
    logic              word_sink_done;
    longint unsigned   word_sink_count;

    assign dump_data = mem[int'(dump_base) + dump_pos];

    always_ff @(posedge clk) begin
        if (rst) begin
            dump_active <= 1'b0;
            dump_valid  <= 1'b0;
            dump_pos    <= 0;
            dump_base   <= 25'd0;
        end else if (frame_done) begin
            dump_active <= 1'b1;
            dump_valid  <= 1'b1;
            dump_pos    <= 0;
            dump_base   <= frame_base_r;
        end else if (dump_valid && dump_ready) begin
            if (dump_pos == FRAME_WORDS - 1) begin
                dump_active <= 1'b0;
                dump_valid  <= 1'b0;
            end else begin
                dump_pos <= dump_pos + 1;
            end
        end
    end

    vec_sink #(.RB(WORD_RB), .ARG("word"), .SALT(2)) word_sink (
        .clk   (clk),
        .rst   (rst),
        .valid (dump_valid),
        .ready (dump_ready),
        .data  (dump_data),
        .done  (word_sink_done),
        .count (word_sink_count)
    );

    // ---- 结束条件 ----
    initial begin
        wait (rst == 1'b0);
        wait (src_done && !dut_busy && !frame_done && !dump_active && !dump_valid
              && (mon_cnt == 0) && !cur_valid && (cmq_cnt == 0));
        repeat (30) @(posedge clk);
        cmd_sink.close();
        word_sink.close();
        if (tb_bad_seen !== dut_err) begin
            $display("TB_ERR_MISMATCH expected=%0d got=%0d", tb_bad_seen, dut_err);
            $fatal(1);
        end
        $display("TB_ERR err_count=%0d bad_last_seen=%0d", dut_err, tb_bad_seen);
        $display("TB_STAT frames=%0d cmds=%0d words=%0d cycles=%0d",
                 frame_count, cmd_count, word_count, cycle);
        $display("TB_DONE records=%0d cycles=%0d", word_count, cycle);
        $finish;
    end

endmodule

// 64x9：一行 4 个字、一帧 36 个字。`frame_writer_small` 与 `frame_writer_badlast`。
module tb_frame_writer_small ();
    tb_frame_writer #(.W(64), .H(9)) u_core ();
endmodule

module tb_frame_writer_badlast ();
    tb_frame_writer #(.W(64), .H(9)) u_core ();
endmodule

// 800x600：一行 50 个字、一帧 30000 个字。
module tb_frame_writer_full ();
    tb_frame_writer #(.W(800), .H(600)) u_core ();
endmodule

`default_nettype wire
