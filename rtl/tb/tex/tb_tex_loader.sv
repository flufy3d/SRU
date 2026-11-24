`default_nettype none
// 贴图装载单元 sru_tex_loader 的测试平台。
//
// 输入流：
//   cfg：一条记录（cfg_tex_base、cfg_dir_words、cfg_bnd_base）；
//   img：映像的 512 位字，按字地址顺序（文件里第 i 条就是 base + i 的字）；
//   in ：请求流。start = 1 的记录是 frame_start（单拍清缓存，其余字段忽略），
//        否则是一条请求（patch、三个 want）。
// 期望输出流：
//   cmd ：读命令（addr、len = 字数减 1），按发出顺序；
//   info：面片贴图信息（patch、两个有效等级、flags、step_q16、done）；
//   ld  ：装载记录（kind、word、data、last、done）。
//
// 测试平台里带一个 DDR 读口模型：
//   - 一块 512 位宽的存储器，复位后从 img 流逐条读入（一条一拍，无反压）；
//   - 命令队列深度 4；命令在队列里等 2–20 拍（随机）后开始回数据；队列计数按
//     「同一拍收命令与结束突发各算一次」（装载单元命令连发时会碰到，与 tb_gbuf_pipe_ddr 相同）；
//   - 数据拍之间按 +bp 随机插 1–3 个空拍；rd_dat_ready 为低时停住；
//   - 每个突发的最后一个字带 rd_dat_last；命令字数由 len + 1 决定；
//   - 地址越界或 cmd_len[6] = 1 时打印 TB_DDR_* 并 $fatal；
//   - 接受的命令同时写进 cmd 期望流（用一个 vec_sink，格式与比较器一致）。
//
// 请求流、info / ld 两路输出按 +bp 随机空拍 / 反压（vec_source / vec_sink）。
// 映像和 cfg 读完之后才放请求（go）。结束时等最后一条装载记录交出去、队列排空，
// 打印 TB_STAT requests=<n> cmds=<n> words=<读回的字数> cycles=<n>。
//
// 记录格式见 tools/rtl/vec.py，*_vec.svh 由仿真入口按字段表生成。
`include "cfg_vec.svh"
`include "img_vec.svh"
`include "in_vec.svh"
`include "cmd_vec.svh"
`include "info_vec.svh"
`include "ld_vec.svh"

module tb_tex_loader ();

    localparam int MEM_WORDS = 1 << 20;     // 512 位字，64 MiB（正式资产约 43.7 万字）
    localparam int QDEPTH    = 4;           // DDR 命令队列深度

    // ---------------------------------------------------------------- 时钟 / 复位

    logic            clk;
    logic            rst;
    longint unsigned cycle;

    tb_clkrst u_clkrst (
        .clk   (clk),
        .rst   (rst),
        .cycle (cycle)
    );

    // ---------------------------------------------------------------- cfg

    logic [24:0] cfg_base;
    logic [24:0] cfg_dir_words;
    logic [24:0] cfg_bnd_base;
    logic        cfg_ok;

    initial begin
        int          fd;
        int          nread;
        string       path;
        logic [CFG_RW-1:0] rec;

        cfg_base      = '0;
        cfg_dir_words = '0;
        cfg_bnd_base  = '0;
        cfg_ok        = 1'b0;
        path          = "";
        void'($value$plusargs("cfg=%s", path));
        if (path == "") begin
            $display("TB_CFG_NOARG");
            $fatal(1);
        end
        fd = $fopen(path, "rb");
        if (fd == 0) begin
            $display("TB_CFG_OPEN path=%s", path);
            $fatal(1);
        end
        nread = $fread(rec, fd);
        $fclose(fd);
        if (nread != CFG_RB) begin
            $display("TB_CFG_SHORT bytes=%0d record_bytes=%0d", nread, CFG_RB);
            $fatal(1);
        end
        cfg_base      = 25'(rec[CFG_BASE_LSB +: CFG_BASE_W]);
        cfg_dir_words = 25'(rec[CFG_DIR_WORDS_LSB +: CFG_DIR_WORDS_W]);
        cfg_bnd_base  = 25'(rec[CFG_BND_BASE_LSB +: CFG_BND_BASE_W]);
        cfg_ok        = 1'b1;
    end

    // ---------------------------------------------------------------- 映像存储器

    logic [511:0] mem [0:MEM_WORDS-1];
    int           img_count;
    logic         img_done;
    int           img_fd;

    initial begin
        string path;
        path  = "";
        img_fd = 0;
        void'($value$plusargs("img=%s", path));
        if (path == "") begin
            $display("TB_IMG_NOARG");
            $fatal(1);
        end
        img_fd = $fopen(path, "rb");
        if (img_fd == 0) begin
            $display("TB_IMG_OPEN path=%s", path);
            $fatal(1);
        end
    end

    always_ff @(posedge clk) begin
        int                nread;
        logic [IMG_RW-1:0] rec;

        if (rst) begin
            img_count <= 0;
            img_done  <= 1'b0;
        end else if (!img_done) begin
            nread = $fread(rec, img_fd);
            if (nread == 0) begin
                $fclose(img_fd);
                img_done <= 1'b1;
            end else if (nread != IMG_RB) begin
                $display("TB_IMG_SHORT bytes=%0d record_bytes=%0d", nread, IMG_RB);
                $fatal(1);
            end else begin
                if (img_count >= MEM_WORDS) begin
                    $display("TB_IMG_FULL count=%0d", img_count);
                    $fatal(1);
                end
                mem[img_count] <= 512'(rec[IMG_DATA_LSB +: IMG_DATA_W]);
                img_count      <= img_count + 1;
            end
        end
    end

    // ---------------------------------------------------------------- 请求流

    logic              src_valid;
    logic              src_ready;
    logic [IN_RW-1:0]  src_data;
    logic              src_done;
    logic              go;
    longint unsigned   go_cycle;

    vec_source #(.RB(IN_RB), .ARG("in"), .SALT(0)) src (
        .clk   (clk),
        .rst   (rst),
        .valid (src_valid),
        .ready (src_ready),
        .data  (src_data),
        .done  (src_done)
    );

    always_ff @(posedge clk) begin
        if (rst) begin
            go       <= 1'b0;
            go_cycle <= '0;
        end else if (img_done && cfg_ok && !go) begin
            go       <= 1'b1;
            go_cycle <= cycle;
        end
    end

    logic        is_start;
    logic [13:0] s_patch;
    logic        s_want_disp, s_want_color, s_want_alpha;

    assign is_start      = src_data[IN_START_LSB +: IN_START_W];
    assign s_patch       = src_data[IN_PATCH_LSB +: IN_PATCH_W];
    assign s_want_disp   = src_data[IN_WANT_DISP_LSB +: IN_WANT_DISP_W];
    assign s_want_color  = src_data[IN_WANT_COLOR_LSB +: IN_WANT_COLOR_W];
    assign s_want_alpha  = src_data[IN_WANT_ALPHA_LSB +: IN_WANT_ALPHA_W];

    // ---------------------------------------------------------------- DDR 读口模型信号

    logic         rd_cmd_valid;
    logic         rd_cmd_ready;
    logic [24:0]  rd_cmd_addr;
    logic [6:0]   rd_cmd_len;
    logic         rd_dat_valid;
    logic         rd_dat_ready;
    logic [511:0] rd_dat_data;
    logic         rd_dat_last;
    logic         i_valid, i_ready;
    logic [13:0]  i_patch;
    logic [2:0]   i_disp_lvl, i_color_lvl, i_alpha_lvl, i_flags;
    logic signed [31:0] i_step_q16;
    logic         i_done;
    logic         ld_valid, ld_ready;
    logic [1:0]   ld_kind;
    logic [6:0]   ld_word;
    logic [511:0] ld_data;
    logic         ld_last, ld_done;
    logic         busy;

    logic         frame_start;
    logic         s_valid;
    logic         s_ready;

    assign s_valid     = src_valid && !is_start && go;
    assign frame_start = src_valid && is_start && go && !busy;
    assign src_ready   = go && (is_start ? !busy : s_ready);

    // ---------------------------------------------------------------- 被测模块

    sru_tex_loader dut (
        .clk          (clk),
        .rst          (rst),
        .cfg_tex_base (cfg_base),
        .cfg_dir_words(cfg_dir_words),
        .cfg_bnd_base (cfg_bnd_base),
        .frame_start  (frame_start),
        .s_valid      (s_valid),
        .s_ready      (s_ready),
        .s_patch      (s_patch),
        .s_want_disp  (s_want_disp),
        .s_want_color (s_want_color),
        .s_want_alpha (s_want_alpha),
        .rd_cmd_valid (rd_cmd_valid),
        .rd_cmd_ready (rd_cmd_ready),
        .rd_cmd_addr  (rd_cmd_addr),
        .rd_cmd_len   (rd_cmd_len),
        .rd_dat_valid (rd_dat_valid),
        .rd_dat_ready (rd_dat_ready),
        .rd_dat_data  (rd_dat_data),
        .rd_dat_last  (rd_dat_last),
        .i_valid      (i_valid),
        .i_ready      (i_ready),
        .i_patch      (i_patch),
        .i_disp_lvl   (i_disp_lvl),
        .i_color_lvl  (i_color_lvl),
        .i_alpha_lvl  (i_alpha_lvl),
        .i_flags      (i_flags),
        .i_step_q16   (i_step_q16),
        .i_done       (i_done),
        .ld_valid     (ld_valid),
        .ld_ready     (ld_ready),
        .ld_kind      (ld_kind),
        .ld_word      (ld_word),
        .ld_data      (ld_data),
        .ld_last      (ld_last),
        .ld_done      (ld_done),
        .busy         (busy)
    );

    // ---------------------------------------------------------------- DDR 模型 + 命令记录

    logic              cmd_valid;
    logic              cmd_ready;
    logic [CMD_RW-1:0] cmd_data;

    vec_sink #(.RB(CMD_RB), .ARG("cmd"), .SALT(2)) cmd_sink (
        .clk   (clk),
        .rst   (rst),
        .valid (cmd_valid),
        .ready (cmd_ready),
        .data  (cmd_data),
        .done  (),
        .count ()
    );

    always_comb begin
        cmd_data = '0;
        cmd_data[CMD_ADDR_LSB +: CMD_ADDR_W] = rd_cmd_addr;
        cmd_data[CMD_LEN_LSB  +: CMD_LEN_W]  = rd_cmd_len;
    end

    logic [24:0] q_addr  [0:QDEPTH-1];
    logic [6:0]  q_len   [0:QDEPTH-1];
    logic [15:0] q_delay [0:QDEPTH-1];
    int          q_head, q_tail, q_count;

    logic         burst;
    logic [24:0]  cur_addr;
    logic [6:0]   cur_len;
    logic [6:0]   beat;
    logic [15:0]  gap_left;
    logic         dat_valid_q;
    logic [511:0] dat_data_q;
    logic         dat_last_q;
    int           n_cmds;
    int           n_words;
    int           n_done;
    int           inflight;
    int           max_inflight;
    int           max_rq;

    logic [31:0] rng;
    int          bp;
    int          seed_arg;
    logic [31:0] seed_val;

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
        seed_val = 32'(seed_arg) * 32'd2654435761 + 32'd3 * 32'd40503 + 32'd12345;
        if (seed_val == 32'd0) seed_val = 32'd1;
    end

    // 命令通道：队列有空位、命令记录接收端也 ready 时才收下。
    assign rd_cmd_ready = (q_count < QDEPTH) && cmd_ready;
    assign cmd_valid    = rd_cmd_valid && (q_count < QDEPTH);

    // 数据通道。
    assign rd_dat_valid = dat_valid_q;
    assign rd_dat_data  = dat_data_q;
    assign rd_dat_last  = dat_last_q;

    always_ff @(posedge clk) begin
        int lend;
        int aend;
        int gap_n;
        int midx;
        int q_inc;
        int q_dec;

        if (rst) begin
            q_count     <= 0;
            q_head      <= 0;
            q_tail      <= 0;
            burst       <= 1'b0;
            beat        <= '0;
            gap_left    <= '0;
            dat_valid_q <= 1'b0;
            dat_last_q  <= 1'b0;
            rng         <= seed_val;
            n_cmds      <= 0;
            n_words     <= 0;
            n_done      <= 0;
            max_inflight <= 0;
            max_rq      <= 0;
        end else begin
            rng <= xs(rng);
            q_inc = 0;      // 同一拍里收命令与结束突发可以同时发生（命令连发时会碰到）
            q_dec = 0;

            // 1) 队列里的命令各自倒计时（新进来的这条在下面赋值，不在这里减）。
            for (int i = 0; i < QDEPTH; i++) begin
                if (q_delay[i] != 16'd0)
                    q_delay[i] <= q_delay[i] - 16'd1;
            end

            // 2) 收命令：检查地址与字数，入队，同时写进 cmd 期望流。
            if (rd_cmd_valid && rd_cmd_ready) begin
                if (rd_cmd_len[6]) begin
                    $display("TB_DDR_BADLEN addr=%0d len=%0d", rd_cmd_addr, rd_cmd_len);
                    $fatal(1);
                end
                lend = int'(rd_cmd_addr) + int'(rd_cmd_len) + 1;
                aend = int'(cfg_base) + img_count;
                if ((int'(rd_cmd_addr) < int'(cfg_base)) || (lend > aend)
                    || (lend > int'(cfg_base) + MEM_WORDS)) begin
                    $display("TB_DDR_RANGE addr=%0d len=%0d base=%0d words=%0d",
                             rd_cmd_addr, rd_cmd_len, cfg_base, img_count);
                    $fatal(1);
                end
                q_addr[q_tail]  <= rd_cmd_addr;
                q_len[q_tail]   <= rd_cmd_len;
                q_delay[q_tail] <= 16'(2 + (rng % 32'd19));    // 2..20 拍
                q_tail          <= (q_tail == QDEPTH - 1) ? 0 : q_tail + 1;
                q_inc           = 1;
                n_cmds          <= n_cmds + 1;
            end

            // 3) 队头延迟到点、没有正在回的突发时开始回数据。
            if (!burst && (q_count != 0) && (q_delay[q_head] == 16'd0)) begin
                burst    <= 1'b1;
                cur_addr <= q_addr[q_head];
                cur_len  <= q_len[q_head];
                beat     <= '0;
                gap_left <= '0;
            end

            // 4) 数据拍：有间隔就先空几拍；dat_valid 拉高后保持到 rd_dat_ready。
            if (burst && !dat_valid_q) begin
                if (gap_left != 16'd0) begin
                    gap_left <= gap_left - 16'd1;
                end else begin
                    midx = int'(cur_addr) - int'(cfg_base) + int'(beat);
                    dat_data_q  <= mem[midx];
                    dat_last_q  <= (beat == cur_len);
                    dat_valid_q <= 1'b1;
                end
            end else if (dat_valid_q && rd_dat_ready) begin
                n_words <= n_words + 1;
                max_rq  <= (int'(dut.rq_cnt) > max_rq) ? int'(dut.rq_cnt) : max_rq;
                if (beat == cur_len) begin
                    // 这个突发的最后一个字交出去了：出队。
                    n_done <= n_done + 1;
                    inflight = n_cmds - n_done;
                    if (inflight > max_inflight) max_inflight <= inflight;
                    dat_valid_q <= 1'b0;
                    dat_last_q  <= 1'b0;
                    burst       <= 1'b0;
                    q_head      <= (q_head == QDEPTH - 1) ? 0 : q_head + 1;
                    q_dec       = 1;
                end else begin
                    beat        <= beat + 7'd1;
                    dat_valid_q <= 1'b0;
                    gap_n       = (bp > 0 && (int'(rng % 32'd100) < bp))
                                  ? (1 + int'((rng >> 8) % 32'd3)) : 0;
                    gap_left    <= 16'(gap_n);
                end
            end
            q_count <= q_count + q_inc - q_dec;
        end
    end

    // ---------------------------------------------------------------- 输出流

    logic [INFO_RW-1:0] info_data;
    logic [LD_RW-1:0]   ld_data_rec;

    always_comb begin
        info_data = '0;
        info_data[INFO_PATCH_LSB     +: INFO_PATCH_W]     = i_patch;
        info_data[INFO_DISP_LVL_LSB  +: INFO_DISP_LVL_W]  = i_disp_lvl;
        info_data[INFO_COLOR_LVL_LSB +: INFO_COLOR_LVL_W] = i_color_lvl;
        info_data[INFO_ALPHA_LVL_LSB +: INFO_ALPHA_LVL_W] = i_alpha_lvl;
        info_data[INFO_FLAGS_LSB     +: INFO_FLAGS_W]     = i_flags;
        info_data[INFO_STEP_Q16_LSB  +: INFO_STEP_Q16_W]  = i_step_q16;
        info_data[INFO_DONE_LSB      +: INFO_DONE_W]      = i_done;
    end

    always_comb begin
        ld_data_rec = '0;
        ld_data_rec[LD_KIND_LSB +: LD_KIND_W] = ld_kind;
        ld_data_rec[LD_WORD_LSB +: LD_WORD_W] = ld_word;
        ld_data_rec[LD_DATA_LSB +: LD_DATA_W] = ld_data;
        ld_data_rec[LD_LAST_LSB +: LD_LAST_W] = ld_last;
        ld_data_rec[LD_DONE_LSB +: LD_DONE_W] = ld_done;
    end

    logic              info_ready;
    logic              ld_ready_w;

    vec_sink #(.RB(INFO_RB), .ARG("info"), .SALT(3)) info_sink (
        .clk   (clk),
        .rst   (rst),
        .valid (i_valid),
        .ready (info_ready),
        .data  (info_data),
        .done  (),
        .count ()
    );

    vec_sink #(.RB(LD_RB), .ARG("ld"), .SALT(4)) ld_sink (
        .clk   (clk),
        .rst   (rst),
        .valid (ld_valid),
        .ready (ld_ready_w),
        .data  (ld_data_rec),
        .done  (),
        .count ()
    );

    assign i_ready  = info_ready;
    assign ld_ready = ld_ready_w;

    // ---------------------------------------------------------------- 统计与收尾

    longint unsigned n_requests;

    always_ff @(posedge clk) begin
        if (rst) n_requests <= 0;
        else if (s_valid && s_ready) n_requests <= n_requests + 1;
    end

    initial begin
        wait (rst == 1'b0);
        repeat (2) @(posedge clk);
        do @(posedge clk);
        while (!(src_done && img_done && !busy && !i_valid && !ld_valid
                 && !burst && !dat_valid_q && (q_count == 0)));
        repeat (10) @(posedge clk);
        cmd_sink.close();
        info_sink.close();
        ld_sink.close();
        $display("TB_LOAD words=%0d cycles=%0d", img_count, go_cycle);
        $display("TB_STAT requests=%0d cmds=%0d words=%0d cycles=%0d max_inflight=%0d max_rq=%0d",
                 n_requests, n_cmds, n_words, cycle, max_inflight, max_rq);
        $display("TB_DONE requests=%0d cmds=%0d words=%0d cycles=%0d",
                 n_requests, n_cmds, n_words, cycle);
        $finish;
    end

endmodule
`default_nettype wire
