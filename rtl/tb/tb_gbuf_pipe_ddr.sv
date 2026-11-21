`default_nettype none
// DDR 读口模型（512 位宽，带随机命令延迟与数据空拍），
// `tb_gbuf_pipe` 与 `tb_gbuf_lanes` 共用。原先定义在 tb_gbuf_pipe.sv 里，原样搬出；
// 修过「同一拍收命令与突发结束」的队列计数，见下面 q_inc / q_dec。

// ---- DDR 读口模型（照 tb_vertex_disp.sv 里那份）----
// 一块 512 位宽的存储器，复位后从 +img= 文件逐条读入（一条一拍、无反压）；
// 命令队列深度 4，命令在队列里等 2–20 拍（随机）后开始回数据，数据拍之间按 +bp
// 随机插 1–3 个空拍，dat_ready 为低时停住；每个突发的最后一个字带 dat_last；
// 地址越界或 cmd_len[6] = 1 时 $fatal；+ddr0=1 把命令延迟与数据空拍都设成 0。
// 只有 DISP_EN = 1 时实例化（见下面的 generate），默认的 gbuf 用例不分配这块存储器。
module tb_gbuf_pipe_ddr #(
    parameter int MEM_WORDS = 1 << 20       // 512 位字，64 MiB
) (
    input  wire logic         clk,
    input  wire logic         rst,
    input  wire logic [24:0]  base,         // 映像第一个字的字地址（cfg_tex_base）
    input  wire logic         cmd_valid,
    output logic              cmd_ready,
    input  wire logic [24:0]  cmd_addr,
    input  wire logic [6:0]   cmd_len,
    output logic              dat_valid,
    input  wire logic         dat_ready,
    output logic [511:0]      dat_data,
    output logic              dat_last,
    output logic              img_done,     // 映像装载完毕
    output logic [31:0]       n_cmds,
    output logic [31:0]       n_words
);

    localparam int QDEPTH = 4;              // DDR 命令队列深度

    logic [511:0] mem [0:MEM_WORDS-1];
    int           img_count;
    logic         img_done_q;
    int           img_fd;

    initial begin
        string path;
        path   = "";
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
        int           nread;
        logic [511:0] rec;

        if (rst) begin
            img_count  <= 0;
            img_done_q <= 1'b0;
        end else if (!img_done_q) begin
            nread = $fread(rec, img_fd);
            if (nread == 0) begin
                $fclose(img_fd);
                img_done_q <= 1'b1;
            end else if (nread != 64) begin
                $display("TB_IMG_SHORT bytes=%0d record_bytes=64", nread);
                $fatal(1);
            end else begin
                if (img_count >= MEM_WORDS) begin
                    $display("TB_IMG_FULL count=%0d", img_count);
                    $fatal(1);
                end
                mem[img_count] <= rec;
                img_count      <= img_count + 1;
            end
        end
    end

    assign img_done = img_done_q;

    // ---- 命令队列与数据拍 ----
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

    logic [31:0] rng;
    int          bp;
    int          seed_arg;
    int          ddr0;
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
        ddr0     = 0;
        void'($value$plusargs("bp=%d", bp));
        void'($value$plusargs("seed=%d", seed_arg));
        void'($value$plusargs("ddr0=%d", ddr0));
        seed_val = 32'(seed_arg) * 32'd2654435761 + 32'd3 * 32'd40503 + 32'd12345;
        if (seed_val == 32'd0) seed_val = 32'd1;
    end

    assign cmd_ready = (q_count < QDEPTH);
    assign dat_valid = dat_valid_q;
    assign dat_data  = dat_data_q;
    assign dat_last  = dat_last_q;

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
            n_cmds      <= 32'd0;
            n_words     <= 32'd0;
        end else begin
            rng <= xs(rng);
            q_inc = 0;      // 同一拍里收命令与结束突发可以同时发生（多个主端口经仲裁共用读口时）
            q_dec = 0;

            // 1) 队列里的命令各自倒计时。
            for (int i = 0; i < QDEPTH; i++) begin
                if (q_delay[i] != 16'd0)
                    q_delay[i] <= q_delay[i] - 16'd1;
            end

            // 2) 收命令：检查地址与字数，入队。
            if (cmd_valid && cmd_ready) begin
                if (cmd_len[6]) begin
                    $display("TB_DDR_BADLEN addr=%0d len=%0d", cmd_addr, cmd_len);
                    $fatal(1);
                end
                lend = int'(cmd_addr) + int'(cmd_len) + 1;
                aend = int'(base) + img_count;
                if ((int'(cmd_addr) < int'(base)) || (lend > aend)
                    || (lend > int'(base) + MEM_WORDS)) begin
                    $display("TB_DDR_RANGE addr=%0d len=%0d base=%0d words=%0d",
                             cmd_addr, cmd_len, base, img_count);
                    $fatal(1);
                end
                q_addr[q_tail]  <= cmd_addr;
                q_len[q_tail]   <= cmd_len;
                q_delay[q_tail] <= (ddr0 != 0) ? 16'd0 : 16'(2 + (rng % 32'd19));
                q_tail          <= (q_tail == QDEPTH - 1) ? 0 : q_tail + 1;
                q_inc           = 1;
                n_cmds          <= n_cmds + 32'd1;
            end

            // 3) 队头延迟到点、没有正在回的突发时开始回数据。
            if (!burst && (q_count != 0) && (q_delay[q_head] == 16'd0)) begin
                burst    <= 1'b1;
                cur_addr <= q_addr[q_head];
                cur_len  <= q_len[q_head];
                beat     <= '0;
                gap_left <= '0;
            end

            // 4) 数据拍。
            if (burst && !dat_valid_q) begin
                if (gap_left != 16'd0) begin
                    gap_left <= gap_left - 16'd1;
                end else begin
                    midx = int'(cur_addr) - int'(base) + int'(beat);
                    dat_data_q  <= mem[midx];
                    dat_last_q  <= (beat == cur_len);
                    dat_valid_q <= 1'b1;
                end
            end else if (dat_valid_q && dat_ready) begin
                n_words <= n_words + 32'd1;
                if (beat == cur_len) begin
                    dat_valid_q <= 1'b0;
                    dat_last_q  <= 1'b0;
                    burst       <= 1'b0;
                    q_head      <= (q_head == QDEPTH - 1) ? 0 : q_head + 1;
                    q_dec       = 1;
                end else begin
                    beat        <= beat + 7'd1;
                    dat_valid_q <= 1'b0;
                    gap_n       = ((ddr0 == 0) && (bp > 0)
                                   && (int'(rng % 32'd100) < bp))
                                  ? (1 + int'((rng >> 8) % 32'd3)) : 0;
                    gap_left    <= 16'(gap_n);
                end
            end
            q_count <= q_count + q_inc - q_dec;
        end
    end

endmodule
`default_nettype wire
