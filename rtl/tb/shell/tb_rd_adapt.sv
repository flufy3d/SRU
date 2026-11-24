`default_nettype none
// `sru_rd_adapt`（突发读 → 单字读）的测试平台。
//
// 输入：`cmd` 流（addr / len，每个突发一条），由 `+bp` 随机空拍。
// 下游：`tb_ddr_rd_model`（512 位存储模型，`c_ready` 随机、命令延迟 5–40 拍、按序回
// 数据、遵守 `r_ready`），映像由 `+mem=` 给出，第 i 条对应字地址 0x1000 + i。
// 上游：`rd` 流由 `vec_sink` 收，带 +bp 随机 ready；期望数据与 last 在向量里。
//
// 结束时核对：收到的字数 = 期望条数、发出的读命令数 = 字数（一条命令一个字），
// 打印 TB_STAT words=… cycles=…（从第一条读命令握手到最后一个数据握手）。
`include "cmd_vec.svh"
`include "rd_vec.svh"

module tb_rd_adapt ();

    localparam int HALF_NS    = 5;
    localparam int RST_CYCLES = 8;
    localparam int MEM_WORDS  = 1 << 14;
    localparam logic [24:0] BASE = 25'h1000;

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
        timeout = 64'd2_000_000;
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

    // ---- 命令源 ----
    logic              cmd_valid, cmd_ready;
    logic [CMD_RW-1:0] cmd_data;
    logic              cmd_done;

    vec_source #(.RB(CMD_RB), .ARG("cmd"), .SALT(0)) u_cmd (
        .clk (clk), .rst (rst),
        .valid (cmd_valid), .ready (cmd_ready), .data (cmd_data), .done (cmd_done)
    );

    logic [24:0] rec_addr;
    logic [6:0]  rec_len;

    assign rec_addr = cmd_data[CMD_ADDR_LSB +: 25];
    assign rec_len  = cmd_data[CMD_LEN_LSB  +: 7];

    // ---- DDR 存储模型 ----
    logic         mem_c_valid, mem_c_ready;
    logic [24:0]  mem_c_addr;
    logic         mem_r_valid, mem_r_ready;
    logic [511:0] mem_r_data;
    logic         mem_done;
    logic [31:0]  mem_n_cmds, mem_n_words;

    tb_ddr_rd_model #(
        .MEM_WORDS (MEM_WORDS),
        .BASE      (BASE),
        .QDEPTH    (64)
    ) u_mem (
        .clk      (clk),
        .rst      (rst),
        .c_valid  (mem_c_valid),
        .c_ready  (mem_c_ready),
        .c_addr   (mem_c_addr),
        .r_valid  (mem_r_valid),
        .r_ready  (mem_r_ready),
        .r_data   (mem_r_data),
        .img_done (mem_done),
        .n_cmds   (mem_n_cmds),
        .n_words  (mem_n_words)
    );

    // ---- 被测模块 ----
    logic         ad_cmd_valid, ad_cmd_ready;
    logic         ad_dat_valid, ad_dat_ready;
    logic [511:0] ad_dat_data;
    logic         ad_dat_last;
    logic         ad_c_valid, ad_c_ready;
    logic [24:0]  ad_c_addr;
    logic         ad_r_valid, ad_r_ready;
    logic [511:0] ad_r_data;

    assign ad_cmd_valid = cmd_valid && mem_done;
    assign cmd_ready    = ad_cmd_ready && mem_done;
    assign ad_c_ready   = mem_c_ready;
    assign ad_r_valid   = mem_r_valid;
    assign ad_r_data    = mem_r_data;
    assign mem_r_ready  = ad_r_ready;

    sru_rd_adapt #(.OUTSTANDING(32)) u_dut (
        .clk          (clk),
        .rst          (rst),
        .rd_cmd_valid (ad_cmd_valid),
        .rd_cmd_ready (ad_cmd_ready),
        .rd_cmd_addr  (rec_addr),
        .rd_cmd_len   (rec_len),
        .rd_dat_valid (ad_dat_valid),
        .rd_dat_ready (ad_dat_ready),
        .rd_dat_data  (ad_dat_data),
        .rd_dat_last  (ad_dat_last),
        .c_valid      (ad_c_valid),
        .c_ready      (ad_c_ready),
        .c_addr       (ad_c_addr),
        .r_valid      (ad_r_valid),
        .r_ready      (ad_r_ready),
        .r_data       (ad_r_data)
    );

    assign mem_c_valid = ad_c_valid;
    assign mem_c_addr  = ad_c_addr;

    // ---- 上游接收端 ----
    logic             rd_ready;
    logic [RD_RW-1:0] rd_rec;
    logic             rd_done;
    longint unsigned  rd_count;

    always_comb begin
        rd_rec = '0;
        rd_rec[RD_DATA_LSB +: 512] = ad_dat_data;
        rd_rec[RD_LAST_LSB]        = ad_dat_last;
    end

    assign ad_dat_ready = rd_ready;

    vec_sink #(.RB(RD_RB), .ARG("rd"), .SALT(1)) u_rd (
        .clk (clk), .rst (rst),
        .valid (ad_dat_valid), .ready (rd_ready), .data (rd_rec),
        .done (rd_done), .count (rd_count)
    );

    // ---- 拍数统计 ----
    logic            first_seen, last_seen;
    longint unsigned t_first, t_last;
    longint unsigned exp_n;

    initial begin
        exp_n = 0;
        if (!$value$plusargs("rd_n=%d", exp_n)) begin
            $display("TB_RD_NOCOUNT");
            $fatal(1);
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            first_seen <= 1'b0;
            last_seen  <= 1'b0;
            t_first    <= 64'd0;
            t_last     <= 64'd0;
        end else begin
            if (ad_cmd_valid && mem_c_ready && !first_seen) begin
                first_seen <= 1'b1;
                t_first    <= cycle;
            end
            if (ad_dat_valid && rd_ready) begin
                last_seen <= 1'b1;
                t_last    <= cycle;
            end
        end
    end

    initial begin
        wait (rst == 1'b0);
        wait (mem_done);
        wait (cmd_done && rd_done);
        repeat (50) @(posedge clk);
        u_rd.close();
        if (mem_n_cmds !== 32'(exp_n)) begin
            $display("TB_CMD_COUNT expected=%0d got=%0d", exp_n, mem_n_cmds);
            $fatal(1);
        end
        if (mem_n_words !== 32'(exp_n)) begin
            $display("TB_WORD_COUNT expected=%0d got=%0d", exp_n, mem_n_words);
            $fatal(1);
        end
        $display("TB_STAT words=%0d cycles=%0d c_cmds=%0d t_first=%0d t_last=%0d",
                 exp_n, t_last - t_first + 64'd1, mem_n_cmds, t_first, t_last);
        $display("TB_DONE records=%0d cycles=%0d", rd_count, cycle);
        $finish;
    end

endmodule
`default_nettype wire
