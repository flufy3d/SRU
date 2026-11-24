`default_nettype none
// `sru_wr_adapt`（突发写适配）的测试平台。
//
// 输入：`cmd` 流（addr / len / bad，每个突发一条）与 `dat` 流（data / last，每个
// 字一条）。`bad` 只表示「这个突发的 last 位置故意错」，测试平台用它算期望的
// `err_len`（粘滞：任一个突发坏就为 1）。数据和命令两个源各带自己的 +bp 随机空拍。
//
// 下游：外壳 DDR 口的命令通道只给 vec_sink（+bp 随机 ready），收到的每条命令
// 记录成 {addr, wdata, be}，由 tools/rtl_sim 与期望流逐条比较（addr 逐字加 1、
// be 全 1）。
//
// 结束时核对 err_len == 见过的坏突发，打印 TB_STAT / TB_DONE。
// 时钟、复位、看门狗与 tb_frame_writer 相同（10 ns、复位 8 拍、negedge 释放）。
`include "cmd_vec.svh"
`include "dat_vec.svh"
`include "wr_vec.svh"

module tb_wr_adapt ();

    localparam int HALF_NS    = 5;
    localparam int RST_CYCLES = 8;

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
    logic             cmd_valid, cmd_ready;
    logic [CMD_RW-1:0] cmd_data;
    logic             cmd_done;

    vec_source #(.RB(CMD_RB), .ARG("cmd"), .SALT(0)) u_cmd (
        .clk (clk), .rst (rst),
        .valid (cmd_valid), .ready (cmd_ready), .data (cmd_data), .done (cmd_done)
    );

    logic [24:0] rec_addr;
    logic [6:0]  rec_len;
    logic        rec_bad;

    assign rec_addr = cmd_data[CMD_ADDR_LSB +: 25];
    assign rec_len  = cmd_data[CMD_LEN_LSB  +: 7];
    assign rec_bad  = cmd_data[CMD_BAD_LSB];

    // ---- 数据源 ----
    logic              dat_valid, dat_ready;
    logic [DAT_RW-1:0] dat_data;
    logic              dat_done;

    vec_source #(.RB(DAT_RB), .ARG("dat"), .SALT(1)) u_dat (
        .clk (clk), .rst (rst),
        .valid (dat_valid), .ready (dat_ready), .data (dat_data), .done (dat_done)
    );

    logic [511:0] rec_wdata;
    logic         rec_last;

    assign rec_wdata = dat_data[DAT_DATA_LSB +: 512];
    assign rec_last  = dat_data[DAT_LAST_LSB];

    // ---- 被测模块 ----
    logic         ad_c_valid, ad_c_ready, ad_c_write;
    logic [24:0]  ad_c_addr;
    logic [511:0] ad_c_wdata;
    logic [63:0]  ad_c_be;
    logic         ad_err_len;

    sru_wr_adapt u_dut (
        .clk          (clk),
        .rst          (rst),
        .wr_cmd_valid (cmd_valid),
        .wr_cmd_ready (cmd_ready),
        .wr_cmd_addr  (rec_addr),
        .wr_cmd_len   (rec_len),
        .wr_dat_valid (dat_valid),
        .wr_dat_ready (dat_ready),
        .wr_dat_data  (rec_wdata),
        .wr_dat_last  (rec_last),
        .c_valid      (ad_c_valid),
        .c_ready      (ad_c_ready),
        .c_write      (ad_c_write),
        .c_addr       (ad_c_addr),
        .c_wdata      (ad_c_wdata),
        .c_be         (ad_c_be),
        .err_len      (ad_err_len)
    );

    // ---- 下游命令流 ----
    logic                wr_ready;
    logic [WR_RW-1:0]    wr_rec;
    logic                wr_done;
    longint unsigned     wr_count;

    always_comb begin
        wr_rec = '0;
        wr_rec[WR_ADDR_LSB  +: 25]  = ad_c_addr;
        wr_rec[WR_WDATA_LSB +: 512] = ad_c_wdata;
        wr_rec[WR_BE_LSB    +: 64]  = ad_c_be;
    end

    assign ad_c_ready = wr_ready;

    vec_sink #(.RB(WR_RB), .ARG("wr"), .SALT(2)) u_wr (
        .clk (clk), .rst (rst),
        .valid (ad_c_valid), .ready (wr_ready), .data (wr_rec),
        .done (wr_done), .count (wr_count)
    );

    // ---- 坏 last 跟踪与结束条件 ----
    logic bad_seen;
    longint unsigned exp_n;

    initial begin
        exp_n = 0;
        if (!$value$plusargs("wr_n=%d", exp_n)) begin
            $display("TB_WR_NOCOUNT");
            $fatal(1);
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            bad_seen <= 1'b0;
        end else if (cmd_valid && cmd_ready && rec_bad) begin
            bad_seen <= 1'b1;
        end
    end

    initial begin
        wait (rst == 1'b0);
        wait (cmd_done && dat_done && (wr_count == exp_n));
        repeat (20) @(posedge clk);
        u_wr.close();
        if (ad_err_len !== bad_seen) begin
            $display("TB_ERR_LEN expected=%0d got=%0d", bad_seen, ad_err_len);
            $fatal(1);
        end
        $display("TB_STAT cmds_done=%0d dat_done=%0d words=%0d cycles=%0d err_len=%0d",
                 cmd_done, dat_done, wr_count, cycle, ad_err_len);
        $display("TB_DONE records=%0d cycles=%0d", wr_count, cycle);
        $finish;
    end

endmodule
`default_nettype wire
