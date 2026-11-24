`default_nettype none
// `sru_ddr_chan` 的测试平台：三个异步时钟、EMIF 模型、两个口的命令流 / 读数据流。
//
// 用例见 tools/rtl/cases_ddr_chan.py。四个顶层：
//   tb_ddr_chan_random / tb_ddr_chan_cross / tb_ddr_chan_reset：随机反压；
//   tb_ddr_chan_rate：EMIF 一直 ready、读数据一直收、命令源一直 valid（忽略 +bp）。
//
// 时钟：p_clk 6667 ps（150 MHz）、h_clk 4000 ps（250 MHz）、e_clk 3750 ps（266.667 MHz），
// 三者的起始相位由 +seed 算出、互不相同。复位在各自时钟的 negedge 释放。
//
// 命令流（每口一份，80 字节记录）字段 phase / rst / blk / write / addr / wdata / be：
//   - phase：阶段号。测试平台只在当前阶段发这一条；两个口都排空（quiet）并且
//     当前阶段没有剩余记录之后才进下一阶段。随机写后读用阶段 0，交叉用例靠
//     阶段保证「一个口做完再让另一个口读」。
//   - rst：这一条是读命令，握手之后先等 RST_DELAY 拍（让在途读都写进返回
//     FIFO），再把本口复位 RST_CYCLES 拍；复位期间本口不再收命令，等 quiet 之后继续。
//   - blk：这一条是读命令，测试平台压住本口读数据 ready，直到复位完成；用来
//     制造「复位时返回 FIFO 里和在途都有旧数据」。
//
// 读数据流（每口一份，512 位）按返回顺序写文件，由 tools/rtl_sim 与金模型比较。
//
// EMIF 模型：576 位字的稀疏存储（关联数组），没写过的字读出来是由地址算出的
// 固定图案（不是 X）；e_ready 按 +bp 随机拉低；读数据在命令被收下后 LAT 拍
// （8–24，随机）返回，按序、不重叠、不能反压。检查 e_burst == 1、e_read 与
// e_write 不同时为 1、e_wdata[575:512] == 0、e_be[71:64] == 0。
//
// 结束时打印 TB_STAT / TB_DONE；ddr_chan_rate 另打印读写阶段拍数与 P 口读延迟。
`include "p_cmd_vec.svh"
`include "h_cmd_vec.svh"
`include "p_rd_vec.svh"
`include "h_rd_vec.svh"

// --------------------------------------------------------------------------- 命令源
// 一次性把向量文件读进数组，再按相位门控逐条送。valid 不组合依赖 ready；
// +bp 决定 valid 的空拍比例（DENSE = 1 时一直 valid）。
module ddr_cmd_src #(
    parameter int  RB    = 80,
    parameter string ARG = "p_cmd",
    parameter int  SALT  = 0,
    parameter bit  DENSE = 0
) (
    input  wire logic          clk,
    input  wire logic          rst,
    input  wire logic          hold,
    output logic               valid,
    input  wire logic          ready,
    output logic [RB*8-1:0]    data,
    output logic               have,
    output logic               done,
    output int unsigned        count,
    output int unsigned        pos
);
    localparam int W       = RB * 8;
    localparam int CMD_MAX = 8192;

    logic [W-1:0] mem [0:CMD_MAX-1];
    logic [W-1:0] rd_rec;
    int unsigned  n;
    int unsigned  p;
    logic [31:0]  rng;
    logic [31:0]  seed_val;
    logic         gate;
    int           bp;
    int           seed_arg;
    int           fd;
    int           nread;
    string        path;

    function automatic logic [31:0] xs(input logic [31:0] x);
        x = x ^ (x << 13);
        x = x ^ (x >> 17);
        x = x ^ (x << 5);
        return x;
    endfunction

    initial begin
        path     = "";
        bp       = 50;
        seed_arg = 1;
        void'($value$plusargs({ARG, "=%s"}, path));
        void'($value$plusargs("bp=%d", bp));
        void'($value$plusargs("seed=%d", seed_arg));
        seed_val = 32'(seed_arg) * 32'd2654435761 + 32'(SALT) * 32'd40503 + 32'd12345;
        if (seed_val == 32'd0) seed_val = 32'd1;
        if (path == "") begin
            $display("CMD_SRC_NOARG %s", ARG);
            $fatal(1);
        end
        fd = $fopen(path, "rb");
        if (fd == 0) begin
            $display("CMD_SRC_OPEN %s path=%s", ARG, path);
            $fatal(1);
        end
        n = 0;
        for (int i = 0; i < CMD_MAX; i++) begin
            nread = $fread(rd_rec, fd);
            if (nread == 0) break;
            if (nread != RB) begin
                $display("CMD_SRC_SHORT %s bytes=%0d record_bytes=%0d", ARG, nread, RB);
                $fatal(1);
            end
            mem[i] = rd_rec;
            n = n + 1;
        end
        $fclose(fd);
        if (n == 0) begin
            $display("CMD_SRC_EMPTY %s", ARG);
            $fatal(1);
        end
    end

    assign have  = (p < n);
    assign done  = (p >= n);
    assign count = n;
    assign pos   = p;
    assign data  = have ? mem[p] : mem[0];

    assign valid = have && !hold && gate;

    always_ff @(posedge clk) begin
        if (rst) begin
            p    <= 0;
            rng  <= seed_val;
            gate <= 1'b1;
        end else begin
            rng  <= xs(rng);
            gate <= DENSE || ((rng % 32'd100) >= 32'(bp));
            if (valid && ready) begin
                p <= p + 1;
            end
        end
    end
endmodule

// --------------------------------------------------------------------------- 读数据接收端
// 照 rtl/tb/common/vec_sink.sv 的记录格式写文件；DENSE = 1 时一直 ready。
// block 置 1 时 ready 拉低（复位前排空旧数据用）。
module ddr_rd_sink #(
    parameter int  RB    = 64,
    parameter string ARG = "p_rd",
    parameter int  SALT  = 1,
    parameter bit  DENSE = 0
) (
    input  wire logic            clk,
    input  wire logic            rst,
    input  wire logic            valid,
    output logic                 ready,
    input  wire logic [RB*8-1:0] data,
    input  wire logic            block,
    output logic                 done,
    output longint unsigned      count
);
    localparam int W = RB * 8;

    int              fd;
    string           path;
    int              bp;
    int              seed_arg;
    logic [31:0]     seed_val;
    logic [31:0]     rng;
    logic            gate;
    longint unsigned exp_n;
    logic [31:0]     word;

    function automatic logic [31:0] xs(input logic [31:0] x);
        x = x ^ (x << 13);
        x = x ^ (x >> 17);
        x = x ^ (x << 5);
        return x;
    endfunction

    assign done  = (count >= exp_n);
    assign ready = gate && !block;

    initial begin
        path     = "";
        bp       = 50;
        seed_arg = 1;
        exp_n    = 0;
        void'($value$plusargs({ARG, "=%s"}, path));
        void'($value$plusargs("bp=%d", bp));
        void'($value$plusargs("seed=%d", seed_arg));
        seed_val = 32'(seed_arg) * 32'd2654435761 + 32'(SALT) * 32'd40503 + 32'd12345;
        if (seed_val == 32'd0) seed_val = 32'd1;
        if (path == "") begin
            $display("RD_SINK_NOARG %s", ARG);
            $fatal(1);
        end
        if (!$value$plusargs({ARG, "_n=%d"}, exp_n)) begin
            $display("RD_SINK_NOCOUNT %s", ARG);
            $fatal(1);
        end
        fd = $fopen(path, "wb");
        if (fd == 0) begin
            $display("RD_SINK_OPEN %s path=%s", ARG, path);
            $fatal(1);
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            gate <= 1'b1;
            rng  <= seed_val;
        end else begin
            rng  <= xs(rng);
            gate <= DENSE || ((rng % 32'd100) >= 32'(bp));
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            count <= 0;
        end else if (valid && ready) begin
            if ($isunknown(data)) begin
                $display("RD_SINK_X %s record=%0d", ARG, count);
                $fatal(1);
            end
            for (int i = 0; i < RB / 4; i++) begin
                word = data[W-1-32*i -: 32];
                $fwrite(fd, "%u", {word[7:0], word[15:8], word[23:16], word[31:24]});
            end
            count <= count + 1;
        end
    end

    task automatic close();
        if (fd != 0) begin
            $fclose(fd);
            fd = 0;
        end
    endtask
endmodule

// --------------------------------------------------------------------------- 端口复位控制
// 当前命令的 rst 字段握手后：先等 RST_DELAY 拍，再拉高本口复位 RST_CYCLES 拍，
// 最后等 quiet（已同步到本时钟域）为高；完成之前一直压住命令源和读数据 ready。
module ddr_rst_ctl #(
    parameter int RST_CYCLES = 32,
    parameter int RST_DELAY  = 256,     // 握手后等这么久再拉复位：让在途读都写进返回 FIFO
    parameter int QUIET_MAX  = 20000
) (
    input  wire logic clk,
    input  wire logic startup_rst,
    input  wire logic trigger,
    input  wire logic blk,
    input  wire logic quiet,
    output logic      rst_out,
    output logic      busy,
    output logic      block_read
);
    typedef enum logic [2:0] {IDLE, DELAY, ASSERT, WAITQ} state_e;

    state_e      st;
    int unsigned cnt;

    always_ff @(posedge clk) begin
        if (startup_rst) begin
            st         <= IDLE;
            rst_out    <= 1'b0;
            busy       <= 1'b0;
            block_read <= 1'b0;
            cnt        <= 0;
        end else begin
            if (blk) begin
                block_read <= 1'b1;
            end
            case (st)
                IDLE: begin
                    rst_out <= 1'b0;
                    busy    <= 1'b0;
                    if (trigger) begin
                        st         <= DELAY;
                        cnt        <= RST_DELAY;
                        busy       <= 1'b1;
                        block_read <= 1'b1;
                    end
                end
                DELAY: begin
                    rst_out    <= 1'b0;
                    busy       <= 1'b1;
                    block_read <= 1'b1;
                    if (cnt == 0) begin
                        st  <= ASSERT;
                        cnt <= RST_CYCLES;
                    end else begin
                        cnt <= cnt - 1;
                    end
                end
                ASSERT: begin
                    rst_out    <= 1'b1;
                    busy       <= 1'b1;
                    block_read <= 1'b1;
                    if (cnt == 0) begin
                        st  <= WAITQ;
                        cnt <= 0;
                    end else begin
                        cnt <= cnt - 1;
                    end
                end
                WAITQ: begin
                    rst_out    <= 1'b0;
                    busy       <= 1'b1;
                    block_read <= 1'b1;
                    if (quiet) begin
                        st         <= IDLE;
                        busy       <= 1'b0;
                        block_read <= 1'b0;
                        cnt        <= 0;
                    end else if (cnt >= QUIET_MAX) begin
                        $display("TB_RST_TIMEOUT");
                        $fatal(1);
                    end else begin
                        cnt <= cnt + 1;
                    end
                end
                default: st <= IDLE;
            endcase
        end
    end
endmodule

// --------------------------------------------------------------------------- 主测试平台
module tb_ddr_chan #(
    parameter bit RATE = 0
) ();
    timeunit 1ps;
    timeprecision 1ps;

    localparam int P_PERIOD = 6667;
    localparam int H_PERIOD = 4000;
    localparam int E_PERIOD = 3750;
    localparam int RST_CYCLES = 8;
    localparam int RQN = 128;          // EMIF 模型的返回队列深度

    // ------------------------------------------------------------------ 时钟
    logic p_clk, h_clk, e_clk;

    function automatic logic [31:0] xs(input logic [31:0] x);
        x = x ^ (x << 13);
        x = x ^ (x >> 17);
        x = x ^ (x << 5);
        return x;
    endfunction

    initial begin : gen_p_clk
        int seed_arg;
        logic [31:0] r;
        seed_arg = 1;
        void'($value$plusargs("seed=%d", seed_arg));
        r = xs(32'(seed_arg) * 32'd2654435761 + 32'd101 * 32'd40503 + 32'd12345);
        p_clk = 1'b0;
        #(r % 32'(P_PERIOD));
        forever begin
            #3334 p_clk = 1'b1;
            #3333 p_clk = 1'b0;
        end
    end

    initial begin : gen_h_clk
        int seed_arg;
        logic [31:0] r;
        seed_arg = 1;
        void'($value$plusargs("seed=%d", seed_arg));
        r = xs(32'(seed_arg) * 32'd2246822519 + 32'd211 * 32'd40503 + 32'd12345);
        h_clk = 1'b0;
        #(r % 32'(H_PERIOD));
        forever begin
            #2000 h_clk = 1'b1;
            #2000 h_clk = 1'b0;
        end
    end

    initial begin : gen_e_clk
        int seed_arg;
        logic [31:0] r;
        seed_arg = 1;
        void'($value$plusargs("seed=%d", seed_arg));
        r = xs(32'(seed_arg) * 32'd3266489917 + 32'd307 * 32'd40503 + 32'd12345);
        e_clk = 1'b0;
        #(r % 32'(E_PERIOD));
        forever begin
            #1875 e_clk = 1'b1;
            #1875 e_clk = 1'b0;
        end
    end

    // ------------------------------------------------------------------ 复位
    logic p_rst_sw, h_rst_sw, e_rst;
    logic p_rst, h_rst;

    initial begin
        p_rst_sw = 1'b1;
        repeat (RST_CYCLES) @(negedge p_clk);
        p_rst_sw = 1'b0;
    end

    initial begin
        h_rst_sw = 1'b1;
        repeat (RST_CYCLES) @(negedge h_clk);
        h_rst_sw = 1'b0;
    end

    initial begin
        e_rst = 1'b1;
        repeat (RST_CYCLES) @(negedge e_clk);
        e_rst = 1'b0;
    end

    // ------------------------------------------------------------------ 看门狗
    longint unsigned cycle_e;
    longint unsigned timeout;
    initial begin
        timeout = 64'd5_000_000;
        void'($value$plusargs("timeout=%d", timeout));
    end

    always_ff @(posedge e_clk) begin
        if (e_rst) begin
            cycle_e <= 64'd0;
        end else begin
            cycle_e <= cycle_e + 64'd1;
            if (cycle_e >= timeout) begin
                $display("TB_TIMEOUT cycle=%0d", cycle_e);
                $fatal(1);
            end
        end
    end

    // ------------------------------------------------------------------ 命令源
    logic          p_c_valid, h_c_valid;
    logic          p_c_ready, h_c_ready;
    logic [P_CMD_RW-1:0] p_cmd_rec, h_cmd_rec;
    logic          p_cmd_have, h_cmd_have;
    logic          p_cmd_done, h_cmd_done;
    int unsigned   p_cmd_n, h_cmd_n, p_cmd_pos, h_cmd_pos;

    logic [1:0]    cur_phase;
    logic          p_rst_busy, h_rst_busy;
    logic          p_block_read, h_block_read;
    logic          p_rst_fsm, h_rst_fsm;
    logic          p_quiet_p, h_quiet_h;
    logic          p_quiet, h_quiet;

    assign p_rst = p_rst_sw | p_rst_fsm;
    assign h_rst = h_rst_sw | h_rst_fsm;

    // quiet 在 e 域，复位控制在自己时钟域里用；两级同步。
    logic p_quiet_s0, p_quiet_s1, h_quiet_s0, h_quiet_s1;
    always_ff @(posedge p_clk) begin
        p_quiet_s0 <= p_quiet;
        p_quiet_s1 <= p_quiet_s0;
    end
    always_ff @(posedge h_clk) begin
        h_quiet_s0 <= h_quiet;
        h_quiet_s1 <= h_quiet_s0;
    end
    assign p_quiet_p = p_quiet_s1;
    assign h_quiet_h = h_quiet_s1;

    wire logic [1:0] p_rec_phase = p_cmd_rec[P_CMD_PHASE_LSB +: P_CMD_PHASE_W];
    wire logic [1:0] h_rec_phase = h_cmd_rec[H_CMD_PHASE_LSB +: H_CMD_PHASE_W];
    wire logic p_rec_rst   = p_cmd_rec[P_CMD_RST_LSB];
    wire logic h_rec_rst   = h_cmd_rec[H_CMD_RST_LSB];
    wire logic p_rec_blk   = p_cmd_rec[P_CMD_BLK_LSB];
    wire logic h_rec_blk   = h_cmd_rec[H_CMD_BLK_LSB];
    wire logic p_rec_write = p_cmd_rec[P_CMD_WRITE_LSB];
    wire logic h_rec_write = h_cmd_rec[H_CMD_WRITE_LSB];

    wire logic p_cmd_hold = p_rst_sw || p_rst_busy || !p_cmd_have ||
                            (p_rec_phase != cur_phase);
    wire logic h_cmd_hold = h_rst_sw || h_rst_busy || !h_cmd_have ||
                            (h_rec_phase != cur_phase);

    ddr_cmd_src #(.RB(P_CMD_RB), .ARG("p_cmd"), .SALT(0), .DENSE(RATE)) u_p_src (
        .clk   (p_clk),
        .rst   (p_rst_sw),
        .hold  (p_cmd_hold),
        .valid (p_c_valid),
        .ready (p_c_ready),
        .data  (p_cmd_rec),
        .have  (p_cmd_have),
        .done  (p_cmd_done),
        .count (p_cmd_n),
        .pos   (p_cmd_pos)
    );

    ddr_cmd_src #(.RB(H_CMD_RB), .ARG("h_cmd"), .SALT(3), .DENSE(RATE)) u_h_src (
        .clk   (h_clk),
        .rst   (h_rst_sw),
        .hold  (h_cmd_hold),
        .valid (h_c_valid),
        .ready (h_c_ready),
        .data  (h_cmd_rec),
        .have  (h_cmd_have),
        .done  (h_cmd_done),
        .count (h_cmd_n),
        .pos   (h_cmd_pos)
    );

    // ------------------------------------------------------------------ 端口复位控制
    ddr_rst_ctl #(.RST_CYCLES(32)) u_p_rst (
        .clk         (p_clk),
        .startup_rst (p_rst_sw),
        .trigger     (p_c_valid && p_c_ready && p_rec_rst),
        .blk         (p_rec_blk),
        .quiet       (p_quiet_p),
        .rst_out     (p_rst_fsm),
        .busy        (p_rst_busy),
        .block_read  (p_block_read)
    );

    ddr_rst_ctl #(.RST_CYCLES(32)) u_h_rst (
        .clk         (h_clk),
        .startup_rst (h_rst_sw),
        .trigger     (h_c_valid && h_c_ready && h_rec_rst),
        .blk         (h_rec_blk),
        .quiet       (h_quiet_h),
        .rst_out     (h_rst_fsm),
        .busy        (h_rst_busy),
        .block_read  (h_block_read)
    );

    // ------------------------------------------------------------------ 被测模块
    logic         p_r_valid, p_r_ready, p_r_sink_ready;
    logic [511:0] p_r_data;
    logic         h_r_valid, h_r_ready, h_r_sink_ready;
    logic [511:0] h_r_data;

    logic         emif_ready;
    logic [575:0] emif_rdata;
    logic         emif_rvalid;
    logic         e_read_m, e_write_m;
    logic [24:0]  e_addr_m;
    logic [575:0] e_wdata_m;
    logic [71:0]  e_be_m;
    logic [6:0]   e_burst_m;

    sru_ddr_chan #(.RDEPTH(32)) dut (
        .e_clk    (e_clk),
        .e_rst    (e_rst),
        .e_read   (e_read_m),
        .e_write  (e_write_m),
        .e_addr   (e_addr_m),
        .e_wdata  (e_wdata_m),
        .e_be     (e_be_m),
        .e_burst  (e_burst_m),
        .e_ready  (emif_ready),
        .e_rdata  (emif_rdata),
        .e_rvalid (emif_rvalid),
        .p_clk     (p_clk),
        .p_rst     (p_rst),
        .p_c_valid (p_c_valid),
        .p_c_ready (p_c_ready),
        .p_c_write (p_cmd_rec[P_CMD_WRITE_LSB]),
        .p_c_addr  (p_cmd_rec[P_CMD_ADDR_LSB +: P_CMD_ADDR_W]),
        .p_c_wdata (p_cmd_rec[P_CMD_WDATA_LSB +: P_CMD_WDATA_W]),
        .p_c_be    (p_cmd_rec[P_CMD_BE_LSB +: P_CMD_BE_W]),
        .p_r_valid (p_r_valid),
        .p_r_ready (p_r_ready),
        .p_r_data  (p_r_data),
        .h_clk     (h_clk),
        .h_rst     (h_rst),
        .h_c_valid (h_c_valid),
        .h_c_ready (h_c_ready),
        .h_c_write (h_cmd_rec[H_CMD_WRITE_LSB]),
        .h_c_addr  (h_cmd_rec[H_CMD_ADDR_LSB +: H_CMD_ADDR_W]),
        .h_c_wdata (h_cmd_rec[H_CMD_WDATA_LSB +: H_CMD_WDATA_W]),
        .h_c_be    (h_cmd_rec[H_CMD_BE_LSB +: H_CMD_BE_W]),
        .h_r_valid (h_r_valid),
        .h_r_ready (h_r_ready),
        .h_r_data  (h_r_data),
        .p_quiet   (p_quiet),
        .h_quiet   (h_quiet)
    );

    // ------------------------------------------------------------------ 读数据接收端
    logic          p_rd_done, h_rd_done;
    longint unsigned p_rd_count, h_rd_count;

    ddr_rd_sink #(.RB(P_RD_RB), .ARG("p_rd"), .SALT(1), .DENSE(RATE)) u_p_sink (
        .clk   (p_clk),
        .rst   (p_rst_sw),
        .valid (p_r_valid),
        .ready (p_r_sink_ready),
        .data  (p_r_data),
        .block (p_block_read),
        .done  (p_rd_done),
        .count (p_rd_count)
    );

    ddr_rd_sink #(.RB(H_RD_RB), .ARG("h_rd"), .SALT(2), .DENSE(RATE)) u_h_sink (
        .clk   (h_clk),
        .rst   (h_rst_sw),
        .valid (h_r_valid),
        .ready (h_r_sink_ready),
        .data  (h_r_data),
        .block (h_block_read),
        .done  (h_rd_done),
        .count (h_rd_count)
    );

    assign p_r_ready = p_r_sink_ready;
    assign h_r_ready = h_r_sink_ready;

    // ------------------------------------------------------------------ EMIF 模型
    logic [575:0] mem [logic [24:0]];
    logic [511:0] rq_data [0:RQN-1];
    int           rq_due  [0:RQN-1];
    int           rq_wp, rq_rp, rq_cnt;
    int           last_due;
    int           bp_arg, seed_arg;
    logic [31:0]  seed_lat, seed_rdy;
    logic [31:0]  rng_lat, rng_rdy;
    int           lat;
    int           due;
    int           n_cnt;
    logic [511:0] rd_val;

    function automatic logic [511:0] pat512(input logic [24:0] addr);
        logic [63:0]  x;
        logic [511:0] p;
        p = '0;
        for (int i = 0; i < 8; i++) begin
            x = 64'(addr) * 64'h9E3779B97F4A7C15
                + 64'(i + 1) * 64'hD1B54A32D192ED03;
            x = x ^ (x >> 31);
            p[64*i +: 64] = x;
        end
        return p;
    endfunction

    function automatic logic [575:0] merge(input logic [575:0] old_w,
                                           input logic [511:0] wdat,
                                           input logic [63:0]  ben);
        logic [575:0] r;
        r = old_w;
        for (int i = 0; i < 64; i++) begin
            if (ben[i]) r[8*i +: 8] = wdat[8*i +: 8];
        end
        return r;
    endfunction

    function automatic logic [575:0] mem_word(input logic [24:0] addr);
        if (mem.exists(addr)) begin
            return mem[addr];
        end
        return {64'd0, pat512(addr)};
    endfunction

    initial begin
        bp_arg   = 50;
        seed_arg = 1;
        void'($value$plusargs("bp=%d", bp_arg));
        void'($value$plusargs("seed=%d", seed_arg));
        seed_lat = 32'(seed_arg) * 32'd668265263 + 32'd401 * 32'd40503 + 32'd12345;
        seed_rdy = 32'(seed_arg) * 32'd374761393 + 32'd503 * 32'd40503 + 32'd12345;
        if (seed_lat == 32'd0) seed_lat = 32'd1;
        if (seed_rdy == 32'd0) seed_rdy = 32'd1;
    end

    // 返回队列：按序、不重叠。
    assign emif_rvalid = (rq_cnt > 0) && (rq_due[rq_rp] <= int'(cycle_e));
    assign emif_rdata  = {64'd0, rq_data[rq_rp]};

    always_ff @(posedge e_clk) begin
        if (e_rst) begin
            rng_rdy  <= seed_rdy;
            rng_lat  <= seed_lat;
            emif_ready <= 1'b1;
            rq_wp    <= 0;
            rq_rp    <= 0;
            rq_cnt   <= 0;
            last_due <= 0;
        end else begin
            rng_rdy <= xs(rng_rdy);
            rng_lat <= xs(rng_lat);
            emif_ready <= RATE || ((rng_rdy % 32'd100) >= 32'(bp_arg));

            n_cnt = rq_cnt;

            // 返回（本拍 emif_rvalid 的组合值由上面的 assign 给出）
            if (emif_rvalid) begin
                rq_rp <= (rq_rp == RQN - 1) ? 0 : rq_rp + 1;
                n_cnt = n_cnt - 1;
            end

            // 命令
            if (e_read_m && emif_ready) begin
                rd_val = mem_word(e_addr_m)[511:0];
                lat = 8 + int'(rng_lat % 32'd17);
                due = int'(cycle_e) + lat;
                if (due <= last_due) due = last_due + 1;
                last_due <= due;
                rq_data[rq_wp] <= rd_val;
                rq_due[rq_wp]  <= due;
                rq_wp <= (rq_wp == RQN - 1) ? 0 : rq_wp + 1;
                n_cnt = n_cnt + 1;
                if (n_cnt > RQN) begin
                    $display("TB_EMIF_RQ_OVF");
                    $fatal(1);
                end
            end else if (e_write_m && emif_ready) begin
                mem[e_addr_m] = merge(mem_word(e_addr_m), e_wdata_m[511:0],
                                      e_be_m[63:0]);
            end

            rq_cnt <= n_cnt;

            // 协议检查
            if (e_read_m && e_write_m) begin
                $display("TB_EMIF_RW_CONFLICT addr=%h", e_addr_m);
                $fatal(1);
            end
            if (e_burst_m != 7'd1) begin
                $display("TB_EMIF_BURST burst=%0d", e_burst_m);
                $fatal(1);
            end
            if (e_wdata_m[575:512] != 64'd0) begin
                $display("TB_EMIF_WDATA_HIGH addr=%h", e_addr_m);
                $fatal(1);
            end
            if (e_be_m[71:64] != 8'd0) begin
                $display("TB_EMIF_BE_HIGH addr=%h", e_addr_m);
                $fatal(1);
            end
        end
    end

    // ------------------------------------------------------------------ 阶段控制
    logic p_quiet_e0, h_quiet_e0;
    logic p_rst_busy_e0, h_rst_busy_e0;
    logic p_rst_busy_e, h_rst_busy_e;

    always_ff @(posedge e_clk) begin
        p_quiet_e0    <= p_quiet;
        h_quiet_e0    <= h_quiet;
        p_rst_busy_e0 <= p_rst_busy;
        h_rst_busy_e0 <= h_rst_busy;
        p_rst_busy_e  <= p_rst_busy_e0;
        h_rst_busy_e  <= h_rst_busy_e0;
    end

    wire logic p_phase_past = !p_cmd_have || (p_rec_phase > cur_phase);
    wire logic h_phase_past = !h_cmd_have || (h_rec_phase > cur_phase);
    wire logic all_done     = !p_cmd_have && !h_cmd_have;
    wire logic phase_done   = !all_done && p_phase_past && h_phase_past &&
                              p_quiet_e0 && h_quiet_e0 &&
                              !p_rst_busy_e && !h_rst_busy_e;
    wire logic finish_ok    = all_done && p_quiet_e0 && h_quiet_e0 &&
                              !p_rst_busy_e && !h_rst_busy_e;

    logic finished;
    always_ff @(posedge e_clk) begin
        if (e_rst) begin
            cur_phase <= 2'd0;
            finished  <= 1'b0;
        end else if (!finished) begin
            if (phase_done) begin
                cur_phase <= cur_phase + 1'b1;
            end
            if (finish_ok) begin
                finished <= 1'b1;
            end
        end
    end

    // ------------------------------------------------------------------ 速率统计
    int unsigned p_cyc, h_cyc;
    int unsigned p_wr_first, p_wr_last, p_rd_first, p_rd_last;
    int unsigned h_wr_first, h_wr_last, h_rd_first, h_rd_last;
    logic        p_wr_seen, p_rd_seen, h_wr_seen, h_rd_seen;
    int          p_ts [0:63];
    int          p_ts_wp, p_ts_rp, p_ts_cnt;
    int          p_lat_min, p_lat_max;
    longint      p_lat_sum;
    int          p_lat_n;
    int          lat_p;
    logic        p_ts_push, p_ts_pop;

    always_ff @(posedge p_clk) begin
        if (p_rst_sw) begin
            p_cyc <= 0;
        end else begin
            p_cyc <= p_cyc + 1;
        end
    end

    always_ff @(posedge h_clk) begin
        if (h_rst_sw) begin
            h_cyc <= 0;
        end else begin
            h_cyc <= h_cyc + 1;
        end
    end

    always_ff @(posedge p_clk) begin
        if (p_rst_sw) begin
            p_wr_first <= 0; p_wr_last <= 0; p_rd_first <= 0; p_rd_last <= 0;
            p_wr_seen <= 0; p_rd_seen <= 0;
            p_ts_wp <= 0; p_ts_rp <= 0; p_ts_cnt <= 0;
            p_lat_min <= 0; p_lat_max <= 0; p_lat_sum <= 0; p_lat_n <= 0;
        end else begin
            p_ts_push = p_c_valid && p_c_ready && !p_rec_write;
            p_ts_pop  = p_r_valid && p_r_ready;
            if (p_c_valid && p_c_ready) begin
                if (p_rec_write) begin
                    if (!p_wr_seen) p_wr_first <= p_cyc;
                    p_wr_last <= p_cyc;
                    p_wr_seen <= 1'b1;
                end else begin
                    if (!p_rd_seen) p_rd_first <= p_cyc;
                    p_rd_last <= p_cyc;
                    p_rd_seen <= 1'b1;
                end
            end
            if (p_ts_push) begin
                p_ts[p_ts_wp] <= int'(p_cyc);
                p_ts_wp <= (p_ts_wp == 63) ? 0 : p_ts_wp + 1;
            end
            if (p_ts_pop) begin
                if (p_ts_cnt == 0 && !p_ts_push) begin
                    $display("TB_RATE_TS_EMPTY");
                    $fatal(1);
                end
                lat_p = int'(p_cyc) - p_ts[p_ts_rp];
                p_ts_rp <= (p_ts_rp == 63) ? 0 : p_ts_rp + 1;
                if (p_lat_n == 0 || lat_p < p_lat_min) p_lat_min <= lat_p;
                if (lat_p > p_lat_max) p_lat_max <= lat_p;
                p_lat_sum <= p_lat_sum + lat_p;
                p_lat_n <= p_lat_n + 1;
            end
            p_ts_cnt <= p_ts_cnt + (p_ts_push ? 1 : 0) - (p_ts_pop ? 1 : 0);
        end
    end

    always_ff @(posedge h_clk) begin
        if (h_rst_sw) begin
            h_wr_first <= 0; h_wr_last <= 0; h_rd_first <= 0; h_rd_last <= 0;
            h_wr_seen <= 0; h_rd_seen <= 0;
        end else begin
            if (h_c_valid && h_c_ready) begin
                if (h_rec_write) begin
                    if (!h_wr_seen) h_wr_first <= h_cyc;
                    h_wr_last <= h_cyc;
                    h_wr_seen <= 1'b1;
                end else begin
                    if (!h_rd_seen) h_rd_first <= h_cyc;
                    h_rd_last <= h_cyc;
                    h_rd_seen <= 1'b1;
                end
            end
        end
    end

    // ------------------------------------------------------------------ 结束
    initial begin
        wait (e_rst == 1'b0);
        wait (finished);
        repeat (100) @(posedge e_clk);
        u_p_sink.close();
        u_h_sink.close();
        if (!p_rd_done || !h_rd_done) begin
            $display("TB_RD_COUNT p=%0d h=%0d", p_rd_count, h_rd_count);
            $fatal(1);
        end
        if (RATE) begin
            if (!p_wr_seen || !p_rd_seen || !h_wr_seen || !h_rd_seen) begin
                $display("TB_RATE_MISSING");
                $fatal(1);
            end
            if ((p_wr_last - p_wr_first) > 32'd2100 ||
                (h_wr_last - h_wr_first) > 32'd2100) begin
                $display("TB_RATE_SLOW p=%0d h=%0d",
                         p_wr_last - p_wr_first, h_wr_last - h_wr_first);
                $fatal(1);
            end
            $display("TB_STAT p_wr_cycles=%0d p_rd_cycles=%0d h_wr_cycles=%0d h_rd_cycles=%0d p_rd_lat_min=%0d p_rd_lat_avg=%0.2f p_rd_lat_max=%0d",
                     p_wr_last - p_wr_first, p_rd_last - p_rd_first,
                     h_wr_last - h_wr_first, h_rd_last - h_rd_first,
                     p_lat_min, (p_lat_n == 0) ? 0.0 : real'(p_lat_sum) / real'(p_lat_n),
                     p_lat_max);
        end else begin
            $display("TB_STAT p_cmds=%0d h_cmds=%0d p_reads=%0d h_reads=%0d cycles=%0d", p_cmd_n, h_cmd_n, p_rd_count, h_rd_count, cycle_e);
        end
        $display("TB_DONE records=%0d cycles=%0d", p_rd_count + h_rd_count,
                 cycle_e);
        $finish;
    end

endmodule

module tb_ddr_chan_random ();
    tb_ddr_chan #(.RATE(1'b0)) u ();
endmodule

module tb_ddr_chan_cross ();
    tb_ddr_chan #(.RATE(1'b0)) u ();
endmodule

module tb_ddr_chan_rate ();
    tb_ddr_chan #(.RATE(1'b1)) u ();
endmodule

module tb_ddr_chan_reset ();
    tb_ddr_chan #(.RATE(1'b0)) u ();
endmodule

`default_nettype wire
