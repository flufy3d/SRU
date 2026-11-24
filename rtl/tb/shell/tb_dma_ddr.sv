`default_nettype none
// `sru_dma_ddr` 的测试平台：硬核两个 DMA 数据主端口的行为模型、两路 DDR 的 H 口模型、
// Python 模型给出的突发向量与期望值。
//
// 用例见 tools/rtl/cases_dma_ddr.py。四个顶层：
//   tb_dma_ddr_write / tb_dma_ddr_read / tb_dma_ddr_mixed：随机反压与写拍间空拍；
//   tb_dma_ddr_rate：H 口一直 ready、读延迟固定 12 拍、命令源一直 valid（忽略 +bp）。
//
// 时钟：单时钟 4000 ps（250 MHz），复位在 negedge 释放。
//
// 向量（每记录 BURST_RB 字节）字段 seq / sync / write / addr / n / d_0..d_15 /
// be_0..be_15 / sync_wr / sync_rd / sync_beats，含义见 cases_dma_ddr.py 文件头。
// 写驱动与读驱动各开一次向量文件，按记录顺序各处理自己方向；遇到 sync 记录两边都停下，
// 等 DUT 的 st_wr_words / st_rd_words / 已输出读拍数都达到记录里的期望值再继续（屏障用
// 代计数器 sync_gen 释放，见 tb 里的 always_ff）。
//
// 硬核主端口模型：
//   - rdm（写突发）：地址只在第一拍给出，之后每拍 +32 字节；拍间按 +bp 随机插入
//     write 为低的空拍；waitrequest 为高的拍不算，命令保持不变。
//   - wrm（读突发）：连续发起，不等数据；遵守 waitrequest；数据按命令顺序检查数量。
//
// 两路 H 口模型：512 位字的稀疏存储（关联数组），按字节掩码合并；没写过的字读出来是
// 由地址算出的固定图案（与 cases_dma_ddr.py 的 pat512 同一个式子）。c_ready 按 +bp
// 随机拉低；读数据在 4–40 拍随机延迟后按序返回、遵守 r_ready（RATE 模式固定 12 拍、
// 不反压）。测试结束把被写过的字整个导出，由 tools/rtl_sim 与 Python 模型比较。
//
// 结束前在 A、B 两路边界上故意发一条 2 拍写突发（第一拍在 A 路最后一个字的高半，第二
// 拍落到 B 路第一个字的低半），检查 err_cross 置位；这条突发在存储导出之后，不污染
// 比较。
//
// 从硬件实验室 `MS-FPGA1768-Hardware-Lab` 的 `projects/07_dma/sim/tb_dma.sv` 与
// `projects/07_dma/dma_beats.sv`（2026-11-24 只读参考）借用硬核突发模型的写法，从
// `rtl/tb/common/vec_sink.sv` 借用 `%u` 原始字节写文件的方式；没有 include 或路径
// 引用那个仓库。
`include "burst_vec.svh"
`include "rd_vec.svh"
`include "mem_a_vec.svh"

// --------------------------------------------------------------------------- 公共小函数
// 三个模型各用一份（不跨模块共享），移植自 tb_ddr_chan.sv 的 xorshift。

// --------------------------------------------------------------------------- 写方向突发源
module dma_ddr_wr_src #(
    parameter bit DENSE = 0
) (
    input  wire logic          clk,
    input  wire logic          rst,
    input  wire logic [15:0]   sync_gen,
    output logic               rdm_write,
    output logic [63:0]        rdm_address,
    output logic [255:0]       rdm_writedata,
    output logic [31:0]        rdm_byteenable,
    output logic [4:0]         rdm_burstcount,
    input  wire logic          rdm_waitrequest,
    output logic               at_sync,
    output logic [15:0]        sync_seq,
    output logic [31:0]        sync_wr,
    output logic [31:0]        sync_rd,
    output logic [31:0]        sync_beats,
    output logic               done
);
    localparam int W = BURST_RB * 8;

    logic [W-1:0] rec;
    int           fd;
    int           nread;
    int           bp;
    int           seed_arg;
    logic [31:0]  rng;
    string        path;
    logic [15:0]  seen_gen;

    function automatic logic [31:0] xs(input logic [31:0] x);
        x = x ^ (x << 13);
        x = x ^ (x >> 17);
        x = x ^ (x << 5);
        return x;
    endfunction

    task automatic drive_beat(input logic [255:0] d, input logic [31:0] be,
                              input logic first, input logic [63:0] a,
                              input logic [4:0] bc);
        rdm_write      <= 1'b1;
        rdm_writedata  <= d;
        rdm_byteenable <= be;
        if (first) begin
            rdm_address    <= a;
            rdm_burstcount <= bc;
        end
        @(posedge clk);
        while (rdm_waitrequest) @(posedge clk);
    endtask

    initial begin : run
        int n;
        logic [63:0] a;
        path     = "";
        bp       = 50;
        seed_arg = 1;
        void'($value$plusargs("burst=%s", path));
        void'($value$plusargs("bp=%d", bp));
        void'($value$plusargs("seed=%d", seed_arg));
        if (path == "") begin
            $display("TB_WR_NOARG");
            $fatal(1);
        end
        fd = $fopen(path, "rb");
        if (fd == 0) begin
            $display("TB_WR_OPEN path=%s", path);
            $fatal(1);
        end
        rng = 32'(seed_arg) * 32'd2654435761 + 32'h5A5A_1234;
        if (rng == 32'd0) rng = 32'd1;

        wait (rst == 1'b0);
        done    = 1'b0;
        at_sync = 1'b0;
        rdm_write      = 1'b0;
        rdm_address    = '0;
        rdm_writedata  = '0;
        rdm_byteenable = '0;
        rdm_burstcount = '0;

        nread = $fread(rec, fd);
        while (nread != 0) begin
            if (nread != BURST_RB) begin
                $display("TB_WR_SHORT bytes=%0d record_bytes=%0d", nread, BURST_RB);
                $fatal(1);
            end
            if (rec[BURST_SYNC_LSB]) begin
                sync_seq   = 16'(rec[BURST_SEQ_LSB +: BURST_SEQ_W]);
                sync_wr    = 32'(rec[BURST_SYNC_WR_LSB +: BURST_SYNC_WR_W]);
                sync_rd    = 32'(rec[BURST_SYNC_RD_LSB +: BURST_SYNC_RD_W]);
                sync_beats = 32'(rec[BURST_SYNC_BEATS_LSB +: BURST_SYNC_BEATS_W]);
                at_sync = 1'b1;
                seen_gen = sync_gen;
                @(posedge clk);
                while (sync_gen == seen_gen) @(posedge clk);
                at_sync = 1'b0;
            end else if (rec[BURST_WRITE_LSB]) begin
                n = int'(rec[BURST_N_LSB +: BURST_N_W]);
                if (n < 1) begin
                    $display("TB_WR_BURST_ZERO seq=%0d", rec[BURST_SEQ_LSB +: BURST_SEQ_W]);
                    $fatal(1);
                end
                a = 64'(rec[BURST_ADDR_LSB +: BURST_ADDR_W]);
                for (int i = 0; i < n; i++) begin
                    drive_beat(rec[BURST_D_0_LSB - 256 * i +: 256],
                               rec[BURST_BE_0_LSB - 32 * i +: 32],
                               i == 0, a, 5'(n));
                    if (!DENSE && (i + 1 < n)) begin
                        rng = xs(rng);
                        if ((rng % 32'd100) < 32'(bp)) begin
                            rdm_write <= 1'b0;
                            repeat (1 + int'(rng % 32'd3)) @(posedge clk);
                        end
                    end
                end
                rdm_write <= 1'b0;
                if (!DENSE) @(posedge clk);
            end
            nread = $fread(rec, fd);
        end
        rdm_write <= 1'b0;
        @(posedge clk);
        done = 1'b1;
    end
endmodule

// --------------------------------------------------------------------------- 读方向突发源
module dma_ddr_rd_src #(
    parameter bit DENSE = 0
) (
    input  wire logic        clk,
    input  wire logic        rst,
    input  wire logic [15:0] sync_gen,
    output logic             wrm_read,
    output logic [63:0]      wrm_address,
    output logic [4:0]       wrm_burstcount,
    input  wire logic        wrm_waitrequest,
    output logic             at_sync,
    output logic [15:0]      sync_seq,
    output logic [31:0]      sync_wr,
    output logic [31:0]      sync_rd,
    output logic [31:0]      sync_beats,
    output logic             done
);
    localparam int W = BURST_RB * 8;

    logic [W-1:0] rec;
    int           fd;
    int           nread;
    int           bp;
    int           seed_arg;
    logic [31:0]  rng;
    string        path;
    logic [15:0]  seen_gen;

    function automatic logic [31:0] xs(input logic [31:0] x);
        x = x ^ (x << 13);
        x = x ^ (x >> 17);
        x = x ^ (x << 5);
        return x;
    endfunction

    initial begin : run
        int n;
        logic [63:0] a;
        path     = "";
        bp       = 50;
        seed_arg = 1;
        void'($value$plusargs("burst=%s", path));
        void'($value$plusargs("bp=%d", bp));
        void'($value$plusargs("seed=%d", seed_arg));
        if (path == "") begin
            $display("TB_RD_NOARG");
            $fatal(1);
        end
        fd = $fopen(path, "rb");
        if (fd == 0) begin
            $display("TB_RD_OPEN path=%s", path);
            $fatal(1);
        end
        rng = 32'(seed_arg) * 32'd2246822519 + 32'hA5A5_4321;
        if (rng == 32'd0) rng = 32'd1;

        wait (rst == 1'b0);
        done    = 1'b0;
        at_sync = 1'b0;
        wrm_read       = 1'b0;
        wrm_address    = '0;
        wrm_burstcount = '0;

        nread = $fread(rec, fd);
        while (nread != 0) begin
            if (nread != BURST_RB) begin
                $display("TB_RD_SHORT bytes=%0d record_bytes=%0d", nread, BURST_RB);
                $fatal(1);
            end
            if (rec[BURST_SYNC_LSB]) begin
                sync_seq   = 16'(rec[BURST_SEQ_LSB +: BURST_SEQ_W]);
                sync_wr    = 32'(rec[BURST_SYNC_WR_LSB +: BURST_SYNC_WR_W]);
                sync_rd    = 32'(rec[BURST_SYNC_RD_LSB +: BURST_SYNC_RD_W]);
                sync_beats = 32'(rec[BURST_SYNC_BEATS_LSB +: BURST_SYNC_BEATS_W]);
                at_sync = 1'b1;
                seen_gen = sync_gen;
                @(posedge clk);
                while (sync_gen == seen_gen) @(posedge clk);
                at_sync = 1'b0;
            end else if (!rec[BURST_WRITE_LSB]) begin
                n = int'(rec[BURST_N_LSB +: BURST_N_W]);
                if (n < 1) begin
                    $display("TB_RD_BURST_ZERO seq=%0d", rec[BURST_SEQ_LSB +: BURST_SEQ_W]);
                    $fatal(1);
                end
                a = 64'(rec[BURST_ADDR_LSB +: BURST_ADDR_W]);
                wrm_read       <= 1'b1;
                wrm_address    <= a;
                wrm_burstcount <= 5'(n);
                @(posedge clk);
                while (wrm_waitrequest) @(posedge clk);
                wrm_read <= 1'b0;
                if (!DENSE && (rng % 32'd100) < 32'(bp)) begin
                    rng = xs(rng);
                    repeat (int'(rng % 32'd3)) @(posedge clk);
                end
            end
            nread = $fread(rec, fd);
        end
        wrm_read <= 1'b0;
        @(posedge clk);
        done = 1'b1;
    end
endmodule

// --------------------------------------------------------------------------- 读数据接收端
// 每个 wrm_readdatavalid 写一条 RD_RB 字节记录（`%u` 原始字节，大端），计数。
module dma_ddr_rd_sink (
    input  wire logic        clk,
    input  wire logic        rst,
    input  wire logic        valid,
    input  wire logic [255:0] data,
    input  wire logic        close_now,
    output longint unsigned  count,
    output longint unsigned  exp_n
);
    int           fd;
    string        path;
    logic [31:0]  word;

    initial begin
        path = "";
        void'($value$plusargs("rd=%s", path));
        if (path == "") begin
            $display("TB_RDSINK_NOARG");
            $fatal(1);
        end
        if (!$value$plusargs("rd_n=%d", exp_n)) begin
            $display("TB_RDSINK_NOCOUNT");
            $fatal(1);
        end
        fd = $fopen(path, "wb");
        if (fd == 0) begin
            $display("TB_RDSINK_OPEN path=%s", path);
            $fatal(1);
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            count <= 0;
        end else if (valid) begin
            if ($isunknown(data)) begin
                $display("TB_RDSINK_X record=%0d", count);
                $fatal(1);
            end
            for (int i = 0; i < RD_RB / 4; i++) begin
                word = data[RD_RW-1-32*i -: 32];
                $fwrite(fd, "%u", {word[7:0], word[15:8], word[23:16], word[31:24]});
            end
            count <= count + 1;
        end
    end

    always @(posedge clk) begin
        if (close_now && fd != 0) begin
            $fclose(fd);
            fd = 0;
        end
    end
endmodule

// --------------------------------------------------------------------------- H 口存储模型
module dma_ddr_h_model #(
    parameter int  PORT = 0,
    parameter bit  RATE = 0,
    parameter int  RQD  = 64
) (
    input  wire logic         clk,
    input  wire logic         rst,
    input  wire logic         c_valid,
    output logic              c_ready,
    input  wire logic         c_write,
    input  wire logic [24:0]  c_addr,
    input  wire logic [511:0] c_wdata,
    input  wire logic [63:0]  c_be,
    output logic              r_valid,
    input  wire logic         r_ready,
    output logic [511:0]      r_data,
    output int unsigned       n_cmd
);
    logic [511:0] mem [logic [24:0]];
    logic [511:0] rq_data [0:RQD-1];
    int           rq_due  [0:RQD-1];
    int           rq_wp, rq_rp, rq_cnt, last_due;
    int           bp, seed_arg, lat, due, n_cnt;
    logic [31:0]  rng_rdy, rng_lat;
    logic [31:0]  seed_rdy, seed_lat;
    int           cyc;

    function automatic logic [31:0] xs(input logic [31:0] x);
        x = x ^ (x << 13);
        x = x ^ (x >> 17);
        x = x ^ (x << 5);
        return x;
    endfunction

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

    function automatic logic [511:0] merge(input logic [511:0] old_w,
                                           input logic [511:0] wdat,
                                           input logic [63:0]  ben);
        logic [511:0] r;
        r = old_w;
        for (int i = 0; i < 64; i++) begin
            if (ben[i]) r[8*i +: 8] = wdat[8*i +: 8];
        end
        return r;
    endfunction

    function automatic logic [511:0] mem_word(input logic [24:0] addr);
        if (mem.exists(addr)) begin
            return mem[addr];
        end
        return pat512(addr);
    endfunction

    initial begin
        bp       = 50;
        seed_arg = 1;
        void'($value$plusargs("bp=%d", bp));
        void'($value$plusargs("seed=%d", seed_arg));
        rng_rdy = 32'(seed_arg) * 32'd374761393 + 32'(PORT + 1) * 32'd668265263 + 32'd12345;
        rng_lat = 32'(seed_arg) * 32'd1274126177 + 32'(PORT + 1) * 32'd2246822519 + 32'd54321;
        if (rng_rdy == 32'd0) rng_rdy = 32'd1;
        if (rng_lat == 32'd0) rng_lat = 32'd1;
        seed_rdy = rng_rdy;
        seed_lat = rng_lat;
    end

    assign r_valid = (rq_cnt > 0) && (rq_due[rq_rp] <= cyc);
    assign r_data  = rq_data[rq_rp];

    always @(posedge clk) begin
        if (rst) begin
            c_ready  <= 1'b1;
            rq_wp    <= 0;
            rq_rp    <= 0;
            rq_cnt   <= 0;
            last_due <= 0;
            rng_rdy  <= seed_rdy;
            rng_lat  <= seed_lat;
            cyc      <= 0;
            n_cmd    <= 0;
        end else begin
            cyc     <= cyc + 1;
            rng_rdy <= xs(rng_rdy);
            rng_lat <= xs(rng_lat);
            c_ready <= RATE || ((rng_rdy % 32'd100) >= 32'(bp));

            n_cnt = rq_cnt;
            // 返回（本拍的 r_valid 由上面的 assign 给出）
            if (r_valid && r_ready) begin
                rq_rp <= (rq_rp == RQD - 1) ? 0 : rq_rp + 1;
                n_cnt = n_cnt - 1;
            end
            // 命令
            if (c_valid && c_ready) begin
                n_cmd <= n_cmd + 1;
                if (c_write) begin
                    mem[c_addr] = merge(mem_word(c_addr), c_wdata, c_be);
                end else begin
                    lat = RATE ? 12 : 4 + int'(rng_lat % 32'd37);
                    due = cyc + lat;
                    if (due <= last_due) due = last_due + 1;
                    last_due <= due;
                    rq_data[rq_wp] <= mem_word(c_addr);
                    rq_due[rq_wp]  <= due;
                    rq_wp <= (rq_wp == RQD - 1) ? 0 : rq_wp + 1;
                    n_cnt = n_cnt + 1;
                    if (n_cnt > RQD) begin
                        $display("TB_H_RQ_OVF port=%0d", PORT);
                        $fatal(1);
                    end
                end
            end
            rq_cnt <= n_cnt;
        end
    end

    // 导出被写过的字（addr + 512 位数据），由 Python 侧排序比较。
    task automatic dump(input string path, input int expect_n);
        int fd;
        logic [MEM_A_RB*8-1:0] rec;
        logic [31:0] word;
        fd = $fopen(path, "wb");
        if (fd == 0) begin
            $display("TB_MEM_OPEN port=%0d path=%s", PORT, path);
            $fatal(1);
        end
        if (mem.num() != expect_n) begin
            $display("TB_MEM_COUNT port=%0d model=%0d expected=%0d",
                     PORT, mem.num(), expect_n);
            $fatal(1);
        end
        foreach (mem[k]) begin
            rec = '0;
            rec[MEM_A_ADDR_LSB +: MEM_A_ADDR_W] = 25'(k);
            rec[MEM_A_DATA_LSB +: MEM_A_DATA_W] = mem[k];
            for (int i = 0; i < MEM_A_RB / 4; i++) begin
                word = rec[MEM_A_RW-1-32*i -: 32];
                $fwrite(fd, "%u", {word[7:0], word[15:8], word[23:16], word[31:24]});
            end
        end
        $fclose(fd);
    endtask
endmodule

// --------------------------------------------------------------------------- 主测试平台
module tb_dma_ddr #(
    parameter bit RATE = 0
) ();
    timeunit 1ps;
    timeprecision 1ps;

    localparam int PERIOD = 4000;      // 250 MHz
    localparam int RST_CYCLES = 8;

    function automatic logic [31:0] xs(input logic [31:0] x);
        x = x ^ (x << 13);
        x = x ^ (x >> 17);
        x = x ^ (x << 5);
        return x;
    endfunction

    // ------------------------------------------------------------------ 时钟
    logic clk;

    initial begin : gen_clk
        int seed_arg;
        logic [31:0] r;
        seed_arg = 1;
        void'($value$plusargs("seed=%d", seed_arg));
        r = xs(32'(seed_arg) * 32'd3266489917 + 32'd12345);
        clk = 1'b0;
        #(r % 32'(PERIOD));
        forever begin
            #2000 clk = 1'b1;
            #2000 clk = 1'b0;
        end
    end

    // ------------------------------------------------------------------ 复位
    logic rst;
    initial begin
        rst = 1'b1;
        repeat (RST_CYCLES) @(negedge clk);
        rst = 1'b0;
    end

    // ------------------------------------------------------------------ 看门狗
    int unsigned cycle;
    int unsigned timeout;
    initial begin
        timeout = 5_000_000;
        void'($value$plusargs("timeout=%d", timeout));
    end
    always_ff @(posedge clk) begin
        if (rst) begin
            cycle <= 0;
        end else begin
            cycle <= cycle + 1;
            if (cycle >= timeout) begin
                $display("TB_TIMEOUT cycle=%0d wr_words=%0d rd_words=%0d wcnt=%0d rdm_wr=%0d wrq=%0d wrm_rd=%0d wrm_wq=%0d rdq=%0d wr_sync=%0d rd_sync=%0d wr_done=%0d rd_done=%0d",
                         cycle, st_wr_words, st_rd_words, dut.wcmd_cnt, rdm_write,
                         rdm_waitrequest, wrm_read, wrm_waitrequest, dut.rq_cnt,
                         wr_at_sync, rd_at_sync, wr_done, rd_done);
                $fatal(1);
            end
        end
    end

    // ------------------------------------------------------------------ 突发源
    logic        src_wr_write;
    logic [63:0] src_wr_addr;
    logic [255:0] src_wr_data;
    logic [31:0] src_wr_be;
    logic [4:0]  src_wr_bc;
    logic        wr_at_sync, wr_done;
    logic [15:0] wr_sync_seq;
    logic [31:0] wr_sync_wr, wr_sync_rd, wr_sync_beats;

    logic        src_rd_read;
    logic [63:0] src_rd_addr;
    logic [4:0]  src_rd_bc;
    logic        rd_at_sync, rd_done;
    logic [15:0] rd_sync_seq;
    logic [31:0] rd_sync_wr, rd_sync_rd, rd_sync_beats;

    logic [15:0] sync_gen;
    logic        rdm_waitrequest;
    logic        wrm_waitrequest;

    dma_ddr_wr_src #(.DENSE(RATE)) u_wr_src (
        .clk (clk), .rst (rst), .sync_gen (sync_gen),
        .rdm_write (src_wr_write), .rdm_address (src_wr_addr),
        .rdm_writedata (src_wr_data), .rdm_byteenable (src_wr_be),
        .rdm_burstcount (src_wr_bc),
        .rdm_waitrequest (rdm_waitrequest),
        .at_sync (wr_at_sync), .sync_seq (wr_sync_seq),
        .sync_wr (wr_sync_wr), .sync_rd (wr_sync_rd), .sync_beats (wr_sync_beats),
        .done (wr_done)
    );

    dma_ddr_rd_src #(.DENSE(RATE)) u_rd_src (
        .clk (clk), .rst (rst), .sync_gen (sync_gen),
        .wrm_read (src_rd_read), .wrm_address (src_rd_addr),
        .wrm_burstcount (src_rd_bc),
        .wrm_waitrequest (wrm_waitrequest),
        .at_sync (rd_at_sync), .sync_seq (rd_sync_seq),
        .sync_wr (rd_sync_wr), .sync_rd (rd_sync_rd), .sync_beats (rd_sync_beats),
        .done (rd_done)
    );

    // 跨路突发（结束前的手动检查）覆盖 rdm 源
    logic        cross_en, cross_write;
    logic [63:0] cross_addr;
    logic [255:0] cross_data;
    logic [31:0] cross_be;
    logic [4:0]  cross_bc;

    logic        rdm_write;
    logic [63:0] rdm_address;
    logic [255:0] rdm_writedata;
    logic [31:0] rdm_byteenable;
    logic [4:0]  rdm_burstcount;

    assign rdm_write      = cross_en ? cross_write : src_wr_write;
    assign rdm_address    = cross_en ? cross_addr  : src_wr_addr;
    assign rdm_writedata  = cross_en ? cross_data  : src_wr_data;
    assign rdm_byteenable = cross_en ? cross_be    : src_wr_be;
    assign rdm_burstcount = cross_en ? cross_bc    : src_wr_bc;

    // ------------------------------------------------------------------ 被测模块
    logic         a_c_valid, a_c_ready, a_c_write;
    logic [24:0]  a_c_addr;
    logic [511:0] a_c_wdata;
    logic [63:0]  a_c_be;
    logic         a_r_valid, a_r_ready;
    logic [511:0] a_r_data;
    logic         b_c_valid, b_c_ready, b_c_write;
    logic [24:0]  b_c_addr;
    logic [511:0] b_c_wdata;
    logic [63:0]  b_c_be;
    logic         b_r_valid, b_r_ready;
    logic [511:0] b_r_data;
    logic [31:0]  st_wr_words, st_rd_words;
    logic         err_cross;
    logic         wrm_read;
    logic [63:0]  wrm_address;
    logic [4:0]   wrm_burstcount;
    logic [255:0] wrm_readdata;
    logic         wrm_readdatavalid;

    assign wrm_read       = src_rd_read;
    assign wrm_address    = src_rd_addr;
    assign wrm_burstcount = src_rd_bc;

    sru_dma_ddr dut (
        .clk (clk),
        .rst (rst),
        .rdm_address (rdm_address),
        .rdm_write (rdm_write),
        .rdm_writedata (rdm_writedata),
        .rdm_byteenable (rdm_byteenable),
        .rdm_burstcount (rdm_burstcount),
        .rdm_waitrequest (rdm_waitrequest),
        .wrm_address (wrm_address),
        .wrm_read (wrm_read),
        .wrm_burstcount (wrm_burstcount),
        .wrm_waitrequest (wrm_waitrequest),
        .wrm_readdata (wrm_readdata),
        .wrm_readdatavalid (wrm_readdatavalid),
        .a_c_valid (a_c_valid),
        .a_c_ready (a_c_ready),
        .a_c_write (a_c_write),
        .a_c_addr (a_c_addr),
        .a_c_wdata (a_c_wdata),
        .a_c_be (a_c_be),
        .a_r_valid (a_r_valid),
        .a_r_ready (a_r_ready),
        .a_r_data (a_r_data),
        .b_c_valid (b_c_valid),
        .b_c_ready (b_c_ready),
        .b_c_write (b_c_write),
        .b_c_addr (b_c_addr),
        .b_c_wdata (b_c_wdata),
        .b_c_be (b_c_be),
        .b_r_valid (b_r_valid),
        .b_r_ready (b_r_ready),
        .b_r_data (b_r_data),
        .st_wr_words (st_wr_words),
        .st_rd_words (st_rd_words),
        .err_cross (err_cross)
    );

    // ------------------------------------------------------------------ 两路 H 口模型
    int unsigned a_n_cmd, b_n_cmd;

    dma_ddr_h_model #(.PORT(0), .RATE(RATE)) u_mem_a (
        .clk (clk), .rst (rst),
        .c_valid (a_c_valid), .c_ready (a_c_ready), .c_write (a_c_write),
        .c_addr (a_c_addr), .c_wdata (a_c_wdata), .c_be (a_c_be),
        .r_valid (a_r_valid), .r_ready (a_r_ready), .r_data (a_r_data),
        .n_cmd (a_n_cmd)
    );
    dma_ddr_h_model #(.PORT(1), .RATE(RATE)) u_mem_b (
        .clk (clk), .rst (rst),
        .c_valid (b_c_valid), .c_ready (b_c_ready), .c_write (b_c_write),
        .c_addr (b_c_addr), .c_wdata (b_c_wdata), .c_be (b_c_be),
        .r_valid (b_r_valid), .r_ready (b_r_ready), .r_data (b_r_data),
        .n_cmd (b_n_cmd)
    );

    // ------------------------------------------------------------------ 读数据接收端
    longint unsigned rd_count, rd_expect;
    logic            rd_close;

    dma_ddr_rd_sink u_rd_sink (
        .clk (clk), .rst (rst),
        .valid (wrm_readdatavalid), .data (wrm_readdata),
        .close_now (rd_close),
        .count (rd_count), .exp_n (rd_expect)
    );

    // ------------------------------------------------------------------ 同步屏障
    wire logic both_at_sync = wr_at_sync && rd_at_sync && (wr_sync_seq == rd_sync_seq);
    wire logic sync_cond = (st_wr_words == wr_sync_wr) &&
                           (st_rd_words == wr_sync_rd) &&
                           (rd_count == wr_sync_beats);

    logic sync_fired;
    always_ff @(posedge clk) begin
        if (rst) begin
            sync_gen   <= 16'd0;
            sync_fired <= 1'b0;
        end else begin
            if (!both_at_sync) begin
                sync_fired <= 1'b0;
            end else if (sync_cond && !sync_fired) begin
                sync_gen   <= sync_gen + 16'd1;
                sync_fired <= 1'b1;
            end
        end
    end

    // ------------------------------------------------------------------ 完成
    wire logic finished = wr_done && rd_done;

    // 写拍数 / 速率统计（跨路检查用不到，只统计 rdm 真实接收的拍）
    int unsigned wr_beats;
    int unsigned wr_first, wr_last;
    logic        wr_seen;
    int unsigned rd_first, rd_last;
    logic        rd_seen;

    always_ff @(posedge clk) begin
        if (rst) begin
            wr_beats <= 0;
            wr_seen  <= 1'b0;
            wr_first <= 0;
            wr_last  <= 0;
        end else if (rdm_write && !rdm_waitrequest) begin
            if (!wr_seen) begin
                wr_seen  <= 1'b1;
                wr_first <= cycle;
            end
            wr_last  <= cycle;
            wr_beats <= wr_beats + 1;
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            rd_seen  <= 1'b0;
            rd_first <= 0;
            rd_last  <= 0;
        end else begin
            if (wrm_read && !wrm_waitrequest && !rd_seen) begin
                rd_seen  <= 1'b1;
                rd_first <= cycle;
            end
            if (wrm_readdatavalid) begin
                rd_last <= cycle;
                if (!rd_seen) begin
                    $display("TB_RD_BEFORE_CMD");
                    $fatal(1);
                end
            end
        end
    end

    // 速率用例：下游一直 ready 时写方向的 waitrequest 必须一直为低（复位后前几拍除外）。
    always_ff @(posedge clk) begin
        if (!rst && RATE && (cycle > 8) && rdm_write && rdm_waitrequest) begin
            $display("TB_RATE_WR_WAIT cycle=%0d", cycle);
            $fatal(1);
        end
    end

    // ------------------------------------------------------------------ 结束流程
    string mem_a_path, mem_b_path;
    int    mem_a_n, mem_b_n;

    initial begin : finish
        mem_a_path = "";
        mem_b_path = "";
        mem_a_n    = 0;
        mem_b_n    = 0;
        void'($value$plusargs("mem_a=%s", mem_a_path));
        void'($value$plusargs("mem_b=%s", mem_b_path));
        void'($value$plusargs("mem_a_n=%d", mem_a_n));
        void'($value$plusargs("mem_b_n=%d", mem_b_n));
        cross_en    = 1'b0;
        cross_write = 1'b0;
        cross_addr  = '0;
        cross_data  = '0;
        cross_be    = '0;
        cross_bc    = '0;
        rd_close    = 1'b0;

        wait (rst == 1'b0);
        wait (finished);
        repeat (200) @(posedge clk);

        if (wr_at_sync || rd_at_sync) begin
            $display("TB_STILL_AT_SYNC");
            $fatal(1);
        end
        if (err_cross !== 1'b0) begin
            $display("TB_CROSS_EARLY");
            $fatal(1);
        end
        if (rd_count != rd_expect) begin
            $display("TB_RD_COUNT got=%0d expected=%0d", rd_count, rd_expect);
            $fatal(1);
        end
        // 先关读数据文件，再导出存储
        rd_close = 1'b1;
        @(posedge clk);
        rd_close = 1'b0;

        u_mem_a.dump(mem_a_path, mem_a_n);
        u_mem_b.dump(mem_b_path, mem_b_n);

        // 统计（跨路检查的 2 拍不算进来）
        if (RATE) begin
            if (wr_beats != 32'd4096 || rd_count != 64'd4096) begin
                $display("TB_RATE_BEATS wr=%0d rd=%0d", wr_beats, rd_count);
                $fatal(1);
            end
            $display("TB_STAT wr_beats=%0d wr_cycles=%0d rd_beats=%0d rd_cycles=%0d",
                     wr_beats, wr_last - wr_first, rd_count, rd_last - rd_first);
            if ((wr_last - wr_first) > 32'd4200) begin
                $display("TB_RATE_SLOW_WR cycles=%0d", wr_last - wr_first);
                $fatal(1);
            end
            if ((rd_last - rd_first) > 32'd4600) begin
                $display("TB_RATE_SLOW_RD cycles=%0d", rd_last - rd_first);
                $fatal(1);
            end
        end else begin
            $display("TB_STAT wr_beats=%0d rd_beats=%0d wr_words=%0d rd_words=%0d cycles=%0d",
                     wr_beats, rd_count, st_wr_words, st_rd_words, cycle);
        end

        // 跨路检查：A 路最后一个字的高半 + B 路第一个字的低半，同一个突发。
        @(posedge clk);
        cross_en   = 1'b1;
        cross_write = 1'b1;
        cross_addr  = 64'h0000_0000_7FFF_FFE0;   // addr[31]=0，addr[30:6]=全 1，addr[5]=1
        cross_data  = {8{32'hC0DE_1234}};
        cross_be    = 32'hFFFF_FFFF;
        cross_bc    = 5'd2;
        @(posedge clk);
        while (rdm_waitrequest) @(posedge clk);
        // 第二拍（地址自动 +32，落到 B 路第一个字的低半）
        @(posedge clk);
        while (rdm_waitrequest) @(posedge clk);
        cross_write = 1'b0;
        @(posedge clk);
        cross_en = 1'b0;
        if (err_cross !== 1'b1) begin
            $display("TB_CROSS_FLAG");
            $fatal(1);
        end
        repeat (100) @(posedge clk);

        $display("TB_DONE records=%0d cycles=%0d", rd_count, cycle);
        $finish;
    end
endmodule

module tb_dma_ddr_write ();
    tb_dma_ddr #(.RATE(1'b0)) u ();
endmodule

module tb_dma_ddr_read ();
    tb_dma_ddr #(.RATE(1'b0)) u ();
endmodule

module tb_dma_ddr_mixed ();
    tb_dma_ddr #(.RATE(1'b0)) u ();
endmodule

module tb_dma_ddr_rate ();
    tb_dma_ddr #(.RATE(1'b1)) u ();
endmodule

`default_nettype wire
