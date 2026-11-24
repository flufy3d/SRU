`timescale 1ns / 1ps
`default_nettype none
// --------------------------------------------------------------------------
// tb_shell_port — sru_shell_port 的自检式测试平台
//
// 来源：硬件实验室仓库 MS-FPGA1768-Hardware-Lab，
//       projects/07_dma/sim/tb_dma.sv，复制日期 2026-11-24，
//       对方仓库提交 3c131eb。
//       该测试平台所属的 07_dma 设计 2026-11-20 在板卡上实测通过
//       （双向各约 7.1 GB/s，数据全对）。
//
// 本文件相对 tb_dma.sv 的改动：
//   1. 被测模块 dma_port → sru_shell_port；BAR0 地址 16 → 12 位；
//      主机内存块表 0x1000 + 8*i → 0x800 + 8*i。
//   2. 去掉 4 MB 片上 RAM，换成两路 DDR 的 H 口 512 位存储模型
//      （按 tb_dma_ddr.sv 的 dma_ddr_h_model 写法：稀疏存储、按字节掩码
//      合并、没写过的字取地址图案、随机 c_ready、4–40 拍乱序内按序读延迟）。
//   3. 保留 tb_dma.sv 的硬核行为模型：readyLatency 3 的描述符口、6 深 FIFO、
//      ready = count < 3、违反即失败；读 DMA 的突发长度随机、乱序、带间隔；
//      流水式的写 DMA 读；带随机 waitrequest 的 TX 从端口；主机内存稀疏模型与
//      64 个分散的 4 MB 块。随机数改用按 +seed 播种的 xorshift，三个种子可复现。
//   4. 测试改成 10 个带名字的测试（见 test_* 任务），每个测试前后复位、清模型、
//      重写块表；失败时打印测试名。`TB_DONE` 只在全部通过时打印。
//   5. 加本文件头（原文英文注释保留在被改写的模型里）。
//
// 跑法：
//   python -m tools.rtl_sim shell_port_all --seed 1
//   python -m tools.rtl_sim shell_port_h2d_a --seed 7
//   （shell_port_<名字> 只跑对应的一项；不带后缀的 all 跑全部 10 项）
// --------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 两路 DDR 的 H 口存储模型（写法来自 rtl/tb/shell/tb_dma_ddr.sv 的
// dma_ddr_h_model，2026-11-24 复制并加 clear_mem / poke / check_range 三个
// 自检用的任务；读延迟和 c_ready 的随机规则保持不变）。
// ---------------------------------------------------------------------------
module shell_port_h_model #(
    parameter int  PORT = 0,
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

    task automatic clear_mem();
        mem.delete();
    endtask

    task automatic poke(input logic [24:0] addr, input logic [511:0] data);
        mem[addr] = data;
    endtask

    // 被写过的字是否全部落在 [lo, hi]；n = 被写过的字数。
    task automatic check_range(input logic [24:0] lo, input logic [24:0] hi,
                               output int out_of_range, output int n);
        out_of_range = 0;
        n = mem.num();
        foreach (mem[k])
            if (k < lo || k > hi) out_of_range++;
    endtask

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
            c_ready <= ((rng_rdy % 32'd100) >= 32'(bp));

            n_cnt = rq_cnt;
            if (r_valid && r_ready) begin
                rq_rp <= (rq_rp == RQD - 1) ? 0 : rq_rp + 1;
                n_cnt = n_cnt - 1;
            end
            if (c_valid && c_ready) begin
                n_cmd <= n_cmd + 1;
                if (c_write) begin
                    mem[c_addr] = merge(mem_word(c_addr), c_wdata, c_be);
                end else begin
                    lat = 4 + int'(rng_lat % 32'd37);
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
endmodule

// ---------------------------------------------------------------------------
// 主测试平台
// ---------------------------------------------------------------------------
module tb_shell_port #(
    parameter int TEST_ONLY = 0        // 0 = 全部 10 项，1..10 = 只跑一项
) ();
    localparam int PERIOD     = 4;      // ns，250 MHz
    localparam int RST_CYCLES = 8;

    import sru_dma_pkg::*;

    // ------------------------------------------------------------------ 时钟
    logic clk;

    initial begin : gen_clk
        int seed_arg;
        logic [31:0] r;
        seed_arg = 1;
        void'($value$plusargs("seed=%d", seed_arg));
        r = 32'(seed_arg) * 32'd3266489917 + 32'd12345;
        clk = 1'b0;
        #(r % 32'(PERIOD));
        forever begin
            #(PERIOD / 2) clk = 1'b1;
            #(PERIOD / 2) clk = 1'b0;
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
    initial begin
        #50ms;
        $display("TB_TIMEOUT global");
        $display("# ==== FAILED (timeout)");
        $fatal(1);
    end

    always_ff @(posedge clk) begin
        if (rst) cycle <= 0;
        else     cycle <= cycle + 1;
    end

    // ------------------------------------------------------------------ 固定输入
    localparam logic [31:0] TEMP_WORD   = 32'h1000_0123;
    localparam logic [31:0] DDR_STATUS  = 32'hD1D1_0003;
    localparam logic [31:0] CORE_STATUS = 32'hC0DE_5401;

    // ------------------------------------------------------------------ BAR0
    logic [11:0] av_address = '0;
    logic        av_read = 1'b0, av_write = 1'b0;
    logic [31:0] av_writedata = '0;
    wire  [31:0] av_readdata;
    wire         av_readdatavalid;

    // ------------------------------------------------------------------ 硬核 DMA 口
    wire          rd_desc_valid, wr_desc_valid;
    wire  [159:0] rd_desc_data, wr_desc_data;
    logic         rd_desc_ready = 1'b0, wr_desc_ready = 1'b0;
    logic         rd_st_valid = 1'b0, wr_st_valid = 1'b0;
    logic [31:0]  rd_st_data = '0, wr_st_data = '0;

    logic [63:0]  rdm_address = '0;
    logic         rdm_write = 1'b0;
    logic [255:0] rdm_writedata = '0;
    logic [31:0]  rdm_byteenable = '0;
    logic [4:0]   rdm_burstcount = '0;
    wire          rdm_waitrequest;

    logic [63:0]  wrm_address = '0;
    logic         wrm_read = 1'b0;
    logic [4:0]   wrm_burstcount = '0;
    wire          wrm_waitrequest;
    wire  [255:0] wrm_readdata;
    wire          wrm_readdatavalid;

    wire  [63:0]  txs_address;
    wire          txs_chipselect, txs_write, txs_read;
    wire  [31:0]  txs_writedata;
    wire  [3:0]   txs_byteenable;
    wire  [4:0]   txs_burstcount;
    logic         txs_waitrequest = 1'b1;

    // 两路 H 口
    wire          a_c_valid, a_c_ready, a_c_write;
    wire  [24:0]  a_c_addr;
    wire  [511:0] a_c_wdata;
    wire  [63:0]  a_c_be;
    wire          a_r_valid, a_r_ready;
    wire  [511:0] a_r_data;
    wire          b_c_valid, b_c_ready, b_c_write;
    wire  [24:0]  b_c_addr;
    wire  [511:0] b_c_wdata;
    wire  [63:0]  b_c_be;
    wire          b_r_valid, b_r_ready;
    wire  [511:0] b_r_data;

    logic [31:0]  core_ctrl;

    sru_shell_port dut (
        .clk (clk), .rst (rst),
        .temp_word (TEMP_WORD), .ddr_status (DDR_STATUS),
        .core_status (CORE_STATUS), .core_ctrl (core_ctrl),
        .av_address (av_address), .av_read (av_read), .av_write (av_write),
        .av_writedata (av_writedata), .av_readdata (av_readdata),
        .av_readdatavalid (av_readdatavalid),
        .rd_desc_valid (rd_desc_valid), .rd_desc_data (rd_desc_data),
        .rd_desc_ready (rd_desc_ready),
        .rd_st_valid (rd_st_valid), .rd_st_data (rd_st_data),
        .rdm_address (rdm_address), .rdm_write (rdm_write),
        .rdm_writedata (rdm_writedata), .rdm_byteenable (rdm_byteenable),
        .rdm_burstcount (rdm_burstcount), .rdm_waitrequest (rdm_waitrequest),
        .wr_desc_valid (wr_desc_valid), .wr_desc_data (wr_desc_data),
        .wr_desc_ready (wr_desc_ready),
        .wr_st_valid (wr_st_valid), .wr_st_data (wr_st_data),
        .wrm_address (wrm_address), .wrm_read (wrm_read),
        .wrm_burstcount (wrm_burstcount), .wrm_waitrequest (wrm_waitrequest),
        .wrm_readdata (wrm_readdata), .wrm_readdatavalid (wrm_readdatavalid),
        .txs_address (txs_address), .txs_chipselect (txs_chipselect),
        .txs_write (txs_write), .txs_writedata (txs_writedata),
        .txs_byteenable (txs_byteenable), .txs_burstcount (txs_burstcount),
        .txs_read (txs_read), .txs_waitrequest (txs_waitrequest),
        .a_c_valid (a_c_valid), .a_c_ready (a_c_ready), .a_c_write (a_c_write),
        .a_c_addr (a_c_addr), .a_c_wdata (a_c_wdata), .a_c_be (a_c_be),
        .a_r_valid (a_r_valid), .a_r_ready (a_r_ready), .a_r_data (a_r_data),
        .b_c_valid (b_c_valid), .b_c_ready (b_c_ready), .b_c_write (b_c_write),
        .b_c_addr (b_c_addr), .b_c_wdata (b_c_wdata), .b_c_be (b_c_be),
        .b_r_valid (b_r_valid), .b_r_ready (b_r_ready), .b_r_data (b_r_data)
    );

    // ------------------------------------------------------------------ H 口模型
    int unsigned a_n_cmd, b_n_cmd;

    shell_port_h_model #(.PORT(0)) u_mem_a (
        .clk (clk), .rst (rst),
        .c_valid (a_c_valid), .c_ready (a_c_ready), .c_write (a_c_write),
        .c_addr (a_c_addr), .c_wdata (a_c_wdata), .c_be (a_c_be),
        .r_valid (a_r_valid), .r_ready (a_r_ready), .r_data (a_r_data),
        .n_cmd (a_n_cmd)
    );
    shell_port_h_model #(.PORT(1)) u_mem_b (
        .clk (clk), .rst (rst),
        .c_valid (b_c_valid), .c_ready (b_c_ready), .c_write (b_c_write),
        .c_addr (b_c_addr), .c_wdata (b_c_wdata), .c_be (b_c_be),
        .r_valid (b_r_valid), .r_ready (b_r_ready), .r_data (b_r_data),
        .n_cmd (b_n_cmd)
    );

    // ------------------------------------------------------------------ 错误计数 / 测试名
    int    errors = 0;
    int    test_errors = 0;
    string test_name = "";
    longint unsigned total_cycle = 0;
    longint unsigned test_start_cycle = 0;

    always_ff @(posedge clk) total_cycle <= total_cycle + 1;

    task automatic fail(input string msg);
        errors++;
        $display("# FAIL [%s] %s (t=%0t)", test_name, msg, $time);
    endtask

    task automatic check(input bit cond, input string msg);
        if (cond) $display("# ok   [%s] %s", test_name, msg);
        else      fail(msg);
    endtask

    task automatic begin_test(input string name);
        test_name = name;
        $display("# ==== %s", name);
    endtask

    task automatic end_test();
        if (errors == test_errors)
            $display("# TEST %s PASS (cycles=%0d)", test_name, total_cycle - test_start_cycle);
        else
            $display("# TEST %s FAIL (cycles=%0d, %0d new errors)",
                     test_name, total_cycle - test_start_cycle, errors - test_errors);
    endtask

    // ------------------------------------------------------------------ 主机内存
    localparam longint unsigned CHUNK = 64'h40_0000;     // 4 MB
    logic [63:0] chunk_addr [64];
    logic [31:0] hmem [longint unsigned];                // index = bus address / 4

    task automatic init_chunk_addr();
        for (int i = 0; i < 64; i++)
            chunk_addr[i] = 64'h0000_0010_0000_0000
                          + 64'(i) * 64'h0000_0001_0040_0000
                          + 64'(i % 3) * 64'h0080_0000;
    endtask

    function automatic logic [63:0] haddr(input int c0, input longint unsigned off);
        return chunk_addr[(c0 + int'(off / CHUNK)) % 64] + (off % CHUNK);
    endfunction

    function automatic logic [31:0] hrd(input logic [63:0] a);
        if (hmem.exists(a >> 2)) return hmem[a >> 2];
        return 32'hDEAD_BEEF;
    endfunction

    function automatic logic [511:0] host_word(input int c, input longint unsigned off);
        logic [511:0] w;
        w = '0;
        for (int k = 0; k < 16; k++)
            w[32*k +: 32] = hrd(haddr(c, off + longint'(4 * k)));
        return w;
    endfunction

    function automatic logic [255:0] host_beat(input int c, input longint unsigned off);
        logic [255:0] w;
        w = '0;
        for (int k = 0; k < 8; k++)
            w[32*k +: 32] = hrd(haddr(c, off + longint'(4 * k)));
        return w;
    endfunction

    function automatic logic [511:0] host_pattern_word(input logic [63:0] a, input logic [31:0] sd);
        return {pat_beat(a + 64'd32, sd), pat_beat(a, sd)};
    endfunction

    task automatic fill_host(input int c, input longint unsigned bytes,
                             input logic [63:0] pat_base, input logic [31:0] sd);
        for (longint unsigned o = 0; o < bytes; o += 4)
            hmem[haddr(c, o) >> 2] = pat_dw(32'((pat_base + o) >> 2), sd);
    endtask

    // ------------------------------------------------------------------ BAR0 访问
    task automatic wr32(input logic [11:0] a, input logic [31:0] d);
        @(posedge clk);
        av_address   <= a;
        av_writedata <= d;
        av_write     <= 1'b1;
        @(posedge clk);
        av_write     <= 1'b0;
    endtask

    task automatic rd32(input logic [11:0] a, output logic [31:0] d);
        @(posedge clk);
        av_address <= a;
        av_read    <= 1'b1;
        @(posedge clk);
        av_read    <= 1'b0;
        while (!av_readdatavalid) @(posedge clk);
        d = av_readdata;
    endtask

    // ------------------------------------------------------------------ 描述符口模型
    // readyLatency 3、6 深 FIFO、ready = count < 3；违反直接失败（与 tb_dma.sv 相同）。
    logic [159:0] rd_q [$], wr_q [$];
    logic [2:0]   rd_rdy_h = '0, wr_rdy_h = '0;

    always @(posedge clk) begin
        if (rd_desc_valid) begin
            if (!rd_rdy_h[2]) fail("read DMA descriptor valid without ready 3 cycles earlier");
            rd_q.push_back(rd_desc_data);
            if (rd_q.size() > 6) fail("read DMA descriptor FIFO overflow");
        end
        if (wr_desc_valid) begin
            if (!wr_rdy_h[2]) fail("write DMA descriptor valid without ready 3 cycles earlier");
            wr_q.push_back(wr_desc_data);
            if (wr_q.size() > 6) fail("write DMA descriptor FIFO overflow");
        end
        rd_rdy_h <= {rd_rdy_h[1:0], rd_desc_ready};
        wr_rdy_h <= {wr_rdy_h[1:0], wr_desc_ready};
        rd_desc_ready <= (rd_q.size() < 3);
        wr_desc_ready <= (wr_q.size() < 3);
    end

    // ------------------------------------------------------------------ 随机数
    logic [31:0] rng_rd, rng_wr, rng_tx;
    int          seed_arg, bp_arg;

    function automatic logic [31:0] xs(input logic [31:0] x);
        x = x ^ (x << 13);
        x = x ^ (x >> 17);
        x = x ^ (x << 5);
        return x;
    endfunction

    // ------------------------------------------------------------------ 读 DMA 模型
    // 读主机内存写进 FPGA（rdm_*）：突发 1–16 拍，8 条一组洗牌，拍间随机空拍。
    logic manual_rd = 1'b0;       // 测试 7 直接发 wrm 突发时置 1
    logic manual_wr = 1'b0;       // 测试 10 的跨路写突发时置 1
    int   exp_wr_words = 0;       // 读 DMA 模型产生的 DDR 写命令期望数

    initial begin : read_mover
        logic [159:0] d;
        logic [63:0]  src, dst;
        int           ndw, nbeats, id;
        int           starts [$];
        wait (rst == 1'b0);
        rng_rd = 32'(seed_arg) * 32'd2654435761 + 32'h1111_2222;
        if (rng_rd == 32'd0) rng_rd = 32'd1;
        forever begin
            @(posedge clk);
            if (rst || manual_wr) continue;
            if (rd_q.size() == 0) continue;
            d = rd_q[0];
            rng_rd = xs(rng_rd);
            repeat (2 + int'(rng_rd % 32'd9)) @(posedge clk);
            void'(rd_q.pop_front());
            src = d[63:0];
            dst = d[127:64];
            ndw = d[145:128];
            id  = d[153:146];
            nbeats = ndw / 8;
            if (ndw % 8 != 0 || src[4:0] != 0 || dst[4:0] != 0)
                fail($sformatf("read descriptor not 32-byte aligned: src %h dst %h dw %0d", src, dst, ndw));
            starts.delete();
            for (int b = 0; b < nbeats; ) begin
                automatic int n = 1 + int'(rng_rd % 32'd16);
                rng_rd = xs(rng_rd);
                if (b + n > nbeats) n = nbeats - b;
                starts.push_back((b << 8) | n);
                b += n;
            end
            for (int g = 0; g < starts.size(); g += 8) begin
                for (int i = g; i < g + 8 && i < starts.size(); i++) begin
                    automatic int j;
                    rng_rd = xs(rng_rd);
                    j = i + int'(rng_rd % 32'(g + 7 < starts.size() - 1 ? g + 8 - i : starts.size() - i));
                    begin
                        automatic int t = starts[i];
                        starts[i] = starts[j];
                        starts[j] = t;
                    end
                end
            end
            foreach (starts[k]) begin
                automatic int b0 = starts[k] >> 8;
                automatic int n  = starts[k] & 8'hFF;
                if (!dst[32])
                    exp_wr_words += (((int'(dst[5]) ^ (b0 & 1)) + n - 1) >> 1) + 1;
                for (int i = 0; i < n; i++) begin
                    logic [255:0] data;
                    for (int w = 0; w < 8; w++)
                        data[32*w +: 32] = hrd(src + 64'((b0 + i) * 32 + 4 * w));
                    rng_rd = xs(rng_rd);
                    if ((rng_rd % 32'd8) == 0) begin
                        rdm_write <= 1'b0;
                        @(posedge clk);
                    end
                    rdm_write      <= 1'b1;
                    rdm_address    <= (i == 0) ? dst + 64'(b0 * 32) : 64'hX;
                    rdm_burstcount <= (i == 0) ? 5'(n) : 5'hX;
                    rdm_writedata  <= data;
                    rdm_byteenable <= 32'hFFFF_FFFF;
                    @(posedge clk);
                    while (rdm_waitrequest) @(posedge clk);
                end
                rdm_write <= 1'b0;
            end
            rdm_write <= 1'b0;
            @(posedge clk);
            rd_st_valid <= 1'b1;
            rd_st_data  <= {23'd0, 1'b1, 8'(id)};
            @(posedge clk);
            rd_st_valid <= 1'b0;
        end
    end

    // ------------------------------------------------------------------ 写 DMA 模型
    logic [63:0]  wr_expect [$];
    int           wr_beats_left [$];
    int           wr_ids [$];
    logic [255:0] man_exp [$];
    int           man_got = 0, man_bad = 0;

    initial begin : write_mover_issue
        logic [159:0] d;
        logic [63:0]  src, dst;
        int           ndw, nbeats;
        wait (rst == 1'b0);
        rng_wr = 32'(seed_arg) * 32'd2246822519 + 32'hA5A5_4321;
        if (rng_wr == 32'd0) rng_wr = 32'd1;
        forever begin
            @(posedge clk);
            if (rst || manual_rd) continue;
            if (wr_q.size() == 0 || wr_ids.size() >= 2) continue;
            d = wr_q.pop_front();
            src = d[63:0];
            dst = d[127:64];
            ndw = d[145:128];
            nbeats = ndw / 8;
            if (ndw % 8 != 0 || src[4:0] != 0 || dst[4:0] != 0)
                fail($sformatf("write descriptor not 32-byte aligned: src %h dst %h dw %0d", src, dst, ndw));
            wr_ids.push_back(d[153:146]);
            wr_beats_left.push_back(nbeats);
            for (int b = 0; b < nbeats; ) begin
                automatic int n = 1 + int'(rng_wr % 32'd16);
                rng_wr = xs(rng_wr);
                if (b + n > nbeats) n = nbeats - b;
                for (int i = 0; i < n; i++)
                    wr_expect.push_back(dst + 64'((b + i) * 32));
                wrm_read       <= 1'b1;
                wrm_address    <= src + 64'(b * 32);
                wrm_burstcount <= 5'(n);
                @(posedge clk);
                while (wrm_waitrequest) @(posedge clk);
                wrm_read <= 1'b0;
                rng_wr = xs(rng_wr);
                if ((rng_wr % 32'd4) == 0) @(posedge clk);
                b += n;
            end
            wrm_read <= 1'b0;
        end
    end

    always @(posedge clk) begin : write_mover_data
        wr_st_valid <= 1'b0;
        if (rst) begin
            wr_st_valid <= 1'b0;
        end else if (manual_rd) begin
            if (wrm_readdatavalid) begin
                if (man_exp.size() == 0) begin
                    fail("manual read: unexpected readdatavalid");
                end else begin
                    automatic logic [255:0] e = man_exp.pop_front();
                    if (wrm_readdata !== e) begin
                        man_bad++;
                        if (man_bad <= 5)
                            $display("# FAIL [%s] manual read beat %0d exp %h got %h",
                                     test_name, man_got, e, wrm_readdata);
                    end
                    man_got++;
                end
            end
        end else if (wrm_readdatavalid) begin
            if (wr_expect.size() == 0) begin
                fail("write DMA: unexpected readdatavalid");
            end else begin
                automatic logic [63:0] a = wr_expect.pop_front();
                for (int w = 0; w < 8; w++)
                    hmem[(a + 64'(4 * w)) >> 2] = wrm_readdata[32*w +: 32];
                wr_beats_left[0]--;
                if (wr_beats_left[0] == 0) begin
                    wr_st_valid <= 1'b1;
                    wr_st_data  <= {23'd0, 1'b1, 8'(wr_ids[0])};
                    void'(wr_beats_left.pop_front());
                    void'(wr_ids.pop_front());
                end
            end
        end
    end

    // ------------------------------------------------------------------ TX 从端口
    int txs_count = 0;

    always @(posedge clk) begin
        rng_tx <= xs(rng_tx);
        txs_waitrequest <= ((rng_tx % 32'd3) == 0);
        if (txs_write && !txs_waitrequest) begin
            if (txs_byteenable != 4'hF || txs_burstcount != 5'd1 || !txs_chipselect)
                fail("txs write is not a single full dword");
            hmem[txs_address >> 2] = txs_writedata;
            txs_count++;
        end
        if (txs_read) fail("txs read");
    end

    // ------------------------------------------------------------------ 寄存器块助手
    localparam logic [11:0] H2D = 12'h100, D2H = 12'h180;
    localparam logic [63:0] STAT_A = 64'h0000_0007_0000_0000;
    localparam logic [63:0] STAT_B = 64'h0000_0007_0000_0020;
    localparam logic [63:0] STAT_C = 64'h0000_0007_0000_0040;
    localparam logic [63:0] STAT_D = 64'h0000_0007_0000_0060;
    localparam logic [63:0] STAT_E = 64'h0000_0007_0000_0080;
    localparam logic [63:0] PAT    = 64'h1_0000_0000;

    task automatic setup_dir(input logic [11:0] blk, input logic [63:0] fpga,
                             input int len, input int chunk0, input int shift,
                             input int loops, input int max_out, input int seq,
                             input logic [63:0] stat);
        wr32(blk + 12'h00, fpga[31:0]);
        wr32(blk + 12'h04, fpga[63:32]);
        wr32(blk + 12'h08, len);
        wr32(blk + 12'h0C, chunk0);
        wr32(blk + 12'h10, shift);
        wr32(blk + 12'h14, loops);
        wr32(blk + 12'h18, max_out);
        wr32(blk + 12'h1C, seq);
        wr32(blk + 12'h20, stat[31:0]);
        wr32(blk + 12'h24, stat[63:32]);
        if (stat != 64'd0) hmem[stat >> 2] = 32'h0;
    endtask

    task automatic init_chunk_table();
        for (int i = 0; i < 64; i++) begin
            wr32(12'h800 + 12'(8 * i),     chunk_addr[i][31:0]);
            wr32(12'h800 + 12'(8 * i) + 4, chunk_addr[i][63:32]);
        end
    endtask

    task automatic wait_status(input logic [63:0] stat, input int seq, input int timeout_us);
        int t = 0;
        while (hrd(stat) !== 32'(seq)) begin
            repeat (250) @(posedge clk);
            t++;
            if (t > timeout_us) begin
                fail($sformatf("timeout waiting for status record seq %0d", seq));
                return;
            end
        end
    endtask

    task automatic run_dir(input logic [11:0] blk, input string name, input int exp_desc,
                           input longint unsigned exp_beats, input logic [63:0] stat,
                           input int seq);
        logic [31:0] v, lo, hi;
        wait_status(stat, seq, 20000);
        rd32(blk + 12'h4C, v);
        check(v[1] && !v[0] && !v[2], $sformatf("%s: STATE done (0x%0h)", name, v));
        rd32(blk + 12'h40, v);
        check(v == exp_desc, $sformatf("%s: %0d descriptors issued (expected %0d)", name, v, exp_desc));
        rd32(blk + 12'h44, v);
        check(v == exp_desc, $sformatf("%s: %0d descriptors done", name, v));
        rd32(blk + 12'h70, lo);
        check(lo == exp_beats, $sformatf("%s: %0d data beats (expected %0d)", name, lo, exp_beats));
        rd32(blk + 12'h78, lo);
        rd32(blk + 12'h7C, hi);
        check(hrd(stat + 4) == lo && hrd(stat + 8) == hi &&
              hrd(stat + 12) == {16'd0, 16'(exp_desc)},
              $sformatf("%s: status record cycles %0d, DW3 0x%08h",
                        name, {hi, lo}, hrd(stat + 12)));
        $display("#      %s: %0d bytes in %0d cycles", name, exp_beats * 32, {hi, lo});
    endtask

    // ------------------------------------------------------------------ 模型清理 / 复位
    task automatic wait_quiet();
        int q;
        q = 0;
        while (q < 300) begin
            @(posedge clk);
            if (!rdm_write && !wrm_read && (rd_q.size() == 0) && (wr_q.size() == 0) &&
                (wr_expect.size() == 0) && !dut.busy[0] && !dut.busy[1] &&
                (u_mem_a.rq_cnt == 0) && (u_mem_b.rq_cnt == 0) &&
                (dut.u_ddr.wcmd_cnt == 0) && (dut.u_ddr.rq_cnt == 0))
                q++;
            else
                q = 0;
        end
    endtask

    task automatic clear_models();
        rd_q.delete();
        wr_q.delete();
        wr_expect.delete();
        wr_beats_left.delete();
        wr_ids.delete();
        man_exp.delete();
        man_got = 0;
        man_bad = 0;
        exp_wr_words = 0;
        manual_rd = 1'b0;
        manual_wr = 1'b0;
        u_mem_a.clear_mem();
        u_mem_b.clear_mem();
    endtask

    task automatic do_reset();
        rst = 1'b1;
        repeat (RST_CYCLES) @(posedge clk);
        rst = 1'b0;
        repeat (RST_CYCLES) @(posedge clk);
    endtask

    // ------------------------------------------------------------------ 数据检查助手
    function automatic logic [511:0] mem_get(input int path, input logic [24:0] a);
        return (path == 0) ? u_mem_a.mem_word(a) : u_mem_b.mem_word(a);
    endfunction

    task automatic check_words(input int path, input int chunk, input logic [24:0] base,
                               input int nwords, input string name);
        int m;
        logic [511:0] e, g;
        m = 0;
        for (int i = 0; i < nwords; i++) begin
            e = host_word(chunk, longint'(64) * longint'(i));
            g = mem_get(path, base + 25'(i));
            if (e !== g) begin
                if (m < 5)
                    $display("#   %s: word %0d (addr 0x%0h) exp %h got %h",
                             name, i, base + 25'(i), e, g);
                m++;
            end
        end
        check(m == 0, $sformatf("%s: %0d / %0d words differ", name, m, nwords));
    endtask

    task automatic check_untouched(input int path, input logic [24:0] base,
                                   input int nwords, input string name);
        int oor, nw;
        if (path == 0) u_mem_a.check_range(base, base + 25'(nwords - 1), oor, nw);
        else           u_mem_b.check_range(base, base + 25'(nwords - 1), oor, nw);
        check(oor == 0 && nw == nwords,
              $sformatf("%s: written words %0d (expected %0d), outside range %0d",
                        name, nw, nwords, oor));
    endtask

    task automatic check_host_copy(input int c_src, input int c_dst,
                                   input longint unsigned bytes, input string name);
        int m;
        m = 0;
        for (longint unsigned o = 0; o < bytes; o += 4)
            if (hrd(haddr(c_src, o)) !== hrd(haddr(c_dst, o))) m++;
        check(m == 0, $sformatf("%s: %0d / %0d dwords differ", name, m, bytes / 4));
    endtask

    // ================================================================== 1
    task automatic test_contract();
        logic [31:0] v, v2;
        logic [63:0] tv;
        int oor, nw;
        begin_test("contract");
        rd32(12'h000, v); check(v == 32'h5352_5501, $sformatf("SHELL_ID 0x%08h", v));
        rd32(12'h004, v); check(v == 32'h0000_0015, $sformatf("CAPS 0x%08h", v));
        rd32(12'h008, v); check(v == 32'h0, "CAPS2 0");
        rd32(12'h00C, v); check(v == 32'h0, "PORT_INDEX 0");
        rd32(12'h040, v); check(v == 32'h5043_4945, "ID");
        rd32(12'h050, v); check(v == TEMP_WORD, $sformatf("TEMP 0x%08h", v));
        rd32(12'h060, v); check(v == 32'h5352_0001, $sformatf("VERSION 0x%08h", v));
        rd32(12'h064, v); check(v == 32'd250_000_000, $sformatf("CLK_HZ %0d", v));
        rd32(12'h068, v); check(v == 32'd0, "RAM_BYTES 0");
        rd32(12'h06C, v); check(v == 32'd22, "CHUNK_SHIFT 22");
        rd32(12'h070, v); check(v == 32'd64, "CHUNK_COUNT 64");
        rd32(12'h074, v);
        tv = {32'd0, v};
        rd32(12'h078, v2);
        check({v2, v} >= tv && v2 == 32'd0, "TIME_LO / TIME_HI readable");
        rd32(12'h084, v); check(v == 32'd0, "STATUS idle");
        rd32(12'h088, v); check(v == 32'd0, "PAT_SEED reset 0");
        rd32(12'h08C, v); check(v == 32'd1, "PAT_BASE_HI 1");
        rd32(12'h308, v); check(v == 32'd0, "CORE_CTRL reset 0");
        check(core_ctrl == 32'd0, "CORE_CTRL output reset 0");
        rd32(12'h300, v); check(v == DDR_STATUS, $sformatf("DDR_STATUS 0x%08h", v));
        rd32(12'h304, v); check(v == CORE_STATUS, $sformatf("CORE_STATUS 0x%08h", v));
        rd32(12'h310, v); check(v == 32'd0, "DMA_WR_WORDS 0");
        rd32(12'h314, v); check(v == 32'd0, "DMA_RD_WORDS 0");
        rd32(12'h318, v); check(v == 32'd0, "DMA_ERR 0");

        wr32(12'h010, 32'hCAFE_F00D);
        rd32(12'h010, v); check(v == 32'hCAFE_F00D, "SCRATCH read back");
        rd32(12'h030, v); rd32(12'h030, v2);
        check(v != v2, "COUNTER changing");

        wr32(12'h308, 32'hA5A5_5A5A);
        rd32(12'h308, v); check(v == 32'hA5A5_5A5A, "CORE_CTRL read back");
        check(core_ctrl == 32'hA5A5_5A5A, "CORE_CTRL output pin");

        // 未列出的地址：读 0、写忽略。
        rd32(12'h0F0, v); check(v == 32'd0, "unmapped 0x0F0 reads 0");
        wr32(12'h0F0, 32'hFFFF_FFFF);
        rd32(12'h0F0, v); check(v == 32'd0, "unmapped 0x0F0 write ignored");
        rd32(12'h320, v); check(v == 32'd0, "unmapped 0x320 reads 0");

        // 块表：低 32 位、高 32 位写入后提交；两个引擎都收到。
        wr32(12'h800 + 12'(8 * 5),     chunk_addr[5][31:0]);
        wr32(12'h800 + 12'(8 * 5) + 4, chunk_addr[5][63:32]);
        repeat (4) @(posedge clk);
        check(dut.u_h2d.tbl[5] === chunk_addr[5], "chunk table H2D entry 5 committed");
        check(dut.u_d2h.tbl[5] === chunk_addr[5], "chunk table D2H entry 5 committed");
        rd32(12'h800 + 12'(8 * 5), v); check(v == 32'd0, "chunk table reads 0 (WO)");

        // 块表的读出规则在 read_mover / setup_dir 的实际传输里用到，这里再确认
        // 高 32 位写入之前低 32 位不会提交（表里还是 init_chunk_table 写的旧值）。
        wr32(12'h800 + 12'(8 * 6), 32'h1122_3344);
        repeat (4) @(posedge clk);
        check(dut.u_h2d.tbl[6] === chunk_addr[6],
              "chunk table low write alone does not commit");
        wr32(12'h800 + 12'(8 * 6) + 4, 32'h5566_7788);
        repeat (4) @(posedge clk);
        check(dut.u_h2d.tbl[6] === {32'h5566_7788, 32'h1122_3344},
              "chunk table high write commits");

        // PAT_SEED 读写（后面的测试会重设）。
        wr32(12'h088, 32'h0BAD_F00D);
        rd32(12'h088, v); check(v == 32'h0BAD_F00D, "PAT_SEED read back");

        // 状态记录地址 0 和 STATUS 的复位值已在 reset 后检查过；这里看块表
        // 检查函数本身（清空后范围检查为 0 个字）。
        u_mem_a.check_range(25'd0, 25'd1, oor, nw);
        check(oor == 0 && nw == 0, "H model empty");
    endtask

    // ================================================================== 2
    task automatic test_h2d_a();
        int chunk = 1;
        logic [63:0] fpga = 64'h0000_0000_0002_0000;   // A 路，64 字节对齐
        localparam int LEN = 65536;
        logic [24:0] base;
        logic [31:0] v;
        begin_test("h2d_ddr_a");
        base = fpga[30:6];
        fill_host(chunk, LEN, fpga, 32'h1234_5678);
        setup_dir(H2D, fpga, LEN, chunk, 12, 1, 3, 101, STAT_A);
        wr32(12'h080, 32'h1);
        run_dir(H2D, "H2D DDR A", 16, 2048, STAT_A, 101);
        check_words(0, chunk, base, LEN / 64, "H2D DDR A");
        check_untouched(0, base, LEN / 64, "H2D DDR A");
        rd32(12'h310, v);
        check(v == 32'(exp_wr_words),
              $sformatf("DMA_WR_WORDS %0d (expected %0d DDR write commands)", v, exp_wr_words));
        rd32(12'h314, v);
        check(v == 32'd0, "DMA_RD_WORDS still 0");
    endtask

    // ================================================================== 3
    task automatic test_ddr_loop();
        int c_src = 2, c_dst = 3;
        logic [63:0] fpga = 64'h0000_0000_8004_0000;   // B 路
        localparam int LEN = 65536;
        logic [24:0] base;
        begin_test("ddr_loopback_b");
        base = fpga[30:6];
        fill_host(c_src, LEN, fpga, 32'h2468_ACE0);
        setup_dir(H2D, fpga, LEN, c_src, 12, 1, 8, 111, STAT_A);
        wr32(12'h080, 32'h1);
        run_dir(H2D, "H2D DDR B", 16, 2048, STAT_A, 111);
        check_words(1, c_src, base, LEN / 64, "H2D DDR B");
        setup_dir(D2H, fpga, LEN, c_dst, 12, 1, 8, 211, STAT_B);
        wr32(12'h080, 32'h2);
        run_dir(D2H, "D2H DDR B", 16, 2048, STAT_B, 211);
        check_host_copy(c_src, c_dst, LEN, "DDR B loopback");
    endtask

    // ================================================================== 4
    task automatic test_chunk_wrap();
        int chunk0 = 63;
        logic [63:0] fpga = 64'h0000_0000_0006_0000;   // A 路
        localparam longint unsigned LEN = 64'h41_0000; // 4 MB + 64 KB
        logic [24:0] base;
        logic [31:0] v;
        begin_test("chunk_wrap");
        base = fpga[30:6];
        fill_host(chunk0, LEN, fpga, 32'h0F1E_2D3C);
        setup_dir(H2D, fpga, LEN, chunk0, 19, 1, 8, 121, STAT_A);
        wr32(12'h080, 32'h1);
        run_dir(H2D, "H2D 4MB+64KB wrap", 9, LEN / 32, STAT_A, 121);
        check_words(0, chunk0, base, int'(LEN / 64), "H2D 4MB+64KB wrap");
        check_untouched(0, base, int'(LEN / 64), "H2D 4MB+64KB wrap");
        rd32(12'h310, v);
        check(v == 32'(exp_wr_words),
              $sformatf("DMA_WR_WORDS %0d (expected %0d)", v, exp_wr_words));
    endtask

    // ================================================================== 5
    task automatic test_unaligned();
        int chunk = 4;
        logic [63:0] word_base = 64'h0000_0000_000A_0000;   // A 路，64 字节对齐
        logic [63:0] fpga;
        localparam int LEN = 96;                            // 32 的奇数倍
        logic [24:0] word;
        logic [255:0] b0, b1, b2;
        logic [511:0] old0, old1, exp0, exp1, got0, got1;
        logic [31:0] v;
        int oor, nw;
        begin_test("unaligned");
        fpga = word_base + 64'd32;                          // 高半起
        word = fpga[30:6];
        fill_host(chunk, LEN, 64'h1_0000_0000, 32'h1357_9BDF);
        b0 = host_beat(chunk, 0);
        b1 = host_beat(chunk, 32);
        b2 = host_beat(chunk, 64);
        old0 = {256'hA5A5_5A5A_A5A5_5A5A_A5A5_5A5A_A5A5_5A5A,
                256'h1234_5678_9ABC_DEF0_1234_5678_9ABC_DEF0};
        old1 = {256'hDEAD_BEEF_0123_4567_DEAD_BEEF_0123_4567,
                256'hFEDC_BA98_7654_3210_FEDC_BA98_7654_3210};
        u_mem_a.poke(word, old0);
        u_mem_a.poke(word + 25'd1, old1);
        setup_dir(H2D, fpga, LEN, chunk, 8, 1, 1, 131, STAT_A);
        wr32(12'h080, 32'h1);
        run_dir(H2D, "H2D unaligned", 1, 3, STAT_A, 131);
        exp0 = old0;
        exp0[511:256] = b0;                  // 只改高半
        exp1 = {b2, b1};                     // 整个字
        got0 = u_mem_a.mem_word(word);
        got1 = u_mem_a.mem_word(word + 25'd1);
        check(got0 === exp0, $sformatf("first half word: exp %h got %h", exp0, got0));
        check(got1 === exp1, $sformatf("full word: exp %h got %h", exp1, got1));
        u_mem_a.check_range(word, word + 25'd1, oor, nw);
        check(oor == 0 && nw == 2, "only the two touched words were written");
        rd32(12'h310, v);
        check(v == 32'(exp_wr_words),
              $sformatf("DMA_WR_WORDS %0d (expected %0d half/full writes)", v, exp_wr_words));
    endtask

    // ================================================================== 6
    task automatic test_pattern();
        int chunk = 5;
        logic [63:0] fpga = PAT + 64'h2000;
        logic [63:0] fpga2 = PAT + 64'h40;
        localparam int LEN = 65536;
        logic [31:0] v, v2;
        longint unsigned corrupt;
        logic [511:0] e;
        int m;
        begin_test("pattern");
        wr32(12'h088, 32'h1234_5678);
        fill_host(chunk, LEN, fpga, 32'h1234_5678);
        setup_dir(H2D, fpga, LEN, chunk, 12, 1, 3, 141, STAT_A);
        wr32(12'h080, 32'h1);
        run_dir(H2D, "H2D pattern", 16, 2048, STAT_A, 141);
        rd32(12'h200, v); check(v == 0, $sformatf("checker: %0d errors", v));
        rd32(12'h214, v); check(v == 2048, $sformatf("checker: %0d beats", v));

        corrupt = haddr(chunk, 64'h1234) >> 2;
        hmem[corrupt] = hmem[corrupt] ^ 32'h0000_0100;
        setup_dir(H2D, fpga, LEN, chunk, 12, 1, 64, 142, STAT_A);
        wr32(12'h080, 32'h1);                       // 启动同时清校验器
        run_dir(H2D, "H2D pattern corrupt", 16, 2048, STAT_A, 142);
        rd32(12'h200, v);
        check(v == 1, $sformatf("checker: %0d error (expected 1)", v));
        rd32(12'h204, v); rd32(12'h208, v2);
        check({v2, v} == fpga + 64'h1234,
              $sformatf("checker: first error address 0x%08h", {v2, v}));
        rd32(12'h20C, v); rd32(12'h210, v2);
        check((v ^ v2) == 32'h0000_0100,
              $sformatf("checker: expected 0x%08h got 0x%08h", v, v2));
        hmem[corrupt] = hmem[corrupt] ^ 32'h0000_0100;

        setup_dir(D2H, fpga2, LEN, 6, 19, 1, 64, 241, STAT_B);
        wr32(12'h080, 32'h2);
        run_dir(D2H, "D2H pattern", 1, 2048, STAT_B, 241);
        m = 0;
        for (int i = 0; i < LEN / 64; i++) begin
            e = host_pattern_word(fpga2 + 64'(64 * i), 32'h1234_5678);
            if (host_word(6, longint'(64) * longint'(i)) !== e) m++;
        end
        check(m == 0, $sformatf("D2H pattern: %0d / %0d words differ", m, LEN / 64));
    endtask

    // ================================================================== 7
    task automatic test_alt_read();
        int c_src = 7, c_dst_pat = 8, c_dst_ddr = 9;
        logic [63:0] b_base = 64'h0000_0000_8010_0000;   // B 路
        localparam int LEN = 4096;
        logic [31:0] v;
        begin_test("alt_read");
        wr32(12'h088, 32'h1234_5678);
        // 先把 B 路一段写成已知数据（H2D），再分别做图案 D2H 和 DDR D2H。
        fill_host(c_src, LEN, b_base, 32'hCAFE_1001);
        setup_dir(H2D, b_base, LEN, c_src, 12, 1, 8, 151, STAT_A);
        wr32(12'h080, 32'h1);
        run_dir(H2D, "alt: preload B", 1, 128, STAT_A, 151);

        setup_dir(D2H, PAT + 64'h1000, LEN, c_dst_pat, 12, 1, 64, 251, STAT_B);
        wr32(12'h080, 32'h2);
        run_dir(D2H, "alt: D2H pattern", 1, 128, STAT_B, 251);

        setup_dir(D2H, b_base, LEN, c_dst_ddr, 12, 1, 64, 252, STAT_C);
        wr32(12'h080, 32'h2);
        run_dir(D2H, "alt: D2H DDR", 1, 128, STAT_C, 252);

        check_host_copy(c_src, c_dst_ddr, LEN, "alt: DDR D2H data");
        // 图案 D2H 的数据与 pat_beat 比。
        begin
            int m;
            logic [511:0] e;
            m = 0;
            for (int i = 0; i < LEN / 64; i++) begin
                e = host_pattern_word(PAT + 64'h1000 + 64'(64 * i), 32'h1234_5678);
                if (host_word(c_dst_pat, longint'(64) * longint'(i)) !== e) m++;
            end
            check(m == 0, $sformatf("alt: D2H pattern data %0d words differ", m));
        end

        // 直接发 wrm 读突发，图案 / DDR 交替，命令紧接（后一条被 waitrequest
        // 压到前一条的数据全部返回）。这里验证外壳读通路的来源合并顺序。
        if (wr_q.size() != 0) fail("alt: D2H descriptor queue not empty before manual reads");
        manual_rd = 1'b1;
        man_got = 0;
        man_bad = 0;
        man_exp.delete();
        manual_rd_burst(PAT + 64'h800, 4, 1'b1, 32'h1234_5678);
        manual_rd_burst(b_base, 4, 1'b0, 32'h0);
        manual_rd_burst(PAT + 64'h900, 4, 1'b1, 32'h1234_5678);
        manual_rd_burst(b_base + 64'h200, 4, 1'b0, 32'h0);
        while (man_got < 16) @(posedge clk);
        repeat (20) @(posedge clk);
        manual_rd = 1'b0;
        check(man_bad == 0, $sformatf("alternating pattern/DDR read bursts: %0d bad beats", man_bad));
        check(man_got == 16, $sformatf("alternating read beats %0d (expected 16)", man_got));
        rd32(12'h318, v); check(v == 0, "DMA_ERR still 0 after pattern-only reads");
    endtask

    // 手动读突发：先把期望值压进 man_exp，再按硬核读口发一条命令。
    task automatic manual_rd_burst(input logic [63:0] a, input int n, input bit is_pat,
                                   input logic [31:0] sd);
        logic [511:0] w;
        logic [63:0] ba;
        for (int i = 0; i < n; i++) begin
            ba = a + 64'(32 * i);
            if (is_pat) begin
                man_exp.push_back(pat_beat(ba, sd));
            end else begin
                if (ba[31]) w = u_mem_b.mem_word(ba[30:6]);
                else        w = u_mem_a.mem_word(ba[30:6]);
                man_exp.push_back(ba[5] ? w[511:256] : w[255:0]);
            end
        end
        wrm_read       <= 1'b1;
        wrm_address    <= a;
        wrm_burstcount <= 5'(n);
        @(posedge clk);
        while (wrm_waitrequest) @(posedge clk);
        wrm_read <= 1'b0;
    endtask

    // ================================================================== 8
    task automatic test_simult();
        int c_h2d = 10, c_d2h = 11, c_pre = 12;
        logic [63:0] a_base = 64'h0000_0000_0018_0000;   // A 路
        logic [63:0] b_base = 64'h0000_0000_8020_0000;   // B 路
        localparam int LEN = 65536;
        logic [24:0] aw;
        begin_test("simultaneous");
        aw = a_base[30:6];
        // B 路先放一份已知数据（D2H 读它）。
        fill_host(c_pre, LEN, b_base, 32'h0BAD_CAFE);
        setup_dir(H2D, b_base, LEN, c_pre, 14, 1, 8, 161, STAT_A);
        wr32(12'h080, 32'h1);
        run_dir(H2D, "sim: preload B", 4, 2048, STAT_A, 161);

        fill_host(c_h2d, LEN, a_base, 32'hFEED_0001);
        setup_dir(H2D, a_base, LEN, c_h2d, 14, 1, 8, 301, STAT_C);
        setup_dir(D2H, b_base, LEN, c_d2h, 14, 1, 8, 302, STAT_D);
        wr32(12'h080, 32'h3);                       // 一次写同时启动
        run_dir(H2D, "sim: H2D A", 4, 2048, STAT_C, 301);
        run_dir(D2H, "sim: D2H B", 4, 2048, STAT_D, 302);
        check_words(0, c_h2d, aw, LEN / 64, "sim: A data");
        check_untouched(0, aw, LEN / 64, "sim: A data");
        check_host_copy(c_pre, c_d2h, LEN, "sim: D2H data");
    endtask

    // ================================================================== 9
    task automatic test_status();
        int chunk = 13;
        logic [63:0] a_base = 64'h0000_0000_0028_0000;
        localparam int LEN = 16384;
        logic [31:0] v, v2, w, w2;
        int txs_before;
        begin_test("status_record");
        fill_host(chunk, LEN, a_base, 32'h5EED_1234);
        setup_dir(H2D, a_base, LEN, chunk, 13, 1, 4, 401, STAT_E);
        wr32(12'h080, 32'h1);
        run_dir(H2D, "status: H2D with record", 2, 512, STAT_E, 401);
        rd32(H2D + 12'h78, v);
        rd32(H2D + 12'h7C, v2);
        check(hrd(STAT_E) == 32'd401, "status: DW0 = SEQ");
        check(hrd(STAT_E + 4) == v && hrd(STAT_E + 8) == v2,
              "status: DW1/DW2 = CYCLES");
        check(hrd(STAT_E + 12) == {16'd0, 16'd2}, "status: DW3 descriptors done = 2");
        rd32(H2D + 12'h40, w); rd32(H2D + 12'h44, w2);
        check(w == 2 && w2 == 2, "status: issued = done = 2");

        // 没有状态记录：STAT = 0，轮询 STATE；TXS 不应被写，主机地址 0 不变。
        hmem[0] = 32'h5A5A_DEAD;
        txs_before = txs_count;
        wr32(12'h088, 32'h1234_5678);
        setup_dir(D2H, PAT + 64'h3000, 4096, 14, 12, 1, 64, 402, 64'h0);
        wr32(12'h080, 32'h2);
        v = 0;
        for (int i = 0; i < 4000 && !v[1]; i++) rd32(D2H + 12'h4C, v);
        check(v[1] == 1'b1 && !v[0] && !v[2], "no status record: D2H done");
        check(txs_count == txs_before, "no status record: TXS untouched");
        check(hmem[0] == 32'h5A5A_DEAD, "no status record: host address 0 unchanged");
        rd32(D2H + 12'h70, v);
        check(v == 128, $sformatf("no status record: %0d beats", v));
    endtask

    // ================================================================== 10
    task automatic test_abort();
        int chunk = 15;
        logic [63:0] a_old = 64'h0000_0000_0040_0000;   // A 路，被中止的传输
        logic [63:0] a_new = 64'h0000_0000_00C0_0000;   // A 路，新传输
        localparam int LEN_OLD = 32'h20_0000;            // 2 MB，4 个 512 KB 描述符
        localparam int LEN_NEW = 16384;
        logic [31:0] v, v2, issued, done;
        logic [24:0] base_new;
        int tries;
        begin_test("abort");
        base_new = a_new[30:6];
        setup_dir(H2D, a_old, LEN_OLD, chunk, 19, 1, 8, 501, 64'h0);
        wr32(12'h080, 32'h1);
        // 等到至少一个描述符发出、传输还在跑。
        issued = 0; done = 0;
        for (int i = 0; i < 4000; i++) begin
            rd32(H2D + 12'h40, issued);
            rd32(H2D + 12'h44, done);
            rd32(H2D + 12'h4C, v);
            if (issued >= 1 && v[0]) break;
        end
        check(issued >= 1 && v[0], $sformatf("abort: transfer running (issued %0d)", issued));
        wr32(12'h080, 32'h10);                       // CTRL[4]
        rd32(H2D + 12'h4C, v);
        check(v[2] && !v[0] && !v[1], $sformatf("abort: STATE aborted (0x%0h)", v));
        rd32(12'h084, v);
        check(v[4] && !v[0], $sformatf("abort: STATUS aborted (0x%0h)", v));

        // 等被中止传输已经发出的描述符全部回状态（含数据），再启动新的传输。
        tries = 0;
        done = 0;
        while (tries < 20000) begin
            rd32(H2D + 12'h40, issued);
            rd32(H2D + 12'h44, done);
            if (done == issued) break;
            repeat (100) @(posedge clk);
            tries++;
        end
        check(done == issued, $sformatf("abort: drain %0d/%0d descriptors", done, issued));
        wait_quiet();

        // 被中止的传输已经落进旧区域；新传输的范围检查从干净的 A 模型开始。
        u_mem_a.clear_mem();
        fill_host(chunk, LEN_NEW, a_new, 32'h0A0B_0C0D);
        setup_dir(H2D, a_new, LEN_NEW, chunk, 13, 1, 4, 502, STAT_E);
        wr32(12'h080, 32'h1);
        run_dir(H2D, "abort: new transfer", 2, 512, STAT_E, 502);
        check_words(0, chunk, base_new, LEN_NEW / 64, "abort: new transfer data");
        check_untouched(0, base_new, LEN_NEW / 64, "abort: new transfer data");
        rd32(H2D + 12'h4C, v);
        check(v[1] && !v[0] && !v[2], "abort: new transfer done, not aborted");

        // DMA_ERR：跨 addr[31] 的 2 拍写突发，之后读一次、再读一次都应为 1。
        manual_wr = 1'b1;
        manual_write_cross();
        manual_wr = 1'b0;
        rd32(12'h318, v);
        check(v[0] == 1'b1, "DMA_ERR set after a cross-path burst");
        repeat (200) @(posedge clk);
        rd32(12'h318, v);
        check(v[0] == 1'b1, "DMA_ERR stays set (sticky)");
        // 再做一次正常 DDR 写（H2D），标志仍应保持。
        setup_dir(H2D, a_new, 4096, chunk, 12, 1, 4, 503, 64'h0);
        wr32(12'h080, 32'h1);
        v = 0;
        for (int i = 0; i < 4000 && !v[1]; i++) rd32(H2D + 12'h4C, v);
        rd32(12'h318, v);
        check(v[0] == 1'b1, "DMA_ERR stays set after later traffic");
    endtask

    task automatic manual_write_cross();
        logic [255:0] data;
        data = {8{32'hC0DE_1234}};
        @(posedge clk);
        rdm_write      <= 1'b1;
        rdm_address    <= 64'h0000_0000_7FFF_FFE0;
        rdm_writedata  <= data;
        rdm_byteenable <= 32'hFFFF_FFFF;
        rdm_burstcount <= 5'd2;
        @(posedge clk);
        while (rdm_waitrequest) @(posedge clk);
        @(posedge clk);
        while (rdm_waitrequest) @(posedge clk);
        rdm_write <= 1'b0;
        @(posedge clk);
    endtask

    // ------------------------------------------------------------------ 测试调度
    task automatic run_test(input int n);
        wait_quiet();
        do_reset();
        clear_models();
        init_chunk_table();
        test_errors = errors;
        test_start_cycle = total_cycle;
        case (n)
        1:  test_contract();
        2:  test_h2d_a();
        3:  test_ddr_loop();
        4:  test_chunk_wrap();
        5:  test_unaligned();
        6:  test_pattern();
        7:  test_alt_read();
        8:  test_simult();
        9:  test_status();
        10: test_abort();
        default: fail($sformatf("unknown test number %0d", n));
        endcase
        end_test();
    endtask

    initial begin : main
        int n;
        seed_arg = 1;
        bp_arg   = 50;
        void'($value$plusargs("seed=%d", seed_arg));
        void'($value$plusargs("bp=%d", bp_arg));
        rng_tx = 32'(seed_arg) * 32'd747796405 + 32'h3141_5926;
        if (rng_tx == 32'd0) rng_tx = 32'd1;
        init_chunk_addr();

        wait (rst == 1'b0);
        repeat (10) @(posedge clk);

        if (TEST_ONLY == 0) begin
            for (n = 1; n <= 10; n++) run_test(n);
        end else begin
            run_test(TEST_ONLY);
        end

        if (errors == 0) begin
            $display("# ==== PASSED");
            $display("TB_DONE tests=%0d seed=%0d bp=%0d cycles=%0d total_cycles=%0d",
                     (TEST_ONLY == 0) ? 10 : 1, seed_arg, bp_arg, cycle, total_cycle);
            $finish;
        end else begin
            $display("# ==== FAILED (%0d errors)", errors);
            $fatal(1);
        end
    end

endmodule

// --------------------------------------------------------------------------
// 每个测试一个顶层（tools/rtl/cases_shell_port.py 按名字登记）。
// --------------------------------------------------------------------------
module tb_shell_port_all ();      tb_shell_port #(.TEST_ONLY(0))  u (); endmodule
module tb_shell_port_contract (); tb_shell_port #(.TEST_ONLY(1))  u (); endmodule
module tb_shell_port_h2d_a ();    tb_shell_port #(.TEST_ONLY(2))  u (); endmodule
module tb_shell_port_ddr_loop (); tb_shell_port #(.TEST_ONLY(3))  u (); endmodule
module tb_shell_port_chunk_wrap (); tb_shell_port #(.TEST_ONLY(4)) u (); endmodule
module tb_shell_port_unaligned (); tb_shell_port #(.TEST_ONLY(5)) u (); endmodule
module tb_shell_port_pattern ();  tb_shell_port #(.TEST_ONLY(6))  u (); endmodule
module tb_shell_port_alt_read (); tb_shell_port #(.TEST_ONLY(7))  u (); endmodule
module tb_shell_port_simult ();   tb_shell_port #(.TEST_ONLY(8))  u (); endmodule
module tb_shell_port_status ();   tb_shell_port #(.TEST_ONLY(9))  u (); endmodule
module tb_shell_port_abort ();    tb_shell_port #(.TEST_ONLY(10)) u (); endmodule

`default_nettype wire
