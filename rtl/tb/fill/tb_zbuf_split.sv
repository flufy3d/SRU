`default_nettype none
// z-buffer 拆分单元 sru_zbuf_split 的测试平台。
//
// 一个文件四个顶层：tb_zbuf_split_small（NPIX = 64、AW = 6，带 start_dump 的
// 完整流出）、tb_zbuf_split_frame（NPIX = 480000、AW = 19，整帧）、
// tb_zbuf_split_rd（NPIX = 64、AW = 6，一次一个请求走流式读口，不 start_dump）、
// tb_zbuf_stream（NPIX = 64、AW = 6，多个请求在途的流式读口，按 seq 流的地址序列读）。
// 公共的流出流程写在 tb_zbuf_split_core #(NPIX, AW) 里；用例在
// tools/rtl/cases_zbuf_split.py 里按顶层模块名登记。
//
// 流程（small / frame）：复位 → 清空 → 垃圾写 NPIX 条（地址 0..NPIX-1、深度 0、
// 载荷 = 顶上 16 位 0（深度的截短副本）+ 低 48 位全 1；验证清空真的清了、也把
// DDR 里每个通道写一遍）→ 再清空 → 放行 in 流（vec_source，随机空拍）→ in 送完
// 且 busy 落下 → start_dump → out 流（vec_sink，随机反压）共 NPIX 条。
// 输入记录：addr(32) depth(28) payload(64)；输出记录：addr(32) filled(1)
// depth(28) payload(64)。格式见 tools/rtl/vec.py，*_vec.svh 由仿真入口生成。
//
// DDR 模型见 tb_zbuf_split_ddr.sv：命令随机反压（+bp=）、读数据随机 1–8 拍后
// 按顺序返回、没写过的字节是地址哈希。统计 wr_cmds / rd_cmds / tie_reads /
// cycles（第一个片段握手到 busy 落下），打印
//   TB_STAT wr_cmds=<n> rd_cmds=<n> tie_reads=<n> cycles=<n>
// tie_reads 是片段阶段（phase = 0）发出的读命令数，即并列回读次数。
//
// acc_* 事件检查（与旧用例同类，但不断言跨像素的事件顺序：并列时顺序可能变）：
//   1. 每个像素的 acc 事件数在 filled = 1 时 > 0、在 filled = 0 时 = 0；
//   2. 每个像素 acc_first 的个数在 filled = 1 时恰为 1、在 filled = 0 时 = 0；
//   3. 每个像素最后一条 acc 事件的深度 = 读出的深度。
//
// 看门狗 40,000,000 拍（整帧的垃圾写 + 两次清空 + 片段流 + 读出足够）。
`include "in_vec.svh"
`include "out_vec.svh"

module tb_zbuf_split_core #(
    parameter int NPIX = 64,
    parameter int AW   = 6
) ();

    // 统计流的记录格式（只有这个顶层用，放在模块里，别的顶层不需要这个头文件）。
    `include "stat_vec.svh"

    localparam int DW       = 28;
    localparam int PW       = 64;
    localparam int UW       = 1;
    localparam int KW       = 8;
    localparam int KMSB     = 47;
    localparam int DAW      = 26;
    localparam int NWORDS   = (NPIX + 7) / 8;
    localparam int MEM_WORDS = NWORDS + 1024;
    localparam logic [DAW-1:0] CFG_BASE = 26'd100;

    localparam int HALF_NS    = 5;            // 时钟周期 10 ns
    localparam int RST_CYCLES = 8;
    localparam longint unsigned TIMEOUT = 64'd40_000_000;

    logic              clk;
    logic              rst;
    longint unsigned   cycle;

    initial begin
        clk = 1'b0;
        forever #(HALF_NS) clk = ~clk;
    end

    initial begin
        rst = 1'b1;
        repeat (RST_CYCLES) @(negedge clk);
        rst = 1'b0;
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            cycle <= 64'd0;
        end else begin
            cycle <= cycle + 64'd1;
            if (cycle >= TIMEOUT) begin
                $display("TB_TIMEOUT cycle=%0d", cycle);
                $fatal(1);
            end
        end
    end

    // ---- 片段流 ----
    logic              drive_src;
    logic              run;
    logic              garbage_valid;
    logic [AW-1:0]     garbage_addr;

    logic              s_valid;
    logic              s_ready;
    logic [AW-1:0]     s_addr;
    logic [DW-1:0]     s_depth;
    logic [PW-1:0]     s_payload;

    logic              src_valid;
    logic              src_ready;
    logic [IN_RW-1:0]  src_data;
    logic              src_done;

    logic [IN_ADDR_W-1:0]    src_addr_f;
    logic [IN_DEPTH_W-1:0]   src_depth_f;
    logic [IN_PAYLOAD_W-1:0] src_pay_f;

    assign src_addr_f  = src_data[IN_ADDR_LSB +: IN_ADDR_W];
    assign src_depth_f = src_data[IN_DEPTH_LSB +: IN_DEPTH_W];
    assign src_pay_f   = src_data[IN_PAYLOAD_LSB +: IN_PAYLOAD_W];

    assign s_valid   = drive_src ? (src_valid && run) : garbage_valid;
    assign src_ready = drive_src && run && s_ready;
    assign s_addr    = drive_src ? AW'(src_addr_f) : garbage_addr;
    assign s_depth   = drive_src ? DW'(src_depth_f) : '0;
    // 垃圾写：顶 16 位 = clip(0 >> 4) = 0，低 48 位全 1。
    assign s_payload = drive_src ? PW'(src_pay_f) : PW'(48'hFFFF_FFFF_FFFF);

    vec_source #(.RB(IN_RB), .ARG("in"), .SALT(0)) src (
        .clk   (clk),
        .rst   (rst),
        .valid (src_valid),
        .ready (src_ready),
        .data  (src_data),
        .done  (src_done)
    );

    // ---- 读出流 ----
    logic              m_valid;
    logic              m_ready;
    logic [AW-1:0]     m_addr;
    logic              m_filled;
    logic [DW-1:0]     m_depth;
    logic [PW-1:0]     m_payload;
    logic              m_last;

    logic              snk_valid;
    logic              snk_ready;
    logic [OUT_RW-1:0] snk_data;

    // ---- 统计流（一条）：写命令数 / 并列回读次数 / 首次写入像素数 ----
    // 输出帧本身对片段顺序不敏感（z-buffer 是取最小），重放队列少放一项、顺序颠倒
    // 这类错误只能从这三个计数上看出来，所以单独做一条期望流。
    logic              stat_valid;
    logic              stat_ready;
    logic [STAT_RW-1:0] stat_data;
    logic              stat_done;
    longint unsigned   stat_count;
    int                wr_base;
    logic              snk_done;
    longint unsigned   sink_count;

    always_comb begin
        snk_data = '0;
        snk_data[OUT_ADDR_LSB    +: OUT_ADDR_W]    = 32'(m_addr);
        snk_data[OUT_FILLED_LSB  +: OUT_FILLED_W]  = m_filled;
        snk_data[OUT_DEPTH_LSB   +: OUT_DEPTH_W]   = m_depth;
        snk_data[OUT_PAYLOAD_LSB +: OUT_PAYLOAD_W] = m_payload;
    end

    assign snk_valid = m_valid;
    assign m_ready   = snk_ready;

    vec_sink #(.RB(STAT_RB), .ARG("stat"), .SALT(2)) stat_sink (
        .clk   (clk),
        .rst   (rst),
        .valid (stat_valid),
        .ready (stat_ready),
        .data  (stat_data),
        .done  (stat_done),
        .count (stat_count)
    );

    vec_sink #(.RB(OUT_RB), .ARG("out"), .SALT(1)) sink (
        .clk   (clk),
        .rst   (rst),
        .valid (snk_valid),
        .ready (snk_ready),
        .data  (snk_data),
        .done  (snk_done),
        .count (sink_count)
    );

    // ---- 控制与统计 ----
    logic              start_clear;
    logic              start_dump;
    logic              busy;
    logic [1:0]        phase;            // 0 = 片段，1 = 读出
    longint unsigned   tie_reads;
    longint unsigned   t_first;
    longint unsigned   t_end;
    logic              seen_first;

    logic              acc_valid;
    logic              acc_first;
    logic [DW-1:0]     acc_depth;
    logic              acc_user;

    longint unsigned   first_events;
    longint unsigned   filled_out;
    longint unsigned   out_count;
    int                in_handshakes;

    logic [DW-1:0]     last_acc_depth [0:NPIX-1];
    logic [15:0]       acc_count      [0:NPIX-1];
    logic [15:0]       first_count    [0:NPIX-1];

    // ---- DDR ----
    logic              d_valid;
    logic              d_ready;
    logic              d_write;
    logic [DAW-1:0]    d_addr;
    logic [511:0]      d_wdata;
    logic [63:0]       d_be;
    logic              d_rvalid;
    logic [511:0]      d_rdata;
    logic [31:0]       wr_cmds;
    logic [31:0]       rd_cmds;

    tb_zbuf_split_ddr #(.MEM_WORDS(MEM_WORDS), .DAW(DAW)) ddr (
        .clk       (clk),
        .rst       (rst),
        .d_valid   (d_valid),
        .d_ready   (d_ready),
        .d_write   (d_write),
        .d_addr    (d_addr),
        .d_wdata   (d_wdata),
        .d_be      (d_be),
        .d_rvalid  (d_rvalid),
        .d_rdata   (d_rdata),
        .wr_cmds   (wr_cmds),
        .rd_cmds   (rd_cmds)
    );

    sru_zbuf_split #(
        .AW(AW), .NPIX(NPIX), .DW(DW), .PW(PW), .UW(UW),
        .KW(KW), .KMSB(KMSB), .DAW(DAW), .WQ(16)
    ) dut (
        .clk         (clk),
        .rst         (rst),
        .start_clear (start_clear),
        .start_dump  (start_dump),
        .busy        (busy),
        .s_valid     (s_valid),
        .s_ready     (s_ready),
        .s_addr      (s_addr),
        .s_depth     (s_depth),
        .s_payload   (s_payload),
        .s_user      ('0),
        .acc_valid   (acc_valid),
        .acc_first   (acc_first),
        .acc_depth   (acc_depth),
        .acc_user    (acc_user),
        .m_valid     (m_valid),
        .m_ready     (m_ready),
        .m_addr      (m_addr),
        .m_filled    (m_filled),
        .m_depth     (m_depth),
        .m_payload   (m_payload),
        .m_last      (m_last),
        .sv_valid    (1'b0),
        .sv_ready    (),
        .sv_addr     ('0),
        .sm_valid    (),
        .sm_ready    (1'b0),
        .sm_filled   (),
        .sm_depth    (),
        .sm_payload  (),
        .sv_busy     (),
        .cfg_base    (CFG_BASE),
        .d_valid     (d_valid),
        .d_ready     (d_ready),
        .d_write     (d_write),
        .d_addr      (d_addr),
        .d_wdata     (d_wdata),
        .d_be        (d_be),
        .d_rvalid    (d_rvalid),
        .d_rdata     (d_rdata)
    );

    // ---------------------------------------------------------------- 统计
    always_ff @(posedge clk) begin
        if (rst) begin
            phase     <= 2'd0;
            tie_reads <= 64'd0;
        end else begin
            if (start_dump) begin
                phase <= 2'd1;
            end
            if ((phase == 2'd0) && d_valid && d_ready && !d_write) begin
                tie_reads <= tie_reads + 64'd1;
            end
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            seen_first <= 1'b0;
            t_first    <= 64'd0;
        end else if (!seen_first && drive_src && run && s_valid && s_ready) begin
            seen_first <= 1'b1;
            t_first    <= cycle;
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            in_handshakes <= 0;
        end else if (drive_src && s_valid && s_ready) begin
            in_handshakes <= in_handshakes + 1;
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            out_count <= 0;
        end else if (m_valid && m_ready) begin
            if (int'(m_addr) != int'(out_count)) begin
                $display("TB_ZBUF_SPLIT_ADDR rec=%0d addr=%0d", out_count, m_addr);
                $fatal(1);
            end
            if (m_last != (int'(m_addr) == NPIX - 1)) begin
                $display("TB_ZBUF_SPLIT_LAST rec=%0d addr=%0d last=%0b",
                         out_count, m_addr, m_last);
                $fatal(1);
            end
            out_count <= out_count + 1;
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            filled_out <= 0;
        end else if (m_valid && m_ready && m_filled) begin
            filled_out <= filled_out + 1;
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            first_events <= 0;
        end else if (start_clear) begin
            first_events <= 0;
        end else if (acc_valid && acc_first) begin
            first_events <= first_events + 1;
        end
    end

    always_ff @(posedge clk) begin
        if (rst || start_clear) begin
            for (int i = 0; i < NPIX; i++) begin
                last_acc_depth[i] <= '0;
                acc_count[i]      <= 16'd0;
                first_count[i]    <= 16'd0;
            end
        end else if (acc_valid) begin
            last_acc_depth[int'(dut.acc_addr)] <= acc_depth;
            acc_count[int'(dut.acc_addr)]      <= acc_count[int'(dut.acc_addr)] + 16'd1;
            if (acc_first) begin
                first_count[int'(dut.acc_addr)] <= first_count[int'(dut.acc_addr)] + 16'd1;
            end
        end
    end

    // 读出时逐个像素核对 acc 事件（不比较跨像素的事件顺序）。
    always_ff @(posedge clk) begin
        if (!rst && m_valid && m_ready) begin
            if (m_filled) begin
                if (acc_count[int'(m_addr)] == 16'd0) begin
                    $display("TB_ZBUF_SPLIT_ACC_MISS addr=%0d", m_addr);
                    $fatal(1);
                end
                if (first_count[int'(m_addr)] != 16'd1) begin
                    $display("TB_ZBUF_SPLIT_ACC_FIRST addr=%0d n=%0d",
                             m_addr, first_count[int'(m_addr)]);
                    $fatal(1);
                end
                if (last_acc_depth[int'(m_addr)] != m_depth) begin
                    $display("TB_ZBUF_SPLIT_ACC_DEPTH addr=%0d acc=%0d out=%0d",
                             m_addr, last_acc_depth[int'(m_addr)], m_depth);
                    $fatal(1);
                end
            end else begin
                if (acc_count[int'(m_addr)] != 16'd0) begin
                    $display("TB_ZBUF_SPLIT_ACC_EMPTY addr=%0d n=%0d",
                             m_addr, acc_count[int'(m_addr)]);
                    $fatal(1);
                end
                if (first_count[int'(m_addr)] != 16'd0) begin
                    $display("TB_ZBUF_SPLIT_FIRST_EMPTY addr=%0d n=%0d",
                             m_addr, first_count[int'(m_addr)]);
                    $fatal(1);
                end
            end
        end
    end

    task automatic wait_busy_high();
        do @(posedge clk); while (!busy);
    endtask

    task automatic wait_busy_low();
        do @(posedge clk); while (busy);
    endtask

    initial begin
        drive_src     = 1'b0;
        run           = 1'b0;
        garbage_valid = 1'b0;
        garbage_addr  = '0;
        start_clear   = 1'b0;
        start_dump    = 1'b0;
        t_end         = 64'd0;
        stat_valid    = 1'b0;
        stat_data     = '0;
        wr_base       = 0;

        wait (rst == 1'b0);
        repeat (2) @(posedge clk);

        // 0) 先清一次：存储器没有初值。
        start_clear = 1'b1;
        @(posedge clk);
        start_clear = 1'b0;
        wait_busy_high();
        wait_busy_low();

        // 1) 垃圾写：每个像素写「最小深度」，没清掉就会留在结果里；同时把 DDR
        //    的每个像素通道写过（d_be 错通道会在这里或读出里暴露）。
        garbage_valid = 1'b1;
        for (int a = 0; a < NPIX; a++) begin
            garbage_addr = AW'(a);
            do @(posedge clk); while (!s_ready);
        end
        garbage_valid = 1'b0;
        wait_busy_low();

        // 2) 清空：把垃圾全清掉。
        start_clear = 1'b1;
        @(posedge clk);
        start_clear = 1'b0;
        wait_busy_high();
        wait_busy_low();

        // 3) 片段流：直到向量读完、流水线也排空。垃圾段的写命令已经全部握手，
        //    这里记下基数，统计流只报片段流的写命令数。
        wr_base   = int'(wr_cmds);
        drive_src = 1'b1;
        run       = 1'b1;
        do @(posedge clk); while (!(src_done && !busy));
        run = 1'b0;
        do @(posedge clk); while (busy);
        t_end = cycle;

        // 4) 读出。
        start_dump = 1'b1;
        @(posedge clk);
        start_dump = 1'b0;
        wait_busy_high();
        wait_busy_low();
        wait (snk_done);

        repeat (200) @(posedge clk);
        sink.close();

        // 5) 统计流：写命令数（去掉垃圾段）/ 并列回读 / 首次写入像素数。
        stat_data = '0;
        stat_data[STAT_WRITES_LSB +: STAT_WRITES_W] = 32'(wr_cmds - wr_base);
        stat_data[STAT_TIES_LSB   +: STAT_TIES_W]   = 32'(tie_reads);
        stat_data[STAT_FIRSTS_LSB +: STAT_FIRSTS_W] = 32'(first_events);
        stat_valid = 1'b1;
        do @(posedge clk); while (!stat_ready);
        stat_valid = 1'b0;
        wait (stat_done);
        stat_sink.close();
        if (first_events != filled_out) begin
            $display("TB_ZBUF_SPLIT_FIRST first_events=%0d filled=%0d",
                     first_events, filled_out);
            $fatal(1);
        end
        $display("TB_STAT wr_cmds=%0d rd_cmds=%0d tie_reads=%0d cycles=%0d",
                 wr_cmds, rd_cmds, tie_reads, t_end - t_first);
        $display("TB_DONE records=%0d writes=%0d cycles=%0d first_events=%0d",
                 sink_count, in_handshakes, cycle, first_events);
        $finish;
    end

endmodule

// 小规模顶层：64 个像素，前递压得最狠的是同一地址的连续段和并列段。
module tb_zbuf_split_small ();
    tb_zbuf_split_core #(.NPIX(64), .AW(6)) u_core ();
endmodule

// 整帧顶层：800x600 的全部像素。
module tb_zbuf_split_frame ();
    tb_zbuf_split_core #(.NPIX(480000), .AW(19)) u_core ();
endmodule

// ---------------------------------------------------------------------------
// 随机读口顶层：写入流程与 small 相同，收完后用握手随机读口把 0..63 按打乱的
// 顺序全部读一遍（连续的地址之间随机插 0..2 个空拍）。输出流的比较按 addr 排序。
module tb_zbuf_split_rd ();

    // 统计流的记录格式（与 tb_zbuf_split_core 相同）。
    `include "stat_vec.svh"

    localparam int NPIX = 64;
    localparam int AW   = 6;
    localparam int DW   = 28;
    localparam int PW   = 64;
    localparam int UW   = 1;
    localparam int KW   = 8;
    localparam int KMSB = 47;
    localparam int DAW  = 26;
    localparam int NWORDS = (NPIX + 7) / 8;
    localparam int MEM_WORDS = NWORDS + 1024;
    localparam logic [DAW-1:0] CFG_BASE = 26'd100;

    localparam int HALF_NS    = 5;
    localparam int RST_CYCLES = 8;
    localparam longint unsigned TIMEOUT = 64'd40_000_000;
    localparam int OFIFO = NPIX;

    logic            clk;
    logic            rst;
    longint unsigned cycle;

    initial begin
        clk = 1'b0;
        forever #(HALF_NS) clk = ~clk;
    end

    initial begin
        rst = 1'b1;
        repeat (RST_CYCLES) @(negedge clk);
        rst = 1'b0;
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            cycle <= 64'd0;
        end else begin
            cycle <= cycle + 64'd1;
            if (cycle >= TIMEOUT) begin
                $display("TB_TIMEOUT cycle=%0d", cycle);
                $fatal(1);
            end
        end
    end

    logic              drive_src;
    logic              run;
    logic              garbage_valid;
    logic [AW-1:0]     garbage_addr;

    logic              s_valid;
    logic              s_ready;
    logic [AW-1:0]     s_addr;
    logic [DW-1:0]     s_depth;
    logic [PW-1:0]     s_payload;

    logic              src_valid;
    logic              src_ready;
    logic [IN_RW-1:0]  src_data;
    logic              src_done;

    logic [IN_ADDR_W-1:0]    src_addr_f;
    logic [IN_DEPTH_W-1:0]   src_depth_f;
    logic [IN_PAYLOAD_W-1:0] src_pay_f;

    assign src_addr_f  = src_data[IN_ADDR_LSB +: IN_ADDR_W];
    assign src_depth_f = src_data[IN_DEPTH_LSB +: IN_DEPTH_W];
    assign src_pay_f   = src_data[IN_PAYLOAD_LSB +: IN_PAYLOAD_W];

    assign s_valid   = drive_src ? (src_valid && run) : garbage_valid;
    assign src_ready = drive_src && run && s_ready;
    assign s_addr    = drive_src ? AW'(src_addr_f) : garbage_addr;
    assign s_depth   = drive_src ? DW'(src_depth_f) : '0;
    assign s_payload = drive_src ? PW'(src_pay_f) : PW'(48'hFFFF_FFFF_FFFF);

    vec_source #(.RB(IN_RB), .ARG("in"), .SALT(0)) src (
        .clk   (clk),
        .rst   (rst),
        .valid (src_valid),
        .ready (src_ready),
        .data  (src_data),
        .done  (src_done)
    );

    logic            sv_valid;
    logic            sv_ready;
    logic [AW-1:0]   sv_addr;
    logic            sm_valid;
    logic            sm_ready;
    logic            sm_filled;
    logic [DW-1:0]   sm_depth;
    logic [PW-1:0]   sm_payload;
    logic            sv_busy;

    logic            start_clear;
    logic            start_dump;
    logic            busy;
    logic [1:0]      phase;
    longint unsigned tie_reads;
    longint unsigned t_first;
    longint unsigned t_end;
    logic            seen_first;

    logic            acc_valid;
    logic            acc_first;
    logic [DW-1:0]   acc_depth;
    logic            acc_user;

    logic            d_valid;
    logic            d_ready;
    logic            d_write;
    logic [DAW-1:0]  d_addr;
    logic [511:0]    d_wdata;
    logic [63:0]     d_be;
    logic            d_rvalid;
    logic [511:0]    d_rdata;
    logic [31:0]     wr_cmds;
    logic [31:0]     rd_cmds;

    tb_zbuf_split_ddr #(.MEM_WORDS(MEM_WORDS), .DAW(DAW)) ddr (
        .clk      (clk),
        .rst      (rst),
        .d_valid  (d_valid),
        .d_ready  (d_ready),
        .d_write  (d_write),
        .d_addr   (d_addr),
        .d_wdata  (d_wdata),
        .d_be     (d_be),
        .d_rvalid (d_rvalid),
        .d_rdata  (d_rdata),
        .wr_cmds  (wr_cmds),
        .rd_cmds  (rd_cmds)
    );

    sru_zbuf_split #(
        .AW(AW), .NPIX(NPIX), .DW(DW), .PW(PW), .UW(UW),
        .KW(KW), .KMSB(KMSB), .DAW(DAW), .WQ(16), .SBN(4), .SQ(64)
    ) dut (
        .clk         (clk),
        .rst         (rst),
        .start_clear (start_clear),
        .start_dump  (start_dump),
        .busy        (busy),
        .s_valid     (s_valid),
        .s_ready     (s_ready),
        .s_addr      (s_addr),
        .s_depth     (s_depth),
        .s_payload   (s_payload),
        .s_user      ('0),
        .acc_valid   (acc_valid),
        .acc_first   (acc_first),
        .acc_depth   (acc_depth),
        .acc_user    (acc_user),
        .m_valid     (),
        .m_ready     (1'b0),
        .m_addr      (),
        .m_filled    (),
        .m_depth     (),
        .m_payload   (),
        .m_last      (),
        .sv_valid    (sv_valid),
        .sv_ready    (sv_ready),
        .sv_addr     (sv_addr),
        .sm_valid    (sm_valid),
        .sm_ready    (sm_ready),
        .sm_filled   (sm_filled),
        .sm_depth    (sm_depth),
        .sm_payload  (sm_payload),
        .sv_busy     (sv_busy),
        .cfg_base    (CFG_BASE),
        .d_valid     (d_valid),
        .d_ready     (d_ready),
        .d_write     (d_write),
        .d_addr      (d_addr),
        .d_wdata     (d_wdata),
        .d_be        (d_be),
        .d_rvalid    (d_rvalid),
        .d_rdata     (d_rdata)
    );

    // ---- 输出缓冲与接收端 ----
    logic              snk_valid;
    logic              snk_ready;
    logic [OUT_RW-1:0] snk_data;
    logic              snk_done;
    longint unsigned   sink_count;

    logic [OUT_RW-1:0] obuf [0:OFIFO-1];
    int                owr;
    int                ord;
    int                ocount;
    longint unsigned   ack_count;

    assign snk_valid = (ocount != 0);
    assign snk_data  = obuf[ord];

    vec_sink #(.RB(OUT_RB), .ARG("out"), .SALT(1)) sink (
        .clk   (clk),
        .rst   (rst),
        .valid (snk_valid),
        .ready (snk_ready),
        .data  (snk_data),
        .done  (snk_done),
        .count (sink_count)
    );

    // ---- 统计流（一条）：写命令数（去掉垃圾段）/ 并列回读次数 / 首次写入像素数 ----
    logic              stat_valid;
    logic              stat_ready;
    logic [STAT_RW-1:0] stat_data;
    logic              stat_done;
    longint unsigned   stat_count;
    int                wr_base;

    vec_sink #(.RB(STAT_RB), .ARG("stat"), .SALT(2)) stat_sink (
        .clk   (clk),
        .rst   (rst),
        .valid (stat_valid),
        .ready (stat_ready),
        .data  (stat_data),
        .done  (stat_done),
        .count (stat_count)
    );

    // acc_first 计数：垃圾段也发，统计流报的是片段流的部分（减 first_base）。
    longint unsigned first_events;
    int              first_base;

    always_ff @(posedge clk) begin
        if (rst) begin
            first_events <= 64'd0;
        end else if (acc_valid && acc_first) begin
            first_events <= first_events + 64'd1;
        end
    end

    // 一次一个请求：请求握手时记下地址，结果握手时用它组记录。
    logic [AW-1:0] pending_addr;
    logic          req_pending;

    assign sm_ready = 1'b1;

    always_ff @(posedge clk) begin
        if (rst) begin
            phase     <= 2'd0;
            tie_reads <= 64'd0;
        end else begin
            if (sv_valid && sv_ready) begin
                phase <= 2'd2;
            end
            if ((phase == 2'd0) && d_valid && d_ready && !d_write) begin
                tie_reads <= tie_reads + 64'd1;
            end
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            seen_first <= 1'b0;
            t_first    <= 64'd0;
        end else if (!seen_first && drive_src && run && s_valid && s_ready) begin
            seen_first <= 1'b1;
            t_first    <= cycle;
        end
    end

    logic [OUT_RW-1:0] rec;
    logic              rd_pop;

    always_comb begin
        rec = '0;
        rec[OUT_ADDR_LSB    +: OUT_ADDR_W]    = 32'(pending_addr);
        rec[OUT_FILLED_LSB  +: OUT_FILLED_W]  = sm_filled;
        rec[OUT_DEPTH_LSB   +: OUT_DEPTH_W]   = sm_depth;
        rec[OUT_PAYLOAD_LSB +: OUT_PAYLOAD_W] = sm_payload;
    end

    assign rd_pop = snk_valid && snk_ready;

    always_ff @(posedge clk) begin
        if (rst) begin
            pending_addr <= '0;
            req_pending  <= 1'b0;
            owr          <= 0;
            ord          <= 0;
            ocount       <= 0;
            ack_count    <= 64'd0;
        end else begin
            if (sv_valid && sv_ready) begin
                pending_addr <= sv_addr;
                req_pending  <= 1'b1;
            end
            if (sm_valid && !req_pending) begin
                $display("TB_ZBUF_SPLIT_RD_SPURIOUS cycle=%0d", cycle);
                $fatal(1);
            end
            if (sm_valid && sm_ready) begin
                req_pending <= 1'b0;
                ack_count   <= ack_count + 64'd1;
                if (ocount == OFIFO) begin
                    $display("TB_ZBUF_SPLIT_RD_OVERFLOW cycle=%0d", cycle);
                    $fatal(1);
                end
                obuf[owr] <= rec;
                owr <= (owr + 1) % OFIFO;
            end
            if (rd_pop) begin
                ord <= (ord + 1) % OFIFO;
            end
            case ({sm_valid && sm_ready, rd_pop})
                2'b10:   ocount <= ocount + 1;
                2'b01:   ocount <= ocount - 1;
                default: ocount <= ocount;
            endcase
        end
    end

    // ---- 随机数：xorshift，+seed 可复现 ----
    function automatic logic [31:0] xs(input logic [31:0] x);
        x = x ^ (x << 13);
        x = x ^ (x >> 17);
        x = x ^ (x << 5);
        return x;
    endfunction

    task automatic wait_busy_high();
        do @(posedge clk); while (!busy);
    endtask

    task automatic wait_busy_low();
        do @(posedge clk); while (busy);
    endtask

    int          seed_arg;
    logic [31:0] rng;
    int          perm [0:NPIX-1];
    int          tmp;
    int          j;
    int          gap;

    initial begin
        drive_src     = 1'b0;
        run           = 1'b0;
        garbage_valid = 1'b0;
        garbage_addr  = '0;
        start_clear   = 1'b0;
        start_dump    = 1'b0;
        sv_valid      = 1'b0;
        sv_addr       = '0;
        t_end         = 64'd0;
        stat_valid    = 1'b0;
        stat_data     = '0;
        wr_base       = 0;
        first_base    = 0;
        seed_arg      = 1;

        void'($value$plusargs("seed=%d", seed_arg));
        seed_arg = seed_arg + 1000;
        rng = 32'(seed_arg) * 32'd2654435761 + 32'd97;
        if (rng == 32'd0) rng = 32'd1;
        for (int i = 0; i < NPIX; i++) perm[i] = i;
        for (int i = NPIX - 1; i > 0; i--) begin
            rng = xs(rng);
            j = int'(rng % 32'(i + 1));
            tmp = perm[i];
            perm[i] = perm[j];
            perm[j] = tmp;
        end

        wait (rst == 1'b0);
        repeat (2) @(posedge clk);

        // 1) 清空
        start_clear = 1'b1;
        @(posedge clk);
        start_clear = 1'b0;
        wait_busy_high();
        wait_busy_low();

        // 2) 垃圾写
        garbage_valid = 1'b1;
        for (int a = 0; a < NPIX; a++) begin
            garbage_addr = AW'(a);
            do @(posedge clk); while (!s_ready);
        end
        garbage_valid = 1'b0;
        wait_busy_low();

        // 3) 清空
        start_clear = 1'b1;
        @(posedge clk);
        start_clear = 1'b0;
        wait_busy_high();
        wait_busy_low();

        // 4) 片段流（垃圾段的写命令已经全部握手，记下基数）
        wr_base    = int'(wr_cmds);
        first_base = int'(first_events);
        drive_src  = 1'b1;
        run       = 1'b1;
        do @(posedge clk); while (!(src_done && !busy));
        run = 1'b0;
        do @(posedge clk); while (busy);
        t_end = cycle;

        // 5) 流式随机读口：打乱的顺序，连续请求之间随机插 0..2 个空拍。
        //    一次一个请求（结果握手之后才发下一个），比较按 addr 排序。
        //    在 negedge 先等 sv_ready 再驱动请求，下一个 posedge 握手；这样不会
        //    在请求已经握手、DUT 正忙的时候把同一个请求再送一遍。
        for (int i = 0; i < NPIX; i++) begin
            rng = xs(rng);
            gap = int'(rng % 32'd3);
            repeat (gap) @(negedge clk);
            do @(negedge clk); while (!sv_ready);
            sv_valid <= 1'b1;
            sv_addr  <= AW'(perm[i]);
            @(negedge clk);
            sv_valid <= 1'b0;
            do @(negedge clk); while (!sm_valid);
            @(negedge clk);              // 结果在刚过去的 posedge 握手
        end

        // 6) 等全部 ack 收完、输出全部送出
        do @(posedge clk); while (!(ack_count == 64'(NPIX) && snk_done && ocount == 0));
        repeat (50) @(posedge clk);
        sink.close();
        if (sink_count != 64'(NPIX)) begin
            $display("TB_ZBUF_SPLIT_RD_COUNT reads=%0d records=%0d",
                     ack_count, sink_count);
            $fatal(1);
        end
        stat_data = '0;
        stat_data[STAT_WRITES_LSB +: STAT_WRITES_W] = 32'(wr_cmds - wr_base);
        stat_data[STAT_TIES_LSB   +: STAT_TIES_W]   = 32'(tie_reads);
        stat_data[STAT_FIRSTS_LSB +: STAT_FIRSTS_W] = 32'(first_events - first_base);
        stat_valid = 1'b1;
        do @(posedge clk); while (!stat_ready);
        stat_valid = 1'b0;
        wait (stat_done);
        stat_sink.close();
        $display("TB_STAT wr_cmds=%0d rd_cmds=%0d tie_reads=%0d cycles=%0d",
                 wr_cmds, rd_cmds, tie_reads, t_end - t_first);
        $display("TB_DONE records=%0d reads=%0d cycles=%0d", sink_count,
                 ack_count, cycle);
        $finish;
    end

endmodule

// ---------------------------------------------------------------------------
// 流式随机读口顶层：写入流程与 small 相同；收完后按 `seq` 流给出的地址序列
// 连续发请求（同一拍可以有多个请求在途），结果按请求顺序与期望逐条比较。
// 测试平台用一个地址 FIFO 记住每个请求的地址，结果握手时与 sm_* 拼成输出记录。
// `+bp` 同时控制 sink 的随机反压与 seq 源的随机空拍；DDR 模型随机反压、读数据
// 1–8 拍随机延迟。
module tb_zbuf_stream ();

    // 统计流的记录格式（与 tb_zbuf_split_core 相同）。
    `include "stat_vec.svh"

    // seq 流：一条记录 4 字节，只有 addr 一个字段（32 位）。
    localparam int SEQ_ADDR_LSB = 0;
    localparam int SEQ_ADDR_W   = 32;
    localparam int SEQ_RB       = 4;

    localparam int NPIX = 64;
    localparam int AW   = 6;
    localparam int DW   = 28;
    localparam int PW   = 64;
    localparam int UW   = 1;
    localparam int KW   = 8;
    localparam int KMSB = 47;
    localparam int DAW  = 26;
    localparam int NWORDS = (NPIX + 7) / 8;
    localparam int MEM_WORDS = NWORDS + 1024;
    localparam logic [DAW-1:0] CFG_BASE = 26'd100;

    localparam int HALF_NS    = 5;
    localparam int RST_CYCLES = 8;
    localparam longint unsigned TIMEOUT = 64'd40_000_000;
    localparam int AFIFO = 1024;          // 地址 FIFO（远大于端口内的槽数）

    logic            clk;
    logic            rst;
    longint unsigned cycle;

    initial begin
        clk = 1'b0;
        forever #(HALF_NS) clk = ~clk;
    end

    initial begin
        rst = 1'b1;
        repeat (RST_CYCLES) @(negedge clk);
        rst = 1'b0;
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            cycle <= 64'd0;
        end else begin
            cycle <= cycle + 64'd1;
            if (cycle >= TIMEOUT) begin
                $display("TB_TIMEOUT cycle=%0d", cycle);
                $fatal(1);
            end
        end
    end

    // ---- 片段流（与 tb_zbuf_split_rd 相同）----
    logic              drive_src;
    logic              run;
    logic              garbage_valid;
    logic [AW-1:0]     garbage_addr;

    logic              s_valid;
    logic              s_ready;
    logic [AW-1:0]     s_addr;
    logic [DW-1:0]     s_depth;
    logic [PW-1:0]     s_payload;

    logic              src_valid;
    logic              src_ready;
    logic [IN_RW-1:0]  src_data;
    logic              src_done;

    logic [IN_ADDR_W-1:0]    src_addr_f;
    logic [IN_DEPTH_W-1:0]   src_depth_f;
    logic [IN_PAYLOAD_W-1:0] src_pay_f;

    assign src_addr_f  = src_data[IN_ADDR_LSB +: IN_ADDR_W];
    assign src_depth_f = src_data[IN_DEPTH_LSB +: IN_DEPTH_W];
    assign src_pay_f   = src_data[IN_PAYLOAD_LSB +: IN_PAYLOAD_W];

    assign s_valid   = drive_src ? (src_valid && run) : garbage_valid;
    assign src_ready = drive_src && run && s_ready;
    assign s_addr    = drive_src ? AW'(src_addr_f) : garbage_addr;
    assign s_depth   = drive_src ? DW'(src_depth_f) : '0;
    assign s_payload = drive_src ? PW'(src_pay_f) : PW'(48'hFFFF_FFFF_FFFF);

    vec_source #(.RB(IN_RB), .ARG("in"), .SALT(0)) src (
        .clk   (clk),
        .rst   (rst),
        .valid (src_valid),
        .ready (src_ready),
        .data  (src_data),
        .done  (src_done)
    );

    // ---- seq 源：地址序列 ----
    logic              seq_valid;
    logic              seq_ready;
    logic [SEQ_RB*8-1:0] seq_data;
    logic              seq_done;
    logic              run_stream;         // 填充排空之后才放行 seq
    initial run_stream = 1'b0;

    vec_source #(.RB(SEQ_RB), .ARG("seq"), .SALT(5)) seq_src (
        .clk   (clk),
        .rst   (rst),
        .valid (seq_valid),
        .ready (seq_ready),
        .data  (seq_data),
        .done  (seq_done)
    );

    // ---- 流式读口 ----
    logic          sv_valid;
    logic          sv_ready;
    logic [AW-1:0] sv_addr;
    logic          sm_valid;
    logic          sm_ready;
    logic          sm_filled;
    logic [DW-1:0] sm_depth;
    logic [PW-1:0] sm_payload;
    logic          sv_busy;

    // 地址 FIFO：按请求顺序记下地址，结果回来时与数据拼成一条记录。
    logic [AW-1:0]   af_mem [0:AFIFO-1];
    int              af_wp, af_rp, af_cnt;
    wire logic       af_room = (af_cnt < AFIFO - 8);
    wire logic       sv_fire = sv_valid && sv_ready;
    wire logic       sm_fire = sm_valid && sm_ready;

    assign sv_valid  = run_stream && seq_valid && af_room;
    assign seq_ready = run_stream && sv_ready && af_room;
    assign sv_addr   = AW'(seq_data[SEQ_ADDR_LSB +: SEQ_ADDR_W]);

    always_ff @(posedge clk) begin
        if (rst) begin
            af_wp  <= 0;
            af_rp  <= 0;
            af_cnt <= 0;
        end else begin
            if (sv_fire) begin
                af_mem[af_wp] <= sv_addr;
                af_wp <= (af_wp + 1) % AFIFO;
            end
            if (sm_fire) begin
                af_rp <= (af_rp + 1) % AFIFO;
            end
            af_cnt <= af_cnt + (sv_fire ? 1 : 0) - (sm_fire ? 1 : 0);
        end
    end

    // ---- 输出记录 ----
    logic              snk_valid;
    logic              snk_ready;
    logic [OUT_RW-1:0] snk_data;
    logic              snk_done;
    longint unsigned   sink_count;

    assign sm_ready  = snk_ready && (af_cnt != 0);
    assign snk_valid = sm_valid && (af_cnt != 0);

    always_ff @(posedge clk) begin
        if (!rst && sm_valid && (af_cnt == 0)) begin
            $display("TB_ZBUF_STREAM_NOADDR cycle=%0d", cycle);
            $fatal(1);
        end
    end

    always_comb begin
        snk_data = '0;
        snk_data[OUT_ADDR_LSB    +: OUT_ADDR_W]    = 32'(af_mem[af_rp]);
        snk_data[OUT_FILLED_LSB  +: OUT_FILLED_W]  = sm_filled;
        snk_data[OUT_DEPTH_LSB   +: OUT_DEPTH_W]   = sm_depth;
        snk_data[OUT_PAYLOAD_LSB +: OUT_PAYLOAD_W] = sm_payload;
    end

    vec_sink #(.RB(OUT_RB), .ARG("out"), .SALT(1)) sink (
        .clk   (clk),
        .rst   (rst),
        .valid (snk_valid),
        .ready (snk_ready),
        .data  (snk_data),
        .done  (snk_done),
        .count (sink_count)
    );

    // ---- 统计流（一条）：写命令数 / 并列回读次数 / 首次写入像素数 ----
    logic              stat_valid;
    logic              stat_ready;
    logic [STAT_RW-1:0] stat_data;
    logic              stat_done;
    longint unsigned   stat_count;
    int                wr_base;
    int                first_base;

    vec_sink #(.RB(STAT_RB), .ARG("stat"), .SALT(2)) stat_sink (
        .clk   (clk),
        .rst   (rst),
        .valid (stat_valid),
        .ready (stat_ready),
        .data  (stat_data),
        .done  (stat_done),
        .count (stat_count)
    );

    // ---- 控制与统计 ----
    logic              start_clear;
    logic              start_dump;
    logic              busy;
    logic [1:0]        phase;
    longint unsigned   tie_reads;
    longint unsigned   t_first;
    longint unsigned   t_end;
    logic              seen_first;

    logic              acc_valid;
    logic              acc_first;
    logic [DW-1:0]     acc_depth;
    logic              acc_user;

    longint unsigned   first_events;
    longint unsigned   filled_out;
    longint unsigned   out_count;
    int                in_handshakes;

    logic [DW-1:0]     last_acc_depth [0:NPIX-1];
    logic [15:0]       acc_count      [0:NPIX-1];
    logic [15:0]       first_count    [0:NPIX-1];

    // ---- DDR ----
    logic              d_valid;
    logic              d_ready;
    logic              d_write;
    logic [DAW-1:0]    d_addr;
    logic [511:0]      d_wdata;
    logic [63:0]       d_be;
    logic              d_rvalid;
    logic [511:0]      d_rdata;
    logic [31:0]       wr_cmds;
    logic [31:0]       rd_cmds;

    tb_zbuf_split_ddr #(.MEM_WORDS(MEM_WORDS), .DAW(DAW)) ddr (
        .clk       (clk),
        .rst       (rst),
        .d_valid   (d_valid),
        .d_ready   (d_ready),
        .d_write   (d_write),
        .d_addr    (d_addr),
        .d_wdata   (d_wdata),
        .d_be      (d_be),
        .d_rvalid  (d_rvalid),
        .d_rdata   (d_rdata),
        .wr_cmds   (wr_cmds),
        .rd_cmds   (rd_cmds)
    );

    sru_zbuf_split #(
        .AW(AW), .NPIX(NPIX), .DW(DW), .PW(PW), .UW(UW),
        .KW(KW), .KMSB(KMSB), .DAW(DAW), .WQ(16), .SBN(8), .SQ(64)
    ) dut (
        .clk         (clk),
        .rst         (rst),
        .start_clear (start_clear),
        .start_dump  (start_dump),
        .busy        (busy),
        .s_valid     (s_valid),
        .s_ready     (s_ready),
        .s_addr      (s_addr),
        .s_depth     (s_depth),
        .s_payload   (s_payload),
        .s_user      ('0),
        .acc_valid   (acc_valid),
        .acc_first   (acc_first),
        .acc_depth   (acc_depth),
        .acc_user    (acc_user),
        .m_valid     (),
        .m_ready     (1'b0),
        .m_addr      (),
        .m_filled    (),
        .m_depth     (),
        .m_payload   (),
        .m_last      (),
        .sv_valid    (sv_valid),
        .sv_ready    (sv_ready),
        .sv_addr     (sv_addr),
        .sm_valid    (sm_valid),
        .sm_ready    (sm_ready),
        .sm_filled   (sm_filled),
        .sm_depth    (sm_depth),
        .sm_payload  (sm_payload),
        .sv_busy     (sv_busy),
        .cfg_base    (CFG_BASE),
        .d_valid     (d_valid),
        .d_ready     (d_ready),
        .d_write     (d_write),
        .d_addr      (d_addr),
        .d_wdata     (d_wdata),
        .d_be        (d_be),
        .d_rvalid    (d_rvalid),
        .d_rdata     (d_rdata)
    );

    // ---- 统计 ----
    always_ff @(posedge clk) begin
        if (rst) begin
            phase     <= 2'd0;
            tie_reads <= 64'd0;
        end else begin
            if (sv_fire) begin
                phase <= 2'd2;
            end
            if ((phase == 2'd0) && d_valid && d_ready && !d_write) begin
                tie_reads <= tie_reads + 64'd1;
            end
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            seen_first <= 1'b0;
            t_first    <= 64'd0;
        end else if (!seen_first && drive_src && run && s_valid && s_ready) begin
            seen_first <= 1'b1;
            t_first    <= cycle;
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            in_handshakes <= 0;
        end else if (drive_src && s_valid && s_ready) begin
            in_handshakes <= in_handshakes + 1;
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            out_count <= 0;
        end else if (sm_fire) begin
            out_count <= out_count + 1;
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            filled_out <= 0;
        end else if (sm_fire && sm_filled) begin
            filled_out <= filled_out + 1;
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            first_events <= 0;
        end else if (start_clear) begin
            first_events <= 0;
        end else if (acc_valid && acc_first) begin
            first_events <= first_events + 1;
        end
    end

    always_ff @(posedge clk) begin
        if (rst || start_clear) begin
            for (int i = 0; i < NPIX; i++) begin
                last_acc_depth[i] <= '0;
                acc_count[i]      <= 16'd0;
                first_count[i]    <= 16'd0;
            end
        end else if (acc_valid) begin
            last_acc_depth[int'(dut.acc_addr)] <= acc_depth;
            acc_count[int'(dut.acc_addr)]      <= acc_count[int'(dut.acc_addr)] + 16'd1;
            if (acc_first) begin
                first_count[int'(dut.acc_addr)] <= first_count[int'(dut.acc_addr)] + 16'd1;
            end
        end
    end

    task automatic wait_busy_high();
        do @(posedge clk); while (!busy);
    endtask

    task automatic wait_busy_low();
        do @(posedge clk); while (busy);
    endtask

    initial begin
        drive_src     = 1'b0;
        run           = 1'b0;
        garbage_valid = 1'b0;
        garbage_addr  = '0;
        start_clear   = 1'b0;
        start_dump    = 1'b0;
        t_end         = 64'd0;
        stat_valid    = 1'b0;
        stat_data     = '0;
        wr_base       = 0;
        first_base    = 0;

        wait (rst == 1'b0);
        repeat (2) @(posedge clk);

        // 1) 清空
        start_clear = 1'b1;
        @(posedge clk);
        start_clear = 1'b0;
        wait_busy_high();
        wait_busy_low();

        // 2) 垃圾写
        garbage_valid = 1'b1;
        for (int a = 0; a < NPIX; a++) begin
            garbage_addr = AW'(a);
            do @(posedge clk); while (!s_ready);
        end
        garbage_valid = 1'b0;
        wait_busy_low();

        // 3) 清空
        start_clear = 1'b1;
        @(posedge clk);
        start_clear = 1'b0;
        wait_busy_high();
        wait_busy_low();

        // 4) 片段流
        wr_base    = int'(wr_cmds);
        first_base = int'(first_events);
        drive_src  = 1'b1;
        run        = 1'b1;
        do @(posedge clk); while (!(src_done && !busy));
        run = 1'b0;
        do @(posedge clk); while (busy);
        t_end = cycle;
        run_stream = 1'b1;

        // 5) 连续发 seq 里的地址；结果与请求顺序对拍。
        do @(posedge clk); while (!(seq_done && af_cnt == 0 && snk_done));
        repeat (50) @(posedge clk);
        sink.close();
        if (sink_count != out_count) begin
            $display("TB_ZBUF_STREAM_COUNT reads=%0d records=%0d",
                     out_count, sink_count);
            $fatal(1);
        end
        if (af_cnt != 0) begin
            $display("TB_ZBUF_STREAM_AFIFO n=%0d", af_cnt);
            $fatal(1);
        end
        stat_data = '0;
        stat_data[STAT_WRITES_LSB +: STAT_WRITES_W] = 32'(wr_cmds - wr_base);
        stat_data[STAT_TIES_LSB   +: STAT_TIES_W]   = 32'(tie_reads);
        stat_data[STAT_FIRSTS_LSB +: STAT_FIRSTS_W] = 32'(first_events - first_base);
        stat_valid = 1'b1;
        do @(posedge clk); while (!stat_ready);
        stat_valid = 1'b0;
        wait (stat_done);
        stat_sink.close();
        $display("TB_STAT wr_cmds=%0d rd_cmds=%0d tie_reads=%0d cycles=%0d",
                 wr_cmds, rd_cmds, tie_reads, t_end - t_first);
        $display("TB_DONE records=%0d reads=%0d cycles=%0d",
                 sink_count, out_count, cycle);
        $finish;
    end

endmodule
`default_nettype wire
