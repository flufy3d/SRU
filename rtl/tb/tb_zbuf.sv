`default_nettype none
// z-buffer 读-改-写单元 sru_zbuf 的测试平台。
//
// 一个文件三个模块：公共的 tb_zbuf_core #(NPIX, AW)，加两个只做参数化的顶层
// （zbuf_small 用 NPIX=64、AW=6；zbuf_frame 用 NPIX=480000、AW=19）。
// 用例在 tools/rtl/cases_zbuf.py 里按顶层模块名登记。
//
// 流程（两个顶层相同）：
//   复位 → 清空一次（存储器没有初值）→ 垃圾写 NPIX 条（地址 0..NPIX-1、深度 0、
//   载荷全 1；验证清空真的清了）→ start_clear、等 busy 落下 → 放行 in 流
//   （vec_source，随机空拍）→ in 送完且 busy 落下 → start_dump → out 流
//   （vec_sink，随机反压）共 NPIX 条。
// 输入记录：addr(32) depth(28) payload(64)；输出记录：addr(32) filled(1)
// depth(28) payload(64)。格式见 tools/rtl/vec.py，*_vec.svh 由仿真入口生成。
//
// 时钟 / 复位 / 看门狗写在本文件里，没有用 tb_clkrst：默认的 2,000,000 拍看门狗
// 装不下 NPIX=480000 的三段（垃圾写 + 清空 + 读出）加输入与反压，这里放宽到
// 20,000,000 拍。
`include "in_vec.svh"
`include "out_vec.svh"

module tb_zbuf_core #(
    parameter int NPIX = 64,
    parameter int AW   = 6
) ();

    localparam int DW        = 28;
    localparam int PW        = 64;
    localparam int HALF_NS   = 5;            // 时钟周期 10 ns
    localparam int RST_CYCLES = 8;
    localparam longint unsigned TIMEOUT = 64'd20_000_000;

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

    // ---- 片段流：垃圾写阶段由本模块产生，之后来自 vec_source ----
    logic              drive_src;      // 1：in 流来自向量文件
    logic              run;            // 1：放行 in 流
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
    assign s_payload = drive_src ? PW'(src_pay_f) : '1;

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

    vec_sink #(.RB(OUT_RB), .ARG("out"), .SALT(1)) sink (
        .clk   (clk),
        .rst   (rst),
        .valid (snk_valid),
        .ready (snk_ready),
        .data  (snk_data),
        .done  (snk_done),
        .count (sink_count)
    );

    // ---- 控制脉冲与统计 ----
    logic              start_clear;
    logic              start_dump;
    logic              busy;

    int                in_handshakes;   // in 流的握手条数（= 真实写入数）
    longint unsigned   out_count;

    always_ff @(posedge clk) begin
        if (rst) begin
            in_handshakes <= 0;
        end else if (drive_src && s_valid && s_ready) begin
            in_handshakes <= in_handshakes + 1;
        end
    end

    // 读出必须是地址 0..NPIX-1 严格递增、m_last 只在最后一条。
    always_ff @(posedge clk) begin
        if (rst) begin
            out_count <= 0;
        end else if (m_valid && m_ready) begin
            if (int'(m_addr) != int'(out_count)) begin
                $display("TB_ZBUF_ADDR rec=%0d addr=%0d", out_count, m_addr);
                $fatal(1);
            end
            if (m_last != (int'(m_addr) == NPIX - 1)) begin
                $display("TB_ZBUF_LAST rec=%0d addr=%0d last=%0b", out_count, m_addr, m_last);
                $fatal(1);
            end
            out_count <= out_count + 1;
        end
    end

    sru_zbuf #(.AW(AW), .NPIX(NPIX), .DW(DW), .PW(PW)) dut (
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
        .m_valid     (m_valid),
        .m_ready     (m_ready),
        .m_addr      (m_addr),
        .m_filled    (m_filled),
        .m_depth     (m_depth),
        .m_payload   (m_payload),
        .m_last      (m_last)
    );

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

        wait (rst == 1'b0);
        repeat (2) @(posedge clk);

        // 0) 先清一次：存储器没有初值，不先清的话第一次写入读到的有效位是 X，
        //    后面的垃圾片段就写不成确定的值。正常协议也是先清后用。
        start_clear = 1'b1;
        @(posedge clk);
        start_clear = 1'b0;
        wait_busy_high();
        wait_busy_low();

        // 1) 垃圾写：每个像素都写成「最小深度」，如果没清掉一定会留在结果里。
        garbage_valid = 1'b1;
        for (int a = 0; a < NPIX; a++) begin
            garbage_addr = AW'(a);
            do @(posedge clk); while (!s_ready);
        end
        garbage_valid = 1'b0;
        wait_busy_low();

        // 2) 清空：这一遍必须把上一步的垃圾全清掉
        start_clear = 1'b1;
        @(posedge clk);
        start_clear = 1'b0;
        wait_busy_high();
        wait_busy_low();

        // 3) 片段流：直到向量读完、流水线也排空
        drive_src = 1'b1;
        run       = 1'b1;
        do @(posedge clk); while (!(src_done && !busy));
        run = 1'b0;

        // 4) 读出
        start_dump = 1'b1;
        @(posedge clk);
        start_dump = 1'b0;
        wait_busy_high();
        wait_busy_low();
        wait (snk_done);

        repeat (200) @(posedge clk);
        sink.close();
        $display("TB_DONE records=%0d writes=%0d cycles=%0d",
                 sink_count, in_handshakes, cycle);
        $finish;
    end

endmodule

// 小规模顶层：8 个像素永远不写，专门检查空像素；前递压得最狠的是同一地址的
// 连续段，用例在 tools/rtl/cases_zbuf.py::zbuf_small 里造。
module tb_zbuf_small ();
    tb_zbuf_core #(.NPIX(64), .AW(6)) u_core ();
endmodule

// 整帧顶层：800x600 的全部像素。
module tb_zbuf_frame ();
    tb_zbuf_core #(.NPIX(480000), .AW(19)) u_core ();
endmodule

`default_nettype wire
