`default_nettype none
// 深度分桶排序单元 sru_depth_sort 的测试平台。
//
// 一条 in 流（dmin 32 位有符号、last 1 位）可以装任意多帧：帧是「读到 last 为止」的
// 一段，模块内部按 last 分帧处理，输出流就是各帧排好序的面片号首尾相接（last 标每帧
// 最后一条）。所以这里不做帧同步，只核对：
//   1. 输入按 (帧长, 帧长, ...) 分段时，输出流的 last 恰好落在各帧的末尾；
//   2. 每个帧末之前的输出条数等于该帧的输入条数（输入总条数 = 输出总条数）；
//   3. err_overflow 全程为 0（面片数没有超过 PMAX）；
//   4. 输出数据里没有 X（vec_sink 报 VEC_SINK_X）。
// 排好序以后的具体顺序由比较器逐条核对（期望值来自金模型导出的向量）。
//
// 时钟 / 复位 / 看门狗写在本文件里：默认 2,000,000 拍看门狗装不下「两帧 16 128 片 +
// 反压」，这里放宽到 20,000,000 拍。
`include "in_vec.svh"
`include "out_vec.svh"

module tb_depth_sort #(
    parameter int PMAX       = 16384,
    parameter int PW         = 14,
    parameter int NB         = 64,
    parameter int FRAMES_MAX = 64
) ();

    localparam int HALF_NS    = 5;            // 时钟周期 10 ns
    localparam int RST_CYCLES = 8;
    localparam longint unsigned TIMEOUT = 64'd20_000_000;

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

    // ---- 输入流：vec_source → 模块 ----
    logic               s_valid;
    logic               s_ready;
    logic signed [31:0] s_dmin;
    logic               s_last;

    logic               src_valid;
    logic               src_ready;
    logic [IN_RW-1:0]   src_data;
    logic               src_done;

    assign s_valid   = src_valid;
    assign src_ready = s_ready;
    assign s_dmin    = src_data[IN_DMIN_LSB +: IN_DMIN_W];
    assign s_last    = (src_data[IN_LAST_LSB +: IN_LAST_W] != 1'b0);

    vec_source #(.RB(IN_RB), .ARG("in"), .SALT(0)) src (
        .clk   (clk),
        .rst   (rst),
        .valid (src_valid),
        .ready (src_ready),
        .data  (src_data),
        .done  (src_done)
    );

    // ---- 输出流：模块 → vec_sink ----
    logic             m_valid;
    logic             m_ready;
    logic [PW-1:0]    m_pid;
    logic             m_last;
    logic             busy;
    logic             err_overflow;

    logic             snk_valid;
    logic             snk_ready;
    logic [OUT_RW-1:0] snk_data;
    logic             snk_done;
    longint unsigned  sink_count;

    always_comb begin
        snk_data = '0;
        snk_data[OUT_PID_LSB  +: OUT_PID_W]  = m_pid;
        snk_data[OUT_LAST_LSB +: OUT_LAST_W] = m_last;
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

    // ---- 被测模块 ----
    sru_depth_sort #(.PMAX(PMAX), .PW(PW), .NB(NB)) dut (
        .clk          (clk),
        .rst          (rst),
        .s_valid      (s_valid),
        .s_ready      (s_ready),
        .s_dmin       (s_dmin),
        .s_last       (s_last),
        .m_valid      (m_valid),
        .m_ready      (m_ready),
        .m_pid        (m_pid),
        .m_last       (m_last),
        .busy         (busy),
        .err_overflow (err_overflow)
    );

    // ---- 帧长与输出核对 ----
    longint unsigned in_count;             // 输入握手条数
    longint unsigned out_count;            // 输出握手条数
    int              frame_end [0:FRAMES_MAX-1];   // 每帧末的累计输入条数
    int              nframes;              // 已收完的帧数
    int              chk;                  // 输出端正在核对的帧

    always_ff @(posedge clk) begin
        if (rst) begin
            in_count <= 0;
            nframes  <= 0;
        end else if (s_valid && s_ready) begin
            in_count <= in_count + 1;
            if (s_last) begin
                if (nframes < FRAMES_MAX) frame_end[nframes] <= int'(in_count + 1);
                nframes <= nframes + 1;
            end
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            out_count <= 0;
            chk       <= 0;
        end else if (m_valid && m_ready) begin
            out_count <= out_count + 1;
            if (chk < nframes && int'(out_count + 1) == frame_end[chk]) begin
                if (m_last !== 1'b1) begin
                    $display("TB_SORT_LAST_MISSING out=%0d frame=%0d", out_count, chk);
                    $fatal(1);
                end
                chk <= chk + 1;
            end else if (m_last !== 1'b0) begin
                $display("TB_SORT_LAST_EARLY out=%0d frame=%0d", out_count, chk);
                $fatal(1);
            end
        end
    end

    // 面片数超过 PMAX 是设计错误：一旦出现就报
    always_ff @(posedge clk) begin
        if (!rst && err_overflow) begin
            $display("TB_SORT_OVERFLOW cycle=%0d", cycle);
            $fatal(1);
        end
    end

    initial begin
        wait (rst == 1'b0);
        repeat (2) @(posedge clk);

        // 输入流一直放行；vec_source 读完就自然撤 valid（此时全部记录已握手）。
        do @(posedge clk); while (!src_done);
        // 等模块把最后一帧排完、送完
        do @(posedge clk); while (busy || out_count != in_count);

        repeat (20) @(posedge clk);
        if (err_overflow !== 1'b0) begin
            $display("TB_SORT_OVERFLOW_END");
            $fatal(1);
        end
        if (chk != nframes) begin
            $display("TB_SORT_FRAMES chk=%0d nframes=%0d out=%0d in=%0d",
                     chk, nframes, out_count, in_count);
            $fatal(1);
        end
        if (sink_count != out_count) begin
            $display("TB_SORT_SINK sink=%0d out=%0d", sink_count, out_count);
            $fatal(1);
        end

        sink.close();
        $display("TB_DONE records=%0d frames=%0d cycles=%0d",
                 out_count, nframes, cycle);
        $finish;
    end

endmodule
`default_nettype wire
