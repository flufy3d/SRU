`default_nettype none
// 直通模块 sru_stream_reg 的测试平台顶层。
// 向量：工作目录里的 in.bin（记录格式见 tools/rtl/vec.py），in_vec.svh 由仿真入口生成。
// 结束条件：source.done 与 sink.done 都成立后再等 200 拍，关输出文件，打印 TB_DONE。
`include "in_vec.svh"

module tb_stream_reg;

    logic              clk;
    logic              rst;
    longint unsigned   cycle;

    logic              src_valid;
    logic              src_ready;
    logic [IN_RW-1:0]  src_data;
    logic              src_done;

    logic              mst_valid;
    logic              mst_ready;
    logic [IN_RW-1:0]  mst_data;

    logic              snk_valid;
    logic              snk_ready;
    logic [IN_RW-1:0]  snk_data;
    logic              snk_done;
    longint unsigned   sink_count;

    tb_clkrst u_clkrst (
        .clk   (clk),
        .rst   (rst),
        .cycle (cycle)
    );

    vec_source #(.RB(IN_RB), .ARG("in"), .SALT(0)) source (
        .clk   (clk),
        .rst   (rst),
        .valid (src_valid),
        .ready (src_ready),
        .data  (src_data),
        .done  (src_done)
    );

    sru_stream_reg #(.W(IN_RW)) dut (
        .clk     (clk),
        .rst     (rst),
        .s_valid (src_valid),
        .s_ready (src_ready),
        .s_data  (src_data),
        .m_valid (mst_valid),
        .m_ready (mst_ready),
        .m_data  (mst_data)
    );

    vec_sink #(.RB(IN_RB), .ARG("out"), .SALT(1)) sink (
        .clk   (clk),
        .rst   (rst),
        .valid (mst_valid),
        .ready (mst_ready),
        .data  (mst_data),
        .done  (snk_done),
        .count (sink_count)
    );

    initial begin
        wait (src_done && snk_done);
        repeat (200) @(posedge clk);
        sink.close();
        $display("TB_DONE records=%0d cycles=%0d", sink_count, cycle);
        $finish;
    end

endmodule
`default_nettype wire
