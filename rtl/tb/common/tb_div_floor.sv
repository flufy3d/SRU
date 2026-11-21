`default_nettype none
// 精确向下取整除法器 sru_div_floor 的测试平台顶层（DUT 用默认参数 NW = 64、DW = 32）。
// 一路输入流 in：tag 32 位无符号、num 64 位有符号、den 32 位无符号；
// 一路输出流 out：tag 32 位无符号、quo 64 位有符号（floor(num / den)）。
// 记录的排法与位宽见 tools/rtl/vec.py，*_vec.svh 由仿真入口生成。
// 结束条件：源与接收端都 done 之后再等 200 拍，关输出文件，打印 TB_DONE。
`include "in_vec.svh"
`include "out_vec.svh"

module tb_div_floor;

    localparam int TW = 32;

    logic              clk;
    logic              rst;
    longint unsigned   cycle;

    // in 流
    logic              src_valid;
    logic              src_ready;
    logic [IN_RW-1:0]  src_data;
    logic              src_done;

    // out 流
    logic              snk_valid;
    logic              snk_ready;
    logic [OUT_RW-1:0] snk_data;
    logic              snk_done;
    longint unsigned   sink_count;

    // DUT 端口
    logic              s_valid;
    logic              s_ready;
    logic [TW-1:0]     s_tag;
    logic signed [63:0] s_num;
    logic [31:0]       s_den;

    logic              m_valid;
    logic              m_ready;
    logic [TW-1:0]     m_tag;
    logic signed [63:0] m_quo;

    tb_clkrst u_clkrst (
        .clk   (clk),
        .rst   (rst),
        .cycle (cycle)
    );

    vec_source #(.RB(IN_RB), .ARG("in"), .SALT(0)) src (
        .clk   (clk),
        .rst   (rst),
        .valid (src_valid),
        .ready (src_ready),
        .data  (src_data),
        .done  (src_done)
    );

    assign s_valid = src_valid;
    assign src_ready = s_ready;
    assign s_tag   = src_data[IN_TAG_LSB +: IN_TAG_W];
    assign s_num   = $signed(src_data[IN_NUM_LSB +: IN_NUM_W]);
    assign s_den   = src_data[IN_DEN_LSB +: IN_DEN_W];

    sru_div_floor #(.NW(64), .DW(32), .TW(TW)) dut (
        .clk     (clk),
        .rst     (rst),
        .s_valid (s_valid),
        .s_ready (s_ready),
        .s_tag   (s_tag),
        .s_num   (s_num),
        .s_den   (s_den),
        .m_valid (m_valid),
        .m_ready (m_ready),
        .m_tag   (m_tag),
        .m_quo   (m_quo)
    );

    // 输出记录：tag(32) quo(64 有符号)，字段右对齐在各自的字节槽里。
    always_comb begin
        snk_data = '0;
        snk_data[OUT_TAG_LSB +: OUT_TAG_W] = m_tag;
        snk_data[OUT_QUO_LSB +: OUT_QUO_W] = m_quo;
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

    initial begin
        wait (src_done && snk_done);
        repeat (200) @(posedge clk);
        sink.close();
        $display("TB_DONE records=%0d cycles=%0d", sink_count, cycle);
        $finish;
    end

endmodule
`default_nettype wire
