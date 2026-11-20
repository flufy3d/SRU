`default_nettype none
// B 样条 -> Bézier 基变换 sru_bs2bz 的测试平台顶层。
// 一路输入流：in（tag 32 无符号、bspline 1、48 个 32 位有符号控制点 p_{a}_{b}_{c}）。
// 一路输出流：out（tag 32 无符号、48 个 48 位有符号控制点 q_{a}_{b}_{c}）。
// 向量记录格式见 tools/rtl/vec.py，in_vec.svh / out_vec.svh 由仿真入口生成。
// 输入输出记录宽度不同，两边各按自己的 *_LSB 切/拼。
// 结束条件：source.done 与 sink.done 都成立后再等 200 拍，关输出文件，打印 TB_DONE。
`include "in_vec.svh"
`include "out_vec.svh"

module tb_bs2bz;

    localparam int TW  = 32;
    localparam int CW  = 48;          // 输出控制点位数
    localparam int PW  = 48 * 32;     // 一片输入控制点：48 个 32 位
    localparam int QW  = 48 * CW;     // 一片输出控制点：48 个 48 位

    logic             clk;
    logic             rst;
    longint unsigned  cycle;

    logic              src_valid;
    logic              src_ready;
    logic [IN_RW-1:0]  src_data;
    logic              src_done;

    logic [TW-1:0]     s_tag;
    logic              s_bspline;
    logic [PW-1:0]     s_p;

    logic              mst_valid;
    logic              mst_ready;
    logic [TW-1:0]     mst_tag;
    logic [QW-1:0]     mst_pc;

    logic [OUT_RW-1:0] out_rec;

    logic              snk_valid;
    logic              snk_ready;
    logic [OUT_RW-1:0] snk_data;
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

    // 输入记录：tag(32) bspline(1) p_0_0_0(32) ... p_3_3_2(32)，字段都在字节边界上。
    // P[a][b][c] 的序号是 (a*4 + b)*3 + c，第 k 个 p 字段的 LSB = IN_P_0_0_0_LSB - 32*k。
    assign s_tag     = src_data[IN_TAG_LSB +: IN_TAG_W];
    assign s_bspline = src_data[IN_BSPLINE_LSB +: IN_BSPLINE_W];

    genvar gk;
    generate
        for (gk = 0; gk < 48; gk++) begin : g_s_p
            assign s_p[gk*32 +: 32] =
                src_data[IN_P_0_0_0_LSB - gk*32 +: 32];
        end
    endgenerate

    sru_bs2bz #(.TW(TW), .CW(CW)) dut (
        .clk       (clk),
        .rst       (rst),
        .s_valid   (src_valid),
        .s_ready   (src_ready),
        .s_tag     (s_tag),
        .s_bspline (s_bspline),
        .s_p       (s_p),
        .m_valid   (mst_valid),
        .m_ready   (mst_ready),
        .m_tag     (mst_tag),
        .m_pc      (mst_pc)
    );

    // 输出记录：tag(32) q_0_0_0(48) ... q_3_3_2(48)。
    always_comb begin
        out_rec = '0;
        out_rec[OUT_TAG_LSB +: OUT_TAG_W] = mst_tag;
        for (int k = 0; k < 48; k++) begin
            out_rec[OUT_Q_0_0_0_LSB - k*CW +: CW] = mst_pc[k*CW +: CW];
        end
    end

    assign snk_valid = mst_valid;
    assign snk_data  = out_rec;
    assign mst_ready = snk_ready;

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
