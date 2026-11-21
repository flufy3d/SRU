`default_nettype none
// Bézier 子片对半拆分 sru_bezier_split 的测试平台顶层。
// 向量：工作目录里的 in.bin / out.bin（记录格式见 tools/rtl/vec.py），
// in_vec.svh / out_vec.svh 由仿真入口生成。输入输出记录宽度不同，两边各按自己的 *_LSB 切/拼。
// 结束条件：source.done 与 sink.done 都成立后再等 200 拍，关输出文件，打印 TB_DONE。
`include "in_vec.svh"
`include "out_vec.svh"

module tb_bezier_split;

    localparam int CREG   = 48;          // CW
    localparam int CTRL_W = 48 * CREG;   // 一片控制点 / 一片拆分结果：48 个控制点

    logic             clk;
    logic             rst;
    longint unsigned  cycle;

    logic              src_valid;
    logic              src_ready;
    logic [IN_RW-1:0]  src_data;
    logic              src_done;

    logic [31:0]       s_tag;
    logic              s_axis;
    logic [CTRL_W-1:0] s_ctrl;

    logic              mst_valid;
    logic              mst_ready;
    logic [31:0]       mst_tag;
    logic [CTRL_W-1:0] mst_left;
    logic [CTRL_W-1:0] mst_right;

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

    // 输入记录：tag(32) axis(1) p_0_0_0(48) ... p_3_3_2(48)，字段都在字节边界上。
    // P[a][b][c] 的序号是 (a*4 + b)*3 + c，第 k 个 p 字段的 LSB = IN_P_0_0_0_LSB - 48*k。
    assign s_tag  = src_data[IN_TAG_LSB +: 32];
    assign s_axis = src_data[IN_AXIS_LSB +: 1];

    genvar gk;
    generate
        for (gk = 0; gk < 48; gk++) begin : g_s_ctrl
            assign s_ctrl[gk*CREG +: CREG] =
                src_data[IN_P_0_0_0_LSB - gk*CREG +: CREG];
        end
    endgenerate

    sru_bezier_split #(.TW(32), .CW(CREG)) dut (
        .clk     (clk),
        .rst     (rst),
        .s_valid (src_valid),
        .s_ready (src_ready),
        .s_tag   (s_tag),
        .s_axis  (s_axis),
        .s_ctrl  (s_ctrl),
        .m_valid (mst_valid),
        .m_ready (mst_ready),
        .m_tag   (mst_tag),
        .m_left  (mst_left),
        .m_right (mst_right)
    );

    // 输出记录：tag(32) l_0_0_0(48) ... l_3_3_2(48) r_0_0_0(48) ... r_3_3_2(48)。
    always_comb begin
        out_rec = '0;
        out_rec[OUT_TAG_LSB +: 32] = mst_tag;
        for (int k = 0; k < 48; k++) begin
            out_rec[OUT_L_0_0_0_LSB - k*CREG +: CREG] = mst_left[k*CREG +: CREG];
            out_rec[OUT_R_0_0_0_LSB - k*CREG +: CREG] = mst_right[k*CREG +: CREG];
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
