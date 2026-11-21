`default_nettype none
// 面片设置 sru_patch_setup 的测试平台顶层。
// 向量：工作目录里的 in.bin / out.bin（记录格式见 tools/rtl/vec.py），
// in_vec.svh / out_vec.svh 由仿真入口生成。输入输出记录宽度不同，两边各按自己的 *_LSB 切/拼。
// 结束条件：source.done 与 sink.done 都成立后再等 200 拍，关输出文件，打印 TB_DONE。
`include "in_vec.svh"
`include "out_vec.svh"

module tb_patch_setup;

    localparam int DREG = 48;          // DICER_REG_BITS
    localparam int CTRL_W = 48 * DREG; // s_ctrl / m_d 的宽度：16 个控制点 / 差分寄存器 x 3 个分量

    logic              clk;
    logic              rst;
    longint unsigned   cycle;

    logic              src_valid;
    logic              src_ready;
    logic [IN_RW-1:0]  src_data;
    logic              src_done;

    logic [31:0]       s_tag;
    logic [2:0]        s_ku;
    logic [2:0]        s_kv;
    logic [CTRL_W-1:0] s_ctrl;

    logic              mst_valid;
    logic              mst_ready;
    logic [31:0]       mst_tag;
    logic [2:0]        mst_ku;
    logic [2:0]        mst_kv;
    logic [CTRL_W-1:0] mst_d;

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

    // 输入记录：tag(32) ku(3) kv(3) p_0_0_0(48) ... p_3_3_2(48)，字段都在字节边界上。
    // P[a][b][c] 的序号是 (a*4 + b)*3 + c，第 k 个 p 字段的 LSB = IN_P_0_0_0_LSB - 48*k。
    assign s_tag = src_data[IN_TAG_LSB +: 32];
    assign s_ku  = src_data[IN_KU_LSB +: 8];
    assign s_kv  = src_data[IN_KV_LSB +: 8];

    genvar gk;
    generate
        for (gk = 0; gk < 48; gk++) begin : g_s_ctrl
            assign s_ctrl[gk*DREG +: DREG] =
                src_data[IN_P_0_0_0_LSB - gk*DREG +: DREG];
        end
    endgenerate

    sru_patch_setup dut (
        .clk     (clk),
        .rst     (rst),
        .s_valid (src_valid),
        .s_ready (src_ready),
        .s_tag   (s_tag),
        .s_ku    (s_ku),
        .s_kv    (s_kv),
        .s_ctrl  (s_ctrl),
        .m_valid (mst_valid),
        .m_ready (mst_ready),
        .m_tag   (mst_tag),
        .m_ku    (mst_ku),
        .m_kv    (mst_kv),
        .m_d     (mst_d)
    );

    // 输出记录：tag(32) ku(3) kv(3) d_0_0_0(48) ... d_3_3_2(48)，排法与输入记录一样。
    always_comb begin
        out_rec = '0;
        out_rec[OUT_TAG_LSB +: 32] = mst_tag;
        out_rec[OUT_KU_LSB  +: 8]  = {5'd0, mst_ku};
        out_rec[OUT_KV_LSB  +: 8]  = {5'd0, mst_kv};
        for (int k = 0; k < 48; k++) begin
            out_rec[OUT_D_0_0_0_LSB - k*DREG +: DREG] = mst_d[k*DREG +: DREG];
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
