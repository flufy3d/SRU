`default_nettype none
// 面片设置 + 切分器的串联测试平台：vec_source -> sru_patch_setup -> sru_fd_dicer -> vec_sink。
// 输入是控制点（与 tb_patch_setup 的输入记录相同），输出是逐点位置与两个切向量
// （与 tb_fd_dicer 的输出记录相同）。记录格式见 tools/rtl/vec.py。
// 结束条件：source.done 与 sink.done 都成立后再等 200 拍，关输出文件，打印 TB_DONE。
`include "in_vec.svh"
`include "out_vec.svh"

module tb_dicer_chain;

    localparam int DREG = 48;          // DICER_REG_BITS
    localparam int CTRL_W = 48 * DREG; // 控制点 / 差分初值的宽度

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

    // 面片设置 -> 切分器
    logic              ps_valid;
    logic              ps_ready;
    logic [31:0]       ps_tag;
    logic [2:0]        ps_ku;
    logic [2:0]        ps_kv;
    logic [CTRL_W-1:0] ps_d;

    logic              mst_valid;
    logic              mst_ready;
    logic [31:0]       mst_tag;
    logic [4:0]        mst_iu;
    logic [4:0]        mst_iv;
    logic              mst_last;
    logic [3*DREG-1:0] mst_pos;
    logic [3*52-1:0]   mst_du;
    logic [3*52-1:0]   mst_dv;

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

    // 输入记录：tag(32) ku(3) kv(3) p_0_0_0(48) ... p_3_3_2(48)。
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

    sru_patch_setup u_setup (
        .clk     (clk),
        .rst     (rst),
        .s_valid (src_valid),
        .s_ready (src_ready),
        .s_tag   (s_tag),
        .s_ku    (s_ku),
        .s_kv    (s_kv),
        .s_ctrl  (s_ctrl),
        .m_valid (ps_valid),
        .m_ready (ps_ready),
        .m_tag   (ps_tag),
        .m_ku    (ps_ku),
        .m_kv    (ps_kv),
        .m_d     (ps_d)
    );

    sru_fd_dicer u_dicer (
        .clk     (clk),
        .rst     (rst),
        .s_valid (ps_valid),
        .s_ready (ps_ready),
        .s_tag   (ps_tag),
        .s_ku    (ps_ku),
        .s_kv    (ps_kv),
        .s_d     (ps_d),
        .m_valid (mst_valid),
        .m_ready (mst_ready),
        .m_tag   (mst_tag),
        .m_iu    (mst_iu),
        .m_iv    (mst_iv),
        .m_last  (mst_last),
        .m_pos   (mst_pos),
        .m_du    (mst_du),
        .m_dv    (mst_dv)
    );

    // 输出记录：tag(32) iu(5) iv(5) last(1) px..pz(48) dux..dvz(52)。
    always_comb begin
        out_rec = '0;
        out_rec[OUT_TAG_LSB  +: 32] = mst_tag;
        out_rec[OUT_IU_LSB   +: 8]  = {3'd0, mst_iu};
        out_rec[OUT_IV_LSB   +: 8]  = {3'd0, mst_iv};
        out_rec[OUT_LAST_LSB +: 8]  = {7'd0, mst_last};
        out_rec[OUT_PX_LSB   +: 48] = mst_pos[47:0];
        out_rec[OUT_PY_LSB   +: 48] = mst_pos[95:48];
        out_rec[OUT_PZ_LSB   +: 48] = mst_pos[143:96];
        out_rec[OUT_DUX_LSB  +: 56] = {{4{mst_du[51]}},  mst_du[51:0]};
        out_rec[OUT_DUY_LSB  +: 56] = {{4{mst_du[103]}}, mst_du[103:52]};
        out_rec[OUT_DUZ_LSB  +: 56] = {{4{mst_du[155]}}, mst_du[155:104]};
        out_rec[OUT_DVX_LSB  +: 56] = {{4{mst_dv[51]}},  mst_dv[51:0]};
        out_rec[OUT_DVY_LSB  +: 56] = {{4{mst_dv[103]}}, mst_dv[103:52]};
        out_rec[OUT_DVZ_LSB  +: 56] = {{4{mst_dv[155]}}, mst_dv[155:104]};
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
