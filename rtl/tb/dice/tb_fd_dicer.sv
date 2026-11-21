`default_nettype none
// 双层前向差分切分器 sru_fd_dicer 的测试平台顶层。
// 向量：工作目录里的 in.bin / out.bin（记录格式见 tools/rtl/vec.py），
// in_vec.svh / out_vec.svh 由仿真入口生成。输入输出记录宽度不同，两边各按自己的 *_LSB 切/拼。
// 结束条件：source.done 与 sink.done 都成立后再等 200 拍，关输出文件，打印 TB_DONE。
`include "in_vec.svh"
`include "out_vec.svh"

module tb_fd_dicer;

    localparam int DREG = 48;          // DICER_REG_BITS
    localparam int S_D_W = 48 * DREG;  // s_d 的宽度：16 个差分寄存器 x 3 个分量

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
    logic [S_D_W-1:0]  s_d;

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

    // 输入记录：tag(32) ku(3) kv(3) d_0_0_0(48) ... d_3_3_2(48)，字段都在字节边界上。
    // d[i][j][c] 的序号是 (i*4 + j)*3 + c，第 k 个 d 字段的 LSB = IN_D_0_0_0_LSB - 48*k。
    assign s_tag = src_data[IN_TAG_LSB +: 32];
    assign s_ku  = src_data[IN_KU_LSB +: 8];
    assign s_kv  = src_data[IN_KV_LSB +: 8];

    genvar gk;
    generate
        for (gk = 0; gk < 48; gk++) begin : g_s_d
            assign s_d[gk*DREG +: DREG] =
                src_data[IN_D_0_0_0_LSB - gk*DREG +: DREG];
        end
    endgenerate

    sru_fd_dicer dut (
        .clk     (clk),
        .rst     (rst),
        .s_valid (src_valid),
        .s_ready (src_ready),
        .s_tag   (s_tag),
        .s_ku    (s_ku),
        .s_kv    (s_kv),
        .s_d     (s_d),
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
    // 字段按字节符号扩展（tools/rtl/vec.py 的格式定义），填充位与补齐位填 0。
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
