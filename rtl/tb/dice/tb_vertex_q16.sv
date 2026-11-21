`default_nettype none
// 采样点截短单元 sru_vertex_q16 的测试平台顶层。
// 两路输入流：cfg（1 条：bspline 1 位，先锁存到寄存器）和 in（tag 32 位无符号、ku/kv 3 位、
// ox/oy/oz 与 px/py/pz 都是 48 位有符号）。一路输出流 out（tag 32 位无符号、
// x_q/y_q/d_q 40 位有符号）。记录的排法与位宽见 tools/rtl/vec.py，*_vec.svh 由仿真入口生成。
// 结束条件：两个源与接收端都 done 之后再等 200 拍，关输出文件，打印 TB_DONE。
`include "cfg_vec.svh"
`include "in_vec.svh"
`include "out_vec.svh"

module tb_vertex_q16;

    logic              clk;
    logic              rst;
    longint unsigned   cycle;

    // cfg 流
    logic              cfg_valid;
    logic              cfg_ready;
    logic [CFG_RW-1:0] cfg_data;
    logic              cfg_done;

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
    logic              cfg_bspline;

    logic              s_valid;
    logic              s_ready;
    logic [31:0]       s_tag;
    logic [2:0]        s_ku;
    logic [2:0]        s_kv;
    logic [3*48-1:0]   s_origin;
    logic [3*48-1:0]   s_pos;

    logic              m_valid;
    logic              m_ready;
    logic [31:0]       m_tag;
    logic signed [39:0] m_x_q;
    logic signed [39:0] m_y_q;
    logic signed [39:0] m_d_q;

    logic              run;      // cfg 到齐后才放行 in 流

    tb_clkrst u_clkrst (
        .clk   (clk),
        .rst   (rst),
        .cycle (cycle)
    );

    // ---- cfg 流：1 条记录，收到就锁存 ----
    vec_source #(.RB(CFG_RB), .ARG("cfg"), .SALT(4)) cfg_src (
        .clk   (clk),
        .rst   (rst),
        .valid (cfg_valid),
        .ready (cfg_ready),
        .data  (cfg_data),
        .done  (cfg_done)
    );

    assign cfg_ready = 1'b1;

    always_ff @(posedge clk) begin
        if (rst) begin
            cfg_bspline <= 1'b0;
        end else if (cfg_valid) begin
            cfg_bspline <= cfg_data[CFG_BSPLINE_LSB +: 1];
        end
    end

    // ---- 数据流：cfg 到齐之前不放行（valid 压 0、ready 压 0，源会保持第一条记录） ----
    vec_source #(.RB(IN_RB), .ARG("in"), .SALT(0)) src (
        .clk   (clk),
        .rst   (rst),
        .valid (src_valid),
        .ready (src_ready),
        .data  (src_data),
        .done  (src_done)
    );

    assign s_valid        = src_valid && run;
    assign src_ready      = s_ready && run;
    assign s_tag          = src_data[IN_TAG_LSB +: 32];
    assign s_ku           = src_data[IN_KU_LSB +: 3];
    assign s_kv           = src_data[IN_KV_LSB +: 3];
    assign s_origin[ 0 +: 48] = src_data[IN_OX_LSB +: 48];
    assign s_origin[48 +: 48] = src_data[IN_OY_LSB +: 48];
    assign s_origin[96 +: 48] = src_data[IN_OZ_LSB +: 48];
    assign s_pos[ 0 +: 48]    = src_data[IN_PX_LSB +: 48];
    assign s_pos[48 +: 48]    = src_data[IN_PY_LSB +: 48];
    assign s_pos[96 +: 48]    = src_data[IN_PZ_LSB +: 48];

    always_ff @(posedge clk) begin
        if (rst) begin
            run <= 1'b0;
        end else if (cfg_done) begin
            run <= 1'b1;
        end
    end

    sru_vertex_q16 #(.TW(32)) dut (
        .clk         (clk),
        .rst         (rst),
        .cfg_bspline (cfg_bspline),
        .s_valid     (s_valid),
        .s_ready     (s_ready),
        .s_tag       (s_tag),
        .s_ku        (s_ku),
        .s_kv        (s_kv),
        .s_origin    (s_origin),
        .s_pos       (s_pos),
        .m_valid     (m_valid),
        .m_ready     (m_ready),
        .m_tag       (m_tag),
        .m_x_q       (m_x_q),
        .m_y_q       (m_y_q),
        .m_d_q       (m_d_q)
    );

    // 输出记录：tag(32) x_q(40 有符号) y_q(40 有符号) d_q(40 有符号)，不足一字节的字段在
    // 字节槽里右对齐。
    always_comb begin
        snk_data = '0;
        snk_data[OUT_TAG_LSB +: 32] = m_tag;
        snk_data[OUT_X_Q_LSB +: 40] = m_x_q;
        snk_data[OUT_Y_Q_LSB +: 40] = m_y_q;
        snk_data[OUT_D_Q_LSB +: 40] = m_d_q;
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
        wait (cfg_done && src_done && snk_done);
        repeat (200) @(posedge clk);
        sink.close();
        $display("TB_DONE records=%0d cycles=%0d", sink_count, cycle);
        $finish;
    end

endmodule
`default_nettype wire
