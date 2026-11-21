`default_nettype none
// 视图变换 sru_view_xform 的测试平台顶层。
// 两路输入流：view（1 条，12 个 32 位有符号矩阵元素 m_{i}_{j}）、in（tag 32 无符号、
// cx/cy/cz 各 20 位有符号）。view 源先全部收下并锁存，再放行 in 流。
// 一路输出流 out（tag、vx/vy/vz 各 32 位有符号）。向量记录格式见 tools/rtl/vec.py，
// *_vec.svh 由仿真入口生成。
// 结束条件：view、in 两个源与接收端都 done 后再等 200 拍，关输出文件，打印 TB_DONE。
`include "view_vec.svh"
`include "in_vec.svh"
`include "out_vec.svh"

module tb_view_xform;

    localparam int TW = 32;

    logic             clk;
    logic             rst;
    longint unsigned  cycle;

    // view 流
    logic              view_valid;
    logic              view_ready;
    logic [VIEW_RW-1:0] view_data;
    logic              view_done;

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
    logic [12*32-1:0] view_m_in;      // 由 view 记录拼出的矩阵
    logic [12*32-1:0] view_m_q;       // 锁存后的准静态矩阵
    logic             s_valid;
    logic             s_ready;
    logic [TW-1:0]    s_tag;
    logic [3*20-1:0]  s_c;
    logic             m_valid;
    logic             m_ready;
    logic [TW-1:0]    m_tag;
    logic [3*32-1:0]  m_v;

    logic             run;            // view 锁存完才放行 in 流

    tb_clkrst u_clkrst (
        .clk   (clk),
        .rst   (rst),
        .cycle (cycle)
    );

    // ---- view 流：1 条记录，收到就锁存 ----
    vec_source #(.RB(VIEW_RB), .ARG("view"), .SALT(3)) view_src (
        .clk   (clk),
        .rst   (rst),
        .valid (view_valid),
        .ready (view_ready),
        .data  (view_data),
        .done  (view_done)
    );

    assign view_ready = 1'b1;

    // m[i][j] 放在 view_m[(i*4 + j)*32 +: 32]：最高位是 m_2_3，最低位是 m_0_0。
    assign view_m_in = {
        view_data[VIEW_M_2_3_LSB +: 32], view_data[VIEW_M_2_2_LSB +: 32],
        view_data[VIEW_M_2_1_LSB +: 32], view_data[VIEW_M_2_0_LSB +: 32],
        view_data[VIEW_M_1_3_LSB +: 32], view_data[VIEW_M_1_2_LSB +: 32],
        view_data[VIEW_M_1_1_LSB +: 32], view_data[VIEW_M_1_0_LSB +: 32],
        view_data[VIEW_M_0_3_LSB +: 32], view_data[VIEW_M_0_2_LSB +: 32],
        view_data[VIEW_M_0_1_LSB +: 32], view_data[VIEW_M_0_0_LSB +: 32]
    };

    always_ff @(posedge clk) begin
        if (rst) begin
            view_m_q <= '0;
        end else if (view_valid) begin
            view_m_q <= view_m_in;
        end
    end

    // ---- in 流：view 到齐之前不放行（valid 压 0、ready 压 0，源会保持第一条记录） ----
    vec_source #(.RB(IN_RB), .ARG("in"), .SALT(0)) src (
        .clk   (clk),
        .rst   (rst),
        .valid (src_valid),
        .ready (src_ready),
        .data  (src_data),
        .done  (src_done)
    );

    assign s_valid   = src_valid && run;
    assign src_ready = s_ready && run;
    assign s_tag     = src_data[IN_TAG_LSB +: IN_TAG_W];
    assign s_c       = {src_data[IN_CZ_LSB +: IN_CZ_W],
                        src_data[IN_CY_LSB +: IN_CY_W],
                        src_data[IN_CX_LSB +: IN_CX_W]};

    always_ff @(posedge clk) begin
        if (rst) begin
            run <= 1'b0;
        end else if (view_done) begin
            run <= 1'b1;
        end
    end

    sru_view_xform #(.TW(TW)) dut (
        .clk     (clk),
        .rst     (rst),
        .view_m  (view_m_q),
        .s_valid (s_valid),
        .s_ready (s_ready),
        .s_tag   (s_tag),
        .s_c     (s_c),
        .m_valid (m_valid),
        .m_ready (m_ready),
        .m_tag   (m_tag),
        .m_v     (m_v)
    );

    // 输出记录：tag(32) vx(32) vy(32) vz(32)。
    always_comb begin
        snk_data = '0;
        snk_data[OUT_TAG_LSB +: OUT_TAG_W] = m_tag;
        snk_data[OUT_VX_LSB  +: OUT_VX_W]  = m_v[0  +: 32];
        snk_data[OUT_VY_LSB  +: OUT_VY_W]  = m_v[32 +: 32];
        snk_data[OUT_VZ_LSB  +: OUT_VZ_W]  = m_v[64 +: 32];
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
        wait (view_done && src_done && snk_done);
        repeat (200) @(posedge clk);
        sink.close();
        $display("TB_DONE records=%0d cycles=%0d", sink_count, cycle);
        $finish;
    end

endmodule
`default_nettype wire
