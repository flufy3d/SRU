`default_nettype none
// 沿法线位移单元 sru_displace 的测试平台顶层。
//
// 一路输入流 in（每拍一条顶点）：x/y/d（40 位有符号）、nx/ny/nz（16 位有符号 Q1.14）、
// code（8 位）、step（8 位有符号，Q16 米 / 码值）、en（1 位）、user（8 位）。
// 一路输出流 out：x/y/d（40 位有符号）与 user（8 位），顺序与输入相同。
// 记录格式与位宽见 tools/rtl/vec.py，*_vec.svh 由仿真入口生成。
//
// 输入向量保证位移后仍在 40 位内，所以 err_range 不应置位：一旦置位就 $fatal，
// 免得粘滞错误标志被悄悄忽略。
// 随机空拍 / 反压由 vec_source / vec_sink 的 +bp 做（+seed 同）；时钟、复位、
// 看门狗用 tb_clkrst。
`include "in_vec.svh"
`include "out_vec.svh"

module tb_displace;

    logic            clk;
    logic            rst;
    longint unsigned cycle;

    tb_clkrst u_clkrst (
        .clk   (clk),
        .rst   (rst),
        .cycle (cycle)
    );

    // ---- 输入流 ----
    logic              src_valid;
    logic              src_ready;
    logic [IN_RW-1:0]  src_data;
    logic              src_done;

    vec_source #(.RB(IN_RB), .ARG("in"), .SALT(0)) src (
        .clk   (clk),
        .rst   (rst),
        .valid (src_valid),
        .ready (src_ready),
        .data  (src_data),
        .done  (src_done)
    );

    logic signed [39:0] s_x, s_y, s_d;
    logic signed [15:0] s_nx, s_ny, s_nz;
    logic [7:0]         s_code;
    logic signed [7:0]  s_step;
    logic               s_en;
    logic [7:0]         s_user;

    assign s_x    = src_data[IN_X_LSB    +: IN_X_W];
    assign s_y    = src_data[IN_Y_LSB    +: IN_Y_W];
    assign s_d    = src_data[IN_D_LSB    +: IN_D_W];
    assign s_nx   = src_data[IN_NX_LSB   +: IN_NX_W];
    assign s_ny   = src_data[IN_NY_LSB   +: IN_NY_W];
    assign s_nz   = src_data[IN_NZ_LSB   +: IN_NZ_W];
    assign s_code = src_data[IN_CODE_LSB +: IN_CODE_W];
    assign s_step = src_data[IN_STEP_LSB +: IN_STEP_W];
    assign s_en   = src_data[IN_EN_LSB   +: IN_EN_W];
    assign s_user = src_data[IN_USER_LSB +: IN_USER_W];

    // ---- 被测模块 ----
    logic               m_valid, m_ready;
    logic signed [39:0] m_x, m_y, m_d;
    logic [7:0]         m_user;
    logic               err_range;

    sru_displace #(.XW(40), .DW(40), .SW(8), .UW(8)) dut (
        .clk       (clk),
        .rst       (rst),
        .s_valid   (src_valid),
        .s_ready   (src_ready),
        .s_x       (s_x),
        .s_y       (s_y),
        .s_d       (s_d),
        .s_nx      (s_nx),
        .s_ny      (s_ny),
        .s_nz      (s_nz),
        .s_code    (s_code),
        .s_step    (s_step),
        .s_en      (s_en),
        .s_user    (s_user),
        .m_valid   (m_valid),
        .m_ready   (m_ready),
        .m_x       (m_x),
        .m_y       (m_y),
        .m_d       (m_d),
        .m_user    (m_user),
        .err_range (err_range)
    );

    // ---- 输出流 ----
    logic              snk_valid;
    logic              snk_ready;
    logic [OUT_RW-1:0] snk_data;
    logic              snk_done;
    longint unsigned   sink_count;

    always_comb begin
        snk_data = '0;
        snk_data[OUT_X_LSB    +: OUT_X_W]    = m_x;
        snk_data[OUT_Y_LSB    +: OUT_Y_W]    = m_y;
        snk_data[OUT_D_LSB    +: OUT_D_W]    = m_d;
        snk_data[OUT_USER_LSB +: OUT_USER_W] = m_user;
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

    // 正式数据下位移后仍在 40 位内：粘滞错误标志一旦置位就是设计或向量出错。
    always_ff @(posedge clk) begin
        if (!rst && err_range) begin
            $display("TB_DISP_ERR_RANGE cycle=%0d", cycle);
            $fatal(1);
        end
    end

    initial begin
        wait (rst == 1'b0);
        repeat (2) @(posedge clk);
        do @(posedge clk); while (!(src_done && snk_done && !m_valid));
        repeat (10) @(posedge clk);
        sink.close();
        $display("TB_DONE records=%0d cycles=%0d", sink_count, cycle);
        $finish;
    end

endmodule
`default_nettype wire
