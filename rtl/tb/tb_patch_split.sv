`default_nettype none
// 自适应拆分控制器 sru_patch_split 的测试平台顶层。
// 三路输入流：lut（256 项倒数查找表，先写进 DUT 的查找表写口）、cam（1 条相机参数 + g_q4，
// 锁存到寄存器）、in（pid 14 位无符号 + 48 个 48 位有符号控制点 p_{a}_{b}_{c}）。
// 一路输出流 out（pid 14、su/sv 4、iu/iv 8、ku/kv 3 都无符号，ox/oy/oz 与 48 个
// r_{a}_{b}_{c} 是 48 位有符号）。记录的排法与位宽见 tools/rtl/vec.py，*_vec.svh 由仿真入口生成。
// 结束条件：三个源与接收端都 done 之后再等 200 拍，关输出文件；先查 err_overflow
// （栈溢出是设计错误），再打印 TB_STAT max_stack=<运行中栈的最大深度>，最后打印 TB_DONE。

`include "lut_vec.svh"
`include "cam_vec.svh"
`include "in_vec.svh"
`include "out_vec.svh"

// 控制点按 DUT 的排法拼进 s_ctrl：p[a][b][c] 在 [((a*4+b)*3+c)*CW +: CW]。
`define PS_CTRL(a, b, c) \
    assign s_ctrl[(((a)*4 + (b))*3 + (c))*48 +: 48] = \
        src_data[IN_P_``a``_``b``_``c``_LSB +: 48];

module tb_patch_split;

    localparam int TW = 32;
    localparam int CW = 48;

    logic              clk;
    logic              rst;
    longint unsigned   cycle;

    // lut 流
    logic              lut_valid;
    logic              lut_ready;
    logic [LUT_RW-1:0] lut_data;
    logic              lut_done;

    // cam 流
    logic              cam_valid;
    logic              cam_ready;
    logic [CAM_RW-1:0] cam_data;
    logic              cam_done;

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
    logic              lut_we;
    logic [7:0]        lut_addr;
    logic [9:0]        lut_wdata;

    logic [15:0]       cam_focal;
    logic [31:0]       cam_near16;
    logic [11:0]       cam_width;
    logic [11:0]       cam_height;
    logic [7:0]        cfg_g_q4;

    logic              s_valid;
    logic              s_ready;
    logic [13:0]       s_pid;
    logic [48*CW-1:0]  s_ctrl;

    logic              m_valid;
    logic              m_ready;
    logic [13:0]       m_pid;
    logic [3:0]        m_su;
    logic [3:0]        m_sv;
    logic [7:0]        m_iu;
    logic [7:0]        m_iv;
    logic [2:0]        m_ku;
    logic [2:0]        m_kv;
    logic [3*CW-1:0]   m_origin;
    logic [48*CW-1:0]  m_rel;

    logic              err_overflow;

    logic              run;      // 查找表与相机参数都到齐后才放行 in 流

    longint unsigned   max_stack;   // 运行中栈的最大深度（层次引用读 DUT 的 sp）

    tb_clkrst u_clkrst (
        .clk   (clk),
        .rst   (rst),
        .cycle (cycle)
    );

    // ---- 查找表流：写口不会反压，valid 即写 ----
    vec_source #(.RB(LUT_RB), .ARG("lut"), .SALT(2)) lut_src (
        .clk   (clk),
        .rst   (rst),
        .valid (lut_valid),
        .ready (lut_ready),
        .data  (lut_data),
        .done  (lut_done)
    );

    assign lut_ready = 1'b1;
    assign lut_we    = lut_valid;
    assign lut_addr  = lut_data[LUT_ADDR_LSB +: LUT_ADDR_W];
    assign lut_wdata = lut_data[LUT_DATA_LSB +: LUT_DATA_W];

    // ---- 相机流：1 条记录，收到就锁存 ----
    vec_source #(.RB(CAM_RB), .ARG("cam"), .SALT(3)) cam_src (
        .clk   (clk),
        .rst   (rst),
        .valid (cam_valid),
        .ready (cam_ready),
        .data  (cam_data),
        .done  (cam_done)
    );

    assign cam_ready = 1'b1;

    always_ff @(posedge clk) begin
        if (rst) begin
            cam_focal  <= 16'd0;
            cam_near16 <= 32'd0;
            cam_width  <= 12'd0;
            cam_height <= 12'd0;
            cfg_g_q4   <= 8'd0;
        end else if (cam_valid) begin
            cam_focal  <= cam_data[CAM_FOCAL_LSB   +: CAM_FOCAL_W];
            cam_near16 <= cam_data[CAM_NEAR16_LSB  +: CAM_NEAR16_W];
            cam_width  <= cam_data[CAM_WIDTH_LSB   +: CAM_WIDTH_W];
            cam_height <= cam_data[CAM_HEIGHT_LSB  +: CAM_HEIGHT_W];
            cfg_g_q4   <= cam_data[CAM_G_Q4_LSB    +: CAM_G_Q4_W];
        end
    end

    // ---- 数据流：run 之前不放行（valid 压 0、ready 压 0，源会保持第一条记录） ----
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
    assign s_pid     = src_data[IN_PID_LSB +: 14];

    `PS_CTRL(0, 0, 0)
    `PS_CTRL(0, 0, 1)
    `PS_CTRL(0, 0, 2)
    `PS_CTRL(0, 1, 0)
    `PS_CTRL(0, 1, 1)
    `PS_CTRL(0, 1, 2)
    `PS_CTRL(0, 2, 0)
    `PS_CTRL(0, 2, 1)
    `PS_CTRL(0, 2, 2)
    `PS_CTRL(0, 3, 0)
    `PS_CTRL(0, 3, 1)
    `PS_CTRL(0, 3, 2)
    `PS_CTRL(1, 0, 0)
    `PS_CTRL(1, 0, 1)
    `PS_CTRL(1, 0, 2)
    `PS_CTRL(1, 1, 0)
    `PS_CTRL(1, 1, 1)
    `PS_CTRL(1, 1, 2)
    `PS_CTRL(1, 2, 0)
    `PS_CTRL(1, 2, 1)
    `PS_CTRL(1, 2, 2)
    `PS_CTRL(1, 3, 0)
    `PS_CTRL(1, 3, 1)
    `PS_CTRL(1, 3, 2)
    `PS_CTRL(2, 0, 0)
    `PS_CTRL(2, 0, 1)
    `PS_CTRL(2, 0, 2)
    `PS_CTRL(2, 1, 0)
    `PS_CTRL(2, 1, 1)
    `PS_CTRL(2, 1, 2)
    `PS_CTRL(2, 2, 0)
    `PS_CTRL(2, 2, 1)
    `PS_CTRL(2, 2, 2)
    `PS_CTRL(2, 3, 0)
    `PS_CTRL(2, 3, 1)
    `PS_CTRL(2, 3, 2)
    `PS_CTRL(3, 0, 0)
    `PS_CTRL(3, 0, 1)
    `PS_CTRL(3, 0, 2)
    `PS_CTRL(3, 1, 0)
    `PS_CTRL(3, 1, 1)
    `PS_CTRL(3, 1, 2)
    `PS_CTRL(3, 2, 0)
    `PS_CTRL(3, 2, 1)
    `PS_CTRL(3, 2, 2)
    `PS_CTRL(3, 3, 0)
    `PS_CTRL(3, 3, 1)
    `PS_CTRL(3, 3, 2)

    always_ff @(posedge clk) begin
        if (rst) begin
            run <= 1'b0;
        end else if (lut_done && cam_done) begin
            run <= 1'b1;
        end
    end

    sru_patch_split #(.CW(CW)) dut (
        .clk          (clk),
        .rst          (rst),
        .lut_we       (lut_we),
        .lut_addr     (lut_addr),
        .lut_wdata    (lut_wdata),
        .cam_focal    (cam_focal),
        .cam_near16   (cam_near16),
        .cam_width    (cam_width),
        .cam_height   (cam_height),
        .cfg_g_q4     (cfg_g_q4),
        .s_valid      (s_valid),
        .s_ready      (s_ready),
        .s_pid        (s_pid),
        .s_ctrl       (s_ctrl),
        .m_valid      (m_valid),
        .m_ready      (m_ready),
        .m_pid        (m_pid),
        .m_su         (m_su),
        .m_sv         (m_sv),
        .m_iu         (m_iu),
        .m_iv         (m_iv),
        .m_ku         (m_ku),
        .m_kv         (m_kv),
        .m_origin     (m_origin),
        .m_rel        (m_rel),
        .busy         (),
        .err_overflow (err_overflow)
    );

    // 输出记录：pid(14) su(4) sv(4) iu(8) iv(8) ku(3) kv(3) ox/oy/oz(48 有符号)
    // r_0_0_0 .. r_3_3_2(48 有符号)。不足一字节的字段在字节槽里右对齐。
    always_comb begin
        snk_data = '0;
        snk_data[OUT_PID_LSB +: 16] = {2'd0, m_pid};
        snk_data[OUT_SU_LSB  +: 8]  = {4'd0, m_su};
        snk_data[OUT_SV_LSB  +: 8]  = {4'd0, m_sv};
        snk_data[OUT_IU_LSB  +: 8]  = m_iu;
        snk_data[OUT_IV_LSB  +: 8]  = m_iv;
        snk_data[OUT_KU_LSB  +: 8]  = {5'd0, m_ku};
        snk_data[OUT_KV_LSB  +: 8]  = {5'd0, m_kv};
        snk_data[OUT_OX_LSB  +: 48] = m_origin[0*CW +: CW];
        snk_data[OUT_OY_LSB  +: 48] = m_origin[1*CW +: CW];
        snk_data[OUT_OZ_LSB  +: 48] = m_origin[2*CW +: CW];
        for (int k = 0; k < 48; k++) begin
            snk_data[OUT_R_0_0_0_LSB - k*48 +: 48] = m_rel[k*48 +: 48];
        end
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

    // 运行中栈深的最大值（层次引用读 DUT 的栈指针）。
    always_ff @(posedge clk) begin
        if (rst) begin
            max_stack <= 0;
        end else if (longint'(dut.sp) > max_stack) begin
            max_stack <= longint'(dut.sp);
        end
    end

    initial begin
        wait (lut_done && cam_done && src_done && snk_done);
        repeat (200) @(posedge clk);
        sink.close();
        if (err_overflow) begin
            $display("TB_STACK_OVERFLOW");
            $fatal(1);
        end
        $display("TB_STAT max_stack=%0d", max_stack);
        $display("TB_DONE records=%0d cycles=%0d", sink_count, cycle);
        $finish;
    end

endmodule

`undef PS_CTRL
`default_nettype wire
