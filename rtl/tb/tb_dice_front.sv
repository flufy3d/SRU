`default_nettype none
// 切分前端顶层 `sru_dice_front` 的测试平台。
// 三路输入流：lut（256 项倒数查找表，写进 DUT 的查找表写口）、cam（1 条相机参数 + g_q4 +
// bspline，锁存到寄存器）、in（pid 14 位无符号 + 48 个 32 位有符号视图空间控制点 p_{a}_{b}_{c}）。
// 一路输出流 out：每个采样点一条（pid 14、su/sv 4、iu/iv 8、ku/kv 3、ju/jv 5、last 1 都无符号，
// ox/oy/oz 与 px/py/pz 是 48 位有符号，两个切向量 dux..dvz 是 52 位有符号）。
// 记录的排法与位宽见 tools/rtl/vec.py，*_vec.svh 由仿真入口生成。
// 结束条件：三路源与接收端都 done 之后再等 200 拍，关输出文件；先查 err_overflow
// （拆分控制器的栈溢出是设计错误），再打印 TB_STAT max_stack=<拆分栈运行中的最大深度>，
// 最后打印 TB_DONE。

`include "lut_vec.svh"
`include "cam_vec.svh"
`include "in_vec.svh"
`include "out_vec.svh"

// 控制点按 DUT 的排法拼进 s_p：p[a][b][c] 在 [((a*4+b)*3+c)*32 +: 32]。
`define DF_CTRL(a, b, c) \
    assign s_p[(((a)*4 + (b))*3 + (c))*32 +: 32] = \
        src_data[IN_P_``a``_``b``_``c``_LSB +: 32];

module tb_dice_front;

    localparam int DREG = 48;          // DICER_REG_BITS
    localparam int TANW = 52;          // DICER_TAN_BITS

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
    logic              cfg_bspline;

    logic              s_valid;
    logic              s_ready;
    logic [13:0]       s_pid;
    logic [48*32-1:0]  s_p;

    logic              m_valid;
    logic              m_ready;
    logic [13:0]       m_pid;
    logic [3:0]        m_su;
    logic [3:0]        m_sv;
    logic [7:0]        m_iu;
    logic [7:0]        m_iv;
    logic [2:0]        m_ku;
    logic [2:0]        m_kv;
    logic [4:0]        m_ju;
    logic [4:0]        m_jv;
    logic              m_last;
    logic [3*DREG-1:0] m_origin;
    logic [3*DREG-1:0] m_pos;
    logic [3*TANW-1:0] m_du;
    logic [3*TANW-1:0] m_dv;

    logic              err_overflow;

    logic              run;          // 查找表与相机参数都到齐后才放行 in 流

    longint unsigned   max_stack;    // 拆分栈运行中的最大深度（层次引用读 DUT 的 sp）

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
            cam_focal   <= 16'd0;
            cam_near16  <= 32'd0;
            cam_width   <= 12'd0;
            cam_height  <= 12'd0;
            cfg_g_q4    <= 8'd0;
            cfg_bspline <= 1'b0;
        end else if (cam_valid) begin
            cam_focal   <= cam_data[CAM_FOCAL_LSB   +: CAM_FOCAL_W];
            cam_near16  <= cam_data[CAM_NEAR16_LSB  +: CAM_NEAR16_W];
            cam_width   <= cam_data[CAM_WIDTH_LSB   +: CAM_WIDTH_W];
            cam_height  <= cam_data[CAM_HEIGHT_LSB  +: CAM_HEIGHT_W];
            cfg_g_q4    <= cam_data[CAM_G_Q4_LSB    +: CAM_G_Q4_W];
            cfg_bspline <= cam_data[CAM_BSPLINE_LSB +: CAM_BSPLINE_W];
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

    `DF_CTRL(0, 0, 0)
    `DF_CTRL(0, 0, 1)
    `DF_CTRL(0, 0, 2)
    `DF_CTRL(0, 1, 0)
    `DF_CTRL(0, 1, 1)
    `DF_CTRL(0, 1, 2)
    `DF_CTRL(0, 2, 0)
    `DF_CTRL(0, 2, 1)
    `DF_CTRL(0, 2, 2)
    `DF_CTRL(0, 3, 0)
    `DF_CTRL(0, 3, 1)
    `DF_CTRL(0, 3, 2)
    `DF_CTRL(1, 0, 0)
    `DF_CTRL(1, 0, 1)
    `DF_CTRL(1, 0, 2)
    `DF_CTRL(1, 1, 0)
    `DF_CTRL(1, 1, 1)
    `DF_CTRL(1, 1, 2)
    `DF_CTRL(1, 2, 0)
    `DF_CTRL(1, 2, 1)
    `DF_CTRL(1, 2, 2)
    `DF_CTRL(1, 3, 0)
    `DF_CTRL(1, 3, 1)
    `DF_CTRL(1, 3, 2)
    `DF_CTRL(2, 0, 0)
    `DF_CTRL(2, 0, 1)
    `DF_CTRL(2, 0, 2)
    `DF_CTRL(2, 1, 0)
    `DF_CTRL(2, 1, 1)
    `DF_CTRL(2, 1, 2)
    `DF_CTRL(2, 2, 0)
    `DF_CTRL(2, 2, 1)
    `DF_CTRL(2, 2, 2)
    `DF_CTRL(2, 3, 0)
    `DF_CTRL(2, 3, 1)
    `DF_CTRL(2, 3, 2)
    `DF_CTRL(3, 0, 0)
    `DF_CTRL(3, 0, 1)
    `DF_CTRL(3, 0, 2)
    `DF_CTRL(3, 1, 0)
    `DF_CTRL(3, 1, 1)
    `DF_CTRL(3, 1, 2)
    `DF_CTRL(3, 2, 0)
    `DF_CTRL(3, 2, 1)
    `DF_CTRL(3, 2, 2)
    `DF_CTRL(3, 3, 0)
    `DF_CTRL(3, 3, 1)
    `DF_CTRL(3, 3, 2)

    always_ff @(posedge clk) begin
        if (rst) begin
            run <= 1'b0;
        end else if (lut_done && cam_done) begin
            run <= 1'b1;
        end
    end

    sru_dice_front dut (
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
        .cfg_bspline  (cfg_bspline),
        .s_valid      (s_valid),
        .s_ready      (s_ready),
        .s_pid        (s_pid),
        .s_p          (s_p),
        .m_valid      (m_valid),
        .m_ready      (m_ready),
        .m_pid        (m_pid),
        .m_su         (m_su),
        .m_sv         (m_sv),
        .m_iu         (m_iu),
        .m_iv         (m_iv),
        .m_ku         (m_ku),
        .m_kv         (m_kv),
        .m_ju         (m_ju),
        .m_jv         (m_jv),
        .m_last       (m_last),
        .m_origin     (m_origin),
        .m_pos        (m_pos),
        .m_du         (m_du),
        .m_dv         (m_dv),
        .err_overflow (err_overflow)
    );

    // 输出记录：pid(14) su(4) sv(4) iu(8) iv(8) ku(3) kv(3) ju(5) jv(5) last(1)
    // ox/oy/oz(48 有符号) px/py/pz(48 有符号) dux..dvz(52 有符号)。
    // 不足一字节的字段在字节槽里右对齐；48 位字段正好 6 字节；52 位字段占 7 字节，
    // 高 4 位补符号位（与 vec.py 的符号扩展一致）。
    always_comb begin
        snk_data = '0;
        snk_data[OUT_PID_LSB  +: 16] = {2'd0, m_pid};
        snk_data[OUT_SU_LSB   +: 8]  = {4'd0, m_su};
        snk_data[OUT_SV_LSB   +: 8]  = {4'd0, m_sv};
        snk_data[OUT_IU_LSB   +: 8]  = m_iu;
        snk_data[OUT_IV_LSB   +: 8]  = m_iv;
        snk_data[OUT_KU_LSB   +: 8]  = {5'd0, m_ku};
        snk_data[OUT_KV_LSB   +: 8]  = {5'd0, m_kv};
        snk_data[OUT_JU_LSB   +: 8]  = {3'd0, m_ju};
        snk_data[OUT_JV_LSB   +: 8]  = {3'd0, m_jv};
        snk_data[OUT_LAST_LSB +: 8]  = {7'd0, m_last};
        snk_data[OUT_OX_LSB   +: 48] = m_origin[47:0];
        snk_data[OUT_OY_LSB   +: 48] = m_origin[95:48];
        snk_data[OUT_OZ_LSB   +: 48] = m_origin[143:96];
        snk_data[OUT_PX_LSB   +: 48] = m_pos[47:0];
        snk_data[OUT_PY_LSB   +: 48] = m_pos[95:48];
        snk_data[OUT_PZ_LSB   +: 48] = m_pos[143:96];
        snk_data[OUT_DUX_LSB  +: 56] = {{4{m_du[51]}},  m_du[51:0]};
        snk_data[OUT_DUY_LSB  +: 56] = {{4{m_du[103]}}, m_du[103:52]};
        snk_data[OUT_DUZ_LSB  +: 56] = {{4{m_du[155]}}, m_du[155:104]};
        snk_data[OUT_DVX_LSB  +: 56] = {{4{m_dv[51]}},  m_dv[51:0]};
        snk_data[OUT_DVY_LSB  +: 56] = {{4{m_dv[103]}}, m_dv[103:52]};
        snk_data[OUT_DVZ_LSB  +: 56] = {{4{m_dv[155]}}, m_dv[155:104]};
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

    // 拆分栈运行中的最大深度（层次引用读拆分控制器的栈指针）。
    always_ff @(posedge clk) begin
        if (rst) begin
            max_stack <= 0;
        end else if (longint'(dut.u_split.sp) > max_stack) begin
            max_stack <= longint'(dut.u_split.sp);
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

`undef DF_CTRL
`default_nettype wire
