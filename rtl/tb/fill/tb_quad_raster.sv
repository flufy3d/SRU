`default_nettype none
// 微四边形覆盖单元 sru_quad_raster 的测试平台顶层。
//
// 两路输入流：cam（1 条：width 12、height 12，锁存到寄存器）与 in（每个四边形一条：
// seam 1、sub 20、local 12 都无符号，keep 1，pad 4，x0..x3 / y0..y3 各 20 位有符号）。
// 一路输出流 out（seam 1、sub 20、local 12、py 12、px 12，都无符号）。DUT 的 tag =
// {seam, sub, local}，共 1 + 20 + 12 = 33 位，所以这里用 TW = 33 实例化（模块默认 32）。
// 记录的排法与位宽见 tools/rtl/vec.py，*_vec.svh 由仿真入口生成。
//
// 边函数值与 s1 / s2 这一级不比较：金模型没有单独导出它们，它们在下一个任务里通过
// 插值结果间接验证。m_qlast 也不在流里，只统计它的脉冲数（TB_STAT qlasts=...），
// 一个四边形恰好一个。
//
// 时钟、复位、周期计数和超时看门狗没有用 tb_clkrst：本用例扫过的候选像素数超过
// 2,000,000（800x600、g=4 像素的近距离茶壶），tb_clkrst 的默认 2M 拍会误报
// TB_TIMEOUT，而 tools/rtl_sim.py 不传 +timeout。这里的语义与 tb_clkrst 相同
// （10 ns 周期、rst 高 8 拍后在 negedge 释放、cycle 从复位释放起计数），默认上限
// 10,000,000 拍，可用 +timeout=<拍数> 覆盖。
//
// 结束条件：cam / in 两个源与接收端都 done 之后再等 200 拍，关输出文件，打印
// TB_STAT 与 TB_DONE。

`include "cam_vec.svh"
`include "in_vec.svh"
`include "out_vec.svh"

module tb_quad_raster;

    localparam int TW = 33;
    localparam int XW = 20;
    localparam int EW = 44;

    localparam int HALF_NS    = 5;
    localparam int RST_CYCLES = 8;

    logic              clk;
    logic              rst;
    longint unsigned   cycle;
    longint unsigned   timeout;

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
    longint unsigned   qlast_count;

    // DUT 端口
    logic [11:0]       cam_width;
    logic [11:0]       cam_height;

    logic              s_valid;
    logic              s_ready;
    logic [TW-1:0]     s_tag;
    logic              s_keep;
    logic [3:0]        s_pad;
    logic [4*XW-1:0]   s_x;
    logic [4*XW-1:0]   s_y;

    logic              m_valid;
    logic              m_ready;
    logic [TW-1:0]     m_tag;
    logic [11:0]       m_px;
    logic [11:0]       m_py;
    logic              m_t1;
    logic signed [1:0] m_s1;
    logic signed [1:0] m_s2;
    logic signed [EW-1:0] m_e01;
    logic signed [EW-1:0] m_e12;
    logic signed [EW-1:0] m_e23;
    logic signed [EW-1:0] m_e30;
    logic signed [EW-1:0] m_ed;
    logic              m_qlast;

    logic              run;      // cam 到了之后才放行 in 流

    // ---- 时钟 / 复位 / 周期 / 看门狗 ----
    initial begin
        clk = 1'b0;
        forever #(HALF_NS) clk = ~clk;
    end

    initial begin
        rst = 1'b1;
        repeat (RST_CYCLES) @(negedge clk);
        rst = 1'b0;
    end

    initial begin
        timeout = 64'd10_000_000;
        void'($value$plusargs("timeout=%d", timeout));
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            cycle <= 64'd0;
        end else begin
            cycle <= cycle + 64'd1;
            if (cycle >= timeout) begin
                $display("TB_TIMEOUT cycle=%0d", cycle);
                $fatal(1);
            end
        end
    end

    // ---- cam 流：1 条记录，收到就锁存 ----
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
            cam_width  <= 12'd0;
            cam_height <= 12'd0;
        end else if (cam_valid) begin
            cam_width  <= cam_data[CAM_WIDTH_LSB  +: 12];
            cam_height <= cam_data[CAM_HEIGHT_LSB +: 12];
        end
    end

    // ---- 数据流：run 之前不放行 ----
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

    assign s_tag  = {src_data[IN_SEAM_LSB  +: 1],
                     src_data[IN_SUB_LSB   +: 20],
                     src_data[IN_LOCAL_LSB +: 12]};
    assign s_keep = src_data[IN_KEEP_LSB +: 1];
    assign s_pad  = src_data[IN_PAD_LSB  +: 4];

    assign s_x[0*XW +: XW] = src_data[IN_X0_LSB +: XW];
    assign s_x[1*XW +: XW] = src_data[IN_X1_LSB +: XW];
    assign s_x[2*XW +: XW] = src_data[IN_X2_LSB +: XW];
    assign s_x[3*XW +: XW] = src_data[IN_X3_LSB +: XW];
    assign s_y[0*XW +: XW] = src_data[IN_Y0_LSB +: XW];
    assign s_y[1*XW +: XW] = src_data[IN_Y1_LSB +: XW];
    assign s_y[2*XW +: XW] = src_data[IN_Y2_LSB +: XW];
    assign s_y[3*XW +: XW] = src_data[IN_Y3_LSB +: XW];

    always_ff @(posedge clk) begin
        if (rst) begin
            run <= 1'b0;
        end else if (cam_done) begin
            run <= 1'b1;
        end
    end

    sru_quad_raster #(.TW(TW), .XW(XW), .EW(EW)) dut (
        .clk        (clk),
        .rst        (rst),
        .cam_width  (cam_width),
        .cam_height (cam_height),
        .s_valid    (s_valid),
        .s_ready    (s_ready),
        .s_tag      (s_tag),
        .s_keep     (s_keep),
        .s_pad      (s_pad),
        .s_x        (s_x),
        .s_y        (s_y),
        .m_valid    (m_valid),
        .m_ready    (m_ready),
        .m_tag      (m_tag),
        .m_px       (m_px),
        .m_py       (m_py),
        .m_t1       (m_t1),
        .m_s1       (m_s1),
        .m_s2       (m_s2),
        .m_e01      (m_e01),
        .m_e12      (m_e12),
        .m_e23      (m_e23),
        .m_e30      (m_e30),
        .m_ed       (m_ed),
        .m_qlast    (m_qlast)
    );

    // 输出记录：seam(1) sub(20) local(12) py(12) px(12)，不足一字节的字段在字节槽里右对齐。
    // tag 的排法 {seam, sub, local}：m_tag[32] = seam，[31:12] = sub，[11:0] = local。
    always_comb begin
        snk_data = '0;
        snk_data[OUT_SEAM_LSB  +: 8]  = {7'd0, m_tag[32]};
        snk_data[OUT_SUB_LSB   +: 24] = {4'd0, m_tag[31:12]};
        snk_data[OUT_LOCAL_LSB +: 16] = {4'd0, m_tag[11:0]};
        snk_data[OUT_PY_LSB    +: 16] = {4'd0, m_py};
        snk_data[OUT_PX_LSB    +: 16] = {4'd0, m_px};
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

    // 每个四边形恰好一个 qlast
    always_ff @(posedge clk) begin
        if (rst) begin
            qlast_count <= 0;
        end else if (m_valid && m_ready && m_qlast) begin
            qlast_count <= qlast_count + 1;
        end
    end

    initial begin
        // 结束条件不看接收端的 count：DUT 少发记录时（覆盖判定错），snk_done 永远
        // 不拉高，那样只会报 TB_TIMEOUT；这里等输入源发完且 DUT 回到空闲（s_ready
        // 为高，输出已全部排空），再交给比较器报条数不同。
        wait (cam_done && src_done);
        wait (s_ready);
        repeat (200) @(posedge clk);
        sink.close();
        $display("TB_STAT qlasts=%0d", qlast_count);
        $display("TB_DONE records=%0d cycles=%0d", sink_count, cycle);
        $finish;
    end

endmodule
`default_nettype wire
