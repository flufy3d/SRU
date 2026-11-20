`default_nettype none
// 透视投影单元 sru_project 的测试平台顶层。
// 三路输入流：lut（256 项倒数查找表，先写进 DUT 的查找表写口）、cam（1 条相机参数，
// 锁存到相机寄存器）、in（tag/x/y/d）。lut 与 cam 都到齐之后才放行 in 流。
// 一路输出流 out（tag/px_sub/py_sub/valid/dvalid）。向量记录格式见 tools/rtl/vec.py，
// *_vec.svh 由仿真入口生成。
// 结束条件：lut、cam、in 三个源与接收端都 done 后再等 200 拍，关输出文件，打印 TB_DONE。
`include "lut_vec.svh"
`include "cam_vec.svh"
`include "in_vec.svh"
`include "out_vec.svh"

module tb_project;

    localparam int TW = 32;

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

    logic              s_valid;
    logic              s_ready;
    logic [TW-1:0]     s_tag;
    logic signed [63:0] s_x;
    logic signed [63:0] s_y;
    logic signed [63:0] s_d;

    logic              m_valid;
    logic              m_ready;
    logic [TW-1:0]     m_tag;
    logic signed [63:0] m_px_sub;
    logic signed [63:0] m_py_sub;
    logic              m_valid_px;
    logic              m_dvalid;

    logic              run;      // 查找表与相机参数都到齐后才放行 in 流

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
        end else if (cam_valid) begin
            cam_focal  <= cam_data[CAM_FOCAL_LSB  +: CAM_FOCAL_W];
            cam_near16 <= cam_data[CAM_NEAR16_LSB +: CAM_NEAR16_W];
            cam_width  <= cam_data[CAM_WIDTH_LSB  +: CAM_WIDTH_W];
            cam_height <= cam_data[CAM_HEIGHT_LSB +: CAM_HEIGHT_W];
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

    assign s_valid = src_valid && run;
    assign src_ready = s_ready && run;
    assign s_tag   = src_data[IN_TAG_LSB +: IN_TAG_W];
    assign s_x     = src_data[IN_X_LSB +: 64];
    assign s_y     = src_data[IN_Y_LSB +: 64];
    assign s_d     = src_data[IN_D_LSB +: 64];

    always_ff @(posedge clk) begin
        if (rst) begin
            run <= 1'b0;
        end else if (lut_done && cam_done) begin
            run <= 1'b1;
        end
    end

    sru_project #(.TW(TW)) dut (
        .clk       (clk),
        .rst       (rst),
        .lut_we    (lut_we),
        .lut_addr  (lut_addr),
        .lut_wdata (lut_wdata),
        .cam_focal  (cam_focal),
        .cam_near16 (cam_near16),
        .cam_width  (cam_width),
        .cam_height (cam_height),
        .s_valid   (s_valid),
        .s_ready   (s_ready),
        .s_tag     (s_tag),
        .s_x       (s_x),
        .s_y       (s_y),
        .s_d       (s_d),
        .m_valid   (m_valid),
        .m_ready   (m_ready),
        .m_tag     (m_tag),
        .m_px_sub   (m_px_sub),
        .m_py_sub   (m_py_sub),
        .m_valid_px (m_valid_px),
        .m_dvalid   (m_dvalid)
    );

    // 输出记录：tag(32) px_sub(64) py_sub(64) valid(1) dvalid(1)，1 位字段在字节槽里右对齐。
    always_comb begin
        snk_data = '0;
        snk_data[OUT_TAG_LSB    +: 32] = m_tag;
        snk_data[OUT_PX_SUB_LSB +: 64] = m_px_sub;
        snk_data[OUT_PY_SUB_LSB +: 64] = m_py_sub;
        snk_data[OUT_VALID_LSB  +: 8]  = {7'd0, m_valid_px};
        snk_data[OUT_DVALID_LSB +: 8]  = {7'd0, m_dvalid};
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
        wait (lut_done && cam_done && src_done && snk_done);
        repeat (200) @(posedge clk);
        sink.close();
        $display("TB_DONE records=%0d cycles=%0d", sink_count, cycle);
        $finish;
    end

endmodule
`default_nettype wire
