`default_nettype none
// 选切分幂次单元 sru_k_select 的测试平台顶层。
// 三路输入流：lut（256 项倒数查找表，先写进 DUT 的查找表写口）、cam（1 条相机参数 +
// g_q4，锁存到寄存器）、in（tag + 48 个 48 位有符号控制点 p_{a}_{b}_{c}）。
// lut 与 cam 都到齐之后才放行 in 流。一路输出流 out（tag/maxdu/maxdv/visible/crossing/
// ku_need/kv_need）。向量记录格式见 tools/rtl/vec.py，*_vec.svh 由仿真入口生成。
// 结束条件：lut、cam、in 三个源与接收端都 done 后再等 200 拍，关输出文件，打印 TB_DONE。

`include "lut_vec.svh"
`include "cam_vec.svh"
`include "in_vec.svh"
`include "out_vec.svh"

// 控制点按 DUT 的排法拼进 s_ctrl：p[a][b][c] 在 [((a*4+b)*3+c)*CW +: CW]。
`define K_CTRL(a, b, c) \
    assign s_ctrl[(((a)*4 + (b))*3 + (c))*48 +: 48] = \
        src_data[IN_P_``a``_``b``_``c``_LSB +: 48];

module tb_k_select;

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
    logic [TW-1:0]     s_tag;
    logic [48*CW-1:0]  s_ctrl;

    logic              m_valid;
    logic              m_ready;
    logic [TW-1:0]     m_tag;
    logic [12:0]       m_maxdu;
    logic [12:0]       m_maxdv;
    logic              m_visible;
    logic              m_crossing;
    logic [4:0]        m_ku_need;
    logic [4:0]        m_kv_need;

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
    assign s_tag     = src_data[IN_TAG_LSB +: IN_TAG_W];

    `K_CTRL(0, 0, 0)
    `K_CTRL(0, 0, 1)
    `K_CTRL(0, 0, 2)
    `K_CTRL(0, 1, 0)
    `K_CTRL(0, 1, 1)
    `K_CTRL(0, 1, 2)
    `K_CTRL(0, 2, 0)
    `K_CTRL(0, 2, 1)
    `K_CTRL(0, 2, 2)
    `K_CTRL(0, 3, 0)
    `K_CTRL(0, 3, 1)
    `K_CTRL(0, 3, 2)
    `K_CTRL(1, 0, 0)
    `K_CTRL(1, 0, 1)
    `K_CTRL(1, 0, 2)
    `K_CTRL(1, 1, 0)
    `K_CTRL(1, 1, 1)
    `K_CTRL(1, 1, 2)
    `K_CTRL(1, 2, 0)
    `K_CTRL(1, 2, 1)
    `K_CTRL(1, 2, 2)
    `K_CTRL(1, 3, 0)
    `K_CTRL(1, 3, 1)
    `K_CTRL(1, 3, 2)
    `K_CTRL(2, 0, 0)
    `K_CTRL(2, 0, 1)
    `K_CTRL(2, 0, 2)
    `K_CTRL(2, 1, 0)
    `K_CTRL(2, 1, 1)
    `K_CTRL(2, 1, 2)
    `K_CTRL(2, 2, 0)
    `K_CTRL(2, 2, 1)
    `K_CTRL(2, 2, 2)
    `K_CTRL(2, 3, 0)
    `K_CTRL(2, 3, 1)
    `K_CTRL(2, 3, 2)
    `K_CTRL(3, 0, 0)
    `K_CTRL(3, 0, 1)
    `K_CTRL(3, 0, 2)
    `K_CTRL(3, 1, 0)
    `K_CTRL(3, 1, 1)
    `K_CTRL(3, 1, 2)
    `K_CTRL(3, 2, 0)
    `K_CTRL(3, 2, 1)
    `K_CTRL(3, 2, 2)
    `K_CTRL(3, 3, 0)
    `K_CTRL(3, 3, 1)
    `K_CTRL(3, 3, 2)

    always_ff @(posedge clk) begin
        if (rst) begin
            run <= 1'b0;
        end else if (lut_done && cam_done) begin
            run <= 1'b1;
        end
    end

    sru_k_select #(.TW(TW), .CW(CW)) dut (
        .clk        (clk),
        .rst        (rst),
        .lut_we     (lut_we),
        .lut_addr   (lut_addr),
        .lut_wdata  (lut_wdata),
        .cam_focal  (cam_focal),
        .cam_near16 (cam_near16),
        .cam_width  (cam_width),
        .cam_height (cam_height),
        .cfg_g_q4   (cfg_g_q4),
        .s_valid    (s_valid),
        .s_ready    (s_ready),
        .s_tag      (s_tag),
        .s_ctrl     (s_ctrl),
        .m_valid    (m_valid),
        .m_ready    (m_ready),
        .m_tag      (m_tag),
        .m_maxdu    (m_maxdu),
        .m_maxdv    (m_maxdv),
        .m_visible  (m_visible),
        .m_crossing (m_crossing),
        .m_ku_need  (m_ku_need),
        .m_kv_need  (m_kv_need)
    );

    // 输出记录：tag(32) maxdu(13) maxdv(13) visible(1) crossing(1) ku_need(5) kv_need(5)，
    // 1 位字段在字节槽里右对齐。
    always_comb begin
        snk_data = '0;
        snk_data[OUT_TAG_LSB      +: 32] = m_tag;
        snk_data[OUT_MAXDU_LSB    +: 13] = m_maxdu;
        snk_data[OUT_MAXDV_LSB    +: 13] = m_maxdv;
        snk_data[OUT_VISIBLE_LSB  +: 8]  = {7'd0, m_visible};
        snk_data[OUT_CROSSING_LSB +: 8]  = {7'd0, m_crossing};
        snk_data[OUT_KU_NEED_LSB  +: 8]  = {3'd0, m_ku_need};
        snk_data[OUT_KV_NEED_LSB  +: 8]  = {3'd0, m_kv_need};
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

`undef K_CTRL
`default_nettype wire
