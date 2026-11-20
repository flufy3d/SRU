`default_nettype none
// 顶点法线单元 sru_normal_tan 的测试平台顶层。
// 两路输入流：lut（256 项 rsqrt 查找表，addr/data）先全部写进 DUT 的查找表写口；
// in（tag/dux/duy/duz/dvx/dvy/dvz）之后才放行。一路输出流 out（tag/nx/ny/nz）。
// 向量记录格式见 tools/rtl/vec.py，*_vec.svh 由仿真入口生成。
// lut 源的 ready 恒为 1（写口不会反压）；lut 的 done 之前 DUT 的 s_valid 压成 0、in 源的 ready 压成 0。
// 结束条件：lut、in 两个源与接收端都 done 后再等 200 拍，关输出文件，打印 TB_DONE。
`include "lut_vec.svh"
`include "in_vec.svh"
`include "out_vec.svh"

module tb_normal_tan;

    localparam int TW = 32;
    localparam int W  = 52;

    logic              clk;
    logic              rst;
    longint unsigned   cycle;

    // lut 流
    logic              lut_valid;
    logic              lut_ready;
    logic [LUT_RW-1:0] lut_data;
    logic              lut_done;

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
    logic [19:0]       lut_wdata;
    logic              s_valid;
    logic              s_ready;
    logic [TW-1:0]     s_tag;
    logic [3*W-1:0]    s_du;
    logic [3*W-1:0]    s_dv;
    logic              m_valid;
    logic              m_ready;
    logic [TW-1:0]     m_tag;
    logic [3*16-1:0]   m_n;

    logic              run;     // 查找表装完后才放行 in 流

    tb_clkrst u_clkrst (
        .clk   (clk),
        .rst   (rst),
        .cycle (cycle)
    );

    // 查找表流：写口不会反压，valid 即写。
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

    // 数据流：run 之前不放行（valid 压 0、ready 压 0，源会保持第一条记录）。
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
    assign s_du      = {src_data[IN_DUZ_LSB +: IN_DUZ_W],
                        src_data[IN_DUY_LSB +: IN_DUY_W],
                        src_data[IN_DUX_LSB +: IN_DUX_W]};
    assign s_dv      = {src_data[IN_DVZ_LSB +: IN_DVZ_W],
                        src_data[IN_DVY_LSB +: IN_DVY_W],
                        src_data[IN_DVX_LSB +: IN_DVX_W]};

    always_ff @(posedge clk) begin
        if (rst) begin
            run <= 1'b0;
        end else if (lut_done) begin
            run <= 1'b1;
        end
    end

    sru_normal_tan #(.TW(TW), .W(W)) dut (
        .clk       (clk),
        .rst       (rst),
        .lut_we    (lut_we),
        .lut_addr  (lut_addr),
        .lut_wdata (lut_wdata),
        .s_valid   (s_valid),
        .s_ready   (s_ready),
        .s_tag     (s_tag),
        .s_du      (s_du),
        .s_dv      (s_dv),
        .m_valid   (m_valid),
        .m_ready   (m_ready),
        .m_tag     (m_tag),
        .m_n       (m_n)
    );

    // 输出记录：tag(32) nx(16) ny(16) nz(16)，字段右对齐在各自的字节槽里。
    always_comb begin
        snk_data = '0;
        snk_data[OUT_TAG_LSB +: OUT_TAG_W] = m_tag;
        snk_data[OUT_NX_LSB  +: OUT_NX_W]  = m_n[15:0];
        snk_data[OUT_NY_LSB  +: OUT_NY_W]  = m_n[31:16];
        snk_data[OUT_NZ_LSB  +: OUT_NZ_W]  = m_n[47:32];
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
        wait (lut_done && src_done && snk_done);
        repeat (200) @(posedge clk);
        sink.close();
        $display("TB_DONE records=%0d cycles=%0d", sink_count, cycle);
        $finish;
    end

endmodule
`default_nettype wire
