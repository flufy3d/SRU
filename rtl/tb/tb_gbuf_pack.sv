`default_nettype none
// G-buffer 打包单元 sru_gbuf_pack 的测试平台顶层。
// 两路输入流：lut（256 项倒数查找表，addr/data）先全部写进 DUT 的查找表写口；
// in（tag/depth/patch/low16/nx/ny/nz）之后才放行。一路输出流 out（tag/depth/word）。
// 向量记录格式见 tools/rtl/vec.py，*_vec.svh 由仿真入口生成。
// lut 源的 ready 恒为 1（写口不会反压）；lut 的 done 之前 DUT 的 s_valid 压成 0、in 源的 ready 压成 0。
// 结束条件：lut、in 两个源与接收端都 done 后再等 200 拍，关输出文件，打印 TB_DONE。
`include "lut_vec.svh"
`include "in_vec.svh"
`include "out_vec.svh"

module tb_gbuf_pack;

    localparam int TW = 32;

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
    logic [9:0]        lut_wdata;
    logic              s_valid;
    logic              s_ready;
    logic [TW-1:0]     s_tag;
    logic [27:0]       s_depth;
    logic [3*16-1:0]   s_n;
    logic [13:0]       s_patch;
    logic [15:0]       s_low16;
    logic              m_valid;
    logic              m_ready;
    logic [TW-1:0]     m_tag;
    logic [27:0]       m_depth;
    logic [63:0]       m_word;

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
    assign s_depth   = src_data[IN_DEPTH_LSB +: IN_DEPTH_W];
    assign s_patch   = src_data[IN_PATCH_LSB +: IN_PATCH_W];
    assign s_low16   = src_data[IN_LOW16_LSB +: IN_LOW16_W];
    assign s_n       = {src_data[IN_NZ_LSB +: IN_NZ_W],
                        src_data[IN_NY_LSB +: IN_NY_W],
                        src_data[IN_NX_LSB +: IN_NX_W]};

    always_ff @(posedge clk) begin
        if (rst) begin
            run <= 1'b0;
        end else if (lut_done) begin
            run <= 1'b1;
        end
    end

    sru_gbuf_pack #(.TW(TW)) dut (
        .clk       (clk),
        .rst       (rst),
        .lut_we    (lut_we),
        .lut_addr  (lut_addr),
        .lut_wdata (lut_wdata),
        .s_valid   (s_valid),
        .s_ready   (s_ready),
        .s_tag     (s_tag),
        .s_depth   (s_depth),
        .s_n       (s_n),
        .s_patch   (s_patch),
        .s_low16   (s_low16),
        .m_valid   (m_valid),
        .m_ready   (m_ready),
        .m_tag     (m_tag),
        .m_depth   (m_depth),
        .m_word    (m_word)
    );

    // 输出记录：tag(32) depth(28) word(64)，字段右对齐在各自的字节槽里。
    always_comb begin
        snk_data = '0;
        snk_data[OUT_TAG_LSB   +: OUT_TAG_W]   = m_tag;
        snk_data[OUT_DEPTH_LSB +: OUT_DEPTH_W] = m_depth;
        snk_data[OUT_WORD_LSB  +: OUT_WORD_W]  = m_word;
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
