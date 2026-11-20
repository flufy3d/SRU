`default_nettype none
// 微四边形填充的测试平台顶层：sru_quad_raster（覆盖）→ sru_quad_interp（深度 / u / v）。
//
// 两路输入流：
//   cam：width 12、height 12（1 条，锁存到寄存器）；
//   in ：每个微四边形一条：seam 1、sub 20、local 12、keep 1、pad 4、
//        x0..x3 / y0..y3（20 位有符号 Q4）、d0..d3 / u0..u3 / v0..v3（32 位有符号）。
// 一路输出流 out：每个被覆盖像素一条：seam 1、sub 20、local 12、py 12、px 12、
//                 depth 32、u 32、v 32（后三个有符号）。
//
// 四边形的四个角点属性（3 通道 × 4 角点 × 32 位 = 384 位）跟着覆盖单元的 tag 走到
// 每个被覆盖像素，到插值单元再拆出来，通道 0/1/2 = depth/u/v，角点 i 在
// [(ch*4 + i)*32 +: 32]。tag = {local, sub, seam, 属性}，共 12 + 20 + 1 + 384 = 417 位。
//
// py / px 是覆盖单元逐像素产生的、不经过 tag，所以这里用一条 24 拍的延迟线跟着插值
// 流水线走：延迟级数 = sru_quad_interp 的固定延迟（R1..R6 六拍 + sru_div_floor 的
// 18 拍）。延迟线与流水线用同一个使能（插值单元的 s_ready）前进，和 m_valid 对齐；
// 两者不一致的拍数记在 TB_STAT align=。延迟线里的像素在复位时清 0，避免未初始化值。
//
// 时钟、复位、周期计数和超时看门狗与 tb_quad_raster 相同（10 ns、rst 高 8 拍后在
// negedge 释放、默认 1000 万拍上限，可用 +timeout=<拍数> 覆盖），本用例扫过的候选
// 像素数会超过 2,000,000，所以没有用 tb_clkrst。结束条件：cam / in 两个源都发完、
// 覆盖单元回到空闲（输入已收完）之后再等 200 拍排空输出，关文件，打印 TB_STAT 与
// TB_DONE。

`include "cam_vec.svh"
`include "in_vec.svh"
`include "out_vec.svh"

module tb_quad_fill;

    localparam int TW     = 417;
    localparam int XW     = 20;
    localparam int EW     = 44;
    localparam int AW     = 32;
    localparam int NCH    = 3;
    localparam int ATTR_W = NCH * 4 * AW;          // 384

    // tag 的位段：属性在最低 384 位，往上依次 seam、sub、local。
    localparam int TAG_SEAM_LSB  = ATTR_W;         // 384
    localparam int TAG_SUB_LSB   = ATTR_W + 1;     // 385
    localparam int TAG_LOCAL_LSB = ATTR_W + 21;    // 405

    // sru_quad_interp 的固定延迟：R1..R6 六拍（权重、部分积、三层加法树）
    // + sru_div_floor 的 18 拍（输入捕获 1 + 长除法 16 + 输出 1）。
    localparam int LAT = 24;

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
    longint unsigned   align_err;

    // 覆盖单元端口
    logic [11:0]       cam_width;
    logic [11:0]       cam_height;

    logic              rst_s_valid;
    logic              rst_s_ready;
    logic [TW-1:0]     rst_s_tag;
    logic              rst_s_keep;
    logic [3:0]        rst_s_pad;
    logic [4*XW-1:0]   rst_s_x;
    logic [4*XW-1:0]   rst_s_y;

    logic              rst_m_valid;
    logic              rst_m_ready;
    logic [TW-1:0]     rst_m_tag;
    logic [11:0]       rst_m_px;
    logic [11:0]       rst_m_py;
    logic              rst_m_t1;
    logic signed [1:0] rst_m_s1;
    logic signed [1:0] rst_m_s2;
    logic signed [EW-1:0] rst_m_e01;
    logic signed [EW-1:0] rst_m_e12;
    logic signed [EW-1:0] rst_m_e23;
    logic signed [EW-1:0] rst_m_e30;
    logic signed [EW-1:0] rst_m_ed;
    logic              rst_m_qlast;

    // 插值单元端口
    logic              ip_s_valid;
    logic              ip_s_ready;
    logic [TW-1:0]     ip_s_tag;
    logic              ip_s_t1;
    logic signed [1:0] ip_s_s1;
    logic signed [1:0] ip_s_s2;
    logic signed [EW-1:0] ip_s_e01;
    logic signed [EW-1:0] ip_s_e12;
    logic signed [EW-1:0] ip_s_e23;
    logic signed [EW-1:0] ip_s_e30;
    logic signed [EW-1:0] ip_s_ed;
    logic [NCH*4*AW-1:0] ip_s_attr;

    logic              ip_m_valid;
    logic              ip_m_ready;
    logic [TW-1:0]     ip_m_tag;
    logic [NCH*AW-1:0] ip_m_val;

    // 输入属性（按角点）与打好的 tag
    logic [AW-1:0]     d_in [4];
    logic [AW-1:0]     u_in [4];
    logic [AW-1:0]     v_in [4];
    logic [TW-1:0]     src_tag;

    // px / py 延迟线
    logic              dly_valid [LAT];
    logic [11:0]       dly_px [LAT];
    logic [11:0]       dly_py [LAT];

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

    assign rst_s_valid   = src_valid && run;
    assign src_ready     = rst_s_ready && run;

    always_comb begin
        d_in[0] = src_data[IN_D0_LSB +: AW];
        d_in[1] = src_data[IN_D1_LSB +: AW];
        d_in[2] = src_data[IN_D2_LSB +: AW];
        d_in[3] = src_data[IN_D3_LSB +: AW];
        u_in[0] = src_data[IN_U0_LSB +: AW];
        u_in[1] = src_data[IN_U1_LSB +: AW];
        u_in[2] = src_data[IN_U2_LSB +: AW];
        u_in[3] = src_data[IN_U3_LSB +: AW];
        v_in[0] = src_data[IN_V0_LSB +: AW];
        v_in[1] = src_data[IN_V1_LSB +: AW];
        v_in[2] = src_data[IN_V2_LSB +: AW];
        v_in[3] = src_data[IN_V3_LSB +: AW];

        src_tag = '0;
        for (int i = 0; i < 4; i++) begin
            src_tag[(0*4 + i)*AW +: AW] = d_in[i];
            src_tag[(1*4 + i)*AW +: AW] = u_in[i];
            src_tag[(2*4 + i)*AW +: AW] = v_in[i];
        end
        src_tag[TAG_SEAM_LSB  +: 1]  = src_data[IN_SEAM_LSB  +: 1];
        src_tag[TAG_SUB_LSB   +: 20] = src_data[IN_SUB_LSB   +: 20];
        src_tag[TAG_LOCAL_LSB +: 12] = src_data[IN_LOCAL_LSB +: 12];
    end

    assign rst_s_tag  = src_tag;
    assign rst_s_keep = src_data[IN_KEEP_LSB +: 1];
    assign rst_s_pad  = src_data[IN_PAD_LSB  +: 4];

    assign rst_s_x[0*XW +: XW] = src_data[IN_X0_LSB +: XW];
    assign rst_s_x[1*XW +: XW] = src_data[IN_X1_LSB +: XW];
    assign rst_s_x[2*XW +: XW] = src_data[IN_X2_LSB +: XW];
    assign rst_s_x[3*XW +: XW] = src_data[IN_X3_LSB +: XW];
    assign rst_s_y[0*XW +: XW] = src_data[IN_Y0_LSB +: XW];
    assign rst_s_y[1*XW +: XW] = src_data[IN_Y1_LSB +: XW];
    assign rst_s_y[2*XW +: XW] = src_data[IN_Y2_LSB +: XW];
    assign rst_s_y[3*XW +: XW] = src_data[IN_Y3_LSB +: XW];

    always_ff @(posedge clk) begin
        if (rst) begin
            run <= 1'b0;
        end else if (cam_done) begin
            run <= 1'b1;
        end
    end

    // ---- 覆盖单元 ----
    sru_quad_raster #(.TW(TW), .XW(XW), .EW(EW)) u_raster (
        .clk        (clk),
        .rst        (rst),
        .cam_width  (cam_width),
        .cam_height (cam_height),
        .s_valid    (rst_s_valid),
        .s_ready    (rst_s_ready),
        .s_tag      (rst_s_tag),
        .s_keep     (rst_s_keep),
        .s_pad      (rst_s_pad),
        .s_x        (rst_s_x),
        .s_y        (rst_s_y),
        .m_valid    (rst_m_valid),
        .m_ready    (rst_m_ready),
        .m_tag      (rst_m_tag),
        .m_px       (rst_m_px),
        .m_py       (rst_m_py),
        .m_t1       (rst_m_t1),
        .m_s1       (rst_m_s1),
        .m_s2       (rst_m_s2),
        .m_e01      (rst_m_e01),
        .m_e12      (rst_m_e12),
        .m_e23      (rst_m_e23),
        .m_e30      (rst_m_e30),
        .m_ed       (rst_m_ed),
        .m_qlast    (rst_m_qlast)
    );

    // ---- 属性插值单元（三个通道：深度、u、v）----
    assign ip_s_valid = rst_m_valid;
    assign rst_m_ready = ip_s_ready;

    assign ip_s_tag  = rst_m_tag;
    assign ip_s_t1   = rst_m_t1;
    assign ip_s_s1   = rst_m_s1;
    assign ip_s_s2   = rst_m_s2;
    assign ip_s_e01  = rst_m_e01;
    assign ip_s_e12  = rst_m_e12;
    assign ip_s_e23  = rst_m_e23;
    assign ip_s_e30  = rst_m_e30;
    assign ip_s_ed   = rst_m_ed;
    assign ip_s_attr = rst_m_tag[ATTR_W-1:0];

    sru_quad_interp #(.TW(TW), .EW(EW), .NCH(NCH), .AW(AW)) u_interp (
        .clk     (clk),
        .rst     (rst),
        .s_valid (ip_s_valid),
        .s_ready (ip_s_ready),
        .s_tag   (ip_s_tag),
        .s_t1    (ip_s_t1),
        .s_s1    (ip_s_s1),
        .s_s2    (ip_s_s2),
        .s_e01   (ip_s_e01),
        .s_e12   (ip_s_e12),
        .s_e23   (ip_s_e23),
        .s_e30   (ip_s_e30),
        .s_ed    (ip_s_ed),
        .s_attr  (ip_s_attr),
        .m_valid (ip_m_valid),
        .m_ready (ip_m_ready),
        .m_tag   (ip_m_tag),
        .m_val   (ip_m_val)
    );

    // ---- px / py 延迟线（与插值流水线同一个使能）----
    always_ff @(posedge clk) begin
        if (rst) begin
            for (int i = 0; i < LAT; i++) begin
                dly_valid[i] <= 1'b0;
                dly_px[i]    <= 12'd0;
                dly_py[i]    <= 12'd0;
            end
        end else if (ip_s_ready) begin
            dly_valid[0] <= rst_m_valid;
            dly_px[0]    <= rst_m_px;
            dly_py[0]    <= rst_m_py;
            for (int i = 1; i < LAT; i++) begin
                dly_valid[i] <= dly_valid[i-1];
                dly_px[i]    <= dly_px[i-1];
                dly_py[i]    <= dly_py[i-1];
            end
        end
    end

    // 延迟线与插值输出必须逐拍对齐（只管统计，比较由接收端报）
    always_ff @(posedge clk) begin
        if (rst) begin
            align_err <= 0;
        end else if (ip_m_valid !== dly_valid[LAT-1]) begin
            align_err <= align_err + 1;
        end
    end

    // ---- 输出记录：seam(1) sub(20) local(12) py(12) px(12) depth(32) u(32) v(32) ----
    // 不足一字节的字段在字节槽里右对齐；32 位字段按位原样写（有符号由比较器解释）。
    always_comb begin
        snk_data = '0;
        snk_data[OUT_SEAM_LSB  +: 8]  = {7'd0, ip_m_tag[TAG_SEAM_LSB +: 1]};
        snk_data[OUT_SUB_LSB   +: 24] = {4'd0, ip_m_tag[TAG_SUB_LSB +: 20]};
        snk_data[OUT_LOCAL_LSB +: 16] = {4'd0, ip_m_tag[TAG_LOCAL_LSB +: 12]};
        snk_data[OUT_PY_LSB    +: 16] = {4'd0, dly_py[LAT-1]};
        snk_data[OUT_PX_LSB    +: 16] = {4'd0, dly_px[LAT-1]};
        snk_data[OUT_DEPTH_LSB +: 32] = ip_m_val[0*AW +: AW];
        snk_data[OUT_U_LSB     +: 32] = ip_m_val[1*AW +: AW];
        snk_data[OUT_V_LSB     +: 32] = ip_m_val[2*AW +: AW];
    end

    assign snk_valid  = ip_m_valid;
    assign ip_m_ready = snk_ready;

    vec_sink #(.RB(OUT_RB), .ARG("out"), .SALT(1)) sink (
        .clk   (clk),
        .rst   (rst),
        .valid (snk_valid),
        .ready (snk_ready),
        .data  (snk_data),
        .done  (snk_done),
        .count (sink_count)
    );

    // 每个四边形恰好一个 qlast（覆盖单元的，只统计）
    always_ff @(posedge clk) begin
        if (rst) begin
            qlast_count <= 0;
        end else if (rst_m_valid && rst_m_ready && rst_m_qlast) begin
            qlast_count <= qlast_count + 1;
        end
    end

    initial begin
        // 结束条件不看接收端的 count：DUT 少发记录时 snk_done 永远不拉高，
        // 那样只会报 TB_TIMEOUT；这里等输入源发完且覆盖单元回到空闲，再排空输出。
        wait (cam_done && src_done);
        wait (rst_s_ready);
        repeat (200) @(posedge clk);
        sink.close();
        $display("TB_STAT qlasts=%0d align=%0d", qlast_count, align_err);
        $display("TB_DONE records=%0d cycles=%0d", sink_count, cycle);
        $finish;
    end

endmodule
`default_nettype wire
