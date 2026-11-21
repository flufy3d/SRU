`default_nettype none
// 四边形级 Hi-Z 剔除单元 sru_hiz 的测试平台。
//
// 一个文件三个模块：公共的 tb_hiz_core #(W, H)，加两个只做参数化的顶层
// （tb_hiz 用 800x600；tb_hiz_small 用 W=20、H=12，BW=3、BH=2，右边一列块只有
// 4 像素宽、下边一行只有 4 像素高）。用例在 tools/rtl/cases_hiz.py 里按顶层
// 模块名登记。
//
// 一路输入流 op，每条记录：
//   kind（8 位：0 = 更新，1 = 查询，2 = 清空）、tag 32、
//   a b c d（各 32 位有符号）、depth 28、first 8。
//   更新时 a = x、b = y（c、d 不用）；查询时 a..d = xmin, xmax, ymin, ymax、
//   depth = dmin（first 不用）；清空时其余字段不用。
// 一路输出流 out：tag 32、cull 8，每条查询一条。
//
// 顺序语义（期望值就是 Python 模型按记录顺序逐条执行的结果）：
//   - 复位后先清空一次（存储器没有初值）；
//   - 更新记录只占一拍（upd_valid 一拍，src_ready 同时拉高一拍），两条更新之间
//     只有输入流自己的随机空拍；
//   - 查询前等 upd_idle = 1（全部更新已落盘），再按 valid/ready 送进查询口；
//   - 清空前等 upd_idle = 1、没有查询在途、输出也全部收完；清空期间不发别的，
//     等 busy 落下再继续；
//   - 输入流读完后再等输出收完，核对条数，打印 TB_DONE。
//
// 时钟 / 复位 / 看门狗写在本文件里，没有用 tb_clkrst：默认尺寸下清空一次就是
// 7500 拍（本用例要清 3 次），加上查询每条约 7 拍，看门狗放宽到 20,000,000 拍。
// 记录格式见 tools/rtl/vec.py，*_vec.svh 由仿真入口生成。
`include "op_vec.svh"
`include "out_vec.svh"

module tb_hiz_core #(
    parameter int W = 800,
    parameter int H = 600
) ();

    localparam int DW         = 28;
    localparam int TW         = 32;
    localparam int HALF_NS    = 5;            // 时钟周期 10 ns
    localparam int RST_CYCLES = 8;
    localparam longint unsigned TIMEOUT = 64'd20_000_000;

    localparam int MODE_IDLE = 0;
    localparam int MODE_UPD  = 1;
    localparam int MODE_QRY  = 2;
    localparam int MODE_CLR  = 3;

    logic            clk;
    logic            rst;
    longint unsigned cycle;

    initial begin
        clk = 1'b0;
        forever #(HALF_NS) clk = ~clk;
    end

    initial begin
        rst = 1'b1;
        repeat (RST_CYCLES) @(negedge clk);
        rst = 1'b0;
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            cycle <= 64'd0;
        end else begin
            cycle <= cycle + 64'd1;
            if (cycle >= TIMEOUT) begin
                $display("TB_TIMEOUT cycle=%0d", cycle);
                $fatal(1);
            end
        end
    end

    // ---- 输入流 ----
    logic              src_valid;
    logic              src_ready;
    logic [OP_RW-1:0]  src_data;
    logic              src_done;

    vec_source #(.RB(OP_RB), .ARG("op"), .SALT(0)) src (
        .clk   (clk),
        .rst   (rst),
        .valid (src_valid),
        .ready (src_ready),
        .data  (src_data),
        .done  (src_done)
    );

    // ---- 被测模块 ----
    int               mode;                   // 本拍在做什么（见 MODE_*）

    logic             start_clear;
    logic             busy;
    logic             upd_idle;

    logic             upd_valid;
    logic [9:0]       upd_x;
    logic [9:0]       upd_y;
    logic [DW-1:0]    upd_depth;
    logic             upd_first;

    logic             s_valid;
    logic             s_ready;
    logic [TW-1:0]    s_tag;
    logic signed [19:0] s_xmin, s_xmax, s_ymin, s_ymax;
    logic [DW-1:0]    s_dmin;

    logic             m_valid;
    logic             m_ready;
    logic [TW-1:0]    m_tag;
    logic             m_cull;

    assign src_ready = (mode == MODE_UPD) ? 1'b1 :
                       (mode == MODE_QRY) ? s_ready :
                       (mode == MODE_CLR) ? 1'b1 : 1'b0;
    assign upd_valid = src_valid && (mode == MODE_UPD);
    assign s_valid   = src_valid && (mode == MODE_QRY);

    assign upd_x     = src_data[OP_A_LSB +: 10];
    assign upd_y     = src_data[OP_B_LSB +: 10];
    assign upd_depth = src_data[OP_DEPTH_LSB +: OP_DEPTH_W];
    assign upd_first = src_data[OP_FIRST_LSB +: 1];

    assign s_tag  = src_data[OP_TAG_LSB +: OP_TAG_W];
    assign s_xmin = src_data[OP_A_LSB +: 20];
    assign s_xmax = src_data[OP_B_LSB +: 20];
    assign s_ymin = src_data[OP_C_LSB +: 20];
    assign s_ymax = src_data[OP_D_LSB +: 20];
    assign s_dmin = src_data[OP_DEPTH_LSB +: OP_DEPTH_W];

    sru_hiz #(.W(W), .H(H), .DW(DW), .TW(TW)) dut (
        .clk         (clk),
        .rst         (rst),
        .start_clear (start_clear),
        .busy        (busy),
        .upd_idle    (upd_idle),
        .upd_valid   (upd_valid),
        .upd_x       (upd_x),
        .upd_y       (upd_y),
        .upd_depth   (upd_depth),
        .upd_first   (upd_first),
        .s_valid     (s_valid),
        .s_ready     (s_ready),
        .s_tag       (s_tag),
        .s_xmin      (s_xmin),
        .s_xmax      (s_xmax),
        .s_ymin      (s_ymin),
        .s_ymax      (s_ymax),
        .s_dmin      (s_dmin),
        .m_valid     (m_valid),
        .m_ready     (m_ready),
        .m_tag       (m_tag),
        .m_cull      (m_cull)
    );

    // ---- 输出流 ----
    logic              snk_valid;
    logic              snk_ready;
    logic [OUT_RW-1:0] snk_data;
    logic              snk_done;
    longint unsigned   sink_count;

    always_comb begin
        snk_data = '0;
        snk_data[OUT_TAG_LSB  +: OUT_TAG_W]  = m_tag;
        snk_data[OUT_CULL_LSB +: OUT_CULL_W] = {7'b0, m_cull};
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

    // ---- 统计 ----
    int n_sent;                // 已发出的查询数
    int n_clear;               // 已发出的清空次数
    logic        done;
    logic [7:0]  kind;

    task automatic wait_busy_high();
        do @(posedge clk); while (!busy);
    endtask

    task automatic wait_busy_low();
        do @(posedge clk); while (busy);
    endtask

    initial begin
        mode        = MODE_IDLE;
        start_clear = 1'b0;
        n_sent      = 0;
        n_clear     = 0;

        wait (rst == 1'b0);
        repeat (2) @(posedge clk);

        // 存储器没有初值：先清空一次。
        start_clear = 1'b1;
        @(posedge clk);
        start_clear = 1'b0;
        wait_busy_high();
        wait_busy_low();

        done = 1'b0;
        while (!done) begin
            do @(posedge clk); while (!src_valid && !src_done);
            if (!src_valid) begin
                done = 1'b1;
            end else begin
                kind = src_data[OP_KIND_LSB +: OP_KIND_W];
                case (kind)
                    8'd0: begin
                        if (busy) begin
                            $display("TB_HIZ_UPD_BUSY cycle=%0d", cycle);
                            $fatal(1);
                        end
                        if ((int'(upd_x) >= W) || (int'(upd_y) >= H)) begin
                            $display("TB_HIZ_UPD_RANGE cycle=%0d x=%0d y=%0d",
                                     cycle, upd_x, upd_y);
                            $fatal(1);
                        end
                        mode = MODE_UPD;
                        @(posedge clk);
                        mode = MODE_IDLE;
                    end
                    8'd1: begin
                        do @(posedge clk); while (!upd_idle);
                        mode = MODE_QRY;
                        do @(posedge clk); while (!(src_valid && s_ready));
                        mode = MODE_IDLE;
                        n_sent = n_sent + 1;
                    end
                    8'd2: begin
                        do @(posedge clk);
                        while (!(upd_idle && !m_valid && (sink_count == longint'(n_sent))));
                        mode        = MODE_CLR;
                        start_clear = 1'b1;
                        @(posedge clk);
                        mode        = MODE_IDLE;
                        start_clear = 1'b0;
                        wait_busy_high();
                        wait_busy_low();
                        n_clear = n_clear + 1;
                    end
                    default: begin
                        $display("TB_HIZ_KIND cycle=%0d kind=%0d", cycle, kind);
                        $fatal(1);
                    end
                endcase
            end
        end

        // 输入读完：等最后几条查询的输出全部送出
        do @(posedge clk); while (m_valid || (sink_count != longint'(n_sent)));
        repeat (20) @(posedge clk);
        if (sink_count != longint'(n_sent)) begin
            $display("TB_HIZ_COUNT queries=%0d records=%0d", n_sent, sink_count);
            $fatal(1);
        end
        sink.close();
        $display("TB_DONE records=%0d queries=%0d clears=%0d cycles=%0d",
                 sink_count, n_sent, n_clear, cycle);
        $finish;
    end

endmodule

// 默认尺寸：800x600（BW = 100、BH = 75，块表 7500 项）。
module tb_hiz ();
    tb_hiz_core #(.W(800), .H(600)) u_core ();
endmodule

// 非默认尺寸：20x12（BW = 3、BH = 2，块表 6 项；右边一列 4 像素宽、下边一行
// 4 像素高，用来验证「有效 = 画面内像素全覆盖」）。
module tb_hiz_small ();
    tb_hiz_core #(.W(20), .H(12)) u_core ();
endmodule

`default_nettype wire
