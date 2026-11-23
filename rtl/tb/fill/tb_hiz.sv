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
//   - 更新前等前面接受的查询全部输出：流水线里一条查询的 4 次读分布在 4 拍，若在
//     它还在读的时候发更新，RTL 会读到更新之后的值，而模型是「先查完再更新」；
//   - 查询前等 upd_idle = 1（全部更新已落盘），再按 valid/ready 送进查询口；
//   - 清空前等 upd_idle = 1、没有查询在途、输出也全部收完；清空期间不发别的，
//     等 busy 落下再继续；
//   - 输入流读完后再等输出收完，核对条数；
//   - 最后做一次「连续送查询」检查（burst）：s_valid 一直为高、m_ready 一直为高，
//     输出 tag 必须按顺序、输出握手之间的间隔稳定在 4 拍；这一段不写输出文件，
//     打印 TB_HIZ_BURST。最后打印 TB_DONE。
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
    logic             burst;                  // 连续送查询阶段：输入一直有数据、输出一直收
    logic [31:0]      burst_idx;              // 已送出的 burst 查询数（tag = 序号）
    longint unsigned  burst_cnt;              // 已收到的 burst 输出数
    longint unsigned  burst_last;             // 上一次输出握手的 cycle
    longint unsigned  burst_gap_min;
    longint unsigned  burst_gap_sum;
    longint unsigned  burst_gap_n;
    logic             burst_tag_err;

    localparam int BURST_N = 64;

    // cfg_en = 0（直通）检查阶段：本地驱动更新与查询，输出不写文件。先把块 (0,0)
    // 写满（深度 100），再用同一个查询（dmin = 101）比较 cfg_en = 1（应剔除）与
    // cfg_en = 0（应直通、cull = 0、每拍一个）。这样「直通里把 cull 接成查询结果」
    // 一定会被抓到。
    logic             chk;                    // 直通检查阶段
    logic             chk_cfg_en;             // 本阶段的 cfg_en
    logic             chk_upd;                // 这拍发一条本地更新
    logic             chk_qry;                // 这拍 s_valid
    logic [9:0]       chk_x, chk_y;
    logic [DW-1:0]    chk_d;
    logic [TW-1:0]    chk_tag;
    logic [DW-1:0]    chk_dmin;
    logic             chk_exp_cull;           // 这一条查询期望的 cull
    longint unsigned  chk_out;                // 直通检查阶段收到的输出数
    longint unsigned  chk_last;
    longint unsigned  chk_gap_min;
    longint unsigned  chk_gap_n;
    logic             chk_err;
    logic             chk_clear;              // 重新开始数（第二段检查前）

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

    assign src_ready = (burst || chk) ? 1'b0 :
                       (mode == MODE_UPD) ? 1'b1 :
                       (mode == MODE_QRY) ? s_ready :
                       (mode == MODE_CLR) ? 1'b1 : 1'b0;
    assign upd_valid = chk ? chk_upd
                           : (src_valid && (mode == MODE_UPD) && !burst);
    assign s_valid   = chk ? chk_qry
                           : (burst ? (burst_idx < 32'(BURST_N))
                                    : (src_valid && (mode == MODE_QRY)));

    assign upd_x     = chk ? chk_x : src_data[OP_A_LSB +: 10];
    assign upd_y     = chk ? chk_y : src_data[OP_B_LSB +: 10];
    assign upd_depth = chk ? chk_d : src_data[OP_DEPTH_LSB +: OP_DEPTH_W];
    assign upd_first = chk ? 1'b1 : src_data[OP_FIRST_LSB +: 1];

    // burst / 直通检查阶段用固定的查询（只量吞吐与顺序，不比较 cull）
    assign s_tag  = chk ? chk_tag : (burst ? burst_idx : src_data[OP_TAG_LSB +: OP_TAG_W]);
    // 直通检查用 3..3（外扩 2 像素后仍在块 (0,0) 里，只看一个块）
    assign s_xmin = chk ? 20'sd3 : (burst ? 20'sd0 : src_data[OP_A_LSB +: 20]);
    assign s_xmax = chk ? 20'sd3 : (burst ? 20'sd7 : src_data[OP_B_LSB +: 20]);
    assign s_ymin = chk ? 20'sd3 : (burst ? 20'sd0 : src_data[OP_C_LSB +: 20]);
    assign s_ymax = chk ? 20'sd3 : (burst ? 20'sd7 : src_data[OP_D_LSB +: 20]);
    assign s_dmin = chk ? chk_dmin
                        : (burst ? 28'd0 : src_data[OP_DEPTH_LSB +: OP_DEPTH_W]);

    sru_hiz #(.W(W), .H(H), .DW(DW), .TW(TW)) dut (
        .clk         (clk),
        .rst         (rst),
        .cfg_en      (chk ? chk_cfg_en : 1'b1),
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

    // burst / 直通检查阶段不写输出文件（那两段的期望不在向量里），由本文件自己检查
    assign snk_valid = m_valid && !burst && !chk;
    assign m_ready   = (burst || chk) ? 1'b1 : snk_ready;

    vec_sink #(.RB(OUT_RB), .ARG("out"), .SALT(1)) sink (
        .clk   (clk),
        .rst   (rst),
        .valid (snk_valid),
        .ready (snk_ready),
        .data  (snk_data),
        .done  (snk_done),
        .count (sink_count)
    );

    // ---- 直通检查阶段：输出条数、tag、cull、握手间隔 ----
    always_ff @(posedge clk) begin
        if (rst || chk_clear) begin
            chk_out     <= 0;
            chk_last    <= 0;
            chk_gap_min <= 0;
            chk_gap_n   <= 0;
            chk_err     <= 1'b0;
        end else if (chk && m_valid && m_ready) begin
            if (m_cull != chk_exp_cull) chk_err <= 1'b1;
            if (chk_out != 0) begin
                if ((chk_gap_n == 0) || ((cycle - chk_last) < chk_gap_min))
                    chk_gap_min <= cycle - chk_last;
                chk_gap_n <= chk_gap_n + 1;
            end
            chk_last <= cycle;
            chk_out  <= chk_out + 1;
        end
    end

    // ---- burst 阶段：送出条数与输出握手间隔（这一段不经过 vec_sink）----
    always_ff @(posedge clk) begin
        if (rst) begin
            burst_idx     <= 32'd0;
            burst_cnt     <= 0;
            burst_last    <= 0;
            burst_gap_min <= 0;
            burst_gap_sum <= 0;
            burst_gap_n   <= 0;
            burst_tag_err <= 1'b0;
        end else begin
            if (burst && s_valid && s_ready) begin
                burst_idx <= burst_idx + 32'd1;
            end
            if (burst && m_valid && m_ready) begin
                if (m_tag != burst_cnt[TW-1:0]) burst_tag_err <= 1'b1;
                if (burst_cnt != 0) begin
                    if ((burst_gap_n == 0) || ((cycle - burst_last) < burst_gap_min))
                        burst_gap_min <= cycle - burst_last;
                    burst_gap_sum <= burst_gap_sum + (cycle - burst_last);
                    burst_gap_n   <= burst_gap_n + 1;
                end
                burst_last <= cycle;
                burst_cnt  <= burst_cnt + 1;
            end
        end
    end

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
        burst       = 1'b0;
        chk         = 1'b0;
        chk_clear   = 1'b0;
        chk_upd     = 1'b0;
        chk_qry     = 1'b0;
        chk_cfg_en  = 1'b1;
        chk_x       = '0;
        chk_y       = '0;
        chk_d       = '0;
        chk_tag     = '0;
        chk_dmin    = '0;
        chk_exp_cull = 1'b0;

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
                        // 前面接受的查询必须全部输出（它们的 4 次读都做完了）才能
                        // 发更新：流水线里一条查询的读分布在 4 拍，若更新与它重叠，
                        // RTL 会读到更新之后的值，而模型是「先查完再更新」。
                        do @(posedge clk); while (sink_count != longint'(n_sent));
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

        $display("TB_HIZ_VEC cycles=%0d queries=%0d", cycle, n_sent);

        // ---- 连续送查询：输入一直有数据、输出一直收 ----
        // 稳定后读口每 4 拍读完一条查询的 4 个块，所以输出握手之间应当是 4 拍。
        burst = 1'b1;
        do @(posedge clk); while (burst_cnt != longint'(BURST_N));
        burst = 1'b0;
        repeat (4) @(posedge clk);
        if (burst_tag_err) begin
            $display("TB_HIZ_BURST_TAG out=%0d", burst_cnt);
            $fatal(1);
        end
        if ((burst_cnt != longint'(BURST_N)) ||
            (burst_gap_n != longint'(BURST_N - 1))) begin
            $display("TB_HIZ_BURST_COUNT out=%0d gaps=%0d", burst_cnt, burst_gap_n);
            $fatal(1);
        end
        if (burst_gap_min < 4) begin
            $display("TB_HIZ_BURST_FAST gap_min=%0d", burst_gap_min);
            $fatal(1);
        end
        $display("TB_HIZ_BURST n=%0d gap_min=%0d gap_sum=%0d gap_n=%0d gap_avg_x100=%0d",
                 burst_cnt, burst_gap_min, burst_gap_sum, burst_gap_n,
                 (burst_gap_sum * 100) / burst_gap_n);

        // ---- cfg_en = 0 直通检查 ----
        // 清空 → 把块 (0,0) 写满（深度 100）→ 同一个查询（3..3，dmin = 101）：
        // cfg_en = 1 时 mx = 100 < 101 应剔除；cfg_en = 0 时应直通、cull = 0、
        // 每拍一个。
        do @(posedge clk); while (m_valid);
        start_clear = 1'b1;
        @(posedge clk);
        start_clear = 1'b0;
        wait_busy_high();
        wait_busy_low();
        chk     = 1'b1;
        chk_upd = 1'b1;
        for (int k = 0; k < 64; k++) begin
            chk_x = 10'(k % 8);
            chk_y = 10'(k / 8);
            chk_d = DW'(100);
            @(posedge clk);
        end
        chk_upd = 1'b0;
        do @(posedge clk); while (!upd_idle);

        // 1) cfg_en = 1：应剔除
        chk_exp_cull = 1'b1;
        chk_cfg_en   = 1'b1;
        chk_tag      = 32'h0000_00b1;
        chk_dmin     = DW'(101);
        chk_qry      = 1'b1;
        do @(posedge clk); while (!(s_valid && s_ready));
        chk_qry      = 1'b0;
        do @(posedge clk); while (chk_out != 1);
        if (chk_err) begin
            $display("TB_HIZ_BYPASS_CULL n=1 cull=%0b", m_cull);
            $fatal(1);
        end
        $display("TB_HIZ_BYPASS en=1 cull=%0b", chk_exp_cull);

        // 2) cfg_en = 0：4 条连送，全部 cull = 0、tag 按顺序、输出间隔 1 拍
        chk_exp_cull = 1'b0;
        chk_cfg_en   = 1'b0;
        chk_clear    = 1'b1;
        @(posedge clk);
        chk_clear    = 1'b0;
        // 直通时 s_ready 每拍都是 1：连送 4 拍就是 4 条
        chk_qry = 1'b1;
        for (int k = 0; k < 4; k++) begin
            chk_tag = 32'h0000_00c0 + 32'(k);
            @(posedge clk);
        end
        chk_qry = 1'b0;
        do @(posedge clk); while (chk_out != 4);
        // tag 顺序：输出与送入同序，最后一条是 0xc3，倒数第 4 条是 0xc0
        if (chk_err || (chk_gap_n != 3) || (chk_gap_min != 1)) begin
            $display("TB_HIZ_BYPASS_MISMATCH out=%0d gaps=%0d gap_min=%0d err=%0b",
                     chk_out, chk_gap_n, chk_gap_min, chk_err);
            $fatal(1);
        end
        chk     = 1'b0;
        $display("TB_HIZ_BYPASS en=0 n=4 cull=0 gap_min=%0d", chk_gap_min);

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
