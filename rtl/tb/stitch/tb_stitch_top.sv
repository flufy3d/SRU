`default_nettype none
// 缝合单元顶层 sru_stitch 的测试平台。
//
// 两路输入：
//   pi（面片信息，一个提交的根面片一条，含之后被剔除的面片）、
//   in（顶点流，与送进微四边形组装单元的同一路），格式与 tb_edge_capture.sv 相同，
//   由 tools/rtl/cases_stitch_top.py 导出。
// 一路输出 out：每个缝合三角形一条（keep、四个角点的 x / y / d / u / v / 法线、
//   pid、local、corner、pad）。
//
// 启动顺序：复位后先给一拍 frame_start，等 DUT 的 st_frame（目录的 FRAME_START
// 应答）出现再放开顶点流；pi 源不受这个闸门限制（和 tb_edge_capture 一样先灌一段）。
// 顶点流读完、pi 流也读完以后给一拍 flush，等 busy 为低再收工。
//
// 结束时打印三角形数、其中 corner 的个数、keep = 0 的个数、配对数、目录的峰值
// 占用槽数（DUT 的 st_slots，就是应答里 SLOTS - 最小 nfree）、总拍数、v_ready 为低
// 的拍数占比，以及借位保护（T_GUARD）的拍数与进入次数（TB_GUARD 行）。
//
// 参数化变体（同一个 core）：`tb_stitch_top_tight`（槽数 / REUSE_GUARD 取小）、
// `tb_stitch_top_reframe`（顶点流结束后再补一拍 frame_start）、`tb_stitch_top_slow`
// （每收一个三角形压 m_ready 1000 拍、FIFO 深度取 24）。
//
// 顶点存储器没有上电初值（可综合代码里也没有）：没写过的项在仿真里是 X，读到它的
// 三角形叉积为 X、配对单元不发射，所以「读在写之前」一类的错误表现为记录数变少。
//
// 记录格式见 tools/rtl/vec.py，*_vec.svh 由仿真入口按字段表生成。

`include "pi_vec.svh"
`include "in_vec.svh"
`include "out_vec.svh"

// 面片信息源：与 vec_source 相同的握手规则，但没有随机空拍（pi 流要跑在顶点流前面，
// FIFO 满了 DUT 的 pi_ready 会挡住它）。来源：rtl/tb/common/vec_source.sv 去掉 bp 随机门
// （与 rtl/tb/stitch/tb_edge_capture.sv 里的 tb_edge_pi_source 相同）。
module tb_stitch_pi_source #(parameter int RB = 4, parameter string ARG = "pi") (
    input  wire logic        clk,
    input  wire logic        rst,
    output logic             valid,
    input  wire logic        ready,
    output logic [RB*8-1:0]  data,
    output logic             done
);

    localparam int W = RB * 8;

    int              fd;
    string           path;
    int              nread;
    logic [W-1:0]    rd;
    logic            eof;

    initial begin
        path = "";
        void'($value$plusargs({ARG, "=%s"}, path));
        if (path == "") begin
            $display("VEC_SOURCE_NOARG %s", ARG);
            $fatal(1);
        end
        fd = $fopen(path, "rb");
        if (fd == 0) begin
            $display("VEC_SOURCE_OPEN %s path=%s", ARG, path);
            $fatal(1);
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            valid <= 1'b0;
            data  <= '0;
            eof   <= 1'b0;
            done  <= 1'b0;
        end else begin
            if (valid && ready) begin
                nread = $fread(rd, fd);
                if (nread == 0) begin
                    $fclose(fd);
                    eof   <= 1'b1;
                    valid <= 1'b0;
                end else if (nread != RB) begin
                    $display("VEC_SOURCE_SHORT %s bytes=%0d record_bytes=%0d",
                             ARG, nread, RB);
                    $fatal(1);
                end else begin
                    valid <= 1'b1;
                    data  <= rd;
                end
            end else if (!valid && !eof) begin
                nread = $fread(rd, fd);
                if (nread == 0) begin
                    $fclose(fd);
                    eof <= 1'b1;
                end else if (nread != RB) begin
                    $display("VEC_SOURCE_SHORT %s bytes=%0d record_bytes=%0d",
                             ARG, nread, RB);
                    $fatal(1);
                end else begin
                    valid <= 1'b1;
                    data  <= rd;
                end
            end
            done <= eof && !valid;
        end
    end

endmodule

module tb_stitch_top_core #(
    parameter int SLOTS = 2048,         // 顶点存储器槽数（破坏实验把它改成 64）
    parameter int REUSE_GUARD = 256,    // 槽重用保护的分配次数门限
    parameter int PDEPTH = 64,          // 配对 FIFO 深度
    parameter int EARLY_FRAME = 0,      // 1 = 顶点流结束后再给一拍 frame_start（测等待判据）
    parameter int SLOW_SINK = 0         // > 0 = 每收一个三角形把 m_ready 压住这么多拍
) ();

    // 目录能寻址的槽数：sru_stitch_dir 的基地址是 15 位（槽号 × 17 ≤ 32767）
    localparam int DIR_SLOTS = (SLOTS < 1927) ? SLOTS : 1927;

    // ---------------------------------------------------------------- 时钟 / 复位

    logic            clk;
    logic            rst;
    longint unsigned cycle;

    tb_clkrst u_clkrst (
        .clk   (clk),
        .rst   (rst),
        .cycle (cycle)
    );

    // ---------------------------------------------------------------- 输入流

    logic              pi_valid;
    logic              pi_ready;
    logic [PI_RW-1:0]  pi_data;
    logic              pi_done;

    tb_stitch_pi_source #(.RB(PI_RB), .ARG("pi")) pi_src (
        .clk   (clk),
        .rst   (rst),
        .valid (pi_valid),
        .ready (pi_ready),
        .data  (pi_data),
        .done  (pi_done)
    );

    logic              src_valid;
    logic              src_ready;
    logic [IN_RW-1:0]  src_data;
    logic              src_done;
    logic              v_enable;

    vec_source #(.RB(IN_RB), .ARG("in"), .SALT(0)) src (
        .clk   (clk),
        .rst   (rst),
        .valid (src_valid),
        .ready (src_ready),
        .data  (src_data),
        .done  (src_done)
    );

    // ---------------------------------------------------------------- 被测模块

    logic              v_ready;
    logic              busy;
    logic              m_valid;
    logic              m_ready;
    logic              m_keep;
    logic [4*20-1:0]   m_x;
    logic [4*20-1:0]   m_y;
    logic [4*28-1:0]   m_d;
    logic [4*32-1:0]   m_u;
    logic [4*32-1:0]   m_v;
    logic [4*48-1:0]   m_ext;
    logic [13:0]       m_pid;
    logic [7:0]        m_local;
    logic              m_corner;
    logic              m_pad;
    logic              err_full, err_lines, err_pi, err_pairq;
    logic [31:0]       st_pairs;
    logic [$clog2(SLOTS):0] st_slots;
    logic              st_frame;
    logic              flush;
    logic              frame_start;

    sru_stitch #(.SLOTS(SLOTS), .PDEPTH(PDEPTH), .REUSE_GUARD(REUSE_GUARD)) dut (
        .clk        (clk),
        .rst        (rst),
        .pi_valid   (pi_valid),
        .pi_ready   (pi_ready),
        .pi_pid     (pi_data[PI_PID_LSB    +: PI_PID_W]),
        .pi_eid     ({pi_data[PI_EID3_LSB  +: PI_EID3_W],
                      pi_data[PI_EID2_LSB  +: PI_EID2_W],
                      pi_data[PI_EID1_LSB  +: PI_EID1_W],
                      pi_data[PI_EID0_LSB  +: PI_EID0_W]}),
        .pi_flip    (pi_data[PI_FLIP_LSB   +: PI_FLIP_W]),
        .pi_count   ({pi_data[PI_COUNT3_LSB +: PI_COUNT3_W],
                      pi_data[PI_COUNT2_LSB +: PI_COUNT2_W],
                      pi_data[PI_COUNT1_LSB +: PI_COUNT1_W],
                      pi_data[PI_COUNT0_LSB +: PI_COUNT0_W]}),
        .pi_culled  (1'b0),
        .v_valid    (src_valid && v_enable),
        .v_ready    (v_ready),
        .v_pid      (src_data[IN_PID_LSB  +: IN_PID_W]),
        .v_ku       (src_data[IN_KU_LSB   +: IN_KU_W]),
        .v_kv       (src_data[IN_KV_LSB   +: IN_KV_W]),
        .v_su       (src_data[IN_SU_LSB   +: IN_SU_W]),
        .v_sv       (src_data[IN_SV_LSB   +: IN_SV_W]),
        .v_iu       (src_data[IN_IU_LSB   +: IN_IU_W]),
        .v_iv       (src_data[IN_IV_LSB   +: IN_IV_W]),
        .v_ju       (src_data[IN_JU_LSB   +: IN_JU_W]),
        .v_jv       (src_data[IN_JV_LSB   +: IN_JV_W]),
        .v_x        (src_data[IN_X_LSB    +: IN_X_W]),
        .v_y        (src_data[IN_Y_LSB    +: IN_Y_W]),
        .v_d        (src_data[IN_D_LSB    +: IN_D_W]),
        .v_dvalid   (src_data[IN_DVALID_LSB +: IN_DVALID_W]),
        .v_n        (src_data[IN_N_LSB    +: IN_N_W]),
        .flush      (flush),
        .frame_start(frame_start),
        // 查询口暂不使用：oq_valid = 0、or_ready = 1（默认行为与拍数不变）
        .oq_valid   (1'b0),
        .oq_ready   (),
        .oq_eid     (16'd0),
        .oq_e       (5'd0),
        .oq_num0    (13'd0),
        .oq_flip    (1'b0),
        .oq_n       (6'd0),
        .or_valid   (),
        .or_ready   (1'b1),
        .or_t       (),
        .or_hit     (),
        .or_x       (),
        .or_y       (),
        .or_d       (),
        .or_dvalid  (),
        .or_last    (),
        .busy       (busy),
        .m_valid    (m_valid),
        .m_ready    (m_ready),
        .m_keep     (m_keep),
        .m_x        (m_x),
        .m_y        (m_y),
        .m_d        (m_d),
        .m_u        (m_u),
        .m_v        (m_v),
        .m_ext      (m_ext),
        .m_pid      (m_pid),
        .m_local    (m_local),
        .m_corner   (m_corner),
        .m_pad      (m_pad),
        .err_full   (err_full),
        .err_lines  (err_lines),
        .err_pi     (err_pi),
        .err_pairq  (err_pairq),
        .st_pairs   (st_pairs),
        .st_slots   (st_slots),
        .st_frame   (st_frame)
    );

    assign src_ready = v_ready && v_enable;

    // 顶点存储器**不**预置：可综合代码没有上电初值，仿真里读到没写过的项是 X。
    // 「读在写之前」这类破坏实验因此表现为那些三角形的叉积是 X（配对单元不发射）、
    // 记录数变少，由比较器报不一致；测试平台不替 RTL 补初值。

    // ---------------------------------------------------------------- 输出记录打包
    // 每个字段按 vec.py 的字节槽右对齐；有符号字段把符号补进字节槽的高位。

    logic              snk_valid;
    logic              snk_ready;
    logic [OUT_RW-1:0] snk_data;
    logic              snk_done;
    longint unsigned   sink_count;

    always_comb begin
        snk_data = '0;
        snk_data[OUT_KEEP_LSB +: OUT_KEEP_W] = m_keep;
        // 角点 0 = apex
        snk_data[OUT_X0_LSB +: 24] = {{4{m_x[19]}}, m_x[0  +: 20]};
        snk_data[OUT_Y0_LSB +: 24] = {{4{m_y[19]}}, m_y[0  +: 20]};
        snk_data[OUT_D0_LSB +: OUT_D0_W] = {4'd0,            m_d[0  +: 28]};
        snk_data[OUT_U0_LSB +: OUT_U0_W] =                   m_u[0  +: 32];
        snk_data[OUT_V0_LSB +: OUT_V0_W] =                   m_v[0  +: 32];
        snk_data[OUT_N0_LSB +: OUT_N0_W] =                   m_ext[0 +: 48];
        // 角点 1 = a
        snk_data[OUT_X1_LSB +: 24] = {{4{m_x[39]}}, m_x[20 +: 20]};
        snk_data[OUT_Y1_LSB +: 24] = {{4{m_y[39]}}, m_y[20 +: 20]};
        snk_data[OUT_D1_LSB +: OUT_D1_W] = {4'd0,            m_d[28 +: 28]};
        snk_data[OUT_U1_LSB +: OUT_U1_W] =                   m_u[32 +: 32];
        snk_data[OUT_V1_LSB +: OUT_V1_W] =                   m_v[32 +: 32];
        snk_data[OUT_N1_LSB +: OUT_N1_W] =                   m_ext[48 +: 48];
        // 角点 2 = b
        snk_data[OUT_X2_LSB +: 24] = {{4{m_x[59]}}, m_x[40 +: 20]};
        snk_data[OUT_Y2_LSB +: 24] = {{4{m_y[59]}}, m_y[40 +: 20]};
        snk_data[OUT_D2_LSB +: OUT_D2_W] = {4'd0,            m_d[56 +: 28]};
        snk_data[OUT_U2_LSB +: OUT_U2_W] =                   m_u[64 +: 32];
        snk_data[OUT_V2_LSB +: OUT_V2_W] =                   m_v[64 +: 32];
        snk_data[OUT_N2_LSB +: OUT_N2_W] =                   m_ext[96 +: 48];
        // 角点 3 = apex
        snk_data[OUT_X3_LSB +: 24] = {{4{m_x[79]}}, m_x[60 +: 20]};
        snk_data[OUT_Y3_LSB +: 24] = {{4{m_y[79]}}, m_y[60 +: 20]};
        snk_data[OUT_D3_LSB +: OUT_D3_W] = {4'd0,            m_d[84 +: 28]};
        snk_data[OUT_U3_LSB +: OUT_U3_W] =                   m_u[96 +: 32];
        snk_data[OUT_V3_LSB +: OUT_V3_W] =                   m_v[96 +: 32];
        snk_data[OUT_N3_LSB +: OUT_N3_W] =                   m_ext[144 +: 48];
        snk_data[OUT_PID_LSB    +: OUT_PID_W]    = m_pid;
        snk_data[OUT_LOCAL_LSB  +: OUT_LOCAL_W]  = m_local;
        snk_data[OUT_CORNER_LSB +: OUT_CORNER_W] = m_corner;
        snk_data[OUT_PAD_LSB    +: OUT_PAD_W]    = m_pad;
    end

    // 慢接收端（破坏实验 / 填 FIFO 用）：收一个三角形后压住 m_ready 若干拍
    logic [15:0] stall_cnt;
    assign snk_valid = m_valid && (stall_cnt == '0);
    assign m_ready   = (stall_cnt == '0) && snk_ready;

    always_ff @(posedge clk) begin
        if (rst) begin
            stall_cnt <= '0;
        end else if (m_valid && m_ready && (SLOW_SINK != 0)) begin
            stall_cnt <= 16'(SLOW_SINK);
        end else if (stall_cnt != '0) begin
            stall_cnt <= stall_cnt - 16'(1);
        end
    end

    vec_sink #(.RB(OUT_RB), .ARG("out"), .SALT(1)) sink (
        .clk   (clk),
        .rst   (rst),
        .valid (snk_valid),
        .ready (snk_ready),
        .data  (snk_data),
        .done  (snk_done),
        .count (sink_count)
    );

    // ---------------------------------------------------------------- 统计

    longint unsigned n_tri;
    longint unsigned n_corner;
    longint unsigned n_keep0;
    longint unsigned v_low_cycles;
    longint unsigned v_win_cycles;
    longint unsigned guard_cycles;      // 借位保护生效（T_GUARD）的拍数
    longint unsigned guard_enters;      // 进 T_GUARD 的次数
    logic [2:0]      t_prev;

    always_ff @(posedge clk) begin
        if (rst) begin
            n_tri        <= 0;
            n_corner     <= 0;
            n_keep0      <= 0;
            v_low_cycles <= 0;
            v_win_cycles <= 0;
            guard_cycles <= 0;
            guard_enters <= 0;
            t_prev       <= 3'd0;
        end else begin
            if (v_enable && !src_done) begin
                v_win_cycles <= v_win_cycles + 1;
                if (!v_ready) v_low_cycles <= v_low_cycles + 1;
            end
            if (m_valid && m_ready) begin
                n_tri <= n_tri + 1;
                if (m_corner) n_corner <= n_corner + 1;
                if (!m_keep)  n_keep0  <= n_keep0 + 1;
            end
            // T_GUARD = 3'd4（借位保护），层次引用只观察
            if (dut.t_state == 3'd4) guard_cycles <= guard_cycles + 1;
            if ((dut.t_state == 3'd4) && (t_prev != 3'd4)) guard_enters <= guard_enters + 1;
            t_prev <= dut.t_state;
        end
    end

    // ---------------------------------------------------------------- 启动

    initial begin
        flush       = 1'b0;
        frame_start = 1'b0;
        v_enable    = 1'b0;

        wait (rst == 1'b0);
        repeat (4) @(posedge clk);

        @(posedge clk);
        frame_start <= 1'b1;
        @(posedge clk);
        frame_start <= 1'b0;

        // 目录的 FRAME_START 应答（要等它清完启动表）
        wait (st_frame == 1'b1);
        repeat (2) @(posedge clk);
        v_enable <= 1'b1;

        wait ((src_done && pi_done) || err_pi);
        if (!err_pi) begin
            @(posedge clk);
            flush <= 1'b1;
            @(posedge clk);
            flush <= 1'b0;
            // 这一帧的事件都送进目录了、配对可能还在后台做：再给一拍 frame_start，
            // DUT 必须等后台配对链空才把 FRAME_START 发给目录（见 tb 的性质检查）。
            if (EARLY_FRAME != 0) begin
                wait (dut.cap_quiet);
                @(posedge clk);
                frame_start <= 1'b1;
                @(posedge clk);
                frame_start <= 1'b0;
            end
        end
        repeat (4) @(posedge clk);

        wait (!busy || err_pi);
        repeat (20) @(posedge clk);
        sink.close();

        if (err_pi)     $display("TB_STITCH_ERR_PI");
        if (err_full)   $display("TB_STITCH_ERR_FULL");
        if (err_lines)  $display("TB_STITCH_ERR_LINES");
        if (err_pairq)  $display("TB_STITCH_ERR_PAIRQ");
        $display("TB_READY v_low=%0d v_win=%0d pct=%0d",
                 v_low_cycles, v_win_cycles,
                 (v_win_cycles == 0) ? 0 : (100 * v_low_cycles / v_win_cycles));
        $display("TB_SLOTS peak=%0d dir_slots=%0d mem_slots=%0d pairs=%0d",
                 st_slots, DIR_SLOTS, SLOTS, st_pairs);
        $display("TB_GUARD cycles=%0d enters=%0d", guard_cycles, guard_enters);
        $display("TB_DONE tris=%0d corners=%0d keep0=%0d pairs=%0d peak_slots=%0d cycles=%0d vlow_pct=%0d",
                 n_tri, n_corner, n_keep0, st_pairs, st_slots, cycle,
                 (v_win_cycles == 0) ? 0 : (100 * v_low_cycles / v_win_cycles));
        $finish;
    end

    // synthesis translate_off
    // 定向检查：frame_start 要等后台配对链空再发给目录（上一帧的配对不能丢）。
    always_ff @(posedge clk) begin
        if (!rst) begin
            if (dut.dir_s_valid && dut.dir_s_ready && (dut.dir_s_ev == 2'd2) &&
                !dut.bg_empty) begin
                $display("TB_STITCH_FRAME_EARLY");
                $fatal(1);
            end
        end
    end
    // synthesis translate_on

endmodule

// 默认尺寸：SLOTS = 2048（顶点存储器 2048 × 17 项），REUSE_GUARD = 256。破坏实验把 SLOTS
// 改成 64。
module tb_stitch_top #(parameter int SLOTS = 2048,
                       parameter int REUSE_GUARD = 256) ();
    tb_stitch_top_core #(.SLOTS(SLOTS), .REUSE_GUARD(REUSE_GUARD)) u_core ();
endmodule

// 借位保护的专门用例：槽数取小（刚好够峰值）、门限取小，让保护规则频繁生效。
// 输出必须与同一场景的普通用例逐位相同。
module tb_stitch_top_tight #(parameter int SLOTS = 120,
                             parameter int REUSE_GUARD = 8) ();
    tb_stitch_top_core #(.SLOTS(SLOTS), .REUSE_GUARD(REUSE_GUARD)) u_core ();
endmodule

// frame_start 等待判据的专门用例：顶点流结束后再给一拍 frame_start（这时后台配对链
// 可能还没空）。DUT 必须等链空才发给目录，三角形流与普通用例相同。
module tb_stitch_top_reframe #(parameter int SLOTS = 2048,
                               parameter int REUSE_GUARD = 256) ();
    tb_stitch_top_core #(.SLOTS(SLOTS), .REUSE_GUARD(REUSE_GUARD),
                         .EARLY_FRAME(1)) u_core ();
endmodule

// 慢接收端用例：每收一个三角形把 m_ready 压住 1000 拍，配对 FIFO 会积压（深度取 24 =
// 12 个预留空位 + 一条事件最多 12 条配对）。收 PIECE 前的空位检查靠它验证。
module tb_stitch_top_slow #(parameter int SLOTS = 2048,
                            parameter int REUSE_GUARD = 256,
                            parameter int PDEPTH = 24) ();
    tb_stitch_top_core #(.SLOTS(SLOTS), .REUSE_GUARD(REUSE_GUARD),
                         .PDEPTH(PDEPTH), .SLOW_SINK(1000)) u_core ();
endmodule

`default_nettype wire
