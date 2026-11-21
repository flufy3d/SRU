`default_nettype none
// 缝合的边截取单元 sru_edge_capture 的测试平台。
//
// 一路输入 pi（面片信息，一个提交的根面片一条）、一路输入 in（顶点流，与
// sru_quad_assemble 的输入相同），一路输出 out（rec + 事件字段 + t + 顶点字段）。
//
// pi 的源是本文件里的 tb_edge_pi_source：它不像 vec_source 那样随机空拍，而是只要有
// 下一条就一直 valid（pi 流要跑在顶点流前面，FIFO 满了 DUT 的 pi_ready 会挡住它）。
// in 用通用的 vec_source，`+bp` 的随机空拍作用在顶点流上。
//
// 启动顺序：pi 源先灌 16 条（或整个 pi 流只有不到 16 条时等它读完），再放开顶点流
// （v_enable），保证第一个面片的顶点到达时它的面片信息已经在 FIFO 里。两条输入流都
// done 之后给一拍 flush，等 DUT 排空（busy 为低）再收工。
//
// 记录格式见 tools/rtl/vec.py；*_vec.svh 由仿真入口按字段表生成。一种记录里用不到
// 的字段 DUT 输出 0，这里按位原样打包。

`include "pi_vec.svh"
`include "in_vec.svh"
`include "out_vec.svh"

// 面片信息源：与 vec_source 相同的握手规则，但没有随机空拍（bp = 0），
// 记录格式见 tools/rtl/vec.py。来源：rtl/tb/common/vec_source.sv 去掉 bp 随机门。
module tb_edge_pi_source #(parameter int RB = 4, parameter string ARG = "pi") (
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

module tb_edge_capture;

    // 顶点记录在 m_vtx 里的字段位置（与 sru_edge_capture.sv 的注释相同）
    localparam int MV_X_LSB      = 0;
    localparam int MV_Y_LSB      = 20;
    localparam int MV_IX_LSB     = 40;
    localparam int MV_IY_LSB     = 60;
    localparam int MV_D_LSB      = 80;
    localparam int MV_U_LSB      = 108;
    localparam int MV_V_LSB      = 140;
    localparam int MV_N_LSB      = 172;
    localparam int MV_DVALID_LSB = 220;

    logic              clk;
    logic              rst;
    longint unsigned   cycle;

    // pi 流
    logic              pi_valid;
    logic              pi_ready;
    logic [PI_RW-1:0]  pi_data;
    logic              pi_done;

    // 顶点流
    logic              src_valid;
    logic              src_ready;
    logic [IN_RW-1:0]  src_data;
    logic              src_done;
    logic              v_enable;
    longint unsigned   pi_pushes;

    // out 流
    logic              snk_valid;
    logic              snk_ready;
    logic [OUT_RW-1:0] snk_data;
    logic              snk_done;
    longint unsigned   sink_count;

    // DUT 端口
    logic              v_ready;
    logic              m_valid;
    logic              m_ready;
    logic [1:0]        m_rec;
    logic [151:0]      m_event;
    logic [4:0]        m_t;
    logic [220:0]      m_vtx;
    logic              busy;
    logic              err_pi;
    logic              flush;

    tb_clkrst u_clkrst (
        .clk   (clk),
        .rst   (rst),
        .cycle (cycle)
    );

    // ---- 面片信息源（不随机空拍） ----
    tb_edge_pi_source #(.RB(PI_RB), .ARG("pi")) pi_src (
        .clk   (clk),
        .rst   (rst),
        .valid (pi_valid),
        .ready (pi_ready),
        .data  (pi_data),
        .done  (pi_done)
    );

    // ---- 顶点流的源（+bp 的随机空拍作用在这里） ----
    vec_source #(.RB(IN_RB), .ARG("in"), .SALT(0)) src (
        .clk   (clk),
        .rst   (rst),
        .valid (src_valid),
        .ready (src_ready),
        .data  (src_data),
        .done  (src_done)
    );

    // 顶点流要等 pi 先跑一段；之后一直放开。
    assign src_ready = v_ready && v_enable;

    // ---- 被测模块 ----
    sru_edge_capture dut (
        .clk      (clk),
        .rst      (rst),
        .pi_valid (pi_valid),
        .pi_ready (pi_ready),
        .pi_pid   (pi_data[PI_PID_LSB    +: PI_PID_W]),
        .pi_eid   ({pi_data[PI_EID3_LSB  +: PI_EID3_W],
                    pi_data[PI_EID2_LSB  +: PI_EID2_W],
                    pi_data[PI_EID1_LSB  +: PI_EID1_W],
                    pi_data[PI_EID0_LSB  +: PI_EID0_W]}),
        .pi_flip  (pi_data[PI_FLIP_LSB   +: PI_FLIP_W]),
        .pi_count ({pi_data[PI_COUNT3_LSB +: PI_COUNT3_W],
                    pi_data[PI_COUNT2_LSB +: PI_COUNT2_W],
                    pi_data[PI_COUNT1_LSB +: PI_COUNT1_W],
                    pi_data[PI_COUNT0_LSB +: PI_COUNT0_W]}),
        .pi_culled(1'b0),
        .v_valid  (src_valid && v_enable),
        .v_ready  (v_ready),
        .v_pid    (src_data[IN_PID_LSB +: IN_PID_W]),
        .v_ku     (src_data[IN_KU_LSB  +: IN_KU_W]),
        .v_kv     (src_data[IN_KV_LSB  +: IN_KV_W]),
        .v_su     (src_data[IN_SU_LSB  +: IN_SU_W]),
        .v_sv     (src_data[IN_SV_LSB  +: IN_SV_W]),
        .v_iu     (src_data[IN_IU_LSB  +: IN_IU_W]),
        .v_iv     (src_data[IN_IV_LSB  +: IN_IV_W]),
        .v_ju     (src_data[IN_JU_LSB  +: IN_JU_W]),
        .v_jv     (src_data[IN_JV_LSB  +: IN_JV_W]),
        .v_x      (src_data[IN_X_LSB   +: IN_X_W]),
        .v_y      (src_data[IN_Y_LSB   +: IN_Y_W]),
        .v_d      (src_data[IN_D_LSB   +: IN_D_W]),
        .v_dvalid (src_data[IN_DVALID_LSB +: IN_DVALID_W]),
        .v_n      (src_data[IN_N_LSB   +: IN_N_W]),
        .flush    (flush),
        .busy     (busy),
        .m_valid  (m_valid),
        .m_ready  (m_ready),
        .m_rec    (m_rec),
        .m_event  (m_event),
        .m_t      (m_t),
        .m_vtx    (m_vtx),
        .err_pi   (err_pi)
    );

    // ---- 输出记录的打包 ----
    // 记录里每个字段按 vec.py 的字节槽右对齐；有符号字段把符号补进字节槽的高位。
    always_comb begin
        snk_data = '0;
        snk_data[OUT_REC_LSB     +: 8]  = {6'd0, m_rec};
        snk_data[OUT_EV_LSB      +: 8]  = {6'd0, m_event[0 +: 2]};
        snk_data[OUT_KIND_LSB    +: 8]  = {7'd0, m_event[2 +: 1]};
        snk_data[OUT_KEY_LSB     +: 24] = {3'd0, m_event[3 +: 21]};
        snk_data[OUT_ORIG_LSB    +: 16] = {2'd0, m_event[24 +: 14]};
        snk_data[OUT_HI_LSB      +: 8]  = {7'd0, m_event[38 +: 1]};
        snk_data[OUT_COUNT_LSB   +: 8]  = {5'd0, m_event[39 +: 3]};
        snk_data[OUT_N_LSB       +: 8]  = {2'd0, m_event[42 +: 6]};
        snk_data[OUT_NUM0_LSB    +: 16] = {3'd0, m_event[48 +: 13]};
        snk_data[OUT_E_LSB       +: 16] = {2'd0, m_event[61 +: 14]};
        snk_data[OUT_FLIP_LSB    +: 8]  = {7'd0, m_event[75 +: 1]};
        snk_data[OUT_KEY0_LSB    +: 16] = m_event[76  +: 16];
        snk_data[OUT_KEY1_LSB    +: 16] = m_event[92  +: 16];
        snk_data[OUT_KEY2_LSB    +: 16] = m_event[108 +: 16];
        snk_data[OUT_KEY3_LSB    +: 16] = m_event[124 +: 16];
        snk_data[OUT_COUNT0_LSB  +: 8]  = {5'd0, m_event[140 +: 3]};
        snk_data[OUT_COUNT1_LSB  +: 8]  = {5'd0, m_event[143 +: 3]};
        snk_data[OUT_COUNT2_LSB  +: 8]  = {5'd0, m_event[146 +: 3]};
        snk_data[OUT_COUNT3_LSB  +: 8]  = {5'd0, m_event[149 +: 3]};
        snk_data[OUT_T_LSB       +: 8]  = {3'd0, m_t};
        snk_data[OUT_DVALID_LSB  +: 8]  = {7'd0, m_vtx[MV_DVALID_LSB +: 1]};
        snk_data[OUT_NZ_LSB      +: 16] = m_vtx[MV_N_LSB + 32 +: 16];
        snk_data[OUT_NY_LSB      +: 16] = m_vtx[MV_N_LSB + 16 +: 16];
        snk_data[OUT_NX_LSB      +: 16] = m_vtx[MV_N_LSB      +: 16];
        snk_data[OUT_V_LSB       +: 32] = m_vtx[MV_V_LSB +: 32];
        snk_data[OUT_U_LSB       +: 32] = m_vtx[MV_U_LSB +: 32];
        snk_data[OUT_D_LSB       +: 32] = {4'd0, m_vtx[MV_D_LSB +: 28]};
        snk_data[OUT_IY_LSB      +: 24] = {{4{m_vtx[MV_IY_LSB + 19]}},
                                           m_vtx[MV_IY_LSB +: 20]};
        snk_data[OUT_IX_LSB      +: 24] = {{4{m_vtx[MV_IX_LSB + 19]}},
                                           m_vtx[MV_IX_LSB +: 20]};
        snk_data[OUT_Y_LSB       +: 24] = {{4{m_vtx[MV_Y_LSB + 19]}},
                                           m_vtx[MV_Y_LSB +: 20]};
        snk_data[OUT_X_LSB       +: 24] = {{4{m_vtx[MV_X_LSB + 19]}},
                                           m_vtx[MV_X_LSB +: 20]};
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

    // ---- 启动闸门与统计 ----
    longint unsigned v_low_cycles;      // 顶点源放开后 v_ready 为低的拍数
    longint unsigned v_win_cycles;      // 顶点源放开的拍数
    longint unsigned n_piece;
    longint unsigned n_vert;
    longint unsigned n_pd;

    always_ff @(posedge clk) begin
        if (rst) begin
            v_enable    <= 1'b0;
            pi_pushes   <= 0;
            v_low_cycles <= 0;
            v_win_cycles <= 0;
            n_piece     <= 0;
            n_vert      <= 0;
            n_pd        <= 0;
        end else begin
            if (pi_valid && pi_ready) pi_pushes <= pi_pushes + 1;
            if ((pi_pushes >= 16) || pi_done) v_enable <= 1'b1;

            if (v_enable && !src_done) begin
                v_win_cycles <= v_win_cycles + 1;
                if (!v_ready) v_low_cycles <= v_low_cycles + 1;
            end

            if (m_valid && m_ready) begin
                if (m_rec == 2'd0) n_piece <= n_piece + 1;
                else if (m_rec == 2'd1) n_vert <= n_vert + 1;
                else if (m_rec == 2'd2) n_pd <= n_pd + 1;
            end
        end
    end

    initial begin
        flush = 1'b0;
        wait (rst == 1'b0);
        repeat (2) @(posedge clk);

        wait ((src_done && pi_done) || err_pi);
        if (!err_pi) begin
            @(posedge clk);
            flush <= 1'b1;
            @(posedge clk);
            flush <= 1'b0;
        end
        repeat (4) @(posedge clk);

        wait (!busy || err_pi);
        repeat (20) @(posedge clk);
        sink.close();
        if (err_pi) $display("TB_EDGE_ERR_PI");
        $display("TB_READY v_low=%0d v_win=%0d pct=%0d",
                 v_low_cycles, v_win_cycles,
                 (v_win_cycles == 0) ? 0 : (100 * v_low_cycles / v_win_cycles));
        $display("TB_DONE records=%0d pieces=%0d verts=%0d patch_done=%0d cycles=%0d",
                 sink_count, n_piece, n_vert, n_pd, cycle);
        $finish;
    end

endmodule
`default_nettype wire
