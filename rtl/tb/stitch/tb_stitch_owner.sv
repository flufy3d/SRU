`default_nettype none
// 缝合单元顶层 sru_stitch 的查询口（oq_* / or_*）测试平台。
//
// 输入三路：
//   pi（面片信息，与 tb_stitch_top 同格式）、
//   in（顶点流，与 tb_stitch_top 同格式）、
//   q（查询：每条一个子片的接口片描述符 + 「在第几条 in 记录之前发」）。
// 输出两路：
//   out（缝合三角形，与 tb_stitch_top 相同）、
//   or （查询应答：n + 1 条，逐条按顺序比较）。
//
// 查询时机：每个子片的第一个顶点之前停住顶点流，等 DUT 的 `oq_ready` 连续 3 拍为高
// （以及这个子片的第一个顶点还没发出去），把这个子片的查询一条接一条发出去
// （上一条的 or_last 收到后再发下一条），全部应答收完再放这个子片的顶点。
// `oq_ready` 只看“没有待处理的接口片工作”，不看截取单元的 busy（它包含 cap_open
// 与面片信息 FIFO 非空），所以同一个面片的第二个及以后的子片也能查询。
//
// 面片信息流与 tb_stitch_top 一样预灌（多带一位 culled：被剔除的面片置 1）。
//
// 结束时打印 queries / lookups / hits / query_cycles 与三角形统计。lookups 只数
// 非笼顶点（num = 0 或 2^E 的应答不查，与 owner_stream 的 edge_lookups 统计相同）。
//
// 记录格式见 tools/rtl/vec.py，*_vec.svh 由仿真入口按字段表生成。

`include "pi_vec.svh"
`include "in_vec.svh"
`include "q_vec.svh"
`include "out_vec.svh"
`include "or_vec.svh"

// 没有随机空拍的数据源（pi / q 两路用）。来源：rtl/tb/stitch/tb_stitch_top.sv 的
// tb_stitch_pi_source（同一个握手规则，去掉随机门）。
module tb_owner_source #(parameter int RB = 4, parameter string ARG = "in") (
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

module tb_stitch_owner_core #(
    parameter int SLOTS = 2048,
    parameter int REUSE_GUARD = 256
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

    tb_owner_source #(.RB(PI_RB), .ARG("pi")) pi_src (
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

    vec_source #(.RB(IN_RB), .ARG("in"), .SALT(0)) src (
        .clk   (clk),
        .rst   (rst),
        .valid (src_valid),
        .ready (src_ready),
        .data  (src_data),
        .done  (src_done)
    );

    logic              q_valid;
    logic              q_ready;
    logic [Q_RW-1:0]   q_data;
    logic              q_done;

    tb_owner_source #(.RB(Q_RB), .ARG("q")) q_src (
        .clk   (clk),
        .rst   (rst),
        .valid (q_valid),
        .ready (q_ready),
        .data  (q_data),
        .done  (q_done)
    );

    // ---------------------------------------------------------------- 被测模块

    logic              v_ready;
    logic              v_enable;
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

    logic              oq_valid;
    logic              oq_ready;
    logic [15:0]       oq_eid;
    logic [4:0]        oq_e;
    logic [12:0]       oq_num0;
    logic              oq_flip;
    logic [5:0]        oq_n;
    logic              or_valid;
    logic              or_ready;
    logic [4:0]        or_t;
    logic              or_hit;
    logic signed [19:0] or_x, or_y;
    logic [27:0]       or_d;
    logic              or_dvalid;
    logic              or_last;

    sru_stitch #(.SLOTS(SLOTS), .REUSE_GUARD(REUSE_GUARD)) dut (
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
        .pi_culled  (pi_data[PI_CULLED_LSB +: PI_CULLED_W]),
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
        .oq_valid   (oq_valid),
        .oq_ready   (oq_ready),
        .oq_eid     (oq_eid),
        .oq_e       (oq_e),
        .oq_num0    (oq_num0),
        .oq_flip    (oq_flip),
        .oq_n       (oq_n),
        .or_valid   (or_valid),
        .or_ready   (or_ready),
        .or_t       (or_t),
        .or_hit     (or_hit),
        .or_x       (or_x),
        .or_y       (or_y),
        .or_d       (or_d),
        .or_dvalid  (or_dvalid),
        .or_last    (or_last),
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

    // ---------------------------------------------------------------- 顶点流 / 查询的闸门

    localparam logic [2:0]
        W_INIT  = 3'd0,     // 等 frame_start 的应答
        W_RUN   = 3'd1,     // 顶点流正常走
        W_WAIT  = 3'd2,     // 等 oq_ready 连续 3 拍为高
        W_ISSUE = 3'd3,     // 发 oq_valid
        W_RESP  = 3'd4;     // 收应答，直到 or_last

    logic [2:0]      w_state;
    logic            started;
    logic [31:0]     v_sent;         // in 流已经交给 DUT 的顶点数
    logic [1:0]      ready_cnt;      // oq_ready 连续为高的拍数

    // 查询
    logic [15:0]     qi_eid;
    logic [4:0]      qi_e;
    logic [12:0]     qi_num0;
    logic            qi_flip;
    logic [5:0]      qi_n;
    logic [14:0]     qi_n0;
    logic            q_outstanding;
    logic [31:0]     n_queries, n_responses, n_lookups, n_hits, query_cycles;

    wire logic [31:0] q_before_w = q_data[Q_BEFORE_LSB +: Q_BEFORE_W];

    // 查询流必须已经知道下一条（或已经到底），否则不放到边界的顶点。
    wire logic q_known = q_valid || q_done;
    wire logic q_gate  = q_valid && (q_before_w <= v_sent);

    assign v_enable  = started && (w_state == W_RUN) && q_known && !q_gate;
    assign src_ready = v_ready && v_enable;

    // 查询源：一条查询的应答收完（or_last 握手）才收下一条。
    assign q_ready = (w_state == W_RESP) && or_valid && or_ready && or_last;

    // 从查询源直接取字段（q_data 在收下之前保持不变）
    wire logic [15:0] oq_eid_next  = q_data[Q_EID_LSB  +: Q_EID_W];
    wire logic [4:0]  oq_e_next    = q_data[Q_E_LSB    +: Q_E_W];
    wire logic [12:0] oq_num0_next = q_data[Q_NUM0_LSB +: Q_NUM0_W];
    wire logic        oq_flip_next = q_data[Q_FLIP_LSB +: Q_FLIP_W];
    wire logic [5:0]  oq_n_next    = q_data[Q_N_LSB    +: Q_N_W];
    wire logic [14:0] oq_n0_next   = oq_flip_next
        ? ((15'd1 << oq_e_next) - ({2'b0, oq_num0_next} + {9'b0, oq_n_next}))
        : {2'b0, oq_num0_next};

    // 应答的规范参数与笼顶点判定（与 owner_stream 相同）
    wire logic [14:0] resp_num   = qi_n0 + {9'b0, or_t};
    wire logic [14:0] resp_two_e = 15'd1 << qi_e;
    wire logic        resp_cage  = (resp_num == '0) || (resp_num == resp_two_e);

    assign oq_valid = (w_state == W_ISSUE);
    assign oq_eid   = qi_eid;
    assign oq_e     = qi_e;
    assign oq_num0  = qi_num0;
    assign oq_flip  = qi_flip;
    assign oq_n     = qi_n;

    always_ff @(posedge clk) begin
        if (rst) begin
            w_state      <= W_INIT;
            v_sent       <= '0;
            ready_cnt    <= '0;
            qi_eid       <= '0;
            qi_e         <= '0;
            qi_num0      <= '0;
            qi_flip      <= '0;
            qi_n         <= '0;
            qi_n0        <= '0;
            q_outstanding<= 1'b0;
            n_queries    <= '0;
            n_responses  <= '0;
            n_lookups    <= '0;
            n_hits       <= '0;
            query_cycles <= '0;
        end else begin
            // ---- 顶点流计数 ----
            if (src_valid && src_ready) v_sent <= v_sent + 32'd1;

            // ---- 统计 ----
            if (q_outstanding) query_cycles <= query_cycles + 32'd1;
            if (or_valid && or_ready) begin
                n_responses <= n_responses + 32'd1;
                if (or_hit) n_hits <= n_hits + 32'd1;
                if (!resp_cage) n_lookups <= n_lookups + 32'd1;
            end

            // ---- 控制 ----
            case (w_state)
                W_INIT: begin
                    if (started) w_state <= W_RUN;
                end

                W_RUN: begin
                    if (q_valid && (q_before_w < v_sent)) begin
                        // 这个子片的第一个顶点已经发出去了，查询来不及了
                        $display("TB_OWNER_Q_LATE before=%0d sent=%0d",
                                 q_before_w, v_sent);
                        $fatal(1);
                    end
                    if (q_gate) begin
                        ready_cnt <= '0;
                        w_state   <= W_WAIT;
                    end
                end

                W_WAIT: begin
                    if (!oq_ready) begin
                        ready_cnt <= '0;
                    end else if (ready_cnt == 2'd2) begin
                        // oq_ready 连续 3 拍为高：锁存这条查询
                        qi_eid  <= oq_eid_next;
                        qi_e    <= oq_e_next;
                        qi_num0 <= oq_num0_next;
                        qi_flip <= oq_flip_next;
                        qi_n    <= oq_n_next;
                        qi_n0   <= oq_n0_next;
                        w_state <= W_ISSUE;
                    end else begin
                        ready_cnt <= ready_cnt + 2'd1;
                    end
                end

                W_ISSUE: begin
                    if (oq_ready) begin
                        n_queries     <= n_queries + 32'd1;
                        q_outstanding <= 1'b1;
                        w_state       <= W_RESP;
                    end
                end

                W_RESP: begin
                    if (or_valid && or_ready && or_last) begin
                        q_outstanding <= 1'b0;
                        w_state       <= W_RUN;
                    end
                end

                default: w_state <= W_INIT;
            endcase
        end
    end

    // ---------------------------------------------------------------- 输出记录打包（三角形）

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

    // ---------------------------------------------------------------- 输出记录打包（查询应答）

    logic              osnk_valid;
    logic              osnk_ready;
    logic [OR_RW-1:0]  osnk_data;
    logic              osnk_done;
    longint unsigned   osink_count;

    always_comb begin
        osnk_data = '0;
        osnk_data[OR_T_LSB  +: OR_T_W] = OR_T_W'(or_t);
        osnk_data[OR_HIT_LSB +: OR_HIT_W] = or_hit;
        osnk_data[OR_X_LSB  +: 24] = {{4{or_x[19]}}, or_x};
        osnk_data[OR_Y_LSB  +: 24] = {{4{or_y[19]}}, or_y};
        osnk_data[OR_D_LSB  +: OR_D_W] = or_d;
        osnk_data[OR_DVALID_LSB +: OR_DVALID_W] = or_dvalid;
        osnk_data[OR_LAST_LSB   +: OR_LAST_W]   = or_last;
    end

    assign osnk_valid = or_valid;
    assign or_ready   = osnk_ready;

    vec_sink #(.RB(OR_RB), .ARG("or"), .SALT(2)) osink (
        .clk   (clk),
        .rst   (rst),
        .valid (osnk_valid),
        .ready (osnk_ready),
        .data  (osnk_data),
        .done  (osnk_done),
        .count (osink_count)
    );

    // ---------------------------------------------------------------- 三角形统计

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

    // ---------------------------------------------------------------- 启动 / 收尾

    initial begin
        flush       = 1'b0;
        frame_start = 1'b0;
        started     = 1'b0;

        wait (rst == 1'b0);
        repeat (4) @(posedge clk);

        @(posedge clk);
        frame_start <= 1'b1;
        @(posedge clk);
        frame_start <= 1'b0;

        // 目录的 FRAME_START 应答（要等它清完启动表）
        wait (st_frame == 1'b1);
        repeat (2) @(posedge clk);
        started = 1'b1;

        wait ((src_done && pi_done && q_done) || err_pi);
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
        osink.close();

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
        $display("TB_STAT queries=%0d lookups=%0d hits=%0d query_cycles=%0d responses=%0d",
                 n_queries, n_lookups, n_hits, query_cycles, n_responses);
        $display("TB_DONE tris=%0d corners=%0d keep0=%0d pairs=%0d peak_slots=%0d cycles=%0d vlow_pct=%0d",
                 n_tri, n_corner, n_keep0, st_pairs, st_slots, cycle,
                 (v_win_cycles == 0) ? 0 : (100 * v_low_cycles / v_win_cycles));
        $finish;
    end

    // synthesis translate_off
    // 查询口的握手规则：valid 拉高后数据不变、直到握手；应答必须是 t = 0..n 连续。
    // 另外两条设计约定的定向检查（破坏实验靠它们抓）：
    //  (1) frame_start 要等后台配对链空再发给目录（上一帧的配对不能丢）；
    //  (2) oq_ready 要等最后一条顶点记录写进存储器（vtx_wr_pend）。
    always_ff @(posedge clk) begin
        if (!rst) begin
            if (oq_valid && oq_ready && !q_valid) begin
                $display("TB_OWNER_Q_GONE");
                $fatal(1);
            end
            if (or_valid && !(or_t <= qi_n) ) begin
                $display("TB_OWNER_OR_T t=%0d n=%0d", or_t, qi_n);
                $fatal(1);
            end
            if (dut.dir_s_valid && dut.dir_s_ready && (dut.dir_s_ev == 2'd2) &&
                !dut.bg_empty) begin
                $display("TB_STITCH_FRAME_EARLY");
                $fatal(1);
            end
            if (oq_ready && dut.vtx_wr_pend) begin
                $display("TB_STITCH_OQ_EARLY");
                $fatal(1);
            end
            // 收顶点的输入流水（va/vb/vw）还有数据时 quiet 不能为高，否则属主复制会
            // 在最后几条顶点写进边缓冲之前查边。破坏实验「quiet 不算新增的拍数」靠这条抓。
            if (dut.cap_quiet && (dut.u_cap.va_valid || dut.u_cap.vb_valid ||
                                  dut.u_cap.vw_valid)) begin
                $display("TB_STITCH_QUIET_WITH_VERTEX");
                $fatal(1);
            end
        end
    end
    // synthesis translate_on

endmodule

// 默认尺寸：SLOTS = 2048（顶点存储器 2048 × 17 项），REUSE_GUARD = 256。
module tb_stitch_owner #(parameter int SLOTS = 2048,
                         parameter int REUSE_GUARD = 256) ();
    tb_stitch_owner_core #(.SLOTS(SLOTS), .REUSE_GUARD(REUSE_GUARD)) u_core ();
endmodule

// 借位保护的专门用例：槽数取小（刚好够峰值）、门限取小，让保护规则频繁生效。
// 输出（三角形与查询应答）必须与同一场景的普通用例逐位相同。
module tb_stitch_owner_tight #(parameter int SLOTS = 120,
                               parameter int REUSE_GUARD = 2) ();
    tb_stitch_owner_core #(.SLOTS(SLOTS), .REUSE_GUARD(REUSE_GUARD)) u_core ();
endmodule

`default_nettype wire
