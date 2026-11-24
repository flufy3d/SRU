`default_nettype none
// `sru_patch_feed` + `sru_rd_adapt` 的测试平台：从 DDR 存储模型读根面片表，
// 输出的 `s_*` 流与向量里的记录逐字段比较。
//
// 输入：
//   `frames` 流：每帧一条（base / count），按顺序发 start；
//   `mem` 映像：512 位字，第 i 条对应字地址 i（根面片表按 base 摆在里面）。
// 下游：`s` 流由 vec_sink 收（+bp 随机 ready），记录字段与 `GBUF_IN_FIELDS_STITCH`
// 相同（pid / eid0..3 / flip / count0..3 / p_a_b_c）。
//
// 每帧核对：done 恰好一拍、done 时 busy 已经落下、帧内 busy 曾拉高、err 保持 0；
// 还检查 s_valid 在等待 s_ready 时字段不变。最后打印 TB_STAT 与 TB_DONE。
`include "frames_vec.svh"
`include "s_vec.svh"

// 控制点按 sru_gbuf_lanes 的排法拼进输出记录：p[a][b][c] 在
// [((a*4+b)*3+c)*32 +: 32]，与 tb_gbuf_pipe 的 GP_CTRL 相同。
`define SF_CTRL(a, b, c) \
    s_rec[S_P_``a``_``b``_``c``_LSB +: 32] = \
        ad_s_p[(((a)*4 + (b))*3 + (c))*32 +: 32];

module tb_patch_feed ();

    localparam int HALF_NS    = 5;
    localparam int RST_CYCLES = 8;
    localparam int MEM_WORDS  = 1 << 15;

    localparam int ST_IDLE   = 0;
    localparam int ST_WAIT   = 1;
    localparam int ST_GAP    = 2;
    localparam int ST_FINISH = 3;

    logic            clk;
    logic            rst;
    longint unsigned cycle;
    longint unsigned timeout;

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
        timeout = 64'd5_000_000;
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

    // ---- 帧表 ----
    logic               frm_valid, frm_ready;
    logic [FRAMES_RW-1:0] frm_data;
    logic               frm_done;

    vec_source #(.RB(FRAMES_RB), .ARG("frames"), .SALT(0)) u_frm (
        .clk (clk), .rst (rst),
        .valid (frm_valid), .ready (frm_ready), .data (frm_data), .done (frm_done)
    );

    logic [24:0] cfg_base;
    logic [15:0] cfg_count;
    assign cfg_base  = frm_data[FRAMES_BASE_LSB  +: 25];
    assign cfg_count = frm_data[FRAMES_COUNT_LSB +: 16];

    // ---- DDR 存储模型（单字读）----
    logic         mem_c_valid, mem_c_ready;
    logic [24:0]  mem_c_addr;
    logic         mem_r_valid, mem_r_ready;
    logic [511:0] mem_r_data;
    logic         mem_done;
    logic [31:0]  mem_n_cmds, mem_n_words;

    tb_ddr_rd_model #(
        .MEM_WORDS (MEM_WORDS),
        .BASE      (25'd0),
        .QDEPTH    (64)
    ) u_mem (
        .clk      (clk),
        .rst      (rst),
        .c_valid  (mem_c_valid),
        .c_ready  (mem_c_ready),
        .c_addr   (mem_c_addr),
        .r_valid  (mem_r_valid),
        .r_ready  (mem_r_ready),
        .r_data   (mem_r_data),
        .img_done (mem_done),
        .n_cmds   (mem_n_cmds),
        .n_words  (mem_n_words)
    );

    // ---- 被测：patch_feed + rd_adapt ----
    logic         start;
    logic         busy, done, err;
    logic         pf_cmd_valid, pf_cmd_ready;
    logic [24:0]  pf_cmd_addr;
    logic [6:0]   pf_cmd_len;
    logic         pf_dat_valid, pf_dat_ready;
    logic [511:0] pf_dat_data;
    logic         pf_dat_last;
    logic         ad_c_valid, ad_c_ready;
    logic [24:0]  ad_c_addr;
    logic         ad_r_valid, ad_r_ready;
    logic [511:0] ad_r_data;

    // 下游 s_* 输出（在例化前声明，避免工具把端口连接当成隐式线网）
    logic             ad_s_valid;
    logic [13:0]      ad_s_pid;
    logic [63:0]      ad_s_eid;
    logic [3:0]       ad_s_flip;
    logic [11:0]      ad_s_count;
    logic [1535:0]    ad_s_p;
    logic             s_ready;
    logic [S_RW-1:0]  s_rec;
    logic             s_done;
    longint unsigned  s_count;

    sru_patch_feed u_pf (
        .clk          (clk),
        .rst          (rst),
        .start        (start),
        .cfg_base     (cfg_base),
        .cfg_count    (cfg_count),
        .busy         (busy),
        .done         (done),
        .rd_cmd_valid (pf_cmd_valid),
        .rd_cmd_ready (pf_cmd_ready),
        .rd_cmd_addr  (pf_cmd_addr),
        .rd_cmd_len   (pf_cmd_len),
        .rd_dat_valid (pf_dat_valid),
        .rd_dat_ready (pf_dat_ready),
        .rd_dat_data  (pf_dat_data),
        .rd_dat_last  (pf_dat_last),
        .s_valid      (ad_s_valid),
        .s_ready      (s_ready),
        .s_pid        (ad_s_pid),
        .s_eid        (ad_s_eid),
        .s_flip       (ad_s_flip),
        .s_count      (ad_s_count),
        .s_p          (ad_s_p),
        .err          (err)
    );

    sru_rd_adapt #(.OUTSTANDING(32)) u_rd (
        .clk          (clk),
        .rst          (rst),
        .rd_cmd_valid (pf_cmd_valid),
        .rd_cmd_ready (pf_cmd_ready),
        .rd_cmd_addr  (pf_cmd_addr),
        .rd_cmd_len   (pf_cmd_len),
        .rd_dat_valid (pf_dat_valid),
        .rd_dat_ready (pf_dat_ready),
        .rd_dat_data  (pf_dat_data),
        .rd_dat_last  (pf_dat_last),
        .c_valid      (ad_c_valid),
        .c_ready      (ad_c_ready),
        .c_addr       (ad_c_addr),
        .r_valid      (ad_r_valid),
        .r_ready      (ad_r_ready),
        .r_data       (ad_r_data)
    );

    assign ad_c_ready  = mem_c_ready;
    assign ad_r_valid  = mem_r_valid;
    assign ad_r_data   = mem_r_data;
    assign mem_r_ready = ad_r_ready;
    assign mem_c_valid = ad_c_valid;
    assign mem_c_addr  = ad_c_addr;

    always_comb begin
        s_rec = '0;
        s_rec[S_PID_LSB +: 14]   = ad_s_pid;
        s_rec[S_EID0_LSB +: 16]  = ad_s_eid[0  +: 16];
        s_rec[S_EID1_LSB +: 16]  = ad_s_eid[16 +: 16];
        s_rec[S_EID2_LSB +: 16]  = ad_s_eid[32 +: 16];
        s_rec[S_EID3_LSB +: 16]  = ad_s_eid[48 +: 16];
        s_rec[S_FLIP_LSB +: 4]   = ad_s_flip;
        s_rec[S_COUNT0_LSB +: 3] = ad_s_count[0 +: 3];
        s_rec[S_COUNT1_LSB +: 3] = ad_s_count[3 +: 3];
        s_rec[S_COUNT2_LSB +: 3] = ad_s_count[6 +: 3];
        s_rec[S_COUNT3_LSB +: 3] = ad_s_count[9 +: 3];
        `SF_CTRL(0, 0, 0)
        `SF_CTRL(0, 0, 1)
        `SF_CTRL(0, 0, 2)
        `SF_CTRL(0, 1, 0)
        `SF_CTRL(0, 1, 1)
        `SF_CTRL(0, 1, 2)
        `SF_CTRL(0, 2, 0)
        `SF_CTRL(0, 2, 1)
        `SF_CTRL(0, 2, 2)
        `SF_CTRL(0, 3, 0)
        `SF_CTRL(0, 3, 1)
        `SF_CTRL(0, 3, 2)
        `SF_CTRL(1, 0, 0)
        `SF_CTRL(1, 0, 1)
        `SF_CTRL(1, 0, 2)
        `SF_CTRL(1, 1, 0)
        `SF_CTRL(1, 1, 1)
        `SF_CTRL(1, 1, 2)
        `SF_CTRL(1, 2, 0)
        `SF_CTRL(1, 2, 1)
        `SF_CTRL(1, 2, 2)
        `SF_CTRL(1, 3, 0)
        `SF_CTRL(1, 3, 1)
        `SF_CTRL(1, 3, 2)
        `SF_CTRL(2, 0, 0)
        `SF_CTRL(2, 0, 1)
        `SF_CTRL(2, 0, 2)
        `SF_CTRL(2, 1, 0)
        `SF_CTRL(2, 1, 1)
        `SF_CTRL(2, 1, 2)
        `SF_CTRL(2, 2, 0)
        `SF_CTRL(2, 2, 1)
        `SF_CTRL(2, 2, 2)
        `SF_CTRL(2, 3, 0)
        `SF_CTRL(2, 3, 1)
        `SF_CTRL(2, 3, 2)
        `SF_CTRL(3, 0, 0)
        `SF_CTRL(3, 0, 1)
        `SF_CTRL(3, 0, 2)
        `SF_CTRL(3, 1, 0)
        `SF_CTRL(3, 1, 1)
        `SF_CTRL(3, 1, 2)
        `SF_CTRL(3, 2, 0)
        `SF_CTRL(3, 2, 1)
        `SF_CTRL(3, 2, 2)
        `SF_CTRL(3, 3, 0)
        `SF_CTRL(3, 3, 1)
        `SF_CTRL(3, 3, 2)
    end

    vec_sink #(.RB(S_RB), .ARG("s"), .SALT(1)) u_s (
        .clk (clk), .rst (rst),
        .valid (ad_s_valid), .ready (s_ready), .data (s_rec),
        .done (s_done), .count (s_count)
    );

    // ---- s_valid 在等待 s_ready 时字段保持不变 ----
    logic [1:0]       state;
    logic [31:0]      frame_idx;
    logic [31:0]      frame_done_seen;
    logic [31:0]      frame_busy_seen;
    longint unsigned  frame_cycle;
    logic [3:0]       gap_cnt;
    longint unsigned  n_done;
    longint unsigned  n_started;
    longint unsigned  exp_records;
    logic [15:0]      cur_count;

    logic             chk_valid;
    logic [14+64+4+12+1536-1:0] chk_data;
    logic [14+64+4+12+1536-1:0] s_now;

    assign s_now = {ad_s_pid, ad_s_eid, ad_s_flip, ad_s_count, ad_s_p};

    always_ff @(posedge clk) begin
        if (rst) begin
            chk_valid <= 1'b0;
            chk_data  <= '0;
        end else if (ad_s_valid && !s_ready) begin
            if (chk_valid && (chk_data !== s_now)) begin
                $display("TB_S_CHANGED frame=%0d", frame_idx);
                $fatal(1);
            end
            chk_valid <= 1'b1;
            chk_data  <= s_now;
        end else begin
            chk_valid <= 1'b0;
        end
    end

    // ---- 帧控 ----
    initial begin
        exp_records = 0;
        if (!$value$plusargs("s_n=%d", exp_records)) begin
            $display("TB_S_NOCOUNT");
            $fatal(1);
        end
    end

    // 只在映像装完、空闲时发 start；脉冲宽度由状态机保证只有一拍。
    assign start     = (state == ST_IDLE) && mem_done && frm_valid;
    assign frm_ready = start;

    always_ff @(posedge clk) begin
        if (rst) begin
            state            <= ST_IDLE;
            frame_idx        <= 32'd0;
            frame_done_seen  <= 32'd0;
            frame_busy_seen  <= 32'd0;
            frame_cycle      <= 64'd0;
            gap_cnt          <= 4'd0;
            n_done           <= 64'd0;
            n_started        <= 64'd0;
            cur_count        <= 16'd0;
        end else begin
            case (state)
                ST_IDLE: begin
                    if (frm_done && s_done) begin
                        state <= ST_FINISH;
                    end else if (start) begin
                        state           <= ST_WAIT;
                        frame_done_seen <= 32'd0;
                        frame_busy_seen <= 32'd0;
                        frame_cycle     <= 64'd0;
                        cur_count       <= cfg_count;
                        n_started       <= n_started + 64'd1;
                    end
                end
                ST_WAIT: begin
                    frame_cycle <= frame_cycle + 64'd1;
                    if (busy) begin
                        frame_busy_seen <= 32'd1;
                    end
                    if (done) begin
                        if (frame_done_seen != 0) begin
                            $display("TB_DONE_TWICE frame=%0d", frame_idx);
                            $fatal(1);
                        end
                        frame_done_seen <= 32'd1;
                        n_done          <= n_done + 64'd1;
                        if (busy !== 1'b0) begin
                            $display("TB_BUSY_AT_DONE frame=%0d", frame_idx);
                            $fatal(1);
                        end
                    end
                    if ((frame_done_seen != 0) && !busy) begin
                        state   <= ST_GAP;
                        gap_cnt <= 4'd0;
                    end
                    if (frame_cycle > 64'd1_000_000) begin
                        $display("TB_FRAME_TIMEOUT frame=%0d count=%0d busy=%0d done=%0d",
                                 frame_idx, cur_count, busy, done);
                        $fatal(1);
                    end
                end
                ST_GAP: begin
                    gap_cnt <= gap_cnt + 4'd1;
                    if (gap_cnt == 4'd3) begin
                        if (frame_done_seen == 0) begin
                            $display("TB_DONE_MISSING frame=%0d count=%0d", frame_idx, cur_count);
                            $fatal(1);
                        end
                        if (frame_busy_seen == 0 && cur_count != 16'd0) begin
                            $display("TB_BUSY_NEVER frame=%0d count=%0d", frame_idx, cur_count);
                            $fatal(1);
                        end
                        if (busy) begin
                            $display("TB_BUSY_STUCK frame=%0d", frame_idx);
                            $fatal(1);
                        end
                        if (err) begin
                            $display("TB_ERR frame=%0d", frame_idx);
                            $fatal(1);
                        end
                        $display("TB_FRAME frame=%0d count=%0d done=%0d busy=%0d n_done=%0d cycles=%0d",
                                 frame_idx, cur_count, frame_done_seen,
                                 frame_busy_seen, n_done, frame_cycle);
                        frame_idx <= frame_idx + 32'd1;
                        state     <= ST_IDLE;
                    end
                end
                ST_FINISH: begin
                    gap_cnt <= gap_cnt + 4'd1;
                    if (gap_cnt == 4'd7) begin
                        u_s.close();
                        if (n_done !== n_started) begin
                            $display("TB_DONE_COUNT started=%0d got=%0d", n_started, n_done);
                            $fatal(1);
                        end
                        if (s_count !== exp_records) begin
                            $display("TB_S_COUNT expected=%0d got=%0d", exp_records, s_count);
                            $fatal(1);
                        end
                        if (err) begin
                            $display("TB_ERR_FINAL");
                            $fatal(1);
                        end
                        $display("TB_STAT frames=%0d patches=%0d cycles=%0d mem_words=%0d mem_cmds=%0d",
                                 n_done, s_count, cycle, mem_n_words, mem_n_cmds);
                        $display("TB_DONE records=%0d cycles=%0d", s_count, cycle);
                        $finish;
                    end
                end
                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
`undef SF_CTRL
`default_nettype wire
