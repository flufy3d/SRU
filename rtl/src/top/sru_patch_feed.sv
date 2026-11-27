`default_nettype none
// 根面片送入：从 A 路 DDR 读出主机写好的根面片表，按提交顺序送进 `sru_gbuf_lanes`
// 的 `s_*` 根面片流。
//
// 记录格式（每片 4 个 512 位字 = 256 字节，见 `sru/board/patchrec.py`）：
//   字 0  [13:0] pid、[79:16] eid（槽 s 在 [16+16s +: 16]）、[83:80] flip、
//         [95:84] count（槽 s 在 [84+3s +: 3]）、其余 0；
//   字 1..3  s_p[511:0] / s_p[1023:512] / s_p[1535:1024]。
// 一个 512 位字的 bit 0 在第一个字节的最低位（小端）。
//
// 读法：
//   - 一条突发读最多 32 个面片 = 128 个字（`rd_cmd_len = 127`），最后一条读剩下的；
//     一条命令一定覆盖整数个面片，所以突发边界也是面片边界。
//   - 最多提前 `CMD_AHEAD` 条命令（默认 2），上一条的数据还在送时就可以发下一条，
//     相邻突发之间不会因为等读延迟而停住。
//   - 每收到 4 个字拼成一条记录。输出只有一级寄存器：下游不收就压住 `rd_dat_ready`，
//     反压到 DDR 读数据口。`s_valid` 来自寄存器，不组合依赖 `s_ready`；字段在握手前保持。
//   - 稳态下游一直收时每 4 拍送出一个面片。
//
// `err` 粘滞：某个数据的 `rd_dat_last` 与该突发最后一个字的位置不符（早到或缺失），
// 只置位、不改变送出的内容。`done` 是单拍：最后一个面片被下游 s_ready 收下之后；
// `cfg_count = 0` 时在 start 的下一拍给出。
//
// 没有上电初值、没有 `initial`；状态、valid、计数器都由同步高有效复位 `rst` 赋值，
// 数据寄存器（`s_p` 的组装与输出）不复位。
module sru_patch_feed #(
    parameter int PATCHES_PER_CMD = 32,     // 1..32；32 -> 128 字、len = 127
    parameter int CMD_AHEAD       = 2       // 最多提前多少条读命令
) (
    input  wire logic          clk,
    input  wire logic          rst,

    // 帧控制
    input  wire logic          start,       // 单拍：开始送一帧（忙时忽略）
    input  wire logic [24:0]   cfg_base,    // 表的起始字地址（start 时采样）
    input  wire logic [15:0]   cfg_count,   // 面片数（start 时采样；0 = 直接结束）
    output logic               busy,
    output logic               done,        // 单拍

    // 突发读口（接 sru_rd_adapt 或 sru_rd_arb 的一个主端口）
    output logic               rd_cmd_valid,
    input  wire logic          rd_cmd_ready,
    output logic [24:0]        rd_cmd_addr,
    output logic [6:0]         rd_cmd_len,
    input  wire logic          rd_dat_valid,
    output logic               rd_dat_ready,
    input  wire logic [511:0]  rd_dat_data,
    input  wire logic          rd_dat_last,

    // 下游：根面片流（与 sru_gbuf_lanes 的 s_* 相同）
    output logic               s_valid,
    input  wire logic          s_ready,
    output logic [13:0]        s_pid,
    output logic [63:0]        s_eid,       // 槽位 0 = u0，1 = u1，2 = v0，3 = v1
    output logic [3:0]         s_flip,
    output logic [11:0]        s_count,
    output logic [1535:0]      s_p,

    output logic               err,         // 粘滞：rd_dat_last 的位置与预期不符

    // 诊断（只读寄存器 PF_DIAG0 / PF_DIAG1 用，不影响送出的内容）：
    //   dbg_snap  第一次置 err 那个字的现场：[31] 有效、[30] rd_dat_last、[29:22] rx_left_r、
    //             [21:20] word_idx_r、[19:16] 0、[15:0] rec_idx_r；之后不再更新
    //   dbg_words 收下的读数据字数（低 16 位，回绕）
    //   dbg_lasts 其中 rd_dat_last = 1 的字数（低 16 位，回绕）
    output logic [31:0]        dbg_snap,
    output logic [15:0]        dbg_words,
    output logic [15:0]        dbg_lasts
);

    localparam int WORDS_PER_PATCH = 4;

    logic         busy_r;
    logic         done_r;
    logic         err_r;
    logic [31:0]  dbg_snap_r;
    logic [15:0]  dbg_words_r;
    logic [15:0]  dbg_lasts_r;

    logic [24:0]  base_r;
    logic [15:0]  count_r;

    // 命令发出
    logic [15:0]  issued_r;          // 已被某条命令覆盖的面片数
    logic [15:0]  bursts_issued_r;
    logic [15:0]  bursts_recv_r;

    // 读数据侧
    logic [15:0]  rx_patches_done_r; // 已经收完的突发覆盖的面片数
    logic [5:0]   rx_burst_patches_r;// 当前突发覆盖的面片数（1..32）
    logic [7:0]   rx_left_r;         // 当前突发还剩的字数（1..128）
    logic [1:0]   word_idx_r;        // 当前面片里的第几个字（0..3）
    logic [15:0]  rec_idx_r;         // 正在收的面片号
    logic         rx_done_r;         // 最后一个字已经收到

    // 面片记录组装与输出寄存器
    logic [13:0]  hdr_pid_r;
    logic [63:0]  hdr_eid_r;
    logic [3:0]   hdr_flip_r;
    logic [11:0]  hdr_count_r;
    logic [511:0] acc_p0_r;
    logic [511:0] acc_p1_r;

    logic         out_valid_r;
    logic         out_last_patch_r;
    logic [13:0]  out_pid_r;
    logic [63:0]  out_eid_r;
    logic [3:0]   out_flip_r;
    logic [11:0]  out_count_r;
    logic [1535:0] out_p_r;

    // ------------------------------------------------------------------ 命令
    wire logic [15:0] issue_rem;
    wire logic [6:0]  issue_cp;
    wire logic [7:0]  issue_cp4;
    wire logic [6:0]  issue_len;
    wire logic [24:0] issue_addr;
    wire logic [15:0] cmds_out;

    assign issue_rem  = count_r - issued_r;
    assign issue_cp   = (issue_rem >= 16'(PATCHES_PER_CMD))
                      ? 7'(PATCHES_PER_CMD) : issue_rem[6:0];
    assign issue_cp4  = {1'b0, issue_cp} << 2;
    assign issue_len  = issue_cp4[6:0] - 7'd1;        // 32 -> 127
    assign issue_addr = base_r + {7'd0, issued_r, 2'b00};
    assign cmds_out   = bursts_issued_r - bursts_recv_r;

    assign rd_cmd_valid = busy_r && (issued_r < count_r)
                       && (cmds_out < 16'(CMD_AHEAD));
    assign rd_cmd_addr  = issue_addr;
    assign rd_cmd_len   = issue_len;

    // ------------------------------------------------------------------ 接收侧的下一条突发
    wire logic [16:0] patches_done_w;
    wire logic [16:0] rem_patches_w;
    wire logic [5:0]  next_cp;

    assign patches_done_w = {1'b0, rx_patches_done_r}
                          + {11'd0, rx_burst_patches_r};
    assign rem_patches_w  = {1'b0, count_r} - patches_done_w;
    assign next_cp        = (rem_patches_w >= 17'(PATCHES_PER_CMD))
                          ? 6'(PATCHES_PER_CMD) : rem_patches_w[5:0];

    // 一条记录的第 4 个字只有在输出寄存器这一拍能空出来时才收。
    wire logic out_free;
    assign out_free = !out_valid_r || s_ready;
    assign rd_dat_ready = busy_r && !rx_done_r
                        && ((word_idx_r != 2'd3) || out_free);

    assign busy      = busy_r;
    assign done      = done_r;
    assign err       = err_r;
    assign dbg_snap  = dbg_snap_r;
    assign dbg_words = dbg_words_r;
    assign dbg_lasts = dbg_lasts_r;
    assign s_valid   = out_valid_r;
    assign s_pid     = out_pid_r;
    assign s_eid     = out_eid_r;
    assign s_flip    = out_flip_r;
    assign s_count   = out_count_r;
    assign s_p       = out_p_r;

    always_ff @(posedge clk) begin
        if (rst) begin
            busy_r             <= 1'b0;
            done_r             <= 1'b0;
            err_r              <= 1'b0;
            dbg_snap_r         <= 32'd0;
            dbg_words_r        <= 16'd0;
            dbg_lasts_r        <= 16'd0;
            base_r             <= 25'd0;
            count_r            <= 16'd0;
            issued_r           <= 16'd0;
            bursts_issued_r    <= 16'd0;
            bursts_recv_r      <= 16'd0;
            rx_patches_done_r  <= 16'd0;
            rx_burst_patches_r <= 6'd0;
            rx_left_r          <= 8'd0;
            word_idx_r         <= 2'd0;
            rec_idx_r          <= 16'd0;
            rx_done_r          <= 1'b0;
            hdr_pid_r          <= 14'd0;
            hdr_eid_r          <= 64'd0;
            hdr_flip_r         <= 4'd0;
            hdr_count_r        <= 12'd0;
            out_valid_r        <= 1'b0;
            out_last_patch_r   <= 1'b0;
            out_pid_r          <= 14'd0;
            out_eid_r          <= 64'd0;
            out_flip_r         <= 4'd0;
            out_count_r        <= 12'd0;
        end else begin
            done_r <= 1'b0;

            // 输出寄存器被下游收下。
            if (out_valid_r && s_ready) begin
                out_valid_r <= 1'b0;
            end

            // 发一条读命令。
            if (rd_cmd_valid && rd_cmd_ready) begin
                issued_r        <= issued_r + 16'(issue_cp);
                bursts_issued_r <= bursts_issued_r + 16'd1;
            end

            // 收一个读数据字，按 4 个字拼成一条面片记录。
            if (rd_dat_valid && rd_dat_ready) begin
                dbg_words_r <= dbg_words_r + 16'd1;
                if (rd_dat_last) begin
                    dbg_lasts_r <= dbg_lasts_r + 16'd1;
                end
                if (rd_dat_last !== (rx_left_r == 8'd1)) begin
                    err_r <= 1'b1;
                    if (!err_r) begin
                        dbg_snap_r <= {1'b1, rd_dat_last, rx_left_r, word_idx_r,
                                       4'd0, rec_idx_r};
                    end
                end

                if (word_idx_r == 2'd0) begin
                    hdr_pid_r   <= rd_dat_data[13:0];
                    hdr_eid_r   <= {rd_dat_data[79:64], rd_dat_data[63:48],
                                    rd_dat_data[47:32], rd_dat_data[31:16]};
                    hdr_flip_r  <= rd_dat_data[83:80];
                    hdr_count_r <= {rd_dat_data[95:93], rd_dat_data[92:90],
                                    rd_dat_data[89:87], rd_dat_data[86:84]};
                    word_idx_r  <= 2'd1;
                end else if (word_idx_r == 2'd1) begin
                    acc_p0_r   <= rd_dat_data;
                    word_idx_r <= 2'd2;
                end else if (word_idx_r == 2'd2) begin
                    acc_p1_r   <= rd_dat_data;
                    word_idx_r <= 2'd3;
                end else begin
                    out_pid_r        <= hdr_pid_r;
                    out_eid_r        <= hdr_eid_r;
                    out_flip_r       <= hdr_flip_r;
                    out_count_r      <= hdr_count_r;
                    out_p_r          <= {rd_dat_data, acc_p1_r, acc_p0_r};
                    out_last_patch_r <= (rec_idx_r == count_r - 16'd1);
                    out_valid_r      <= 1'b1;
                    rec_idx_r        <= rec_idx_r + 16'd1;
                    word_idx_r       <= 2'd0;
                    if (rec_idx_r == count_r - 16'd1) begin
                        rx_done_r <= 1'b1;
                    end
                end

                // 突发边界与下一条突发的字数。
                if (rx_left_r == 8'd1) begin
                    bursts_recv_r      <= bursts_recv_r + 16'd1;
                    rx_patches_done_r  <= patches_done_w[15:0];
                    rx_burst_patches_r <= next_cp;
                    rx_left_r          <= {next_cp, 2'b00};
                end else begin
                    rx_left_r <= rx_left_r - 8'd1;
                end
            end

            // 最后一个面片被下游收下：这一拍给出 done，busy 同时落下。
            if (out_valid_r && s_ready && out_last_patch_r) begin
                busy_r <= 1'b0;
                done_r <= 1'b1;
            end

            // 启动一帧：start 时采样基址与面片数，忙时忽略。
            if (start && !busy_r) begin
                base_r             <= cfg_base;
                count_r            <= cfg_count;
                issued_r           <= 16'd0;
                bursts_issued_r    <= 16'd0;
                bursts_recv_r      <= 16'd0;
                rx_patches_done_r  <= 16'd0;
                rx_burst_patches_r <= (cfg_count >= 16'(PATCHES_PER_CMD))
                                    ? 6'(PATCHES_PER_CMD) : cfg_count[5:0];
                rx_left_r          <= {((cfg_count >= 16'(PATCHES_PER_CMD))
                                    ? 6'(PATCHES_PER_CMD) : cfg_count[5:0]), 2'b00};
                rx_done_r          <= 1'b0;
                word_idx_r         <= 2'd0;
                rec_idx_r          <= 16'd0;
                out_valid_r        <= 1'b0;
                out_last_patch_r   <= 1'b0;
                busy_r             <= (cfg_count != 16'd0);
                done_r             <= (cfg_count == 16'd0);
            end
        end
    end

endmodule
`default_nettype wire
