`default_nettype none
// 成品帧写出单元：像素流 → DDR 写口（`b_wr0`）的行突发。
//
// 输入是 `sru_shade` 的输出流：行优先、一拍一个像素、`s_rgb = {R, G, B}`，
// 一帧 W*H 个像素，最后一个带 `s_last`。输出是接口规范 4.4 节的写口：
// 每个行发一条命令（`len = 一行的字数 - 1`），这一行的字依次从数据通道送出，
// 行内最后一个字带 `dat_last`。帧缓冲布局见规范第 5 节。
//
// ## 字内像素
//
// 16 个像素拼成一个 512 位字，像素 k 在 `[k*32 +: 32]`，值是
// `{8'h00, R, G, B}`。DDR 字按小端字节序（4.1 节 `[7:0]` 是地址最低的字节），
// 所以字里的字节顺序是 B、G、R、0，与 `sru.core.framebuf.pack_frame` 一致。
// W 必须是 16 的倍数（一行整数个字），由例化者保证；一行字数 ≤ 64（W ≤ 1024）。
//
// ## 命令与数据
//
// 每一行开头发一条命令；这一行的命令被外壳收下之后才收这一行的像素（第 0 行例外：
// 第一个像素要握手一次才能采到 `cfg_base`，但它只进累加寄存器，不产生字）。
// 这样数据总跟在命令后面，外壳的存储转发不需要处理「数据先到」。
// 命令和数据两个通道独立握手，各自只看自己的 ready；`s_ready` 在等命令时拉低，
// 在数据字待收下时也拉低，所以下游反压不会丢像素。
//
// ## 计数与错误
//
// 帧的结束由像素个数决定（一帧收满 W*H 个像素、最后一个字被外壳收下），
// `s_last` 只用于检查：每个被收下的像素都要求 `s_last == (像素序号 == W*H-1)`，
// 不成立就置粘滞的 `err_count`。`s_last` 早一拍 / 晚一拍不会让帧提前结束或丢字。
// 下一帧的 `cfg_base` 在它第一个像素握手那一拍采样。
//
// ## 位宽与资源
//
// - 行地址用累加：`row_addr <= row_addr + 一行字数`，没有乘法器。
// - 字内像素位置用 `pix_in_word * 32` 的变量移位（16 选 1 的移位器，不是乘法）。
// - 数据寄存器（`acc`、`dat_data`、`dat_last`、`cmd_addr`、`cmd_len`、`row_addr`）不复位；
//   控制寄存器（状态、计数器、valid、busy、err）同步高有效复位。
// - valid 都是寄存器输出，不组合依赖同通道的 ready。
//
// 位宽：`pix_idx` = ceil(log2(W*H))；`row` = ceil(log2(H))；`word_col` 6 位（≤ 64 字）；
// `pix_in_word` 4 位；地址 25 位。

module sru_frame_writer #(
    parameter int W = 800,
    parameter int H = 600
) (
    input  wire logic         clk,
    input  wire logic         rst,

    input  wire logic [24:0]  cfg_base,     // 这一帧写哪个槽（字地址），帧开始时采样

    // 像素流：行优先，一帧 W*H 个，最后一个带 s_last
    input  wire logic         s_valid,
    output logic              s_ready,
    input  wire logic [23:0]  s_rgb,        // {R, G, B}
    input  wire logic         s_last,

    // DDR 写口（核心侧）
    output logic              wr_cmd_valid,
    input  wire logic         wr_cmd_ready,
    output logic [24:0]       wr_cmd_addr,
    output logic [6:0]        wr_cmd_len,
    output logic              wr_dat_valid,
    input  wire logic         wr_dat_ready,
    output logic [511:0]      wr_dat_data,
    output logic              wr_dat_last,

    // 状态
    output logic              frame_done,   // 单拍：这一帧最后一个字已被外壳收下
    output logic              busy,
    output logic              err_count     // 粘滞：s_last 的位置与 W*H 对不上
);

    localparam int ROW_WORDS = W / 16;      // 一行 512 位字数
    localparam int FRAME_PIX = W * H;       // 一帧像素数
    localparam int ROW_BITS  = (H > 1) ? $clog2(H) : 1;
    localparam int PIX_BITS  = (FRAME_PIX > 1) ? $clog2(FRAME_PIX) : 1;

    localparam logic [24:0] ROW_STRIDE = 25'(ROW_WORDS);
    localparam logic [6:0]  ROW_LEN    = 7'(ROW_WORDS - 1);

    typedef enum logic [1:0] {
        ST_IDLE = 2'd0,     // 等下一帧的第一个像素
        ST_CMD  = 2'd1,     // 行命令已发出，等外壳收下
        ST_ROW  = 2'd2      // 收这一行的像素、拼字、送数据
    } state_t;

    state_t              state;
    logic [24:0]         row_addr;          // 当前行的起始字地址（累加）
    logic [ROW_BITS-1:0] row;               // 当前行号
    logic [5:0]          word_col;          // 行内字号
    logic [3:0]          pix_in_word;       // 字内像素号 0..15
    logic [PIX_BITS-1:0] pix_idx;           // 帧内像素号 0..W*H-1

    logic [511:0]        acc;               // 正在拼的字
    logic [511:0]        acc_next;

    logic                cmd_valid_r;
    logic [24:0]         cmd_addr_r;
    logic [6:0]          cmd_len_r;
    logic                dat_valid_r;
    logic [511:0]        dat_data_r;
    logic                dat_last_r;

    logic                frame_done_r;
    logic                busy_r;
    logic                err_r;

    // 像素放进位：像素 k 在 [k*32 +: 32]，{8'h00,R,G,B}（小端 B,G,R,0）。
    always_comb begin
        acc_next = acc;
        acc_next[pix_in_word * 32 +: 32] = {8'h00, s_rgb};
    end

    // 等命令时不收像素；有字等数据通道收下时也不收像素。
    assign s_ready = (state == ST_IDLE)
                  || ((state == ST_ROW) && !dat_valid_r);

    // s_last 的位置检查：每个被收下的像素都查，粘滞到复位。
    always_ff @(posedge clk) begin
        if (rst) begin
            err_r <= 1'b0;
        end else if (s_valid && s_ready && (s_last != (pix_idx == FRAME_PIX - 1))) begin
            err_r <= 1'b1;
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            state        <= ST_IDLE;
            row          <= '0;
            word_col     <= '0;
            pix_in_word  <= '0;
            pix_idx      <= '0;
            cmd_valid_r  <= 1'b0;
            dat_valid_r  <= 1'b0;
            frame_done_r <= 1'b0;
            busy_r       <= 1'b0;
        end else begin
            frame_done_r <= 1'b0;

            case (state)
                ST_IDLE: begin
                    if (s_valid && s_ready) begin
                        // 第一个像素握手：采 cfg_base，发第 0 行的命令。
                        row_addr     <= cfg_base;
                        row          <= '0;
                        word_col     <= '0;
                        pix_in_word  <= 4'd1;       // 像素 0 已进 acc 的第 0 槽
                        pix_idx      <= 1;
                        acc          <= acc_next;
                        cmd_valid_r  <= 1'b1;
                        cmd_addr_r   <= cfg_base;
                        cmd_len_r    <= ROW_LEN;
                        busy_r       <= 1'b1;
                        state        <= ST_CMD;
                    end
                end

                ST_CMD: begin
                    if (wr_cmd_valid && wr_cmd_ready) begin
                        cmd_valid_r <= 1'b0;
                        state       <= ST_ROW;
                    end
                end

                ST_ROW: begin
                    if (wr_dat_valid && wr_dat_ready) begin
                        dat_valid_r <= 1'b0;
                        if (dat_last_r) begin
                            if (row == H - 1) begin
                                // 整帧的最后一个字已被外壳收下。
                                frame_done_r <= 1'b1;
                                busy_r       <= 1'b0;
                                row          <= '0;
                                word_col     <= '0;
                                pix_in_word  <= '0;
                                pix_idx      <= '0;
                                state        <= ST_IDLE;
                            end else begin
                                // 换到下一行：地址累加、发新命令。
                                row          <= row + 1'b1;
                                row_addr     <= row_addr + ROW_STRIDE;
                                cmd_valid_r  <= 1'b1;
                                cmd_addr_r   <= row_addr + ROW_STRIDE;
                                cmd_len_r    <= ROW_LEN;
                                word_col     <= '0;
                                pix_in_word  <= '0;
                                state        <= ST_CMD;
                            end
                        end
                    end else if (s_valid && s_ready) begin
                        pix_idx <= pix_idx + 1'b1;
                        if (pix_in_word == 4'd15) begin
                            // 第 16 个像素到齐，字可以送出了。
                            dat_data_r  <= acc_next;
                            dat_last_r  <= (word_col == ROW_WORDS - 1);
                            dat_valid_r <= 1'b1;
                            pix_in_word <= '0;
                            word_col    <= (word_col == ROW_WORDS - 1)
                                           ? 6'd0 : word_col + 1'b1;
                        end else begin
                            acc         <= acc_next;
                            pix_in_word <= pix_in_word + 1'b1;
                        end
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

    assign wr_cmd_valid = cmd_valid_r;
    assign wr_cmd_addr  = cmd_addr_r;
    assign wr_cmd_len   = cmd_len_r;
    assign wr_dat_valid = dat_valid_r;
    assign wr_dat_data  = dat_data_r;
    assign wr_dat_last  = dat_last_r;
    assign frame_done   = frame_done_r;
    assign busy         = busy_r;
    assign err_count    = err_r;

endmodule
`default_nettype wire
