`default_nettype none
// 突发写适配：`sru_frame_writer` 的写口（命令 + 数据流）→ 外壳 DDR 口的一条命令一个字。
//
// 上游（`sru_frame_writer` 的写口）：
//   - 命令通道：`wr_cmd_valid / wr_cmd_ready`，`wr_cmd_addr` 是这一串的第一个字地址，
//     `wr_cmd_len` 是「字数减 1」（0..127，最多 128 个字）。
//   - 数据通道：`wr_dat_valid / wr_dat_ready`，每拍一个 512 位字，这一串的最后一个字带
//     `wr_dat_last`。
//
// 下游（外壳 DDR 口的命令通道，只发写）：
//   - `c_valid / c_ready` 一条命令一个字；`c_write` 恒 1；`c_addr` 逐字加 1；
//     `c_wdata` 就是上游的字；`c_be` 全 1（整字写）。
//
// 时序与吞吐：
//   - 输出是寄存器（`c_valid / c_addr / c_wdata / c_be` 都直接来自寄存器），
//     `c_valid` 不组合依赖 `c_ready`。
//   - 稳态每拍一个字：输出寄存器这一拍被收下时，同一拍就能把上游的下一个字装进来
//     （`wr_dat_ready = 寄存器空 或 这一拍被收下`），所以中间没有空拍。
//   - 命令在上一串的最后一个字还压在输出寄存器里、而这一拍正好被收下时就可以收下，
//     省掉一拍换串；否则等输出寄存器排空（`IDLE`）才收。
//   - 数据只在有命令时收：没有命令时 `wr_dat_ready` 为 0，上游的字等着。
//
// `err_len`（粘滞到复位）：上游 `wr_dat_last` 的位置与 `wr_cmd_len` 对不上——
// 早到（`last` 出现在第 `len` 个字之前）或晚到（第 `len` 个字没带 `last`）都置位。
// 串的长度以 `wr_cmd_len` 为准：早到的 `last` 只置错误、不提前结束这一串，
// 所以发出去的字数仍然是 `len + 1`，下游不会错位。
//
// 没有上电初值、没有 `initial`；控制寄存器都由同步高有效复位 `rst` 赋值，
// 数据寄存器（`c_wdata`）不复位（只在 `c_valid` 为 1 时才有意义）。
module sru_wr_adapt (
    input  wire logic         clk,
    input  wire logic         rst,

    // 上游：sru_frame_writer 的写口
    input  wire logic         wr_cmd_valid,
    output logic              wr_cmd_ready,
    input  wire logic [24:0]  wr_cmd_addr,
    input  wire logic [6:0]   wr_cmd_len,
    input  wire logic         wr_dat_valid,
    output logic              wr_dat_ready,
    input  wire logic [511:0] wr_dat_data,
    input  wire logic         wr_dat_last,

    // 下游：DDR 口的命令通道（只发写）
    output logic              c_valid,
    input  wire logic         c_ready,
    output logic              c_write,
    output logic [24:0]       c_addr,
    output logic [511:0]      c_wdata,
    output logic [63:0]       c_be,

    // 状态
    output logic              err_len     // 粘滞：wr_dat_last 的位置与 wr_cmd_len 对不上
);

    localparam logic [63:0] BE_ALL = 64'hFFFF_FFFF_FFFF_FFFF;

    // 当前串：命令已收下、还有字没装进输出寄存器。
    logic         busy;
    logic [24:0]  cmd_addr;      // 这一串的第一个字地址
    logic [6:0]   cmd_len;       // 字数减 1
    logic [7:0]   cnt;           // 已装进输出寄存器的字数（0..len+1）

    // 输出寄存器
    logic         out_valid;
    logic [24:0]  out_addr;
    logic [511:0] out_data;

    logic         err_len_r;

    // 这一串的字已全部装进输出寄存器（输出寄存器里是最后一个字，还没被收下）。
    logic         all_loaded;
    assign all_loaded = (cnt == 8'(cmd_len) + 8'd1);

    // 输出寄存器这一拍能把上游的下一个字装进来：空着，或者这一拍正好被收下。
    assign wr_dat_ready = busy && !all_loaded && (!out_valid || c_ready);

    // 命令：空闲时收；或者上一串的最后一个字这一拍被收下（输出寄存器马上空出来）。
    assign wr_cmd_ready = !busy || (all_loaded && out_valid && c_ready);

    always_ff @(posedge clk) begin
        if (rst) begin
            busy      <= 1'b0;
            cmd_addr  <= 25'd0;
            cmd_len   <= 7'd0;
            cnt       <= 8'd0;
            out_valid <= 1'b0;
            out_addr  <= 25'd0;
            err_len_r <= 1'b0;
        end else begin
            // 输出寄存器被收下：清 valid；同一拍有新字装进来时下面会重新置 1。
            if (out_valid && c_ready) begin
                out_valid <= 1'b0;
            end

            // 上游数据字：装进输出寄存器，地址按已装字数累加。
            if (wr_dat_valid && wr_dat_ready) begin
                out_valid <= 1'b1;
                out_addr  <= cmd_addr + 25'(cnt);
                out_data  <= wr_dat_data;
                cnt       <= cnt + 8'd1;
                if (wr_dat_last !== (cnt == 8'(cmd_len))) begin
                    err_len_r <= 1'b1;
                end
            end

            // 上游命令：收下后从这一串的第一个字开始。
            if (wr_cmd_valid && wr_cmd_ready) begin
                busy     <= 1'b1;
                cmd_addr <= wr_cmd_addr;
                cmd_len  <= wr_cmd_len;
                cnt      <= 8'd0;
            end

            // 这一串的字全部发完（最后一个字这一拍被收下）而且没有新命令：回空闲。
            if (busy && all_loaded && out_valid && c_ready
                && !(wr_cmd_valid && wr_cmd_ready)) begin
                busy <= 1'b0;
            end
        end
    end

    assign c_valid = out_valid;
    assign c_write = 1'b1;
    assign c_addr  = out_addr;
    assign c_wdata = out_data;
    assign c_be    = BE_ALL;
    assign err_len = err_len_r;

endmodule
`default_nettype wire
