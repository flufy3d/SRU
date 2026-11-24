`default_nettype none
// 格雷码指针的异步 FIFO，读写两侧各自同步复位。
//
// 参数：
//   W     数据位宽
//   DEPTH 深度，必须是 2 的幂且 >= 4（指针多一位用于区分满 / 空）
//
// 写侧 w_valid / w_ready / w_data：`w_ready` 是寄存器输出；`w_level` 是写侧看到的
// 占用（写指针减去同步过来的读指针），同步器有延迟，所以只会偏大、不会偏小。
// 读侧 r_valid / r_ready / r_data：存储体是组合读，但只进一级输出寄存器，
// `r_data` 是寄存器输出而非「存储体组合读 + 多选一直到端口」；这一级输出寄存器
// 同时按 valid/ready 流水，稳态每拍一个。`r_empty` 是读侧看到的空
// （存储体和输出寄存器都空），它比写侧的新写入晚两级同步器的延迟。
//
// 存储体推断成 MLAB（ramstyle = MLAB：写侧时钟同步写、读侧组合读后只进输出寄存器），不是 M20K：
// 硬件实验室 2026-11-19 实测过命令 FIFO 进 M20K 后到 EMIF 硬核的建立时间不够。最初写成寄存器阵列
// （ramstyle = logic），2026-11-24 外壳第一次编译实测两路通道共 6.6 万 ALM、时序不过，改成 MLAB，见 docs/board.md。
//
// 深度语义：DEPTH 是写侧最多能领先使用者（r_valid && r_ready 握手）的字数；
// 读侧那一级输出寄存器里的字也算在 DEPTH 里（`w_level` 把它数上），所以
// `w_level` 到 DEPTH 时不会再接受写入。
//
// 复位后写侧先闭 3 拍（w_ready = 0），等两级同步器把读指针送过来，避免
// 指针还是 X 时握手把 X 写进指针。
module sru_afifo #(
    parameter int W     = 32,
    parameter int DEPTH = 16,       // 2 的幂，>= 4
    localparam int AW   = $clog2(DEPTH),
    localparam int CW   = $clog2(DEPTH + 1)
) (
    // 写侧
    input  wire logic             w_clk,
    input  wire logic             w_rst,
    input  wire logic             w_valid,
    output logic                  w_ready,
    input  wire logic [W-1:0]     w_data,
    output logic [CW-1:0]         w_level,
    // 读侧
    input  wire logic             r_clk,
    input  wire logic             r_rst,
    output logic                  r_valid,
    input  wire logic             r_ready,
    output logic [W-1:0]          r_data,
    output logic                  r_empty
);

    // ------------------------------------------------------------------ 存储体
    (* ramstyle = "MLAB, no_rw_check" *) logic [W-1:0] mem [0:DEPTH-1];

    // ------------------------------------------------------------------ 格雷码
    function automatic logic [AW:0] bin2gray(input logic [AW:0] b);
        return b ^ (b >> 1);
    endfunction

    function automatic logic [AW:0] gray2bin(input logic [AW:0] g);
        logic [AW:0] b;
        b[AW] = g[AW];
        for (int i = AW - 1; i >= 0; i--) begin
            b[i] = b[i+1] ^ g[i];
        end
        return b;
    endfunction

    // ------------------------------------------------------------------ 指针
    logic [AW:0] wbin;          // 二进制写指针（多一位）
    logic [AW:0] wgray;         // 格雷码写指针（给读侧同步）
    logic [AW:0] rgray_s;       // 同步过来的读指针（格雷码）
    logic [AW:0] wgray_nxt;
    logic        w_full_nxt;
    logic [1:0]  w_warm;        // 复位后的同步器预热计数
    logic [AW:0] rbin;          // 二进制读指针（指向输出寄存器里那个字在存储体的位置）
    logic [AW:0] rgray;         // 格雷码读指针（给写侧同步）
    logic [AW:0] wgray_s;       // 同步过来的写指针（格雷码）
    logic        rvalid_r;      // 输出寄存器有效
    logic [W-1:0] rdata_r;      // 输出寄存器

    // ------------------------------------------------------------------ 写侧

    wire logic   w_inc   = w_valid && w_ready;
    wire logic [AW:0] wbin_nxt = wbin + (w_inc ? 1'b1 : 1'b0);

    // 满：写指针再走一格就追上同步过来的读指针。格雷码把高两位取反再比。
    assign wgray_nxt  = bin2gray(wbin_nxt);
    assign w_full_nxt = (wgray_nxt == {~rgray_s[AW:AW-1], rgray_s[AW-2:0]});

    sru_sync_bits #(.W(AW + 1)) u_sync_rptr (
        .clk (w_clk),
        .d   (rgray),           // 读侧的组合格雷码指针，见下
        .q   (rgray_s)
    );

    always_ff @(posedge w_clk) begin
        if (w_rst) begin
            wbin    <= '0;
            wgray   <= '0;
            w_ready <= 1'b0;
            w_level <= '0;
            w_warm  <= 2'd0;
        end else if (w_warm != 2'd3) begin
            // 两级同步器还没稳定：不接受写入。
            w_warm  <= w_warm + 2'd1;
            w_ready <= 1'b0;
            w_level <= '0;
        end else begin
            wbin    <= wbin_nxt;
            wgray   <= wgray_nxt;
            w_ready <= ~w_full_nxt;
            // 写侧看到的占用：写指针（含本拍写入）减同步过来的读指针，偏大。
            w_level <= CW'(wbin_nxt - gray2bin(rgray_s));
        end
    end

    // 存储体的写：单独一个没有复位的进程（推断存储器的模板）。复位与预热期间 w_ready = 0，不会写。
    always_ff @(posedge w_clk) begin
        if (w_inc) begin
            mem[wbin[AW-1:0]] <= w_data;
        end
    end

    // ------------------------------------------------------------------ 读侧
    // rptr 指向输出寄存器里那一个字在存储体里的位置：只有消费者握手之后才前进，
    // 所以 w_level = 写指针 − rptr 把输出寄存器里的字也数上，满 / 空和深度语义
    // 都按「使用者最多 DEPTH 个字没取走」。
    wire logic cur_take = rvalid_r && r_ready;               // 输出寄存器本拍被取走
    wire logic cur_ne   = (rgray != wgray_s);                // 从 rptr 起还有字
    wire logic next_ne  = (bin2gray(rbin + 1'b1) != wgray_s); // 从 rptr+1 起还有字

    // 存储体的读：只有一个读地址（取走时读下一个字，否则读当前字），组合读出后只进 rdata_r。
    wire logic [AW:0]   rbin_p1 = rbin + 1'b1;
    wire logic [AW-1:0] raddr   = cur_take ? rbin_p1[AW-1:0] : rbin[AW-1:0];
    wire logic [W-1:0]  mem_q   = mem[raddr];

    sru_sync_bits #(.W(AW + 1)) u_sync_wptr (
        .clk (r_clk),
        .d   (wgray),           // 写侧的组合格雷码指针
        .q   (wgray_s)
    );

    always_ff @(posedge r_clk) begin
        if (r_rst) begin
            rbin     <= '0;
            rgray    <= '0;
            rvalid_r <= 1'b0;
            rdata_r  <= '0;
        end else if (cur_take) begin
            // 本拍的字被取走；后面还有字就同时装进输出寄存器，稳态每拍一个。
            rbin     <= rbin + 1'b1;
            rgray    <= bin2gray(rbin + 1'b1);
            rvalid_r <= next_ne;
            if (next_ne) begin
                rdata_r <= mem_q;
            end
        end else if (!rvalid_r && cur_ne) begin
            // 输出寄存器空：装第一个字。rbin 不前进（这个字还算在占用里）。
            rdata_r  <= mem_q;
            rvalid_r <= 1'b1;
        end
    end

    assign r_valid = rvalid_r;
    assign r_data  = rdata_r;
    assign r_empty = !rvalid_r && !cur_ne;

    // ------------------------------------------------------------------ 仿真检查
    // synthesis translate_off
    initial begin
        if (DEPTH < 4 || (DEPTH & (DEPTH - 1)) != 0) begin
            $display("AFIFO_BAD_DEPTH depth=%0d", DEPTH);
            $fatal(1);
        end
    end
    // synthesis translate_on

endmodule
`default_nettype wire
