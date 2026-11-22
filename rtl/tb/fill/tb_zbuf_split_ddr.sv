`default_nettype none
// DDR 口模型（512 位字、命令口 + 读数据口），给 z-buffer 拆分单元用。
//
// 一块 MEM_WORDS x 512 位的存储器，加一个每字的 64 位字节写掩码。没写过的字节
// 读出来是按地址算的哈希（不为 0），这样漏掉「空像素不该读 DDR」或 d_be 写错
// 通道都会在输出里露出来。存储器没有 initial / 上电预填：掩码在复位时清 0，
// 读数据时对没写过的字节现算哈希。
//
// 命令口：+bp=<0..100> 是 d_ready 为低的百分比（默认 50）；写命令在握手那一拍
// 按 d_be 逐字节落盘。读命令握手后 1–8 拍（+seed 可复现）把整个 512 位字送到
// d_rdata，d_rvalid 一拍，不能反压；读还没返回时 d_ready 为低，所以读之后握手
// 的写不会跑到读前面（本单元在读完成前也不会发新命令）。
//
// 统计：wr_cmds / rd_cmds 是已握手的命令数。地址越界直接 $fatal。

module tb_zbuf_split_ddr #(
    parameter int MEM_WORDS = 1 << 16,
    parameter int DAW       = 26
) (
    input  wire logic          clk,
    input  wire logic          rst,
    input  wire logic          d_valid,
    output logic               d_ready,
    input  wire logic          d_write,
    input  wire logic [DAW-1:0] d_addr,
    input  wire logic [511:0]  d_wdata,
    input  wire logic [63:0]   d_be,
    output logic               d_rvalid,
    output logic [511:0]       d_rdata,
    output logic [31:0]        wr_cmds,
    output logic [31:0]        rd_cmds
);

    logic [511:0]   mem  [0:MEM_WORDS-1];
    logic [63:0]    mask [0:MEM_WORDS-1];       // 每个字节一位：1 = 写过

    logic           rd_busy;
    logic [3:0]     rd_delay;
    logic [511:0]   rd_data_snap;
    logic           rvalid_q;
    logic [511:0]   rdata_q;

    logic [31:0]    rng;
    logic [31:0]    seed_val;
    int             bp;
    int             seed_arg;

    function automatic logic [31:0] xs(input logic [31:0] x);
        x = x ^ (x << 13);
        x = x ^ (x >> 17);
        x = x ^ (x << 5);
        return x;
    endfunction

    // 地址哈希：非 0，且随字、通道变化。只用移位和异或，仿真快。
    function automatic logic [63:0] hash64(input logic [63:0] x);
        logic [63:0] h;
        h = x + 64'h9E37_79B9_7F4A_7C15;
        h = h ^ (h << 13);
        h = h ^ (h >> 7);
        h = h ^ (h << 17);
        h = h + 64'hD1B5_4A32_D192_ED03;
        if (h == 64'd0) h = 64'd1;
        return h;
    endfunction

    initial begin
        bp       = 50;
        seed_arg = 1;
        void'($value$plusargs("bp=%d", bp));
        void'($value$plusargs("seed=%d", seed_arg));
        seed_val = 32'(seed_arg) * 32'd2654435761 + 32'd17;
        if (seed_val == 32'd0) seed_val = 32'd1;
    end

    assign d_ready  = !rd_busy && ((rng % 32'd100) >= 32'(bp));
    assign d_rvalid = rvalid_q;
    assign d_rdata  = rdata_q;

    always_ff @(posedge clk) begin
        int           wa_i;
        logic [511:0] rdat;
        logic [63:0]  hw;

        if (rst) begin
            rd_busy  <= 1'b0;
            rd_delay <= 4'd0;
            rvalid_q <= 1'b0;
            rdata_q  <= '0;
            rng      <= seed_val;
            wr_cmds  <= 32'd0;
            rd_cmds  <= 32'd0;
            for (int i = 0; i < MEM_WORDS; i++) begin
                mask[i] <= '0;
            end
        end else begin
            rng      <= xs(rng);
            rvalid_q <= 1'b0;

            if (d_valid && d_ready) begin
                if (int'(d_addr) >= MEM_WORDS) begin
                    $display("TB_ZBUF_SPLIT_DDR_RANGE addr=%0d words=%0d",
                             d_addr, MEM_WORDS);
                    $fatal(1);
                end
                wa_i = int'(d_addr);
                if (d_write) begin
                    // 按字节使能更新；整通道（8 字节）是最常见的情况。
                    for (int l = 0; l < 8; l++) begin
                        if (d_be[8*l +: 8] == 8'hFF) begin
                            mem[wa_i][64*l +: 64] <= d_wdata[64*l +: 64];
                            mask[wa_i][8*l +: 8]  <= 8'hFF;
                        end else begin
                            for (int b = 0; b < 8; b++) begin
                                if (d_be[8*l + b]) begin
                                    mem[wa_i][64*l + 8*b +: 8]
                                        <= d_wdata[64*l + 8*b +: 8];
                                    mask[wa_i][8*l + b] <= 1'b1;
                                end
                            end
                        end
                    end
                    wr_cmds <= wr_cmds + 32'd1;
                end else begin
                    // 读数据在命令握手那一拍就定下来：之后握手进来的写不能改它。
                    rdat = '0;
                    for (int l = 0; l < 8; l++) begin
                        hw = hash64((64'(wa_i) << 3) | 64'(l));
                        for (int b = 0; b < 8; b++) begin
                            if (mask[wa_i][8*l + b]) begin
                                rdat[64*l + 8*b +: 8] = mem[wa_i][64*l + 8*b +: 8];
                            end else begin
                                rdat[64*l + 8*b +: 8] = hw[8*b +: 8];
                            end
                        end
                    end
                    rd_data_snap <= rdat;
                    rd_busy  <= 1'b1;
                    rd_delay <= 4'(1 + (rng[15:8] % 8'd8));
                    rd_cmds  <= rd_cmds + 32'd1;
                end
            end

            if (rd_busy) begin
                if (rd_delay != 4'd0) begin
                    rd_delay <= rd_delay - 4'd1;
                end else begin
                    rdata_q  <= rd_data_snap;
                    rvalid_q <= 1'b1;
                    rd_busy  <= 1'b0;
                end
            end
        end
    end

endmodule
`default_nettype wire
