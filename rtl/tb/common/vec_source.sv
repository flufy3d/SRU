`default_nettype none
// 从向量文件读记录的流式数据源，带随机空拍。
//
// 文件路径来自 plusarg +<ARG>=<路径>，每条记录 RB 字节（第一个字节落在 data 的最高 8 位）。
// +bp=<0..100>（默认 50）是每次预取下一条时故意空一拍的百分比概率；+bp=0 时只要有数据
// 就一直 valid。随机数用模块内自带的 32 位 xorshift，种子由 +seed=<n>（默认 1）算出，
// 不用 $urandom/$random，所以与仿真器无关、可复现。
// 握手规则：valid 拉高后保持到握手完成，其间 data 不变；valid 不组合依赖 ready。
module vec_source #(parameter int RB = 4, parameter string ARG = "in", parameter int SALT = 0) (
    input  wire logic            clk,
    input  wire logic            rst,
    output logic                 valid,
    input  wire logic            ready,
    output logic [RB*8-1:0]      data,
    output logic                 done
);

    localparam int W = RB * 8;

    int              fd;
    string           path;
    int              bp;
    logic [31:0]     seed_val;
    logic [31:0]     rng;
    logic [W-1:0]    hold;        // 预取缓冲（通道上的 data 之外再存一条）
    logic            hold_valid;
    logic            eof;
    logic [W-1:0]    rd;
    int              nread;
    int              seed_arg;

    function automatic logic [31:0] xs(input logic [31:0] x);
        x = x ^ (x << 13);
        x = x ^ (x >> 17);
        x = x ^ (x << 5);
        return x;
    endfunction

    initial begin
        path     = "";
        bp       = 50;
        seed_arg = 1;
        void'($value$plusargs({ARG, "=%s"}, path));
        void'($value$plusargs("bp=%d", bp));
        void'($value$plusargs("seed=%d", seed_arg));
        seed_val = 32'(seed_arg) * 32'd2654435761 + 32'(SALT) * 32'd40503 + 32'd12345;
        if (seed_val == 32'd0) seed_val = 32'd1;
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
        logic            n_valid;
        logic [W-1:0]    n_data;
        logic            n_hold_valid;
        logic [W-1:0]    n_hold;
        logic            n_eof;
        logic            n_done;

        if (rst) begin
            valid      <= 1'b0;
            data       <= '0;
            hold       <= '0;
            hold_valid <= 1'b0;
            eof        <= 1'b0;
            done       <= 1'b0;
            rng        <= seed_val;
        end else begin
            n_valid      = valid;
            n_data       = data;
            n_hold_valid = hold_valid;
            n_hold       = hold;
            n_eof        = eof;

            // 输出级：握手后从预取缓冲补上；缓冲空就撤 valid。
            if (valid && ready) begin
                if (hold_valid) begin
                    n_valid      = 1'b1;
                    n_data       = hold;
                    n_hold_valid = 1'b0;
                end else begin
                    n_valid = 1'b0;
                end
            end else if (!valid && hold_valid) begin
                n_valid      = 1'b1;
                n_data       = hold;
                n_hold_valid = 1'b0;
            end

            // 预取：缓冲空且没到文件尾，就按 bp 随机空一拍再读下一条。
            if (!n_hold_valid && !n_eof && fd != 0) begin
                if ((rng % 32'd100) >= 32'(bp)) begin
                    nread = $fread(rd, fd);
                    if (nread == 0) begin
                        $fclose(fd);
                        n_eof = 1'b1;
                    end else if (nread != RB) begin
                        $display("VEC_SOURCE_SHORT %s bytes=%0d record_bytes=%0d", ARG, nread, RB);
                        $fatal(1);
                    end else begin
                        n_hold       = rd;
                        n_hold_valid = 1'b1;
                    end
                end
            end

            rng  <= xs(rng);
            done <= n_eof && !n_valid && !n_hold_valid;

            valid      <= n_valid;
            data       <= n_data;
            hold       <= n_hold;
            hold_valid <= n_hold_valid;
            eof        <= n_eof;
        end
    end

endmodule
`default_nettype wire
