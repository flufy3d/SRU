`default_nettype none
// 把收到的记录写成向量文件的流式接收端，带随机反压。
//
// 输出文件路径来自 plusarg +<ARG>=<路径>，期望条数来自 +<ARG>_n=<n>；缺了就 $fatal。
// 每握手一条就按 tools/rtl/vec.py 的记录格式写 RB 字节：data 的最高 8 位是文件里的
// 第一个字节。RB 必须是 4 的倍数。+bp=<0..100> 是 ready 为低的百分比概率（默认 50），
// +bp=0 时一直 ready。随机数与 vec_source 相同（自己的 SALT）。
// done 在收到条数 >= +<ARG>_n 时为高；多收到的照样写文件，由比较器报条数不同。
// 数据含 X/Z 时打印 VEC_SINK_X 并 $fatal。$finish 之前由测试平台调 close() 关文件。
module vec_sink #(parameter int RB = 4, parameter string ARG = "out", parameter int SALT = 1) (
    input  wire logic            clk,
    input  wire logic            rst,
    input  wire logic            valid,
    output logic            ready,
    input  wire logic [RB*8-1:0] data,
    output logic            done,
    output longint unsigned count
);

    localparam int W = RB * 8;

    int              fd;
    string           path;
    int              bp;
    logic [31:0]     seed_val;
    logic [31:0]     rng;
    longint unsigned exp_n;
    int              seed_arg;
    logic [31:0]     word;

    function automatic logic [31:0] xs(input logic [31:0] x);
        x = x ^ (x << 13);
        x = x ^ (x >> 17);
        x = x ^ (x << 5);
        return x;
    endfunction

    assign done = (count >= exp_n);

    initial begin
        path     = "";
        bp       = 50;
        seed_arg = 1;
        exp_n    = 0;
        void'($value$plusargs({ARG, "=%s"}, path));
        void'($value$plusargs("bp=%d", bp));
        void'($value$plusargs("seed=%d", seed_arg));
        seed_val = 32'(seed_arg) * 32'd2654435761 + 32'(SALT) * 32'd40503 + 32'd12345;
        if (seed_val == 32'd0) seed_val = 32'd1;
        if (path == "") begin
            $display("VEC_SINK_NOARG %s", ARG);
            $fatal(1);
        end
        if (!$value$plusargs({ARG, "_n=%d"}, exp_n)) begin
            $display("VEC_SINK_NOCOUNT %s", ARG);
            $fatal(1);
        end
        fd = $fopen(path, "wb");
        if (fd == 0) begin
            $display("VEC_SINK_OPEN %s path=%s", ARG, path);
            $fatal(1);
        end
    end

    // ready 每拍独立随机（与 valid 无关）。
    always_ff @(posedge clk) begin
        if (rst) begin
            ready <= 1'b1;
            rng   <= seed_val;
        end else begin
            rng   <= xs(rng);
            ready <= ((rng % 32'd100) >= 32'(bp));
        end
    end

    // 握手即写一条。
    always_ff @(posedge clk) begin
        if (rst) begin
            count <= 0;
        end else if (valid && ready) begin
            if ($isunknown(data)) begin
                $display("VEC_SINK_X %s record=%0d", ARG, count);
                $fatal(1);
            end
            // 从高 32 位到低 32 位，每 32 位先把字节倒过来再按本机小端写，
            // 文件里就是记录的大端字节序（最高 8 位在最前）。
            for (int i = 0; i < RB / 4; i++) begin
                word = data[W-1-32*i -: 32];
                $fwrite(fd, "%u", {word[7:0], word[15:8], word[23:16], word[31:24]});
            end
            count <= count + 1;
        end
    end

    task automatic close();
        if (fd != 0) begin
            $fclose(fd);
            fd = 0;
        end
    endtask

endmodule
`default_nettype wire
