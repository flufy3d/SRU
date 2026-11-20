`default_nettype none
// 测试平台公用的时钟、复位、周期计数和超时看门狗。
//
// 时钟周期 10 ns；rst 开头保持 8 拍高，在 negedge 释放（避免与 posedge 竞争）；
// cycle 从复位释放起每拍加 1。plusarg +timeout=<拍数>（默认 2000000）用尽后
// 打印 TB_TIMEOUT 并 $fatal(1)。
module tb_clkrst (
    output logic           clk,
    output logic           rst,
    output longint unsigned cycle
);

    localparam int HALF_NS    = 5;
    localparam int RST_CYCLES = 8;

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
        timeout = 64'd2_000_000;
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

endmodule
`default_nettype wire
