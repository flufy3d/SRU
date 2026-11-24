`default_nettype none
// 两级同步器：异步单 bit 信号和准静态总线（格雷码指针）跨时钟域。
//
// 用途：`sru_afifo` 的读写指针、`sru_ddr_chan` 的端口复位与安静状态。
// 两级寄存器都加 SYNCHRONIZER_IDENTIFICATION FORCED，方便 Quartus 认成同步器、
// 在时序约束里单独放开；两级单独成模块，以后写 .sdc 时只认这个文件里的寄存器。
//
// 格雷码总线的每一位独立同步：格雷码相邻两个值只变一位，采样到的要么是老值、
// 要么是新值（不会出现中间码），多位之间的偏斜不影响这个性质。
//
// 没有复位、没有上电初值：同步器本身不需要复位，输出在头两拍是 X，由下游
// （`sru_afifo` 的预热计数、`sru_ddr_chan` 的复位状态）保证这两拍不被使用。
module sru_sync_bits #(
    parameter int W = 1
) (
    input  wire logic         clk,
    input  wire logic [W-1:0] d,
    output logic [W-1:0]      q
);

    (* altera_attribute = "-name SYNCHRONIZER_IDENTIFICATION FORCED" *)
    logic [W-1:0] sync_s0;
    (* altera_attribute = "-name SYNCHRONIZER_IDENTIFICATION FORCED" *)
    logic [W-1:0] sync_s1;

    always_ff @(posedge clk) begin
        sync_s0 <= d;
        sync_s1 <= sync_s0;
    end

    assign q = sync_s1;

endmodule
`default_nettype wire
