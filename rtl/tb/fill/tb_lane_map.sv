`default_nettype none
// 屏幕分块到「路」的地址映射 `sru_lane_map` 的测试平台。
//
// 一个文件一个公共顶层 tb_lane_map_core #(W, H, TLOG, LANES)，文件末尾按用例
// 例化四个顶层（lane_map_1 / _2 / _4 用 800x600、TLOG=4；lane_map_small 用
// W=40、H=24、TLOG=2、LANES=4）。用例在 tools/rtl/cases_lane.py 里登记。
//
// 输入流 in：x 10 位、y 10 位（一条记录一个像素）；
// 输出流 out：lane 2 位、addr LAW 位（LAW = sru_pkg::lane_law(W,H,TLOG,LANES)）。
//
// DUT 是纯组合：in.valid 直接驱动 out.valid，out.ready 直接驱动 in.ready，
// 一拍一条，没有额外延迟。TB 只检查输入 x < W、y < H；输出期望全部来自
// tools/rtl/cases_lane.py 的 lane_map，逐位比较由 tools/rtl_sim.py 做。
//
// 时钟 / 复位 / 看门狗写在本文件里：默认输入 206576 条，反压 50% 时实测 549761 拍，
// 留出余量取 20,000,000 拍。记录格式见 tools/rtl/vec.py，*_vec.svh 由仿真入口生成。
`include "in_vec.svh"
`include "out_vec.svh"

module tb_lane_map_core #(
    parameter int W     = 800,
    parameter int H     = 600,
    parameter int TLOG  = 4,
    parameter int LANES = 4
) ();

    localparam int LAW       = sru_pkg::lane_law(W, H, TLOG, LANES);
    localparam int LANE_NPIX = sru_pkg::lane_npix(W, H, TLOG, LANES);
    localparam int HALF_NS   = 5;            // 时钟周期 10 ns
    localparam int RST_CYCLES = 8;
    localparam longint unsigned TIMEOUT = 64'd20_000_000;

    logic            clk;
    logic            rst;
    longint unsigned cycle;

    initial begin
        clk = 1'b0;
        forever #(HALF_NS) clk = ~clk;
    end

    initial begin
        rst = 1'b1;
        repeat (RST_CYCLES) @(negedge clk);
        rst = 1'b0;
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            cycle <= 64'd0;
        end else begin
            cycle <= cycle + 64'd1;
            if (cycle >= TIMEOUT) begin
                $display("TB_TIMEOUT cycle=%0d", cycle);
                $fatal(1);
            end
        end
    end

    // ---- 输入流 ----
    logic             src_valid;
    logic             src_ready;
    logic [IN_RW-1:0] src_data;
    logic             src_done;

    vec_source #(.RB(IN_RB), .ARG("in"), .SALT(0)) src (
        .clk   (clk),
        .rst   (rst),
        .valid (src_valid),
        .ready (src_ready),
        .data  (src_data),
        .done  (src_done)
    );

    logic [9:0]      x;
    logic [9:0]      y;
    logic [1:0]      lane;
    logic [LAW-1:0]  addr;

    assign x = src_data[IN_X_LSB +: IN_X_W];
    assign y = src_data[IN_Y_LSB +: IN_Y_W];

    sru_lane_map #(.W(W), .H(H), .TLOG(TLOG), .LANES(LANES)) dut (
        .x    (x),
        .y    (y),
        .lane (lane),
        .addr (addr)
    );

    // ---- 输出流：组合直通 ----
    logic              snk_valid;
    logic              snk_ready;
    logic [OUT_RW-1:0] snk_data;
    logic              snk_done;
    longint unsigned   sink_count;

    always_comb begin
        snk_data = '0;
        snk_data[OUT_LANE_LSB +: OUT_LANE_W] = OUT_LANE_W'(lane);
        snk_data[OUT_ADDR_LSB +: OUT_ADDR_W] = OUT_ADDR_W'(addr);
    end

    assign snk_valid = src_valid;
    assign src_ready = snk_ready;

    vec_sink #(.RB(OUT_RB), .ARG("out"), .SALT(1)) sink (
        .clk   (clk),
        .rst   (rst),
        .valid (snk_valid),
        .ready (snk_ready),
        .data  (snk_data),
        .done  (snk_done),
        .count (sink_count)
    );

    // ---- 输入范围检查（输出期望不在这里算，由金模型导出、比较器判）----
    always_ff @(posedge clk) begin
        if (!rst && src_valid && snk_ready) begin
            if ((int'(x) >= W) || (int'(y) >= H)) begin
                $display("TB_LANE_RANGE x=%0d y=%0d W=%0d H=%0d", x, y, W, H);
                $fatal(1);
            end
        end
    end

    initial begin
        wait (rst == 1'b0);
        repeat (2) @(posedge clk);
        if (LAW != OUT_ADDR_W) begin
            $display("TB_LANE_LAW law=%0d out_addr_w=%0d", LAW, OUT_ADDR_W);
            $fatal(1);
        end
        do @(posedge clk); while (!(src_done && snk_done));
        repeat (20) @(posedge clk);
        sink.close();
        $display("TB_DONE records=%0d cycles=%0d", sink_count, cycle);
        $finish;
    end

endmodule

// 800x600、TLOG=4：LANES = 1 / 2 / 4。
module tb_lane_map_1 ();
    tb_lane_map_core #(.W(800), .H(600), .TLOG(4), .LANES(1)) u_core ();
endmodule

module tb_lane_map_2 ();
    tb_lane_map_core #(.W(800), .H(600), .TLOG(4), .LANES(2)) u_core ();
endmodule

module tb_lane_map_4 ();
    tb_lane_map_core #(.W(800), .H(600), .TLOG(4), .LANES(4)) u_core ();
endmodule

// 非默认尺寸：40x24、块 4x4、4 路（TXN=10、TYN=6、KW=3、LANE_NPIX=288）。
module tb_lane_map_small ();
    tb_lane_map_core #(.W(40), .H(24), .TLOG(2), .LANES(4)) u_core ();
endmodule

`default_nettype wire
