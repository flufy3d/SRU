`default_nettype none
// 屏幕分块到「路」的地址映射（纯组合）。
//
// 画面 W x H，块边长 2^TLOG 像素，路数 LANES（1、2、4）。把画面切成
// TXN x TYN 个块（TXN = ceil(W / 2^TLOG)、TYN = ceil(H / 2^TLOG)），
// 按下面的规则把块分给各路，每一路只存分给它的那些块：
//
//   tx  = x >> TLOG              ty  = y >> TLOG
//   xin = x & (2^TLOG - 1)       yin = y & (2^TLOG - 1)
//   S   = LANES / 2              （LANES = 1 -> 0，2 -> 1，4 -> 2）
//   lane = (tx + S * ty) mod LANES
//   k    = tx >> log2(LANES)     （同一行里归同一路的块，按 tx 从小到大的序号）
//   KW   = ceil(TXN / LANES)
//   addr = ((ty * KW + k) << (2 * TLOG)) | (yin << TLOG) | xin
//
// LANES = 2 时 lane = (tx + ty) mod 2 是棋盘格；LANES = 4 时每行错开 2 块。
// 每一路存储器的项数 LANE_NPIX = TYN * KW * 2^(2*TLOG)，地址位宽 LAW = 能放下
// LANE_NPIX - 1 的最小位宽；两者由 sru_pkg::lane_npix / sru_pkg::lane_law 给出，
// 上层例化存储器时用同一对函数，保证两边一致。
//
// 单射（写进 tests/test_rtl_lane.py 验证）：固定 lane 后，lane 决定 tx mod LANES，
// 于是 k = tx >> log2(LANES) 与 ty 一起唯一确定块；块内偏移 (yin, xin) 唯一确定
// 像素。所以同一路里 (ty, k, yin, xin) 互不相同，addr 不会重复。addr < LANE_NPIX
// 由 ty < TYN、k < KW、yin / xin < 2^TLOG 直接得到。
//
// ty * KW 用按常数位展开的移位加（row_base），没有乘法器、没有除法 / 取模；
// lane 的 mod LANES 用掩码（LANES 是 2 的幂）。
//
// 只用组合逻辑；x / y 必须满足 0 <= x < W、0 <= y < H（由调用方保证）。
module sru_lane_map #(
    parameter int W     = 800,
    parameter int H     = 600,
    parameter int TLOG  = 4,     // 块边长 = 2^TLOG 像素
    parameter int LANES = 4      // 1、2、4
) (
    input  wire logic [9:0] x,        // 0 <= x < W
    input  wire logic [9:0] y,        // 0 <= y < H
    output logic [1:0]      lane,     // 这个像素归哪一路
    output logic [sru_pkg::lane_law(W, H, TLOG, LANES)-1:0] addr
);

    localparam int T         = 1 << TLOG;
    localparam int TXN       = (W + T - 1) / T;
    localparam int TYN       = (H + T - 1) / T;
    localparam int KW        = (TXN + LANES - 1) / LANES;
    localparam int LANE_NPIX = sru_pkg::lane_npix(W, H, TLOG, LANES);
    localparam int LAW       = sru_pkg::lane_law(W, H, TLOG, LANES);
    localparam int KLOG      = $clog2(LANES);                   // LANES = 1 -> 0
    localparam int SLOG      = (LANES == 1) ? 0 : ($clog2(LANES) - 1);
    localparam int KWB       = (KW <= 1) ? 0 : $clog2(KW);

    logic [9:0]  tx, ty, xin, yin, k;
    logic [11:0] lane_sum;

    assign tx  = x >> TLOG;
    assign ty  = y >> TLOG;
    assign xin = x & 10'(T - 1);
    assign yin = y & 10'(T - 1);
    assign k   = tx >> KLOG;

    // lane = (tx + (LANES / 2) * ty) mod LANES；LANES 是 2 的幂，用掩码代替取模。
    assign lane_sum = 12'(tx) + (12'(ty) << SLOG);
    assign lane     = 2'(lane_sum & 12'(LANES - 1));

    // ty * KW：KW 是常数，按它的二进制位展开成移位相加（不用乘法器）。
    function automatic logic [LAW-1:0] row_base(input logic [9:0] ty_in);
        logic [LAW-1:0] acc;
        acc = '0;
        for (int b = 0; b <= KWB; b++) begin
            if (((KW >> b) & 1) != 0) begin
                acc = acc + (LAW'(ty_in) << b);
            end
        end
        return acc;
    endfunction

    logic [LAW-1:0] blk;
    logic [LAW-1:0] blk_addr;

    assign blk      = row_base(ty) + LAW'(k);
    assign blk_addr = blk << (2 * TLOG);
    assign addr     = blk_addr | (LAW'(yin) << TLOG) | LAW'(xin);

endmodule
`default_nettype wire
