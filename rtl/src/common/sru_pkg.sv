`default_nettype none
// SRU 跨模块共用的常数。数值与金模型同名常数一致（rtl/README.md 编码约定第 9 条）。
package sru_pkg;

    // sru/core/golden.py: DICER_REG_BITS。切分寄存器（位置、两个方向的差分链）的位宽上界，
    // 由「先拆分再切分」保证（docs/spec/primitive-fd-bicubic-v0.md 第 11 节）。
    localparam int DICER_REG_BITS = 48;

    // sru/core/golden.py: K_CAP。每个方向的切分幂次上限，ku、kv ∈ 1..K_CAP。
    localparam int K_CAP = 4;

    // 切向量 6*d1 - 3*d2 + 2*d3 的位宽：|6a| <= 6*2^47、|3b| <= 3*2^47、|2c| <= 2*2^47，
    // 和的绝对值 < 11*2^47 < 2^51，加符号位 52 位。
    localparam int DICER_TAN_BITS = 52;

    // ---- 多路填充：屏幕分块到「路」的地址映射（sru_lane_map）----
    // 块边长 = 2^TLOG 像素；TXN = ceil(W / 2^TLOG)、TYN = ceil(H / 2^TLOG)、
    // KW = ceil(TXN / LANES)。每一路存储器的项数 LANE_NPIX = TYN * KW * 2^(2*TLOG)，
    // 地址位宽 LAW = 能放下 LANE_NPIX - 1 的最小位宽（至少 1 位）。
    // 与 rtl/src/fill/sru_lane_map.sv 的 localparam、tools/rtl/cases_lane.py 的
    // lane_geometry / lane_npix / lane_law 逐式相同。
    function automatic int lane_npix(input int W, input int H,
                                     input int TLOG, input int LANES);
        int t, txn, tyn, kw;
        t   = 1 << TLOG;
        txn = (W + t - 1) / t;
        tyn = (H + t - 1) / t;
        kw  = (txn + LANES - 1) / LANES;
        return tyn * kw * t * t;
    endfunction

    function automatic int lane_law(input int W, input int H,
                                    input int TLOG, input int LANES);
        int n;
        n = lane_npix(W, H, TLOG, LANES);
        return (n <= 1) ? 1 : $clog2(n);
    endfunction

endpackage
`default_nettype wire
