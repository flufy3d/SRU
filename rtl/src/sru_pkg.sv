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

endpackage
`default_nettype wire
