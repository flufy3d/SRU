`default_nettype none
// 视图变换：世界空间控制点（Q12）乘 4x4 视图矩阵（Q12），逐位对齐金模型
// sru.core.golden.view_transform 的纯整数分支。
//
// 每个控制点、每行 i = 0..2：
//   acc = c.x*m[i][0] + c.y*m[i][1] + c.z*m[i][2]    （精确整数，40 位有符号）
//   q   = acc >>> 12（算术右移，向下取整），r = acc 的低 12 位（0..4095）
//   inc = (r > 2048) || (r == 2048 && q 为奇数)       （半到偶舍入）
//   out = q + inc + m[i][3]
// 金模型 CPU 分支用 np.rint(acc / 4096)（半数到偶），GPU 分支就是上面这几行；
// 两条路径逐位相同，RTL 照纯整数这几行做。
//
// 位宽：旋转部分 |m| <= 4096，控制点 |c| < 2^19，乘法 20x16 -> 36 位有符号；
// 三个乘积求和 40 位；q 28 位；舍入后加平移 34 位，输出取低 32 位（Q12）。
// 调用方保证结果落在 32 位有符号范围内（场景与测试向量都满足）。平移用全部
// 32 位；旋转只用每个 32 位字的低 16 位（有符号）。
//
// 三级流水线，每级一拍，II = 1，全局使能 adv = !m_valid || m_ready：
//   1) 9 个乘积；
//   2) 每行三个乘积求和；
//   3) 半到偶舍入加平移。
// 视图矩阵准静态：有数据在流水线里时不变（调用方在放行控制点前锁存好）。
// 握手：valid 拉高后保持到握手、数据不变；valid 不组合依赖 ready；
// 同步高有效复位；没有上电初值。

module sru_view_xform #(parameter int TW = 32) (
    input  wire logic                 clk,
    input  wire logic                 rst,
    // 视图矩阵（准静态）：m[i][j] 在 view_m[(i*4 + j)*32 +: 32]，i = 0..2 行，
    // j = 0..3 列；32 位有符号 Q12
    input  wire logic [12*32-1:0]     view_m,
    input  wire logic                 s_valid,
    output logic                      s_ready,
    input  wire logic [TW-1:0]        s_tag,
    input  wire logic [3*20-1:0]      s_c,        // {z, y, x}，各 20 位有符号 Q12（世界空间）
    output logic                      m_valid,
    input  wire logic                 m_ready,
    output logic [TW-1:0]             m_tag,
    output logic [3*32-1:0]           m_v         // {z, y, x}，各 32 位有符号 Q12（视图空间）
);

    localparam int PROD_W = 36;      // 20x16 有符号乘积
    localparam int ACC_W  = 40;      // 三个 36 位乘积之和

    // ---------------------------------------------------------------- 输入字段

    logic signed [19:0] c_v [3];     // 控制点 x、y、z，Q12
    logic signed [15:0] m_rot [3][3];  // 旋转部分，低 16 位有符号
    logic signed [31:0] m_tr  [3];     // 平移部分，32 位有符号

    always_comb begin
        c_v[0] = s_c[0  +: 20];
        c_v[1] = s_c[20 +: 20];
        c_v[2] = s_c[40 +: 20];
        for (int i = 0; i < 3; i++) begin
            for (int j = 0; j < 3; j++) begin
                m_rot[i][j] = view_m[(i*4 + j)*32 +: 16];
            end
            m_tr[i] = view_m[(i*4 + 3)*32 +: 32];
        end
    end

    // ---------------------------------------------------------------- 第 1 级：9 个乘积

    logic signed [PROD_W-1:0] prd [3][3];

    always_comb begin
        for (int i = 0; i < 3; i++) begin
            for (int j = 0; j < 3; j++) begin
                prd[i][j] = c_v[j] * m_rot[i][j];    // 同一个 `*`，20x16
            end
        end
    end

    logic                       q1_valid;
    logic [TW-1:0]              q1_tag;
    logic signed [PROD_W-1:0]   q1_prd [3][3];

    // ---------------------------------------------------------------- 第 2 级：求和

    logic signed [ACC_W-1:0] acc_c [3];

    always_comb begin
        for (int i = 0; i < 3; i++) begin
            acc_c[i] = q1_prd[i][0] + q1_prd[i][1] + q1_prd[i][2];  // 40 位有符号
        end
    end

    logic                       q2_valid;
    logic [TW-1:0]              q2_tag;
    logic signed [ACC_W-1:0]    q2_acc [3];

    // ---------------------------------------------------------------- 第 3 级：舍入加平移

    logic signed [31:0] out_c [3];

    always_comb begin
        for (int i = 0; i < 3; i++) begin
            logic signed [ACC_W-1:0] acc;
            logic signed [27:0]      q;        // ACC_W - 12
            logic [11:0]             r;
            logic                    inc;
            logic signed [33:0]      sum;

            acc = q2_acc[i];
            q   = acc >>> 12;                  // 算术右移 = 向下取整
            r   = acc[11:0];                   // 0..4095
            // 半到偶：超过半数向上，正好半数时向偶数（q 为奇数才加 1）
            inc = (r > 12'd2048) || ((r == 12'd2048) && q[0]);
            sum = {{6{q[27]}}, q}
                + {{33{1'b0}}, inc}
                + {{2{m_tr[i][31]}}, m_tr[i]};
            out_c[i] = sum[31:0];              // Q12
        end
    end

    logic                       q3_valid;
    logic [TW-1:0]              q3_tag;
    logic signed [31:0]         q3_out [3];

    // ---------------------------------------------------------------- 握手与流水线

    wire logic adv;

    assign m_valid = q3_valid;
    assign adv     = !q3_valid || m_ready;     // 整条流水线一起前进（没有内部反压）
    assign s_ready = !rst && adv;
    assign m_tag   = q3_tag;

    always_ff @(posedge clk) begin
        if (rst) begin
            q1_valid <= 1'b0;
            q1_tag   <= '0;
            q2_valid <= 1'b0;
            q2_tag   <= '0;
            q3_valid <= 1'b0;
            q3_tag   <= '0;
        end else if (adv) begin
            q1_valid <= s_valid;
            q1_tag   <= s_tag;
            q2_valid <= q1_valid;
            q2_tag   <= q1_tag;
            q3_valid <= q2_valid;
            q3_tag   <= q2_tag;

            for (int i = 0; i < 3; i++) begin
                for (int j = 0; j < 3; j++) begin
                    q1_prd[i][j] <= prd[i][j];
                end
                q2_acc[i] <= acc_c[i];
                q3_out[i] <= out_c[i];
            end
        end
    end

    // m_v 排法：x 在 [0 +: 32]，y 在 [32 +: 32]，z 在 [64 +: 32]。
    assign m_v[0  +: 32] = q3_out[0];
    assign m_v[32 +: 32] = q3_out[1];
    assign m_v[64 +: 32] = q3_out[2];

endmodule
`default_nettype wire
