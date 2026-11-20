`default_nettype none
// 双层前向差分切分器：把一个子片按步长 2^-ku、2^-kv 切成 (2^kv+1) x (2^ku+1) 个采样点，
// 每拍输出一个采样点的位置和两个切向量。逐位对齐金模型 sru.core.patch.dice_with_tangents。
//
// 外层状态 D[i][j]（16 个差分寄存器）：整片在 t=0 处的差分初值，每个方向的行往前走时沿 v 递推。
// 内层状态 R[i][j]（16 个差分寄存器）：本行起点的值；一行内沿 u 递推。
//   pos = R[0][0]
//   du  = 6 R[1][0] - 3 R[2][0] + 2 R[3][0]
//   dv  = 6 R[0][1] - 3 R[0][2] + 2 R[0][3]
// 三个分量 x/y/z 各一套，彼此完全独立；寄存器 48 位有符号，加法按 48 位回绕（金模型保证不溢出）。
//
// 吞吐：下游一直 ready 时子片内每拍一个采样点，换行也不空拍（换行的那一拍同时算完 v 步
// 并把新一行装进 R）。子片之间空 1 拍（回 IDLE 等下一个 s_valid）。
// 握手：valid 拉高后保持到握手，数据不变；valid 不组合依赖 ready；同步高有效复位；没有上电初值。
// 没有乘法器：切向量的 6a = 4a + 2a、3a = 2a + a 只用移位和加减。

module sru_fd_dicer
    import sru_pkg::*;
#(parameter int TW = 32)                                 // 标签位宽（顶层串联时带局部原点与子片位置）
(
    input  wire logic                           clk,
    input  wire logic                           rst,
    // 上游：每个子片一条
    input  wire logic                           s_valid,
    output logic                                s_ready,
    input  wire logic [TW-1:0]                  s_tag,     // 原样带到输出（片号等）
    input  wire logic [2:0]                     s_ku,      // 1..4
    input  wire logic [2:0]                     s_kv,      // 1..4
    input  wire logic [48*DICER_REG_BITS-1:0]   s_d,       // d[i][j][c] 见下面的排法
    // 下游：每个采样点一条
    output logic                                m_valid,
    input  wire logic                           m_ready,
    output logic [TW-1:0]                       m_tag,
    output logic [4:0]                          m_iu,      // 0..2^ku
    output logic [4:0]                          m_iv,      // 0..2^kv
    output logic                                m_last,    // 该子片的最后一个采样点
    output logic [3*DICER_REG_BITS-1:0]         m_pos,     // {z, y, x}，每个 48 位有符号
    output logic [3*DICER_TAN_BITS-1:0]         m_du,      // {z, y, x}，每个 52 位有符号
    output logic [3*DICER_TAN_BITS-1:0]         m_dv
);

    // s_d 的排法：d[i][j][c] 在 s_d[((i*4 + j)*3 + c)*48 +: 48]，48 位有符号。
    wire logic signed [DICER_REG_BITS-1:0] s_arr [4][4][3];

    genvar gi, gj, gc;
    generate
        for (gi = 0; gi < 4; gi++) begin : g_i
            for (gj = 0; gj < 4; gj++) begin : g_j
                for (gc = 0; gc < 3; gc++) begin : g_c
                    assign s_arr[gi][gj][gc] =
                        s_d[((gi*4 + gj)*3 + gc)*DICER_REG_BITS +: DICER_REG_BITS];
                end
            end
        end
    endgenerate

    typedef enum logic {ST_IDLE, ST_ACTIVE} state_e;

    state_e st;
    logic [TW-1:0] tag_q;
    logic [2:0]  ku_q;
    logic [2:0]  kv_q;
    wire logic [4:0] nu;             // 2^ku，1..16
    wire logic [4:0] nv;             // 2^kv，1..16
    logic [4:0]  iu;                 // 当前采样点的列，0..nu
    logic [4:0]  iv;                 // 当前采样点的行，0..nv

    // D[i][j][c]：外层差分寄存器，48 位有符号
    logic signed [DICER_REG_BITS-1:0] d_q [4][4][3];
    // R[i][j][c]：内层差分寄存器，48 位有符号
    logic signed [DICER_REG_BITS-1:0] r_q [4][4][3];
    // 状态更新用的加法结果，48 位有符号（沿 u 一步或沿 v 一步，两者互斥）
    logic signed [DICER_REG_BITS-1:0] sum [4][4][3];

    assign s_ready = (st == ST_IDLE);
    assign nu      = 5'd1 << ku_q;
    assign nv      = 5'd1 << kv_q;

    wire logic ld;
    wire logic xfer;
    wire logic row_end;
    wire logic patch_end;
    wire logic v_step;

    assign ld        = s_valid && s_ready;                           // 收下一个子片
    assign xfer      = (st == ST_ACTIVE) && m_valid && m_ready;      // 一个采样点被取走
    assign row_end   = xfer && (iu == nu);                           // 本行最后一个点
    assign patch_end = row_end && (iv == nv);                        // 本子片最后一个点
    assign v_step    = row_end && !patch_end;                        // 该沿 v 前进一步并换行

    // 切向量：6 a - 3 b + 2 c，52 位有符号。6a = 4a + 2a，3b = 2b + b。
    function automatic logic signed [DICER_TAN_BITS-1:0] tan(
        input logic signed [DICER_REG_BITS-1:0] a,
        input logic signed [DICER_REG_BITS-1:0] b,
        input logic signed [DICER_REG_BITS-1:0] c
    );
        logic signed [DICER_TAN_BITS-1:0] a52;
        logic signed [DICER_TAN_BITS-1:0] b52;
        logic signed [DICER_TAN_BITS-1:0] c52;
        a52 = {{(DICER_TAN_BITS-DICER_REG_BITS){a[DICER_REG_BITS-1]}}, a};
        b52 = {{(DICER_TAN_BITS-DICER_REG_BITS){b[DICER_REG_BITS-1]}}, b};
        c52 = {{(DICER_TAN_BITS-DICER_REG_BITS){c[DICER_REG_BITS-1]}}, c};
        return ((a52 <<< 2) + (a52 <<< 1)) - (b52 + (b52 <<< 1)) + (c52 <<< 1);
    endfunction

    // 输出看寄存器 R（valid 期间 R 不变，所以数据稳定）。
    assign m_valid = (st == ST_ACTIVE);
    assign m_tag   = tag_q;
    assign m_iu    = iu;
    assign m_iv    = iv;
    assign m_last  = (iu == nu) && (iv == nv);
    assign m_pos   = {r_q[0][0][2], r_q[0][0][1], r_q[0][0][0]};
    assign m_du    = {tan(r_q[1][0][2], r_q[2][0][2], r_q[3][0][2]),
                      tan(r_q[1][0][1], r_q[2][0][1], r_q[3][0][1]),
                      tan(r_q[1][0][0], r_q[2][0][0], r_q[3][0][0])};
    assign m_dv    = {tan(r_q[0][1][2], r_q[0][2][2], r_q[0][3][2]),
                      tan(r_q[0][1][1], r_q[0][2][1], r_q[0][3][1]),
                      tan(r_q[0][1][0], r_q[0][2][0], r_q[0][3][0])};

    // 共用加法器组（每个分量 15 个 48 位加法器）：
    //   v_step 时算 D 沿 v 的一步 d[i][j] + d[i][j+1]，其余时候算 R 沿 u 的一步 r[i][j] + r[i+1][j]；
    //   i = 3 的 row 只出现在 v_step，j = 3 的列只出现在沿 u 的一步。两种步互斥，共用同一组。
    always_comb begin
        for (int c = 0; c < 3; c++) begin
            for (int i = 0; i < 3; i++) begin
                for (int j = 0; j < 3; j++) begin
                    sum[i][j][c] = v_step ? (d_q[i][j][c] + d_q[i][j+1][c])
                                          : (r_q[i][j][c] + r_q[i+1][j][c]);
                end
                sum[i][3][c] = r_q[i][3][c] + r_q[i+1][3][c];
            end
            for (int j = 0; j < 3; j++) begin
                sum[3][j][c] = d_q[3][j][c] + d_q[3][j+1][c];
            end
            sum[3][3][c] = '0;  // 没有对应的状态寄存器
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            st      <= ST_IDLE;
            tag_q   <= '0;
            ku_q    <= '0;
            kv_q    <= '0;
            iu      <= '0;
            iv      <= '0;
        end else if (ld) begin
            // 收下一个子片：D 与 R 都装初值，R 是第 0 行的起点。
            st    <= ST_ACTIVE;
            tag_q <= s_tag;
            ku_q  <= s_ku;
            kv_q  <= s_kv;
            iu    <= '0;
            iv    <= '0;
            for (int c = 0; c < 3; c++) begin
                for (int i = 0; i < 4; i++) begin
                    for (int j = 0; j < 4; j++) begin
                        d_q[i][j][c] <= s_arr[i][j][c];
                        r_q[i][j][c] <= s_arr[i][j][c];
                    end
                end
            end
        end else if (xfer) begin
            if (iu == nu) begin
                iu <= '0;
                if (iv != nv) begin
                    // 换行：先沿 v 前进 D 一步，新一行的 R 就等于推进后的 D。
                    iv <= iv + 5'd1;
                    for (int c = 0; c < 3; c++) begin
                        for (int i = 0; i < 4; i++) begin
                            for (int j = 0; j < 4; j++) begin
                                d_q[i][j][c] <= (j < 3) ? sum[i][j][c] : d_q[i][j][c];
                                r_q[i][j][c] <= (j < 3) ? sum[i][j][c] : d_q[i][j][c];
                            end
                        end
                    end
                end else begin
                    // 最后一行输出完：回 IDLE，等下一个子片。
                    st <= ST_IDLE;
                end
            end else begin
                // 行内沿 u 前进一步：R[0] += R[1]、R[1] += R[2]、R[2] += R[3]，R[3] 不动。
                iu <= iu + 5'd1;
                for (int c = 0; c < 3; c++) begin
                    for (int i = 0; i < 3; i++) begin
                        for (int j = 0; j < 4; j++) begin
                            r_q[i][j][c] <= sum[i][j][c];
                        end
                    end
                end
            end
        end
    end

endmodule
`default_nettype wire
