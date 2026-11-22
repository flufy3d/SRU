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
// 流水线（每级寄存器的数据路径最多一层 48/52 位加法、减法或二选一）：
//   IN   收子片那一拍把 s_d / s_tag / s_ku / s_kv 装进输入寄存器；下一拍 LD 才装 D / R。
//        上游寄存器片的 m_valid 只扇到输入寄存器的使能，不再直接扇到 45 组差分寄存器的装载口。
//   LD   D、R 装输入寄存器，行 / 列结束标志一起复位（1 拍）。
//   ACT  一拍算一个采样点：
//          差分递推 r[i][j] += r[i+1][j] 是一层 48 位加法；
//          行尾那一拍不做递推，改算下一行的 D 一步（D[i][j] += D[i][j+1]，一层加法）
//          存进 sum_q，下一拍 RD 再装进 D / R，所以换行只多 1 拍、不多空整个行。
//          行 / 列结束标志在计数器更新那一拍算好存进寄存器（col_end / row_end），
//          宽寄存器的装载 / 选择只看寄存器，不再由 iu / iv 的比较直接决定。
//   RD   换行：D / R 装 sum_q（j = 3 的列没有差分，R[.,3] 装旧的 D[.,3]），
//        同一拍用 sum_q 算新行第一个点的切向量。
//   切向量分三级：T1 6a 与 3b（一层加法）、T2 6a - 3b（一层减法）、T3 + 2c（一层加法），
//   位置与 (tag, iu, iv, last) 跟着走同样的级数。T3 直接装输出寄存器。
//
// 吞吐：下游一直 ready 时子片内每拍一个采样点（换行不多空拍，只是行尾那一拍算 D 一步）；
// 子片之间等流水线排空（3 级切向量 + 输出寄存器），第一个采样点比收下晚 4 拍
// （LD + 3 级切向量）。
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

    typedef enum logic [1:0] {ST_IDLE, ST_LOAD, ST_ACTIVE, ST_ROWLD} state_e;

    state_e st;
    logic [TW-1:0] tag_q;              // 当前点的 tag
    logic [4:0]  nu_r;                 // 2^ku，1..16
    logic [4:0]  nv_r;                 // 2^kv，1..16
    logic [4:0]  iu;                   // 当前采样点的列，0..nu
    logic [4:0]  iv;                   // 当前采样点的行，0..nv
    logic        col_end;              // iu == nu（本行最后一个点），随计数器一起寄存
    logic        row_end;              // iv == nv（本子片最后一行）

    // 输入寄存器：收子片那一拍装，LD 那一拍装进 D / R
    logic [TW-1:0] in_tag;
    logic [2:0]    in_ku, in_kv;
    logic signed [DICER_REG_BITS-1:0] in_d [4][4][3];

    // D[i][j][c]：外层差分寄存器，48 位有符号
    logic signed [DICER_REG_BITS-1:0] d_q [4][4][3];
    // R[i][j][c]：内层差分寄存器，48 位有符号
    logic signed [DICER_REG_BITS-1:0] r_q [4][4][3];
    // 换行那一拍算出的 D 一步（只存 j = 0..2；j = 3 的列没有差分）
    logic signed [DICER_REG_BITS-1:0] sum_q [4][4][3];

    // 切向量流水线：T1 = {6a, 3b, 2c}，T2 = 6a - 3b（2c 跟着走），T3 = T2 + 2c。
    // 下标 [分量][方向]，方向 0 = du，1 = dv。
    logic signed [DICER_TAN_BITS-1:0] t1a_q [3][2];
    logic signed [DICER_TAN_BITS-1:0] t1b_q [3][2];
    logic signed [DICER_TAN_BITS-1:0] t1c_q [3][2];
    logic signed [DICER_TAN_BITS-1:0] t2_q  [3][2];
    logic signed [DICER_TAN_BITS-1:0] t2c_q [3][2];

    // 位置与描述符跟着切向量走两级
    logic signed [DICER_REG_BITS-1:0] p1_q [3];
    logic signed [DICER_REG_BITS-1:0] p2_q [3];
    logic [TW+11-1:0] desc1_q;          // {tag, iu, iv, last}
    logic [TW+11-1:0] desc2_q;

    logic v1_q, v2_q;
    logic m_valid_r;

    // 收下一个子片要等上一片的输出全部出完：sru_dice_front 在握手那一拍记下 ku / kv，
    // 假设同一时刻只有一片在切。输出寄存器被占时也不收（否则上一片的最后一条会被新片覆盖）。
    assign s_ready  = (st == ST_IDLE) && !v1_q && !v2_q && (!m_valid_r || m_ready);

    wire logic ld       = s_valid && s_ready;
    wire logic en       = !m_valid_r || m_ready;                // 输出寄存器这一拍能装新数据
    wire logic compute  = en && ((st == ST_ACTIVE) || (st == ST_ROWLD));
    wire logic row_ld   = (st == ST_ROWLD);
    // 这一拍正在算的点的行列号：换行那一拍是 (0, iv+1)，计数器本拍末尾才更新
    wire logic [4:0] pt_iu = row_ld ? 5'd0 : iu;
    wire logic [4:0] pt_iv = row_ld ? (iv + 5'd1) : iv;
    wire logic last_now = (pt_iu == nu_r) && (pt_iv == nv_r);

    // ---------------------------------------------------------------- 差分递推

    // 沿 u 一步（ACTIVE，非行尾）：r[i][j] + r[i+1][j]，i = 0..2
    // 行尾那一拍算换行的一步：d[i][j] + d[i][j+1]，j = 0..2（存 sum_q）
    // 两组寄存器各有自己的使能，数据路径上都只有一层 48 位加法。
    always_ff @(posedge clk) begin
        if (rst) begin
            // 数据寄存器不复位
        end else if (ld) begin
            for (int c = 0; c < 3; c++) begin
                for (int i = 0; i < 4; i++) begin
                    for (int j = 0; j < 4; j++) begin
                        in_d[i][j][c] <= s_arr[i][j][c];
                    end
                end
            end
            in_tag <= s_tag;
            in_ku  <= s_ku;
            in_kv  <= s_kv;
        end else if (st == ST_LOAD) begin
            // 装初值：D 与 R 都是 s_d
            for (int c = 0; c < 3; c++) begin
                for (int i = 0; i < 4; i++) begin
                    for (int j = 0; j < 4; j++) begin
                        d_q[i][j][c] <= in_d[i][j][c];
                        r_q[i][j][c] <= in_d[i][j][c];
                    end
                end
            end
        end else if (st == ST_ROWLD) begin
            // 新一行：D 装换行那一步的结果；R 直接装新行的第 1 列（第 0 列这一拍就用
            // sum_q 算掉了）。j = 3 的列没有差分，沿 u 的一步是 D[.,3] + D[.,3]。
            for (int c = 0; c < 3; c++) begin
                for (int i = 0; i < 4; i++) begin
                    for (int j = 0; j < 3; j++) begin
                        d_q[i][j][c] <= sum_q[i][j][c];
                        if (i < 3)
                            r_q[i][j][c] <= sum_q[i][j][c] + sum_q[i+1][j][c];
                        else
                            r_q[i][j][c] <= sum_q[i][j][c];
                    end
                    if (i < 3)
                        r_q[i][3][c] <= d_q[i][3][c] + d_q[i+1][3][c];
                    else
                        r_q[i][3][c] <= d_q[i][3][c];
                end
            end
        end else if (compute && (st == ST_ACTIVE) && !col_end) begin
            // 行内沿 u 前进一步：R[0] += R[1]、R[1] += R[2]、R[2] += R[3]，R[3] 不动。
            for (int c = 0; c < 3; c++) begin
                for (int i = 0; i < 3; i++) begin
                    for (int j = 0; j < 4; j++) begin
                        r_q[i][j][c] <= r_q[i][j][c] + r_q[i+1][j][c];
                    end
                end
            end
        end
    end

    // 行尾那一拍算下一行的 D 一步（sum_q 是独立的一组寄存器）
    always_ff @(posedge clk) begin
        if (rst) begin
            // 数据寄存器不复位
        end else if (compute && (st == ST_ACTIVE) && col_end) begin
            for (int c = 0; c < 3; c++) begin
                for (int i = 0; i < 4; i++) begin
                    for (int j = 0; j < 3; j++) begin
                        sum_q[i][j][c] <= d_q[i][j][c] + d_q[i][j+1][c];
                    end
                end
            end
        end
    end

    // ---------------------------------------------------------------- 切向量流水线

    // T1 的输入：行内取 R；换行那一拍（RD）取 sum_q 与旧的 D[.,3]。
    // 按分量展开（du 与 dv 各三个 48 位二选一），选择器是寄存器 row_ld。
    logic signed [DICER_REG_BITS-1:0] dua [3];
    logic signed [DICER_REG_BITS-1:0] dub [3];
    logic signed [DICER_REG_BITS-1:0] duc [3];
    logic signed [DICER_REG_BITS-1:0] dva [3];
    logic signed [DICER_REG_BITS-1:0] dvb [3];
    logic signed [DICER_REG_BITS-1:0] dvc [3];
    logic signed [DICER_REG_BITS-1:0] pos_c [3];

    always_comb begin
        for (int c = 0; c < 3; c++) begin
            if (row_ld) begin
                dua[c] = sum_q[1][0][c];
                dub[c] = sum_q[2][0][c];
                duc[c] = sum_q[3][0][c];
                dva[c] = sum_q[0][1][c];
                dvb[c] = sum_q[0][2][c];
                dvc[c] = d_q[0][3][c];
                pos_c[c] = sum_q[0][0][c];
            end else begin
                dua[c] = r_q[1][0][c];
                dub[c] = r_q[2][0][c];
                duc[c] = r_q[3][0][c];
                dva[c] = r_q[0][1][c];
                dvb[c] = r_q[0][2][c];
                dvc[c] = r_q[0][3][c];
                pos_c[c] = r_q[0][0][c];
            end
        end
    end

    // 把 48 位符号扩展到 52 位（符号扩展是连线）
    function automatic logic signed [DICER_TAN_BITS-1:0] ext52(
        input logic signed [DICER_REG_BITS-1:0] v);
        ext52 = {{(DICER_TAN_BITS-DICER_REG_BITS){v[DICER_REG_BITS-1]}}, v};
    endfunction

    // 第 1 级：6a = 4a + 2a、3b = 2b + b、2c（每个分量、每个方向各一层加法），
    // 位置与描述符同拍进寄存器。
    always_ff @(posedge clk) begin
        if (rst) begin
            // 数据寄存器不复位
        end else if (compute) begin
            for (int c = 0; c < 3; c++) begin
                t1a_q[c][0] <= (ext52(dua[c]) <<< 2) + (ext52(dua[c]) <<< 1);
                t1b_q[c][0] <= ext52(dub[c]) + (ext52(dub[c]) <<< 1);
                t1c_q[c][0] <= ext52(duc[c]) <<< 1;
                t1a_q[c][1] <= (ext52(dva[c]) <<< 2) + (ext52(dva[c]) <<< 1);
                t1b_q[c][1] <= ext52(dvb[c]) + (ext52(dvb[c]) <<< 1);
                t1c_q[c][1] <= ext52(dvc[c]) <<< 1;
                p1_q[c]     <= pos_c[c];
            end
            desc1_q <= {tag_q, pt_iu, pt_iv, last_now};
        end
    end

    // 第 2 / 3 级与输出寄存器
    always_ff @(posedge clk) begin
        if (rst) begin
            v1_q      <= 1'b0;
            v2_q      <= 1'b0;
            m_valid_r <= 1'b0;
        end else if (en) begin
            v1_q      <= compute;
            v2_q      <= v1_q;
            m_valid_r <= v2_q;
            if (v1_q) begin
                for (int c = 0; c < 3; c++) begin
                    t2_q[c][0]  <= t1a_q[c][0] - t1b_q[c][0];
                    t2_q[c][1]  <= t1a_q[c][1] - t1b_q[c][1];
                    t2c_q[c][0] <= t1c_q[c][0];
                    t2c_q[c][1] <= t1c_q[c][1];
                    p2_q[c]     <= p1_q[c];
                end
                desc2_q <= desc1_q;
            end
            if (v2_q) begin
                for (int c = 0; c < 3; c++) begin
                    m_du[c*DICER_TAN_BITS +: DICER_TAN_BITS] <= t2_q[c][0] + t2c_q[c][0];
                    m_dv[c*DICER_TAN_BITS +: DICER_TAN_BITS] <= t2_q[c][1] + t2c_q[c][1];
                    m_pos[c*DICER_REG_BITS +: DICER_REG_BITS] <= p2_q[c];
                end
                m_tag  <= desc2_q[11 +: TW];
                m_iu   <= desc2_q[6 +: 5];
                m_iv   <= desc2_q[1 +: 5];
                m_last <= desc2_q[0];
            end
        end
    end

    assign m_valid = m_valid_r;

    // ---------------------------------------------------------------- 状态机 / 计数器

    always_ff @(posedge clk) begin
        if (rst) begin
            st      <= ST_IDLE;
            tag_q   <= '0;
            nu_r    <= '0;
            nv_r    <= '0;
            iu      <= '0;
            iv      <= '0;
            col_end <= 1'b0;
            row_end <= 1'b0;
        end else begin
            case (st)
                ST_IDLE: begin
                    if (ld) st <= ST_LOAD;
                end
                ST_LOAD: begin
                    st      <= ST_ACTIVE;
                    tag_q   <= in_tag;
                    nu_r    <= 5'd1 << in_ku;
                    nv_r    <= 5'd1 << in_kv;
                    iu      <= '0;
                    iv      <= '0;
                    col_end <= 1'b0;
                    row_end <= 1'b0;
                end
                ST_ACTIVE: begin
                    if (compute) begin
                        if (!col_end) begin
                            iu      <= iu + 5'd1;
                            col_end <= ((iu + 5'd1) == nu_r);
                        end else if (!row_end) begin
                            st <= ST_ROWLD;
                        end else begin
                            st <= ST_IDLE;
                        end
                    end
                end
                ST_ROWLD: begin
                    if (compute) begin
                        st      <= ST_ACTIVE;
                        // ROWLD 这一拍已经算了新行的第 0 列，计数器从第 1 列继续
                        iu      <= 5'd1;
                        col_end <= (5'd1 == nu_r);
                        iv      <= iv + 5'd1;
                        row_end <= ((iv + 5'd1) == nv_r);
                    end
                end
                default: st <= ST_IDLE;
            endcase
        end
    end

endmodule
`default_nettype wire
