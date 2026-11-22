`default_nettype none
// 微四边形组装单元：把「行 j 外层、列 i 内层」到达的顶点流组成微四边形流。
// 角点编号与金模型 `sru/core/fill.py::prepare` 一致：
//   角点 0 = 顶点 (j,   i)     角点 1 = 顶点 (j,   i+1)
//   角点 3 = 顶点 (j+1, i)     角点 2 = 顶点 (j+1, i+1)（本拍刚到的那个）
// 四边形在角点 2 到达时输出，顺序是 j 外层、i 内层，与 qlocal = j*2^ku + i 递增一致。
//
// 存储：上一行的全部顶点（最多 2^ku+1 = 17 项）在寄存器组 row_q 里，本行的前一个顶点在
// prev_q。收到顶点 (j,i)（i>0）时：row_q[i-1] 里还是上一行的 (j-1,i-1)（四边形
// (j-1,i-1) 的角点 0），row_q[i] 里还是上一行的 (j-1,i)（角点 1），prev_q 是本行的
// (j,i-1)（角点 3），本拍的 s_vtx 是 (j,i)（角点 2）；同一拍把 row_q[i-1] 覆盖成
// 本行的 (j,i-1)。列 i = 2^ku 时再补写 row_q[2^ku] = (j,2^ku)，否则它永远拿不到
// 本行最后一列。片内第一行（j = 0）不产生四边形，只用来把行缓冲填成本行的值。
//
// u / v 的 Q16 坐标（与 prepare 里的整除公式逐位相同，den 都是 2 的幂）：
//   u_q16 = ((iu*2^ku + i) * 65536 + 2^(su+ku-1)) >> (su+ku)     // den_u = 2^(su+ku)
//   v_q16 = ((iv*2^kv + j) * 65536 + 2^(sv+kv-1)) >> (sv+kv)     // den_v = 2^(sv+kv)
// 被除数非负，右移就是向下取整（`prepare` 里是 // den）；乘 2^ku 用移位，没有乘法器。
//
// 流水线（每级寄存器的数据路径最多一层 32 位加法或一次桶形移位）：
//   A  收顶点：x / y 截短、坐标越界比较、iu*2^ku+ju 与 su+ku（窄），以及行缓冲的
//      读列号 / 四边形列号 / 是否行末，全部进寄存器。
//   B  u/v 的分子：u_acc = (u_num << 16) + 2^(u_sh-1)（一次加法），v 同。
//   C  u/v 的右移（一次桶形移位），组成顶点记录，写行缓冲 / prev_q，同时组成四边形
//      装输出寄存器（角点 0 / 1 从行缓冲寄存器组读旧值，写新值同拍）。
// A / B / C 与行缓冲共用一个使能 en = !m_valid || m_ready，下游停顿时整条流水线一起停。
//
// 吞吐：下游一直 ready 时每拍一个顶点、每个四边形一拍；反压由 s_ready 挡住上游
// （输出寄存器被占）。握手、复位按 rtl/README.md：valid 拉高后保持到握手、期间数据
// 不变，valid 不组合依赖 ready，同步高有效复位，没有上电初值。
//
// keep（四个角点的 dvalid 都为真）为假的四边形下游会丢弃，本单元把它的坐标 / 深度 /
// u / v 全部写 0（与对拍向量的约定一致）。err_range 是粘滞标志：出现过 keep 为真但
// 某个角点坐标超出 XW 位有符号范围的四边形（设计上不应出现，数据错误）。
// 坐标按低 XW 位截短（超出范围只置 err_range，不做饱和）；这种四边形的 keep 一定为假
// 或已被 err_range 标出，所以截短的值不会进入下游的可见结果。
//
// 附加数据 s_ext（EXTW 位）：随顶点一起存进行缓冲，组成四边形时四个角点各自带出，
// 角点 k 的在 m_ext[k*EXTW +: EXTW]。本单元不解释它的内容（顶层用它带顶点法线）。
// keep 为假的四边形 m_ext 也写 0。

module sru_quad_assemble #(parameter int TW = 32, parameter int XW = 20,
                           parameter int EXTW = 1) (
    input  wire logic                   clk,
    input  wire logic                   rst,
    // 上游：每个顶点一条（子片内行 j 外层、列 i 内层；一个子片的顶点连续到达）
    input  wire logic                   s_valid,
    output logic                        s_ready,
    input  wire logic [TW-1:0]          s_tag,     // 子片的标签，原样带到该子片的每个四边形
    input  wire logic [2:0]             s_ku,      // 1..4
    input  wire logic [2:0]             s_kv,      // 1..4
    input  wire logic [3:0]             s_su,      // 0..8
    input  wire logic [3:0]             s_sv,      // 0..8
    input  wire logic [7:0]             s_iu,      // 面片内 u 方向的子片号
    input  wire logic [7:0]             s_iv,      // 面片内 v 方向的子片号
    input  wire logic [4:0]             s_ju,      // 列号 i，0..2^ku（由上游保证）
    input  wire logic [4:0]             s_jv,      // 行号 j，0..2^kv（由上游保证）
    input  wire logic signed [63:0]     s_px_sub,  // 屏幕 x，Q4
    input  wire logic signed [63:0]     s_py_sub,  // 屏幕 y，Q4
    input  wire logic signed [39:0]     s_d_q,     // 深度 Q16
    input  wire logic                   s_dvalid,  // 深度有效
    input  wire logic [EXTW-1:0]        s_ext,     // 随顶点走的附加数据（本单元不解释）
    // 下游：每个四边形一条
    output logic                        m_valid,
    input  wire logic                   m_ready,
    output logic [TW-1:0]               m_tag,
    output logic [7:0]                  m_local,   // j * 2^ku + i
    output logic                        m_keep,
    output logic [4*XW-1:0]             m_x,       // 角点 k 的 x 在 [k*XW +: XW]，XW 位有符号 Q4
    output logic [4*XW-1:0]             m_y,
    output logic [4*32-1:0]             m_d,       // 角点 k 的深度在 [k*32 +: 32]，32 位有符号
    output logic [4*32-1:0]             m_u,       // u_q16，32 位有符号（0..65536）
    output logic [4*32-1:0]             m_v,
    output logic [4*EXTW-1:0]           m_ext,     // 角点 k 的附加数据在 [k*EXTW +: EXTW]
    output logic                        m_slast,   // 该子片的最后一个四边形
    output logic                        err_range  // 粘滞：keep 为真但角点坐标超出 XW 位有符号范围
);

    localparam int NROW = 17;              // 2^ku + 1 的最大值（ku = 4）

    // 一个顶点的全部输出属性（输入级截短之后的寄存器形式）
    typedef struct packed {
        logic [XW-1:0] x;                  // XW 位有符号 Q4
        logic [XW-1:0] y;                  // XW 位有符号 Q4
        logic [31:0]   d;                  // 32 位有符号（d_q 的低 32 位）
        logic [31:0]   u;                  // u_q16，32 位有符号
        logic [31:0]   v;                  // v_q16，32 位有符号
        logic          dvalid;             // 深度有效
        logic          ovf;                // 坐标截短（超出 XW 位有符号范围）
        logic [EXTW-1:0] ext;              // 附加数据（原样带到角点）
    } vtx_t;

    vtx_t row_q [NROW];                    // 上一行的顶点，按列号索引
    vtx_t prev_q;                          // 本行的前一个顶点

    // ---- 流水线 A / B 的寄存器 ----
    logic             va_q;                // A 级有一个真实顶点
    logic [TW-1:0]    a_tag;
    logic [12:0]      a_u_num;             // iu * 2^ku + ju
    logic [4:0]       a_u_sh;              // su + ku
    logic [12:0]      a_v_num;
    logic [4:0]       a_v_sh;
    logic [4:0]       a_row_i1;            // 读 row_q 的列号（钳到 16）
    logic [4:0]       a_row_i0;            // 角点 0 / 3 的列号
    logic [7:0]       a_local;             // j * 2^ku + i
    logic             a_quad;              // 本顶点组成一个四边形
    logic             a_slast;             // 该子片的最后一个四边形
    logic             a_head;              // 列号 i = 0（不写 row_q[i-1]）
    logic             a_tail;              // 列号 i = 2^ku（补写 row_q[2^ku]）
    logic [XW-1:0]    a_x, a_y;
    logic [31:0]      a_d;
    logic             a_dvalid;
    logic             a_ovf;
    logic [EXTW-1:0]  a_ext;

    // ---- 流水线 B 的寄存器 ----
    logic             vb_q;
    logic [TW-1:0]    b_tag;
    logic [31:0]      b_u_acc;
    logic [4:0]       b_u_sh;
    logic [31:0]      b_v_acc;
    logic [4:0]       b_v_sh;
    logic [4:0]       b_row_i1, b_row_i0;
    logic [7:0]       b_local;
    logic             b_quad, b_slast, b_head, b_tail;
    logic [XW-1:0]    b_x, b_y;
    logic [31:0]      b_d;
    logic             b_dvalid, b_ovf;
    logic [EXTW-1:0]  b_ext;

    // ---- C 级：u / v 的右移结果（一次桶形移位，直接进输出 / 行缓冲寄存器）----
    wire logic [31:0] c_u_val = b_u_acc >> b_u_sh;      // 向下取整
    wire logic [31:0] c_v_val = b_v_acc >> b_v_sh;

    wire logic [4:0] nu = 5'd1 << s_ku;    // 2..16
    wire logic [4:0] nv = 5'd1 << s_kv;    // 2..16

    // ---- A 级：输入的窄预计算（都在寄存器之前，路径很短）----
    wire logic [12:0] u_num_w = ({5'd0, s_iu} << s_ku) + {8'd0, s_ju};
    wire logic [4:0]  u_sh_w  = {1'b0, s_su} + {2'b0, s_ku};          // su + ku，1..12
    wire logic [12:0] v_num_w = ({5'd0, s_iv} << s_kv) + {8'd0, s_jv};
    wire logic [4:0]  v_sh_w  = {1'b0, s_sv} + {2'b0, s_kv};

    // 行缓冲的读列号：角点 1 在列号 i，角点 0 在 i-1（i = 0 时不用这两个角点，钳到 0 只为
    // 不读到 17 项以外）。输入约定 ju <= 2^ku，钳到 16 同理。
    wire logic [4:0] row_i1_w = (s_ju > 5'd16) ? 5'd16 : s_ju;
    wire logic [4:0] row_i0_w = (row_i1_w == 5'd0) ? 5'd0 : (row_i1_w - 5'd1);

    // local = j * 2^ku + i，j 与 i 是四边形在子片内的行、列（输入里是 jv-1、ju-1）
    wire logic [4:0] q_j  = s_jv - 5'd1;
    wire logic [7:0] local_w = ({3'd0, q_j} << s_ku) + {3'd0, row_i0_w};
    wire logic       quad_w  = (s_ju != 5'd0) && (s_jv != 5'd0);
    wire logic       slast_w = (s_ju == nu) && (s_jv == nv);

    wire logic signed [63:0] x_lim = 64'sd1 << (XW - 1);             // 2^(XW-1)
    wire logic x_ovf_w = (s_px_sub >= x_lim) || (s_px_sub < -x_lim);
    wire logic y_ovf_w = (s_py_sub >= x_lim) || (s_py_sub < -x_lim);

    // 输出寄存器被占时挡住上游；m_valid 只来自寄存器，不组合依赖 m_ready。
    assign s_ready = !m_valid || m_ready;

    // 整条流水线共用一个使能：下游停顿时 A / B / C 与行缓冲全部保持。
    wire logic en = s_ready;

    always_ff @(posedge clk) begin
        if (rst) begin
            va_q <= 1'b0;
            vb_q <= 1'b0;
        end else if (en) begin
            va_q <= s_valid;
            vb_q <= va_q;
            if (s_valid) begin
                a_tag    <= s_tag;
                a_u_num  <= u_num_w;
                a_u_sh   <= u_sh_w;
                a_v_num  <= v_num_w;
                a_v_sh   <= v_sh_w;
                a_row_i1 <= row_i1_w;
                a_row_i0 <= row_i0_w;
                a_local  <= local_w;
                a_quad   <= quad_w;
                a_slast  <= slast_w;
                a_head   <= (s_ju == 5'd0);
                a_tail   <= (s_ju == nu);
                a_x      <= s_px_sub[XW-1:0];
                a_y      <= s_py_sub[XW-1:0];
                a_d      <= s_d_q[31:0];
                a_dvalid <= s_dvalid;
                a_ovf    <= x_ovf_w || y_ovf_w;
                a_ext    <= s_ext;
            end
            if (va_q) begin
                b_u_acc <= ({19'd0, a_u_num} << 16) + (32'd1 << (a_u_sh - 5'd1));
                b_u_sh  <= a_u_sh;
                b_v_acc <= ({19'd0, a_v_num} << 16) + (32'd1 << (a_v_sh - 5'd1));
                b_v_sh  <= a_v_sh;
                b_tag    <= a_tag;
                b_row_i1 <= a_row_i1;
                b_row_i0 <= a_row_i0;
                b_local  <= a_local;
                b_quad   <= a_quad;
                b_slast  <= a_slast;
                b_head   <= a_head;
                b_tail   <= a_tail;
                b_x      <= a_x;
                b_y      <= a_y;
                b_d      <= a_d;
                b_dvalid <= a_dvalid;
                b_ovf    <= a_ovf;
                b_ext    <= a_ext;
            end
        end
    end

    // ---------------------------------------------------------------- C 级：行缓冲与输出

    wire vtx_t c2;
    assign c2.x      = b_x;
    assign c2.y      = b_y;
    assign c2.d      = b_d;
    assign c2.u      = c_u_val;
    assign c2.v      = c_v_val;
    assign c2.dvalid = b_dvalid;
    assign c2.ovf    = b_ovf;
    assign c2.ext    = b_ext;

    wire vtx_t c0 = row_q[b_row_i0];        // 顶点 (j-1, i-1)
    wire vtx_t c1 = row_q[b_row_i1];        // 顶点 (j-1, i)
    wire vtx_t c3 = prev_q;                 // 顶点 (j,   i-1)

    wire logic keep_w = c0.dvalid && c1.dvalid && c2.dvalid && c3.dvalid;
    wire logic ovf_w  = c0.ovf || c1.ovf || c2.ovf || c3.ovf;

    always_ff @(posedge clk) begin
        if (rst) begin
            m_valid   <= 1'b0;
            m_tag     <= '0;
            m_local   <= '0;
            m_keep    <= 1'b0;
            m_x       <= '0;
            m_y       <= '0;
            m_d       <= '0;
            m_u       <= '0;
            m_v       <= '0;
            m_ext     <= '0;
            m_slast   <= 1'b0;
            err_range <= 1'b0;
        end else if (en) begin
            if (vb_q) begin
                // 行缓冲：把本行的 (j,i-1) 覆盖到 row[i-1]，行尾再补上 row[2^ku]。
                prev_q <= c2;
                if (!b_head) begin
                    row_q[b_row_i0] <= prev_q;
                end
                if (b_tail) begin
                    row_q[b_row_i1] <= c2;
                end

                // 四边形输出（角点 2 是本拍的顶点）
                if (b_quad) begin
                    m_valid <= 1'b1;
                    m_tag   <= b_tag;
                    m_local <= b_local;
                    m_keep  <= keep_w;
                    m_slast <= b_slast;
                    if (keep_w) begin
                        m_x   <= {c3.x, c2.x, c1.x, c0.x};
                        m_y   <= {c3.y, c2.y, c1.y, c0.y};
                        m_d   <= {c3.d, c2.d, c1.d, c0.d};
                        m_u   <= {c3.u, c2.u, c1.u, c0.u};
                        m_v   <= {c3.v, c2.v, c1.v, c0.v};
                        m_ext <= {c3.ext, c2.ext, c1.ext, c0.ext};
                    end else begin
                        m_x   <= '0;
                        m_y   <= '0;
                        m_d   <= '0;
                        m_u   <= '0;
                        m_v   <= '0;
                        m_ext <= '0;
                    end
                    if (keep_w && ovf_w) begin
                        err_range <= 1'b1;
                    end
                end else begin
                    m_valid <= 1'b0;
                end
            end else begin
                m_valid <= 1'b0;
            end
        end
    end

endmodule
`default_nettype wire
