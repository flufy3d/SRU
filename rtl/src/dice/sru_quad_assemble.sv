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
// 吞吐：下游一直 ready 时每拍一个顶点、每个四边形一拍（行缓冲读写同拍：读旧值、写新值）。
// 反压由 s_ready 挡住上游（输出寄存器被占）。握手、复位按 rtl/README.md：valid 拉高后
// 保持到握手、期间数据不变，valid 不组合依赖 ready，同步高有效复位，没有上电初值。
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
    input  wire logic [EXTW-1:0]         s_ext,     // 随顶点走的附加数据（本单元不解释）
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

    wire logic [4:0] nu = 5'd1 << s_ku;    // 2..16
    wire logic [4:0] nv = 5'd1 << s_kv;    // 2..16

    // ---- 顶点坐标的 Q16 换算（整数，无乘法器）----
    // u_num = iu * 2^ku + i（13 位够：255*16+16 = 4096）；
    // acc   = u_num * 65536 + 2^(su+ku-1)（< 2^29，32 位无符号够）。
    wire logic [12:0] u_num = ({5'd0, s_iu} << s_ku) + {8'd0, s_ju};
    wire logic [4:0]  u_sh  = {1'b0, s_su} + {2'b0, s_ku};          // su + ku，1..12
    wire logic [31:0] u_acc = ({19'd0, u_num} << 16) + (32'd1 << (u_sh - 5'd1));
    wire logic [31:0] u_val = u_acc >> u_sh;                        // 向下取整

    wire logic [12:0] v_num = ({5'd0, s_iv} << s_kv) + {8'd0, s_jv};
    wire logic [4:0]  v_sh  = {1'b0, s_sv} + {2'b0, s_kv};
    wire logic [31:0] v_acc = ({19'd0, v_num} << 16) + (32'd1 << (v_sh - 5'd1));
    wire logic [31:0] v_val = v_acc >> v_sh;

    // ---- 输入的顶点记录（坐标按低 XW 位截短，超范围置 ovf）----
    wire logic signed [63:0] x_lim = 64'sd1 << (XW - 1);             // 2^(XW-1)
    wire logic x_ovf = (s_px_sub >= x_lim) || (s_px_sub < -x_lim);
    wire logic y_ovf = (s_py_sub >= x_lim) || (s_py_sub < -x_lim);

    wire vtx_t s_vtx;
    assign s_vtx.x      = s_px_sub[XW-1:0];
    assign s_vtx.y      = s_py_sub[XW-1:0];
    assign s_vtx.d      = s_d_q[31:0];
    assign s_vtx.u      = u_val;
    assign s_vtx.v      = v_val;
    assign s_vtx.dvalid = s_dvalid;
    assign s_vtx.ovf    = x_ovf || y_ovf;
    assign s_vtx.ext    = s_ext;

    // 行缓冲的读列号：角点 1 在列号 i，角点 0 在 i-1（i = 0 时不用这两个角点，钳到 0 只为
    // 不读到 17 项以外）。输入约定 ju <= 2^ku，钳到 16 同理。
    wire logic [4:0] row_i1 = (s_ju > 5'd16) ? 5'd16 : s_ju;
    wire logic [4:0] row_i0 = (row_i1 == 5'd0) ? 5'd0 : (row_i1 - 5'd1);

    wire vtx_t c0 = row_q[row_i0];          // 顶点 (j-1, i-1)
    wire vtx_t c1 = row_q[row_i1];          // 顶点 (j-1, i)
    wire vtx_t c3 = prev_q;                 // 顶点 (j,   i-1)
    wire vtx_t c2 = s_vtx;                  // 顶点 (j,   i)

    wire logic quad_w = (s_ju != 5'd0) && (s_jv != 5'd0);   // 本拍是否组成一个四边形
    wire logic keep_w = c0.dvalid && c1.dvalid && c2.dvalid && c3.dvalid;
    wire logic ovf_w  = c0.ovf || c1.ovf || c2.ovf || c3.ovf;

    // local = j * 2^ku + i，j 与 i 是四边形在子片内的行、列（输入里是 jv-1、ju-1）
    wire logic [4:0] q_j  = s_jv - 5'd1;
    wire logic [4:0] q_i  = row_i0;
    wire logic [7:0] local_w = ({3'd0, q_j} << s_ku) + {3'd0, q_i};

    // 输出寄存器被占时挡住上游；m_valid 只来自寄存器，不组合依赖 m_ready。
    assign s_ready = !m_valid || m_ready;

    // s_xfer 成立时 m_valid && !m_ready 不可能同时成立（s_ready 会挡住），所以输出寄存器
    // 在这一拍必定是空的，可以直接写入。
    wire logic s_xfer = s_valid && s_ready;

    always_ff @(posedge clk) begin
        if (rst) begin
            m_valid  <= 1'b0;
            m_tag    <= '0;
            m_local  <= '0;
            m_keep   <= 1'b0;
            m_x      <= '0;
            m_y      <= '0;
            m_d      <= '0;
            m_u      <= '0;
            m_v      <= '0;
            m_ext    <= '0;
            m_slast  <= 1'b0;
            err_range <= 1'b0;
        end else begin
            // 已经被取走的四边形不再重复输出（s_xfer 与本句同拍时由下面的赋值覆盖）。
            if (m_valid && m_ready) begin
                m_valid <= 1'b0;
            end
            if (s_xfer) begin
                // 行缓冲：把本行的 (j,i-1) 覆盖到 row[i-1]，行尾再补上 row[2^ku]。
                prev_q <= s_vtx;
                if (s_ju != 5'd0) begin
                    row_q[row_i0] <= prev_q;
                end
                if (s_ju == nu) begin
                    row_q[row_i1] <= s_vtx;
                end

                // 四边形输出（角点 2 是本拍的顶点）
                if (quad_w) begin
                    m_valid <= 1'b1;
                    m_tag   <= s_tag;
                    m_local <= local_w;
                    m_keep  <= keep_w;
                    m_slast <= (s_ju == nu) && (s_jv == nv);
                    if (keep_w) begin
                        m_x <= {c3.x, c2.x, c1.x, c0.x};
                        m_y <= {c3.y, c2.y, c1.y, c0.y};
                        m_d <= {c3.d, c2.d, c1.d, c0.d};
                        m_u <= {c3.u, c2.u, c1.u, c0.u};
                        m_v <= {c3.v, c2.v, c1.v, c0.v};
                        m_ext <= {c3.ext, c2.ext, c1.ext, c0.ext};
                    end else begin
                        m_x <= '0;
                        m_y <= '0;
                        m_d <= '0;
                        m_u <= '0;
                        m_v <= '0;
                        m_ext <= '0;
                    end
                    if (keep_w && ovf_w) begin
                        err_range <= 1'b1;
                    end
                end else begin
                    m_valid <= 1'b0;
                end
            end
        end
    end

endmodule
`default_nettype wire
