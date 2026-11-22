`default_nettype none
// 缝合配对单元：一对接口片 -> 扇形三角形 + 末端角落三角形。
//
// 算法逐式照 `sru/core/stitch_stream.py::_pair_stats(pa, pb, vx, vy)`（那个函数就是本
// 单元的金模型）。`a`、`b` 的含义与 `_pair_stats` 的两个参数相同：
//
//     D    = max(Ea, Eb)                                    公共分辨率
//     step = 1 << (D - E)                                   每片自己的步长
//     n0   = flip ? (1 << D) - (num0 + n) * step : num0 * step
//            方向位折进 n0（规范方向上的起点，0..2^D）
//     lo_n = max(n0a, n0b)，hi_n = min(n0a + na*stepa, n0b + nb*stepb)
//     lo_n >= hi_n  -> 两片不重叠，没有三角形
//     细侧 = E 大的一侧；E 相等时 a 算细侧（边目录 a 先到、线目录 a 的 hi 为真），即 s_a_first 为 1 时是 a
//     粗侧 = 另一侧。粗侧参数 q 从 q0 到 q1-1：
//         q0 = ceil((lo_n - n0c) / nsc)，q1 = ceil((hi_n - n0c) / nsc)
//     粗侧每一段 q：
//         Nq = n0c + q*nsc，Nq1 = Nq + nsc
//         j0 = ceil((Nq - n0f) / nsf)，j1 = ceil((Nq1 - n0f) / nsf)，jlast = min(j1, nf)
//         rail_len = jlast - j0 + 1，>= 2 才出扇形：
//             扇形三角形 (P_q, F_k, F_{k+1})，k = j0 .. jlast-1，local = k - j0
//         段末角落三角形 (P_q, F_jlast, C_{q+1})，local = rail_len - 1
//     叉积为 0 的三角形不输出（退化）。
//
// 朝向交换：扇形三角形的叉积 s_tri = (F_k - P) x (F_{k+1} - P)；细侧内向点的叉积
// s_fine = (F_{k+1} - F_k) x (F_k + inward - F_k)。两者符号不同时把 a / b 交换，
// 让输出三角形的朝向与细侧内部一致。角落三角形不做交换（金模型也不做）。
// 叉积用 21 位有符号坐标差、21x21 乘积、43 位差，只看符号与是否为 0。
// 所有除法都是「非负整数除以 2 的幂」，用移位做（ceil(a/2^s) = (a + 2^s - 1) >> s）。
//
// 顶点存储器排法（后续边缓冲照这个存）：一片占连续 n+1 项，地址 base + t 是它的第 t 个
// 顶点（t 是规范方向上的序号，方向位已经折进参数序列），每项 80 位：
// {iy, ix, y, x}，各 20 位有符号。x, y 是 V[t] 的 Q4 屏幕坐标，ix, iy 是 V[t] + inward
// 的 Q4 坐标。所以本单元的所有地址都是 base + t，不需要 Vstep。
//
// 输出顺序：粗侧段号升序，段内 k 升序，该段的角落三角形紧跟其后。注意
// `_pair_stats` 返回的四个数组是「全部扇形在前、全部角落在后」（numpy concatenate 的
// 顺序），集合相同、顺序不同；用例导出期望时按 (apex, local) 合并成这里的顺序。
// 每对最后一条记录是结束标记：m_tri = 0、m_last = 1，其余字段全 0。
//
// 位宽（本地 Python 统计 7 个 800x600 场景的全部配对，2026-11-20，见用例
// `stitch_pair_scenes` / `stitch_pair_random`；7 场景 = 茶壶 / 圆环 / 近景茶壶 /
// 圆环内部 + 正式资产 胸像 / 脸 / 全身，共 61319 对、17651 个三角形）：
//   NW   = 6  段数 n。实测 2..16，理论上限 2^K_CAP = 16，留 4 倍余量。
//   NUMW = 13 num0。实测 0..112（7 位），理论上限 (2^8-1)<<4 = 4080（12 位），留一倍余量。
//   EW   = 14 公共分辨率上的顶点号。D <= su+ku <= 12（SPLIT_MAX_DEPTH + K_CAP），
//              n0 / hi_n <= 2^12 = 4096，段循环里的 Nq1 <= 2^13，留一倍余量。
//   坐标 20 位有符号（Q4），坐标差 21 位，乘积 42 位，叉积 43 位。
//
// 实测分布（同上 61319 对）：E 在 1..7（理论到 12），|Ea-Eb| 0..5，q1-q0 1..16，
// rail_len 最大 17，一对的三角形数最多 31；93% 的配对没有三角形，平均 0.29 个。
//
// 流水线（每级寄存器的数据路径最多一层 14 位加 / 减 / 比较或一次桶形移位）：
//   C1A / C1B / C1C  公共分辨率 D、每片的 step / n0 / hi：D 与移位量、各量的移位、
//                    最后 n0 与 hi（flip 时 hi = 2^D - strt，见下面的推导）各占一级。
//   C2A / C2B / C2C / C2D / C2E  细侧 / 粗侧参数互换、lo / hi、q0 / q1 的减法与移位、
//                    段循环的第一个 Nq。q0 / q1 的比较单独一级。
//   SEG / SEG2 / SEG3      每一段：Nq 是累加器（每段 +nsc，不再每段移位），
//                    j0 / j1 的减法、两个移位、jlast / rail 与地址各占一级。
//                    这样 shc / shf 这些寄存器不再穿过「移位 + 加减 + 比较」的长链。
//   顶点存储器读口：每个地址在 vm_re 那拍给出，vm_rdata 在 2 拍后有效（与 sru_zbuf 的读
//   延迟一致），所以一次读占 3 拍（发出、等 1 拍、取数）。
//
// 拍数：每个扇形三角形 5 拍（读、等、取数、乘、判决），角落三角形 5 拍；每段固定
// 3（SEG..SEG3 的非空段）+ 6（apex 与 F_j0 两次读）拍。每对的固定开销 10 拍
// （握手、C1A..C1C、C2A..C2E）；有段循环时每对再多 1 拍。没有 II = 1 的要求，一个三角形一条。
//
// 乘法器：4 个 21x21 有符号（扇形的 4 个乘积与角落的 2 个乘积共用，操作数按状态选）。
// 没有除法器（除以 2 的幂一律移位）。
// 同步高有效复位；没有上电初值；valid 拉高后保持到握手、数据不变；valid 不组合依赖
// ready。本单元只接受「两个接口片」这种固定输入，输出固定拓扑的扇形三角形。

module sru_stitch_pair #(
    parameter int AW = 13,        // 顶点存储器地址位宽
    parameter int TW = 32,        // tag 位宽
    localparam int NW   = 6,      // 段数 n
    localparam int NUMW = 13,     // num0
    localparam int EW   = 14      // 公共分辨率上的顶点号
) (
    input  wire logic              clk,
    input  wire logic              rst,
    // 一对接口片（a、b 的含义同 _pair_stats(pa, pb, ...)）
    input  wire logic              s_valid,
    output logic                   s_ready,
    input  wire logic [TW-1:0]     s_tag,
    input  wire logic [AW-1:0]     s_a_base,  s_b_base,
    input  wire logic [NW-1:0]     s_a_n,     s_b_n,      // 段数
    input  wire logic [NUMW-1:0]   s_a_num0,  s_b_num0,
    input  wire logic [EW-1:0]     s_a_e,     s_b_e,      // 幂次 E
    input  wire logic              s_a_flip,  s_b_flip,
    input  wire logic              s_a_first,             // E 相等时 a 算细侧（边目录：a 先到；线目录：a 的 hi 为真）
    // 顶点存储器读口：vm_re 那拍给地址，数据在 2 拍后出现在 vm_rdata
    output logic                   vm_re,
    output logic [AW-1:0]          vm_addr,
    input  wire logic [79:0]       vm_rdata,              // {iy, ix, y, x}，各 20 位有符号
    // 三角形流：每个不退化的三角形一条；每对的最后再出一条 m_last = 1 的结束记录
    output logic                   m_valid,
    input  wire logic              m_ready,
    output logic [TW-1:0]          m_tag,
    output logic                   m_tri,                 // 1 = 这是一个三角形；0 = 只是结束标记
    output logic                   m_last,
    output logic [AW-1:0]          m_apex,  m_a,  m_b,    // 三个顶点在存储器里的地址
    output logic [NW-1:0]          m_local,               // 同 _pair_stats 返回的 local
    output logic                   m_corner,              // 末端角落三角形
    output logic                   m_fine_is_a            // 细侧是 a
);

    // ---------------------------------------------------------------- 位宽
    localparam int CW = 20;             // Q4 屏幕坐标（有符号）
    localparam int DW = CW + 1;         // 21：坐标差
    localparam int PW = 2 * DW;         // 42：21x21 有符号乘积
    localparam int SW = PW + 1;         // 43：叉积（两个乘积的差）

    localparam logic [5:0]
        ST_IDLE    = 6'd0,
        ST_C1A     = 6'd1,
        ST_C1B     = 6'd2,
        ST_C1C     = 6'd3,
        ST_C2A     = 6'd4,
        ST_C2B     = 6'd5,
        ST_C2C     = 6'd6,
        ST_C2D     = 6'd7,
        ST_C2E     = 6'd28,
        ST_SEG     = 6'd8,
        ST_SEG2    = 6'd9,
        ST_SEG3    = 6'd10,
        ST_APEX_RD = 6'd11,
        ST_APEX_W1 = 6'd12,
        ST_APEX_W2 = 6'd13,
        ST_F0_RD   = 6'd14,
        ST_F0_W1   = 6'd15,
        ST_F0_W2   = 6'd16,
        ST_FAN_RD  = 6'd17,
        ST_FAN_W1  = 6'd18,
        ST_FAN_W2  = 6'd19,
        ST_FAN_MUL = 6'd20,
        ST_FAN_DEC = 6'd21,
        ST_C_RD    = 6'd22,
        ST_C_W1    = 6'd23,
        ST_C_W2    = 6'd24,
        ST_C_MUL   = 6'd25,
        ST_C_DEC   = 6'd26,
        ST_TERM    = 6'd27;

    logic [5:0] state;

    // ---------------------------------------------------------------- 输入描述符
    logic [TW-1:0]   tag_r;
    logic [AW-1:0]   a_base_r, b_base_r;
    logic [NW-1:0]   a_n_r, b_n_r;
    logic [NUMW-1:0] a_num0_r, b_num0_r;
    logic [EW-1:0]   a_e_r, b_e_r;
    logic            a_flip_r, b_flip_r, a_first_r;

    // ---------------------------------------------------------------- C1
    logic [EW-1:0] d_r;
    logic          fine_is_a_r;         // 细侧是 a
    logic [EW-1:0] sha_r, shb_r;
    logic [EW-1:0] suma_r, sumb_r;
    logic [EW-1:0] step_a_r, step_b_r;
    logic [EW-1:0] strt_a_r, strt_b_r;
    logic [EW-1:0] span_a_r, span_b_r;
    logic [EW-1:0] nstep_a_r, nstep_b_r;
    logic [EW-1:0] two_d_r;
    logic [EW-1:0] n0a_r, n0b_r, hi_a_r, hi_b_r;

    // ---------------------------------------------------------------- C2
    logic [EW-1:0] lo_r, hi_r;
    logic [EW-1:0] n0c_r, nsc_r, n0f_r, nsf_r, nf_r;
    logic [AW-1:0] base_c_r, base_f_r;
    logic [EW-1:0] adj_c_r, adj_f_r, adj2_f_r;
    logic [EW-1:0] ec_sel_r, ef_sel_r;  // 粗侧 / 细侧的 E（算 shc / shf 用）
    logic [EW-1:0] shc_r, shf_r;
    logic [EW-1:0] t0_r, t1_r;
    logic [EW-1:0] q0_r, q1_r;
    logic          work_r;
    logic [EW-1:0] nq_r;                // 段循环的 Nq 累加器
    logic [EW-1:0] q_r;

    // ---------------------------------------------------------------- 段
    logic [EW-1:0] f0s_r, f1s_r;        // Nq - adj_f / Nq - adj2_f
    logic [EW-1:0] j0_r, j1_r;
    logic [AW-1:0] c_addr_r;            // 粗侧第 q 个顶点的地址（apex）
    logic [AW-1:0] f_addr_r;            // 细侧第 j0 个顶点的地址
    logic [EW-1:0] jlast_r;
    logic [NW-1:0] cnt_r, k_r;          // 本段扇形数 rail_len-1、当前扇形号

    // ---------------------------------------------------------------- 锁存的顶点
    logic signed [DW-1:0] ax_r, ay_r;                        // P_q（只取 x, y）
    logic signed [DW-1:0] ia_x, ia_y, ia_ix, ia_iy;          // F_k
    logic signed [DW-1:0] ib_x, ib_y, ib_ix, ib_iy;          // F_{k+1}
    logic signed [DW-1:0] cx_r, cy_r;                        // C_{q+1}（只取 x, y）

    // ---------------------------------------------------------------- 乘积
    logic signed [PW-1:0] p1_r, p2_r, p3_r, p4_r;     // 21x21 有符号乘积

    assign s_ready = !rst && (state == ST_IDLE);

    // ---------------------------------------------------------------- C1A：公共分辨率
    wire logic [EW-1:0] d_w     = (a_e_r > b_e_r) ? a_e_r : b_e_r;
    wire logic          fine_w  = (a_e_r > b_e_r) ||
                                  ((a_e_r == b_e_r) && a_first_r);
    wire logic [EW-1:0] na_w    = {{(EW-NW){1'b0}}, a_n_r};
    wire logic [EW-1:0] nb_w    = {{(EW-NW){1'b0}}, b_n_r};
    wire logic [EW-1:0] num0a_w = {{(EW-NUMW){1'b0}}, a_num0_r};
    wire logic [EW-1:0] num0b_w = {{(EW-NUMW){1'b0}}, b_num0_r};

    // ---------------------------------------------------------------- C1B / C1C：移位与 n0
    wire logic [EW-1:0] two_d_w    = {{(EW-1){1'b0}}, 1'b1} << d_r;
    wire logic [EW-1:0] step_a_w   = {{(EW-1){1'b0}}, 1'b1} << sha_r;
    wire logic [EW-1:0] step_b_w   = {{(EW-1){1'b0}}, 1'b1} << shb_r;
    wire logic [EW-1:0] strt_a_w   = num0a_w << sha_r;
    wire logic [EW-1:0] strt_b_w   = num0b_w << shb_r;
    wire logic [EW-1:0] span_a_w   = suma_r << sha_r;
    wire logic [EW-1:0] span_b_w   = sumb_r << shb_r;
    wire logic [EW-1:0] nstep_a_w  = na_w << sha_r;
    wire logic [EW-1:0] nstep_b_w  = nb_w << shb_r;

    // flip 时 hi = n0 + n*step = 2^D - span + nstep = 2^D - strt（span = strt + nstep），
    // 所以 n0 与 hi 各只需要一次减 / 加，不用两级。
    wire logic [EW-1:0] n0a_w  = a_flip_r ? (two_d_r - span_a_r) : strt_a_r;
    wire logic [EW-1:0] n0b_w  = b_flip_r ? (two_d_r - span_b_r) : strt_b_r;
    wire logic [EW-1:0] hi_a_w = a_flip_r ? (two_d_r - strt_a_r)
                                          : (strt_a_r + nstep_a_r);
    wire logic [EW-1:0] hi_b_w = b_flip_r ? (two_d_r - strt_b_r)
                                          : (strt_b_r + nstep_b_r);

    // ---------------------------------------------------------------- C2A / C2B：两侧互换
    wire logic [EW-1:0] n0c_w    = fine_is_a_r ? n0b_r : n0a_r;
    wire logic [EW-1:0] n0f_w    = fine_is_a_r ? n0a_r : n0b_r;
    wire logic [EW-1:0] nsc_w    = fine_is_a_r ? step_b_r : step_a_r;
    wire logic [EW-1:0] nsf_w    = fine_is_a_r ? step_a_r : step_b_r;
    wire logic [EW-1:0] nf_w     = fine_is_a_r ? {{(EW-NW){1'b0}}, a_n_r}
                                               : {{(EW-NW){1'b0}}, b_n_r};
    wire logic [AW-1:0] bc_w     = fine_is_a_r ? b_base_r : a_base_r;
    wire logic [AW-1:0] bf_w     = fine_is_a_r ? a_base_r : b_base_r;
    wire logic [EW-1:0] ec_sel_w = fine_is_a_r ? b_e_r : a_e_r;
    wire logic [EW-1:0] ef_sel_w = fine_is_a_r ? a_e_r : b_e_r;
    wire logic [EW-1:0] lo_w     = (n0a_r > n0b_r) ? n0a_r : n0b_r;
    wire logic [EW-1:0] hi_w     = (hi_a_r < hi_b_r) ? hi_a_r : hi_b_r;
    wire logic [EW-1:0] adj_c_w  = n0c_w - nsc_w + 1'b1;
    wire logic [EW-1:0] adj_f_w  = n0f_w - nsf_w + 1'b1;
    wire logic [EW-1:0] shc_w    = d_r - ec_sel_w;
    wire logic [EW-1:0] shf_w    = d_r - ef_sel_w;
    wire logic [EW-1:0] t0_w     = lo_r - adj_c_r;
    wire logic [EW-1:0] t1_w     = hi_r - adj_c_r;
    wire logic [EW-1:0] q0_w     = t0_r >> shc_r;
    wire logic [EW-1:0] q1_w     = t1_r >> shc_r;
    wire logic          work_w   = (lo_r < hi_r) && (q1_w > q0_w);

    // ---------------------------------------------------------------- 段循环组合
    wire logic [EW-1:0] f0s_w     = nq_r - adj_f_r;
    wire logic [EW-1:0] f1s_w     = nq_r - adj2_f_r;
    wire logic [EW-1:0] j0_w      = f0s_r >> shf_r;
    wire logic [EW-1:0] j1_w      = f1s_r >> shf_r;
    wire logic [EW-1:0] jl_w      = (j1_r < nf_r) ? j1_r : nf_r;
    wire logic [EW-1:0] delta_w   = jl_w - j0_r;         // rail_len - 1

    // ---------------------------------------------------------------- 判决
    // 叉积 = 两个 42 位乘积的差，符号扩展到 43 位再减（43 位装得下）。
    wire logic signed [SW-1:0] p1_e      = {{(SW-PW){p1_r[PW-1]}}, p1_r};
    wire logic signed [SW-1:0] p2_e      = {{(SW-PW){p2_r[PW-1]}}, p2_r};
    wire logic signed [SW-1:0] p3_e      = {{(SW-PW){p3_r[PW-1]}}, p3_r};
    wire logic signed [SW-1:0] p4_e      = {{(SW-PW){p4_r[PW-1]}}, p4_r};
    wire logic signed [SW-1:0] s_tri_w   = p1_e - p2_e;     // (F_k-P)x(F_{k+1}-P)
    wire logic signed [SW-1:0] s_fine_w  = p3_e - p4_e;     // 细侧内向点
    wire logic                 deg_f_w   = (s_tri_w == '0);
    wire logic                 deg_c_w   = (s_tri_w == '0); // 角落复用 p1 / p2
    wire logic                 swap_w    = (s_tri_w > 0) != (s_fine_w > 0);
    wire logic                 emit_f_w  = (state == ST_FAN_DEC) && !deg_f_w;
    wire logic                 emit_c_w  = (state == ST_C_DEC) && !deg_c_w;
    wire logic                 work_seg  = (delta_w != '0);   // rail_len >= 2

    // 地址：粗侧 base_c + q；细侧 base_f + j0 + k / +1；角落 C 是 base_c + q + 1。
    wire logic [AW-1:0] k_aw       = {{(AW-NW){1'b0}}, k_r};
    wire logic [AW-1:0] jlast_aw   = AW'(jlast_r);
    wire logic [AW-1:0] ia_addr_w  = f_addr_r + k_aw;
    wire logic [AW-1:0] ib_addr_w  = f_addr_r + k_aw + AW'(1);

    // ---------------------------------------------------------------- 输出
    always_comb begin
        m_valid     = emit_f_w || emit_c_w || (state == ST_TERM);
        m_tag       = tag_r;
        m_tri       = emit_f_w || emit_c_w;
        m_last      = (state == ST_TERM);
        m_corner    = emit_c_w;
        m_apex      = (state == ST_TERM) ? '0 : c_addr_r;
        m_a         = (state == ST_TERM) ? '0 :
                      emit_c_w ? (base_f_r + jlast_aw) :      // F_last（细侧第 jlast 个）
                      (swap_w ? ib_addr_w : ia_addr_w);
        m_b         = (state == ST_TERM) ? '0 :
                      emit_c_w ? (c_addr_r + AW'(1)) :
                      (swap_w ? ia_addr_w : ib_addr_w);
        m_local     = (state == ST_TERM) ? '0 : (emit_c_w ? cnt_r : k_r);
        m_fine_is_a = (emit_f_w || emit_c_w) ? fine_is_a_r : 1'b0;
    end

    // ---------------------------------------------------------------- 存储器读口
    always_comb begin
        vm_re   = 1'b0;
        vm_addr = '0;
        case (state)
            ST_APEX_RD: begin vm_re = 1'b1; vm_addr = c_addr_r; end
            ST_F0_RD:   begin vm_re = 1'b1; vm_addr = f_addr_r; end
            ST_FAN_RD:  begin vm_re = 1'b1; vm_addr = ib_addr_w; end
            ST_C_RD:    begin vm_re = 1'b1; vm_addr = c_addr_r + AW'(1); end
            default: ;
        endcase
    end

    // ---------------------------------------------------------------- 顶点取数
    // 80 位读数据按 {iy, ix, y, x} 切，各 20 位有符号，符号扩展到 21 位。
    wire logic signed [DW-1:0] rx_w = {{(DW-CW){vm_rdata[CW-1]}},       vm_rdata[CW-1:0]};
    wire logic signed [DW-1:0] ry_w = {{(DW-CW){vm_rdata[2*CW-1]}},     vm_rdata[2*CW-1:CW]};
    wire logic signed [DW-1:0] rix_w = {{(DW-CW){vm_rdata[3*CW-1]}},    vm_rdata[3*CW-1:2*CW]};
    wire logic signed [DW-1:0] riy_w = {{(DW-CW){vm_rdata[4*CW-1]}},    vm_rdata[4*CW-1:3*CW]};

    // ---------------------------------------------------------------- 乘法器
    // 4 个 21x21 有符号乘法器，扇形的 ST_FAN_MUL 与角落的 ST_C_MUL 共用：
    //   扇形：p1 = (F_k-P)x 分量、p2、p3 / p4 是细侧内向点那两个；
    //   角落：(F_last-P) 与 (C_{q+1}-P) 的两项，只用 p1 / p2。
    // 操作数按状态选，乘积各占一级寄存器（DEC 状态用）。
    logic signed [DW-1:0] mul_a1, mul_b1, mul_a2, mul_b2;
    logic signed [DW-1:0] mul_a3, mul_b3, mul_a4, mul_b4;
    logic                 mul_en;

    always_comb begin
        if (state == ST_C_MUL) begin
            mul_a1 = ib_x - ax_r;   mul_b1 = cy_r - ay_r;
            mul_a2 = ib_y - ay_r;   mul_b2 = cx_r - ax_r;
            mul_a3 = '0;            mul_b3 = '0;
            mul_a4 = '0;            mul_b4 = '0;
        end else begin
            mul_a1 = ia_x - ax_r;   mul_b1 = ib_y - ay_r;
            mul_a2 = ia_y - ay_r;   mul_b2 = ib_x - ax_r;
            mul_a3 = ib_x - ia_x;   mul_b3 = ia_iy - ia_y;
            mul_a4 = ib_y - ia_y;   mul_b4 = ia_ix - ia_x;
        end
        mul_en = (state == ST_FAN_MUL) || (state == ST_C_MUL);
    end

    always_ff @(posedge clk) begin
        if (mul_en) begin
            p1_r <= mul_a1 * mul_b1;
            p2_r <= mul_a2 * mul_b2;
            p3_r <= mul_a3 * mul_b3;
            p4_r <= mul_a4 * mul_b4;
        end
    end

    // ---------------------------------------------------------------- 状态机
    always_ff @(posedge clk) begin
        if (rst) begin
            state       <= ST_IDLE;
            fine_is_a_r <= 1'b0;
            q_r         <= '0;
            k_r         <= '0;
            cnt_r       <= '0;
            nq_r        <= '0;
            t0_r        <= '0;
            t1_r        <= '0;
            q0_r        <= '0;
            q1_r        <= '0;
            work_r      <= 1'b0;
        end else begin
            case (state)
                ST_IDLE: begin
                    if (s_valid) begin
                        tag_r     <= s_tag;
                        a_base_r  <= s_a_base;
                        b_base_r  <= s_b_base;
                        a_n_r     <= s_a_n;
                        b_n_r     <= s_b_n;
                        a_num0_r  <= s_a_num0;
                        b_num0_r  <= s_b_num0;
                        a_e_r     <= s_a_e;
                        b_e_r     <= s_b_e;
                        a_flip_r  <= s_a_flip;
                        b_flip_r  <= s_b_flip;
                        a_first_r <= s_a_first;
                        state     <= ST_C1A;
                    end
                end

                ST_C1A: begin
                    d_r         <= d_w;
                    fine_is_a_r <= fine_w;
                    sha_r       <= d_w - a_e_r;
                    shb_r       <= d_w - b_e_r;
                    suma_r      <= num0a_w + na_w;
                    sumb_r      <= num0b_w + nb_w;
                    state       <= ST_C1B;
                end

                ST_C1B: begin
                    step_a_r  <= step_a_w;
                    step_b_r  <= step_b_w;
                    strt_a_r  <= strt_a_w;
                    strt_b_r  <= strt_b_w;
                    span_a_r  <= span_a_w;
                    span_b_r  <= span_b_w;
                    nstep_a_r <= nstep_a_w;
                    nstep_b_r <= nstep_b_w;
                    two_d_r   <= two_d_w;
                    state     <= ST_C1C;
                end

                ST_C1C: begin
                    n0a_r  <= n0a_w;
                    n0b_r  <= n0b_w;
                    hi_a_r <= hi_a_w;
                    hi_b_r <= hi_b_w;
                    state  <= ST_C2A;
                end

                ST_C2A: begin
                    lo_r     <= lo_w;
                    hi_r     <= hi_w;
                    adj_c_r  <= adj_c_w;
                    adj_f_r  <= adj_f_w;
                    state    <= ST_C2B;
                end

                ST_C2B: begin
                    adj2_f_r <= adj_f_r - nsc_w;
                    n0c_r    <= n0c_w;
                    n0f_r    <= n0f_w;
                    nsc_r    <= nsc_w;
                    nsf_r    <= nsf_w;
                    nf_r     <= nf_w;
                    base_c_r <= bc_w;
                    base_f_r <= bf_w;
                    ec_sel_r <= ec_sel_w;
                    ef_sel_r <= ef_sel_w;
                    shc_r    <= shc_w;
                    shf_r    <= shf_w;
                    state    <= ST_C2C;
                end

                ST_C2C: begin
                    t0_r   <= t0_w;
                    t1_r   <= t1_w;
                    state  <= ST_C2D;
                end

                ST_C2D: begin
                    q0_r   <= q0_w;
                    q1_r   <= q1_w;
                    work_r <= work_w;
                    state  <= ST_C2E;
                end

                ST_C2E: begin
                    q_r   <= q0_r;
                    nq_r  <= n0c_r + (q0_r << shc_r);
                    state <= work_r ? ST_SEG : ST_TERM;
                end

                ST_SEG: begin
                    if (q_r >= q1_r) begin
                        state <= ST_TERM;
                    end else begin
                        f0s_r <= f0s_w;
                        f1s_r <= f1s_w;
                        state <= ST_SEG2;
                    end
                end

                ST_SEG2: begin
                    j0_r  <= j0_w;
                    j1_r  <= j1_w;
                    state <= ST_SEG3;
                end

                ST_SEG3: begin
                    // 段的第一个 Nq 已经由 nq_r 给出；每段结束把它推进 nsc
                    nq_r <= nq_r + nsc_r;
                    if (!work_seg) begin
                        q_r   <= q_r + 1'b1;      // 这一段没有扇形，不读存储器
                        state <= ST_SEG;
                    end else begin
                        c_addr_r <= base_c_r + AW'(q_r);
                        f_addr_r <= base_f_r + AW'(j0_r);
                        jlast_r  <= jl_w;
                        cnt_r    <= delta_w[NW-1:0];
                        k_r      <= '0;
                        state    <= ST_APEX_RD;
                    end
                end

                ST_APEX_RD: state <= ST_APEX_W1;
                ST_APEX_W1: state <= ST_APEX_W2;
                ST_APEX_W2: begin
                    ax_r  <= rx_w;
                    ay_r  <= ry_w;
                    state <= ST_F0_RD;
                end

                ST_F0_RD: state <= ST_F0_W1;
                ST_F0_W1: state <= ST_F0_W2;
                ST_F0_W2: begin
                    ia_x  <= rx_w;
                    ia_y  <= ry_w;
                    ia_ix <= rix_w;
                    ia_iy <= riy_w;
                    state <= ST_FAN_RD;
                end

                ST_FAN_RD: state <= ST_FAN_W1;
                ST_FAN_W1: state <= ST_FAN_W2;
                ST_FAN_W2: begin
                    ib_x  <= rx_w;
                    ib_y  <= ry_w;
                    ib_ix <= rix_w;
                    ib_iy <= riy_w;
                    state <= ST_FAN_MUL;
                end

                ST_FAN_MUL: begin
                    state <= ST_FAN_DEC;
                end

                ST_FAN_DEC: begin
                    // 退化三角形不置 m_valid，本拍直接前进
                    if (!emit_f_w || m_ready) begin
                        ia_x <= ib_x;
                        ia_y <= ib_y;
                        ia_ix <= ib_ix;
                        ia_iy <= ib_iy;
                        if (int'(k_r) + 1 < int'(cnt_r)) begin
                            k_r   <= k_r + 1'b1;
                            state <= ST_FAN_RD;
                        end else begin
                            state <= ST_C_RD;
                        end
                    end
                end

                ST_C_RD: state <= ST_C_W1;
                ST_C_W1: state <= ST_C_W2;
                ST_C_W2: begin
                    cx_r  <= rx_w;
                    cy_r  <= ry_w;
                    state <= ST_C_MUL;
                end

                ST_C_MUL: begin
                    // 角落三角形按 ST_C_MUL 的操作数选择复用 p1 / p2；F_last 就是最后一个扇形的 ib
                    state <= ST_C_DEC;
                end

                ST_C_DEC: begin
                    if (!emit_c_w || m_ready) begin
                        q_r   <= q_r + 1'b1;
                        state <= ST_SEG;
                    end
                end

                ST_TERM: begin
                    if (m_ready) state <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
`default_nettype wire
