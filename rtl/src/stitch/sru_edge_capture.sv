`default_nettype none
// 缝合的边截取单元：旁听微四边形组装单元前面的那一路顶点流，为每个子片截下 4 条
// 边界（每条边连同「向内一排」的坐标），子片结束时按边 0、1、2、3 输出 4 个接口片。
//
// 输出流（一路，valid/ready，m_rec 区分三种记录）：
//   m_rec = 0  PIECE 事件（送 sru_stitch_dir），m_event 有效、m_t / m_vtx 为 0；
//   m_rec = 1  顶点记录，m_t（规范方向上的序号 0..n）与 m_vtx 有效、m_event 为 0；
//   m_rec = 2  PATCH_DONE 事件（送 sru_stitch_dir），m_event 有效、m_t / m_vtx 为 0。
//
// m_event 的打包与 sru_stitch_dir 的输入事件逐字段相同（同 cases_stitch_dir.IN_FIELDS
// 的顺序，152 位，LSB 起）：
//   ev(2) kind(1) key(21) orig(14) hi(1) count(3) n(6) num0(13) e(14) flip(1)
//   key0(16) key1(16) key2(16) key3(16) count0(3) count1(3) count2(3) count3(3)
// PIECE 的 ev = 0；PATCH_DONE 的 ev = 1（与 sru_stitch_dir 的 EV_PIECE / EV_PATCH_DONE
// 相同），PATCH_DONE 的 key0..3 / count0..3 是面片信息里 4 个槽位的边号与使用计数。
//
// m_vtx 的打包（221 位，LSB 起）：
//   x(20 有符号 Q4) y(20 有符号 Q4) ix(20) iy(20) d(28 Q16) u_q16(32) v_q16(32)
//   n(48 = {nz, ny, nx} 各 16 位有符号 Q1.14) dvalid(1)
// 与 sru_stitch_pair 的顶点存储器排法一致：{iy, ix, y, x} 是它读的 80 位，其余字段
// 是从顶点流原样截下来的属性；ix / iy 是「V[t] + inward」那个顶点的屏幕坐标。
//
// 接口片描述符逐项照 sru/core/stitch_stream.py::_sub_edge_piece：
//   槽位 0 = u0（列 0，向内列 1）、1 = u1（列 2^ku，向内列 2^ku-1）、
//   2 = v0（行 0，向内行 1）、3 = v1（行 2^kv，向内行 2^kv-1）。
//   面片边界（kind = 0）：落在根面片哪条边上就用那个槽位的边号 / 方向位 / 使用计数，
//   slot 0/1/2/3 分别是 u 低边、u 高边、v 低边、v 高边；方向位为 1 时顶点倒着出
//   （m_t 仍是规范方向的序号 0..n）。片内拆分线（kind = 1）不看方向位，key 是
//   key_l 去掉 orig 的低 21 位：{axis(1), line>>tz(低位起第 10 位), lineS-tz(4 位)}，
//   tz = min(line 的末尾 0 个数, lineS)。
//   n = 2^kv（u 边）/ 2^ku（v 边）；num0 = iv<<kv / iu<<ku；E = sv+kv / su+ku。
//
// 顶点流格式与 sru_quad_assemble 的输入相同：一个子片的顶点连续到达，(jv, ju) 从
// (0,0) 到 (2^kv, 2^ku)，行 jv 外层、列 ju 内层。u_q16 / v_q16 用同一个公式：
//   u_q16 = ((iu*2^ku + ju) * 65536 + 2^(su+ku-1)) >> (su+ku)
//   v_q16 = ((iv*2^kv + jv) * 65536 + 2^(sv+kv-1)) >> (sv+kv)
//
// 存储：
//   pi_mem  PIQ × 95 位          面片信息 FIFO（提交顺序，含之后被剔除的面片）
//   bank_rec[2][4][17] × 181 位  两套边缓冲的记录部分（dvalid + 法线 + u/v + d + y + x）
//   bank_ix/bank_iy[2][4][17] × 20 位  两套边缓冲的向内坐标
//   prow_x/prow_y[17] × 20 位    上一行的坐标（v1 边的向内一排）
//   wq_mem  WQ × 47 位           输出工作队列（BANK / SWITCH / FLUSH）
//   rf_mem  RFQ × 380 位         输出记录 FIFO（{rec, event, t, vtx}）
// 两套边缓冲轮换：一套在收下一个子片时另一套往外出；两套都占着（一套满、一套在出）
// 时才把 v_ready 拉低。存储用寄存器组（每条边的向内坐标要分两次写同一个项，同步读
// 存储器做读-改-写不划算），没有上电初值，控制寄存器全部复位。
//
// 面片信息匹配：一个新面片的第一个顶点到达时（v_pid 变了），从面片信息 FIFO 里依次
// 取：pi_pid != v_pid 的是被剔除的面片，各输出一条 PATCH_DONE；取到 pi_pid == v_pid
// 的那条作为当前面片。面片信息另带一位 pi_culled：上游在送这条信息时已经知道该面片被
// 剔除（它不会有顶点）。这样的条目一排到队头、生成器空闲且没有工作项时就直接弹出并输出
// PATCH_DONE，不等后面面片的顶点——否则连续被剔除的面片多于 PIQ 时队列永远不出、上游
// 停住。这条 PATCH_DONE 可能插在当前面片的两个子片之间；被剔除面片的 PATCH_DONE 只减
// 引用计数，早出晚出不改变配对集合（金模型 build_stream 把它们当作最先处理完）。
// pi_culled 恒 0 时行为与原来相同。当前面片结束（下一个面片的第一个顶点到达，或 flush）时输出
// 它的 PATCH_DONE——在它最后一个子片的 4 个接口片之后、下一个面片的任何输出之前。
// FIFO 取空了还没匹配到：粘住的 err_pi 置位并停住（不再收顶点 / 面片信息）。
// 面片信息流必须跑在顶点流前面（第一个面片的第一个顶点到达时它的那条已经在 FIFO 里），
// 测试平台先灌 16 条再放开顶点流。
// flush 之后面片信息 FIFO 里剩下的面片按顺序各输出一条 PATCH_DONE；此时还没收完的
// 子片直接丢掉（前端已保证顶点发完，出现这种情况是数据错误）。flush 之前面片信息流
// 必须已经发完（剩下的条目都在 FIFO 里）。
//
// 吞吐：顶点 1 拍一个；一个子片的输出记录数 = 4 + Σ(n + 1)，生成器 1 拍一条记录，
// 外加每个工作项 4 拍（取工作项 + 等边缓冲写落地 + 生成器输出级 + 收尾），所以一个子片占
//   4 + 4 + Σ(n_p + 1) 拍（n_p 是 4 条边各自的 n），例如 2×2 子片 20 拍、16×16 子片 76 拍。
// 面片切换（一个 SWITCH 工作项）占 4 拍（取工作项 + 上一个面片的 PATCH_DONE + 生成器
// 输出级 + 匹配），flush 占 4 拍。下游反压时记录 FIFO（含输出寄存器）先吸 9 条，
// 满了才停生成器；收顶点与出记录由两套缓冲解耦。
//
// 流水线（2026-11-22 重新分级；2026-11-24 收顶点输入再分两级，每级寄存器之间最多
// 一层窄运算，大寄存器组的写口与存储器的读数据都先过寄存器）：
//   - 收顶点先打进 va_*（原始字段 / u_num、u_sh 的小加法 / 地址 / 四条边的写使能），
//     下一拍算 u_acc / v_acc 进 vb_*，再下一拍拼记录进 vw_*，vw_valid 那一拍才写
//     bank_rec / bank_ix / bank_iy；v_ready 不组合地扇到三组寄存器的地址译码。
//   - prow_x / prow_y 在 va_* 那一拍写；同步读的地址在收顶点那一拍打进 prow_ra，数据在
//     vb_* 那一拍进 vw_ix / vw_iy（v1 边的向内坐标）。
//   - 生成器的组合输出（事件字段、g_vtx）先打进 gq_*，下一拍才写记录 FIFO；
//     rf_mem 的异步读再打一拍进输出寄存器 od（m_* 全部是寄存器输出）。
//
// 同步高有效复位；valid 不组合依赖同一通道的 ready；没有除法器；没有 DSP 乘法器
// （u/v 的乘 2^k 用移位；槽位乘 16 / 3 是常数移位加；其余只有 PIQ / WQ / RFQ 的比较）。
//
// busy 与 quiet 的区别（2026-11-21）：busy 是「有在途的东西」，包含 cap_open（一个
// 面片的第一个顶点到达后一直为高，直到下一个面片的顶点到达或 flush）与面片信息 FIFO
// 非空；quiet 只表示「没有待出的东西」：两套边缓冲都是 BS_FREE（没有子片正在收、
// 也没有子片等着出）、工作队列空、记录 FIFO 空、生成器与 gq_* 空闲、m_valid = 0、
// 收顶点的 va_* / vb_* / vw_* 三级也空。缝合单元的查询口用 quiet（不看 cap_open / pi_cnt），
// 因为面片信息总是先于顶点到达，帧中间 busy 几乎不会落下。quiet = 1 时被剔除的面片（pi_culled）也不会自己出
// PATCH_DONE（那种情况生成器 / 工作队列会动），所以查询期间把 m_ready 压住就不会交错。

module sru_edge_capture #(
    parameter int PIQ = 64,          // 面片信息 FIFO 深度
    localparam int EVW = 152,        // 事件字段位宽（同 sru_stitch_dir 的输入事件）
    localparam int VW  = 221         // 顶点记录位宽
) (
    input  wire logic            clk,
    input  wire logic            rst,
    // 面片信息流：每个提交的根面片一条，按提交顺序（包括之后会被剔除的面片）
    input  wire logic            pi_valid,
    output logic                 pi_ready,
    input  wire logic [13:0]     pi_pid,
    input  wire logic [4*16-1:0] pi_eid,     // 槽位 0 = u0，1 = u1，2 = v0，3 = v1
    input  wire logic [3:0]      pi_flip,
    input  wire logic [4*3-1:0]  pi_count,   // 各边被几个面片用到（饱和到 7）
    input  wire logic            pi_culled,  // 1 = 上游已经知道这个面片被剔除（见模块头）
    // 顶点流：与送进 sru_quad_assemble 的同一路
    input  wire logic            v_valid,
    output logic                 v_ready,
    input  wire logic [13:0]     v_pid,
    input  wire logic [2:0]      v_ku,  v_kv,
    input  wire logic [3:0]      v_su,  v_sv,
    input  wire logic [7:0]      v_iu,  v_iv,
    input  wire logic [4:0]      v_ju,  v_jv,
    input  wire logic signed [19:0] v_x, v_y,
    input  wire logic [27:0]     v_d,
    input  wire logic            v_dvalid,
    input  wire logic [47:0]     v_n,
    input  wire logic            flush,       // 单拍：这一帧不会再有顶点
    output logic                 busy,        // 有在途的东西（含 cap_open / 面片信息 FIFO 非空）
    output logic                 quiet,       // 没有待出的东西（给缝合单元的查询口用，见模块头）
    // 输出流
    output logic                 m_valid,
    input  wire logic            m_ready,
    output logic [1:0]           m_rec,
    output logic [EVW-1:0]       m_event,
    output logic [4:0]           m_t,
    output logic [VW-1:0]        m_vtx,
    // 状态（粘滞）
    output logic                 err_pi       // 面片信息 FIFO 取空还没匹配到
);

    // ---------------------------------------------------------------- 位宽与字段位置

    // m_event 的字段位置（与 cases_stitch_dir.IN_FIELDS 相同的顺序）
    localparam int EV_EV_LSB     = 0;      // 2
    localparam int EV_KIND_LSB   = 2;      // 1
    localparam int EV_KEY_LSB    = 3;      // 21
    localparam int EV_ORIG_LSB   = 24;     // 14
    localparam int EV_HI_LSB     = 38;     // 1
    localparam int EV_COUNT_LSB  = 39;     // 3
    localparam int EV_N_LSB      = 42;     // 6
    localparam int EV_NUM0_LSB   = 48;     // 13
    localparam int EV_E_LSB      = 61;     // 14
    localparam int EV_FLIP_LSB   = 75;     // 1
    localparam int EV_KEY0_LSB   = 76;     // 16 × 4
    localparam int EV_KEY1_LSB   = 92;
    localparam int EV_KEY2_LSB   = 108;
    localparam int EV_KEY3_LSB   = 124;
    localparam int EV_COUNT0_LSB = 140;    // 3 × 4
    localparam int EV_COUNT1_LSB = 143;
    localparam int EV_COUNT2_LSB = 146;
    localparam int EV_COUNT3_LSB = 149;

    // m_vtx 的字段位置：{dvalid, n(48), v(32), u(32), d(28), iy(20), ix(20), y(20), x(20)}
    localparam int VX_X_LSB      = 0;
    localparam int VX_Y_LSB      = 20;
    localparam int VX_IX_LSB     = 40;
    localparam int VX_IY_LSB     = 60;
    localparam int VX_D_LSB      = 80;
    localparam int VX_U_LSB      = 108;
    localparam int VX_V_LSB      = 140;
    localparam int VX_N_LSB      = 172;
    localparam int VX_DVALID_LSB = 220;

    localparam int NE    = 4;              // 4 条边
    localparam int NVMAX = 17;             // 每条边最多 2^4 + 1 = 17 项
    localparam int WQ    = 4;              // 工作队列深度（最多 2 套缓冲 + 2 个切换）
    localparam int WQW   = $clog2(WQ);
    localparam int RFQ   = 8;              // 输出记录 FIFO 深度
    localparam int RFW   = $clog2(RFQ);
    localparam int RECW  = 2 + EVW + 5 + VW;
    localparam int PIQW  = (PIQ > 1) ? $clog2(PIQ) : 1;

    // 面片信息（95 位）
    typedef struct packed {
        logic        culled;               // 上游已知被剔除：排到队头且生成器空闲时直接出 PATCH_DONE
        logic [13:0] pid;
        logic [63:0] eid;                  // 槽位 s 在 [s*16 +: 16]
        logic [3:0]  flip;
        logic [11:0] cnt;                  // 槽位 s 在 [s*3 +: 3]
    } pinfo_t;

    // 边缓冲的一项（记录部分，181 位）
    typedef struct packed {
        logic [19:0] x;                    // Q4 有符号
        logic [19:0] y;                    // Q4 有符号
        logic [27:0] d;                    // Q16
        logic [31:0] u;                    // u_q16
        logic [31:0] v;                    // v_q16
        logic [47:0] n;                    // {nz, ny, nx} 各 16 位有符号 Q1.14
        logic        dvalid;
    } vrec_t;

    // 工作队列项（47 位）
    typedef struct packed {
        logic [1:0]  typ;
        logic        bank;
        logic [13:0] pid;
        logic [2:0]  ku, kv;
        logic [3:0]  su, sv;
        logic [7:0]  iu, iv;
    } wentry_t;

    localparam logic [1:0]
        WT_BANK   = 2'd0,
        WT_SWITCH = 2'd1,
        WT_FLUSH  = 2'd2;

    localparam logic [1:0]
        BS_FREE = 2'd0,
        BS_FILL = 2'd1,
        BS_FULL = 2'd2;

    localparam logic [3:0]
        G_IDLE       = 4'd0,
        G_BANK_PIECE = 4'd1,
        G_BANK_VERT  = 4'd2,
        G_BANK_DONE  = 4'd3,
        G_SW_PREV    = 4'd4,
        G_SW_POP     = 4'd5,
        G_SW_EMIT    = 4'd6,
        G_FL_PREV    = 4'd7,
        G_FL_POP     = 4'd8,
        G_FL_EMIT    = 4'd9,
        G_HALT       = 4'd10,
        G_CD_EMIT    = 4'd11,
        G_BANK_PRE   = 4'd12;    // 等边缓冲的最后一笔写落地（收顶点输入流水多了两拍）

    // ---------------------------------------------------------------- 面片信息 FIFO

    pinfo_t           pi_mem [PIQ];
    logic [PIQW-1:0]  pi_wp, pi_rp;
    logic [PIQW:0]    pi_cnt;

    assign pi_ready = (pi_cnt != (PIQW+1)'(PIQ));

    wire logic pi_push = pi_valid && pi_ready;

    wire pinfo_t pi_head = pi_mem[pi_rp];

    // ---------------------------------------------------------------- 边缓冲（两套）

    vrec_t       bank_rec [2][NE][NVMAX];
    logic [19:0] bank_ix  [2][NE][NVMAX];
    logic [19:0] bank_iy  [2][NE][NVMAX];
    logic [19:0] prow_x   [NVMAX];
    logic [19:0] prow_y   [NVMAX];
    // prow 表改成同步读：地址打进寄存器，数据下一拍照样可写同址（读旧值）
    logic [4:0]  prow_ra;
    logic [19:0] prow_qx, prow_qy;

    logic [1:0] bank_state [2];

    // 收顶点的三级输入流水：旁听口字段在 v_xfer 那一拍整体进 va_*；下一拍只做
    // u_acc / v_acc 的一层加法进 vb_*；再下一拍拼记录进 vw_*，vw_valid 那一拍写边缓冲。
    logic             va_valid;
    logic [1:0]       va_bank;
    logic [4:0]       va_i, va_j;
    logic [12:0]      va_u_num, va_v_num;
    logic [4:0]       va_u_sh, va_v_sh;
    logic [19:0]      va_x, va_y;
    logic [27:0]      va_d;
    logic [47:0]      va_n;
    logic             va_dvalid;
    logic [19:0]      va_prev_x, va_prev_y;
    logic             va_u0f, va_u0i, va_u1f;
    logic             va_v0f, va_v0i, va_v1f, va_prow;

    logic             vb_valid;
    logic [1:0]       vb_bank;
    logic [4:0]       vb_i, vb_j;
    logic [31:0]      vb_u_acc, vb_v_acc;
    logic [4:0]       vb_u_sh, vb_v_sh;
    logic [19:0]      vb_x, vb_y;
    logic [27:0]      vb_d;
    logic [47:0]      vb_n;
    logic             vb_dvalid;
    logic [19:0]      vb_prev_x, vb_prev_y;
    logic             vb_u0f, vb_u0i, vb_u1f;
    logic             vb_v0f, vb_v0i, vb_v1f;

    logic             vw_valid;
    logic [1:0]       vw_bank;
    logic [4:0]       vw_i, vw_j;
    vrec_t            vw_rec;
    logic [19:0]      vw_x, vw_y;
    logic [19:0]      vw_prev_x, vw_prev_y;
    logic [19:0]      vw_ix, vw_iy;
    logic             vw_u0f, vw_u0i, vw_u1f;
    logic             vw_v0f, vw_v0i, vw_v1f;

    // 生成器的输出先打一拍再进记录 FIFO：op_iv / g_piece 到 rf_mem 写口之间隔着这组寄存器
    logic             gq_valid;
    logic [1:0]       gq_rec;
    logic [EVW-1:0]   gq_event;
    logic [4:0]       gq_t;
    logic [VW-1:0]    gq_vtx;

    // ---------------------------------------------------------------- 工作队列 / 记录 FIFO

    wentry_t          wq_mem [WQ];
    logic [WQW-1:0]   wq_wp, wq_rp;
    logic [WQW:0]     wq_cnt;

    logic [RECW-1:0]  rf_mem [RFQ];
    logic [RFW-1:0]   rf_wp, rf_rp;
    logic [RFW:0]     rf_cnt;

    // ---------------------------------------------------------------- 当前面片 / 运行状态

    logic             cur_valid;
    logic [13:0]      cur_pid;
    logic [63:0]      cur_eid;
    logic [3:0]       cur_flip;
    logic [11:0]      cur_cnt;

    // 正在收的子片
    logic             cap_open;
    logic             cap_bank;
    logic [13:0]      cap_pid;
    logic [2:0]       cap_ku, cap_kv;
    logic [3:0]       cap_su, cap_sv;
    logic [7:0]       cap_iu, cap_iv;

    logic [19:0]      prev_x, prev_y;      // 同一行上一个顶点

    logic             stream_valid;        // 顶点流里出现过的上一个面片号
    logic [13:0]      stream_pid;

    logic             flush_seen;
    logic             err_pi_r;

    // 生成器
    logic [3:0]       g_state;
    logic [1:0]       g_piece;
    logic [4:0]       g_vert;
    logic             op_bank;
    logic [13:0]      op_pid;
    logic [2:0]       op_ku, op_kv;
    logic [3:0]       op_su, op_sv;
    logic [7:0]       op_iu, op_iv;
    logic [13:0]      sw_pid;
    pinfo_t           pd_r;                // 正在输出 PATCH_DONE 的那条面片信息

    // ---------------------------------------------------------------- 顶点流的解释

    wire logic [4:0] v_nu = 5'd1 << v_ku;
    wire logic [4:0] v_nv = 5'd1 << v_kv;
    wire logic [4:0] v_i  = (v_ju > 5'd16) ? 5'd16 : v_ju;
    wire logic [4:0] v_j  = (v_jv > 5'd16) ? 5'd16 : v_jv;

    // u / v 的 Q16（与 sru_quad_assemble 逐式相同）；u_num / u_sh 在 va_* 这一级算，
    // u_acc / v_acc 在 va_* -> vb_* 这一级算，右移在 vb_* -> vw_* 这一级算。
    wire logic [12:0] u_num = ({5'd0, v_iu} << v_ku) + {8'd0, v_ju};
    wire logic [4:0]  u_sh  = {1'b0, v_su} + {2'b0, v_ku};

    wire logic [12:0] v_num = ({5'd0, v_iv} << v_kv) + {8'd0, v_jv};
    wire logic [4:0]  v_sh  = {1'b0, v_sv} + {2'b0, v_kv};

    wire logic [31:0] u_val_w = vb_u_acc >> vb_u_sh;
    wire logic [31:0] v_val_w = vb_v_acc >> vb_v_sh;

    wire vrec_t wrec_w = '{x: vb_x, y: vb_y, d: vb_d, u: u_val_w, v: v_val_w,
                           n: vb_n, dvalid: vb_dvalid};

    // 哪一条边在这一拍要写（同一个顶点最多落在两条边上，写的是不同的边缓冲）
    wire logic v_start = v_ju == 5'd0 && v_jv == 5'd0;   // 子片的第一个顶点
    wire logic v_last  = v_ju == v_nu && v_jv == v_nv;   // 子片的最后一个顶点

    wire logic bank_free = (bank_state[0] == BS_FREE) || (bank_state[1] == BS_FREE);
    wire logic wr_bank   = cap_open ? cap_bank : (bank_state[0] == BS_FREE ? 1'b0 : 1'b1);
    wire logic v_halt    = (g_state == G_HALT);

    assign v_ready = !rst && !flush_seen && !err_pi_r && !v_halt &&
                     (cap_open ? (wq_cnt != (WQW+1)'(WQ))
                               : (bank_free && (wq_cnt != (WQW+1)'(WQ))));

    wire logic v_xfer = v_valid && v_ready;

    wire logic wr_u0f = v_xfer && (v_i == 5'd0);
    wire logic wr_u0i = v_xfer && (v_i == 5'd1);
    wire logic wr_u1f = v_xfer && (v_i == v_nu);
    wire logic wr_v0f = v_xfer && (v_j == 5'd0);
    wire logic wr_v0i = v_xfer && (v_j == 5'd1);
    wire logic wr_v1f = v_xfer && (v_j == v_nv);
    wire logic wr_prow = v_xfer && (v_j == (v_nv - 5'd1));

    // ---------------------------------------------------------------- 工作队列入口

    wire logic push_bank = v_xfer && v_last;
    wire logic push_sw   = v_xfer && v_start &&
                           (!stream_valid || (v_pid != stream_pid));
    wire logic push_fl   = flush && !flush_seen;

    wire wentry_t ent_bank = '{typ: WT_BANK, bank: wr_bank, pid: cap_pid,
        ku: cap_ku, kv: cap_kv, su: cap_su, sv: cap_sv, iu: cap_iu, iv: cap_iv};
    wire wentry_t ent_sw = '{typ: WT_SWITCH, bank: 1'b0, pid: v_pid,
        ku: 3'd0, kv: 3'd0, su: 4'd0, sv: 4'd0, iu: 8'd0, iv: 8'd0};
    wire wentry_t ent_fl = '{typ: WT_FLUSH, bank: 1'b0, pid: 14'd0,
        ku: 3'd0, kv: 3'd0, su: 4'd0, sv: 4'd0, iu: 8'd0, iv: 8'd0};

    wire logic wq_push = push_bank || push_sw || push_fl;
    wire wentry_t wq_in = push_bank ? ent_bank : (push_sw ? ent_sw : ent_fl);

    // ---------------------------------------------------------------- 生成器：接口片描述符

    wire logic [1:0]  g_side   = g_piece;
    wire logic        g_is_u   = (g_side < 2'd2);
    wire logic        g_is_lo  = (g_side == 2'd0) || (g_side == 2'd2);
    wire logic [4:0]  g_n      = g_is_u ? (5'd1 << op_kv) : (5'd1 << op_ku);
    wire logic [12:0] g_num0   = g_is_u ? ({5'd0, op_iv} << op_kv) : ({5'd0, op_iu} << op_ku);
    wire logic [13:0] g_e      = g_is_u ? ({10'd0, op_sv} + {11'd0, op_kv})
                                        : ({10'd0, op_su} + {11'd0, op_ku});

    // 落没落在根面片的边界上（与 _sub_edge_piece 的 at_lo / at_hi 相同）
    wire logic [8:0] g_iu1 = {1'b0, op_iu} + 9'd1;
    wire logic [8:0] g_iv1 = {1'b0, op_iv} + 9'd1;
    wire logic g_at_lo = (g_side == 2'd0) ? (op_iu == 8'd0) :
                         (g_side == 2'd2) ? (op_iv == 8'd0) : 1'b0;
    wire logic g_at_hi = (g_side == 2'd1) ? (g_iu1 == (9'd1 << op_su)) :
                         (g_side == 2'd3) ? (g_iv1 == (9'd1 << op_sv)) : 1'b0;
    wire logic g_border = g_at_lo || g_at_hi;
    wire logic g_kind   = !g_border;
    wire logic [1:0] g_slot = g_is_u ? (g_at_lo ? 2'd0 : 2'd1)
                                     : (g_at_lo ? 2'd2 : 2'd3);
    wire logic [2:0] g_count = g_border ? cur_cnt[g_slot*3 +: 3] : 3'd0;
    wire logic g_flip = g_border ? cur_flip[g_slot] : 1'b0;

    // 片内拆分线的键：{axis, line>>tz, lineS-tz}（orig 被去掉，只留 21 位）
    wire logic [8:0] g_line = g_is_u ? ({1'b0, op_iu} + (g_side == 2'd0 ? 9'd0 : 9'd1))
                                    : ({1'b0, op_iv} + (g_side == 2'd2 ? 9'd0 : 9'd1));
    wire logic [3:0] g_line_s = g_is_u ? op_su : op_sv;
    wire logic [8:0] g_line_nz = (g_line == 9'd0) ? 9'd1 : g_line;

    logic [3:0] g_tz;
    always_comb begin
        g_tz = 4'd8;
        for (int k = 8; k >= 0; k--) begin
            if (g_line_nz[k]) g_tz = 4'(k);
        end
    end

    wire logic [3:0] g_tzm = (g_tz > g_line_s) ? g_line_s : g_tz;
    wire logic [8:0] g_lsh = g_line >> g_tzm;
    wire logic [3:0] g_ss  = g_line_s - g_tzm;
    wire logic [20:0] g_key_l = ({20'd0, g_is_u ? 1'b0 : 1'b1} << 20)
                              | ({12'd0, g_lsh} << 10)
                              | {17'd0, g_ss};
    wire logic [20:0] g_key = g_border ? {5'd0, cur_eid[g_slot*16 +: 16]} : g_key_l;

    // PIECE 事件
    logic [EVW-1:0] ev_piece;
    always_comb begin
        ev_piece = '0;
        ev_piece[EV_EV_LSB     +: 2]  = 2'd0;
        ev_piece[EV_KIND_LSB   +: 1]  = g_kind;
        ev_piece[EV_KEY_LSB    +: 21] = g_key;
        ev_piece[EV_ORIG_LSB   +: 14] = op_pid;
        ev_piece[EV_HI_LSB     +: 1]  = g_is_lo;
        ev_piece[EV_COUNT_LSB  +: 3]  = g_count;
        ev_piece[EV_N_LSB      +: 6]  = {1'b0, g_n};
        ev_piece[EV_NUM0_LSB   +: 13] = g_num0;
        ev_piece[EV_E_LSB      +: 14] = g_e;
        ev_piece[EV_FLIP_LSB   +: 1]  = g_flip;
    end

    // PATCH_DONE 事件
    function automatic logic [EVW-1:0] ev_patch_done(
        input logic [13:0] pid, input logic [63:0] eid, input logic [11:0] cnt);
        logic [EVW-1:0] e;
        begin
            e = '0;
            e[EV_EV_LSB     +: 2]  = 2'd1;
            e[EV_ORIG_LSB   +: 14] = pid;
            for (int s = 0; s < 4; s++) begin
                e[EV_KEY0_LSB + s*16 +: 16] = eid[s*16 +: 16];
                e[EV_COUNT0_LSB + s*3 +: 3] = cnt[s*3 +: 3];
            end
            ev_patch_done = e;
        end
    endfunction

    wire logic [EVW-1:0] ev_cur_pd = ev_patch_done(cur_pid, cur_eid, cur_cnt);
    wire logic [EVW-1:0] ev_pd_r   = ev_patch_done(pd_r.pid, pd_r.eid, pd_r.cnt);

    // 顶点记录
    wire logic [4:0] g_nt = g_flip ? (g_n - g_vert) : g_vert;
    wire vrec_t      g_rec = bank_rec[op_bank][g_side][g_nt];
    wire logic [VW-1:0] g_vtx = {
        g_rec.dvalid,
        g_rec.n,
        g_rec.v,
        g_rec.u,
        g_rec.d,
        bank_iy[op_bank][g_side][g_nt],
        bank_ix[op_bank][g_side][g_nt],
        g_rec.y,
        g_rec.x
    };

    // ---------------------------------------------------------------- 生成器：组合输出

    logic            gen;
    logic [1:0]      gen_rec;
    logic [EVW-1:0]  gen_event;
    logic [4:0]      gen_t;
    logic [VW-1:0]   gen_vtx;

    always_comb begin
        gen       = 1'b0;
        gen_rec   = 2'd0;
        gen_event = '0;
        gen_t     = 5'd0;
        gen_vtx   = '0;
        case (g_state)
            G_BANK_PIECE: begin
                gen       = 1'b1;
                gen_rec   = 2'd0;
                gen_event = ev_piece;
            end
            G_BANK_VERT: begin
                gen       = 1'b1;
                gen_rec   = 2'd1;
                gen_t     = g_vert;
                gen_vtx   = g_vtx;
            end
            G_SW_PREV: begin
                if (cur_valid) begin
                    gen       = 1'b1;
                    gen_rec   = 2'd2;
                    gen_event = ev_cur_pd;
                end
            end
            G_SW_EMIT: begin
                gen       = 1'b1;
                gen_rec   = 2'd2;
                gen_event = ev_pd_r;
            end
            G_FL_PREV: begin
                if (cur_valid) begin
                    gen       = 1'b1;
                    gen_rec   = 2'd2;
                    gen_event = ev_cur_pd;
                end
            end
            G_FL_EMIT: begin
                gen       = 1'b1;
                gen_rec   = 2'd2;
                gen_event = ev_pd_r;
            end
            G_CD_EMIT: begin
                gen       = 1'b1;
                gen_rec   = 2'd2;
                gen_event = ev_pd_r;
            end
            default: begin
            end
        endcase
    end

    // 队头是「已知被剔除」的面片、生成器空闲且没有工作项：直接弹出并输出它的 PATCH_DONE
    wire logic cd_take = (g_state == G_IDLE) && (wq_cnt == '0)
                       && (pi_cnt != '0) && pi_head.culled;

    wire logic rf_full = (rf_cnt == (RFW+1)'(RFQ));

    // 记录 FIFO 的输出寄存器：rf_mem 的异步读只到这一级，下游看到的是寄存器输出。
    logic             ov;
    logic [RECW-1:0]  od;
    logic             rf_pop;
    logic             gq_load;

    assign rf_pop  = gq_valid && !rf_full;
    assign gq_load = !gq_valid || rf_pop;
    // 生成器只在能把记录交给 gq 级时前进
    wire logic gen_adv = gq_load;

    assign m_valid = ov;
    assign {m_rec, m_event, m_t, m_vtx} = od;

    // 记录 FIFO 输出级：FIFO 里有一条且输出寄存器空（或正被取走）时装进来。
    wire logic fifo_pop = (rf_cnt != '0) && (!ov || m_ready);

    always_ff @(posedge clk) begin
        if (rst) begin
            ov <= 1'b0;
        end else begin
            if (fifo_pop) begin
                od <= rf_mem[rf_rp];
                ov <= 1'b1;
            end else if (ov && m_ready) begin
                ov <= 1'b0;
            end
        end
    end

    // 面片信息弹出 / 工作队列弹出
    wire logic pi_pop = gen_adv &&
        (((g_state == G_SW_POP) && (pi_cnt != '0)) ||
         ((g_state == G_FL_POP) && (pi_cnt != '0)) ||
         cd_take);
    wire logic wq_pop = (g_state == G_IDLE) && (wq_cnt != '0) && gen_adv;

    // ---------------------------------------------------------------- 顺序逻辑

    // prow 表：同步写 + 同步读（读地址在收顶点那一拍打进 prow_ra）。
    // va_* 这一拍写（与改前的 vw_* 同拍），读数据在 vb_* 这一拍进 vw_ix / vw_iy。
    always_ff @(posedge clk) begin
        if (va_valid && va_prow) begin
            prow_x[va_i] <= va_x;
            prow_y[va_i] <= va_y;
        end
        prow_qx <= prow_x[prow_ra];
        prow_qy <= prow_y[prow_ra];
    end

    // 收顶点的三级输入流水：
    //   va_*：v_xfer 那一拍把旁听口字段整体打一拍，顺带算 u_num / u_sh（一层小加法）；
    //   vb_*：只做 u_acc / v_acc 的一层 32 位加法；
    //   vw_*：右移拼记录，下一拍写边缓冲。
    // 旁听口没有反压，整条通路统一晚两拍；v_ready 的判据仍在 v_xfer 那一拍。
    always_ff @(posedge clk) begin
        if (rst) begin
            va_valid <= 1'b0;
            vb_valid <= 1'b0;
            vw_valid <= 1'b0;
        end else begin
            va_valid <= v_xfer;
            if (v_xfer) begin
                va_bank   <= wr_bank;
                va_i      <= v_i;
                va_j      <= v_j;
                va_u_num  <= u_num;
                va_v_num  <= v_num;
                va_u_sh   <= u_sh;
                va_v_sh   <= v_sh;
                va_x      <= v_x;
                va_y      <= v_y;
                va_d      <= v_d;
                va_n      <= v_n;
                va_dvalid <= v_dvalid;
                va_prev_x <= prev_x;
                va_prev_y <= prev_y;
                va_u0f    <= wr_u0f;
                va_u0i    <= wr_u0i;
                va_u1f    <= wr_u1f;
                va_v0f    <= wr_v0f;
                va_v0i    <= wr_v0i;
                va_v1f    <= wr_v1f;
                va_prow   <= wr_prow;
            end

            vb_valid <= va_valid;
            if (va_valid) begin
                vb_bank   <= va_bank;
                vb_i      <= va_i;
                vb_j      <= va_j;
                vb_u_acc  <= (32'(va_u_num) << 16) + (32'd1 << (va_u_sh - 5'd1));
                vb_v_acc  <= (32'(va_v_num) << 16) + (32'd1 << (va_v_sh - 5'd1));
                vb_u_sh   <= va_u_sh;
                vb_v_sh   <= va_v_sh;
                vb_x      <= va_x;
                vb_y      <= va_y;
                vb_d      <= va_d;
                vb_n      <= va_n;
                vb_dvalid <= va_dvalid;
                vb_prev_x <= va_prev_x;
                vb_prev_y <= va_prev_y;
                vb_u0f    <= va_u0f;
                vb_u0i    <= va_u0i;
                vb_u1f    <= va_u1f;
                vb_v0f    <= va_v0f;
                vb_v0i    <= va_v0i;
                vb_v1f    <= va_v1f;
            end

            vw_valid <= vb_valid;
            if (vb_valid) begin
                vw_bank   <= vb_bank;
                vw_i      <= vb_i;
                vw_j      <= vb_j;
                vw_rec    <= wrec_w;
                vw_x      <= vb_x;
                vw_y      <= vb_y;
                vw_prev_x <= vb_prev_x;
                vw_prev_y <= vb_prev_y;
                vw_ix     <= prow_qx;
                vw_iy     <= prow_qy;
                vw_u0f    <= vb_u0f;
                vw_u0i    <= vb_u0i;
                vw_u1f    <= vb_u1f;
                vw_v0f    <= vb_v0f;
                vw_v0i    <= vb_v0i;
                vw_v1f    <= vb_v1f;
            end
        end
    end

    // 边缓冲的写口：一个顶点最多落在两条边上，各条边写自己的那几组寄存器。
    always_ff @(posedge clk) begin
        if (vw_valid) begin
            if (vw_u0f) bank_rec[vw_bank][0][vw_j] <= vw_rec;
            if (vw_u0i) begin
                bank_ix[vw_bank][0][vw_j] <= vw_x;
                bank_iy[vw_bank][0][vw_j] <= vw_y;
            end
            if (vw_u1f) begin
                bank_rec[vw_bank][1][vw_j] <= vw_rec;
                bank_ix[vw_bank][1][vw_j]  <= vw_prev_x;
                bank_iy[vw_bank][1][vw_j]  <= vw_prev_y;
            end
            if (vw_v0f) bank_rec[vw_bank][2][vw_i] <= vw_rec;
            if (vw_v0i) begin
                bank_ix[vw_bank][2][vw_i] <= vw_x;
                bank_iy[vw_bank][2][vw_i] <= vw_y;
            end
            if (vw_v1f) begin
                bank_rec[vw_bank][3][vw_i] <= vw_rec;
                bank_ix[vw_bank][3][vw_i]  <= vw_ix;
                bank_iy[vw_bank][3][vw_i]  <= vw_iy;
            end
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            pi_wp      <= '0;
            pi_rp      <= '0;
            pi_cnt     <= '0;
            bank_state[0] <= BS_FREE;
            bank_state[1] <= BS_FREE;
            wq_wp      <= '0;
            wq_rp      <= '0;
            wq_cnt     <= '0;
            rf_wp      <= '0;
            rf_rp      <= '0;
            rf_cnt     <= '0;
            gq_valid   <= 1'b0;
            cur_valid  <= 1'b0;
            cur_pid    <= '0;
            cur_eid    <= '0;
            cur_flip   <= '0;
            cur_cnt    <= '0;
            cap_open   <= 1'b0;
            cap_bank   <= 1'b0;
            cap_pid    <= '0;
            cap_ku     <= '0;
            cap_kv     <= '0;
            cap_su     <= '0;
            cap_sv     <= '0;
            cap_iu     <= '0;
            cap_iv     <= '0;
            prev_x     <= '0;
            prev_y     <= '0;
            stream_valid <= 1'b0;
            stream_pid <= '0;
            flush_seen <= 1'b0;
            err_pi_r   <= 1'b0;
            g_state    <= G_IDLE;
            g_piece    <= '0;
            g_vert     <= '0;
            op_bank    <= 1'b0;
            op_pid     <= '0;
            op_ku      <= '0;
            op_kv      <= '0;
            op_su      <= '0;
            op_sv      <= '0;
            op_iu      <= '0;
            op_iv      <= '0;
            sw_pid     <= '0;
            pd_r       <= '0;
        end else begin
            // ---- 面片信息 FIFO ----
            if (pi_push) begin
                pi_mem[pi_wp] <= '{culled: pi_culled, pid: pi_pid, eid: pi_eid,
                                   flip: pi_flip, cnt: pi_count};
                pi_wp <= pi_wp + PIQW'(1);
            end
            if (pi_pop) begin
                pi_rp <= pi_rp + PIQW'(1);
            end
            pi_cnt <= pi_cnt + (pi_push ? (PIQW+1)'(1) : '0)
                              - (pi_pop  ? (PIQW+1)'(1) : '0);

            // ---- 工作队列 ----
            if (wq_push) begin
                wq_mem[wq_wp] <= wq_in;
                wq_wp <= wq_wp + WQW'(1);
            end
            if (wq_pop) begin
                wq_rp <= wq_rp + WQW'(1);
            end
            wq_cnt <= wq_cnt + (wq_push ? (WQW+1)'(1) : '0)
                              - (wq_pop  ? (WQW+1)'(1) : '0);

            // ---- 生成器输出级 / 记录 FIFO ----
            if (gq_load) begin
                gq_valid <= gen;
                gq_rec   <= gen_rec;
                gq_event <= gen_event;
                gq_t     <= gen_t;
                gq_vtx   <= gen_vtx;
            end
            if (rf_pop) begin
                rf_mem[rf_wp] <= {gq_rec, gq_event, gq_t, gq_vtx};
                rf_wp <= rf_wp + RFW'(1);
            end
            if (fifo_pop) begin
                rf_rp <= rf_rp + RFW'(1);
            end
            rf_cnt <= rf_cnt + (rf_pop    ? (RFW+1)'(1) : '0)
                              - (fifo_pop ? (RFW+1)'(1) : '0);

            // ---- flush ----
            if (push_fl) begin
                flush_seen <= 1'b1;
                if (cap_open && !push_bank) begin
                    cap_open <= 1'b0;      // 没收完的子片丢掉（数据错误）
                    bank_state[cap_bank] <= BS_FREE;
                end
            end

            // ---- 收顶点：写边缓冲 ----
            if (v_xfer) begin
                prev_x <= v_x;
                prev_y <= v_y;
                if (v_start && !cap_open) begin
                    cap_open <= 1'b1;
                    cap_bank <= wr_bank;
                    cap_pid  <= v_pid;
                    stream_valid <= 1'b1;
                    stream_pid   <= v_pid;
                    cap_ku   <= v_ku;
                    cap_kv   <= v_kv;
                    cap_su   <= v_su;
                    cap_sv   <= v_sv;
                    cap_iu   <= v_iu;
                    cap_iv   <= v_iv;
                    bank_state[wr_bank] <= BS_FILL;
                end
                if (v_last) begin
                    cap_open <= 1'b0;
                    bank_state[wr_bank] <= BS_FULL;
                end

                // 边缓冲的写在下一拍（vw_* 级）；这里只更新 prow 的读地址。
                if (wr_v1f) prow_ra <= v_i;
            end

            // ---- 生成器 ----
            if (gen_adv) begin
                case (g_state)
                    G_IDLE: begin
                        if (wq_cnt != '0) begin
                            op_bank <= wq_mem[wq_rp].bank;
                            op_pid  <= wq_mem[wq_rp].pid;
                            op_ku   <= wq_mem[wq_rp].ku;
                            op_kv   <= wq_mem[wq_rp].kv;
                            op_su   <= wq_mem[wq_rp].su;
                            op_sv   <= wq_mem[wq_rp].sv;
                            op_iu   <= wq_mem[wq_rp].iu;
                            op_iv   <= wq_mem[wq_rp].iv;
                            case (wq_mem[wq_rp].typ)
                                WT_BANK: begin
                                    g_piece <= 2'd0;
                                    g_vert  <= 5'd0;
                                    g_state <= G_BANK_PRE;
                                end
                                WT_SWITCH: begin
                                    sw_pid  <= wq_mem[wq_rp].pid;
                                    g_state <= G_SW_PREV;
                                end
                                default: begin
                                    g_state <= G_FL_PREV;
                                end
                            endcase
                        end else if (cd_take) begin
                            pd_r    <= pi_head;
                            g_state <= G_CD_EMIT;
                        end
                    end
                    G_CD_EMIT: begin
                        g_state <= G_IDLE;
                    end
                    G_BANK_PRE: begin
                        g_state <= G_BANK_PIECE;
                    end
                    G_BANK_PIECE: begin
                        g_vert  <= 5'd0;
                        g_state <= G_BANK_VERT;
                    end
                    G_BANK_VERT: begin
                        if (g_vert == g_n) begin
                            g_vert <= 5'd0;
                            if (g_piece == 2'd3) begin
                                g_state <= G_BANK_DONE;
                            end else begin
                                g_piece <= g_piece + 2'd1;
                                g_state <= G_BANK_PIECE;
                            end
                        end else begin
                            g_vert <= g_vert + 5'd1;
                        end
                    end
                    G_BANK_DONE: begin
                        bank_state[op_bank] <= BS_FREE;
                        g_state <= G_IDLE;
                    end
                    G_SW_PREV: begin
                        g_state <= G_SW_POP;
                    end
                    G_SW_POP: begin
                        if (pi_cnt == '0) begin
                            err_pi_r <= 1'b1;
                            g_state  <= G_HALT;
                        end else if (pi_head.pid == sw_pid) begin
                            cur_valid <= 1'b1;
                            cur_pid   <= pi_head.pid;
                            cur_eid   <= pi_head.eid;
                            cur_flip  <= pi_head.flip;
                            cur_cnt   <= pi_head.cnt;
                            g_state   <= G_IDLE;
                        end else begin
                            pd_r    <= pi_head;
                            g_state <= G_SW_EMIT;
                        end
                    end
                    G_SW_EMIT: begin
                        g_state <= G_SW_POP;
                    end
                    G_FL_PREV: begin
                        g_state <= G_FL_POP;
                    end
                    G_FL_POP: begin
                        if (pi_cnt == '0) begin
                            cur_valid <= 1'b0;
                            g_state   <= G_IDLE;
                        end else begin
                            pd_r    <= pi_head;
                            g_state <= G_FL_EMIT;
                        end
                    end
                    G_FL_EMIT: begin
                        g_state <= G_FL_POP;
                    end
                    default: begin
                        g_state <= G_HALT;
                    end
                endcase
            end
        end
    end

    // ---------------------------------------------------------------- 状态输出

    assign busy = cap_open | (pi_cnt != '0) | (wq_cnt != '0) | (rf_cnt != '0)
                | (g_state != G_IDLE) | (bank_state[0] != BS_FREE)
                | (bank_state[1] != BS_FREE) | err_pi_r
                | gq_valid | ov | va_valid | vb_valid | vw_valid;
    // 没有待出的东西：两套边缓冲都空闲、工作队列 / 记录 FIFO 空、生成器空闲、
    // m_valid = 0；收顶点的三级输入流水也空了（新增的拍数算在这里）。
    // 不看 cap_open 与 pi_cnt（面片信息可以提前躺着）。
    assign quiet = (bank_state[0] == BS_FREE) && (bank_state[1] == BS_FREE)
                 && (wq_cnt == '0) && (rf_cnt == '0) && (g_state == G_IDLE)
                 && !gq_valid && !m_valid && !va_valid && !vb_valid && !vw_valid;
    assign err_pi = err_pi_r;

    // synthesis translate_off
    always_ff @(posedge clk) begin
        if (!rst) begin
            if (v_xfer && !v_start && !cap_open) begin
                $display("EDGE_CAPTURE_BAD_STREAM pid=%0d ju=%0d jv=%0d",
                         v_pid, v_ju, v_jv);
                $fatal(1);
            end
            if (v_xfer && v_start && cap_open) begin
                $display("EDGE_CAPTURE_BAD_SPLIT pid=%0d ju=%0d jv=%0d",
                         v_pid, v_ju, v_jv);
                $fatal(1);
            end
            if ((g_state == G_BANK_PRE || g_state == G_BANK_PIECE ||
                 g_state == G_BANK_VERT || g_state == G_BANK_DONE) &&
                (op_pid != cur_pid)) begin
                $display("EDGE_CAPTURE_PID bank=%0d cur=%0d", op_pid, cur_pid);
                $fatal(1);
            end
            if (wq_push && (wq_cnt == (WQW+1)'(WQ))) begin
                $display("EDGE_CAPTURE_WQ_OVERFLOW cnt=%0d", wq_cnt);
                $fatal(1);
            end
            if (push_fl && v_xfer) begin
                $display("EDGE_CAPTURE_FLUSH_WITH_VERTEX pid=%0d", v_pid);
                $fatal(1);
            end
        end
    end
    // synthesis translate_on

endmodule
`default_nettype wire
