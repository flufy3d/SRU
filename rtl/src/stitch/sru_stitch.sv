`default_nettype none
// 缝合单元顶层：面片信息 + 顶点流 → 这一帧的缝合三角形流（固定拓扑的退化四边形）。
//
// 结构（已定，本文件只做连接与调度，三块的逻辑不在里重写）：
//
//   sru_edge_capture ──PIECE / PATCH_DONE 事件──► sru_stitch_dir ──配对──► 配对 FIFO ──► sru_stitch_pair
//          └──顶点记录──► 顶点存储器（坐标 / 属性两块，同一个写口）◄──读口── 输出级（三个顶点）
//                                                        ▲
//                                                        └──80 位坐标读口── sru_stitch_pair
//
// 两件事分开做（2026-11-23）：登记与配对不再互相阻塞。
//
//   登记（顶层状态机，逐条处理 sru_edge_capture 的输出）：
//     1. PIECE 事件送 sru_stitch_dir；
//     2. 收它的输出：配对记录压进配对 FIFO（深度 PDEPTH，默认 64；一条边上同时最多挂
//        12 片，一个事件最多 12 条配对），直到收到应答；
//     3. 应答 stored = 1：把紧跟的 n + 1 条顶点记录写进两块存储器的 slot × 17 + t；
//        stored = 0：这些顶点记录读掉不存；
//     4. 最后一条顶点记录收进 cap_wr_* 寄存器、状态机就回 IDLE 取下一条事件（存储器在
//        下一拍写）。PATCH_DONE 事件送给目录、等应答就把槽放回空闲表。
//
//   配对（后台，由下面的「后台配对链」一段驱动）：配对 FIFO → sru_stitch_pair → 输出级
//     一直做到 FIFO 里没有已提交的配对为止，和下面的事件登记、查询并行。每个三角形
//     （三个地址）依次读属性存储器的三个顶点，拼成一条输出。配对出三角形的顺序仍是
//     FIFO 顺序（= 事件顺序、事件内配对顺序），所以三角形流的顺序不变。
//
// 提交指针（pairq_cmt）：一条 PIECE 事件的配对在 T_EV 时就进了 FIFO，但它的 b 侧顶点要到
//   T_VERT 才写进存储器。FIFO 记「已提交条数」：一条事件的配对要等它的顶点记录全部写完
//   （最后一条记录打进 cap_wr_* 寄存器的下一拍 = cap_wr_v，存储器在这一拍写）才计入，
//   之前配对单元取不走。所以配对单元读到的每个顶点都已经在存储器里，写顶点一定先于读它。
//
// 借位保护（槽被重用）：
//   后台还没做完的配对引用着两个槽的顶点；PATCH_DONE 会把槽放回空闲表，之后的 PIECE 可能
//   分到同一个槽并覆盖顶点。利用空闲表是先进先出（分配取表头、释放追加到表尾）：一个槽在
//   时刻 T 被释放后，要先经过 nfree(T) 次分配（T 时刻空闲表里的槽数）才会被重新分到——
//   释放只追加到这个槽后面，不插队。
//   参数 REUSE_GUARD（默认 256），维护 alloc_since_empty：后台配对链完全空（FIFO 空、没有
//   一对在出、输出级空）时清 0，每次目录应答 stored = 1 加 1。当
//   alloc_since_empty >= REUSE_GUARD，或者最近一次应答的 m_nfree < REUSE_GUARD 时，**不取**
//   下一条 PIECE / PATCH_DONE 事件，等后台配对链完全空（退回原来的串行行为）。顶层的
//   T_GUARD 就是这段等待。
//   为什么严格成立：
//     (a) 放进 FIFO 的配对在它引用的两个槽被释放之前就已经全部产生（目录要等这条边上
//         count 个面片都 PATCH_DONE 才释放槽，而配对只在边还没释放、下一个 PIECE 到达时
//         产生），所以「引用了这个槽的配对」都在释放之前进了 FIFO；
//     (b) 规则在取**每一条**事件（PIECE 与 PATCH_DONE）之前都检查：上一条应答的 m_nfree
//         >= REUSE_GUARD 才继续，而两次事件之间 nfree 不变，所以一个「窗口」（两次链空之间）
//         里每条事件开始时 nfree >= REUSE_GUARD；PATCH_DONE 只增加 nfree，所以它释放的
//         第一个槽的复用距离 nfree(T) >= REUSE_GUARD + 1；
//     (c) 同一个窗口里分配次数到 REUSE_GUARD 就停、等链空（分配让 nfree 减 1，减到
//         REUSE_GUARD 以下的那一次之后立刻停），所以释放之后最多还剩 REUSE_GUARD 次分配，
//         小于复用距离：这个槽在链空之前不会被重新分到；
//     (d) 链空意味着之前进 FIFO 的配对（含引用这个槽的）都做完了，之后重用才安全。
//     若链空时 nfree 已经 < REUSE_GUARD（槽快用光），规则让每条事件都等一次链空，回到完全
//     串行的行为，这时更不会重叠。
//   仿真断言（synthesis translate_off）：写顶点记录那一拍，目标槽不在任何**已提交**、
//   还没做完的配对（FIFO 里的、正在配对的）的 a / b 槽里，也不在输出级正在拼的那个三角形
//   的三个地址所在槽（= 正在配对的 a / b 槽）里，违反就 $error。当前事件自己的配对在 FIFO
//   里但还没提交（它们的 b 槽就是这个槽），按定义还没被取走，断言跳过它们。
//
// 顶点存储器（同步读、单写口、无初值；两块在同一个写口同时写）：
//   坐标存储器 coord_mem  SLOTS*17 × 80   位 {iy, ix, y, x}，给 sru_stitch_pair 的 vm_* 读口，
//                                          读延迟 2 拍（发出、等 1 拍、取数，与它要求一致）
//   属性存储器 attr_mem   SLOTS*17 × 221  位 整条顶点记录（与 sru_edge_capture 的 m_vtx 同排法），
//                                          给输出级读三个顶点、也给查询口读一个顶点，读延迟 1 拍
//   SLOTS = 2048 时：34816 项，80 + 221 = 301 位/项，合计 10 479 616 位（约 10.5 Mb）。
//   注意 sru_stitch_dir 的配对记录里槽基地址只有 15 位（槽号 × 17），它能寻址的槽号
//   上限是 1927（1927 × 17 = 32759）。所以顶点存储器按 SLOTS 个槽建，目录只接
//   DIR_SLOTS = min(SLOTS, 1927) 个槽（默认 SLOTS = 2048 → DIR_SLOTS = 1927）：
//   目录分配到 1927 号槽为止，不会截断地址；多出来的 121 个槽目录用不到（存储器仍
//   按 SLOTS 建）。四个机位实测峰值 126 槽，离上限很远。
//
// 查询口（给位移后公共边的属主复制用；定义逐项照 `sru/core/owner_stream.py::edge_lookups`）：
//   oq_* 送一个接口片的描述符（边号、E、num0、flip、n，与 PIECE 事件同含义）。收下后给
//   目录发一条 QUERY 事件（s_ev = 3、s_key = 边号），把目录按到达顺序给出的这条边上的
//   全部接口片（含同一个面片先到的子片，最多 12 片）收进本层的小表，然后对规范方向上
//   的 t = 0..n 逐条给出应答：
//     n0  = flip ? 2^E - (num0 + n) : num0，num = n0 + t
//     num == 0 或 num == 2^E：笼顶点，hit = 0（归角点表，不查）
//     否则按到达顺序扫小表里的 q（0 基下标 i = 0..k-1）。收列表时就把每条化成
//     num 空间里的一个闭区间与一个对齐掩码（与原来的 off 判据逐位等价）：
//       e_q >= E：lo = n0_q，hi = n0_q + n_q，掩码 0，下标 = (num - lo) << (e_q - E)
//       e_q <  E：lo = n0_q << sh，hi = (n0_q + n_q) << sh，掩码 2^sh - 1，
//                 下标 = (num - lo) >> sh，sh = E - e_q
//     收列表时就把每条化成 num 空间里的一个闭区间与一个对齐掩码（与原来的 off 判据
//     逐位等价）；16 项里第一条 lo <= num <= hi 且 (num & 掩码) == 0 的即命中，读属性
//     存储器，输出那条记录的 x / y / d / dvalid，hit = 1，不再看后面的 q。
//   应答是一条每拍一条的流水：对 t = 0, 1, …, n 每拍推进一个，各拍依次过
//   算 num 与笼顶点判断 → 16 项并行比较 → 优先编码取到达顺序最靠前的命中项 →
//   16 选 1 取它的参数（并换到片的参数空间）→ 减起点 → 移位 → 加基地址 →
//   读属性存储器 → 输出寄存器；相邻的 t 在这些级里重叠。命中 / 未命中 / 笼顶点
//   走同一条流水，只有读不读存储器不同。从推进 t 那一拍到 or_valid 共 9 拍。
//   响应口 or_* 一条应答一拍（valid 拉高后保持到握手、数据不变；valid 不组合依赖 ready）。
//   or_last 在 t = n 那条上为高。没有命中时 or_x / or_y / or_d / or_dvalid 全 0。
//   oq_ready 只在「这个子片可以查」时为高：顶层状态机 IDLE、没有待处理的 frame_start、
//   目录不忙、截取单元没有待出的东西（sru_edge_capture 的 quiet：两套边缓冲都空闲、工作
//   队列空、记录 FIFO 空、生成器空闲、m_valid = 0），并且最后一条顶点记录已经真正写进
//   存储器（vtx_wr_pend：cap_wr_v 那一拍已过）。**不看**配对 FIFO、配对单元、输出级：
//   之前到达的接口片只要登记进目录、顶点写进存储器就可以查，配对还在后台做不妨碍。
//   **不看**截取单元的 busy（它包含 cap_open 与面片信息 FIFO 非空，帧中间几乎不会落下，
//   那样第二个子片就永远查不了）。
//   收下查询后 busy 一直为高，直到最后一条应答被收走；查询期间不取截取单元的记录
//   （cap_m_ready 压住），被剔除面片自己生成的 PATCH_DONE 会等到查询结束再送出。
//   查询只用移位、加法、减法、按位与：没有除法器，也没有乘法器。
//   一条边上最多同时挂 12 片，小表按 16 项建（QDEPTH，多出的部分是设计错误，断言会抓）。
//
// 属性存储器读口的仲裁（输出级与查询会同时要读）：**输出级优先，查询让一拍**。
//   理由：(1) 输出级每个三角形固定读三个顶点（O_RD0 / O_RD1 / O_RD2 各一拍），是给填充路
//   供三角形的连续流，让它保持原来的 3 拍节奏，不增状态、不增数据通路；(2) 查询的读
//   只占流水一级，被挡一拍就让整条流水停一拍，下一拍用同一个寄存器地址重发，不会取错拍、
//   不会乱序；(3) 查询是每拍一条，让的那一拍只是延迟，不减少吞吐。
//   输出级每一对还要读两次 b 片的头两个顶点（见下面输出记录一段），这两次读优先级更高
//   （它们发生在配对单元出第一个三角形之前，不会挡三角形）。
//   coord_mem 只有配对单元读，不参与仲裁。
//
// 拍数（无下游反压；k = 这条边上已缓冲的接口片数）：
//   收查询 1 + QUERY 事件握手 1 + 目录处理（4 + 2k，见 sru_stitch_dir.sv）
//   + 9（流水充满）+ n（其余应答，每拍一条；最后一条的握手在同一拍里完成）。
//   即一次查询固定部分约 15 + 2k + n 拍（旧实现是 6 + 2k + Σ(s_t + 1 + 2*hit_t)）。
//   查询命中要读属性存储器的那一拍如果碰上输出级的读（三角形三顶点或 b 片头两个顶点），
//   整条流水停一拍再重发同一个地址。
// 实测（2026-11-23，Questa 2024.1，bp = 50，800x600）：单路胸像整帧 46 528 条查询，
//   每条 19.26 拍（旧实现 20.72 拍）；整帧拍数与各段数字见本次提交说明。
//
// 输出记录（与 sru_quad_front 的微四边形流同格式，角点 k 在 [k*W +: W]）：
//   角点顺序 {apex, a, b, apex}；keep = 三个顶点的 dvalid 都为真；
//   pid = **正在处理的面片**的原始面片号：配对里 b 是新到的接口片，所以恒取 b_orig。
//   跨面片的配对（a_orig != b_orig，只出现在面片边界上）里，来自 a（先到一侧）的顶点
//   落在公共边上，它的 u、v 不用存储器里的值，换算到 b 的参数空间
//   （与 `sru.core.stitch.retarget_to_current` 逐位相同）：
//     t     = 顶点地址 - a 的槽基地址（0..16，a 的顶点按规范方向存）
//     canon = a_flip ? 65536 - ((a_num0 + a_n - t) << (16 - a_e))
//                    : (a_num0 + t) << (16 - a_e)            规范方向上的沿边参数，Q16
//     own   = b_flip ? 65536 - canon : canon                  b 自己方向上的沿边参数
//     b 是 u 边：(u, v) = (b 的固定坐标, own)；v 边：(u, v) = (own, b 的固定坐标)
//   b 是哪种边、固定坐标是多少，从 b 自己的头两个顶点看：u 相同就是 u 边，固定坐标就是
//   这个 u（0 或 65536）；否则是 v 边，固定坐标是 v。配对在后台做，"正在处理的接口片"
//   的寄存器早被后面的事件覆盖了，所以**每取一对时**从属性存储器读 b 片槽里的头两个
//   顶点锁存（提交指针保证它们已经写进去；这两拍被 pair_m_ready 挡住，配对单元还没出
//   三角形）。片内拆分线的配对两侧同属一个面片，不换算。
//   E 相等时哪一侧算细侧（只影响三角形怎么连，不影响 pid）：边目录（kind 0）按先到
//   （a_first=1），线目录（kind 1）按 a 的 hi 为真。
//   local = 配对的 local；corner / pad 单独给端口（pad 恒 1）。
//
// frame_start（单拍）：给目录发 FRAME_START 事件并等它完成；期间不收别的。上一帧的配对
// 不能丢，所以**后台配对链空了才发**（frame_req 一直压着 cap_m_ready，等 bg_empty）。
// 状态输出（给测试平台统计用，不参与数据通路）：
//   st_pairs  从应答累计的配对数；st_slots  应答里见过的最小空闲槽数对应的占用峰值；
//   st_frame  FRAME_START 应答那一拍。
//
// busy：截取单元 busy、目录 busy、本层状态机非 IDLE、frame_req、后台配对链非空（配对
//   FIFO 非空、有一对在出、输出级有记录），全部或起来。帧结束的判断靠它。
// 错误标志（粘滞）：目录的 err_full / err_lines（来自应答）、截取单元的 err_pi、
//   配对 FIFO 溢出 err_pairq。err_pairq 置位时那一条配对不存（设计错误：收 PIECE 之前
//   先预留 12 个空位，PDEPTH 默认 64 覆盖最坏情况）。
//
// 同步高有效复位；没有上电初值；valid 不组合依赖同一通道的 ready；没有除法器；
// 本层没有乘法器（槽号乘 17 用移位加）。

module sru_stitch #(
    parameter int SLOTS       = 2048,   // 顶点存储器槽数（每槽 17 项）
    parameter int PDEPTH      = 64,     // 配对 FIFO 深度（收 PIECE 前预留 12 个空位）
    parameter int REUSE_GUARD = 256,    // 槽重用保护的分配次数门限（见模块头）
    parameter int PIQ    = 64,      // sru_edge_capture 的面片信息 FIFO 深度
    parameter int EIDW   = 16,      // sru_stitch_dir 的边号位宽
    parameter int LINES  = 16,      // sru_stitch_dir 的线目录项数
    localparam int EVW   = 152,     // 事件位宽（同 sru_edge_capture / sru_stitch_dir）
    localparam int VW    = 221,     // 顶点记录位宽（同 sru_edge_capture）
    localparam int AW    = $clog2(SLOTS * 17),   // 顶点存储器地址位宽
    localparam int SLOTW = $clog2(SLOTS),
    // sru_stitch_dir 的配对记录里槽基地址只有 15 位（槽号 × 17），所以它能寻址的槽号
    // 上限是 1927（1927 × 17 = 32759）。顶点存储器仍有 SLOTS 个槽，目录只用前
    // DIR_SLOTS 个（超过 1927 时后面的槽目录分配不到，见模块头）。
    localparam int DIR_SLOTS = (SLOTS < 1927) ? SLOTS : 1927,
    localparam int DIRW  = $clog2(DIR_SLOTS),
    localparam int PQW   = $clog2(PDEPTH)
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
    input  wire logic            pi_culled,  // 1 = 上游已知这个面片被剔除（见 sru_edge_capture）
    // 顶点流：与送进微四边形组装单元的同一路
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
    input  wire logic            frame_start, // 单拍：这一帧开始（给目录发 FRAME_START）
    // 查询口：一个接口片（描述符同 PIECE 事件：边号、E、num0、flip、n）→ n + 1 条应答
    input  wire logic            oq_valid,
    output logic                 oq_ready,
    input  wire logic [15:0]     oq_eid,
    input  wire logic [4:0]      oq_e,
    input  wire logic [12:0]     oq_num0,
    input  wire logic            oq_flip,
    input  wire logic [5:0]      oq_n,
    output logic                 or_valid,
    input  wire logic            or_ready,
    output logic [4:0]           or_t,        // 规范方向上的序号 0..n
    output logic                 or_hit,
    output logic signed [19:0]   or_x, or_y,
    output logic [27:0]          or_d,
    output logic                 or_dvalid,
    output logic                 or_last,     // t = n 那条为高
    output logic                 busy,
    // 输出流：每个缝合三角形一条（固定拓扑的退化四边形）
    output logic                 m_valid,
    input  wire logic            m_ready,
    output logic                 m_keep,
    output logic [4*20-1:0]      m_x,         // 角点 k 在 [k*20 +: 20]，Q4 有符号
    output logic [4*20-1:0]      m_y,
    output logic [4*28-1:0]      m_d,         // Q16，同顶点记录
    output logic [4*32-1:0]      m_u,         // 同顶点记录
    output logic [4*32-1:0]      m_v,
    output logic [4*48-1:0]      m_ext,       // 法线 {nz, ny, nx}，各 16 位有符号 Q1.14
    output logic [13:0]          m_pid,       // 正在处理的面片（配对里新到的一侧）的原始面片号
    output logic [7:0]           m_local,     // 配对的 local
    output logic                 m_corner,    // 末端角落三角形
    output logic                 m_pad,       // 恒 1（同金模型的 qpad）
    // 错误（粘滞）
    output logic                 err_full,    // 目录：槽用光
    output logic                 err_lines,   // 目录：线目录满
    output logic                 err_pi,      // 截取单元：面片信息 FIFO 取空还没匹配到
    output logic                 err_pairq,   // 配对 FIFO 溢出（设计错误）
    // 状态（给测试平台统计；不参与数据通路）
    output logic [31:0]          st_pairs,    // 累计配对数（来自应答）
    output logic [SLOTW:0]       st_slots,    // 应答里见到的占用峰值（DIR_SLOTS - 最小 nfree）
    output logic                 st_frame     // FRAME_START 应答那一拍
);

    // ---------------------------------------------------------------- 位宽与字段位置

    // m_event 的字段位置（与 sru_edge_capture 的 EV_* 逐位相同）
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

    // 顶点记录的字段位置：{dvalid, n(48), v(32), u(32), d(28), iy(20), ix(20), y(20), x(20)}
    localparam int VX_X_LSB      = 0;
    localparam int VX_Y_LSB      = 20;
    localparam int VX_D_LSB      = 80;
    localparam int VX_U_LSB      = 108;
    localparam int VX_V_LSB      = 140;
    localparam int VX_N_LSB      = 172;
    localparam int VX_DVALID_LSB = 220;

    localparam int NW    = 6;              // 段数（同 sru_stitch_pair）
    localparam int NUMW  = 13;             // num0
    localparam int EW    = 14;             // 幂次 E

    localparam logic [1:0]
        EV_PIECE      = 2'd0,
        EV_PATCH_DONE = 2'd1,
        EV_FRAME      = 2'd2,
        EV_QUERY      = 2'd3;

    localparam logic [1:0]
        REC_PIECE  = 2'd0,      // sru_edge_capture 的 m_rec
        REC_VERT   = 2'd1,
        REC_PATCHD = 2'd2;

    // ---------------------------------------------------------------- 顶层状态机 / 输出级的寄存器

    localparam logic [2:0]
        T_IDLE = 3'd0,      // 等截取单元的下一条记录 / frame_start / 查询
        T_FRAME = 3'd1,     // 给目录发 FRAME_START，等应答
        T_EV   = 3'd2,      // 给目录发当前事件，收配对 + 应答
        T_VERT = 3'd3,      // 收 n + 1 条顶点记录（写或丢）
        T_GUARD= 3'd4,      // 借位保护：等后台配对链空（退回串行），见模块头
        T_QEV  = 3'd5,      // 给目录发 QUERY 事件
        T_QCOLL= 3'd6,      // 收 QUERY 的接口片列表 + 应答
        T_QSCAN= 3'd7;      // 逐条算应答（扫表 + 命中时读属性存储器）

    logic [2:0]       t_state;

    logic             frame_req;        // 收到 frame_start，还没处理完
    logic             st_frame_r;
    logic [EVW-1:0]   dir_ev_r;         // 送给目录的当前事件
    logic             dir_valid_r;
    logic [6:0]       vert_need;        // n + 1
    logic [6:0]       vert_cnt;
    logic             stored_r;
    logic [DIRW-1:0]  slot_r;
    logic             pair_active;      // 已取出一对，结束记录还没收到
    logic             cap_wr_last;      // 最后一条顶点记录这一拍写进存储器（与 cap_wr_v 同拍）
    logic [13:0]      cur_a_orig, cur_b_orig;
    // 当前这一对里 a（先到一侧）的描述符与 b 的方向位：换算 a 侧顶点的 u、v 用
    logic [14:0]      cur_a_base;
    logic [14:0]      cur_b_base;       // b 的槽基地址（仿真断言用）
    logic [NW-1:0]    cur_a_n;
    logic [NUMW-1:0]  cur_a_num0;
    logic [4:0]       cur_a_e;
    logic             cur_a_flip, cur_b_flip;
    // 正在处理的接口片（b）是哪种边、固定坐标：从 b 自己的头两个顶点得到。
    // 配对在后台做，b 片的"当前事件"寄存器早被后面的事件覆盖了，所以每取一对时从属性
    // 存储器读 b 片槽里的头两个顶点（提交指针保证它们已经写进去了），锁存在下面两个寄存器。
    logic [31:0]      cur_b_fix;
    logic             cur_b_is_u;
    logic             bside_v;          // 正在取 b 片的头两个顶点
    logic             bside_cnt;

    // 借位保护（见模块头）：alloc_since_empty 与最近一次应答的 nfree
    localparam int AGW = $clog2(REUSE_GUARD + 1) + 1;
    // REUSE_GUARD 超过目录槽数时，nfree 永远小于门限（退化成完全串行），用常数代替比较
    localparam bit GUARD_FITS = (REUSE_GUARD <= DIR_SLOTS);
    logic [AGW-1:0]   alloc_since_empty;
    logic [DIRW:0]    last_nfree_r;
    logic             vtx_wr_pend;      // 最后一条顶点记录还没写进存储器

    // 输出级
    localparam logic [2:0]
        O_IDLE = 3'd0,
        O_RD0  = 3'd1,      // 发 apex 的属性读
        O_RD1  = 3'd2,      // 收 apex，发 a 的读
        O_RD2  = 3'd3,      // 收 a，发 b 的读
        O_RD3  = 3'd4,      // 收 b，拼输出
        O_OUT  = 3'd5;      // 输出寄存器在等 m_ready

    logic [2:0]       o_state;
    logic [AW-1:0]    tri_apex_r, tri_a_r, tri_b_r;
    logic [7:0]       tri_local_r;
    logic             tri_corner_r;
    logic [VW-1:0]    v_apex_r, v_a_r;
    // 三个顶点（apex / a / b）各自：是不是 a 侧的、在 a 的槽里的下标、换算出的沿边参数
    logic [2:0]       tri_on_a_r;
    logic [4:0]       tri_t_r [3];
    logic [16:0]      tri_own_r [3];

    logic             o_valid;
    logic             o_keep;
    logic [4*20-1:0]  o_x, o_y;
    logic [4*28-1:0]  o_d;
    logic [4*32-1:0]  o_u, o_v;
    logic [4*48-1:0]  o_n;
    logic [13:0]      o_pid;
    logic [7:0]       o_local;
    logic             o_corner;

    // 错误与状态
    logic             err_full_r, err_lines_r, err_pairq_r;
    logic [31:0]      st_pairs_r;
    logic [DIRW:0]    min_nfree_r;

    // ---------------------------------------------------------------- 查询口
    // 一条边上最多同时挂 12 片；小表按 16 项建。
    localparam int QDEPTH = 16;
    localparam int QW     = $clog2(QDEPTH);

    logic [4:0]       q_e_r;
    logic [5:0]       q_n_r;
    logic [14:0]      q_n0_r;       // 规范方向上的起点（同 _pair_stats 的 n0）
    logic [5:0]       q_t_r;        // 下一拍推进的 t
    logic [5:0]       q_num_r;      // 目录给出的片数 k
    logic [QW-1:0]    q_wp;         // 小表写指针
    logic             q_issue_done; // t = n 已经推进去了

    // 小表：每片存收列表时就算好的量（q_e_r 在一次查询里不变）：num 空间里的闭区间、
    // 对齐掩码、下标用到的起点 / 两个移位量与槽基地址。比较级只做 16 项 20 位比较。
    // 下标 = ((e_up ? num << ish : num) - n0) >> post。
    logic [14:0]      q_base_mem [0:QDEPTH-1];
    logic [19:0]      q_lo_mem   [0:QDEPTH-1];      // num 的下界
    logic [19:0]      q_hi_mem   [0:QDEPTH-1];      // num 的上界
    logic [19:0]      q_msk_mem  [0:QDEPTH-1];      // num 的对齐掩码
    logic [19:0]      q_n0_mem   [0:QDEPTH-1];      // 命中的下标 = (num<<ish - n0) >> post
    logic [4:0]       q_ish_mem  [0:QDEPTH-1];
    logic [4:0]       q_post_mem [0:QDEPTH-1];
    logic             q_up_mem   [0:QDEPTH-1];

    // 收列表的一拍延迟：握手那拍只锁原始字段，下一拍算好写进小表。应答（dir_m_rec = 1）
    // 一定在最后一片之后另一次握手才来，所以开始扫描时最后一片已经写完。
    logic             qw_v;
    logic [QW-1:0]    qw_wp;
    logic [14:0]      qw_base;
    logic [5:0]       qw_n;
    logic [12:0]      qw_num0;
    logic [4:0]       qw_e;
    logic             qw_flip;

    // 应答流水（每拍一条）：t = 0..n 每拍推进一个，已推进的 t 在流水里重叠。
    //   级 1  算 num 与笼顶点判断
    //   级 2  16 项并行比较（lo <= num <= hi 且 (num & 掩码) == 0）
    //   级 3  优先编码取到达顺序最靠前的命中项（小表下标最小）
    //   级 4  16 选 1 取它的参数，并把 num 换到片的参数空间（左移）
    //   级 5  减起点
    //   级 6  右移成片内下标
    //   级 7  加槽基地址（属性存储器的读地址来自这个寄存器）
    //   级 8  属性存储器读回来的那一拍
    //   下一拍进输出寄存器。从推进 t 那一拍到 or_valid 共 9 拍。
    logic             p1_v;
    logic [5:0]       p1_t;
    logic [19:0]      p1_num;
    logic             p1_cage, p1_last;

    logic             p2_v;
    logic [5:0]       p2_t;
    logic [19:0]      p2_num;
    logic             p2_last;
    logic [QDEPTH-1:0] p2_m;

    logic             p3_v;
    logic [5:0]       p3_t;
    logic [19:0]      p3_num;
    logic             p3_last, p3_hit;
    logic [3:0]       p3_sel;

    logic             p4_v;
    logic [5:0]       p4_t;
    logic             p4_last, p4_hit;
    logic [19:0]      p4_nsh;
    logic [19:0]      p4_n0;
    logic [4:0]       p4_post;
    logic [14:0]      p4_base;

    logic             p5_v;
    logic [5:0]       p5_t;
    logic             p5_last, p5_hit;
    logic [19:0]      p5_off;
    logic [4:0]       p5_post;
    logic [14:0]      p5_base;

    logic             p6_v;
    logic [5:0]       p6_t;
    logic             p6_last, p6_hit;
    logic [19:0]      p6_idx;
    logic [14:0]      p6_base;

    logic             p7_v;
    logic [5:0]       p7_t;
    logic             p7_last, p7_hit;
    logic [AW-1:0]    p7_ra;

    logic             p8_v;
    logic [5:0]       p8_t;
    logic             p8_last, p8_hit;
    // p8 这一拍的读数据备份：流水停住时 attr_q 可能被输出级的读覆盖，
    // 停的第一拍把数据抄到这几个寄存器，之后用备份，不重抄。
    logic             p8_data_v;
    logic [19:0]      p8_x, p8_y;
    logic [27:0]      p8_d;
    logic             p8_dvalid;

    logic             or_valid_r, or_hit_r, or_dvalid_r, or_last_r;
    logic [4:0]       or_t_r;
    logic signed [19:0] or_x_r, or_y_r;
    logic [27:0]      or_d_r;

    // ---------------------------------------------------------------- 截取单元

    logic             cap_m_valid;
    logic             cap_m_ready;
    logic [1:0]       cap_m_rec;
    logic [EVW-1:0]   cap_m_event;
    logic [4:0]       cap_m_t;
    logic [VW-1:0]    cap_m_vtx;
    logic             cap_busy;
    logic             cap_quiet;
    logic             cap_err_pi;

    sru_edge_capture #(.PIQ(PIQ)) u_cap (
        .clk      (clk),
        .rst      (rst),
        .pi_valid (pi_valid),
        .pi_ready (pi_ready),
        .pi_pid   (pi_pid),
        .pi_eid   (pi_eid),
        .pi_flip  (pi_flip),
        .pi_count (pi_count),
        .pi_culled(pi_culled),
        .v_valid  (v_valid),
        .v_ready  (v_ready),
        .v_pid    (v_pid),
        .v_ku     (v_ku),
        .v_kv     (v_kv),
        .v_su     (v_su),
        .v_sv     (v_sv),
        .v_iu     (v_iu),
        .v_iv     (v_iv),
        .v_ju     (v_ju),
        .v_jv     (v_jv),
        .v_x      (v_x),
        .v_y      (v_y),
        .v_d      (v_d),
        .v_dvalid (v_dvalid),
        .v_n      (v_n),
        .flush    (flush),
        .busy     (cap_busy),
        .quiet    (cap_quiet),
        .m_valid  (cap_m_valid),
        .m_ready  (cap_m_ready),
        .m_rec    (cap_m_rec),
        .m_event  (cap_m_event),
        .m_t      (cap_m_t),
        .m_vtx    (cap_m_vtx),
        .err_pi   (cap_err_pi)
    );

    // ---------------------------------------------------------------- 目录

    logic             dir_s_valid;
    logic             dir_s_ready;
    logic [1:0]       dir_s_ev;
    logic             dir_s_kind;
    logic [20:0]      dir_s_key;
    logic [13:0]      dir_s_orig;
    logic             dir_s_hi;
    logic [2:0]       dir_s_count;
    logic [5:0]       dir_s_n;
    logic [12:0]      dir_s_num0;
    logic [13:0]      dir_s_e;
    logic             dir_s_flip;
    logic [15:0]      dir_s_key0, dir_s_key1, dir_s_key2, dir_s_key3;
    logic [2:0]       dir_s_count0, dir_s_count1, dir_s_count2, dir_s_count3;

    logic             dir_m_valid;
    logic             dir_m_ready;
    logic             dir_m_rec;
    logic [14:0]      dir_m_a_base, dir_m_b_base;
    logic [5:0]       dir_m_a_n, dir_m_b_n;
    logic [12:0]      dir_m_a_num0, dir_m_b_num0;
    logic [13:0]      dir_m_a_e, dir_m_b_e;
    logic             dir_m_a_flip, dir_m_b_flip, dir_m_a_first;
    logic [13:0]      dir_m_a_orig, dir_m_b_orig;
    logic [1:0]       dir_m_ev;
    logic             dir_m_stored;
    logic [DIRW-1:0]  dir_m_slot;
    logic [DIRW:0]    dir_m_npairs;
    logic [DIRW:0]    dir_m_nfree;
    logic             dir_m_err_full, dir_m_err_lines;
    logic             dir_busy;

    sru_stitch_dir #(
        .SLOTS(DIR_SLOTS), .EIDW(EIDW), .LINES(LINES)
    ) u_dir (
        .clk         (clk),
        .rst         (rst),
        .s_valid     (dir_s_valid),
        .s_ready     (dir_s_ready),
        .s_ev        (dir_s_ev),
        .s_kind      (dir_s_kind),
        .s_key       (dir_s_key),
        .s_orig      (dir_s_orig),
        .s_hi        (dir_s_hi),
        .s_count     (dir_s_count),
        .s_n         (dir_s_n),
        .s_num0      (dir_s_num0),
        .s_e         (dir_s_e),
        .s_flip      (dir_s_flip),
        .s_key0      (dir_s_key0),
        .s_key1      (dir_s_key1),
        .s_key2      (dir_s_key2),
        .s_key3      (dir_s_key3),
        .s_count0    (dir_s_count0),
        .s_count1    (dir_s_count1),
        .s_count2    (dir_s_count2),
        .s_count3    (dir_s_count3),
        .m_valid     (dir_m_valid),
        .m_ready     (dir_m_ready),
        .m_rec       (dir_m_rec),
        .m_a_base    (dir_m_a_base),
        .m_b_base    (dir_m_b_base),
        .m_a_n       (dir_m_a_n),
        .m_b_n       (dir_m_b_n),
        .m_a_num0    (dir_m_a_num0),
        .m_b_num0    (dir_m_b_num0),
        .m_a_e       (dir_m_a_e),
        .m_b_e       (dir_m_b_e),
        .m_a_flip    (dir_m_a_flip),
        .m_b_flip    (dir_m_b_flip),
        .m_a_first   (dir_m_a_first),
        .m_a_orig    (dir_m_a_orig),
        .m_b_orig    (dir_m_b_orig),
        .m_ev        (dir_m_ev),
        .m_stored    (dir_m_stored),
        .m_slot      (dir_m_slot),
        .m_npairs    (dir_m_npairs),
        .m_nfree     (dir_m_nfree),
        .m_err_full  (dir_m_err_full),
        .m_err_lines (dir_m_err_lines),
        .busy        (dir_busy)
    );

    // 送给目录的当前事件（PIECE / PATCH_DONE 来自截取单元，FRAME_START 由 frame_start 装）
    assign dir_s_valid   = dir_valid_r;
    assign dir_s_ev      = dir_ev_r[EV_EV_LSB      +: 2];
    assign dir_s_kind    = dir_ev_r[EV_KIND_LSB    +: 1];
    assign dir_s_key     = dir_ev_r[EV_KEY_LSB     +: 21];
    assign dir_s_orig    = dir_ev_r[EV_ORIG_LSB    +: 14];
    assign dir_s_hi      = dir_ev_r[EV_HI_LSB      +: 1];
    assign dir_s_count   = dir_ev_r[EV_COUNT_LSB   +: 3];
    assign dir_s_n       = dir_ev_r[EV_N_LSB       +: 6];
    assign dir_s_num0    = dir_ev_r[EV_NUM0_LSB    +: 13];
    assign dir_s_e       = dir_ev_r[EV_E_LSB       +: 14];
    assign dir_s_flip    = dir_ev_r[EV_FLIP_LSB    +: 1];
    assign dir_s_key0    = dir_ev_r[EV_KEY0_LSB    +: 16];
    assign dir_s_key1    = dir_ev_r[EV_KEY1_LSB    +: 16];
    assign dir_s_key2    = dir_ev_r[EV_KEY2_LSB    +: 16];
    assign dir_s_key3    = dir_ev_r[EV_KEY3_LSB    +: 16];
    assign dir_s_count0  = dir_ev_r[EV_COUNT0_LSB  +: 3];
    assign dir_s_count1  = dir_ev_r[EV_COUNT1_LSB  +: 3];
    assign dir_s_count2  = dir_ev_r[EV_COUNT2_LSB  +: 3];
    assign dir_s_count3  = dir_ev_r[EV_COUNT3_LSB  +: 3];

    // ---------------------------------------------------------------- 配对 FIFO

    // 一项：dir 的配对字段 + 两侧原始面片号（pid 要用）
    typedef struct packed {
        logic [13:0]     a_orig;
        logic [13:0]     b_orig;
        logic [14:0]     a_base;        // 15 位（槽号 × 17，见模块头的说明）
        logic [14:0]     b_base;
        logic [NW-1:0]   a_n;
        logic [NW-1:0]   b_n;
        logic [NUMW-1:0] a_num0;
        logic [NUMW-1:0] b_num0;
        logic [EW-1:0]   a_e;
        logic [EW-1:0]   b_e;
        logic            a_flip;
        logic            b_flip;
        logic            a_first;
    } pair_t;

    pair_t            pairq_mem [PDEPTH];
    logic [PQW-1:0]   pairq_wp, pairq_rp;
    logic [PQW:0]     pairq_cnt;        // 占用条数
    logic [PQW:0]     pairq_cmt;        // 已提交、还没被取走的条数（提交指针 = rp + cmt）
    logic             pairq_full;
    logic             pairq_push;
    logic             pairq_pop;
    // 一条事件最多 12 条配对：收下一条 PIECE 之前先预留这么多空位
    localparam int    PAIR_MAX  = 12;
    localparam int    PAIR_ROOM = PDEPTH - PAIR_MAX;
    logic [PQW:0]     ev_pairs;         // 正在处理的这条事件已经压进 FIFO 的配对数
    logic [PQW:0]     ev_pairs_r;       // 这条事件最终的配对数（应答时锁下）
    logic             pairq_room;

    assign pairq_full  = (pairq_cnt == (PQW+1)'(PDEPTH));
    assign pairq_room  = (pairq_cnt <= (PQW+1)'(PAIR_ROOM));

    // 后台配对链的状态：完全空 = FIFO 空、没有一对在出、输出级空（busy 与借位保护用）
    wire logic bg_empty = (pairq_cnt == '0) && !pair_active && (o_state == O_IDLE);

    // 目录的输出只有当配对 FIFO 有位置时才收；应答（rec = 1）永远能收。
    // 查询期间（T_QEV / T_QCOLL）目录的配对记录是查询列表，全部收进本层的小表。
    wire logic dir_q_mode = (t_state == T_QEV) || (t_state == T_QCOLL);
    // 查询从发事件到最后一条应答收走的整段时间：这段时间不取截取单元的记录。
    wire logic q_active   = (t_state == T_QEV) || (t_state == T_QCOLL) ||
                            (t_state == T_QSCAN);
    assign dir_m_ready = dir_q_mode ? 1'b1 : (!pairq_full || dir_m_rec);

    wire logic dir_ack  = dir_m_valid && dir_m_ready &&  dir_m_rec;
    wire logic dir_pair = dir_m_valid && dir_m_ready && !dir_m_rec;

    pair_t            pair_in;
    pair_t            pair_head;

    assign pair_in = '{
        a_orig:  dir_m_a_orig,
        b_orig:  dir_m_b_orig,
        a_base:  dir_m_a_base,
        b_base:  dir_m_b_base,
        a_n:     dir_m_a_n,
        b_n:     dir_m_b_n,
        a_num0:  dir_m_a_num0,
        b_num0:  dir_m_b_num0,
        a_e:     dir_m_a_e,
        b_e:     dir_m_b_e,
        a_flip:  dir_m_a_flip,
        b_flip:  dir_m_b_flip,
        a_first: dir_m_a_first
    };

    assign pair_head = pairq_mem[pairq_rp];

    wire logic pairq_err = dir_pair && pairq_full && !dir_q_mode;

    always_ff @(posedge clk) begin
        if (rst) begin
            pairq_wp    <= '0;
            pairq_rp    <= '0;
            pairq_cnt   <= '0;
            pairq_cmt   <= '0;
            ev_pairs    <= '0;
            ev_pairs_r  <= '0;
            err_pairq_r <= 1'b0;
        end else begin
            if (pairq_push) begin
                pairq_mem[pairq_wp] <= pair_in;
                // 深度不必是 2 的幂：显式在 PDEPTH-1 处回绕
                pairq_wp <= (pairq_wp == PQW'(PDEPTH - 1)) ? '0
                                                          : pairq_wp + PQW'(1);
            end
            if (pairq_pop) begin
                pairq_rp <= (pairq_rp == PQW'(PDEPTH - 1)) ? '0
                                                           : pairq_rp + PQW'(1);
            end
            pairq_cnt <= pairq_cnt
                       + (pairq_push ? (PQW+1)'(1) : '0)
                       - (pairq_pop  ? (PQW+1)'(1) : '0);
            // 提交指针：一条事件的配对等它的顶点记录全部写完（cap_wr_last 那一拍）才计入
            pairq_cmt <= pairq_cmt
                       + (cap_wr_last ? ev_pairs_r : '0)
                       - (pairq_pop   ? (PQW+1)'(1) : '0);
            if (pairq_push) ev_pairs <= ev_pairs + (PQW+1)'(1);
            // 应答时锁下这条事件的配对数并清零（下一条事件从 0 开始；查询不经过这里）
            if (dir_ack && !dir_q_mode) begin
                ev_pairs_r <= ev_pairs;
                ev_pairs   <= '0;
            end
            if (pairq_err) err_pairq_r <= 1'b1;
        end
    end

    assign pairq_push = dir_pair && !pairq_full && !dir_q_mode;

    // ---------------------------------------------------------------- 配对单元

    logic             pair_s_valid;
    logic             pair_s_ready;
    logic             pair_m_valid;
    logic             pair_m_ready;
    logic             pair_m_tri;
    logic             pair_m_last;
    logic [AW-1:0]    pair_m_apex, pair_m_a, pair_m_b;
    logic [NW-1:0]    pair_m_local;
    logic             pair_m_corner;
    logic             pair_m_fine_is_a;
    logic             pair_vm_re;
    logic [AW-1:0]    pair_vm_addr;
    logic [79:0]      pair_vm_rdata;

    // 后台配对链：FIFO 里有已提交的配对就一直做，与顶层状态机无关。
    // 未提交的（当前事件顶点还没写完）取不走，见模块头。
    assign pair_s_valid = (pairq_cmt != '0);

    sru_stitch_pair #(.AW(AW), .TW(1)) u_pair (
        .clk         (clk),
        .rst         (rst),
        .s_valid     (pair_s_valid),
        .s_ready     (pair_s_ready),
        .s_tag       (1'b0),
        .s_a_base    (AW'(pair_head.a_base)),
        .s_b_base    (AW'(pair_head.b_base)),
        .s_a_n       (pair_head.a_n),
        .s_b_n       (pair_head.b_n),
        .s_a_num0    (pair_head.a_num0),
        .s_b_num0    (pair_head.b_num0),
        .s_a_e       (pair_head.a_e),
        .s_b_e       (pair_head.b_e),
        .s_a_flip    (pair_head.a_flip),
        .s_b_flip    (pair_head.b_flip),
        .s_a_first   (pair_head.a_first),
        .vm_re       (pair_vm_re),
        .vm_addr     (pair_vm_addr),
        .vm_rdata    (pair_vm_rdata),
        .m_valid     (pair_m_valid),
        .m_ready     (pair_m_ready),
        .m_tag       (),
        .m_tri       (pair_m_tri),
        .m_last      (pair_m_last),
        .m_apex      (pair_m_apex),
        .m_a         (pair_m_a),
        .m_b         (pair_m_b),
        .m_local     (pair_m_local),
        .m_corner    (pair_m_corner),
        .m_fine_is_a (pair_m_fine_is_a)
    );

    assign pairq_pop = (pairq_cmt != '0) && pair_s_ready;

    // ---------------------------------------------------------------- 顶点存储器

    logic [79:0]      coord_mem [SLOTS*17];
    logic [VW-1:0]    attr_mem  [SLOTS*17];

    logic             coord_we;
    logic [AW-1:0]    coord_wa;
    logic [79:0]      coord_wd;

    logic             attr_we;
    logic [AW-1:0]    attr_wa;
    logic [VW-1:0]    attr_wd;

    logic [79:0]      coord_d1, coord_d2;

    logic             attr_re;
    logic [AW-1:0]    attr_ra;
    logic [VW-1:0]    attr_q;

    // 坐标存储器：同步读 + 一级输出寄存器 = 2 拍延迟（sru_stitch_pair 的要求）
    always_ff @(posedge clk) begin
        if (coord_we) coord_mem[coord_wa] <= coord_wd;
        if (pair_vm_re) coord_d1 <= coord_mem[pair_vm_addr];
        coord_d2 <= coord_d1;
    end

    // 属性存储器：同步读 1 拍
    always_ff @(posedge clk) begin
        if (attr_we) attr_mem[attr_wa] <= attr_wd;
        if (attr_re) attr_q <= attr_mem[attr_ra];
    end

    assign pair_vm_rdata = coord_d2;

    // ---------------------------------------------------------------- 查询：收列表的预计算
    // 每片的判据化成 num 空间里的闭区间 + 对齐掩码（与 owner_stream.edge_lookups 的
    // off 判据逐位等价，见模块头）。比较级只看寄存器。

    // 收列表时的预计算（qw_* 是上一拍锁下的原始字段）：
    //   D = max(E, E_q)；e_q >= E 时区间在 num 空间，下标左移 (e_q - E)；
    //   否则把区间按 2^(E-e_q) 放大，下标右移同样的位数。
    wire logic [14:0] qw_two_e = 15'd1 << qw_e;
    wire logic [14:0] qw_sum   = {2'b0, qw_num0} + {9'b0, qw_n};
    wire logic [14:0] qw_n0    = qw_flip ? (qw_two_e - qw_sum) : {2'b0, qw_num0};
    // 金模型的 off 判据（d = max(E, E_q)，off = (num << (d - E)) - (n0_q << (d - E_q))，
    // sh = d - E_q，0 <= off <= n_q << sh 且低 sh 位全 0）化成 num 空间里的闭区间：
    //   E_q >= E：off = (num << she) - n0_q，sh = 0，she = E_q - E
    //             num 在 [ceil(n0_q / 2^she), (n0_q + n_q) >> she]，下标 = (num << she) - n0_q
    //   E_q <  E：off = num - (n0_q << sh)，sh = E - E_q
    //             num 在 [n0_q << sh, (n0_q + n_q) << sh] 且是 2^sh 的倍数，下标 = (num - lo) >> sh
    wire logic [4:0]  qw_d     = (q_e_r > qw_e) ? q_e_r : qw_e;
    wire logic [4:0]  qw_sh    = qw_d - qw_e;
    wire logic [4:0]  qw_she   = qw_d - q_e_r;
    wire logic        qw_up    = (qw_e >= q_e_r);
    wire logic [19:0] qw_n0_20 = {5'b0, qw_n0};
    wire logic [19:0] qw_sum_20 = {5'b0, qw_n0} + {14'b0, qw_n};
    wire logic [19:0] qw_pow   = 20'd1 << qw_she;
    wire logic [19:0] qw_lo_up = (qw_n0_20 + qw_pow - 20'd1) >> qw_she;
    wire logic [19:0] qw_hi_up = qw_sum_20 >> qw_she;
    wire logic [19:0] qw_lo_dn = qw_n0_20 << qw_sh;
    wire logic [19:0] qw_hi_dn = qw_sum_20 << qw_sh;
    wire logic [19:0] qw_lo    = qw_up ? qw_lo_up : qw_lo_dn;
    wire logic [19:0] qw_hi    = qw_up ? qw_hi_up : qw_hi_dn;
    wire logic [19:0] qw_msk   = qw_up ? '0 : ((20'd1 << qw_sh) - 20'd1);
    wire logic [19:0] qw_n0f   = qw_up ? qw_n0_20 : qw_lo_dn;
    wire logic [4:0]  qw_ish   = qw_up ? qw_she : 5'd0;
    wire logic [4:0]  qw_post  = qw_up ? 5'd0 : qw_sh;

    always_ff @(posedge clk) begin
        if (qw_v) begin
            q_base_mem[qw_wp] <= qw_base;
            q_lo_mem[qw_wp]   <= qw_lo;
            q_hi_mem[qw_wp]   <= qw_hi;
            q_msk_mem[qw_wp]  <= qw_msk;
            q_n0_mem[qw_wp]   <= qw_n0f;
            q_ish_mem[qw_wp]  <= qw_ish;
            q_post_mem[qw_wp] <= qw_post;
            q_up_mem[qw_wp]   <= qw_up;
        end
    end


    // ---------------------------------------------------------------- 查询：应答流水
    // 一条边上最多 16 片；收列表时已经化成 num 空间里的闭区间 / 对齐掩码 / 起点 /
    // 两个移位量与槽基地址（与 owner_stream.edge_lookups 的 off 判据逐位等价，见模块头）。
    // 应答按 t = 0..n 每拍推进一个，级与级重叠；命中 / 未命中 / 笼顶点走同一条流水，
    // 只有读不读属性存储器不同。
    wire logic [14:0] q_num_w  = q_n0_r + {9'b0, q_t_r};
    wire logic [14:0] q_two_e  = 15'd1 << q_e_r;
    wire logic        q_cage_w = (q_num_w == '0) || (q_num_w == q_two_e);
    wire logic        q_cage0_w = (q_n0_r == '0) || (q_n0_r == q_two_e);

    // 级 2：16 项并行比较，每项一层 20 位比较。
    logic [QDEPTH-1:0] q_cmp_w;
    always_comb begin
        for (int i = 0; i < QDEPTH; i++) begin
            q_cmp_w[i] = !p1_cage && (i < int'(q_num_r)) &&
                         (p1_num >= q_lo_mem[i]) && (p1_num <= q_hi_mem[i]) &&
                         ((p1_num & q_msk_mem[i]) == 20'd0);
        end
    end

    // 级 3：优先编码。到达顺序 = 小表下标顺序，从高往低写，最后的赋值留下最小的命中。
    logic        q_hit_w;
    logic [3:0]  q_sel_w;
    always_comb begin
        q_hit_w = 1'b0;
        q_sel_w = '0;
        for (int i = QDEPTH - 1; i >= 0; i--) begin
            if (p2_m[i]) begin
                q_hit_w = 1'b1;
                q_sel_w = 4'(i);
            end
        end
    end

    // 级 4：16 选 1 取命中项的参数，并把 num 换到它的参数空间。
    logic [14:0] q_sel_base;
    logic [19:0] q_sel_n0;
    logic [4:0]  q_sel_ish, q_sel_post;
    logic        q_sel_up;
    always_comb begin
        q_sel_base = q_base_mem[p3_sel];
        q_sel_n0   = q_n0_mem[p3_sel];
        q_sel_ish  = q_ish_mem[p3_sel];
        q_sel_post = q_post_mem[p3_sel];
        q_sel_up   = q_up_mem[p3_sel];
    end
    wire logic [19:0] q_nsh_w = q_sel_up ? (p3_num << q_sel_ish) : p3_num;

    // 属性存储器读口的仲裁：输出级三次读优先；每取一对时 b 片头两个顶点的读也优先。
    // 查询的读那一拍碰上它们就让一拍，整条流水停一拍，下一拍用同一个寄存器地址重发。
    wire logic o_rd_req = (o_state == O_RD0) || (o_state == O_RD1) ||
                          (o_state == O_RD2);
    wire logic          bside_rd   = pairq_pop || (bside_v && !bside_cnt);
    wire logic [AW-1:0] bside_addr = pairq_pop ? AW'(pair_head.b_base)
                                               : (AW'(cur_b_base) + AW'(1));

    // 流水停住：输出没被收走，或这一拍要读属性存储器但读口被输出级占着。
    wire logic q_rd_need  = p7_v && p7_hit;
    wire logic q_out_hold = or_valid_r && !or_ready;
    wire logic q_rd_gnt   = q_rd_need && !o_rd_req && !bside_rd && !q_out_hold;
    wire logic q_freeze   = q_out_hold || (q_rd_need && !q_rd_gnt);
    wire logic q_issue_en = (t_state == T_QSCAN) && !q_issue_done;
    // 收完列表的应答那一拍：t = 0 直接进流水（小表最后一项在上一拍已经写入）。
    wire logic q_ack_w    = (t_state == T_QCOLL) && dir_m_valid && dir_m_ready &&
                            dir_m_rec;

    always_ff @(posedge clk) begin
        if (rst) begin
            p1_v <= 1'b0;
            p2_v <= 1'b0;
            p3_v <= 1'b0;
            p4_v <= 1'b0;
            p5_v <= 1'b0;
            p6_v <= 1'b0;
            p7_v <= 1'b0;
            p8_v <= 1'b0;
            p8_data_v <= 1'b0;
            q_t_r <= '0;
            q_issue_done <= 1'b0;
            or_valid_r  <= 1'b0;
            or_t_r      <= '0;
            or_hit_r    <= 1'b0;
            or_x_r      <= '0;
            or_y_r      <= '0;
            or_d_r      <= '0;
            or_dvalid_r <= 1'b0;
            or_last_r   <= 1'b0;
        end else begin
            if (!q_freeze) begin
                // 级 1 → 2
                p2_v    <= p1_v;
                p2_t    <= p1_t;
                p2_num  <= p1_num;
                p2_last <= p1_last;
                p2_m    <= q_cmp_w;
                // 级 2 → 3
                p3_v    <= p2_v;
                p3_t    <= p2_t;
                p3_num  <= p2_num;
                p3_last <= p2_last;
                p3_hit  <= q_hit_w;
                p3_sel  <= q_sel_w;
                // 级 3 → 4
                p4_v    <= p3_v;
                p4_t    <= p3_t;
                p4_last <= p3_last;
                p4_hit  <= p3_hit;
                p4_nsh  <= q_nsh_w;
                p4_n0   <= q_sel_n0;
                p4_post <= q_sel_post;
                p4_base <= q_sel_base;
                // 级 4 → 5（减起点）
                p5_v    <= p4_v;
                p5_t    <= p4_t;
                p5_last <= p4_last;
                p5_hit  <= p4_hit;
                p5_off  <= p4_nsh - p4_n0;
                p5_post <= p4_post;
                p5_base <= p4_base;
                // 级 5 → 6（右移成片内下标）
                p6_v    <= p5_v;
                p6_t    <= p5_t;
                p6_last <= p5_last;
                p6_hit  <= p5_hit;
                p6_idx  <= p5_off >> p5_post;
                p6_base <= p5_base;
                // 级 6 → 7（加槽基地址）
                p7_v    <= p6_v;
                p7_t    <= p6_t;
                p7_last <= p6_last;
                p7_hit  <= p6_hit;
                p7_ra   <= AW'(p6_base) + AW'(p6_idx);
                // 级 7 → 8（属性存储器在这一拍读，数据下一拍在 attr_q 上）
                p8_v    <= p7_v;
                p8_t    <= p7_t;
                p8_last <= p7_last;
                p8_hit  <= p7_hit;
                p8_data_v <= 1'b0;
                // 推进下一条 t
                p1_v    <= q_issue_en;
                if (q_issue_en) begin
                    p1_t    <= q_t_r;
                    p1_num  <= {5'b0, q_num_w};
                    p1_cage <= q_cage_w;
                    p1_last <= (q_t_r == q_n_r);
                    q_t_r   <= q_t_r + 6'd1;
                    if (q_t_r == q_n_r) q_issue_done <= 1'b1;
                end
            end
            // p8 的读数据备份：流水停住的第一拍抄下 attr_q，之后一直用它。
            if (q_freeze && p8_v && !p8_data_v) begin
                p8_x      <= attr_q[VX_X_LSB +: 20];
                p8_y      <= attr_q[VX_Y_LSB +: 20];
                p8_d      <= attr_q[VX_D_LSB +: 28];
                p8_dvalid <= attr_q[VX_DVALID_LSB];
                p8_data_v <= 1'b1;
            end
            // 输出寄存器与流水推进分开：握手那一拍即使流水因读口让拍而停住也要撤 valid，
            // 但这一拍不能再从 p8 装同一条（p8 没有前进）；下一拍再从 p8 装。
            if (or_valid_r && or_ready) begin
                or_valid_r <= 1'b0;
            end
            if (!q_freeze && p8_v) begin
                or_valid_r  <= 1'b1;
                or_t_r      <= p8_t[4:0];
                or_hit_r    <= p8_hit;
                or_last_r   <= p8_last;
                or_x_r      <= p8_hit ? (p8_data_v ? p8_x : attr_q[VX_X_LSB +: 20]) : '0;
                or_y_r      <= p8_hit ? (p8_data_v ? p8_y : attr_q[VX_Y_LSB +: 20]) : '0;
                or_d_r      <= p8_hit ? (p8_data_v ? p8_d : attr_q[VX_D_LSB +: 28]) : '0;
                or_dvalid_r <= p8_hit && (p8_data_v ? p8_dvalid : attr_q[VX_DVALID_LSB]);
            end
            // 列表收完那一拍：t = 0 进级 1（不受 q_freeze 影响；此时流水是空的）
            if (q_ack_w) begin
                p1_v    <= 1'b1;
                p1_t    <= '0;
                p1_num  <= {5'b0, q_n0_r};
                p1_cage <= q_cage0_w;
                p1_last <= (q_n_r == '0);
                q_t_r   <= 6'd1;
                q_issue_done <= (q_n_r == '0);
            end
        end
    end

    // 查询口只在「这个子片可以查」时为高：顶层 IDLE、没有待处理的 frame_start、
    // 目录不忙、截取单元没有待出的东西（quiet：两套边缓冲空闲、工作队列 / 记录 FIFO 空、
    // 生成器空闲、m_valid = 0），并且最后一条顶点记录已经写进存储器。
    // 不看配对 FIFO / 配对单元 / 输出级：之前到达的接口片只要登记完就可以查。
    // 不看截取单元的 busy（它包含 cap_open 与面片信息 FIFO 非空，帧中间几乎不会落下）。
    assign oq_ready = (t_state == T_IDLE) && !frame_req && !dir_busy
                    && cap_quiet && !or_valid_r && !vtx_wr_pend;

    assign or_valid  = or_valid_r;
    assign or_t      = or_t_r;
    assign or_hit    = or_hit_r;
    assign or_x      = or_x_r;
    assign or_y      = or_y_r;
    assign or_d      = or_d_r;
    assign or_dvalid = or_dvalid_r;
    assign or_last   = or_last_r;

    // ---------------------------------------------------------------- 截取单元握手 / 顶点写入

    // 借位保护：链非空时按门限拦住下一条 PIECE / PATCH_DONE（见模块头）
    wire logic guard_alloc = (alloc_since_empty >= AGW'(REUSE_GUARD));
    wire logic guard_nfree = GUARD_FITS ? (last_nfree_r < (DIRW+1)'(REUSE_GUARD)) : 1'b1;
    wire logic guard_stop  = guard_alloc || guard_nfree;
    wire logic guard_block = guard_stop && !bg_empty;

    // T_IDLE 只在不处理 frame_start、不撞借位保护、配对 FIFO 留够 12 个空位时收记录；
    // T_VERT 一直在收顶点记录。查询期间（T_QEV / T_QCOLL / T_QSCAN）不取截取单元的记录。
    wire logic cap_is_piece = (cap_m_rec == REC_PIECE);
    assign cap_m_ready = (((t_state == T_VERT) ||
                           ((t_state == T_IDLE) && !frame_req && !guard_block &&
                            (!cap_is_piece || pairq_room)))) && !q_active;

    wire logic cap_take = cap_m_valid && cap_m_ready;

    // 当前接口片的顶点基地址：槽号 × 17 = (槽号 << 4) + 槽号
    wire logic [AW-1:0] vert_base = (AW'(slot_r) << 4) + AW'(slot_r);

    // 顶点记录先打一拍再写两块存储器：记录 FIFO 的读出只到这一级寄存器，
    // 不再直接当存储器的写地址 / 写数据。cap_wr_last 与 cap_wr_v 同拍：这条事件的最后
    // 一条记录这一拍写进存储器，下一拍它的配对才算提交（见模块头）。
    logic             cap_wr_v;
    logic [AW-1:0]    cap_wr_a;
    logic [VW-1:0]    cap_wr_d;

    always_ff @(posedge clk) begin
        if (rst) begin
            cap_wr_v    <= 1'b0;
            cap_wr_last <= 1'b0;
            vtx_wr_pend <= 1'b0;
        end else begin
            cap_wr_v    <= cap_take && (t_state == T_VERT) && stored_r;
            cap_wr_last <= cap_take && (t_state == T_VERT) && stored_r &&
                           ((vert_cnt + 7'd1) == vert_need);
            if (cap_take && (t_state == T_VERT)) begin
                cap_wr_a <= vert_base + AW'(cap_m_t);
                cap_wr_d <= cap_m_vtx;
            end
            // 最后一条记录写进存储器之前 oq_ready 不放开
            if (cap_take && (t_state == T_VERT) && stored_r &&
                ((vert_cnt + 7'd1) == vert_need))
                vtx_wr_pend <= 1'b1;
            else if (cap_wr_last)
                vtx_wr_pend <= 1'b0;
        end
    end

    assign attr_we  = cap_wr_v;
    assign attr_wa  = cap_wr_a;
    assign attr_wd  = cap_wr_d;
    assign coord_we = cap_wr_v;
    assign coord_wa = cap_wr_a;
    assign coord_wd = cap_wr_d[79:0];

    // ---------------------------------------------------------------- 输出级

    logic [31:0]        bside_u0, bside_v0;

    always_ff @(posedge clk) begin
        if (rst) begin
            bside_v    <= 1'b0;
            bside_cnt  <= 1'b0;
            bside_u0   <= '0;
            bside_v0   <= '0;
            cur_b_is_u <= 1'b0;
            cur_b_fix  <= '0;
        end else begin
            if (pairq_pop) begin
                bside_v   <= 1'b1;
                bside_cnt <= 1'b0;
            end else if (bside_v) begin
                if (!bside_cnt) begin
                    bside_u0  <= attr_q[VX_U_LSB +: 32];
                    bside_v0  <= attr_q[VX_V_LSB +: 32];
                    bside_cnt <= 1'b1;
                end else begin
                    cur_b_is_u <= (attr_q[VX_U_LSB +: 32] == bside_u0);
                    cur_b_fix  <= (attr_q[VX_U_LSB +: 32] == bside_u0)
                                  ? bside_u0 : bside_v0;
                    bside_v    <= 1'b0;
                end
            end
        end
    end

    assign pair_m_ready = (o_state == O_IDLE) && !bside_v;

    wire logic tri_take = pair_m_valid && pair_m_ready;

    always_comb begin
        // b 片的两个顶点优先，然后输出级的三个读，最后查询的读（见模块头）
        attr_re = 1'b0;
        attr_ra = '0;
        if (bside_rd) begin
            attr_re = 1'b1;
            attr_ra = bside_addr;
        end else begin
            case (o_state)
                O_RD0: begin attr_re = 1'b1; attr_ra = tri_apex_r; end
                O_RD1: begin attr_re = 1'b1; attr_ra = tri_a_r;    end
                O_RD2: begin attr_re = 1'b1; attr_ra = tri_b_r;    end
                default: ;
            endcase
            if (q_rd_gnt) begin
                attr_re = 1'b1;
                attr_ra = p7_ra;
            end
        end
    end

    // a 侧顶点的沿边参数换算（公式见模块头）。输入是它在 a 的槽里的下标 t。
    function automatic logic [16:0] own_q16(input logic [4:0] t);
        logic [4:0]  sh;
        logic [16:0] fwd, rev, canon;
        begin
            sh    = 5'd16 - cur_a_e;
            fwd   = 17'(17'(cur_a_num0) + 17'(t)) << sh;
            rev   = 17'(17'(cur_a_num0) + 17'(cur_a_n) - 17'(t)) << sh;
            canon = cur_a_flip ? (17'd65536 - rev) : fwd;
            own_q16 = cur_b_flip ? (17'd65536 - canon) : canon;
        end
    endfunction

    // 地址落在 a 的槽里（槽基地址 = 槽号 × 17，每槽 17 项）且这一对跨面片
    wire logic        pair_cross = (cur_a_orig != cur_b_orig);
    wire logic [AW:0] off_apex = {1'b0, tri_apex_r} - {1'b0, AW'(cur_a_base)};
    wire logic [AW:0] off_a    = {1'b0, tri_a_r}    - {1'b0, AW'(cur_a_base)};
    wire logic [AW:0] off_b    = {1'b0, tri_b_r}    - {1'b0, AW'(cur_a_base)};

    // 换算后的 u、v（32 位字段，高位补 0）
    wire logic [31:0] fix_w = cur_b_fix;
    function automatic logic [31:0] pick_u(input logic on_a, input logic [16:0] own,
                                           input logic [31:0] old);
        pick_u = !on_a ? old : (cur_b_is_u ? fix_w : {15'd0, own});
    endfunction
    function automatic logic [31:0] pick_v(input logic on_a, input logic [16:0] own,
                                           input logic [31:0] old);
        pick_v = !on_a ? old : (cur_b_is_u ? {15'd0, own} : fix_w);
    endfunction

    // 角点顺序 {apex, a, b, apex}：corner 3 = apex，2 = b，1 = a，0 = apex。
    always_ff @(posedge clk) begin
        if (rst) begin
            o_state     <= O_IDLE;
            o_valid     <= 1'b0;
            o_keep      <= 1'b0;
            o_x         <= '0;
            o_y         <= '0;
            o_d         <= '0;
            o_u         <= '0;
            o_v         <= '0;
            o_n         <= '0;
            o_pid       <= '0;
            o_local     <= '0;
            o_corner    <= 1'b0;
            tri_apex_r  <= '0;
            tri_a_r     <= '0;
            tri_b_r     <= '0;
            tri_local_r <= '0;
            tri_corner_r<= 1'b0;
            tri_on_a_r  <= '0;
            v_apex_r    <= '0;
            v_a_r       <= '0;
        end else begin
            case (o_state)
                O_IDLE: begin
                    if (tri_take && pair_m_tri) begin
                        tri_apex_r   <= pair_m_apex;
                        tri_a_r      <= pair_m_a;
                        tri_b_r      <= pair_m_b;
                        tri_local_r  <= 8'(pair_m_local);
                        tri_corner_r <= pair_m_corner;
                        o_state      <= O_RD0;
                    end
                end
                O_RD0: begin
                    // 三个顶点各自是不是 a 侧的、在槽里的下标
                    tri_on_a_r[0] <= pair_cross && (off_apex < (AW+1)'(17));
                    tri_on_a_r[1] <= pair_cross && (off_a    < (AW+1)'(17));
                    tri_on_a_r[2] <= pair_cross && (off_b    < (AW+1)'(17));
                    tri_t_r[0]    <= off_apex[4:0];
                    tri_t_r[1]    <= off_a[4:0];
                    tri_t_r[2]    <= off_b[4:0];
                    o_state       <= O_RD1;
                end
                O_RD1: begin
                    v_apex_r     <= attr_q;
                    tri_own_r[0] <= own_q16(tri_t_r[0]);
                    tri_own_r[1] <= own_q16(tri_t_r[1]);
                    tri_own_r[2] <= own_q16(tri_t_r[2]);
                    o_state      <= O_RD2;
                end
                O_RD2: begin
                    v_a_r   <= attr_q;
                    o_state <= O_RD3;
                end
                O_RD3: begin
                    // 位段：x 0、y 20、d 80、u 108、v 140、n 172、dvalid 220
                    o_keep   <= attr_q[VX_DVALID_LSB] & v_apex_r[VX_DVALID_LSB]
                              & v_a_r[VX_DVALID_LSB];
                    o_x      <= {v_apex_r[VX_X_LSB +: 20], attr_q[VX_X_LSB +: 20],
                                 v_a_r[VX_X_LSB +: 20], v_apex_r[VX_X_LSB +: 20]};
                    o_y      <= {v_apex_r[VX_Y_LSB +: 20], attr_q[VX_Y_LSB +: 20],
                                 v_a_r[VX_Y_LSB +: 20], v_apex_r[VX_Y_LSB +: 20]};
                    o_d      <= {v_apex_r[VX_D_LSB +: 28], attr_q[VX_D_LSB +: 28],
                                 v_a_r[VX_D_LSB +: 28], v_apex_r[VX_D_LSB +: 28]};
                    o_u      <= {pick_u(tri_on_a_r[0], tri_own_r[0], v_apex_r[VX_U_LSB +: 32]),
                                 pick_u(tri_on_a_r[2], tri_own_r[2], attr_q[VX_U_LSB +: 32]),
                                 pick_u(tri_on_a_r[1], tri_own_r[1], v_a_r[VX_U_LSB +: 32]),
                                 pick_u(tri_on_a_r[0], tri_own_r[0], v_apex_r[VX_U_LSB +: 32])};
                    o_v      <= {pick_v(tri_on_a_r[0], tri_own_r[0], v_apex_r[VX_V_LSB +: 32]),
                                 pick_v(tri_on_a_r[2], tri_own_r[2], attr_q[VX_V_LSB +: 32]),
                                 pick_v(tri_on_a_r[1], tri_own_r[1], v_a_r[VX_V_LSB +: 32]),
                                 pick_v(tri_on_a_r[0], tri_own_r[0], v_apex_r[VX_V_LSB +: 32])};
                    o_n      <= {v_apex_r[VX_N_LSB +: 48], attr_q[VX_N_LSB +: 48],
                                 v_a_r[VX_N_LSB +: 48], v_apex_r[VX_N_LSB +: 48]};
                    o_pid    <= cur_b_orig;
                    o_local  <= tri_local_r;
                    o_corner <= tri_corner_r;
                    o_valid  <= 1'b1;
                    o_state  <= O_OUT;
                end
                O_OUT: begin
                    if (m_ready) begin
                        o_valid <= 1'b0;
                        o_state <= O_IDLE;
                    end
                end
                default: o_state <= O_IDLE;
            endcase
        end
    end

    assign m_valid  = o_valid;
    assign m_keep   = o_keep;
    assign m_x      = o_x;
    assign m_y      = o_y;
    assign m_d      = o_d;
    assign m_u      = o_u;
    assign m_v      = o_v;
    assign m_ext    = o_n;
    assign m_pid    = o_pid;
    assign m_local  = o_local;
    assign m_corner = o_corner;
    assign m_pad    = 1'b1;

    // ---------------------------------------------------------------- 顶层状态机

    always_ff @(posedge clk) begin
        if (rst) begin
            t_state     <= T_IDLE;
            frame_req   <= 1'b0;
            st_frame_r  <= 1'b0;
            dir_ev_r    <= '0;
            dir_valid_r <= 1'b0;
            vert_need   <= '0;
            vert_cnt    <= '0;
            stored_r    <= 1'b0;
            slot_r      <= '0;
            pair_active <= 1'b0;
            cur_a_orig  <= '0;
            cur_b_orig  <= '0;
            cur_a_base  <= '0;
            cur_b_base  <= '0;
            cur_a_n     <= '0;
            cur_a_num0  <= '0;
            cur_a_e     <= '0;
            cur_a_flip  <= 1'b0;
            cur_b_flip  <= 1'b0;
            err_full_r  <= 1'b0;
            err_lines_r <= 1'b0;
            st_pairs_r  <= '0;
            min_nfree_r <= (DIRW+1)'(DIR_SLOTS);
            alloc_since_empty <= '0;
            last_nfree_r      <= (DIRW+1)'(DIR_SLOTS);
            q_e_r       <= '0;
            q_n_r       <= '0;
            q_n0_r      <= '0;
            q_num_r     <= '0;
            q_wp        <= '0;
            qw_v        <= 1'b0;
        end else begin
            // 事件只发一拍：握手后撤掉 valid
            if (dir_s_valid && dir_s_ready) dir_valid_r <= 1'b0;
            qw_v <= 1'b0;       // 小表的延迟写只持续一拍；收到新的一片时下面覆盖
            st_frame_r <= 1'b0;
            if (frame_start) frame_req <= 1'b1;

            // 配对 FIFO 弹出：记下这一对的两侧原始面片号（输出级的 pid 要用）和 a 的描述符
            if (pairq_pop) begin
                pair_active <= 1'b1;
                cur_a_orig  <= pair_head.a_orig;
                cur_b_orig  <= pair_head.b_orig;
                cur_a_base  <= pair_head.a_base;
                cur_b_base  <= pair_head.b_base;
                cur_a_n     <= pair_head.a_n;
                cur_a_num0  <= pair_head.a_num0;
                cur_a_e     <= pair_head.a_e[4:0];
                cur_a_flip  <= pair_head.a_flip;
                cur_b_flip  <= pair_head.b_flip;
            end
            // 一对的结束记录（m_last）收下后这一对才算完
            if (tri_take && pair_m_last) pair_active <= 1'b0;

            // 目录应答：粘滞错误、配对计数、峰值槽数、借位保护的两个量（查询的应答不算）
            if (dir_ack && !dir_q_mode) begin
                if (dir_m_err_full)  err_full_r  <= 1'b1;
                if (dir_m_err_lines) err_lines_r <= 1'b1;
                st_pairs_r <= st_pairs_r + 32'(dir_m_npairs);
                if (dir_m_nfree < min_nfree_r) min_nfree_r <= dir_m_nfree;
                last_nfree_r <= dir_m_nfree;
            end
            // 分配次数：链空时清 0，每次 stored = 1 的应答加 1（饱和到门限）
            if (bg_empty)
                alloc_since_empty <= '0;
            else if (dir_ack && !dir_q_mode && dir_m_stored &&
                     (alloc_since_empty != AGW'(REUSE_GUARD)))
                alloc_since_empty <= alloc_since_empty + AGW'(1);

            case (t_state)
                T_IDLE: begin
                    if (frame_req && bg_empty) begin
                        // FRAME_START 事件：其余字段全 0。上一帧的配对不能丢，链空了才发。
                        dir_ev_r <= '0;
                        dir_ev_r[EV_EV_LSB +: 2] <= EV_FRAME;
                        dir_valid_r <= 1'b1;
                        t_state     <= T_FRAME;
                    end else if (cap_m_valid && guard_block && !frame_req) begin
                        // 借位保护：下一条 PIECE / PATCH_DONE 等后台配对链空再取
                        t_state <= T_GUARD;
                    end else if (cap_take) begin
                        dir_ev_r    <= cap_m_event;
                        dir_valid_r <= 1'b1;
                        vert_need   <= 7'(cap_m_event[EV_N_LSB +: 6]) + 7'd1;
                        vert_cnt    <= '0;
                        stored_r    <= 1'b0;
                        slot_r      <= '0;
                        t_state     <= T_EV;
                    end else if (oq_valid && oq_ready) begin
                        // 查询：描述符只用来算 n0 和应答；事件只带边号
                        q_e_r    <= oq_e;
                        q_n_r    <= oq_n;
                        q_n0_r   <= oq_flip
                                  ? ((15'd1 << oq_e) - ({2'b0, oq_num0} + {9'b0, oq_n}))
                                  : {2'b0, oq_num0};
                        q_num_r  <= '0;
                        q_wp     <= '0;
                        dir_ev_r <= '0;
                        dir_ev_r[EV_EV_LSB  +: 2]  <= EV_QUERY;
                        dir_ev_r[EV_KEY_LSB +: 16] <= oq_eid;
                        dir_valid_r <= 1'b1;
                        t_state     <= T_QEV;
                    end
                end

                T_QEV: begin
                    if (dir_s_valid && dir_s_ready) t_state <= T_QCOLL;
                end

                T_QCOLL: begin
                    if (dir_m_valid && dir_m_ready) begin
                        if (dir_m_rec) begin
                            // 应答：列表收完；t = 0 由下面的查询流水在下一拍推进
                            t_state <= T_QSCAN;
                        end else begin
                            qw_v    <= 1'b1;
                            qw_wp   <= q_wp;
                            qw_base <= dir_m_a_base;
                            qw_n    <= dir_m_a_n;
                            qw_num0 <= dir_m_a_num0;
                            qw_e    <= dir_m_a_e[4:0];
                            qw_flip <= dir_m_a_flip;
                            q_wp    <= q_wp + QW'(1);
                            q_num_r <= q_num_r + 6'd1;
                        end
                    end
                end

                T_QSCAN: begin
                    // 流水自己推进（级 1 到输出重叠）；最后一条应答握手后回空闲
                    if (or_valid_r && or_ready && or_last_r) t_state <= T_IDLE;
                end

                T_FRAME: begin
                    if (dir_ack) begin
                        frame_req  <= 1'b0;
                        st_frame_r <= 1'b1;
                        t_state    <= T_IDLE;
                    end
                end

                T_EV: begin
                    if (dir_ack) begin
                        stored_r <= dir_m_stored;
                        slot_r   <= dir_m_slot;
                        vert_cnt <= '0;
                        if (dir_m_ev == EV_PATCH_DONE) begin
                            t_state <= T_IDLE;
                        end else begin
                            t_state <= T_VERT;
                        end
                    end
                end

                T_VERT: begin
                    if (cap_take) begin
                        vert_cnt <= vert_cnt + 7'd1;
                        // 登记完就回 IDLE：配对交给后台，不再等三角形出完
                        if (vert_cnt + 7'd1 == vert_need) t_state <= T_IDLE;
                    end
                end

                T_GUARD: begin
                    // 借位保护：等后台配对链空（分配计数在这里被清 0）
                    if (bg_empty) t_state <= T_IDLE;
                end

                default: t_state <= T_IDLE;
            endcase
        end
    end

    // 状态输出
    assign busy      = cap_busy | dir_busy | (t_state != T_IDLE) | frame_req
                     | !bg_empty;
    assign err_full  = err_full_r;
    assign err_lines = err_lines_r;
    assign err_pi    = cap_err_pi;
    assign err_pairq = err_pairq_r;
    assign st_pairs  = st_pairs_r;
    assign st_slots  = (DIRW+1)'(DIR_SLOTS) - min_nfree_r;
    assign st_frame  = st_frame_r;

    // synthesis translate_off
    // 顺序断言：顶点记录只能出现在 T_VERT；stored 的 PIECE 才有顶点；t 必须连续。
    always_ff @(posedge clk) begin
        if (!rst) begin
            if ((t_state == T_VERT) && cap_m_valid && (cap_m_rec != REC_VERT)) begin
                $display("STITCH_BAD_STREAM want_vert got=%0d", cap_m_rec);
                $fatal(2);
            end
            if ((t_state == T_IDLE) && !frame_req && cap_m_valid &&
                (cap_m_rec == REC_VERT)) begin
                $display("STITCH_BAD_STREAM vert_in_idle");
                $fatal(2);
            end
            if ((t_state == T_VERT) && cap_take && stored_r &&
                (cap_m_t != 5'(vert_cnt))) begin
                $display("STITCH_VERT_T t=%0d cnt=%0d", cap_m_t, vert_cnt);
                $fatal(2);
            end
            // 收 PIECE 前预留 12 个空位的效果：一条事件的配对（≤ 12）在 FIFO 里一定有位置，
            // 目录不会因为 FIFO 满而在事件中间停住。（去掉预留之后这条会抓。）
            if ((t_state == T_EV) && dir_m_valid && !dir_m_ready) begin
                $error("STITCH_PAIRQ_STALL cnt=%0d", pairq_cnt);
            end
            if (dir_ack && dir_m_stored && (dir_m_ev == EV_PATCH_DONE)) begin
                $display("STITCH_BAD_ACK stored_patch_done");
                $fatal(2);
            end
            // 一条事件最多 12 条配对；压进 FIFO 的条数与目录说的一致
            if (dir_ack && !dir_q_mode && (6'(dir_m_npairs) != 6'(ev_pairs))) begin
                $display("STITCH_PAIR_COUNT dir=%0d fifo=%0d", dir_m_npairs, ev_pairs);
                $error("STITCH_PAIR_COUNT");
            end
            if (dir_ack && !dir_q_mode && !dir_m_rec && (dir_m_npairs > 6'd12)) begin
                $error("STITCH_PAIR_OVER12 n=%0d", dir_m_npairs);
            end
            if (pairq_cmt > pairq_cnt) begin
                $error("STITCH_PAIRQ_CMT cnt=%0d cmt=%0d", pairq_cnt, pairq_cmt);
            end
            // 槽重用保护：写顶点记录那一拍，目标槽不能在已提交、还没做完的配对里
            // （FIFO 的已提交部分 + 正在配对 / 输出级的那一对；输出级的三个地址所属的槽
            // 就是这一对的 a / b 槽）。当前事件自己的配对还没提交，跳过。
            if (cap_wr_v) begin
                for (int i = 0; i < PDEPTH; i++) begin
                    if ((PQW+1)'(i) < pairq_cmt) begin
                        if ((AW'(pairq_mem[(int'(pairq_rp) + i) % PDEPTH].a_base) == vert_base) ||
                            (AW'(pairq_mem[(int'(pairq_rp) + i) % PDEPTH].b_base) == vert_base)) begin
                            $error("STITCH_SLOT_REUSE slot_base=%0d fifo_i=%0d", vert_base, i);
                        end
                    end
                end
                if (pair_active && ((AW'(cur_a_base) == vert_base) ||
                                    (AW'(cur_b_base) == vert_base))) begin
                    $error("STITCH_SLOT_REUSE slot_base=%0d active", vert_base);
                end
            end
            // 查询：目录给的片数不能超过小表；应答里的片数必须与收到的一致。
            if ((t_state == T_QCOLL) && dir_m_valid && dir_m_ready && !dir_m_rec &&
                (q_num_r >= 6'(QDEPTH))) begin
                $display("STITCH_QUERY_OVERFLOW k=%0d", q_num_r);
                $fatal(2);
            end
            if ((t_state == T_QCOLL) && dir_m_valid && dir_m_ready && dir_m_rec &&
                (6'(dir_m_npairs) != q_num_r)) begin
                $display("STITCH_QUERY_COUNT ack=%0d got=%0d", dir_m_npairs, q_num_r);
                $fatal(2);
            end
        end
    end
    // synthesis translate_on

endmodule
`default_nettype wire
