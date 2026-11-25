`default_nettype none
// G-buffer 通路顶层：把「前端」「缝合」「四边形级 Hi-Z」「一路填充」串成
// 「根面片 → 整帧深度 + 64 位 G-buffer 字」。
//
// 结构（本文件只做连接、两路合并与 Hi-Z 的查询 / 丢弃逻辑）：
//   sru_quad_front   根面片 → 微四边形（切分、分叉 / 汇合 FIFO、顶点法线、组装）；
//                    同一路顶点另外从旁听口 tap_* 送给 sru_stitch
//   sru_stitch       面片信息 pi_* + 顶点流 → 缝合三角形（与微四边形同格式，pad = 1）
//   sru_hiz          四边形级 Hi-Z 查询（重叠流水，稳定时每 4 拍收一条，见该单元），
//                    cfg_hiz_en = 1 且 m_cull = 1 的丢掉
//   sru_fill_lane    一路填充（覆盖判定、插值、法线归一化、G-buffer 打包、z-buffer），
//                    这里固定 LANES = 1，地址 = py * cam_width + px，项数 W * H。
//
// 数据流与拆分前相同：
//   sru_dice_front   每个根面片 16 个视图空间控制点 → 每个采样点（标识 + 局部原点 + 位置 + 两个切向量）
//   ── 分叉（采样点在这里一分为二，两路都 ready 时才握手）──
//   位置一路  sru_vertex_q16 → sru_project → 亚像素坐标 px_sub / py_sub + dvalid
//   法线一路  sru_normal_tan  两个切向量 → 顶点法线 Q1.14（3 x 16 位）
//   ── 汇合（两个同步 FIFO，各深 64，都非空时同时弹出一条）──
//   sru_quad_assemble  EXTW = 48（附加数据 = 顶点法线）→ 微四边形（keep / x / y / d / u / v / 四个角点法线）
//   ── 合并（普通微四边形与缝合三角形轮流进 Hi-Z，见下）──
//   sru_hiz            四边形级 Hi-Z 查询（重叠流水，稳定时每 4 拍收一条，见该单元），
//                      cfg_hiz_en = 1 且 m_cull = 1 的丢掉
//   sru_quad_raster    覆盖判定 → 每个被覆盖像素
//   sru_quad_interp    NCH = 6（深度、u、v、nx、ny、nz）
//   sru_normalize_q14  插值后的法线归一化
//   sru_gbuf_pack      u8 / v8 + 八面体编码 → (深度, 64 位字)
//   sru_zbuf_split     字地址 = py * cam_width + px，深度取插值深度的低 28 位，载荷 = 64 位字；
//                      片上只留有效位 / 深度 / 8 位并列键，64 位字经 G-buffer 的 DDR 命令口
//                      （gd_*，基址 cfg_gbuf_base）写到 DDR。
//
// 缝合（cfg_stitch_en = 1 时）：
//   根面片流多带邻接表的三个字段 s_eid / s_flip / s_count，与根面片进 sru_quad_front
//   的同一拍送进 sru_stitch 的面片信息 FIFO（两边都 ready 才握手）。顶点流从
//   sru_quad_front 的旁听口来，与组装单元同时消费同一条顶点；缝合单元忙时前端一起停，
//   所以顶点不会丢。一帧的根面片送完由 frame_flush 通知；等前端 busy 落下（旁听口没有
//   FIFO，前端空了就说明顶点都送到缝合单元了）再给 sru_stitch 一个单拍 flush。
//   面片信息不在根面片进前端时送，而是等前端报出这个根面片的事件（出了第一个子片 /
//   处理完一个子片都没出）再送，被剔除的带 culled 位，缝合单元不等顶点就处理它；
//   详见「根面片信息的小队列」一段。
//   cfg_stitch_en = 0 时 tap_ready 恒 1、v_valid 恒 0、pi_valid 恒 0，端口行为与没有
//   缝合单元时逐拍相同（现有整帧用例的拍数不变）。
//
// 两路合并：普通微四边形与缝合三角形各占一路 valid，按「上一拍谁进了 Hi-Z 就轮到另一路」
// 轮流；只有一路有效时直接放行。普通四边形 pad = 0，缝合三角形 pad = 1（金模型的 qpad），
// pad 放进 Hi-Z 的 tag 里带到填充路。keep 由各自带（普通四边形来自组装单元，缝合三角形
// 来自缝合单元的三个顶点 dvalid）。
//
// 缝合三角形可以被 Hi-Z 剔除，判据仍是保守的：包围盒取四个角点（缝合三角形是退化四边形，
// 角点 0 = 3 = apex）的像素坐标外扩 2 像素，深度取四个角点的最小值。填充器给缝合三角形
// 的候选像素只多扩 pad = 1 个像素（sru_quad_raster：padpx = (1+8)/16 + 1 = 1），覆盖
// 判定沿边外扩 1 个 Q4 单位（远小于 1 像素），所以 2 像素的外扩一定盖住它可能写的像素；
// 三角形内的深度是三个顶点深度的凸组合（插值权重非负且归一），一定不小于最小角点深度。
// 块表里的最大深度严格小于这个下界时，这个三角形不可能赢任何像素，剔掉不改变画面。
//
// Hi-Z 只是省工：被剔掉的四边形不可能赢任何像素，开关它不改变画面。四边形的全部数据
// （四个角点的 x / y / d / u / v / 法线、pid、local、keep、slast、pad，共 764 位）放进
// sru_hiz 的 tag，按接受顺序存在它里面的小 FIFO 里（不跟着流水每一级走）。cfg_hiz_en = 0
// 时 sru_hiz 走一级寄存器直通（每拍一个、不读块表、cull = 0）。块表由 z-buffer 的
// acc_* 更新（s_user 里带像素的 (x, y)），帧开始时与 z-buffer 一起清空；两者都清完
// 才开始收面片。
// 角点深度与 z-buffer 里存的深度同为 Q16：角点深度是 32 位有符号，片段深度取插值
// 结果的低 28 位（keep = 1 的四边形角点深度都在 [0, 2^28) 内，仿真里有断言）。
//
// idle：前端 busy、填充路 busy、Hi-Z 的在途输出与清空 / 查询状态一起取反，再用 6 位
// 计数器确认连续 64 拍都为真。cfg_stitch_en = 1 时还要算上缝合单元的 busy，并且要求
// 已经收到 frame_flush、flush 也已经发给缝合单元。两个子模块的 busy 覆盖了拆分前
// 逐项列出的 valid 与 FIFO。
//
// 同步高有效复位；没有上电初值；valid 不组合依赖同一通道的 ready；不用除法器。

module sru_gbuf_pipe
    import sru_pkg::*;
#(
    parameter int NPIX  = 480000,
    parameter int AW    = 19,
    parameter int W     = 800,       // 画面宽（Hi-Z 块表尺寸，编译期常数）
    parameter int H     = 600,       // 画面高
    parameter int SLOTS = 2048,      // sru_stitch 的顶点存储器槽数
    parameter int PIQ   = 64         // sru_stitch 的面片信息 FIFO 深度
) (
    input  wire logic               clk,
    input  wire logic               rst,
    input  wire logic               lut_we,          // 倒数查找表写口：sru_dice_front、顶点投影、sru_gbuf_pack
    input  wire logic [7:0]         lut_addr,
    input  wire logic [9:0]         lut_wdata,
    input  wire logic               rlut_we,         // rsqrt 查找表写口：sru_normal_tan、sru_normalize_q14
    input  wire logic [7:0]         rlut_addr,
    input  wire logic [19:0]        rlut_wdata,
    input  wire logic [15:0]        cam_focal,
    input  wire logic [31:0]        cam_near16_ctrl, // near * scale * 16：选幂次时投影控制点用
    input  wire logic [31:0]        cam_near16,      // near * 16：投影采样点、判深度有效用
    input  wire logic [11:0]        cam_width,
    input  wire logic [11:0]        cam_height,
    input  wire logic [7:0]         cfg_g_q4,
    input  wire logic               cfg_bspline,
    input  wire logic               cfg_hiz_en,      // 一帧内保持不变：1 = Hi-Z 剔除生效，0 = 一级直通（cull = 0）
    input  wire logic               cfg_stitch_en,   // 一帧内保持不变：1 = 缝合三角形也进填充
    // 顶点位移（直通 sru_quad_front 里的 sru_vertex_disp）；cfg_disp_en = 0 时旁路，DDR 读口不动
    input  wire logic               cfg_disp_en,
    input  wire logic [24:0]        cfg_tex_base,
    input  wire logic [24:0]        cfg_dir_words,
    input  wire logic [24:0]        cfg_bnd_base,
    output logic                    rd_cmd_valid,
    input  wire logic               rd_cmd_ready,
    output logic [24:0]             rd_cmd_addr,
    output logic [6:0]              rd_cmd_len,
    input  wire logic               rd_dat_valid,
    output logic                    rd_dat_ready,
    input  wire logic [511:0]       rd_dat_data,
    input  wire logic               rd_dat_last,
    // G-buffer 的 DDR 命令口（z-buffer 拆分单元的 512 位载荷区，与贴图读口分开）。
    // 本顶层只有一路填充，直接通到 sru_fill_lane 的 gd_*。
    input  wire logic [25:0]        cfg_gbuf_base,   // 本路载荷区第一个 DDR 字地址
    output logic                    gd_valid,
    input  wire logic               gd_ready,
    output logic                    gd_write,
    output logic [25:0]             gd_addr,
    output logic [511:0]            gd_wdata,
    output logic [63:0]             gd_be,
    input  wire logic               gd_rvalid,
    input  wire logic [511:0]       gd_rdata,
    output logic                    err_disp,        // 位移级的越界 / 步长超宽（粘滞）
    // 位移后公共边的属主复制（sru_quad_front 里的 sru_owner_buf 向 sru_stitch 查边）；
    // 只在 cfg_stitch_en = 1 且 cfg_disp_en = 1 时有意义，cfg_owner_en = 0 时旁路
    input  wire logic               cfg_owner_en,
    // 片段颜色（填充路里的 sru_frag_color）：1 = G-buffer 字的低 16 位是 RGB565（金模型的颜色模式）。
    // 与顶点位移共用 cfg_tex_base / cfg_dir_words / cfg_bnd_base 和 DDR 读口（sru_rd_arb 仲裁）。
    input  wire logic               cfg_color_en,
    output logic [15:0]             st_color_loads,
    output logic [31:0]             st_color_wait,
    output logic                    err_owner,
    output logic [31:0]             st_owner_queries,
    output logic [31:0]             st_owner_edge,
    output logic [31:0]             st_owner_corner,
    output logic [31:0]             st_owner_wait,
    // 帧控制（单拍脉冲）
    input  wire logic               start_clear,     // 清空 z-buffer 与 Hi-Z 块表（同时给缝合单元 frame_start）
    input  wire logic               start_dump,      // 读出深度图与 G-buffer（调用方先等 idle）
    input  wire logic               frame_flush,     // 单拍：这一帧的根面片已经全部送完
    output logic                    zbuf_busy,       // z-buffer 或 Hi-Z 在忙（清空 / 读出 / 流水线未空）
    output logic                    idle,            // 整条通路里没有数据，且已连续保持 64 拍
    output logic [31:0]             stat_quads,      // 进到 Hi-Z 这一级的四边形数（keep = 1）
    output logic [31:0]             stat_hiz_culled, // 被 Hi-Z 剔掉的四边形数（cfg_hiz_en = 1 时）
    output logic [31:0]             stat_seam_quads, // 送进填充的缝合三角形数
    output logic [31:0]             st_tie_reads,    // z-buffer 并列回读次数
    // 上游：每个根面片一条（s_eid / s_flip / s_count 是邻接表，随面片一起送）
    input  wire logic               s_valid,
    output logic                    s_ready,
    input  wire logic [13:0]        s_pid,
    input  wire logic [4*16-1:0]    s_eid,           // 槽位 0 = u0，1 = u1，2 = v0，3 = v1
    input  wire logic [3:0]         s_flip,
    input  wire logic [4*3-1:0]     s_count,         // 各边被几个面片用到（饱和到 7）
    input  wire logic [48*32-1:0]   s_p,
    // 读出流：每个像素一条
    output logic                    m_valid,
    input  wire logic               m_ready,
    output logic [AW-1:0]           m_addr,
    output logic                    m_filled,
    output logic [27:0]             m_depth,
    output logic [63:0]             m_word,
    output logic                    m_last,
    // 错误标志（粘滞）
    output logic                    err_overflow,    // sru_patch_split 的栈溢出
    output logic                    err_range,       // sru_quad_assemble 的坐标越界
    output logic                    err_stitch       // sru_stitch 的四个错误标志汇总
);

    localparam int DW = 28;                          // z-buffer 深度位宽

    // ---------------------------------------------------------------- 缝合单元的控制信号
    // （前端实例要用到 st_pi_ready / tap_ready，所以声明放在最前面。）

    logic             st_pi_valid, st_pi_ready;
    logic             root_first, root_cull;          // 前端的根面片事件
    localparam int    RQ = 4;                         // 根面片信息小队列（见下面的说明）
    logic [13:0]      rq_pid   [RQ];
    logic [4*16-1:0]  rq_eid   [RQ];
    logic [3:0]       rq_flip  [RQ];
    logic [4*3-1:0]   rq_count [RQ];
    logic [RQ-1:0]    rq_done, rq_culled;
    logic [1:0]       rq_wp, rq_ep, rq_rp;
    logic [2:0]       rq_cnt;
    wire logic        rq_full  = (rq_cnt == 3'(RQ));
    wire logic        rq_push  = cfg_stitch_en && s_valid && s_ready;
    wire logic        rq_event = cfg_stitch_en && (root_first || root_cull);
    wire logic        rq_pop   = st_pi_valid && st_pi_ready;
    assign st_pi_valid = cfg_stitch_en && (rq_cnt != 3'd0) && rq_done[rq_rp];
    logic             st_v_valid, st_v_ready;
    logic             st_m_valid, st_m_ready;
    logic             st_m_keep;
    logic [4*20-1:0]  st_m_x, st_m_y;
    logic [4*28-1:0]  st_m_d;
    logic [4*32-1:0]  st_m_u, st_m_v;
    logic [4*48-1:0]  st_m_ext;
    logic [13:0]      st_m_pid;
    logic [7:0]       st_m_local;
    logic             st_m_corner, st_m_pad;
    logic             st_busy;
    logic             st_err_full, st_err_lines, st_err_pi, st_err_pairq;
    logic             st_flush, st_frame_start;

    // ---------------------------------------------------------------- 前端：根面片 → 微四边形

    logic                    q_valid, q_ready;
    logic                    q_keep;
    logic [4*20-1:0]         q_x, q_y;
    logic [4*32-1:0]         q_d, q_u, q_v;
    logic [4*48-1:0]         q_ext;
    logic [13:0]             q_pid;
    logic [7:0]              q_local;
    logic                    q_slast;
    logic                    front_busy, front_s_ready;

    // 旁听口（送进 sru_stitch 的顶点流）
    logic                    tap_valid, tap_ready;
    logic [13:0]             tap_pid;
    logic [2:0]              tap_ku, tap_kv;
    logic [3:0]              tap_su, tap_sv;
    logic [7:0]              tap_iu, tap_iv;
    logic [4:0]              tap_ju, tap_jv;
    logic signed [19:0]      tap_x, tap_y;
    logic [27:0]             tap_d;
    logic                    tap_dvalid;
    logic [47:0]             tap_n;

    // 属主复制的查询口：前端（sru_owner_buf）→ 缝合单元
    logic               oq_valid, oq_ready;
    logic [15:0]        oq_eid;
    logic [4:0]         oq_e;
    logic [12:0]        oq_num0;
    logic               oq_flip;
    logic [5:0]         oq_n;
    logic               or_valid, or_ready;
    logic [4:0]         or_t;
    logic               or_hit;
    logic signed [19:0] or_x, or_y;
    logic [27:0]        or_d;
    logic               or_dvalid, or_last;

    // DDR 读口：前端的顶点位移级（主端口 0）与填充路的颜色级（主端口 1）经 sru_rd_arb 共用
    logic         fr_rd_cmd_valid, fr_rd_cmd_ready, fr_rd_dat_valid, fr_rd_dat_ready;
    logic [24:0]  fr_rd_cmd_addr;
    logic [6:0]   fr_rd_cmd_len;
    logic         ln_rd_cmd_valid, ln_rd_cmd_ready, ln_rd_dat_valid, ln_rd_dat_ready;
    logic [24:0]  ln_rd_cmd_addr;
    logic [6:0]   ln_rd_cmd_len;
    logic [511:0] ar_dat_data;
    logic         ar_dat_last;
    wire logic [511:0] fr_rd_dat_data = ar_dat_data;
    wire logic         fr_rd_dat_last = ar_dat_last;

    sru_rd_arb #(.N(2)) u_rd_arb (
        .clk         (clk),
        .rst         (rst),
        .s_cmd_valid ({ln_rd_cmd_valid, fr_rd_cmd_valid}),
        .s_cmd_ready ({ln_rd_cmd_ready, fr_rd_cmd_ready}),
        .s_cmd_addr  ({ln_rd_cmd_addr, fr_rd_cmd_addr}),
        .s_cmd_len   ({ln_rd_cmd_len, fr_rd_cmd_len}),
        .s_dat_valid ({ln_rd_dat_valid, fr_rd_dat_valid}),
        .s_dat_ready ({ln_rd_dat_ready, fr_rd_dat_ready}),
        .s_dat_data  (ar_dat_data),
        .s_dat_last  (ar_dat_last),
        .m_cmd_valid (rd_cmd_valid),
        .m_cmd_ready (rd_cmd_ready),
        .m_cmd_addr  (rd_cmd_addr),
        .m_cmd_len   (rd_cmd_len),
        .m_dat_valid (rd_dat_valid),
        .m_dat_ready (rd_dat_ready),
        .m_dat_data  (rd_dat_data),
        .m_dat_last  (rd_dat_last)
    );

    sru_quad_front u_front (
        .clk             (clk),
        .rst             (rst),
        .lut_we          (lut_we),
        .lut_addr        (lut_addr),
        .lut_wdata       (lut_wdata),
        .rlut_we         (rlut_we),
        .rlut_addr       (rlut_addr),
        .rlut_wdata      (rlut_wdata),
        .cam_focal       (cam_focal),
        .cam_near16_ctrl (cam_near16_ctrl),
        .cam_near16      (cam_near16),
        .cam_width       (cam_width),
        .cam_height      (cam_height),
        .cfg_g_q4        (cfg_g_q4),
        .cfg_bspline     (cfg_bspline),
        .cfg_disp_en     (cfg_disp_en),
        .cfg_tex_base    (cfg_tex_base),
        .cfg_dir_words   (cfg_dir_words),
        .cfg_bnd_base    (cfg_bnd_base),
        .frame_start     (start_clear),
        .rd_cmd_valid    (fr_rd_cmd_valid),
        .rd_cmd_ready    (fr_rd_cmd_ready),
        .rd_cmd_addr     (fr_rd_cmd_addr),
        .rd_cmd_len      (fr_rd_cmd_len),
        .rd_dat_valid    (fr_rd_dat_valid),
        .rd_dat_ready    (fr_rd_dat_ready),
        .rd_dat_data     (fr_rd_dat_data),
        .rd_dat_last     (fr_rd_dat_last),
        .err_disp        (err_disp),
        .cfg_owner_en    (cfg_owner_en),
        .s_eid           (s_eid),
        .s_flip          (s_flip),
        .s_count         (s_count),
        .oq_valid        (oq_valid),
        .oq_ready        (oq_ready),
        .oq_eid          (oq_eid),
        .oq_e            (oq_e),
        .oq_num0         (oq_num0),
        .oq_flip         (oq_flip),
        .oq_n            (oq_n),
        .or_valid        (or_valid),
        .or_ready        (or_ready),
        .or_t            (or_t),
        .or_hit          (or_hit),
        .or_x            (or_x),
        .or_y            (or_y),
        .or_d            (or_d),
        .or_dvalid       (or_dvalid),
        .or_last         (or_last),
        .err_owner       (err_owner),
        .st_owner_queries(st_owner_queries),
        .st_owner_edge   (st_owner_edge),
        .st_owner_corner (st_owner_corner),
        .st_owner_wait   (st_owner_wait),
        .s_valid         (s_valid && (!cfg_stitch_en || !rq_full)),
        .s_ready         (front_s_ready),
        .s_pid           (s_pid),
        .s_p             (s_p),
        .m_valid         (q_valid),
        .m_ready         (q_ready),
        .m_keep          (q_keep),
        .m_x             (q_x),
        .m_y             (q_y),
        .m_d             (q_d),
        .m_u             (q_u),
        .m_v             (q_v),
        .m_ext           (q_ext),
        .m_pid           (q_pid),
        .m_local         (q_local),
        .m_slast         (q_slast),
        .tap_valid       (tap_valid),
        .tap_ready       (tap_ready),
        .tap_pid         (tap_pid),
        .tap_ku          (tap_ku),
        .tap_kv          (tap_kv),
        .tap_su          (tap_su),
        .tap_sv          (tap_sv),
        .tap_iu          (tap_iu),
        .tap_iv          (tap_iv),
        .tap_ju          (tap_ju),
        .tap_jv          (tap_jv),
        .tap_x           (tap_x),
        .tap_y           (tap_y),
        .tap_d           (tap_d),
        .tap_dvalid      (tap_dvalid),
        .tap_n           (tap_n),
        .busy            (front_busy),
        .root_first      (root_first),
        .root_cull       (root_cull),
        .err_overflow    (err_overflow),
        .err_range       (err_range)
    );

    // ---------------------------------------------------------------- 缝合单元
    // 面片信息流：与根面片进前端同一拍送；cfg_stitch_en = 0 时不送。
    // 顶点流：旁听口；cfg_stitch_en = 0 时 tap_ready 恒 1（前端逐拍行为不变）、v_valid 恒 0。

    assign tap_ready = cfg_stitch_en ? st_v_ready : 1'b1;

    assign st_v_valid  = cfg_stitch_en && tap_valid;
    assign s_ready     = cfg_stitch_en ? (front_s_ready && !rq_full)
                                       : front_s_ready;

    // 根面片信息的小队列（RQ 项）：根面片进前端时入队；前端报出这个根面片的事件
    // （root_first = 出了第一个子片，root_cull = 处理完一个子片都没出）时给队里最老的
    // 「还没有事件」的那一项记上结果；队头有了结果就送给缝合单元（带 culled 位）。
    // 前端的拆分单元一次只处理一个根面片、每个根面片恰好一个事件、事件按提交顺序来，
    // 所以事件与队列项一一对应。被接受的面片在第一个子片离开拆分单元时就送出，比它的
    // 第一个顶点到达缝合单元早得多（中间隔着面片设置、切分、投影）；被剔除的面片带
    // culled = 1，缝合单元不等顶点就处理它，所以连续被剔除的面片再多也不会把队列堵死。
    // 队列里最多是「前端入口寄存器里的 1 个 + 拆分单元里的 1 个 + 等缝合单元收的」，4 项够。
    always_ff @(posedge clk) begin
        if (rst || start_clear) begin
            rq_wp   <= '0;
            rq_ep   <= '0;
            rq_rp   <= '0;
            rq_cnt  <= '0;
            rq_done <= '0;
        end else begin
            if (rq_push) begin
                rq_pid[rq_wp]   <= s_pid;
                rq_eid[rq_wp]   <= s_eid;
                rq_flip[rq_wp]  <= s_flip;
                rq_count[rq_wp] <= s_count;
                rq_done[rq_wp]  <= 1'b0;
                rq_wp           <= rq_wp + 2'd1;
            end
            if (rq_event) begin
                rq_done[rq_ep]   <= 1'b1;
                rq_culled[rq_ep] <= root_cull;
                rq_ep            <= rq_ep + 2'd1;
            end
            if (rq_pop) rq_rp <= rq_rp + 2'd1;
            rq_cnt <= rq_cnt + (rq_push ? 3'd1 : 3'd0) - (rq_pop ? 3'd1 : 3'd0);
        end
    end

    // flush：收到 frame_flush 后等前端 busy 连续 64 拍为低，再给缝合单元一个单拍脉冲。
    // 旁听口没有 FIFO，前端空了就说明这一帧的顶点都已经交给缝合单元了。front_busy 只覆盖
    // 各级的 valid / busy 与 FIFO 计数，投影、组装这些单元内部还有几级流水；忙信号落下的
    // 下一拍可能仍有一级流水在走（实测 `gbuf_disp_upper --n 600` 就因此在不久后撞上
    // flush：缝合单元已经不再收顶点，前端却还有一条要交给旁听口，整帧卡死）。连续 64 拍
    // 为低压过最长的一条内部流水，之后才发 flush。
    logic flush_recv, flush_sent, flush_pulse;
    logic [5:0] flush_quiet_q;

    always_ff @(posedge clk) begin
        if (rst || start_clear) begin
            flush_recv    <= 1'b0;
            flush_sent    <= 1'b0;
            flush_pulse   <= 1'b0;
            flush_quiet_q <= 6'd0;
        end else begin
            flush_pulse <= 1'b0;
            if (frame_flush) flush_recv <= 1'b1;
            if (front_busy || (rq_cnt != 3'd0)) begin
                flush_quiet_q <= 6'd0;
            end else if (flush_quiet_q != 6'd63) begin
                flush_quiet_q <= flush_quiet_q + 6'd1;
            end
            if (flush_recv && !flush_sent && (flush_quiet_q == 6'd63)) begin
                flush_pulse <= 1'b1;
                flush_sent  <= 1'b1;
            end
        end
    end

    assign st_flush       = cfg_stitch_en && flush_pulse;
    assign st_frame_start = cfg_stitch_en && start_clear;

    sru_stitch #(.SLOTS(SLOTS), .PIQ(PIQ)) u_stitch (
        .clk         (clk),
        .rst         (rst),
        .pi_valid    (st_pi_valid),
        .pi_ready    (st_pi_ready),
        .pi_pid      (rq_pid[rq_rp]),
        .pi_eid      (rq_eid[rq_rp]),
        .pi_flip     (rq_flip[rq_rp]),
        .pi_count    (rq_count[rq_rp]),
        .pi_culled   (rq_culled[rq_rp]),
        .v_valid     (st_v_valid),
        .v_ready     (st_v_ready),
        .v_pid       (tap_pid),
        .v_ku        (tap_ku),
        .v_kv        (tap_kv),
        .v_su        (tap_su),
        .v_sv        (tap_sv),
        .v_iu        (tap_iu),
        .v_iv        (tap_iv),
        .v_ju        (tap_ju),
        .v_jv        (tap_jv),
        .v_x         (tap_x),
        .v_y         (tap_y),
        .v_d         (tap_d),
        .v_dvalid    (tap_dvalid),
        .v_n         (tap_n),
        .flush       (st_flush),
        .frame_start (st_frame_start),
        // 查询口：来自前端的 sru_owner_buf
        .oq_valid    (oq_valid),
        .oq_ready    (oq_ready),
        .oq_eid      (oq_eid),
        .oq_e        (oq_e),
        .oq_num0     (oq_num0),
        .oq_flip     (oq_flip),
        .oq_n        (oq_n),
        .or_valid    (or_valid),
        .or_ready    (or_ready),
        .or_t        (or_t),
        .or_hit      (or_hit),
        .or_x        (or_x),
        .or_y        (or_y),
        .or_d        (or_d),
        .or_dvalid   (or_dvalid),
        .or_last     (or_last),
        .busy        (st_busy),
        .m_valid     (st_m_valid),
        .m_ready     (st_m_ready),
        .m_keep      (st_m_keep),
        .m_x         (st_m_x),
        .m_y         (st_m_y),
        .m_d         (st_m_d),
        .m_u         (st_m_u),
        .m_v         (st_m_v),
        .m_ext       (st_m_ext),
        .m_pid       (st_m_pid),
        .m_local     (st_m_local),
        .m_corner    (st_m_corner),
        .m_pad       (st_m_pad),
        .err_full    (st_err_full),
        .err_lines   (st_err_lines),
        .err_pi      (st_err_pi),
        .err_pairq   (st_err_pairq),
        .st_pairs    (),
        .st_slots    (),
        .st_frame    ()
    );

    assign err_stitch = st_err_full | st_err_lines | st_err_pi | st_err_pairq;


    // ---------------------------------------------------------------- 第 4.5 级：两路合并 + 四边形级 Hi-Z
    // 四边形全部字段压进 sru_hiz 的 tag（TW = 764），由 sru_hiz 内部按接受顺序存到
    // 输出那一拍（cfg_hiz_en = 0 时是直通寄存器）。
    // 最后一组 4 位是 pad（普通四边形 0、缝合三角形 1），带到填充路的 s_pad。
    // 角点坐标是 20 位有符号 Q4；包围盒按算术右移 4 位换成像素坐标（负数也是向下取整）。
    // dmin 取四个角点深度的最小值，再按 z-buffer 的 28 位截短（keep = 1 时角点深度都在
    // [0, 2^28)，见下面的断言；缝合三角形的角点深度本来就只有 28 位）。

    localparam int HZ_X_LSB     = 0;
    localparam int HZ_Y_LSB     = HZ_X_LSB + 4*20;      // 80
    localparam int HZ_D_LSB     = HZ_Y_LSB + 4*20;      // 160
    localparam int HZ_U_LSB     = HZ_D_LSB + 4*32;      // 288
    localparam int HZ_V_LSB     = HZ_U_LSB + 4*32;      // 416
    localparam int HZ_EXT_LSB   = HZ_V_LSB + 4*32;      // 544
    localparam int HZ_PID_LSB   = HZ_EXT_LSB + 4*48;    // 736
    localparam int HZ_LOCAL_LSB = HZ_PID_LSB + 14;      // 750
    localparam int HZ_KEEP_LSB  = HZ_LOCAL_LSB + 8;     // 758
    localparam int HZ_SLAST_LSB = HZ_KEEP_LSB + 1;      // 759
    localparam int HZ_PAD_LSB   = HZ_SLAST_LSB + 1;     // 760
    localparam int HZ_TAG_W     = HZ_PAD_LSB + 4;       // 764

    // 普通微四边形（前端输出）
    wire logic [HZ_TAG_W-1:0] hz_q_tag;
    assign hz_q_tag[HZ_X_LSB     +: 4*20] = q_x;
    assign hz_q_tag[HZ_Y_LSB     +: 4*20] = q_y;
    assign hz_q_tag[HZ_D_LSB     +: 4*32] = q_d;
    assign hz_q_tag[HZ_U_LSB     +: 4*32] = q_u;
    assign hz_q_tag[HZ_V_LSB     +: 4*32] = q_v;
    assign hz_q_tag[HZ_EXT_LSB   +: 4*48] = q_ext;
    assign hz_q_tag[HZ_PID_LSB   +: 14]   = q_pid;
    assign hz_q_tag[HZ_LOCAL_LSB +: 8]    = q_local;
    assign hz_q_tag[HZ_KEEP_LSB]          = q_keep;
    assign hz_q_tag[HZ_SLAST_LSB]         = q_slast;
    assign hz_q_tag[HZ_PAD_LSB   +: 4]    = 4'd0;

    // 缝合三角形（缝合单元输出）：深度 28 位零扩展到 32 位（keep = 1 的顶点深度 < 2^28，
    // keep = 0 的三角形在光栅化里整片丢掉，扩展方式不影响画面）。
    wire logic [4*32-1:0] st_m_d32;
    assign st_m_d32 = {4'd0, st_m_d[3*28 +: 28], 4'd0, st_m_d[2*28 +: 28],
                       4'd0, st_m_d[1*28 +: 28], 4'd0, st_m_d[0*28 +: 28]};

    wire logic [HZ_TAG_W-1:0] hz_st_tag;
    assign hz_st_tag[HZ_X_LSB     +: 4*20] = st_m_x;
    assign hz_st_tag[HZ_Y_LSB     +: 4*20] = st_m_y;
    assign hz_st_tag[HZ_D_LSB     +: 4*32] = st_m_d32;
    assign hz_st_tag[HZ_U_LSB     +: 4*32] = st_m_u;
    assign hz_st_tag[HZ_V_LSB     +: 4*32] = st_m_v;
    assign hz_st_tag[HZ_EXT_LSB   +: 4*48] = st_m_ext;
    assign hz_st_tag[HZ_PID_LSB   +: 14]   = st_m_pid;
    assign hz_st_tag[HZ_LOCAL_LSB +: 8]    = st_m_local;
    assign hz_st_tag[HZ_KEEP_LSB]          = st_m_keep;
    assign hz_st_tag[HZ_SLAST_LSB]         = 1'b0;    // 填充路不用（与前端输出同格式占位）
    assign hz_st_tag[HZ_PAD_LSB   +: 4]    = 4'(st_m_pad);

    // 两路轮流：上一拍谁进了 Hi-Z，这一拍就优先另一路；只有一路有效时直接放行。
    logic hz_s_ready;                    // Hi-Z 接收（下面实例化处连到 u_hiz）
    logic hz_sel_stitch, last_stitch;

    wire logic pick_stitch = st_m_valid && (!q_valid || !last_stitch);
    wire logic pick_quad   = q_valid && (!st_m_valid || last_stitch);
    wire logic hz_s_valid  = pick_stitch || pick_quad;

    assign hz_sel_stitch = pick_stitch;
    assign q_ready       = hz_s_ready && pick_quad;
    assign st_m_ready    = hz_s_ready && pick_stitch;

    always_ff @(posedge clk) begin
        if (rst) begin
            last_stitch <= 1'b0;
        end else if (hz_s_valid && hz_s_ready) begin
            last_stitch <= hz_sel_stitch;
        end
    end

    wire logic [HZ_TAG_W-1:0] hz_s_tag = hz_sel_stitch ? hz_st_tag : hz_q_tag;
    wire logic [4*20-1:0]     hz_cur_x = hz_sel_stitch ? st_m_x : q_x;
    wire logic [4*20-1:0]     hz_cur_y = hz_sel_stitch ? st_m_y : q_y;
    wire logic [4*32-1:0]     hz_cur_d = hz_sel_stitch ? st_m_d32 : q_d;

    function automatic logic signed [19:0] min4_20(input logic signed [19:0] a,
                                                     input logic signed [19:0] b,
                                                     input logic signed [19:0] c,
                                                     input logic signed [19:0] d);
        logic signed [19:0] m;
        m = a;
        if (b < m) m = b;
        if (c < m) m = c;
        if (d < m) m = d;
        return m;
    endfunction

    function automatic logic signed [19:0] max4_20(input logic signed [19:0] a,
                                                     input logic signed [19:0] b,
                                                     input logic signed [19:0] c,
                                                     input logic signed [19:0] d);
        logic signed [19:0] m;
        m = a;
        if (b > m) m = b;
        if (c > m) m = c;
        if (d > m) m = d;
        return m;
    endfunction

    function automatic logic signed [31:0] min4_32(input logic signed [31:0] a,
                                                     input logic signed [31:0] b,
                                                     input logic signed [31:0] c,
                                                     input logic signed [31:0] d);
        logic signed [31:0] m;
        m = a;
        if (b < m) m = b;
        if (c < m) m = c;
        if (d < m) m = d;
        return m;
    endfunction

    wire logic signed [19:0] hz_x0 = $signed(hz_cur_x[0*20 +: 20]);
    wire logic signed [19:0] hz_x1 = $signed(hz_cur_x[1*20 +: 20]);
    wire logic signed [19:0] hz_x2 = $signed(hz_cur_x[2*20 +: 20]);
    wire logic signed [19:0] hz_x3 = $signed(hz_cur_x[3*20 +: 20]);
    wire logic signed [19:0] hz_y0 = $signed(hz_cur_y[0*20 +: 20]);
    wire logic signed [19:0] hz_y1 = $signed(hz_cur_y[1*20 +: 20]);
    wire logic signed [19:0] hz_y2 = $signed(hz_cur_y[2*20 +: 20]);
    wire logic signed [19:0] hz_y3 = $signed(hz_cur_y[3*20 +: 20]);

    // 算术右移 4 位 = 金模型的 `// 16`（Q4 → 像素）
    wire logic signed [19:0] hz_xmin = min4_20(hz_x0, hz_x1, hz_x2, hz_x3) >>> 4;
    wire logic signed [19:0] hz_xmax = max4_20(hz_x0, hz_x1, hz_x2, hz_x3) >>> 4;
    wire logic signed [19:0] hz_ymin = min4_20(hz_y0, hz_y1, hz_y2, hz_y3) >>> 4;
    wire logic signed [19:0] hz_ymax = max4_20(hz_y0, hz_y1, hz_y2, hz_y3) >>> 4;

    wire logic signed [31:0] hz_d0 = $signed(hz_cur_d[0*32 +: 32]);
    wire logic signed [31:0] hz_d1 = $signed(hz_cur_d[1*32 +: 32]);
    wire logic signed [31:0] hz_d2 = $signed(hz_cur_d[2*32 +: 32]);
    wire logic signed [31:0] hz_d3 = $signed(hz_cur_d[3*32 +: 32]);
    wire logic [DW-1:0]      hz_dmin = DW'(min4_32(hz_d0, hz_d1, hz_d2, hz_d3));

    logic                    hz_m_valid;
    logic                    hz_m_ready;
    logic                    hz_m_cull;
    logic [HZ_TAG_W-1:0]     hz_m_tag;
    logic                    hz_busy;
    logic                    hz_upd_idle;          // Hi-Z 更新全部落盘；与 busy 一起进 idle

    // z-buffer 的写入被接受事件（acc_*），来自填充路。
    logic             zb_acc_valid;
    logic             zb_acc_first;
    logic [DW-1:0]    zb_acc_depth;
    logic [9:0]       zb_acc_x;
    logic [9:0]       zb_acc_y;

    sru_hiz #(.W(W), .H(H), .DW(DW), .TW(HZ_TAG_W)) u_hiz (
        .clk         (clk),
        .rst         (rst),
        .cfg_en      (cfg_hiz_en),
        .start_clear (start_clear),
        .busy        (hz_busy),
        .upd_idle    (hz_upd_idle),
        .upd_valid   (zb_acc_valid),
        .upd_x       (zb_acc_x),
        .upd_y       (zb_acc_y),
        .upd_depth   (zb_acc_depth),
        .upd_first   (zb_acc_first),
        .s_valid     (hz_s_valid),
        .s_ready     (hz_s_ready),
        .s_tag       (hz_s_tag),
        .s_xmin      (hz_xmin),
        .s_xmax      (hz_xmax),
        .s_ymin      (hz_ymin),
        .s_ymax      (hz_ymax),
        .s_dmin      (hz_dmin),
        .m_valid     (hz_m_valid),
        .m_ready     (hz_m_ready),
        .m_tag       (hz_m_tag),
        .m_cull      (hz_m_cull)
    );

    wire logic hz_keep = hz_m_tag[HZ_KEEP_LSB];
    // 被剔掉：只看 keep = 1 的四边形（keep = 0 的本来就不进光栅化）。
    wire logic hz_drop = hz_m_valid && hz_m_cull && cfg_hiz_en && hz_keep;

    // ---------------------------------------------------------------- 填充路：LANES = 1

    logic             lane_s_ready;
    logic             lane_busy;
    logic             lane_zbuf_busy;
    logic [31:0]      lane_stat_frags;   // 单路时没有对外口，留着给调试看
    logic [AW-1:0]    lane_m_addr;

    sru_fill_lane #(.W(W), .H(H), .LANES(1), .LANE(0), .TLOG(4)) u_lane (
        .clk         (clk),
        .rst         (rst),
        .lut_we      (lut_we),
        .lut_addr    (lut_addr),
        .lut_wdata   (lut_wdata),
        .rlut_we     (rlut_we),
        .rlut_addr   (rlut_addr),
        .rlut_wdata  (rlut_wdata),
        .cam_width   (cam_width),
        .cam_height  (cam_height),
        .cfg_color_en (cfg_color_en),
        .cfg_tex_base (cfg_tex_base),
        .cfg_dir_words(cfg_dir_words),
        .cfg_bnd_base (cfg_bnd_base),
        .cfg_gbuf_base(cfg_gbuf_base),
        .rd_cmd_valid (ln_rd_cmd_valid),
        .rd_cmd_ready (ln_rd_cmd_ready),
        .rd_cmd_addr  (ln_rd_cmd_addr),
        .rd_cmd_len   (ln_rd_cmd_len),
        .rd_dat_valid (ln_rd_dat_valid),
        .rd_dat_ready (ln_rd_dat_ready),
        .rd_dat_data  (ar_dat_data),
        .rd_dat_last  (ar_dat_last),
        .st_color_loads(st_color_loads),
        .st_color_wait (st_color_wait),
        .s_valid     (hz_m_valid && !hz_drop),
        .s_ready     (lane_s_ready),
        .s_keep      (hz_keep),
        .s_pad       (hz_m_tag[HZ_PAD_LSB +: 4]),
        .s_x         (hz_m_tag[HZ_X_LSB   +: 4*20]),
        .s_y         (hz_m_tag[HZ_Y_LSB   +: 4*20]),
        .s_d         (hz_m_tag[HZ_D_LSB   +: 4*32]),
        .s_u         (hz_m_tag[HZ_U_LSB   +: 4*32]),
        .s_v         (hz_m_tag[HZ_V_LSB   +: 4*32]),
        .s_ext       (hz_m_tag[HZ_EXT_LSB +: 4*48]),
        .s_pid       (hz_m_tag[HZ_PID_LSB +: 14]),
        .s_local     (hz_m_tag[HZ_LOCAL_LSB +: 8]),
        .s_slast     (hz_m_tag[HZ_SLAST_LSB]),
        .start_clear (start_clear),
        .start_dump  (start_dump),
        .busy        (lane_busy),
        .zbuf_busy   (lane_zbuf_busy),
        .stat_frags  (lane_stat_frags),
        .st_tie_reads(st_tie_reads),
        .gd_valid    (gd_valid),
        .gd_ready    (gd_ready),
        .gd_write    (gd_write),
        .gd_addr     (gd_addr),
        .gd_wdata    (gd_wdata),
        .gd_be       (gd_be),
        .gd_rvalid   (gd_rvalid),
        .gd_rdata    (gd_rdata),
        .acc_valid   (zb_acc_valid),
        .acc_first   (zb_acc_first),
        .acc_depth   (zb_acc_depth),
        .acc_x       (zb_acc_x),
        .acc_y       (zb_acc_y),
        .m_valid     (m_valid),
        .m_ready     (m_ready),
        .m_addr      (lane_m_addr),
        .m_filled    (m_filled),
        .m_depth     (m_depth),
        .m_word      (m_word),
        .m_last      (m_last),
        .sv_valid    (1'b0),
        .sv_ready    (),
        .sv_addr     ('0),
        .sm_valid    (),
        .sm_ready    (1'b0),
        .sm_filled   (),
        .sm_depth    (),
        .sm_payload  (),
        .sv_busy     ()
    );

    // 丢掉的四边形直接吃掉 hiz 的输出；其余照原样交给填充路。
    assign hz_m_ready = hz_drop || lane_s_ready;
    assign m_addr     = lane_m_addr;

    // 清空时 zbuf 与 Hi-Z 一起清；两者都清完（busy 落下）才允许收面片。
    assign zbuf_busy = lane_zbuf_busy || hz_busy;

    // ---------------------------------------------------------------- 统计
    // 帧开始时（start_clear）归零。stat_quads 数 hiz 输入握手且 keep = 1 的普通四边形；
    // stat_seam_quads 数进到 Hi-Z 这一级的缝合三角形（keep = 0 的也算，金模型的
    // qseam 统计同样含它们）。
    always_ff @(posedge clk) begin
        if (rst || start_clear) begin
            stat_quads      <= 32'd0;
            stat_hiz_culled <= 32'd0;
            stat_seam_quads <= 32'd0;
        end else begin
            if (q_valid && q_ready && q_keep) begin
                stat_quads <= stat_quads + 32'd1;
            end
            if (st_m_valid && st_m_ready) begin
                stat_seam_quads <= stat_seam_quads + 32'd1;
            end
            if (hz_drop) begin
                stat_hiz_culled <= stat_hiz_culled + 32'd1;
            end
        end
    end

    // synthesis translate_off
    // keep = 1 的四边形四个角点深度必须都能装进 28 位无符号（z-buffer 的深度位宽），
    // 否则 Hi-Z 的 dmin 截短后与片段深度不是同一个量，比较就不再保守。
    // 另外块表尺寸是编译期常数：相机尺寸必须与 W / H 一致（不一致时表覆盖的画面不同）。
    always_ff @(posedge clk) begin
        if (!rst && hz_s_valid && hz_s_ready) begin
            if ((int'(cam_width) != W) || (int'(cam_height) != H)) begin
                $display("GBUF_PIPE_HIZ_SIZE cam=%0dx%0d table=%0dx%0d",
                         cam_width, cam_height, W, H);
                $fatal(1);
            end
            if (hz_s_tag[HZ_KEEP_LSB] &&
                ((hz_d0 < 0) || (hz_d0 >= (1 << 28)) ||
                 (hz_d1 < 0) || (hz_d1 >= (1 << 28)) ||
                 (hz_d2 < 0) || (hz_d2 >= (1 << 28)) ||
                 (hz_d3 < 0) || (hz_d3 >= (1 << 28)))) begin
                $display("GBUF_PIPE_HIZ_DEPTH d=%0d,%0d,%0d,%0d",
                         hz_d0, hz_d1, hz_d2, hz_d3);
                $fatal(1);
            end
        end
    end
    // synthesis translate_on

    // ---------------------------------------------------------------- idle
    // 前端 busy + 填充路 busy + Hi-Z 的在途输出 / 清空 / 查询 / 更新落盘状态。
    // 填充路的 busy 含它自己的 z-buffer（含 DDR 写 FIFO 未排空与并列回读），
    // Hi-Z 的 busy 与在途更新（upd_idle）单独加在这里。
    // 缝合打开时还算上缝合单元的 busy，并要求 frame_flush 已收到、flush 已发出。
    wire logic stitch_wait = cfg_stitch_en && (!flush_recv || !flush_sent || st_busy);
    wire logic pipe_busy = front_busy | lane_busy
                         | hz_m_valid | !hz_s_ready
                         | hz_busy | !hz_upd_idle | stitch_wait;

    logic [5:0] idle_cnt;

    always_ff @(posedge clk) begin
        if (rst) begin
            idle_cnt <= 6'd0;
            idle     <= 1'b0;
        end else if (pipe_busy) begin
            idle_cnt <= 6'd0;
            idle     <= 1'b0;
        end else begin
            if (idle_cnt != 6'd63) idle_cnt <= idle_cnt + 6'd1;
            idle <= (idle_cnt == 6'd63);
        end
    end

endmodule
`default_nettype wire
