`default_nettype none
// 一路填充：微四边形 → 覆盖判定 → 属性插值 → 法线归一化 → G-buffer 打包 → z-buffer。
// 从 `sru_gbuf_pipe` 原样搬出，运算、位宽、流水级数与搬出前相同。
//
// 数据流：
//   sru_quad_raster    覆盖判定 → 每个被覆盖像素
//   （LANES > 1 时在这里按 sru_lane_map 的 lane 丢弃别的路的片段，见下）
//   sru_quad_interp    NCH = 6（深度、u、v、nx、ny、nz）
//   sru_normalize_q14  插值后的法线归一化
//   sru_gbuf_pack      u8 / v8 + 八面体编码 → (深度, 64 位字)
//   sru_zbuf_split     深度取插值深度的低 28 位，载荷 = 64 位字；片上只留有效位 /
//                      深度 / 8 位并列键，64 位字经 DDR 口存到 cfg_gbuf_base 起
//
// LANES = 1（generate 的单路分支）：z-buffer 的地址 = py * cam_width + px，项数 W * H，
//   与拆分前完全一样（逐拍行为不变）。start_dump 的整帧读出流 m_* 给上层用。
//
// LANES > 1（generate 的多路分支）：z-buffer 的项数 = sru_pkg::lane_npix(W, H, TLOG, LANES)，
//   地址 = sru_lane_map 的 addr；每一路只存分给它的 16x16 块。start_dump 按本路的地址
//   顺序读出（上层不用它，多路读出用随机读口 rd_*）。
//
// 丢弃点：在 sru_quad_raster 之后、sru_quad_interp 之前。光栅化仍然对每个微四边形做
//   完整的覆盖判定（四个角点都在，不能提前按包围盒丢，否则会改变覆盖结果），逐片段
//   用 sru_lane_map 算出 (lane, addr)，lane != LANE 的片段在这一级吃掉：rt_ready = 1，
//   但不送进插值。插值后的固定延迟（LAT = 24）靠一条与插值同一个使能 ip_s_ready 的
//   px / py 延迟线对齐；延迟线的输入 valid 用过滤后的 flt_valid（而不是 rt_valid），
//   被吃掉的片段只让 rt_ready 有效、不推动延迟线，所以插值的输入与延迟线始终同拍。
//   插值下游的 valid 链不受影响，反压时整条流水线一起停。
//
// 时序对齐：插值之后每个像素还要过 sru_normalize_q14（17 级）和 sru_gbuf_pack（11 级），
//   像素地址与像素号放进这两级的 tag 里带过去，不再另加延迟线。
//
// z-buffer 的 DDR 口（gd_*）：直通 sru_zbuf_split 的 d_*，本路的 DDR 字基址由上层
//   算好从 cfg_gbuf_base 给进来（多路时每路一段不重叠的字区间）。新单元的 s_ready
//   会因 DDR 反压、并列回读而拉低，本文件里所有向 z-buffer 送片段的路径都按
//   frag_valid / zb_s_ready 握手，不假定每拍都收。
//
// busy：光栅化、插值、归一化、打包、z-buffer 的 valid / 状态全部或起来（含覆盖单元
//   没有 valid 输出的空档：它的 s_ready 为低表示在忙）。上层用它和前端、Hi-Z 的 busy
//   一起判 idle。zbuf_busy 只反映 z-buffer 自己（清空 / 读出 / 并列回读 / 写入在途，
//   新单元的 busy 已包含 DDR 写 FIFO 未排空），给上一级组合 zbuf_busy 用。
//
// stat_frags：本帧送进 z-buffer 的片段数（s_valid && s_ready 的握手数），清空时归零。
// st_tie_reads：本帧并列回读的次数（z-buffer 在空闲、非读出、非随机读时发出的
//   DDR 读命令数），清空时归零。
//
// 同步高有效复位；没有上电初值；valid 不组合依赖同一通道的 ready；不用除法器。

module sru_fill_lane #(
    parameter int W     = 800,
    parameter int H     = 600,
    parameter int LANES = 1,      // 1、2、4
    parameter int LANE  = 0,      // 本路的编号，0 <= LANE < LANES
    parameter int TLOG  = 4
) (
    input  wire logic               clk,
    input  wire logic               rst,
    input  wire logic               lut_we,          // 倒数查找表写口：sru_gbuf_pack
    input  wire logic [7:0]         lut_addr,
    input  wire logic [9:0]         lut_wdata,
    input  wire logic               rlut_we,         // rsqrt 查找表写口：sru_normalize_q14
    input  wire logic [7:0]         rlut_addr,
    input  wire logic [19:0]        rlut_wdata,
    input  wire logic [11:0]        cam_width,
    input  wire logic [11:0]        cam_height,
    // 片段颜色（sru_frag_color，接在 G-buffer 打包与 z-buffer 之间）：cfg_color_en = 1 时把字的低 16 位
    // 换成这个面片颜色贴图上采样出的 RGB565（金模型的颜色模式）；0 时旁路，下面的口都不起作用。
    // 已装载的面片在 start_clear 时忘掉。
    input  wire logic               cfg_color_en,
    input  wire logic [24:0]        cfg_tex_base,
    input  wire logic [24:0]        cfg_dir_words,
    input  wire logic [24:0]        cfg_bnd_base,
    input  wire logic [25:0]        cfg_gbuf_base,   // z-buffer 载荷区第一个 DDR 字地址
    output logic                    rd_cmd_valid,    // DDR 读口（核心侧）
    input  wire logic               rd_cmd_ready,
    output logic [24:0]             rd_cmd_addr,
    output logic [6:0]              rd_cmd_len,
    input  wire logic               rd_dat_valid,
    output logic                    rd_dat_ready,
    input  wire logic [511:0]       rd_dat_data,
    input  wire logic               rd_dat_last,
    output logic [15:0]             st_color_loads,  // 本帧颜色块装载次数
    output logic [31:0]             st_color_wait,   // 本帧因装载挡住片段的拍数
    // 上游：每个微四边形一条（与 sru_quad_front 的输出同一格式；已经过 Hi-Z）
//   s_pad 是 Q4 外扩量：普通微四边形 0，缝合三角形 1（金模型的 qpad）。
    input  wire logic               s_valid,
    output logic                    s_ready,
    input  wire logic               s_keep,
    input  wire logic [3:0]         s_pad,           // Q4 外扩量：普通四边形 0，缝合三角形 1
    input  wire logic [4*20-1:0]    s_x,
    input  wire logic [4*20-1:0]    s_y,
    input  wire logic [4*32-1:0]    s_d,
    input  wire logic [4*32-1:0]    s_u,
    input  wire logic [4*32-1:0]    s_v,
    input  wire logic [4*48-1:0]    s_ext,
    input  wire logic [13:0]        s_pid,
    input  wire logic [7:0]         s_local,         // 本单元不用，与前端输出同格式
    input  wire logic               s_slast,         // 本单元不用，与前端输出同格式
    // 帧控制（单拍脉冲）
    input  wire logic               start_clear,     // 清空 z-buffer
    input  wire logic               start_dump,      // 读出本路的 zbuf（单路时上层用）
    // 状态
    output logic                    busy,            // 这一段里还有数据
    output logic                    zbuf_busy,      // z-buffer 本身在忙（不含上面的流水线）
    output logic [31:0]             stat_frags,      // 本帧送进 z-buffer 的片段数
    output logic [31:0]             st_tie_reads,    // 本帧并列回读次数
    // G-buffer 的 DDR 命令口（直通 sru_zbuf_split 的 d_*）
    output logic                    gd_valid,
    input  wire logic               gd_ready,
    output logic                    gd_write,
    output logic [25:0]             gd_addr,
    output logic [511:0]            gd_wdata,
    output logic [63:0]             gd_be,
    input  wire logic               gd_rvalid,
    input  wire logic [511:0]       gd_rdata,
    // z-buffer 的写入被接受事件（给 Hi-Z 块表）
    output logic                    acc_valid,
    output logic                    acc_first,
    output logic [27:0]             acc_depth,
    output logic [9:0]              acc_x,
    output logic [9:0]              acc_y,
    // 整帧读出流（sru_zbuf 的 start_dump 读出；LANES = 1 时用）
    output logic                    m_valid,
    input  wire logic               m_ready,
    output logic [sru_pkg::lane_law(W, H, TLOG, LANES)-1:0] m_addr,
    output logic                    m_filled,
    output logic [27:0]             m_depth,
    output logic [63:0]             m_word,
    output logic                    m_last,
    // 随机读口（直通 sru_zbuf_split；多路读出用）：握手请求，rd_ready 为高时
    // 那一拍才收下请求，延迟不固定，rd_ack 单拍应答。
    input  wire logic               rd_valid,
    output logic                    rd_ready,
    input  wire logic [sru_pkg::lane_law(W, H, TLOG, LANES)-1:0] rd_addr,
    output logic                    rd_ack,
    output logic                    rd_filled,
    output logic [27:0]             rd_depth,
    output logic [63:0]             rd_payload
);

    // ---------------------------------------------------------------- 位宽与字段排法

    localparam int LAW  = sru_pkg::lane_law(W, H, TLOG, LANES);
    localparam int NPIX = (LANES == 1) ? (W * H)
                                       : sru_pkg::lane_npix(W, H, TLOG, LANES);

    // 四边形标签（sru_quad_raster 原样带到插值单元）：
    //   属性 [0 +: 768]，通道 ch、角点 i 在 [(ch*4 + i)*32 +: 32]（0 深度、1 u、2 v、3 nx、4 ny、5 nz）；
    //   pid 在最高 14 位。
    localparam int AW32     = 32;
    localparam int NCH      = 6;
    localparam int ATTR_W   = NCH * 4 * AW32;       // 768
    localparam int TAG_RW   = ATTR_W + 14;          // 782

    localparam int DW       = 28;                   // z-buffer 深度位宽
    localparam int LAT      = 24;                   // sru_quad_interp 的固定延迟（R1..R6 + div 18）

    // sru_normalize_q14 的标签（82 位，LSB 起）：low16(16) depth(28) pid(14) px(12) py(12)
    localparam int NZ_LOW16_LSB = 0;
    localparam int NZ_DEPTH_LSB = 16;
    localparam int NZ_PID_LSB   = 44;
    localparam int NZ_PX_LSB    = 58;
    localparam int NZ_PY_LSB    = 70;
    localparam int NZ_TAG_W     = 82;

    // sru_gbuf_pack 的标签（38 位，LSB 起）：pid(14) px(12) py(12)
    localparam int PK_PID_LSB = 0;
    localparam int PK_PX_LSB  = 14;
    localparam int PK_PY_LSB  = 26;
    localparam int PK_TAG_W   = 38;

    // ---------------------------------------------------------------- 第 5 级：覆盖判定

    wire logic [4*20-1:0] qd_x   = s_x;
    wire logic [4*20-1:0] qd_y   = s_y;
    wire logic [4*32-1:0] qd_d   = s_d;
    wire logic [4*32-1:0] qd_u   = s_u;
    wire logic [4*32-1:0] qd_v   = s_v;
    wire logic [4*48-1:0] qd_ext = s_ext;
    wire logic [13:0]     qd_pid = s_pid;

    logic [TAG_RW-1:0]       quad_tag;

    genvar gk;
    generate
        for (gk = 0; gk < 4; gk++) begin : g_quad_tag
            assign quad_tag[(0*4 + gk)*AW32 +: AW32] = qd_d[gk*AW32 +: AW32];
            assign quad_tag[(1*4 + gk)*AW32 +: AW32] = qd_u[gk*AW32 +: AW32];
            assign quad_tag[(2*4 + gk)*AW32 +: AW32] = qd_v[gk*AW32 +: AW32];
            // 法线的三个分量是 16 位有符号 Q1.14，符号扩展到 32 位
            assign quad_tag[(3*4 + gk)*AW32 +: AW32] = {{16{qd_ext[gk*48 + 15]}},
                                                         qd_ext[gk*48 + 0 +: 16]};
            assign quad_tag[(4*4 + gk)*AW32 +: AW32] = {{16{qd_ext[gk*48 + 31]}},
                                                         qd_ext[gk*48 + 16 +: 16]};
            assign quad_tag[(5*4 + gk)*AW32 +: AW32] = {{16{qd_ext[gk*48 + 47]}},
                                                         qd_ext[gk*48 + 32 +: 16]};
        end
    endgenerate
    assign quad_tag[ATTR_W +: 14] = qd_pid;

    logic                    rt_valid, rt_ready, rt_s_ready;
    logic [TAG_RW-1:0]       rt_tag;
    logic [11:0]             rt_px, rt_py;
    logic                    rt_t1;
    logic signed [1:0]       rt_s1, rt_s2;
    logic signed [43:0]      rt_e01, rt_e12, rt_e23, rt_e30, rt_ed;

    sru_quad_raster #(.TW(TAG_RW), .XW(20), .EW(44)) u_raster (
        .clk        (clk),
        .rst        (rst),
        .cam_width  (cam_width),
        .cam_height (cam_height),
        .s_valid    (s_valid),
        .s_ready    (rt_s_ready),
        .s_tag      (quad_tag),
        .s_keep     (s_keep),
        .s_pad      (s_pad),
        .s_x        (qd_x),
        .s_y        (qd_y),
        .m_valid    (rt_valid),
        .m_ready    (rt_ready),
        .m_tag      (rt_tag),
        .m_px       (rt_px),
        .m_py       (rt_py),
        .m_t1       (rt_t1),
        .m_s1       (rt_s1),
        .m_s2       (rt_s2),
        .m_e01      (rt_e01),
        .m_e12      (rt_e12),
        .m_e23      (rt_e23),
        .m_e30      (rt_e30),
        .m_ed       (rt_ed),
        .m_qlast    ()
    );

    assign s_ready = rt_s_ready;

    // ---------------------------------------------------------------- 第 6 级：属性插值

    logic                    ip_s_ready;
    logic                    ip_valid, ip_ready;
    logic [NCH*AW32-1:0]     ip_val;
    logic [TAG_RW-1:0]       ip_tag;

    // 过滤：LANES = 1 时直通；多路时按片段的像素查 sru_lane_map，别的路的片段在这里吃掉。
    logic                    flt_valid;

    generate
        if (LANES == 1) begin : g_filter_single
            assign flt_valid = rt_valid;
            assign rt_ready  = ip_s_ready;
        end else begin : g_filter_multi
            logic [1:0]      flt_lane;
            logic [LAW-1:0]  flt_addr_unused;
            wire logic       flt_match;

            sru_lane_map #(.W(W), .H(H), .TLOG(TLOG), .LANES(LANES)) u_filter_map (
                .x    (rt_px[9:0]),
                .y    (rt_py[9:0]),
                .lane (flt_lane),
                .addr (flt_addr_unused)
            );

            assign flt_match = (flt_lane == 2'(LANE));
            assign flt_valid = rt_valid && flt_match;
            // 别的路的片段：吃掉（rt_ready = 1），不占用插值的反压；本路的片段跟插值一起停。
            assign rt_ready  = flt_match ? ip_s_ready : 1'b1;
        end
    endgenerate

    sru_quad_interp #(.TW(TAG_RW), .EW(44), .NCH(NCH), .AW(AW32)) u_interp (
        .clk     (clk),
        .rst     (rst),
        .s_valid (flt_valid),
        .s_ready (ip_s_ready),
        .s_tag   (rt_tag),
        .s_t1    (rt_t1),
        .s_s1    (rt_s1),
        .s_s2    (rt_s2),
        .s_e01   (rt_e01),
        .s_e12   (rt_e12),
        .s_e23   (rt_e23),
        .s_e30   (rt_e30),
        .s_ed    (rt_ed),
        .s_attr  (rt_tag[ATTR_W-1:0]),
        .m_valid (ip_valid),
        .m_ready (ip_ready),
        .m_tag   (ip_tag),
        .m_val   (ip_val)
    );

    // px / py 延迟线：与插值流水线同一个使能（插值单元的 s_ready），第 LAT 级与 m_valid 同拍。
    // 输入 valid 用过滤后的 flt_valid：被丢掉的片段不许推动延迟线。
    logic                    dly_valid [LAT];
    logic [11:0]             dly_px    [LAT];
    logic [11:0]             dly_py    [LAT];

    always_ff @(posedge clk) begin
        if (rst) begin
            for (int i = 0; i < LAT; i++) begin
                dly_valid[i] <= 1'b0;
                dly_px[i]    <= 12'd0;
                dly_py[i]    <= 12'd0;
            end
        end else if (ip_s_ready) begin
            dly_valid[0] <= flt_valid;
            dly_px[0]    <= rt_px;
            dly_py[0]    <= rt_py;
            for (int i = 1; i < LAT; i++) begin
                dly_valid[i] <= dly_valid[i-1];
                dly_px[i]    <= dly_px[i-1];
                dly_py[i]    <= dly_py[i-1];
            end
        end
    end

    // synthesis translate_off
    // 延迟线与插值输出必须逐拍对齐（LAT 不对或使能接错时立刻报出来）。
    always_ff @(posedge clk) begin
        if (!rst && (ip_valid !== dly_valid[LAT-1])) begin
            $display("FILL_LANE_ALIGN valid=%b dly=%b", ip_valid, dly_valid[LAT-1]);
            $fatal(1);
        end
    end
    // synthesis translate_on

    // ---------------------------------------------------------------- 片段后处理：u8 / v8
    // 金模型 `fill._pack_frame`：u8 = clip((u * 256 + 2^15) >> 16, 0, 255)，v8 同理。
    // u、v 是插值结果（32 位有符号），乘积与舍入项用 41 位有符号算，右移是算术右移。

    function automatic logic [7:0] clip8(input logic signed [40:0] v);
        if (v < 41'sd0) begin
            return 8'd0;
        end else if (v > 41'sd255) begin
            return 8'd255;
        end else begin
            return 8'(v);
        end
    endfunction

    wire logic signed [31:0] ip_u = $signed(ip_val[1*AW32 +: AW32]);
    wire logic signed [31:0] ip_v = $signed(ip_val[2*AW32 +: AW32]);

    wire logic signed [40:0] u8_pre = ({{9{ip_u[31]}}, ip_u} * 41'sd256 + 41'sd32768) >>> 16;
    wire logic signed [40:0] v8_pre = ({{9{ip_v[31]}}, ip_v} * 41'sd256 + 41'sd32768) >>> 16;

    wire logic [7:0] ip_u8 = clip8(u8_pre);
    wire logic [7:0] ip_v8 = clip8(v8_pre);

    wire logic [15:0] ip_low16  = {ip_u8, ip_v8};
    wire logic [27:0] ip_depth  = ip_val[DW-1:0];
    wire logic [13:0] ip_pid    = ip_tag[ATTR_W +: 14];

    wire logic signed [31:0] ip_nx = $signed(ip_val[3*AW32 +: AW32]);
    wire logic signed [31:0] ip_ny = $signed(ip_val[4*AW32 +: AW32]);
    wire logic signed [31:0] ip_nz = $signed(ip_val[5*AW32 +: AW32]);

    // ---------------------------------------------------------------- 第 7 级：片段法线归一化

    wire logic [NZ_TAG_W-1:0] nz_s_tag;
    assign nz_s_tag[NZ_LOW16_LSB +: 16] = ip_low16;
    assign nz_s_tag[NZ_DEPTH_LSB +: 28] = ip_depth;
    assign nz_s_tag[NZ_PID_LSB   +: 14] = ip_pid;
    assign nz_s_tag[NZ_PX_LSB    +: 12] = dly_px[LAT-1];
    assign nz_s_tag[NZ_PY_LSB    +: 12] = dly_py[LAT-1];

    logic                    nz_valid, nz_s_ready, nz_m_ready;
    logic [NZ_TAG_W-1:0]     nz_tag;
    logic [3*16-1:0]         nz_n;

    sru_normalize_q14 #(.TW(NZ_TAG_W), .W(32)) u_norm (
        .clk       (clk),
        .rst       (rst),
        .lut_we    (rlut_we),
        .lut_addr  (rlut_addr),
        .lut_wdata (rlut_wdata),
        .s_valid   (ip_valid),
        .s_ready   (nz_s_ready),
        .s_tag     (nz_s_tag),
        .s_vec     ({ip_nz, ip_ny, ip_nx}),
        .m_valid   (nz_valid),
        .m_ready   (nz_m_ready),
        .m_tag     (nz_tag),
        .m_n       (nz_n)
    );

    assign ip_ready = nz_s_ready;

    // ---------------------------------------------------------------- 第 8 级：G-buffer 打包

    wire logic [PK_TAG_W-1:0] pk_s_tag;
    assign pk_s_tag[PK_PID_LSB +: 14] = nz_tag[NZ_PID_LSB +: 14];
    assign pk_s_tag[PK_PX_LSB  +: 12] = nz_tag[NZ_PX_LSB  +: 12];
    assign pk_s_tag[PK_PY_LSB  +: 12] = nz_tag[NZ_PY_LSB  +: 12];

    logic                    pk_valid, pk_s_ready, pk_m_ready;
    logic [PK_TAG_W-1:0]     pk_tag;
    logic [27:0]             pk_depth;
    logic [63:0]             pk_word;

    sru_gbuf_pack #(.TW(PK_TAG_W)) u_pack (
        .clk       (clk),
        .rst       (rst),
        .lut_we    (lut_we),
        .lut_addr  (lut_addr),
        .lut_wdata (lut_wdata),
        .s_valid   (nz_valid),
        .s_ready   (pk_s_ready),
        .s_tag     (pk_s_tag),
        .s_depth   (nz_tag[NZ_DEPTH_LSB +: 28]),
        .s_n       ({nz_n[32 +: 16], nz_n[16 +: 16], nz_n[0 +: 16]}),
        .s_patch   (nz_tag[NZ_PID_LSB +: 14]),
        .s_low16   (nz_tag[NZ_LOW16_LSB +: 16]),
        .m_valid   (pk_valid),
        .m_ready   (pk_m_ready),
        .m_tag     (pk_tag),
        .m_depth   (pk_depth),
        .m_word    (pk_word)
    );

    assign nz_m_ready = pk_s_ready;

    // ---------------------------------------------------------------- 第 9 级：字地址与 z-buffer

    logic             zb_s_ready;
    logic             frag_valid;
    logic [LAW-1:0]   frag_addr;
    logic [DW-1:0]    frag_depth;
    logic [63:0]      frag_payload;
    logic [11:0]      frag_px;
    logic [11:0]      frag_py;

    // LANES = 1：addr = py * cam_width + px（12x12 乘法，结果不超过 2^20），与拆分前相同。
    // LANES > 1：addr = sru_lane_map 的路内地址（片段已经过滤过，lane 一定等于 LANE）。
    // 用标签里的像素坐标（与深度 / 字同一拍），再和它们一起打一拍。
    //
    // 片段颜色级：cfg_color_en = 1 时打包后的片段先过 sru_frag_color，否则直通（逐拍与没有它时相同）。
    wire logic frag_free = !frag_valid || zb_s_ready;
    logic                 fc_s_ready, fc_valid, fc_busy;
    logic [63:0]          fc_word;
    logic [PK_TAG_W+28-1:0] fc_user;

    sru_frag_color #(.UW(PK_TAG_W + 28)) u_color (
        .clk          (clk),
        .rst          (rst),
        .cfg_color_en (1'b1),
        .cfg_tex_base (cfg_tex_base),
        .cfg_dir_words(cfg_dir_words),
        .cfg_bnd_base (cfg_bnd_base),
        .frame_start  (start_clear),
        .s_valid      (pk_valid && cfg_color_en),
        .s_ready      (fc_s_ready),
        .s_pid        (pk_tag[PK_PID_LSB +: 14]),
        .s_word       (pk_word),
        .s_user       ({pk_tag, pk_depth}),
        .m_valid      (fc_valid),
        .m_ready      (frag_free),
        .m_word       (fc_word),
        .m_user       (fc_user),
        .rd_cmd_valid (rd_cmd_valid),
        .rd_cmd_ready (rd_cmd_ready),
        .rd_cmd_addr  (rd_cmd_addr),
        .rd_cmd_len   (rd_cmd_len),
        .rd_dat_valid (rd_dat_valid),
        .rd_dat_ready (rd_dat_ready),
        .rd_dat_data  (rd_dat_data),
        .rd_dat_last  (rd_dat_last),
        .busy         (fc_busy),
        .st_loads     (st_color_loads),
        .st_wait      (st_color_wait)
    );

    wire logic                q_valid = cfg_color_en ? fc_valid : pk_valid;
    wire logic [PK_TAG_W-1:0] q_tag   = cfg_color_en ? fc_user[28 +: PK_TAG_W] : pk_tag;
    wire logic [27:0]         q_depth = cfg_color_en ? fc_user[27:0] : pk_depth;
    wire logic [63:0]         q_word  = cfg_color_en ? fc_word : pk_word;

    wire logic [11:0] pk_px = q_tag[PK_PX_LSB +: 12];
    wire logic [11:0] pk_py = q_tag[PK_PY_LSB +: 12];
    logic [LAW-1:0] frag_addr_w;

    generate
        if (LANES == 1) begin : g_addr_single
            assign frag_addr_w = LAW'(24'(pk_py) * 24'(cam_width)
                                      + 24'(pk_px));
        end else begin : g_addr_multi
            logic [1:0]     frag_lane_unused;

            sru_lane_map #(.W(W), .H(H), .TLOG(TLOG), .LANES(LANES)) u_addr_map (
                .x    (pk_px[9:0]),
                .y    (pk_py[9:0]),
                .lane (frag_lane_unused),
                .addr (frag_addr_w)
            );
        end
    endgenerate

    assign pk_m_ready = cfg_color_en ? fc_s_ready : frag_free;

    always_ff @(posedge clk) begin
        if (rst) begin
            frag_valid <= 1'b0;
        end else if (frag_free) begin
            frag_valid   <= q_valid;
            frag_addr    <= frag_addr_w;
            frag_depth   <= q_depth;               // 插值深度的低 28 位
            frag_payload <= q_word;
            frag_px      <= pk_px;
            frag_py      <= pk_py;
        end
    end

    // z-buffer 的写入被接受事件送进 Hi-Z 块表；s_user 带像素的 (x, y)（各 10 位）。
    wire logic [19:0] acc_user;

    sru_zbuf_split #(.AW(LAW), .NPIX(NPIX), .DW(DW), .PW(64), .UW(20),
                     .KW(8), .KMSB(47), .DAW(26), .WQ(16)) u_zbuf (
        .clk         (clk),
        .rst         (rst),
        .start_clear (start_clear),
        .start_dump  (start_dump),
        .busy        (zbuf_busy),
        .s_valid     (frag_valid),
        .s_ready     (zb_s_ready),
        .s_addr      (frag_addr),
        .s_depth     (frag_depth),
        .s_payload   (frag_payload),
        .s_user      ({frag_py[9:0], frag_px[9:0]}),
        .acc_valid   (acc_valid),
        .acc_first   (acc_first),
        .acc_depth   (acc_depth),
        .acc_user    (acc_user),
        .m_valid     (m_valid),
        .m_ready     (m_ready),
        .m_addr      (m_addr),
        .m_filled    (m_filled),
        .m_depth     (m_depth),
        .m_payload   (m_word),
        .m_last      (m_last),
        .rd_valid    (rd_valid),
        .rd_ready    (rd_ready),
        .rd_addr     (rd_addr),
        .rd_ack      (rd_ack),
        .rd_filled   (rd_filled),
        .rd_depth    (rd_depth),
        .rd_payload  (rd_payload),
        .cfg_base    (cfg_gbuf_base),
        .d_valid     (gd_valid),
        .d_ready     (gd_ready),
        .d_write     (gd_write),
        .d_addr      (gd_addr),
        .d_wdata     (gd_wdata),
        .d_be        (gd_be),
        .d_rvalid    (gd_rvalid),
        .d_rdata     (gd_rdata)
    );

    assign acc_x = acc_user[9:0];
    assign acc_y = acc_user[19:10];

    // ---------------------------------------------------------------- 统计与忙

    always_ff @(posedge clk) begin
        if (rst || start_clear) begin
            stat_frags <= 32'd0;
        end else if (frag_valid && zb_s_ready) begin
            stat_frags <= stat_frags + 32'd1;
        end
    end

    // 并列回读：z-buffer 发出的 DDR 读命令分三类——整帧读出（start_dump 之后到
    // zbuf_busy 落下）、随机读（rd 请求握手到 rd_ack 之间）与并列回读（其余）。
    // 三类互不重叠：读出期间 random 读口被挡；并列只在空闲收片段时发生，那时
    // rd 口已经答完。所以「既不在读出、也没有随机读在途」时发出的读命令就是并列回读。
    logic dump_phase;
    logic rf_pending;

    always_ff @(posedge clk) begin
        if (rst || start_clear) begin
            dump_phase   <= 1'b0;
            rf_pending   <= 1'b0;
            st_tie_reads <= 32'd0;
        end else begin
            if (start_dump) begin
                dump_phase <= 1'b1;
            end else if (dump_phase && !zbuf_busy) begin
                dump_phase <= 1'b0;
            end

            if (rd_valid && rd_ready) begin
                rf_pending <= 1'b1;
            end
            if (rd_ack) begin
                rf_pending <= 1'b0;
            end

            if (gd_valid && gd_ready && !gd_write && !dump_phase && !rf_pending) begin
                st_tie_reads <= st_tie_reads + 32'd1;
            end
        end
    end

    assign busy = rt_valid | ip_valid
                | nz_valid | pk_valid | frag_valid
                | (cfg_color_en & (fc_valid | fc_busy))
                | !rt_s_ready | m_valid | zbuf_busy;

endmodule
`default_nettype wire
