`default_nettype none
// 多路填充的测试平台：一个 `sru_quad_front`，后面并排接 LANES 个 `sru_fill_lane`。
// 每个微四边形同时广播给所有路（所有路的 s_ready 都为高时才从前面取一条；不做按块分发，
// 那是下一个任务），不接 Hi-Z。
//
// 输入流与 `tb_gbuf_pipe` 相同：
//   lut ：256 项倒数查找表（投影与 G-buffer 打包）；
//   rlut：256 项 rsqrt 查找表（顶点法线与片段法线归一化）；
//   cam ：1 条相机参数；
//   in  ：每个根面片一条（pid + 16 个视图空间控制点）。
//
// 读出：渲染结束、所有路都空闲后，测试平台按行扫描顺序走每个像素，用 `sru_lane_map`
// 算出 (lane, addr)，从对应那一路的流式读口读，输出 (addr, filled, depth, word)。
// 全局 addr = py * 800 + px，与 `gbuf_pipe_*` 的期望记录一一对应。
//
// 结束前打印每一路的 stat_frags 与它们的和，以及 G-buffer DDR 口的
// gd_wr_cmds / gd_rd_cmds / gd_tie_reads（并列回读次数为各路之和）。
//
// G-buffer 的 DDR 口：每一路一组，经 sru_ddr_arb 共用一个命令口，接到
// tb_zbuf_split_ddr（随机命令反压、读数据 1–8 拍随机延迟、没写过的字节读出哈希）。
// 每一路的字基址 = GBUF_BASE + i * 2^(LAW-3)。
//
// 广播握手：只有所有路都 ready 的那一拍才把同一个四边形同时交给每一路（s_valid 用
// all_ready 限定）。否则先空出来的路会先收一次、另一路空出来时又收一次。
//
// 时钟 / 复位 / 看门狗与 tb_gbuf_pipe 相同；整帧（清空 + 渲染 + 逐像素流式读）比单路
// 读出多花几百万拍，看门狗同样放宽到 30,000,000 拍。

`include "lut_vec.svh"
`include "rlut_vec.svh"
`include "cam_vec.svh"
`include "in_vec.svh"
`include "out_vec.svh"

// 控制点按 DUT 的排法拼进 s_p：p[a][b][c] 在 [((a*4+b)*3+c)*32 +: 32]。
`define GP_CTRL(a, b, c) \
    assign s_p[(((a)*4 + (b))*3 + (c))*32 +: 32] = \
        src_data[IN_P_``a``_``b``_``c``_LSB +: 32];

module tb_fill_lanes #(
    parameter int W     = 800,
    parameter int H     = 600,
    parameter int TLOG  = 4,
    parameter int LANES = 4
) ();

    localparam int AW         = 19;
    localparam int DW         = 28;
    localparam int LAW        = sru_pkg::lane_law(W, H, TLOG, LANES);
    localparam int HALF_NS    = 5;             // 时钟周期 10 ns
    localparam int RST_CYCLES = 8;
    localparam longint unsigned TIMEOUT = 64'd30_000_000;
    localparam logic [25:0] GBUF_BASE  = 26'd4096;   // G-buffer 载荷区的 DDR 字基址
    localparam int          GBUF_WORDS = 1 << 17;

    logic              clk;
    logic              rst;
    longint unsigned   cycle;

    // lut 流
    logic              lut_valid;
    logic              lut_ready;
    logic [LUT_RW-1:0] lut_data;
    logic              lut_done;

    // rlut 流
    logic              rlut_valid;
    logic              rlut_ready;
    logic [RLUT_RW-1:0] rlut_data;
    logic              rlut_done;

    // cam 流
    logic              cam_valid;
    logic              cam_ready;
    logic [CAM_RW-1:0] cam_data;
    logic              cam_done;

    // in 流
    logic              src_valid;
    logic              src_ready;
    logic [IN_RW-1:0]  src_data;
    logic              src_done;

    // out 流
    logic              snk_valid;
    logic              snk_ready;
    logic [OUT_RW-1:0] snk_data;
    logic              snk_done;
    longint unsigned   sink_count;

    // DUT 端口
    logic              lut_we;
    logic [7:0]        lut_addr;
    logic [9:0]        lut_wdata;
    logic              rlut_we;
    logic [7:0]        rlut_addr;
    logic [19:0]       rlut_wdata;

    logic [15:0]       cam_focal;
    logic [31:0]       cam_near16_ctrl;
    logic [31:0]       cam_near16;
    logic [11:0]       cam_width;
    logic [11:0]       cam_height;
    logic [7:0]        cfg_g_q4;
    logic              cfg_bspline;

    logic              start_clear;

    // 根面片输入
    logic              s_valid;
    logic              s_ready;
    logic [13:0]       s_pid;
    logic [48*32-1:0]  s_p;

    // 输出记录
    logic [31:0]       out_addr;
    logic              out_filled;
    logic [27:0]       out_depth;
    logic [63:0]       out_word;
    logic              out_valid;

    // 前端输出（微四边形广播给所有路）
    logic              q_valid;
    logic              q_ready;
    logic              q_keep;
    logic [4*20-1:0]   q_x, q_y;
    logic [4*32-1:0]   q_d, q_u, q_v;
    logic [4*48-1:0]   q_ext;
    logic [13:0]       q_pid;
    logic [7:0]        q_local;
    logic              q_slast;
    logic              front_busy;
    logic              err_overflow;
    logic              err_range;

    // 每一路的状态与流式读口
    logic              lane_s_ready [LANES];
    logic              lane_busy    [LANES];
    logic [31:0]       lane_frags   [LANES];
    logic [LAW-1:0]    lane_sv_addr [LANES];
    logic              lane_sv_valid[LANES];
    logic              lane_sv_ready[LANES];
    logic              lane_sm_valid[LANES];
    logic              lane_sm_ready[LANES];
    logic              lane_sm_filled[LANES];
    logic [DW-1:0]     lane_sm_depth[LANES];
    logic [63:0]       lane_sm_word [LANES];
    logic [31:0]       lane_tie_reads[LANES];

    // G-buffer 的 DDR 口：每一路一组，经 sru_ddr_arb 共用
    logic [LANES-1:0]  lane_gd_valid, lane_gd_ready, lane_gd_write;
    logic [LANES*26-1:0] lane_gd_addr;
    logic [LANES*512-1:0] lane_gd_wdata;
    logic [LANES*64-1:0] lane_gd_be;
    logic [LANES-1:0]  lane_gd_rvalid;
    logic [511:0]      gbuf_rdata;
    logic [31:0]       gd_wr_cmds, gd_rd_cmds;
    logic [31:0]       st_tie_reads;
    logic              gd_valid, gd_ready, gd_write;
    logic [25:0]       gd_addr;
    logic [511:0]      gd_wdata;
    logic [63:0]       gd_be;
    logic              gd_rvalid;
    logic [511:0]      gd_rdata;

    // 测试平台的地址映射（读出用）
    logic [9:0]        map_x, map_y;
    logic [1:0]        map_lane;
    logic [LAW-1:0]    map_addr;

    logic              run;           // 两组查找表、相机参数与清空都就绪后才放行 in 流
    longint unsigned   render_start;
    longint unsigned   render_cycles;
    integer            idle_seen;

    // ---- 时钟 / 复位 / 周期 / 看门狗 ----
    initial begin
        clk = 1'b0;
        forever #(HALF_NS) clk = ~clk;
    end

    initial begin
        rst = 1'b1;
        repeat (RST_CYCLES) @(negedge clk);
        rst = 1'b0;
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            cycle <= 64'd0;
        end else begin
            cycle <= cycle + 64'd1;
            if (cycle >= TIMEOUT) begin
                $display("TB_TIMEOUT cycle=%0d", cycle);
                $fatal(1);
            end
        end
    end

    // ---- 倒数查找表流：写口不会反压，valid 即写 ----
    vec_source #(.RB(LUT_RB), .ARG("lut"), .SALT(2)) lut_src (
        .clk   (clk),
        .rst   (rst),
        .valid (lut_valid),
        .ready (lut_ready),
        .data  (lut_data),
        .done  (lut_done)
    );

    assign lut_ready = 1'b1;
    assign lut_we    = lut_valid;
    assign lut_addr  = lut_data[LUT_ADDR_LSB +: LUT_ADDR_W];
    assign lut_wdata = lut_data[LUT_DATA_LSB +: LUT_DATA_W];

    // ---- rsqrt 查找表流：写口不会反压，valid 即写 ----
    vec_source #(.RB(RLUT_RB), .ARG("rlut"), .SALT(4)) rlut_src (
        .clk   (clk),
        .rst   (rst),
        .valid (rlut_valid),
        .ready (rlut_ready),
        .data  (rlut_data),
        .done  (rlut_done)
    );

    assign rlut_ready = 1'b1;
    assign rlut_we    = rlut_valid;
    assign rlut_addr  = rlut_data[RLUT_ADDR_LSB +: RLUT_ADDR_W];
    assign rlut_wdata = rlut_data[RLUT_DATA_LSB +: RLUT_DATA_W];

    // ---- 相机流：1 条记录，收到就锁存 ----
    vec_source #(.RB(CAM_RB), .ARG("cam"), .SALT(3)) cam_src (
        .clk   (clk),
        .rst   (rst),
        .valid (cam_valid),
        .ready (cam_ready),
        .data  (cam_data),
        .done  (cam_done)
    );

    assign cam_ready = 1'b1;

    always_ff @(posedge clk) begin
        if (rst) begin
            cam_focal       <= 16'd0;
            cam_near16_ctrl <= 32'd0;
            cam_near16      <= 32'd0;
            cam_width       <= 12'd0;
            cam_height      <= 12'd0;
            cfg_g_q4        <= 8'd0;
            cfg_bspline     <= 1'b0;
        end else if (cam_valid) begin
            cam_focal       <= cam_data[CAM_FOCAL_LSB +: CAM_FOCAL_W];
            cam_near16_ctrl <= cam_data[CAM_NEAR16_CTRL_LSB +: CAM_NEAR16_CTRL_W];
            cam_near16      <= cam_data[CAM_NEAR16_LSB +: CAM_NEAR16_W];
            cam_width       <= cam_data[CAM_WIDTH_LSB +: CAM_WIDTH_W];
            cam_height      <= cam_data[CAM_HEIGHT_LSB +: CAM_HEIGHT_W];
            cfg_g_q4        <= cam_data[CAM_G_Q4_LSB +: CAM_G_Q4_W];
            cfg_bspline     <= cam_data[CAM_BSPLINE_LSB +: CAM_BSPLINE_W];
        end
    end

    // ---- 数据流：run 之前不放行（valid 压 0、ready 压 0，源会保持第一条记录） ----
    vec_source #(.RB(IN_RB), .ARG("in"), .SALT(0)) src (
        .clk   (clk),
        .rst   (rst),
        .valid (src_valid),
        .ready (src_ready),
        .data  (src_data),
        .done  (src_done)
    );

    assign s_valid   = src_valid && run;
    assign src_ready = s_ready && run;
    assign s_pid     = src_data[IN_PID_LSB +: 14];

    `GP_CTRL(0, 0, 0)
    `GP_CTRL(0, 0, 1)
    `GP_CTRL(0, 0, 2)
    `GP_CTRL(0, 1, 0)
    `GP_CTRL(0, 1, 1)
    `GP_CTRL(0, 1, 2)
    `GP_CTRL(0, 2, 0)
    `GP_CTRL(0, 2, 1)
    `GP_CTRL(0, 2, 2)
    `GP_CTRL(0, 3, 0)
    `GP_CTRL(0, 3, 1)
    `GP_CTRL(0, 3, 2)
    `GP_CTRL(1, 0, 0)
    `GP_CTRL(1, 0, 1)
    `GP_CTRL(1, 0, 2)
    `GP_CTRL(1, 1, 0)
    `GP_CTRL(1, 1, 1)
    `GP_CTRL(1, 1, 2)
    `GP_CTRL(1, 2, 0)
    `GP_CTRL(1, 2, 1)
    `GP_CTRL(1, 2, 2)
    `GP_CTRL(1, 3, 0)
    `GP_CTRL(1, 3, 1)
    `GP_CTRL(1, 3, 2)
    `GP_CTRL(2, 0, 0)
    `GP_CTRL(2, 0, 1)
    `GP_CTRL(2, 0, 2)
    `GP_CTRL(2, 1, 0)
    `GP_CTRL(2, 1, 1)
    `GP_CTRL(2, 1, 2)
    `GP_CTRL(2, 2, 0)
    `GP_CTRL(2, 2, 1)
    `GP_CTRL(2, 2, 2)
    `GP_CTRL(2, 3, 0)
    `GP_CTRL(2, 3, 1)
    `GP_CTRL(2, 3, 2)
    `GP_CTRL(3, 0, 0)
    `GP_CTRL(3, 0, 1)
    `GP_CTRL(3, 0, 2)
    `GP_CTRL(3, 1, 0)
    `GP_CTRL(3, 1, 1)
    `GP_CTRL(3, 1, 2)
    `GP_CTRL(3, 2, 0)
    `GP_CTRL(3, 2, 1)
    `GP_CTRL(3, 2, 2)
    `GP_CTRL(3, 3, 0)
    `GP_CTRL(3, 3, 1)
    `GP_CTRL(3, 3, 2)

    // ---- 前端 ----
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
        .cfg_disp_en     (1'b0),          // 这个顶层不带顶点位移
        .cfg_tex_base    (25'd0),
        .cfg_dir_words   (25'd0),
        .cfg_bnd_base    (25'd0),
        .frame_start     (1'b0),
        .rd_cmd_valid    (),
        .rd_cmd_ready    (1'b0),
        .rd_cmd_addr     (),
        .rd_cmd_len      (),
        .rd_dat_valid    (1'b0),
        .rd_dat_ready    (),
        .rd_dat_data     (512'd0),
        .rd_dat_last     (1'b0),
        .err_disp        (),
        .cfg_owner_en    (1'b0),          // 属主复制关（没有位移）
        .s_eid           (64'd0),
        .s_flip          (4'd0),
        .s_count         (12'd0),
        .oq_valid        (),
        .oq_ready        (1'b0),
        .oq_eid          (),
        .oq_e            (),
        .oq_num0         (),
        .oq_flip         (),
        .oq_n            (),
        .or_valid        (1'b0),
        .or_ready        (),
        .or_t            (5'd0),
        .or_hit          (1'b0),
        .or_x            (20'sd0),
        .or_y            (20'sd0),
        .or_d            (28'd0),
        .or_dvalid       (1'b0),
        .or_last         (1'b0),
        .err_owner       (),
        .st_owner_queries(),
        .st_owner_edge   (),
        .st_owner_corner (),
        .st_owner_wait   (),
        .s_valid         (s_valid),
        .s_ready         (s_ready),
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
        .tap_ready       (1'b1),
        .busy            (front_busy),
        .err_overflow    (err_overflow),
        .err_range       (err_range)
    );

    // ---- 并排的 LANES 路填充；所有路都 ready 才握手 ----
    // 广播必须按「所有路都 ready」这一拍同时交给每一路：只把 q_valid 直接接给每一路
    // 时，先空出来的那一路会先收下这一条，等另一路也空出来时又收一次（新 z-buffer
    // 会反压，两路进度可以差很多）。s_valid 用 all_ready 限定后，每一路只在同一个
    // 握手上收一次。
    logic quad_ready_all;

    always_comb begin
        quad_ready_all = 1'b1;
        for (int i = 0; i < LANES; i++) quad_ready_all = quad_ready_all && lane_s_ready[i];
    end

    genvar gi;
    generate
        for (gi = 0; gi < LANES; gi++) begin : g_lane
            // 本路的 DDR 字基址：每路 2^(LAW-3) 个字（= 2^LAW 个像素），用移位。
            wire logic [25:0] lane_gbuf_base = GBUF_BASE + (26'(gi) << (LAW - 3));

            sru_fill_lane #(.W(W), .H(H), .LANES(LANES), .LANE(gi), .TLOG(TLOG)) u_lane (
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
                .cfg_color_en (1'b0),            // 这里不带片段颜色
                .cfg_tex_base (25'd0),
                .cfg_dir_words(25'd0),
                .cfg_bnd_base (25'd0),
                .cfg_gbuf_base(lane_gbuf_base),
                .rd_cmd_valid (),
                .rd_cmd_ready (1'b0),
                .rd_cmd_addr  (),
                .rd_cmd_len   (),
                .rd_dat_valid (1'b0),
                .rd_dat_ready (),
                .rd_dat_data  (512'd0),
                .rd_dat_last  (1'b0),
                .st_color_loads(),
                .st_color_wait (),
                .s_valid     (q_valid && quad_ready_all),
                .s_ready     (lane_s_ready[gi]),
                .s_keep      (q_keep),
                .s_pad       ('0),
                .s_x         (q_x),
                .s_y         (q_y),
                .s_d         (q_d),
                .s_u         (q_u),
                .s_v         (q_v),
                .s_ext       (q_ext),
                .s_pid       (q_pid),
                .s_local     (q_local),
                .s_slast     (q_slast),
                .start_clear (start_clear),
                .start_dump  (1'b0),           // 多路读出用随机读口
                .busy        (lane_busy[gi]),
                .zbuf_busy   (),
                .stat_frags  (lane_frags[gi]),
                .st_tie_reads(lane_tie_reads[gi]),
                .gd_valid    (lane_gd_valid[gi]),
                .gd_ready    (lane_gd_ready[gi]),
                .gd_write    (lane_gd_write[gi]),
                .gd_addr     (lane_gd_addr[gi*26 +: 26]),
                .gd_wdata    (lane_gd_wdata[gi*512 +: 512]),
                .gd_be       (lane_gd_be[gi*64 +: 64]),
                .gd_rvalid   (lane_gd_rvalid[gi]),
                .gd_rdata    (gbuf_rdata),
                .acc_valid   (),
                .acc_first   (),
                .acc_depth   (),
                .acc_x       (),
                .acc_y       (),
                .m_valid     (),
                .m_ready     (1'b1),
                .m_addr      (),
                .m_filled    (),
                .m_depth     (),
                .m_word      (),
                .m_last      (),
                .sv_valid    (lane_sv_valid[gi]),
                .sv_ready    (lane_sv_ready[gi]),
                .sv_addr     (lane_sv_addr[gi]),
                .sm_valid    (lane_sm_valid[gi]),
                .sm_ready    (lane_sm_ready[gi]),
                .sm_filled   (lane_sm_filled[gi]),
                .sm_depth    (lane_sm_depth[gi]),
                .sm_payload  (lane_sm_word[gi]),
                .sv_busy     ()
            );
        end
    endgenerate

    // ---- G-buffer 的 DDR 口：各路经 sru_ddr_arb 共用一个命令口 + 复用 z-buffer 拆分
    //      单元的 DDR 模型（随机命令反压、读数据 1–8 拍随机延迟）----
    sru_ddr_arb #(.N(LANES), .QD(16), .DAW(26)) u_gd_arb (
        .clk       (clk),
        .rst       (rst),
        .s_d_valid (lane_gd_valid),
        .s_d_ready (lane_gd_ready),
        .s_d_write (lane_gd_write),
        .s_d_addr  (lane_gd_addr),
        .s_d_wdata (lane_gd_wdata),
        .s_d_be    (lane_gd_be),
        .s_d_rvalid(lane_gd_rvalid),
        .s_d_rdata (gbuf_rdata),
        .m_d_valid (gd_valid),
        .m_d_ready (gd_ready),
        .m_d_write (gd_write),
        .m_d_addr  (gd_addr),
        .m_d_wdata (gd_wdata),
        .m_d_be    (gd_be),
        .m_d_rvalid(gd_rvalid),
        .m_d_rdata (gd_rdata)
    );

    tb_zbuf_split_ddr #(.MEM_WORDS(GBUF_WORDS), .DAW(26)) u_gbuf_ddr (
        .clk     (clk),
        .rst     (rst),
        .d_valid (gd_valid),
        .d_ready (gd_ready),
        .d_write (gd_write),
        .d_addr  (gd_addr),
        .d_wdata (gd_wdata),
        .d_be    (gd_be),
        .d_rvalid(gd_rvalid),
        .d_rdata (gd_rdata),
        .wr_cmds (gd_wr_cmds),
        .rd_cmds (gd_rd_cmds)
    );

    always_comb begin
        st_tie_reads = 32'd0;
        for (int i = 0; i < LANES; i++) st_tie_reads = st_tie_reads + lane_tie_reads[i];
    end

    always_comb begin
        q_ready = quad_ready_all;
    end

    // ---- 读出用的地址映射 ----
    sru_lane_map #(.W(W), .H(H), .TLOG(TLOG), .LANES(LANES)) u_map (
        .x    (map_x),
        .y    (map_y),
        .lane (map_lane),
        .addr (map_addr)
    );

    // ---- 输出记录：addr(32 无符号) filled(1) depth(28) word(64) ----
    always_comb begin
        snk_data = '0;
        snk_data[OUT_ADDR_LSB   +: OUT_ADDR_W]   = out_addr;
        snk_data[OUT_FILLED_LSB +: OUT_FILLED_W] = out_filled;
        snk_data[OUT_DEPTH_LSB  +: OUT_DEPTH_W]  = out_depth;
        snk_data[OUT_WORD_LSB   +: OUT_WORD_W]   = out_word;
    end

    assign snk_valid = out_valid;

    vec_sink #(.RB(OUT_RB), .ARG("out"), .SALT(1)) sink (
        .clk   (clk),
        .rst   (rst),
        .valid (snk_valid),
        .ready (snk_ready),
        .data  (snk_data),
        .done  (snk_done),
        .count (sink_count)
    );

    // ---- 忙 / 空闲判定 ----
    function automatic logic lanes_busy();
        logic b;
        b = 1'b0;
        for (int i = 0; i < LANES; i++) b = b || lane_busy[i];
        return b;
    endfunction

    function automatic logic lanes_all_busy();
        logic b;
        b = 1'b1;
        for (int i = 0; i < LANES; i++) b = b && lane_busy[i];
        return b;
    endfunction

    task automatic wait_all_busy_high();
        do @(posedge clk); while (!lanes_all_busy());
    endtask

    task automatic wait_all_busy_low();
        do @(posedge clk); while (lanes_busy());
    endtask

    // ---- 帧控制与读出 ----
    initial begin
        run           = 1'b0;
        start_clear   = 1'b0;
        render_start  = 0;
        render_cycles = 0;
        out_valid     = 1'b0;
        out_addr      = 32'd0;
        out_filled    = 1'b0;
        out_depth     = 28'd0;
        out_word      = 64'd0;
        for (int i = 0; i < LANES; i++) begin
            lane_sv_valid[i] = 1'b0;
            lane_sv_addr[i]  = '0;
            lane_sm_ready[i] = 1'b0;
        end

        wait (rst == 1'b0);
        repeat (2) @(posedge clk);

        // 1) 清空所有路的 z-buffer（存储器没有初值）
        start_clear = 1'b1;
        @(posedge clk);
        start_clear = 1'b0;
        wait_all_busy_high();
        wait_all_busy_low();

        // 2) 两组查找表与相机参数都装好之后放行 in 流
        wait (lut_done && rlut_done && cam_done);
        render_start = cycle;
        run = 1'b1;

        // 3) in 送完，再等前端与所有路排空（连续 8 拍都空）
        wait (src_done);
        idle_seen = 0;
        while (idle_seen < 8) begin
            @(posedge clk);
            if (front_busy || lanes_busy()) begin
                idle_seen = 0;
            end else begin
                idle_seen = idle_seen + 1;
            end
        end
        render_cycles = cycle - render_start;

        // 4) 按行扫描顺序逐像素从对应路的流式读口读。请求要等 sv_ready 为高才
        //    握手（流式读口有空闲字缓冲、槽 FIFO 有位置时才收），之后等 sm_valid，
        //    结果按请求顺序回来。一次一个请求，方便按行扫描顺序组输出记录。
        for (int y = 0; y < H; y++) begin
            for (int x = 0; x < W; x++) begin
                map_x = 10'(x);
                map_y = 10'(y);
                @(negedge clk);
                for (int i = 0; i < LANES; i++) begin
                    lane_sv_valid[i] = (i == int'(map_lane));
                end
                lane_sv_addr[int'(map_lane)] = map_addr;
                while (!lane_sv_ready[int'(map_lane)]) @(negedge clk);
                @(posedge clk);                 // 请求在沿上被选中那一路收下
                @(negedge clk);
                lane_sv_valid[int'(map_lane)] = 1'b0;

                lane_sm_ready[int'(map_lane)] = 1'b1;
                while (!lane_sm_valid[int'(map_lane)]) @(negedge clk);

                out_addr   = 32'(y * W + x);
                out_filled = lane_sm_filled[int'(map_lane)];
                out_depth  = lane_sm_depth[int'(map_lane)];
                out_word   = lane_sm_word[int'(map_lane)];
                out_valid  = 1'b1;
                @(posedge clk);                 // 结果握手
                @(negedge clk);
                lane_sm_ready[int'(map_lane)] = 1'b0;
                // 已经在一个 negedge 上：ready 只在下个 posedge 更新，先看当前值。
                while (!snk_ready) @(negedge clk);
                @(posedge clk);                 // 输出握手
                @(negedge clk);
                out_valid = 1'b0;
            end
        end

        repeat (200) @(posedge clk);
        sink.close();
        if (err_overflow || err_range) begin
            $display("TB_PIPE_ERROR overflow=%0b range=%0b", err_overflow, err_range);
            $fatal(1);
        end
        begin : print_stats
            integer frag_sum;
            frag_sum = 0;
            for (int i = 0; i < LANES; i++) begin
                $display("TB_STAT lane_%0d_frags=%0d", i, lane_frags[i]);
                frag_sum = frag_sum + int'(lane_frags[i]);
            end
            $display("TB_STAT frags_total=%0d", frag_sum);
        end
        $display("TB_STAT render_cycles=%0d", render_cycles);
        $display("TB_STAT gd_wr_cmds=%0d gd_rd_cmds=%0d gd_tie_reads=%0d",
                 gd_wr_cmds, gd_rd_cmds, st_tie_reads);
        $display("TB_DONE records=%0d cycles=%0d", sink_count, cycle);
        $finish;
    end

endmodule

// 两个固定的路数（用例顶层的名字里带路数；参数不能用命令行覆盖）。
module tb_fill_lanes2 ();
    tb_fill_lanes #(.LANES(2)) u_tb ();
endmodule

module tb_fill_lanes4 ();
    tb_fill_lanes #(.LANES(4)) u_tb ();
endmodule

`undef GP_CTRL
`default_nettype wire
