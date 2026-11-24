`default_nettype none
// 多路填充顶层 `sru_gbuf_lanes` 的测试平台：根面片 → LANES 路填充 → 800x600 的
// 深度 + 64 位 G-buffer。STITCH_EN = 1 时输入记录多带邻接表字段，并打开缝合。
//
// 输入流与 `tb_gbuf_pipe` 相同：
//   lut ：256 项倒数查找表（投影与 G-buffer 打包）；
//   rlut：256 项 rsqrt 查找表（顶点法线与片段法线归一化）；
//   cam ：1 条相机参数；
//   in  ：每个根面片一条（pid + 16 个视图空间控制点；STITCH_EN = 1 时 pid 后面还有
//         eid0..3 / flip / count0..3）。
// 输出流 out 与 `tb_gbuf_pipe` 相同：每个像素一条（addr 32 无符号、filled 1、
// depth 28、word 64），共 NPIX 条。读出走 DUT 自己的 start_dump / m_* 状态机
// （它按行扫描顺序从各路的随机读口读），不再由测试平台逐像素发随机读。
//
// 流程：复位 → 装两组查找表、锁存相机 → start_clear → 等 zbuf_busy 落下 → 放行 in →
// in 送完 → （缝合时给一拍 frame_flush）→ 等 idle（连续 64 拍没有数据）→ start_dump →
// 收完 NPIX 条 → 检查错误标志（含 err_stitch）→ TB_DONE。打印
// TB_STAT render_cycles=<放行输入到 idle 的拍数>、quads / hiz_culled / seam_quads、
// 每一路的 lane_quads / lane_frags 与 upd_dropped（更新 FIFO 满时丢掉的事件数）。
// 帧时间分解：`tb_gbuf_prof` 只在 render 区间里统计前端各级、属主复制、缝合单元、位移级、
// 每一路填充与 DDR 读口的拍数，帧末打印若干以 `TB_STAT prof_` 开头的行；只观察、不驱动
// DUT，不影响上面这些行与 TB_DONE。
//
// 参数 LANES（1 / 2 / 4）、HIZ_EN（0 / 1）、STITCH_EN（0 / 1）与 DISP_EN（0 / 1）
// 由下面的顶层固定（用例名里带路数、Hi-Z、缝合与位移开关）。DISP_EN = 1 时照
// `tb_gbuf_pipe` 的接法读一条配置流 +cfg=（16 字节，含 owner_en / color_en）并把
// +img= 映像装进测试平台里的 DDR 读口模型（共用 `tb_gbuf_pipe_ddr`）；默认 0 时读口
// 钉死、行为与接入位移之前逐拍相同。时钟 / 复位 / 看门狗与 tb_gbuf_pipe 相同；
// 清空 4 路 z-buffer、渲染、再按行读出 480000 个像素，看门狗放宽到 30,000,000 拍
// （DISP_EN = 1 时 200,000,000 拍）。记录格式见 tools/rtl/vec.py，*_vec.svh 由仿真入口生成。
//
// G-buffer 的 DDR 口：DUT 的 gd_* 接到 tb_zbuf_split_ddr（随机命令反压、读数据
// 1–8 拍随机延迟、没写过的字节读出哈希），基址 GBUF_BASE = 4096。结束时多打印
// TB_STAT gd_wr_cmds=<n> gd_rd_cmds=<n> gd_tie_reads=<n>（并列回读为各路之和）。

`include "lut_vec.svh"
`include "rlut_vec.svh"
`include "cam_vec.svh"
`include "in_vec.svh"
`include "out_vec.svh"

// 控制点按 DUT 的排法拼进 s_p：p[a][b][c] 在 [((a*4+b)*3+c)*32 +: 32]。
`define GP_CTRL(a, b, c) \
    assign s_p[(((a)*4 + (b))*3 + (c))*32 +: 32] = \
        src_data[IN_P_``a``_``b``_``c``_LSB +: 32];

module tb_gbuf_lanes #(
    parameter int W         = 800,
    parameter int H         = 600,
    parameter int TLOG      = 4,
    parameter int LANES     = 4,
    parameter int HIZ_EN    = 0,        // 1 = 打开四边形级 Hi-Z
    parameter int STITCH_EN = 0,        // 1 = 打开缝合（普通微四边形 + 缝合三角形一起进填充）
    parameter int DISP_EN   = 0         // 1 = 顶点位移 / 属主复制 / 片段颜色打开，DDR 读口模型接上
) ();

    localparam int AW         = 19;
    localparam int DW         = 28;
    localparam int HALF_NS    = 5;             // 时钟周期 10 ns
    localparam int RST_CYCLES = 8;
    localparam longint unsigned TIMEOUT = (DISP_EN != 0) ? 64'd200_000_000
                                                         : 64'd30_000_000;
    // G-buffer 载荷区的 DDR 字基址（非 0）；每一路的字区间由 DUT 用移位算。
    localparam logic [25:0] GBUF_BASE  = 26'd4096;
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
    logic              start_dump;
    logic              frame_flush;
    logic              zbuf_busy;
    logic              idle;
    logic [31:0]       stat_quads;
    logic [31:0]       stat_hiz_culled;
    logic [31:0]       stat_seam_quads;
    logic [31:0]       stat_lane_quads [LANES];
    logic [31:0]       stat_lane_frags [LANES];
    logic [31:0]       stat_upd_dropped;
    logic [31:0]       st_tie_reads;

    // G-buffer 的 DDR 口（各路 z-buffer 载荷经 DUT 里的 sru_ddr_arb）与统计
    logic              gd_valid, gd_ready, gd_write;
    logic [25:0]       gd_addr;
    logic [511:0]      gd_wdata;
    logic [63:0]       gd_be;
    logic              gd_rvalid;
    logic [511:0]      gd_rdata;
    logic [31:0]       gd_wr_cmds, gd_rd_cmds;

    localparam logic   CFG_HIZ_EN    = (HIZ_EN != 0);
    localparam logic   CFG_STITCH_EN = (STITCH_EN != 0);
    localparam logic   CFG_DISP_EN   = (DISP_EN != 0);

    // 配置流记录的字节布局（与 tb_gbuf_pipe.sv / tools/rtl/cases_gbuf_disp.py 相同）。
    localparam int CFG_RB            = 16;
    localparam int CFG_RW            = 8 * CFG_RB;
    localparam int CFG_DISP_EN_LSB   = 120;
    localparam int CFG_TEX_BASE_LSB  = 88;
    localparam int CFG_DIR_WORDS_LSB = 56;
    localparam int CFG_BND_BASE_LSB  = 24;
    localparam int CFG_OWNER_EN_LSB  = 16;
    localparam int CFG_COLOR_EN_LSB  = 8;

    // 缝合用例的根面片记录在 pid 后面多 9 个字段（eid0..3、flip、count0..3）。
    // 偏移由 `in_vec.svh` 的 IN_PID_LSB 推出来；不缝合的用例没有这些字段，偏移落在
    // 控制点字段上，但 CFG_STITCH_EN = 0 时不会用到。
    localparam int     IN_EID0_LSB   = IN_PID_LSB - 16;
    localparam int     IN_EID1_LSB   = IN_PID_LSB - 32;
    localparam int     IN_EID2_LSB   = IN_PID_LSB - 48;
    localparam int     IN_EID3_LSB   = IN_PID_LSB - 64;
    localparam int     IN_FLIP_LSB   = IN_PID_LSB - 72;
    localparam int     IN_COUNT0_LSB = IN_PID_LSB - 80;
    localparam int     IN_COUNT1_LSB = IN_PID_LSB - 88;
    localparam int     IN_COUNT2_LSB = IN_PID_LSB - 96;
    localparam int     IN_COUNT3_LSB = IN_PID_LSB - 104;

    logic              s_valid;
    logic              s_ready;
    logic [13:0]       s_pid;
    logic [4*16-1:0]   s_eid;
    logic [3:0]        s_flip;
    logic [4*3-1:0]    s_count;
    logic [48*32-1:0]  s_p;

    logic              m_valid;
    logic              m_ready;
    logic [AW-1:0]     m_addr;
    logic              m_filled;
    logic [DW-1:0]     m_depth;
    logic [63:0]       m_word;
    logic              m_last;

    logic              err_overflow;
    logic              err_range;
    logic              err_stitch;
    logic              err_disp;
    logic              err_owner;

    // 位移 / 属主复制 / 颜色：配置流、DDR 读口与统计
    logic [24:0]       cfg_tex_base;
    logic [24:0]       cfg_dir_words;
    logic [24:0]       cfg_bnd_base;
    logic              cfg_disp_en;
    logic              cfg_owner_en;
    logic              cfg_color_en;
    logic              cfg_ok;
    logic [31:0]       st_color_loads;
    logic [31:0]       st_color_wait;
    logic [31:0]       st_owner_queries, st_owner_edge, st_owner_corner, st_owner_wait;
    logic              rd_cmd_valid;
    logic              rd_cmd_ready;
    logic [24:0]       rd_cmd_addr;
    logic [6:0]        rd_cmd_len;
    logic              rd_dat_valid;
    logic              rd_dat_ready;
    logic [511:0]      rd_dat_data;
    logic              rd_dat_last;
    logic              img_read_done;
    logic [31:0]       ddr_cmds;
    logic [31:0]       ddr_words;

    logic              run;           // 两组查找表、相机参数与清空都就绪后才放行 in 流
    longint unsigned   render_start;
    longint unsigned   render_cycles;
    logic              prof_run;      // render 区间（与 render_cycles 同一段）：帧时间分解用
    logic [31:0]       prof_cycles;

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

    // ---- 配置流：DISP_EN = 1 时读 +cfg= 的一条记录，锁存各字段 ----
    // 与 tb_gbuf_pipe.sv 一样在时间 0 读完；DISP_EN = 0 时不打开文件，字段全 0。
    initial begin
        int                fd;
        int                nread;
        string             path;
        logic [CFG_RW-1:0] rec;

        cfg_tex_base  = 25'd0;
        cfg_dir_words = 25'd0;
        cfg_bnd_base  = 25'd0;
        cfg_disp_en   = 1'b0;
        cfg_owner_en  = 1'b0;
        cfg_color_en  = 1'b0;
        cfg_ok        = 1'b0;
        if (CFG_DISP_EN) begin
            path = "";
            void'($value$plusargs("cfg=%s", path));
            if (path == "") begin
                $display("TB_CFG_NOARG");
                $fatal(1);
            end
            fd = $fopen(path, "rb");
            if (fd == 0) begin
                $display("TB_CFG_OPEN path=%s", path);
                $fatal(1);
            end
            nread = $fread(rec, fd);
            $fclose(fd);
            if (nread != CFG_RB) begin
                $display("TB_CFG_SHORT bytes=%0d record_bytes=%0d", nread, CFG_RB);
                $fatal(1);
            end
            cfg_disp_en   = 1'(rec[CFG_DISP_EN_LSB   +: 1]);
            cfg_tex_base  = 25'(rec[CFG_TEX_BASE_LSB  +: 25]);
            cfg_dir_words = 25'(rec[CFG_DIR_WORDS_LSB +: 25]);
            cfg_bnd_base  = 25'(rec[CFG_BND_BASE_LSB  +: 25]);
            cfg_owner_en  = 1'(rec[CFG_OWNER_EN_LSB  +: 1]);
            cfg_color_en  = 1'(rec[CFG_COLOR_EN_LSB  +: 1]);
        end
        cfg_ok = 1'b1;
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
    assign s_eid     = CFG_STITCH_EN
                     ? {src_data[IN_EID3_LSB +: 16], src_data[IN_EID2_LSB +: 16],
                        src_data[IN_EID1_LSB +: 16], src_data[IN_EID0_LSB +: 16]}
                     : '0;
    assign s_flip    = CFG_STITCH_EN ? src_data[IN_FLIP_LSB +: 4] : 4'd0;
    assign s_count   = CFG_STITCH_EN
                     ? {src_data[IN_COUNT3_LSB +: 3], src_data[IN_COUNT2_LSB +: 3],
                        src_data[IN_COUNT1_LSB +: 3], src_data[IN_COUNT0_LSB +: 3]}
                     : '0;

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

    // ---- 被测顶层：一个前端 + 一个 Hi-Z + LANES 路填充 ----
    sru_gbuf_lanes #(.NPIX(W * H), .AW(AW), .W(W), .H(H),
                     .LANES(LANES), .TLOG(TLOG)) dut (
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
        .cfg_hiz_en      (CFG_HIZ_EN),
        .cfg_stitch_en   (CFG_STITCH_EN),
        .cfg_disp_en     (cfg_disp_en),
        .cfg_tex_base    (cfg_tex_base),
        .cfg_dir_words   (cfg_dir_words),
        .cfg_bnd_base    (cfg_bnd_base),
        .cfg_gbuf_base   (GBUF_BASE),
        .rd_cmd_valid    (rd_cmd_valid),
        .rd_cmd_ready    (rd_cmd_ready),
        .rd_cmd_addr     (rd_cmd_addr),
        .rd_cmd_len      (rd_cmd_len),
        .rd_dat_valid    (rd_dat_valid),
        .rd_dat_ready    (rd_dat_ready),
        .rd_dat_data     (rd_dat_data),
        .rd_dat_last     (rd_dat_last),
        .gd_valid        (gd_valid),
        .gd_ready        (gd_ready),
        .gd_write        (gd_write),
        .gd_addr         (gd_addr),
        .gd_wdata        (gd_wdata),
        .gd_be           (gd_be),
        .gd_rvalid       (gd_rvalid),
        .gd_rdata        (gd_rdata),
        .err_disp        (err_disp),
        .cfg_owner_en    (cfg_owner_en),
        .cfg_color_en    (cfg_color_en),
        .st_color_loads  (st_color_loads),
        .st_color_wait   (st_color_wait),
        .err_owner       (err_owner),
        .st_owner_queries(st_owner_queries),
        .st_owner_edge   (st_owner_edge),
        .st_owner_corner (st_owner_corner),
        .st_owner_wait   (st_owner_wait),
        .start_clear     (start_clear),
        .start_dump      (start_dump),
        .frame_flush     (frame_flush),
        .zbuf_busy       (zbuf_busy),
        .idle            (idle),
        .stat_quads      (stat_quads),
        .stat_hiz_culled (stat_hiz_culled),
        .stat_seam_quads (stat_seam_quads),
        .stat_lane_quads (stat_lane_quads),
        .stat_lane_frags (stat_lane_frags),
        .stat_upd_dropped(stat_upd_dropped),
        .st_tie_reads    (st_tie_reads),
        .s_valid         (s_valid),
        .s_ready         (s_ready),
        .s_pid           (s_pid),
        .s_eid           (s_eid),
        .s_flip          (s_flip),
        .s_count         (s_count),
        .s_p             (s_p),
        .m_valid         (m_valid),
        .m_ready         (m_ready),
        .m_addr          (m_addr),
        .m_filled        (m_filled),
        .m_depth         (m_depth),
        .m_word          (m_word),
        .m_last          (m_last),
        .err_overflow    (err_overflow),
        .err_range       (err_range),
        .err_stitch      (err_stitch)
    );

    // ---- 帧时间分解（只观察 DUT，不驱动任何信号；新行以 TB_STAT prof_ 开头）----
    logic [15:0]       prof_color_loads [LANES];
    logic [31:0]       prof_color_wait  [LANES];
    logic [1:0]        prof_ct_state [LANES];
    logic              prof_ct_out_pending [LANES];
    logic              prof_ct_i_fire [LANES];
    logic              prof_ct_ld_fire [LANES];
    logic [LANES-1:0]  prof_zb_ready;

    genvar gp;
    generate
        for (gp = 0; gp < LANES; gp++) begin : g_prof
            assign prof_color_loads[gp] = dut.lane_color_loads[gp];
            assign prof_color_wait[gp]  = dut.lane_color_wait[gp];
            assign prof_zb_ready[gp]    = dut.g_lane[gp].u_lane.zb_s_ready;
            assign prof_ct_state[gp]       = dut.g_lane[gp].u_lane.u_color.state_q;
            assign prof_ct_out_pending[gp] = (dut.g_lane[gp].u_lane.u_color.out_q != 5'd0);
            assign prof_ct_i_fire[gp]      = dut.g_lane[gp].u_lane.u_color.ldr_i_valid
                                           && dut.g_lane[gp].u_lane.u_color.ldr_i_ready;
            assign prof_ct_ld_fire[gp]     = dut.g_lane[gp].u_lane.u_color.ldr_ld_valid
                                           && dut.g_lane[gp].u_lane.u_color.ldr_ld_ready;
        end
    endgenerate

    tb_gbuf_prof #(.LANES(LANES), .NM(LANES + 1)) u_prof (
        .clk           (clk),
        .rst           (rst),
        .en            (prof_run),
        .q_valid       (dut.q_valid),
        .q_ready       (dut.q_ready),
        .stm_valid     (dut.st_m_valid),
        .stm_ready     (dut.st_m_ready),
        .sp_valid      (dut.u_front.u_front.u_split.m_valid),
        .sp_ready      (dut.u_front.u_front.u_split.m_ready),
        .dc_valid      (dut.u_front.u_front.u_dicer.m_valid),
        .dc_ready      (dut.u_front.u_front.u_dicer.m_ready),
        .vx_valid      (dut.u_front.u_vertex.m_valid),
        .vx_ready      (dut.u_front.u_vertex.m_ready),
        .nt_valid      (dut.u_front.u_normal.m_valid),
        .nt_ready      (dut.u_front.u_normal.m_ready),
        .pj_valid      (dut.u_front.u_project.m_valid),
        .pj_ready      (dut.u_front.u_project.m_ready),
        .as_valid      (dut.u_front.u_assemble.m_valid),
        .as_ready      (dut.u_front.u_assemble.m_ready),
        .ow_state      (dut.u_front.u_owner.state),
        .ow_s_valid    (dut.u_front.u_owner.s_valid),
        .ow_s_ready    (dut.u_front.u_owner.s_ready),
        .ow_m_valid    (dut.u_front.u_owner.m_valid),
        .ow_m_ready    (dut.u_front.u_owner.m_ready),
        .ow_queries    (st_owner_queries),
        .ow_edge       (st_owner_edge),
        .ow_corner     (st_owner_corner),
        .vd_state      (dut.u_front.u_vdisp.state_q),
        .vd_out_pending(dut.u_front.u_vdisp.out_q != 6'd0),
        .vd_i_fire     (dut.u_front.u_vdisp.ldr_i_valid
                        && dut.u_front.u_vdisp.ldr_i_ready),
        .vd_ld_fire    (dut.u_front.u_vdisp.ldr_ld_valid
                        && dut.u_front.u_vdisp.ldr_ld_ready),
        .vd_s_valid    (dut.u_front.jr_valid),
        .vd_s_ready    (dut.u_front.vdi_ready),
        .vd_loads      (dut.u_front.u_vdisp.st_loads),
        .ldr_cmd_valid (dut.u_front.u_vdisp.u_loader.rd_cmd_valid),
        .ldr_cmd_ready (dut.u_front.u_vdisp.u_loader.rd_cmd_ready),
        .st_state      (dut.u_stitch.t_state),
        .st_cap_take   (dut.u_stitch.cap_take),
        .st_cap_rec    (dut.u_stitch.cap_m_rec),
        .st_bg_empty   (dut.u_stitch.bg_empty),
        .st_pairs      (dut.u_stitch.st_pairs_r),
        .ln_valid      (dut.lq_valid),
        .ln_ready      (dut.lane_s_ready),
        .ln_zb_ready   (prof_zb_ready),
        .ln_lq_full    (dut.lq_full),
        .ln_color_loads(prof_color_loads),
        .ln_color_wait (prof_color_wait),
        .ct_state      (prof_ct_state),
        .ct_out_pending(prof_ct_out_pending),
        .ct_i_fire     (prof_ct_i_fire),
        .ct_ld_fire    (prof_ct_ld_fire),
        .dp_valid      (dut.hz_m_valid),
        .dp_ready      (dut.hz_m_ready),
        .hz_s_valid    (dut.hz_s_valid),
        .hz_s_ready    (dut.hz_s_ready),
        .hz_m_valid    (dut.hz_m_valid),
        .hz_m_ready    (dut.hz_m_ready),
        .m_cmd_valid   (rd_cmd_valid),
        .m_cmd_ready   (rd_cmd_ready),
        .m_dat_valid   (rd_dat_valid),
        .m_dat_ready   (rd_dat_ready),
        .m_dat_last    (rd_dat_last),
        .s_cmd_valid   ({dut.lane_rd_cmd_valid, dut.fr_rd_cmd_valid}),
        .s_cmd_ready   ({dut.lane_rd_cmd_ready, dut.fr_rd_cmd_ready}),
        .s_dat_valid   ({dut.lane_rd_dat_valid, dut.fr_rd_dat_valid}),
        .s_dat_ready   ({dut.lane_rd_dat_ready, dut.fr_rd_dat_ready}),
        .cycles        (prof_cycles)
    );

    // ---- DDR 读口模型：DISP_EN = 1 时接上；= 0 时把读口钉死（与接入前逐拍相同）----
    generate
        if (DISP_EN != 0) begin : g_ddr
            tb_gbuf_pipe_ddr u_ddr (
                .clk       (clk),
                .rst       (rst),
                .base      (cfg_tex_base),
                .cmd_valid (rd_cmd_valid),
                .cmd_ready (rd_cmd_ready),
                .cmd_addr  (rd_cmd_addr),
                .cmd_len   (rd_cmd_len),
                .dat_valid (rd_dat_valid),
                .dat_ready (rd_dat_ready),
                .dat_data  (rd_dat_data),
                .dat_last  (rd_dat_last),
                .img_done  (img_read_done),
                .n_cmds    (ddr_cmds),
                .n_words   (ddr_words)
            );
        end else begin : g_no_ddr
            assign rd_cmd_ready  = 1'b0;
            assign rd_dat_valid  = 1'b0;
            assign rd_dat_data   = 512'd0;
            assign rd_dat_last   = 1'b0;
            assign img_read_done = 1'b1;
        end
    endgenerate

    // ---- G-buffer 的 DDR 口模型（复用 z-buffer 拆分单元的 DDR 模型）----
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

    // ---- 输出记录：addr(32 无符号) filled(1) depth(28) word(64) ----
    // 不足一字节的字段在字节槽里右对齐（与 tb_gbuf_pipe 相同）。
    always_comb begin
        snk_data = '0;
        snk_data[OUT_ADDR_LSB   +: OUT_ADDR_W]   = 32'(m_addr);
        snk_data[OUT_FILLED_LSB +: OUT_FILLED_W] = m_filled;
        snk_data[OUT_DEPTH_LSB  +: OUT_DEPTH_W]  = m_depth;
        snk_data[OUT_WORD_LSB   +: OUT_WORD_W]   = m_word;
    end

    assign snk_valid = m_valid;
    assign m_ready   = snk_ready;

    vec_sink #(.RB(OUT_RB), .ARG("out"), .SALT(1)) sink (
        .clk   (clk),
        .rst   (rst),
        .valid (snk_valid),
        .ready (snk_ready),
        .data  (snk_data),
        .done  (snk_done),
        .count (sink_count)
    );

    // ---- 帧控制 ----
    task automatic wait_busy_high();
        do @(posedge clk); while (!zbuf_busy);
    endtask

    task automatic wait_busy_low();
        do @(posedge clk); while (zbuf_busy);
    endtask

    initial begin
        run           = 1'b0;
        start_clear   = 1'b0;
        start_dump    = 1'b0;
        frame_flush   = 1'b0;
        render_start  = 0;
        render_cycles = 0;
        prof_run      = 1'b0;

        wait (rst == 1'b0);
        repeat (2) @(posedge clk);

        // 1) 清空所有路的 z-buffer 与 Hi-Z 块表（存储器没有初值）
        start_clear = 1'b1;
        @(posedge clk);
        start_clear = 1'b0;
        wait_busy_high();
        wait_busy_low();

        // 2) 两组查找表与相机参数都装好之后放行 in 流（位移打开时还要等映像装完）
        wait (lut_done && rlut_done && cam_done && cfg_ok && img_read_done);
        render_start = cycle;
        run = 1'b1;
        prof_run = 1'b1;

        // 3) in 送完：缝合时给一拍 frame_flush（这一帧的根面片都送完了），
        //    再等整条通路排空（idle 连续 64 拍）。不缝合时 DUT 不看 frame_flush，
        //    不发脉冲，保持原有用例的拍数。
        wait (src_done);
        if (STITCH_EN != 0) begin
            @(posedge clk);
            frame_flush = 1'b1;
            @(posedge clk);
            frame_flush = 1'b0;
        end
        wait (idle);
        render_cycles = cycle - render_start;
        prof_run = 1'b0;

        // 4) 按行扫描顺序从各路的随机读口读出（DUT 的读出状态机）
        start_dump = 1'b1;
        @(posedge clk);
        start_dump = 1'b0;
        wait (snk_done);

        repeat (200) @(posedge clk);
        sink.close();
        if (err_overflow || err_range || err_stitch ||
            (CFG_DISP_EN && (err_disp || err_owner))) begin
            $display("TB_PIPE_ERROR overflow=%0b range=%0b stitch=%0b disp=%0b owner=%0b",
                     err_overflow, err_range, err_stitch, err_disp, err_owner);
            $fatal(1);
        end
        $display("TB_STAT render_cycles=%0d", render_cycles);
        $display("TB_STAT quads=%0d hiz_culled=%0d", stat_quads, stat_hiz_culled);
        $display("TB_STAT seam_quads=%0d", stat_seam_quads);
        begin : print_stats
            longint unsigned quad_sum;
            quad_sum = 0;
            for (int i = 0; i < LANES; i++) begin
                $display("TB_STAT lane_%0d_quads=%0d lane_%0d_frags=%0d",
                         i, stat_lane_quads[i], i, stat_lane_frags[i]);
                quad_sum = quad_sum + stat_lane_quads[i];
            end
            $display("TB_STAT lane_quads_total=%0d", quad_sum);
        end
        $display("TB_STAT upd_dropped=%0d", stat_upd_dropped);
        if (CFG_DISP_EN)
            $display("TB_STAT ddr_cmds=%0d ddr_words=%0d", ddr_cmds, ddr_words);
        if (CFG_DISP_EN && cfg_color_en)
            $display("TB_STAT color_loads=%0d color_wait_cycles=%0d",
                     st_color_loads, st_color_wait);
        if (CFG_DISP_EN && cfg_owner_en)
            $display("TB_STAT owner_queries=%0d owner_edge_hits=%0d owner_corner_changed=%0d owner_wait_cycles=%0d",
                     st_owner_queries, st_owner_edge, st_owner_corner, st_owner_wait);
        $display("TB_STAT gd_wr_cmds=%0d gd_rd_cmds=%0d gd_tie_reads=%0d",
                 gd_wr_cmds, gd_rd_cmds, st_tie_reads);
        u_prof.report(render_cycles);
        $display("TB_DONE records=%0d cycles=%0d", sink_count, cycle);
        $finish;
    end

endmodule

// 6 个固定组合的顶层（用例名里带路数与 Hi-Z 开关；参数不能用命令行覆盖）。
module tb_gbuf_lanes_1 ();
    tb_gbuf_lanes #(.LANES(1), .HIZ_EN(0)) u_tb ();
endmodule

module tb_gbuf_lanes_1_hiz ();
    tb_gbuf_lanes #(.LANES(1), .HIZ_EN(1)) u_tb ();
endmodule

module tb_gbuf_lanes_2 ();
    tb_gbuf_lanes #(.LANES(2), .HIZ_EN(0)) u_tb ();
endmodule

module tb_gbuf_lanes_2_hiz ();
    tb_gbuf_lanes #(.LANES(2), .HIZ_EN(1)) u_tb ();
endmodule

module tb_gbuf_lanes_4 ();
    tb_gbuf_lanes #(.LANES(4), .HIZ_EN(0)) u_tb ();
endmodule

module tb_gbuf_lanes_4_hiz ();
    tb_gbuf_lanes #(.LANES(4), .HIZ_EN(1)) u_tb ();
endmodule

// 缝合打开（Hi-Z 关）：用例 `gbuf_lanes{1,2,4}_stitch_teapot` 等。
module tb_gbuf_lanes_1_stitch ();
    tb_gbuf_lanes #(.LANES(1), .HIZ_EN(0), .STITCH_EN(1)) u_tb ();
endmodule

module tb_gbuf_lanes_2_stitch ();
    tb_gbuf_lanes #(.LANES(2), .HIZ_EN(0), .STITCH_EN(1)) u_tb ();
endmodule

module tb_gbuf_lanes_4_stitch ();
    tb_gbuf_lanes #(.LANES(4), .HIZ_EN(0), .STITCH_EN(1)) u_tb ();
endmodule

// 缝合和 Hi-Z 都开：用例 `gbuf_lanes4_stitch_teapot_hiz` 用它。
module tb_gbuf_lanes_4_stitch_hiz ();
    tb_gbuf_lanes #(.LANES(4), .HIZ_EN(1), .STITCH_EN(1)) u_tb ();
endmodule

// 顶点位移 + 属主复制 + 颜色（缝合开，Hi-Z 关）：用例 `gbuf_lanes<N>_color_*_off` 用它。
module tb_gbuf_lanes_1_disp ();
    tb_gbuf_lanes #(.LANES(1), .HIZ_EN(0), .STITCH_EN(1), .DISP_EN(1)) u_tb ();
endmodule

module tb_gbuf_lanes_2_disp ();
    tb_gbuf_lanes #(.LANES(2), .HIZ_EN(0), .STITCH_EN(1), .DISP_EN(1)) u_tb ();
endmodule

module tb_gbuf_lanes_4_disp ();
    tb_gbuf_lanes #(.LANES(4), .HIZ_EN(0), .STITCH_EN(1), .DISP_EN(1)) u_tb ();
endmodule

// 同上再打开 Hi-Z：用例 `gbuf_lanes<N>_color_*_on` 用它。
module tb_gbuf_lanes_1_disp_hiz ();
    tb_gbuf_lanes #(.LANES(1), .HIZ_EN(1), .STITCH_EN(1), .DISP_EN(1)) u_tb ();
endmodule

module tb_gbuf_lanes_2_disp_hiz ();
    tb_gbuf_lanes #(.LANES(2), .HIZ_EN(1), .STITCH_EN(1), .DISP_EN(1)) u_tb ();
endmodule

module tb_gbuf_lanes_4_disp_hiz ();
    tb_gbuf_lanes #(.LANES(4), .HIZ_EN(1), .STITCH_EN(1), .DISP_EN(1)) u_tb ();
endmodule

`undef GP_CTRL
`default_nettype wire
