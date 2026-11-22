`default_nettype none
// 端到端整帧测试平台：`sru_gbuf_pipe` 的读出流 → `sru_shade` → `sru_frame_writer`
// → DDR 写口模型，三路输出流给比较器。
//
// 数据流（全部 valid/ready 直连，没有任何 FIFO 解耦，三类监视接收端的反压都会一路
// 传回 z-buffer 的读出）：
//
//   gbuf 读出（m_*，按地址顺序、行优先，480000 条）
//     → gb 监视（第 1 路输出：addr / filled / depth / word）
//     → sru_shade（材质表、灯光照 tb_shade.sv 灌；px/py = addr % 800 / addr / 800）
//     → rgb 监视（第 2 路输出：addr / R / G / B；地址经一条 128 项小 FIFO 跟着流水线）
//     → sru_frame_writer（cfg_base = 0，一帧 800x600）
//     → DDR 写口模型（照 tb_frame_writer.sv：命令 / 数据两路各自随机反压、命令队列、
//       检查每条命令的字数与 dat_last）→ fb 监视（第 3 路输出：字地址 / 512 位数据）
//
// 输入流（前六路是 G-buffer 通路，后六路是着色器）：
//   cfg  位移配置 1 条（16 字节，布局同 tb_gbuf_pipe.sv；这里 disp_en / owner_en /
//        color_en 都是 1，基址来自正式资产映像）
//   img  DDR 映像的 512 位字（tb_gbuf_pipe_ddr 读口模型）
//   lut / rlut / cam / in  同 tb_gbuf_pipe.sv
//   pm / mat / s2l / l2s / rsq / scfg  同 tb_shade.sv（scfg 就是它的 cfg，改名是为了
//        与位移配置的 cfg 区分）
//
// 流程：复位 → 装两组查找表、相机、位移配置、映像 → start_clear → 等 zbuf_busy 落下
// → 放行 in → in 送完 → 一拍 frame_flush → 等 idle → 记 render_cycles → start_dump
// → 等三路监视都收满 → 检查错误标志 → 打印统计 → TB_DONE。
//
// 打印：TB_STAT render_cycles=<放行输入到 idle 的拍数> shade_cycles=<start_dump 到
// 最后一个像素被帧写出单元收下的拍数> wr_cmds=<写命令条数> wr_words=<写入的字数>，
// 以及 tb_gbuf_pipe 已有的 quads / hiz_culled / seam_quads / ddr_cmds / ddr_words /
// color_loads / owner_*。G-buffer 的 DDR 口另接一个 tb_zbuf_split_ddr（基址
// GBUF_BASE = 4096），结束时多打印 gd_wr_cmds / gd_rd_cmds / gd_tie_reads。
//
// 记录格式见 tools/rtl/vec.py，*_vec.svh 由仿真入口生成。看门狗 32,000,000 拍
// （整帧约 5–8 百万拍，映像装载约 47 万拍）；测试平台另有一个 20 万拍无进展的检查，
// 用来把「丢了一个像素、帧写不完」变成快速失败而不是等到看门狗。

`include "cfg_vec.svh"
`include "img_vec.svh"
`include "lut_vec.svh"
`include "rlut_vec.svh"
`include "cam_vec.svh"
`include "in_vec.svh"
`include "pm_vec.svh"
`include "mat_vec.svh"
`include "s2l_vec.svh"
`include "l2s_vec.svh"
`include "rsq_vec.svh"
`include "scfg_vec.svh"
`include "gb_vec.svh"
`include "rgb_vec.svh"
`include "fb_vec.svh"


// 控制点按 DUT 的排法拼进 s_p（与 tb_gbuf_pipe.sv 相同）。
`define GP_CTRL(a, b, c) \
    assign s_p[(((a)*4 + (b))*3 + (c))*32 +: 32] = \
        src_data[IN_P_``a``_``b``_``c``_LSB +: 32];

module tb_frame_e2e ();

    localparam int WIDTH      = 800;
    localparam int HEIGHT     = 600;
    localparam int AW         = 19;
    localparam int DW         = 28;
    localparam int NPIX       = WIDTH * HEIGHT;
    localparam int HALF_NS    = 5;             // 时钟周期 10 ns
    localparam int RST_CYCLES = 8;
    localparam int AFIFO      = 128;           // 着色输出地址小 FIFO（流水线 36 级）
    localparam int CMQ        = 8;             // DDR 写口模型的命令队列深度
    localparam int FRAME_WORDS = (WIDTH / 16) * HEIGHT;
    localparam logic [25:0] GBUF_BASE  = 26'd4096;   // G-buffer 载荷区的 DDR 字基址
    localparam int          GBUF_WORDS = 1 << 17;
    localparam longint unsigned TIMEOUT = 64'd32_000_000;

    // 配置流记录的字节布局（与 tb_gbuf_pipe.sv、tools/rtl/cases_gbuf_disp.py 一致）。
    localparam int CFG_RB            = 16;
    localparam int CFG_RW            = 8 * CFG_RB;
    localparam int CFG_DISP_EN_LSB   = 120;
    localparam int CFG_TEX_BASE_LSB  = 88;
    localparam int CFG_DIR_WORDS_LSB = 56;
    localparam int CFG_BND_BASE_LSB  = 24;
    localparam int CFG_OWNER_EN_LSB  = 16;
    localparam int CFG_COLOR_EN_LSB  = 8;

    // 帧缓冲的写基址（规范第 5 节的第一个槽）。
    localparam logic [24:0] FB_BASE = 25'd0;

    logic              clk;
    logic              rst;
    longint unsigned   cycle;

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

    // ================================================================ G-buffer 通路的输入
    logic              lut_valid, lut_ready;
    logic [LUT_RW-1:0] lut_data;
    logic              lut_done;

    logic              rlut_valid, rlut_ready;
    logic [RLUT_RW-1:0] rlut_data;
    logic              rlut_done;

    logic              cam_valid, cam_ready;
    logic [CAM_RW-1:0] cam_data;
    logic              cam_done;

    logic              src_valid, src_ready;
    logic [IN_RW-1:0]  src_data;
    logic              src_done;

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

    vec_source #(.RB(LUT_RB), .ARG("lut"), .SALT(2)) lut_src (
        .clk (clk), .rst (rst), .valid (lut_valid), .ready (lut_ready),
        .data (lut_data), .done (lut_done)
    );
    assign lut_ready = 1'b1;
    assign lut_we    = lut_valid;
    assign lut_addr  = lut_data[LUT_ADDR_LSB +: LUT_ADDR_W];
    assign lut_wdata = lut_data[LUT_DATA_LSB +: LUT_DATA_W];

    vec_source #(.RB(RLUT_RB), .ARG("rlut"), .SALT(4)) rlut_src (
        .clk (clk), .rst (rst), .valid (rlut_valid), .ready (rlut_ready),
        .data (rlut_data), .done (rlut_done)
    );
    assign rlut_ready = 1'b1;
    assign rlut_we    = rlut_valid;
    assign rlut_addr  = rlut_data[RLUT_ADDR_LSB +: RLUT_ADDR_W];
    assign rlut_wdata = rlut_data[RLUT_DATA_LSB +: RLUT_DATA_W];

    vec_source #(.RB(CAM_RB), .ARG("cam"), .SALT(3)) cam_src (
        .clk (clk), .rst (rst), .valid (cam_valid), .ready (cam_ready),
        .data (cam_data), .done (cam_done)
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

    // ---- 位移配置：时间 0 读一条记录（与 tb_gbuf_pipe.sv 相同）----
    logic [24:0] cfg_tex_base;
    logic [24:0] cfg_dir_words;
    logic [24:0] cfg_bnd_base;
    logic        cfg_disp_en;
    logic        cfg_owner_en;
    logic        cfg_color_en;
    logic        cfg_ok;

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
        cfg_ok = 1'b1;
    end

    vec_source #(.RB(IN_RB), .ARG("in"), .SALT(0)) src (
        .clk (clk), .rst (rst), .valid (src_valid), .ready (src_ready),
        .data (src_data), .done (src_done)
    );

    logic              run;
    logic              s_valid;
    logic              s_ready;
    logic [13:0]       s_pid;
    logic [4*16-1:0]   s_eid;
    logic [3:0]        s_flip;
    logic [4*3-1:0]    s_count;
    logic [48*32-1:0]  s_p;

    // 邻接表字段的偏移（同 tb_gbuf_pipe.sv），本测试平台恒开缝合，都会用到。
    localparam int IN_EID0_LSB   = IN_PID_LSB - 16;
    localparam int IN_EID1_LSB   = IN_PID_LSB - 32;
    localparam int IN_EID2_LSB   = IN_PID_LSB - 48;
    localparam int IN_EID3_LSB   = IN_PID_LSB - 64;
    localparam int IN_FLIP_LSB   = IN_PID_LSB - 72;
    localparam int IN_COUNT0_LSB = IN_PID_LSB - 80;
    localparam int IN_COUNT1_LSB = IN_PID_LSB - 88;
    localparam int IN_COUNT2_LSB = IN_PID_LSB - 96;
    localparam int IN_COUNT3_LSB = IN_PID_LSB - 104;

    assign s_valid   = src_valid && run;
    assign src_ready = s_ready && run;
    assign s_pid     = src_data[IN_PID_LSB +: 14];
    assign s_eid     = {src_data[IN_EID3_LSB +: 16], src_data[IN_EID2_LSB +: 16],
                        src_data[IN_EID1_LSB +: 16], src_data[IN_EID0_LSB +: 16]};
    assign s_flip    = src_data[IN_FLIP_LSB +: 4];
    assign s_count   = {src_data[IN_COUNT3_LSB +: 3], src_data[IN_COUNT2_LSB +: 3],
                        src_data[IN_COUNT1_LSB +: 3], src_data[IN_COUNT0_LSB +: 3]};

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

    // ================================================================ 着色器的输入
    logic              pm_valid, pm_ready;
    logic [PM_RW-1:0]  pm_data;
    logic              pm_done;

    logic               mat_valid, mat_ready;
    logic [MAT_RW-1:0]  mat_data;
    logic               mat_done;

    logic              s2l_valid, s2l_ready;
    logic [S2L_RW-1:0] s2l_data;
    logic              s2l_done;

    logic              l2s_valid, l2s_ready;
    logic [L2S_RW-1:0] l2s_data;
    logic              l2s_done;

    logic              rsq_valid, rsq_ready;
    logic [RSQ_RW-1:0] rsq_data;
    logic              rsq_done;

    logic              scfg_valid, scfg_ready;
    logic [SCFG_RW-1:0] scfg_data;
    logic              scfg_done;

    logic [143:0] shade_light_dir;
    logic [188:0] shade_light_w;
    logic [47:0]  shade_hemi_dir;
    logic [62:0]  shade_hemi_sky;
    logic [62:0]  shade_hemi_ground;
    logic [15:0]  shade_inv2f;
    logic [9:0]   shade_width, shade_height;
    logic [7:0]   shade_bg;
    logic         shade_unlit_eyes;

    vec_source #(.RB(PM_RB), .ARG("pm"), .SALT(7)) pm_src (
        .clk (clk), .rst (rst), .valid (pm_valid), .ready (pm_ready),
        .data (pm_data), .done (pm_done)
    );
    assign pm_ready = 1'b1;

    vec_source #(.RB(MAT_RB), .ARG("mat"), .SALT(8)) mat_src (
        .clk (clk), .rst (rst), .valid (mat_valid), .ready (mat_ready),
        .data (mat_data), .done (mat_done)
    );
    assign mat_ready = 1'b1;

    vec_source #(.RB(S2L_RB), .ARG("s2l"), .SALT(9)) s2l_src (
        .clk (clk), .rst (rst), .valid (s2l_valid), .ready (s2l_ready),
        .data (s2l_data), .done (s2l_done)
    );
    assign s2l_ready = 1'b1;

    vec_source #(.RB(L2S_RB), .ARG("l2s"), .SALT(10)) l2s_src (
        .clk (clk), .rst (rst), .valid (l2s_valid), .ready (l2s_ready),
        .data (l2s_data), .done (l2s_done)
    );
    assign l2s_ready = 1'b1;

    vec_source #(.RB(RSQ_RB), .ARG("rsq"), .SALT(11)) rsq_src (
        .clk (clk), .rst (rst), .valid (rsq_valid), .ready (rsq_ready),
        .data (rsq_data), .done (rsq_done)
    );
    assign rsq_ready = 1'b1;

    vec_source #(.RB(SCFG_RB), .ARG("scfg"), .SALT(12)) scfg_src (
        .clk (clk), .rst (rst), .valid (scfg_valid), .ready (scfg_ready),
        .data (scfg_data), .done (scfg_done)
    );
    assign scfg_ready = 1'b1;

    always_ff @(posedge clk) begin
        if (rst) begin
            shade_light_dir   <= 144'd0;
            shade_light_w     <= 189'd0;
            shade_hemi_dir    <= 48'd0;
            shade_hemi_sky    <= 63'd0;
            shade_hemi_ground <= 63'd0;
            shade_inv2f       <= 16'd0;
            shade_width       <= 10'd0;
            shade_height      <= 10'd0;
            shade_bg          <= 8'd0;
            shade_unlit_eyes  <= 1'b0;
        end else if (scfg_valid) begin
            shade_light_dir   <= {scfg_data[SCFG_L2Z_LSB +: 16],
                                  scfg_data[SCFG_L2Y_LSB +: 16],
                                  scfg_data[SCFG_L2X_LSB +: 16],
                                  scfg_data[SCFG_L1Z_LSB +: 16],
                                  scfg_data[SCFG_L1Y_LSB +: 16],
                                  scfg_data[SCFG_L1X_LSB +: 16],
                                  scfg_data[SCFG_L0Z_LSB +: 16],
                                  scfg_data[SCFG_L0Y_LSB +: 16],
                                  scfg_data[SCFG_L0X_LSB +: 16]};
            shade_light_w     <= {scfg_data[SCFG_W_2_2_LSB +: 21],
                                  scfg_data[SCFG_W_2_1_LSB +: 21],
                                  scfg_data[SCFG_W_2_0_LSB +: 21],
                                  scfg_data[SCFG_W_1_2_LSB +: 21],
                                  scfg_data[SCFG_W_1_1_LSB +: 21],
                                  scfg_data[SCFG_W_1_0_LSB +: 21],
                                  scfg_data[SCFG_W_0_2_LSB +: 21],
                                  scfg_data[SCFG_W_0_1_LSB +: 21],
                                  scfg_data[SCFG_W_0_0_LSB +: 21]};
            shade_hemi_dir    <= {scfg_data[SCFG_HZ_LSB +: 16],
                                  scfg_data[SCFG_HY_LSB +: 16],
                                  scfg_data[SCFG_HX_LSB +: 16]};
            shade_hemi_sky    <= {scfg_data[SCFG_SKY_B_LSB +: 21],
                                  scfg_data[SCFG_SKY_G_LSB +: 21],
                                  scfg_data[SCFG_SKY_R_LSB +: 21]};
            shade_hemi_ground <= {scfg_data[SCFG_GND_B_LSB +: 21],
                                  scfg_data[SCFG_GND_G_LSB +: 21],
                                  scfg_data[SCFG_GND_R_LSB +: 21]};
            shade_inv2f       <= scfg_data[SCFG_INV2F_LSB +: 16];
            shade_width       <= scfg_data[SCFG_WIDTH_LSB +: 10];
            shade_height      <= scfg_data[SCFG_HEIGHT_LSB +: 10];
            shade_bg          <= scfg_data[SCFG_BG_LSB +: 8];
            shade_unlit_eyes  <= scfg_data[SCFG_UNLIT_EYES_LSB];
        end
    end

    // ================================================================ 被测：G-buffer 通路
    logic              start_clear, start_dump, frame_flush;
    logic              zbuf_busy, idle;
    logic [31:0]       stat_quads, stat_hiz_culled, stat_seam_quads;
    logic              gb_m_valid, gb_m_ready;
    logic [AW-1:0]     gb_m_addr;
    logic              gb_m_filled;
    logic [DW-1:0]     gb_m_depth;
    logic [63:0]       gb_m_word;
    logic              gb_m_last;
    logic              err_overflow, err_range, err_stitch;
    logic              err_disp, err_owner;
    logic [15:0]       st_color_loads;
    logic [31:0]       st_color_wait;
    logic [31:0]       st_owner_queries, st_owner_edge, st_owner_corner, st_owner_wait;

    logic              rd_cmd_valid, rd_cmd_ready;
    logic [24:0]       rd_cmd_addr;
    logic [6:0]        rd_cmd_len;
    logic              rd_dat_valid, rd_dat_ready;
    logic [511:0]      rd_dat_data;
    logic              rd_dat_last;
    logic              img_read_done;
    logic [31:0]       ddr_cmds, ddr_words;

    // G-buffer 的 DDR 口（z-buffer 载荷）与统计
    logic              gd_valid, gd_ready, gd_write;
    logic [25:0]       gd_addr;
    logic [511:0]      gd_wdata;
    logic [63:0]       gd_be;
    logic              gd_rvalid;
    logic [511:0]      gd_rdata;
    logic [31:0]       gd_wr_cmds, gd_rd_cmds;
    logic [31:0]       st_tie_reads;

    sru_gbuf_pipe #(.NPIX(NPIX), .AW(AW)) dut_gbuf (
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
        .cfg_hiz_en      (1'b0),
        .cfg_stitch_en   (1'b1),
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
        .st_tie_reads    (st_tie_reads),
        .s_valid         (s_valid),
        .s_ready         (s_ready),
        .s_pid           (s_pid),
        .s_eid           (s_eid),
        .s_flip          (s_flip),
        .s_count         (s_count),
        .s_p             (s_p),
        .m_valid         (gb_m_valid),
        .m_ready         (gb_m_ready),
        .m_addr          (gb_m_addr),
        .m_filled        (gb_m_filled),
        .m_depth         (gb_m_depth),
        .m_word          (gb_m_word),
        .m_last          (gb_m_last),
        .err_overflow    (err_overflow),
        .err_range       (err_range),
        .err_stitch      (err_stitch)
    );

    // DDR 读口模型（与 tb_gbuf_pipe_disp 相同）。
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

    // G-buffer 的 DDR 口模型（复用 z-buffer 拆分单元的 DDR 模型：随机命令反压、
    // 读数据 1–8 拍随机延迟、没写过的字节读出来是地址哈希）。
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

    // ================================================================ G-buffer 读出 → 着色
    // px / py 由像素地址拆出来（行优先，addr = py * 800 + px）。用常数除法，
    // 只在测试平台里用。
    function automatic logic [9:0] pix_x(input logic [AW-1:0] a);
        pix_x = 10'(int'(a) % WIDTH);
    endfunction

    function automatic logic [9:0] pix_y(input logic [AW-1:0] a);
        pix_y = 10'(int'(a) / WIDTH);
    endfunction

    logic        sh_s_valid, sh_s_ready;
    logic        sh_s_covered;
    logic [63:0] sh_s_word;
    logic [9:0]  sh_s_px, sh_s_py;
    logic        sh_s_last;
    logic        sh_m_valid, sh_m_ready;
    logic [23:0] sh_m_rgb;
    logic        sh_m_last;

    // 着色输出地址小 FIFO：输入握手时压入 gbuf 的地址，输出握手时弹出。
    logic [AW-1:0] af_mem [0:AFIFO-1];
    logic [6:0]    af_wr, af_rd;
    logic [7:0]    af_cnt;

    wire logic gb_fire = gb_m_valid && gb_m_ready;
    wire logic sh_in_fire = sh_s_valid && sh_s_ready;

    always_ff @(posedge clk) begin
        if (rst) begin
            af_wr  <= 7'd0;
            af_rd  <= 7'd0;
            af_cnt <= 8'd0;
        end else begin
            if (sh_in_fire) begin
                if (af_cnt == 8'(AFIFO)) begin
                    $display("TB_AFIFO_FULL addr=%0d", gb_m_addr);
                    $fatal(1);
                end
                af_mem[af_wr] <= gb_m_addr;
                af_wr         <= (af_wr == AFIFO - 1) ? 7'd0 : af_wr + 7'd1;
            end
            if (sh_m_valid && sh_m_ready) begin
                if (af_cnt == 8'd0) begin
                    $display("TB_AFIFO_EMPTY");
                    $fatal(1);
                end
                af_rd <= (af_rd == AFIFO - 1) ? 7'd0 : af_rd + 7'd1;
            end
            af_cnt <= af_cnt + (sh_in_fire ? 8'd1 : 8'd0)
                             - ((sh_m_valid && sh_m_ready) ? 8'd1 : 8'd0);
        end
    end

    wire logic [AW-1:0] sh_out_addr = af_mem[af_rd];

    // gb 监视（第 1 路输出）：跟着读出流记，反压参与握手。
    logic              gb_snk_valid, gb_snk_ready;
    logic [GB_RW-1:0]  gb_snk_data;
    logic              gb_snk_done;
    longint unsigned   gb_snk_count;

    always_comb begin
        gb_snk_data = '0;
        gb_snk_data[GB_ADDR_LSB   +: GB_ADDR_W]   = 32'(gb_m_addr);
        gb_snk_data[GB_FILLED_LSB +: GB_FILLED_W] = gb_m_filled;
        gb_snk_data[GB_DEPTH_LSB  +: GB_DEPTH_W]  = gb_m_depth;
        gb_snk_data[GB_WORD_LSB   +: GB_WORD_W]   = gb_m_word;
    end

    assign gb_snk_valid = gb_m_valid && sh_s_ready && gb_snk_ready;
    assign gb_m_ready   = sh_s_ready && gb_snk_ready;

    vec_sink #(.RB(GB_RB), .ARG("gb"), .SALT(5)) gb_sink (
        .clk (clk), .rst (rst), .valid (gb_snk_valid), .ready (gb_snk_ready),
        .data (gb_snk_data), .done (gb_snk_done), .count (gb_snk_count)
    );

    assign sh_s_valid   = gb_m_valid && gb_snk_ready;
    assign sh_s_covered = gb_m_filled;
    assign sh_s_word    = gb_m_word;
    assign sh_s_px      = pix_x(gb_m_addr);
    assign sh_s_py      = pix_y(gb_m_addr);
    assign sh_s_last    = gb_m_last;

    sru_shade dut_shade (
        .clk            (clk),
        .rst            (rst),
        .pm_we          (pm_valid),
        .pm_addr        (pm_data[PM_ADDR_LSB +: PM_ADDR_W]),
        .pm_wdata       (pm_data[PM_DATA_LSB +: PM_DATA_W]),
        .mat_we         (mat_valid),
        .mat_addr       (mat_data[MAT_ADDR_LSB +: 6]),
        .mat_wdata      (mat_data[MAT_DATA_LSB +: 256]),
        .s2l_we         (s2l_valid),
        .s2l_addr       (s2l_data[S2L_ADDR_LSB +: 8]),
        .s2l_wdata      (s2l_data[S2L_DATA_LSB +: 16]),
        .l2s_we         (l2s_valid),
        .l2s_addr       (l2s_data[L2S_ADDR_LSB +: 9]),
        .l2s_wdata      (l2s_data[L2S_DATA_LSB +: 8]),
        .rsq_we         (rsq_valid),
        .rsq_addr       (rsq_data[RSQ_ADDR_LSB +: 8]),
        .rsq_wdata      (rsq_data[RSQ_DATA_LSB +: 20]),
        .cfg_light_dir  (shade_light_dir),
        .cfg_light_w    (shade_light_w),
        .cfg_hemi_dir   (shade_hemi_dir),
        .cfg_hemi_sky   (shade_hemi_sky),
        .cfg_hemi_ground(shade_hemi_ground),
        .cfg_inv2f      (shade_inv2f),
        .cfg_w          (shade_width),
        .cfg_h          (shade_height),
        .cfg_bg         (shade_bg),
        .cfg_unlit_eyes (shade_unlit_eyes),
        .s_valid        (sh_s_valid),
        .s_ready        (sh_s_ready),
        .s_covered      (sh_s_covered),
        .s_word         (sh_s_word),
        .s_px           (sh_s_px),
        .s_py           (sh_s_py),
        .s_last         (sh_s_last),
        .m_valid        (sh_m_valid),
        .m_ready        (sh_m_ready),
        .m_rgb          (sh_m_rgb),
        .m_last         (sh_m_last)
    );

    // ================================================================ 着色 → 帧写出
    logic              fw_s_valid, fw_s_ready;
    logic [23:0]       fw_s_rgb;
    logic              fw_s_last;
    logic              wr_cmd_valid, wr_cmd_ready;
    logic [24:0]       wr_cmd_addr;
    logic [6:0]        wr_cmd_len;
    logic              wr_dat_valid, wr_dat_ready;
    logic [511:0]      wr_dat_data;
    logic              wr_dat_last;
    logic              fw_frame_done;
    logic              fw_busy;
    logic              fw_err;

    // rgb 监视（第 2 路输出）：帧写出单元收像素的那一拍记下来（地址取 FIFO 头）。
    logic              rgb_snk_valid, rgb_snk_ready;
    logic [RGB_RW-1:0] rgb_snk_data;
    logic              rgb_snk_done;
    longint unsigned   rgb_snk_count;

    always_comb begin
        rgb_snk_data = '0;
        rgb_snk_data[RGB_ADDR_LSB +: RGB_ADDR_W] = 32'(sh_out_addr);
        rgb_snk_data[RGB_R_LSB +: 8] = sh_m_rgb[23:16];
        rgb_snk_data[RGB_G_LSB +: 8] = sh_m_rgb[15:8];
        rgb_snk_data[RGB_B_LSB +: 8] = sh_m_rgb[7:0];
    end

    assign fw_s_valid   = sh_m_valid && rgb_snk_ready;
    assign sh_m_ready   = fw_s_ready && rgb_snk_ready;
    assign rgb_snk_valid = sh_m_valid && sh_m_ready;
    assign fw_s_rgb     = sh_m_rgb;
    assign fw_s_last    = sh_m_last;

    vec_sink #(.RB(RGB_RB), .ARG("rgb"), .SALT(6)) rgb_sink (
        .clk (clk), .rst (rst), .valid (rgb_snk_valid), .ready (rgb_snk_ready),
        .data (rgb_snk_data), .done (rgb_snk_done), .count (rgb_snk_count)
    );

    sru_frame_writer #(.W(WIDTH), .H(HEIGHT)) dut_fw (
        .clk          (clk),
        .rst          (rst),
        .cfg_base     (FB_BASE),
        .s_valid      (fw_s_valid),
        .s_ready      (fw_s_ready),
        .s_rgb        (fw_s_rgb),
        .s_last       (fw_s_last),
        .wr_cmd_valid (wr_cmd_valid),
        .wr_cmd_ready (wr_cmd_ready),
        .wr_cmd_addr  (wr_cmd_addr),
        .wr_cmd_len   (wr_cmd_len),
        .wr_dat_valid (wr_dat_valid),
        .wr_dat_ready (wr_dat_ready),
        .wr_dat_data  (wr_dat_data),
        .wr_dat_last  (wr_dat_last),
        .frame_done   (fw_frame_done),
        .busy         (fw_busy),
        .err_count    (fw_err)
    );

    // ================================================================ DDR 写口模型
    // 照 tb_frame_writer.sv：命令 / 数据两路各自随机反压；命令进了队列，数据字按命令
    // 顺序与长度写进 mem；每条命令检查地址范围，每个数据字检查 dat_last 的位置；
    // 每个写下的字同时送给 fb 监视（第 3 路输出）。
    localparam int MEM_WORDS = 1 << 17;

    logic [511:0] mem [0:MEM_WORDS-1];

    logic [24:0] cmq_addr [0:CMQ-1];
    logic [6:0]  cmq_len  [0:CMQ-1];
    logic [2:0]  cmq_wr, cmq_rd;
    int          cmq_cnt;

    logic        cur_valid;
    logic [24:0] cur_addr;
    logic [6:0]  cur_len;
    int          cur_cnt;

    int          cmd_count;
    int          word_count;
    int          frame_count;

    int          bp;
    int          seed_arg;
    logic [31:0] seed_cmd, seed_dat, rng_cmd, rng_dat;
    logic        cmd_rand_ready, dat_rand_ready;

    function automatic logic [31:0] xs(input logic [31:0] x);
        x = x ^ (x << 13);
        x = x ^ (x >> 17);
        x = x ^ (x << 5);
        return x;
    endfunction

    initial begin
        bp       = 50;
        seed_arg = 1;
        void'($value$plusargs("bp=%d", bp));
        void'($value$plusargs("seed=%d", seed_arg));
        seed_cmd = 32'(seed_arg) * 32'd2654435761 + 32'd17 * 32'd40503 + 32'd12345;
        seed_dat = 32'(seed_arg) * 32'd2246822519 + 32'd29 * 32'd40503 + 32'd12345;
        if (seed_cmd == 32'd0) seed_cmd = 32'd1;
        if (seed_dat == 32'd0) seed_dat = 32'd1;
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            cmd_rand_ready <= 1'b1;
            dat_rand_ready <= 1'b1;
            rng_cmd        <= seed_cmd;
            rng_dat        <= seed_dat;
        end else begin
            rng_cmd        <= xs(rng_cmd);
            rng_dat        <= xs(rng_dat);
            cmd_rand_ready <= ((rng_cmd % 32'd100) >= 32'(bp));
            dat_rand_ready <= ((rng_dat % 32'd100) >= 32'(bp));
        end
    end

    // fb 监视（第 3 路输出）：写口每收下一个字就记一条（地址 = 当前突发的字地址）。
    logic              fb_snk_valid, fb_snk_ready;
    logic [FB_RW-1:0]  fb_snk_data;
    logic              fb_snk_done;
    longint unsigned   fb_snk_count;

    wire logic fb_fire = wr_dat_valid && wr_dat_ready;
    wire logic [24:0] fb_addr = 25'(int'(cur_addr) + cur_cnt);

    always_comb begin
        fb_snk_data = '0;
        fb_snk_data[FB_ADDR_LSB +: FB_ADDR_W] = fb_addr;
        fb_snk_data[FB_DATA_LSB +: FB_DATA_W] = wr_dat_data;
    end

    assign fb_snk_valid = fb_fire;
    assign wr_cmd_ready = cmd_rand_ready && (cmq_cnt < CMQ);
    assign wr_dat_ready = dat_rand_ready && cur_valid && fb_snk_ready;

    vec_sink #(.RB(FB_RB), .ARG("fb"), .SALT(7)) fb_sink (
        .clk (clk), .rst (rst), .valid (fb_snk_valid), .ready (fb_snk_ready),
        .data (fb_snk_data), .done (fb_snk_done), .count (fb_snk_count)
    );

    always_ff @(posedge clk) begin
        int   n_cmq_cnt;
        int   n_cur_cnt;
        logic n_cur_valid;

        if (rst) begin
            for (int i = 0; i < MEM_WORDS; i++) begin
                mem[i] <= '0;
            end
            cmq_wr      <= 3'd0;
            cmq_rd      <= 3'd0;
            cmq_cnt     <= 0;
            cur_valid   <= 1'b0;
            cur_addr    <= 25'd0;
            cur_len     <= 7'd0;
            cur_cnt     <= 0;
            cmd_count   <= 0;
            word_count  <= 0;
            frame_count <= 0;
        end else begin
            n_cmq_cnt   = cmq_cnt;
            n_cur_cnt   = cur_cnt;
            n_cur_valid = cur_valid;

            // 命令通道：检查地址后进队列。
            if (wr_cmd_valid && wr_cmd_ready) begin
                if (int'(wr_cmd_addr) + int'(wr_cmd_len) >= MEM_WORDS) begin
                    $display("TB_DDR_RANGE cmd addr=%0d len=%0d", wr_cmd_addr, wr_cmd_len);
                    $fatal(1);
                end
                cmq_addr[cmq_wr] <= wr_cmd_addr;
                cmq_len[cmq_wr]  <= wr_cmd_len;
                cmq_wr           <= (cmq_wr == CMQ - 1) ? 3'd0 : cmq_wr + 3'd1;
                n_cmq_cnt        = n_cmq_cnt + 1;
                cmd_count        <= cmd_count + 1;
            end

            // 队列里有命令、当前没有突发：开始一个突发（用寄存的 cmq_cnt）。
            if (!n_cur_valid && cmq_cnt > 0) begin
                cur_addr    <= cmq_addr[cmq_rd];
                cur_len     <= cmq_len[cmq_rd];
                cur_cnt     <= 0;
                n_cur_cnt   = 0;
                n_cur_valid = 1'b1;
                cmq_rd      <= (cmq_rd == CMQ - 1) ? 3'd0 : cmq_rd + 3'd1;
                n_cmq_cnt   = n_cmq_cnt - 1;
            end

            // 数据通道：按命令长度写进 mem，检查 dat_last 的位置。
            if (wr_dat_valid && wr_dat_ready) begin
                if (!n_cur_valid) begin
                    $display("TB_DDR_NOCMD 数据字没有对应的命令");
                    $fatal(1);
                end
                if (wr_dat_last !== (n_cur_cnt == int'(cur_len))) begin
                    $display("TB_DDR_LAST addr=%0d len=%0d word=%0d last=%0d",
                             cur_addr, cur_len, n_cur_cnt, wr_dat_last);
                    $fatal(1);
                end
                mem[int'(cur_addr) + n_cur_cnt] <= wr_dat_data;
                word_count <= word_count + 1;
                if (n_cur_cnt == int'(cur_len)) begin
                    n_cur_valid = 1'b0;
                end else begin
                    n_cur_cnt = n_cur_cnt + 1;
                end
            end

            if (fw_frame_done) begin
                frame_count <= frame_count + 1;
            end

            cmq_cnt   <= n_cmq_cnt;
            cur_cnt   <= n_cur_cnt;
            cur_valid <= n_cur_valid;
        end
    end

    // ================================================================ 帧控制与统计
    longint unsigned render_start, render_cycles;
    longint unsigned shade_start, shade_end, shade_cycles;
    logic [31:0]     fw_pix;                 // 已被帧写出单元收下的像素数
    logic            dump_run;               // 读出 / 着色 / 写出这一段在进行
    logic [31:0]     stall_cnt;
    logic            all_done;

    wire logic fw_pix_fire = fw_s_valid && fw_s_ready;

    assign all_done = gb_snk_done && rgb_snk_done && fb_snk_done;

    always_ff @(posedge clk) begin
        if (rst) begin
            fw_pix    <= 32'd0;
            shade_end <= 64'd0;
        end else if (fw_pix_fire) begin
            if (fw_pix == NPIX - 1) begin
                shade_end <= cycle;
            end
            fw_pix <= fw_pix + 32'd1;
        end
    end

    // 读出阶段的进展检查：20 万拍里一个握手都没有就报错（丢像素、帧写不完会落到这里）。
    wire logic any_fire = gb_fire || (sh_m_valid && sh_m_ready) || fb_fire
                       || (wr_cmd_valid && wr_cmd_ready) || (sh_in_fire);

    always_ff @(posedge clk) begin
        if (rst) begin
            stall_cnt <= 32'd0;
        end else if (!dump_run) begin
            stall_cnt <= 32'd0;
        end else if (any_fire) begin
            stall_cnt <= 32'd0;
        end else if (stall_cnt >= 32'd200_000) begin
            $display("TB_STALL cycle=%0d gb=%0d rgb=%0d fb=%0d fw_pix=%0d wr_words=%0d",
                     cycle, gb_snk_count, rgb_snk_count, fb_snk_count, fw_pix,
                     word_count);
            $fatal(1);
        end else begin
            stall_cnt <= stall_cnt + 32'd1;
        end
    end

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
        shade_start   = 0;
        shade_cycles  = 0;
        dump_run      = 1'b0;

        wait (rst == 1'b0);
        repeat (2) @(posedge clk);

        // 1) 清空 z-buffer（存储器没有初值）；DUT 同时给缝合单元 frame_start。
        start_clear = 1'b1;
        @(posedge clk);
        start_clear = 1'b0;
        wait_busy_high();
        wait_busy_low();

        // 2) 两组查找表、相机、位移配置、映像都到齐之后放行 in 流。
        wait (lut_done && rlut_done && cam_done && cfg_ok && img_read_done);
        render_start = cycle;
        run = 1'b1;

        // 3) in 送完，给一拍 frame_flush（这一帧的根面片都送完了）。
        wait (src_done);
        @(posedge clk);
        frame_flush = 1'b1;
        @(posedge clk);
        frame_flush = 1'b0;

        // 4) 等整条通路排空（idle 连续 64 拍）。
        wait (idle);
        render_cycles = cycle - render_start;

        // 5) 等着色器的表都装好，再开始读出 → 着色 → 写出。
        wait (pm_done && mat_done && s2l_done && l2s_done && rsq_done && scfg_done);
        @(posedge clk);
        shade_start = cycle;
        dump_run    = 1'b1;
        start_dump  = 1'b1;
        @(posedge clk);
        start_dump  = 1'b0;

        // 6) 三路监视都收满。
        wait (gb_snk_done && rgb_snk_done && fb_snk_done);
        dump_run = 1'b0;
        repeat (100) @(posedge clk);
        shade_cycles = shade_end - shade_start;

        gb_sink.close();
        rgb_sink.close();
        fb_sink.close();

        if (err_overflow || err_range || err_stitch || err_disp || err_owner) begin
            $display("TB_PIPE_ERROR overflow=%0b range=%0b stitch=%0b disp=%0b owner=%0b",
                     err_overflow, err_range, err_stitch, err_disp, err_owner);
            $fatal(1);
        end
        if (fw_err !== 1'b0) begin
            $display("TB_FW_ERROR err_count=%0b", fw_err);
            $fatal(1);
        end
        if (frame_count != 1) begin
            $display("TB_FW_FRAMES frames=%0d", frame_count);
            $fatal(1);
        end
        if ((gb_snk_count != NPIX) || (rgb_snk_count != NPIX)
            || (fb_snk_count != FRAME_WORDS)) begin
            $display("TB_COUNT_ERROR gb=%0d rgb=%0d fb=%0d", gb_snk_count,
                     rgb_snk_count, fb_snk_count);
            $fatal(1);
        end

        $display("TB_STAT render_cycles=%0d shade_cycles=%0d wr_cmds=%0d wr_words=%0d",
                 render_cycles, shade_cycles, cmd_count, word_count);
        $display("TB_STAT quads=%0d hiz_culled=%0d", stat_quads, stat_hiz_culled);
        $display("TB_STAT seam_quads=%0d", stat_seam_quads);
        $display("TB_STAT ddr_cmds=%0d ddr_words=%0d", ddr_cmds, ddr_words);
        $display("TB_STAT color_loads=%0d color_wait_cycles=%0d",
                 st_color_loads, st_color_wait);
        $display("TB_STAT owner_queries=%0d owner_edge_hits=%0d owner_corner_changed=%0d owner_wait_cycles=%0d",
                 st_owner_queries, st_owner_edge, st_owner_corner, st_owner_wait);
        $display("TB_STAT gd_wr_cmds=%0d gd_rd_cmds=%0d gd_tie_reads=%0d",
                 gd_wr_cmds, gd_rd_cmds, st_tie_reads);
        $display("TB_DONE records=%0d cycles=%0d", gb_snk_count, cycle);
        $finish;
    end

endmodule

`undef GP_CTRL
`default_nettype wire
