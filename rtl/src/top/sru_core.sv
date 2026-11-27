`default_nettype none
// 渲染核心 `sru_core`（PR 区，只有一个时钟 `clk_sru` = 150 MHz）。
//
// 端口与 `sru_core_test` 完全相同（`docs/board.md` 第 2 节）：外壳顶层靠改实体名换核心。
// 一帧的流程与 `rtl/tb/top/tb_frame_e2e.sv` 相同：
//
//   启动（CTRL[0]）→ start_clear → 等 zbuf_busy 落下（清空 z-buffer / Hi-Z 块表）
//   → 启动 sru_patch_feed（从 A 路读根面片表送进 sru_gbuf_lanes 的 s_*）
//   → patch_feed 的 done 后给一拍 frame_flush → 等 idle（整条通路排空，含缝合 flush）
//   → start_dump（按行扫描读出 G-buffer）→ sru_shade → sru_frame_writer
//   → 帧写完（frame_done 且 A 路的写命令都已被外壳收下）→ 置完成位。
//
// 结构（数据流自上而下）：
//
//   A 路： sru_patch_feed 的突发读 ─┐
//          sru_gbuf_lanes 的贴图读 ─┴─ sru_rd_arb #(2) → sru_rd_adapt → ┐
//          sru_frame_writer → sru_wr_adapt ──────────────────────────────┴→ 轮转
//                                                                        合并 → a_c_*
//                                                                        （输出寄存）
//   B 路： sru_gbuf_lanes 的 gd_* 直连 b_c_*（写后读顺序依赖同一个口上先收下的命令
//          先生效，中间没有寄存级）；b_r_ready 恒 1。gd_addr[25] = 1 写一个粘滞错误位。
//
//   G-buffer 读出流（m_*，行优先，m_addr = py * 800 + px）→ sru_shade（px / py 由随
//   读出握手递增的计数器给出，与 tb_frame_e2e 的 pix_x / pix_y 相同）→ sru_frame_writer
//   （cfg_base = FB_BASE）→ sru_wr_adapt → A 路。
//
// 寄存器表见 `sru/board/coreregs.py`（名字、偏移、位域都以它为准；本文件的 `R_*`
// 是字地址 = 偏移 / 4，`tests/test_core_regs.py` 核对两边一致）。要点：
//
//   0x000 ID      = {16'h0001, 16'h5301}（接口版本 1、核心标识 0x5301）
//   0x004 CTRL    只写：[0] 启动一帧（忙时忽略），[1] 清粘滞错误（空闲时把流水线软复位；
//                 表存储不带复位，写完的表内容保留）
//   0x008 STATUS  [0] 忙 [1] 完成（启动时清）[15:8] 粘滞错误位
//   0x00C CLK_HZ、0x010 LANES
//   0x020–0x054   每帧参数（相机、开关、四个基址、根面片表、帧缓冲）
//   0x060–0x0B4   着色器配置（cfg_light_dir / cfg_light_w / 半球光 / inv2f / w / h / bg /
//                 unlit_eyes），按 32 位一段铺开
//   0x0C0–0x0E8   表写入口（TBL_SEL / TBL_ADDR / TBL_WDATA0..7 / TBL_WE）
//   0x100–0x16C   只读统计（四个拍数、四边形 / Hi-Z / 缝合 / 颜色 / 属主计数、每路计数、
//                 A / B 两路的读 / 写命令数）
//   0x170–0x17C   只读诊断 PF_DIAG0..3（根面片读路径：err_patch_feed 的现场快照与各段字数 / last 数）
//
// 拍数的口径：
//   CLEAR_CYCLES  启动那一拍到 zbuf_busy 落下的拍数（清空）
//   RENDER_CYCLES 启动 sru_patch_feed 那一拍到 idle 的拍数（填充，不含清空与读出）
//   SHADE_CYCLES  start_dump 那一拍到帧写完（frame_done 且 A 路写命令被收下）的拍数；
//                 这一段的瓶颈是 G-buffer 读出，见 docs/board.md 第 4 节
//   FRAME_CYCLES  启动那一拍到置完成位的拍数
//   四个都从启动那一拍重新计（STATUS.done 也同时清），所以连续多帧各看各的。
//
// 同步高有效复位；没有上电初值、没有 `initial`、不在声明处赋初值。状态、valid、
// 计数器、粘滞错误都在 `rst_sru` 分支里赋值；纯数据寄存器（表写入口的数据、A 口输出
// 寄存器的 wdata / be）只在对应的 valid 有效时才有意义，不复位。

module sru_core #(
    parameter int LANES = 1                  // 填充路数：1 / 2 / 4
) (
    input  wire logic         clk_sru,
    input  wire logic         rst_sru,

    // 寄存器口（BAR0 的核心窗口，clk_sru 域）
    input  wire logic [9:0]   csr_addr,      // 字地址
    input  wire logic         csr_read,      // 单拍读请求，rdata 下一拍有效
    input  wire logic         csr_write,
    input  wire logic [31:0]  csr_wdata,
    output logic [31:0]       csr_rdata,
    output logic [15:0]       core_id,
    output logic [4:0]        led,

    // DDR 口 A
    output logic              a_c_valid,
    input  wire logic         a_c_ready,
    output logic              a_c_write,
    output logic [24:0]       a_c_addr,
    output logic [511:0]      a_c_wdata,
    output logic [63:0]       a_c_be,
    input  wire logic         a_r_valid,
    output logic              a_r_ready,
    input  wire logic [511:0] a_r_data,

    // DDR 口 B
    output logic              b_c_valid,
    input  wire logic         b_c_ready,
    output logic              b_c_write,
    output logic [24:0]       b_c_addr,
    output logic [511:0]      b_c_wdata,
    output logic [63:0]       b_c_be,
    input  wire logic         b_r_valid,
    output logic              b_r_ready,
    input  wire logic [511:0] b_r_data
);

    // ------------------------------------------------------------------ 画面常数
    localparam int          WIDTH  = 800;
    localparam int          HEIGHT = 600;
    localparam int          NPIX   = WIDTH * HEIGHT;
    localparam int          AW     = 19;
    localparam int          DW     = 28;
    localparam logic [31:0] CLK_HZ = 32'd150_000_000;

    // ------------------------------------------------------------------ 寄存器字地址
    // 与 `sru/board/coreregs.py` 逐项相同（tests/test_core_regs.py 核对）。
    localparam logic [9:0] R_ID               = 10'h000;
    localparam logic [9:0] R_CTRL             = 10'h001;
    localparam logic [9:0] R_STATUS           = 10'h002;
    localparam logic [9:0] R_CLK_HZ           = 10'h003;
    localparam logic [9:0] R_LANES            = 10'h004;
    localparam logic [9:0] R_CAM_FOCAL        = 10'h008;
    localparam logic [9:0] R_CAM_NEAR16_CTRL  = 10'h009;
    localparam logic [9:0] R_CAM_NEAR16       = 10'h00A;
    localparam logic [9:0] R_CAM_WIDTH        = 10'h00B;
    localparam logic [9:0] R_CAM_HEIGHT       = 10'h00C;
    localparam logic [9:0] R_CFG_G_Q4         = 10'h00D;
    localparam logic [9:0] R_CFG_SWITCH       = 10'h00E;
    localparam logic [9:0] R_CFG_TEX_BASE     = 10'h00F;
    localparam logic [9:0] R_CFG_DIR_WORDS    = 10'h010;
    localparam logic [9:0] R_CFG_BND_BASE     = 10'h011;
    localparam logic [9:0] R_CFG_GBUF_BASE    = 10'h012;
    localparam logic [9:0] R_PATCH_BASE       = 10'h013;
    localparam logic [9:0] R_PATCH_COUNT      = 10'h014;
    localparam logic [9:0] R_FB_BASE          = 10'h015;
    localparam logic [9:0] R_LIGHT_DIR0       = 10'h018;
    localparam logic [9:0] R_LIGHT_DIR1       = 10'h019;
    localparam logic [9:0] R_LIGHT_DIR2       = 10'h01A;
    localparam logic [9:0] R_LIGHT_DIR3       = 10'h01B;
    localparam logic [9:0] R_LIGHT_DIR4       = 10'h01C;
    localparam logic [9:0] R_LIGHT_W0         = 10'h01D;
    localparam logic [9:0] R_LIGHT_W1         = 10'h01E;
    localparam logic [9:0] R_LIGHT_W2         = 10'h01F;
    localparam logic [9:0] R_LIGHT_W3         = 10'h020;
    localparam logic [9:0] R_LIGHT_W4         = 10'h021;
    localparam logic [9:0] R_LIGHT_W5         = 10'h022;
    localparam logic [9:0] R_HEMI_DIR0        = 10'h023;
    localparam logic [9:0] R_HEMI_DIR1        = 10'h024;
    localparam logic [9:0] R_HEMI_SKY0        = 10'h025;
    localparam logic [9:0] R_HEMI_SKY1        = 10'h026;
    localparam logic [9:0] R_HEMI_GROUND0     = 10'h027;
    localparam logic [9:0] R_HEMI_GROUND1     = 10'h028;
    localparam logic [9:0] R_SHADE_INV2F      = 10'h029;
    localparam logic [9:0] R_SHADE_W          = 10'h02A;
    localparam logic [9:0] R_SHADE_H          = 10'h02B;
    localparam logic [9:0] R_SHADE_BG         = 10'h02C;
    localparam logic [9:0] R_SHADE_UNLIT_EYES = 10'h02D;
    localparam logic [9:0] R_TBL_SEL          = 10'h030;
    localparam logic [9:0] R_TBL_ADDR         = 10'h031;
    localparam logic [9:0] R_TBL_WE           = 10'h032;
    localparam logic [9:0] R_TBL_WDATA0       = 10'h033;
    localparam logic [9:0] R_TBL_WDATA1       = 10'h034;
    localparam logic [9:0] R_TBL_WDATA2       = 10'h035;
    localparam logic [9:0] R_TBL_WDATA3       = 10'h036;
    localparam logic [9:0] R_TBL_WDATA4       = 10'h037;
    localparam logic [9:0] R_TBL_WDATA5       = 10'h038;
    localparam logic [9:0] R_TBL_WDATA6       = 10'h039;
    localparam logic [9:0] R_TBL_WDATA7       = 10'h03A;
    localparam logic [9:0] R_CLEAR_CYCLES     = 10'h040;
    localparam logic [9:0] R_RENDER_CYCLES    = 10'h041;
    localparam logic [9:0] R_SHADE_CYCLES     = 10'h042;
    localparam logic [9:0] R_FRAME_CYCLES     = 10'h043;
    localparam logic [9:0] R_STAT_QUADS       = 10'h044;
    localparam logic [9:0] R_STAT_HIZ_CULLED  = 10'h045;
    localparam logic [9:0] R_STAT_SEAM_QUADS  = 10'h046;
    localparam logic [9:0] R_STAT_UPD_DROPPED = 10'h047;
    localparam logic [9:0] R_ST_TIE_READS     = 10'h048;
    localparam logic [9:0] R_ST_COLOR_LOADS   = 10'h049;
    localparam logic [9:0] R_ST_COLOR_WAIT    = 10'h04A;
    localparam logic [9:0] R_ST_OWNER_QUERIES = 10'h04B;
    localparam logic [9:0] R_ST_OWNER_EDGE    = 10'h04C;
    localparam logic [9:0] R_ST_OWNER_CORNER  = 10'h04D;
    localparam logic [9:0] R_ST_OWNER_WAIT    = 10'h04E;
    localparam logic [9:0] R_STAT_LANE0_QUADS = 10'h050;
    localparam logic [9:0] R_STAT_LANE1_QUADS = 10'h051;
    localparam logic [9:0] R_STAT_LANE2_QUADS = 10'h052;
    localparam logic [9:0] R_STAT_LANE3_QUADS = 10'h053;
    localparam logic [9:0] R_STAT_LANE0_FRAGS = 10'h054;
    localparam logic [9:0] R_STAT_LANE1_FRAGS = 10'h055;
    localparam logic [9:0] R_STAT_LANE2_FRAGS = 10'h056;
    localparam logic [9:0] R_STAT_LANE3_FRAGS = 10'h057;
    localparam logic [9:0] R_A_RD_CMDS        = 10'h058;
    localparam logic [9:0] R_A_WR_CMDS        = 10'h059;
    localparam logic [9:0] R_B_RD_CMDS        = 10'h05A;
    localparam logic [9:0] R_B_WR_CMDS        = 10'h05B;
    localparam logic [9:0] R_PF_DIAG0         = 10'h05C;
    localparam logic [9:0] R_PF_DIAG1         = 10'h05D;
    localparam logic [9:0] R_PF_DIAG2         = 10'h05E;
    localparam logic [9:0] R_PF_DIAG3         = 10'h05F;

    // 表写入口的 TBL_SEL 取值（与 coreregs.TBL_* 相同）。
    localparam logic [2:0] TBL_LUT  = 3'd0;
    localparam logic [2:0] TBL_RLUT = 3'd1;
    localparam logic [2:0] TBL_PM   = 3'd2;
    localparam logic [2:0] TBL_MAT  = 3'd3;
    localparam logic [2:0] TBL_S2L  = 3'd4;
    localparam logic [2:0] TBL_L2S  = 3'd5;
    localparam logic [2:0] TBL_RSQ  = 3'd6;

    // ------------------------------------------------------------------ 每帧参数寄存器
    logic [15:0]  cfg_cam_focal;
    logic [31:0]  cfg_cam_near16_ctrl;
    logic [31:0]  cfg_cam_near16;
    logic [11:0]  cfg_cam_width;
    logic [11:0]  cfg_cam_height;
    logic [7:0]   cfg_g_q4;
    logic         sw_bspline;
    logic         sw_hiz_en;
    logic         sw_stitch_en;
    logic         sw_disp_en;
    logic         sw_owner_en;
    logic         sw_color_en;
    logic [24:0]  cfg_tex_base;
    logic [24:0]  cfg_dir_words;
    logic [24:0]  cfg_bnd_base;
    logic [24:0]  cfg_gbuf_base;
    logic [24:0]  cfg_patch_base;
    logic [15:0]  cfg_patch_count;
    logic [24:0]  cfg_fb_base;

    // 着色器配置（一帧内不变）
    logic [143:0] cfg_light_dir;
    logic [188:0] cfg_light_w;
    logic [47:0]  cfg_hemi_dir;
    logic [62:0]  cfg_hemi_sky;
    logic [62:0]  cfg_hemi_ground;
    logic [15:0]  cfg_inv2f;
    logic [9:0]   cfg_shade_w;
    logic [9:0]   cfg_shade_h;
    logic [7:0]   cfg_shade_bg;
    logic         cfg_unlit_eyes;

    // 表写入口
    logic [2:0]   tbl_sel;
    logic [13:0]  tbl_addr;
    logic [31:0]  tbl_wdata0, tbl_wdata1, tbl_wdata2, tbl_wdata3;
    logic [31:0]  tbl_wdata4, tbl_wdata5, tbl_wdata6, tbl_wdata7;
    logic         tbl_we_r;                  // TBL_WE 的寄存器版本（单拍）

    // ------------------------------------------------------------------ 状态与统计
    logic         busy_r, done_r;
    logic         e_overflow, e_range, e_stitch, e_disp, e_owner;
    logic         e_count, e_patch, e_gd;
    logic [31:0]  clear_cycles_r, render_cycles_r, shade_cycles_r, frame_cycles_r;
    logic [31:0]  a_rd_cmds, a_wr_cmds, b_rd_cmds, b_wr_cmds;
    logic [31:0]  cyc;                       // 自由运行的拍计数（只由复位清零）
    logic [31:0]  cyc_frame_t0, cyc_clear_t0, cyc_render_t0, cyc_shade_t0;
    logic [31:0]  clr_wait;
    logic         fw_done_r;

    // 帧控制脉冲
    logic         start_clear, start_dump, frame_flush, pf_start;
    logic         start_pulse, clear_err;

    // ------------------------------------------------------------------ 子模块状态
    logic         zbuf_busy, pipe_idle;
    logic [31:0]  stat_quads, stat_hiz_culled, stat_seam_quads, stat_upd_dropped;
    logic [31:0]  st_tie_reads, st_color_loads, st_color_wait;
    logic [31:0]  st_owner_queries, st_owner_edge, st_owner_corner, st_owner_wait;
    logic [31:0]  stat_lane_quads [LANES];
    logic [31:0]  stat_lane_frags [LANES];
    logic [31:0]  lane_quads [0:3];
    logic [31:0]  lane_frags [0:3];
    logic         gb_err_overflow, gb_err_range, gb_err_stitch;
    logic         gb_err_disp, gb_err_owner;

    // 根面片送入
    logic         pf_busy, pf_done, pf_err;
    logic [31:0]  pf_dbg_snap;
    logic [15:0]  pf_dbg_words, pf_dbg_lasts;
    logic [15:0]  pff_in_words, pff_in_lasts, rda_in_words, rda_out_lasts;
    logic         pf_cmd_valid, pf_cmd_ready;
    logic [24:0]  pf_cmd_addr;
    logic [6:0]   pf_cmd_len;
    logic         pf_dat_valid, pf_dat_ready;
    logic [511:0] pf_dat_data;
    logic         pf_dat_last;
    logic         pf_s_valid, pf_s_ready;
    logic [13:0]  pf_s_pid;
    logic [63:0]  pf_s_eid;
    logic [3:0]   pf_s_flip;
    logic [11:0]  pf_s_count;
    logic [1535:0] pf_s_p;

    // gbuf_lanes 的贴图读口
    logic         gb_cmd_valid, gb_cmd_ready;
    logic [24:0]  gb_cmd_addr;
    logic [6:0]   gb_cmd_len;
    logic         gb_dat_valid, gb_dat_ready;
    logic [511:0] gb_dat_data;
    logic         gb_dat_last;

    // 读口仲裁 → 突发读适配
    logic         arb_cmd_valid, arb_cmd_ready;
    logic [24:0]  arb_cmd_addr;
    logic [6:0]   arb_cmd_len;
    logic         arb_dat_valid, arb_dat_ready;
    logic [511:0] arb_s_data;                // 仲裁器输出（扇出给两个主端口）
    logic         arb_s_last;
    logic [511:0] arb_m_data;                // 突发读适配的读数据（回给仲裁器）
    logic         arb_m_last;
    logic         ad_c_valid, ad_c_ready;
    logic [24:0]  ad_c_addr;

    // 帧写出 → 突发写适配
    logic         fw_s_valid, fw_s_ready;
    logic [23:0]  fw_s_rgb;
    logic         fw_s_last;
    logic         fw_cmd_valid, fw_cmd_ready;
    logic [24:0]  fw_cmd_addr;
    logic [6:0]   fw_cmd_len;
    logic         fw_dat_valid, fw_dat_ready;
    logic [511:0] fw_dat_data;
    logic         fw_dat_last;
    logic         fw_frame_done, fw_busy, fw_err_count;
    logic         wr_c_valid, wr_c_ready;
    logic [24:0]  wr_c_addr;
    logic [511:0] wr_c_wdata;
    logic [63:0]  wr_c_be;
    logic         wr_err_len;

    // A 路命令合并（输出寄存器）
    logic         aw_valid, aw_write;
    logic [24:0]  aw_addr;
    logic [511:0] aw_wdata;
    logic [63:0]  aw_be;
    logic         last_was_wr;

    // G-buffer 读出 → 着色
    logic         m_valid, m_ready;
    logic [AW-1:0] m_addr;
    logic         m_filled;
    logic [DW-1:0] m_depth;
    logic [63:0]  m_word;
    logic         m_last;
    logic [9:0]   pix_x, pix_y;
    logic         sh_s_valid, sh_s_ready;
    logic [23:0]  sh_m_rgb;
    logic         sh_m_valid, sh_m_ready, sh_m_last;

    // G-buffer 载荷口（直连 B 路）
    logic         gd_valid, gd_ready, gd_write;
    logic [25:0]  gd_addr;
    logic [511:0] gd_wdata;
    logic [63:0]  gd_be;
    logic         gd_rvalid;
    logic [511:0] gd_rdata;

    // 表写入口的扇出
    logic         lut_we, rlut_we, pm_we, mat_we, s2l_we, l2s_we, rsq_we;
    logic [7:0]   lut_addr, rlut_addr, s2l_addr, rsq_addr;
    logic [9:0]   lut_wdata;
    logic [19:0]  rlut_wdata, rsq_wdata;
    logic [13:0]  pm_addr;
    logic [7:0]   pm_wdata;
    logic [5:0]   mat_addr;
    logic [255:0] mat_wdata;
    logic [15:0]  s2l_wdata;
    logic [8:0]   l2s_addr;
    logic [7:0]   l2s_wdata;

    // 整帧调度状态
    localparam logic [2:0] S_IDLE  = 3'd0;
    localparam logic [2:0] S_BEGIN = 3'd1;   // 软复位已经打出去，这一拍给 start_clear
    localparam logic [2:0] S_CLEAR = 3'd2;
    localparam logic [2:0] S_FEED  = 3'd3;
    localparam logic [2:0] S_FLUSH = 3'd4;
    localparam logic [2:0] S_DRAIN = 3'd5;
    localparam logic [2:0] S_DUMP  = 3'd6;
    logic [2:0] fstate;

    // 寄存器读多路
    logic [31:0]      rd_mux;
    logic [7:0]       err_bits;
    wire logic [7:0]  err_bits_w;
    assign err_bits_w = {e_gd, e_patch, e_count, e_owner,
                         e_disp, e_stitch, e_range, e_overflow};

    // ------------------------------------------------------------------ 复位与启动
    // 帧边界复位：启动那一拍把流水线软复位一次（与 sru_core_test 的做法相同）。帧与帧
    // 之间不复位核心就不能只靠 start_clear：缝合单元的边截取记着上一帧的 flush 已经收到
    // （`flush_seen`），第二帧的顶点会被它挡住。表存储（lut / rlut / 着色器五张表）不带
    // 复位，内容保留；z-buffer / Hi-Z 由随后的 start_clear 清。
    //
    // 复位是寄存器输出：`pipe_rst_src`（启动 / 清错误译码出来的组合脉冲）打进每个大
    // 子模块各自的一份复位寄存器（`(* preserve *)`，防止 Quartus 把它们并成一个再扇到
    // 全片）。原来是组合的 `pipe_rst` 从 busy_r 一路扇到整条流水线，4 路布局里到插值
    // 单元的除法存储器是 −6.3 ns（docs/board.md 3.9 节）。rst_sru 期间 prst_x 也是 1。
    // 因为软复位比原来晚一拍，start_clear 也相应再推后一拍（fstate 多一个 S_BEGIN 状态），
    // 否则清空会被复位吃掉。
    // 清错误：只在空闲时生效，同样把流水线软复位；同一次写里既有启动又有清错误时按启动。
    assign start_pulse = csr_write && (csr_addr == R_CTRL) && csr_wdata[0] && !busy_r;
    assign clear_err   = csr_write && (csr_addr == R_CTRL) && csr_wdata[1]
                       && !csr_wdata[0] && !busy_r;
    wire logic pipe_rst_src;
    assign pipe_rst_src = clear_err || start_pulse;

    (* preserve *) logic prst_gbuf, prst_shade, prst_fw, prst_wrad;
    (* preserve *) logic prst_rdar, prst_rdad, prst_pfeed, prst_local;

    always_ff @(posedge clk_sru) begin
        if (rst_sru) begin
            prst_gbuf  <= 1'b1;
            prst_shade <= 1'b1;
            prst_fw    <= 1'b1;
            prst_wrad  <= 1'b1;
            prst_rdar  <= 1'b1;
            prst_rdad  <= 1'b1;
            prst_pfeed <= 1'b1;
            prst_local <= 1'b1;
        end else begin
            prst_gbuf  <= pipe_rst_src;
            prst_shade <= pipe_rst_src;
            prst_fw    <= pipe_rst_src;
            prst_wrad  <= pipe_rst_src;
            prst_rdar  <= pipe_rst_src;
            prst_rdad  <= pipe_rst_src;
            prst_pfeed <= pipe_rst_src;
            prst_local <= pipe_rst_src;
        end
    end

    wire logic pipe_rst_gbuf, pipe_rst_shade, pipe_rst_fw, pipe_rst_wrad;
    wire logic pipe_rst_rdar, pipe_rst_rdad, pipe_rst_pfeed, pipe_rst_local;
    // 各子模块的复位只来自寄存器：prst_* 在 rst_sru 期间本来就是 1，所以不再和 rst_sru
    // 组合或（整片编译里 rst_sru 从外壳一路走线、再过一级或门进缝合属性存储器的读地址，
    // docs/board.md 3.9 节）。代价是 rst_sru 的生效与释放各晚一拍。
    assign pipe_rst_gbuf  = prst_gbuf;
    assign pipe_rst_shade = prst_shade;
    assign pipe_rst_fw    = prst_fw;
    assign pipe_rst_wrad  = prst_wrad;
    assign pipe_rst_rdar  = prst_rdar;
    assign pipe_rst_rdad  = prst_rdad;
    assign pipe_rst_pfeed = prst_pfeed;
    assign pipe_rst_local = prst_local;

    assign core_id = 16'h5301;

    // ------------------------------------------------------------------ 表写入口的扇出
    assign lut_we     = tbl_we_r && (tbl_sel == TBL_LUT);
    assign lut_addr   = tbl_addr[7:0];
    assign lut_wdata  = tbl_wdata0[9:0];
    assign rlut_we    = tbl_we_r && (tbl_sel == TBL_RLUT);
    assign rlut_addr  = tbl_addr[7:0];
    assign rlut_wdata = tbl_wdata0[19:0];
    assign pm_we      = tbl_we_r && (tbl_sel == TBL_PM);
    assign pm_addr    = tbl_addr[13:0];
    assign pm_wdata   = tbl_wdata0[7:0];
    assign mat_we     = tbl_we_r && (tbl_sel == TBL_MAT);
    assign mat_addr   = tbl_addr[5:0];
    assign mat_wdata  = {tbl_wdata7, tbl_wdata6, tbl_wdata5, tbl_wdata4,
                         tbl_wdata3, tbl_wdata2, tbl_wdata1, tbl_wdata0};
    assign s2l_we     = tbl_we_r && (tbl_sel == TBL_S2L);
    assign s2l_addr   = tbl_addr[7:0];
    assign s2l_wdata  = tbl_wdata0[15:0];
    assign l2s_we     = tbl_we_r && (tbl_sel == TBL_L2S);
    assign l2s_addr   = tbl_addr[8:0];
    assign l2s_wdata  = tbl_wdata0[7:0];
    assign rsq_we     = tbl_we_r && (tbl_sel == TBL_RSQ);
    assign rsq_addr   = tbl_addr[7:0];
    assign rsq_wdata  = tbl_wdata0[19:0];

    // ------------------------------------------------------------------ 粘滞错误
    always_ff @(posedge clk_sru) begin
        if (pipe_rst_local) begin
            e_overflow <= 1'b0;
            e_range    <= 1'b0;
            e_stitch   <= 1'b0;
            e_disp     <= 1'b0;
            e_owner    <= 1'b0;
            e_count    <= 1'b0;
            e_patch    <= 1'b0;
            e_gd       <= 1'b0;
        end else begin
            e_overflow <= e_overflow || gb_err_overflow;
            e_range    <= e_range    || gb_err_range;
            e_stitch   <= e_stitch   || gb_err_stitch;
            e_disp     <= e_disp     || gb_err_disp;
            e_owner    <= e_owner    || gb_err_owner;
            e_count    <= e_count    || fw_err_count || wr_err_len;
            e_patch    <= e_patch    || pf_err;
            e_gd       <= e_gd       || (gd_valid && gd_addr[25]);
        end
    end

    // ------------------------------------------------------------------ 寄存器写
    always_ff @(posedge clk_sru) begin
        if (rst_sru) begin
            cfg_cam_focal       <= 16'd0;
            cfg_cam_near16_ctrl <= 32'd0;
            cfg_cam_near16      <= 32'd0;
            cfg_cam_width       <= 12'd0;
            cfg_cam_height      <= 12'd0;
            cfg_g_q4            <= 8'd0;
            sw_bspline          <= 1'b0;
            sw_hiz_en           <= 1'b0;
            sw_stitch_en        <= 1'b0;
            sw_disp_en          <= 1'b0;
            sw_owner_en         <= 1'b0;
            sw_color_en         <= 1'b0;
            cfg_tex_base        <= 25'd0;
            cfg_dir_words       <= 25'd0;
            cfg_bnd_base        <= 25'd0;
            cfg_gbuf_base       <= 25'd0;
            cfg_patch_base      <= 25'd0;
            cfg_patch_count     <= 16'd0;
            cfg_fb_base         <= 25'd0;
            cfg_light_dir       <= 144'd0;
            cfg_light_w         <= 189'd0;
            cfg_hemi_dir        <= 48'd0;
            cfg_hemi_sky        <= 63'd0;
            cfg_hemi_ground     <= 63'd0;
            cfg_inv2f           <= 16'd0;
            cfg_shade_w         <= 10'd0;
            cfg_shade_h         <= 10'd0;
            cfg_shade_bg        <= 8'd0;
            cfg_unlit_eyes      <= 1'b0;
            tbl_sel             <= 3'd0;
            tbl_addr            <= 14'd0;
            tbl_wdata0          <= 32'd0;
            tbl_wdata1          <= 32'd0;
            tbl_wdata2          <= 32'd0;
            tbl_wdata3          <= 32'd0;
            tbl_wdata4          <= 32'd0;
            tbl_wdata5          <= 32'd0;
            tbl_wdata6          <= 32'd0;
            tbl_wdata7          <= 32'd0;
            tbl_we_r            <= 1'b0;
        end else begin
            tbl_we_r <= csr_write && (csr_addr == R_TBL_WE) && csr_wdata[0];
            if (csr_write) begin
                case (csr_addr)
                    R_CAM_FOCAL:        cfg_cam_focal       <= csr_wdata[15:0];
                    R_CAM_NEAR16_CTRL:  cfg_cam_near16_ctrl <= csr_wdata;
                    R_CAM_NEAR16:       cfg_cam_near16      <= csr_wdata;
                    R_CAM_WIDTH:        cfg_cam_width       <= csr_wdata[11:0];
                    R_CAM_HEIGHT:       cfg_cam_height      <= csr_wdata[11:0];
                    R_CFG_G_Q4:         cfg_g_q4            <= csr_wdata[7:0];
                    R_CFG_SWITCH: begin
                        sw_bspline   <= csr_wdata[0];
                        sw_hiz_en    <= csr_wdata[1];
                        sw_stitch_en <= csr_wdata[2];
                        sw_disp_en   <= csr_wdata[3];
                        sw_owner_en  <= csr_wdata[4];
                        sw_color_en  <= csr_wdata[5];
                    end
                    R_CFG_TEX_BASE:     cfg_tex_base    <= csr_wdata[24:0];
                    R_CFG_DIR_WORDS:    cfg_dir_words   <= csr_wdata[24:0];
                    R_CFG_BND_BASE:     cfg_bnd_base    <= csr_wdata[24:0];
                    R_CFG_GBUF_BASE:    cfg_gbuf_base   <= csr_wdata[24:0];
                    R_PATCH_BASE:       cfg_patch_base  <= csr_wdata[24:0];
                    R_PATCH_COUNT:      cfg_patch_count <= csr_wdata[15:0];
                    R_FB_BASE:          cfg_fb_base     <= csr_wdata[24:0];
                    R_LIGHT_DIR0:       cfg_light_dir[31:0]    <= csr_wdata;
                    R_LIGHT_DIR1:       cfg_light_dir[63:32]   <= csr_wdata;
                    R_LIGHT_DIR2:       cfg_light_dir[95:64]   <= csr_wdata;
                    R_LIGHT_DIR3:       cfg_light_dir[127:96]  <= csr_wdata;
                    R_LIGHT_DIR4:       cfg_light_dir[143:128] <= csr_wdata[15:0];
                    R_LIGHT_W0:         cfg_light_w[31:0]     <= csr_wdata;
                    R_LIGHT_W1:         cfg_light_w[63:32]    <= csr_wdata;
                    R_LIGHT_W2:         cfg_light_w[95:64]    <= csr_wdata;
                    R_LIGHT_W3:         cfg_light_w[127:96]   <= csr_wdata;
                    R_LIGHT_W4:         cfg_light_w[159:128]  <= csr_wdata;
                    R_LIGHT_W5:         cfg_light_w[188:160]  <= csr_wdata[28:0];
                    R_HEMI_DIR0:        cfg_hemi_dir[31:0]    <= csr_wdata;
                    R_HEMI_DIR1:        cfg_hemi_dir[47:32]   <= csr_wdata[15:0];
                    R_HEMI_SKY0:        cfg_hemi_sky[31:0]    <= csr_wdata;
                    R_HEMI_SKY1:        cfg_hemi_sky[62:32]   <= csr_wdata[30:0];
                    R_HEMI_GROUND0:     cfg_hemi_ground[31:0]  <= csr_wdata;
                    R_HEMI_GROUND1:     cfg_hemi_ground[62:32] <= csr_wdata[30:0];
                    R_SHADE_INV2F:      cfg_inv2f      <= csr_wdata[15:0];
                    R_SHADE_W:          cfg_shade_w    <= csr_wdata[9:0];
                    R_SHADE_H:          cfg_shade_h    <= csr_wdata[9:0];
                    R_SHADE_BG:         cfg_shade_bg   <= csr_wdata[7:0];
                    R_SHADE_UNLIT_EYES: cfg_unlit_eyes <= csr_wdata[0];
                    R_TBL_SEL:          tbl_sel        <= csr_wdata[2:0];
                    R_TBL_ADDR:         tbl_addr       <= csr_wdata[13:0];
                    R_TBL_WDATA0:       tbl_wdata0     <= csr_wdata;
                    R_TBL_WDATA1:       tbl_wdata1     <= csr_wdata;
                    R_TBL_WDATA2:       tbl_wdata2     <= csr_wdata;
                    R_TBL_WDATA3:       tbl_wdata3     <= csr_wdata;
                    R_TBL_WDATA4:       tbl_wdata4     <= csr_wdata;
                    R_TBL_WDATA5:       tbl_wdata5     <= csr_wdata;
                    R_TBL_WDATA6:       tbl_wdata6     <= csr_wdata;
                    R_TBL_WDATA7:       tbl_wdata7     <= csr_wdata;
                    default: ;
                endcase
            end
        end
    end

    // ------------------------------------------------------------------ 整帧调度
    // 状态：空闲 → 清空（等 zbuf_busy 落下）→ 送根面片（等 done）→ 一拍 frame_flush
    // → 等 idle → 读出 → 等帧写完。
    //
    // A 路写命令还没被外壳收下：适配单元的输出寄存器或合并级的输出寄存器里还有写。
    wire logic wr_pending;
    assign wr_pending = wr_c_valid || (aw_valid && aw_write && !a_c_ready);

    always_ff @(posedge clk_sru) begin
        if (rst_sru) begin
            fstate          <= S_IDLE;
            busy_r          <= 1'b0;
            done_r          <= 1'b0;
            fw_done_r       <= 1'b0;
            start_clear     <= 1'b0;
            start_dump      <= 1'b0;
            frame_flush     <= 1'b0;
            pf_start        <= 1'b0;
            clr_wait        <= 32'd0;
            cyc             <= 32'd0;
            cyc_frame_t0    <= 32'd0;
            cyc_clear_t0    <= 32'd0;
            cyc_render_t0   <= 32'd0;
            cyc_shade_t0    <= 32'd0;
            clear_cycles_r  <= 32'd0;
            render_cycles_r <= 32'd0;
            shade_cycles_r  <= 32'd0;
            frame_cycles_r  <= 32'd0;
            a_rd_cmds       <= 32'd0;
            a_wr_cmds       <= 32'd0;
            b_rd_cmds       <= 32'd0;
            b_wr_cmds       <= 32'd0;
        end else begin
            cyc <= cyc + 32'd1;

            // 单拍脉冲的默认值。
            start_clear <= 1'b0;
            start_dump  <= 1'b0;
            frame_flush <= 1'b0;
            pf_start    <= 1'b0;

            // A / B 两路的命令计数（端口握手）。
            if (a_c_valid && a_c_ready) begin
                if (a_c_write) a_wr_cmds <= a_wr_cmds + 32'd1;
                else           a_rd_cmds <= a_rd_cmds + 32'd1;
            end
            if (b_c_valid && b_c_ready) begin
                if (b_c_write) b_wr_cmds <= b_wr_cmds + 32'd1;
                else           b_rd_cmds <= b_rd_cmds + 32'd1;
            end

            if (fw_frame_done) fw_done_r <= 1'b1;

            case (fstate)
                S_IDLE: begin
                    if (start_pulse) begin
                        busy_r          <= 1'b1;
                        done_r          <= 1'b0;
                        fw_done_r       <= 1'b0;
                        clr_wait        <= 32'd0;
                        clear_cycles_r  <= 32'd0;
                        render_cycles_r <= 32'd0;
                        shade_cycles_r  <= 32'd0;
                        frame_cycles_r  <= 32'd0;
                        a_rd_cmds       <= 32'd0;
                        a_wr_cmds       <= 32'd0;
                        b_rd_cmds       <= 32'd0;
                        b_wr_cmds       <= 32'd0;
                        cyc_frame_t0    <= cyc;
                        cyc_clear_t0    <= cyc;
                        fstate          <= S_BEGIN;
                    end
                end

                // 软复位在启动那一拍已经打进各子模块的复位寄存器，这一拍才给
                // start_clear（晚一拍会被复位吃掉）。
                S_BEGIN: begin
                    start_clear <= 1'b1;
                    fstate      <= S_CLEAR;
                end

                // 清空：先等几拍让 zbuf_busy 起来（清空一帧要几十万拍），再等它落下。
                S_CLEAR: begin
                    // 等 5 拍再看 zbuf_busy：start_clear 在 sru_gbuf_lanes 里还要过一级寄存器副本。
                    if (clr_wait != 32'd5) begin
                        clr_wait <= clr_wait + 32'd1;
                    end else if (!zbuf_busy) begin
                        clear_cycles_r <= cyc - cyc_clear_t0;
                        cyc_render_t0  <= cyc;
                        pf_start       <= 1'b1;
                        fstate         <= S_FEED;
                    end
                end

                // 根面片送完：给一拍 frame_flush。
                S_FEED: begin
                    if (pf_done) begin
                        frame_flush <= 1'b1;
                        fstate      <= S_FLUSH;
                    end
                end

                // 等整条通路排空（idle 连续 64 拍），再开始读出。
                S_FLUSH: begin
                    if (pipe_idle) begin
                        render_cycles_r <= cyc - cyc_render_t0;
                        cyc_shade_t0    <= cyc;
                        start_dump      <= 1'b1;
                        fstate          <= S_DRAIN;
                    end
                end

                // start_dump 已发出，等帧写完。
                S_DRAIN: begin
                    if (fw_done_r && !wr_pending) begin
                        shade_cycles_r <= cyc - cyc_shade_t0;
                        frame_cycles_r <= cyc - cyc_frame_t0;
                        busy_r         <= 1'b0;
                        done_r         <= 1'b1;
                        fstate         <= S_IDLE;
                    end
                end

                default: fstate <= S_IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------------ 根面片读数据的弹性缓冲
    // `sru_rd_arb` 的读数据按命令顺序返回，一个主端口不收数据就会挡住另一个。根面片
    // 送入的消费端是 sru_gbuf_lanes 的 `s_ready`，前端在处理一个面片（装位移贴图）
    // 时会关门；如果这时根面片的数据压在队头，前端的贴图读就拿不到数据，两边互等。
    // 这里给根面片一路加一个有界 FIFO，并把 `sru_patch_feed` 的突发缩短到
    // `PATCHES_PER_CMD` 个面片：任何时刻压在一次贴图读前面的根面片数据最多
    //   CMD_AHEAD × PATCHES_PER_CMD × 4 个字（未送进 FIFO 的部分）
    //   + 4（组装中的半个记录与输出寄存器）
    // = 2 × 2 × 4 + 4 = 20 个字。FIFO 深 32，永远能吸收，于是根面片数据不会挡住
    // 贴图读。这个上界只依赖 sru_patch_feed 的两个参数，与帧长无关。
    localparam int PF_FIFO    = 32;
    localparam int PF_BURST   = 2;           // PATCHES_PER_CMD
    localparam int PF_AHEAD   = 2;           // CMD_AHEAD

    logic                 pf_fifo_we, pf_fifo_re;
    // 数据（512 位）与 last（1 位）分开存。2026-11-27 板上查到：原来 513 位宽的一个数组被
    // Quartus 先抽成 RAM、因异步读再退回触发器（Info 276007），其中 last 那一列只剩 16 个
    // 寄存器、读出不看读指针 bit 0（相邻两项共用），板上 sru_patch_feed 的 last 位置检查每帧
    // 报错（docs/board.md 3.10 节）。last 改成一个 32 位向量寄存器，按位写、按位读。
    logic [511:0]         pf_fifo_mem [0:PF_FIFO-1];
    logic [PF_FIFO-1:0]   pf_fifo_last;
    logic [4:0]           pf_fifo_wp, pf_fifo_rp;
    logic [5:0]           pf_fifo_cnt;
    logic                 pf_arb_dat_valid, pf_arb_dat_ready;

    wire logic            pf_fifo_full;
    wire logic            pf_fifo_empty;
    assign pf_fifo_full  = (pf_fifo_cnt == 6'(PF_FIFO));
    assign pf_fifo_empty = (pf_fifo_cnt == 6'd0);

    assign pf_fifo_we = pf_arb_dat_valid && !pf_fifo_full;
    assign pf_fifo_re = pf_dat_valid && pf_dat_ready;
    assign pf_arb_dat_ready = !pf_fifo_full;
    assign pf_dat_valid = !pf_fifo_empty;
    // 复位期间指针还是 X（时间 0、第一个时钟沿之前），用 0 代替，避免用 X 当下标。
    wire logic [4:0] pf_fifo_raddr;
    assign pf_fifo_raddr = rst_sru ? 5'd0 : pf_fifo_rp;
    assign pf_dat_data  = pf_fifo_mem[pf_fifo_raddr];
    assign pf_dat_last  = pf_fifo_last[pf_fifo_raddr];

    always_ff @(posedge clk_sru) begin
        if (pipe_rst_pfeed) begin
            pf_fifo_wp  <= 5'd0;
            pf_fifo_rp  <= 5'd0;
            pf_fifo_cnt <= 6'd0;
        end else begin
            if (pf_fifo_we) begin
                pf_fifo_mem[pf_fifo_wp]  <= arb_s_data;
                pf_fifo_last[pf_fifo_wp] <= arb_s_last;
                pf_fifo_wp <= (pf_fifo_wp == 5'(PF_FIFO - 1)) ? 5'd0 : pf_fifo_wp + 5'd1;
            end
            if (pf_fifo_re) begin
                pf_fifo_rp <= (pf_fifo_rp == 5'(PF_FIFO - 1)) ? 5'd0 : pf_fifo_rp + 5'd1;
            end
            pf_fifo_cnt <= pf_fifo_cnt + 6'(pf_fifo_we) - 6'(pf_fifo_re);
        end
    end

    // ------------------------------------------------------------------ 贴图读口仲裁 + 突发读适配
    // 主端口 0 = 根面片送入，1 = gbuf_lanes 的贴图读口；数据按命令顺序回到对应的主端口。
    sru_rd_arb #(.N(2), .QD(8)) u_rd_arb (
        .clk         (clk_sru),
        .rst         (pipe_rst_rdar),
        .s_cmd_valid ({gb_cmd_valid, pf_cmd_valid}),
        .s_cmd_ready ({gb_cmd_ready, pf_cmd_ready}),
        .s_cmd_addr  ({gb_cmd_addr, pf_cmd_addr}),
        .s_cmd_len   ({gb_cmd_len, pf_cmd_len}),
        .s_dat_valid ({gb_dat_valid, pf_arb_dat_valid}),
        .s_dat_ready ({gb_dat_ready, pf_arb_dat_ready}),
        .s_dat_data  (arb_s_data),
        .s_dat_last  (arb_s_last),
        .m_cmd_valid (arb_cmd_valid),
        .m_cmd_ready (arb_cmd_ready),
        .m_cmd_addr  (arb_cmd_addr),
        .m_cmd_len   (arb_cmd_len),
        .m_dat_valid (arb_dat_valid),
        .m_dat_ready (arb_dat_ready),
        .m_dat_data  (arb_m_data),
        .m_dat_last  (arb_m_last)
    );

    // 读数据寄存片（两项 skid）：sru_rd_adapt 的 rd_dat_ready（也就是送给外壳的 a_r_ready）
    // 只来自寄存器。原来「各路颜色装载的 FIFO 计数（M20K 输出）→ 两级读仲裁的 ready →
    // sru_rd_adapt → a_r_ready → 外壳 A 路读返回 FIFO 的弹出」是一条组合链，整片编译里
    // −0.683 ns、600 多个终点（docs/board.md 3.9 节）。数据按顺序多走一拍，内容不变。
    logic         rs_dat_valid, rs_dat_ready;
    logic [511:0] rs_dat_data;
    logic         rs_dat_last;
    sru_stream_reg #(.W(513)) u_rd_skid (
        .clk     (clk_sru),
        .rst     (pipe_rst_rdar),
        .s_valid (rs_dat_valid),
        .s_ready (rs_dat_ready),
        .s_data  ({rs_dat_last, rs_dat_data}),
        .m_valid (arb_dat_valid),
        .m_ready (arb_dat_ready),
        .m_data  ({arb_m_last, arb_m_data})
    );

    sru_rd_adapt #(.OUTSTANDING(32)) u_rd_adapt (
        .clk          (clk_sru),
        .rst          (pipe_rst_rdad),
        .rd_cmd_valid (arb_cmd_valid),
        .rd_cmd_ready (arb_cmd_ready),
        .rd_cmd_addr  (arb_cmd_addr),
        .rd_cmd_len   (arb_cmd_len),
        .rd_dat_valid (rs_dat_valid),
        .rd_dat_ready (rs_dat_ready),
        .rd_dat_data  (rs_dat_data),
        .rd_dat_last  (rs_dat_last),
        .c_valid      (ad_c_valid),
        .c_ready      (ad_c_ready),
        .c_addr       (ad_c_addr),
        .r_valid      (a_r_valid),
        .r_ready      (a_r_ready),
        .r_data       (a_r_data)
    );

    // ------------------------------------------------------------------ A 路命令合并
    // 读命令（sru_rd_adapt）与写命令（sru_wr_adapt）轮转合并，输出一级寄存器。
    // a_r_* 只属于 sru_rd_adapt。
    // 装载必须同时满足「被选中」与「输出寄存器这一拍能换条」（aw_free）：少了后者会
    // 覆盖掉一条还没被外壳收下的命令。
    wire logic aw_free, gnt_wr, gnt_rd, take_wr, take_rd;
    assign aw_free = !aw_valid || a_c_ready;
    assign gnt_wr  = wr_c_valid && (ad_c_valid ? !last_was_wr : 1'b1);
    assign gnt_rd  = ad_c_valid && !gnt_wr;
    assign take_wr = gnt_wr && aw_free;
    assign take_rd = gnt_rd && aw_free;

    assign ad_c_ready = take_rd;
    assign wr_c_ready = take_wr;

    always_ff @(posedge clk_sru) begin
        if (rst_sru) begin
            aw_valid    <= 1'b0;
            aw_write    <= 1'b0;
            aw_addr     <= 25'd0;
            last_was_wr <= 1'b0;
        end else begin
            if (aw_valid && a_c_ready) begin
                aw_valid <= 1'b0;
            end
            if (take_wr) begin
                aw_valid    <= 1'b1;
                aw_write    <= 1'b1;
                aw_addr     <= wr_c_addr;
                aw_wdata    <= wr_c_wdata;
                aw_be       <= wr_c_be;
                last_was_wr <= 1'b1;
            end else if (take_rd) begin
                aw_valid    <= 1'b1;
                aw_write    <= 1'b0;
                aw_addr     <= ad_c_addr;
                last_was_wr <= 1'b0;
            end
        end
    end

    assign a_c_valid = aw_valid;
    assign a_c_write = aw_write;
    assign a_c_addr  = aw_addr;
    assign a_c_wdata = aw_wdata;
    assign a_c_be    = aw_be;

    // ------------------------------------------------------------------ B 路：直连 gd_*
    // 写后读顺序依赖「同一个口上先收下的命令先生效」，所以中间不加寄存级。
    assign b_c_valid = gd_valid;
    assign b_c_write = gd_write;
    assign b_c_addr  = gd_addr[24:0];
    assign b_c_wdata = gd_wdata;
    assign b_c_be    = gd_be;
    assign gd_ready  = b_c_ready;
    assign gd_rvalid = b_r_valid;
    assign gd_rdata  = b_r_data;
    assign b_r_ready = 1'b1;

    // ------------------------------------------------------------------ 根面片送入
    sru_patch_feed #(.PATCHES_PER_CMD(PF_BURST), .CMD_AHEAD(PF_AHEAD)) u_patch_feed (
        .clk          (clk_sru),
        .rst          (pipe_rst_pfeed),
        .start        (pf_start),
        .cfg_base     (cfg_patch_base),
        .cfg_count    (cfg_patch_count),
        .busy         (pf_busy),
        .done         (pf_done),
        .rd_cmd_valid (pf_cmd_valid),
        .rd_cmd_ready (pf_cmd_ready),
        .rd_cmd_addr  (pf_cmd_addr),
        .rd_cmd_len   (pf_cmd_len),
        .rd_dat_valid (pf_dat_valid),
        .rd_dat_ready (pf_dat_ready),
        .rd_dat_data  (pf_dat_data),
        .rd_dat_last  (pf_dat_last),
        .s_valid      (pf_s_valid),
        .s_ready      (pf_s_ready),
        .s_pid        (pf_s_pid),
        .s_eid        (pf_s_eid),
        .s_flip       (pf_s_flip),
        .s_count      (pf_s_count),
        .s_p          (pf_s_p),
        .err          (pf_err),
        .dbg_snap     (pf_dbg_snap),
        .dbg_words    (pf_dbg_words),
        .dbg_lasts    (pf_dbg_lasts)
    );

    // 根面片读路径的诊断计数（PF_DIAG2 / PF_DIAG3，每帧由软复位清零，低 16 位回绕）：
    //   pff_in_*   写进 pf FIFO 的字数 / 其中 last = 1 的字数（读仲裁送给根面片口的）
    //   rda_in_*   外壳 A 路读返回被 sru_rd_adapt 收下的字数
    //   rda_out_*  sru_rd_adapt 送出（进读数据寄存片）且 last = 1 的字数
    always_ff @(posedge clk_sru) begin
        if (pipe_rst_pfeed) begin
            pff_in_words <= 16'd0;
            pff_in_lasts <= 16'd0;
        end else if (pf_fifo_we) begin
            pff_in_words <= pff_in_words + 16'd1;
            if (arb_s_last) pff_in_lasts <= pff_in_lasts + 16'd1;
        end
    end
    always_ff @(posedge clk_sru) begin
        if (pipe_rst_rdad) begin
            rda_in_words  <= 16'd0;
            rda_out_lasts <= 16'd0;
        end else begin
            if (a_r_valid && a_r_ready) rda_in_words <= rda_in_words + 16'd1;
            if (rs_dat_valid && rs_dat_ready && rs_dat_last)
                rda_out_lasts <= rda_out_lasts + 16'd1;
        end
    end

    // ------------------------------------------------------------------ 多路填充
    sru_gbuf_lanes #(
        .NPIX(NPIX), .AW(AW), .W(WIDTH), .H(HEIGHT), .LANES(LANES), .TLOG(4)
    ) u_gbuf (
        .clk             (clk_sru),
        .rst             (pipe_rst_gbuf),
        .lut_we          (lut_we),
        .lut_addr        (lut_addr),
        .lut_wdata       (lut_wdata),
        .rlut_we         (rlut_we),
        .rlut_addr       (rlut_addr),
        .rlut_wdata      (rlut_wdata),
        .cam_focal       (cfg_cam_focal),
        .cam_near16_ctrl (cfg_cam_near16_ctrl),
        .cam_near16      (cfg_cam_near16),
        .cam_width       (cfg_cam_width),
        .cam_height      (cfg_cam_height),
        .cfg_g_q4        (cfg_g_q4),
        .cfg_bspline     (sw_bspline),
        .cfg_hiz_en      (sw_hiz_en),
        .cfg_stitch_en   (sw_stitch_en),
        .cfg_disp_en     (sw_disp_en),
        .cfg_tex_base    (cfg_tex_base),
        .cfg_dir_words   (cfg_dir_words),
        .cfg_bnd_base    (cfg_bnd_base),
        .rd_cmd_valid    (gb_cmd_valid),
        .rd_cmd_ready    (gb_cmd_ready),
        .rd_cmd_addr     (gb_cmd_addr),
        .rd_cmd_len      (gb_cmd_len),
        .rd_dat_valid    (gb_dat_valid),
        .rd_dat_ready    (gb_dat_ready),
        .rd_dat_data     (arb_s_data),
        .rd_dat_last     (arb_s_last),
        .cfg_gbuf_base   ({1'b0, cfg_gbuf_base}),
        .gd_valid        (gd_valid),
        .gd_ready        (gd_ready),
        .gd_write        (gd_write),
        .gd_addr         (gd_addr),
        .gd_wdata        (gd_wdata),
        .gd_be           (gd_be),
        .gd_rvalid       (gd_rvalid),
        .gd_rdata        (gd_rdata),
        .err_disp        (gb_err_disp),
        .cfg_owner_en    (sw_owner_en),
        .cfg_color_en    (sw_color_en),
        .st_color_loads  (st_color_loads),
        .st_color_wait   (st_color_wait),
        .err_owner       (gb_err_owner),
        .st_owner_queries(st_owner_queries),
        .st_owner_edge   (st_owner_edge),
        .st_owner_corner (st_owner_corner),
        .st_owner_wait   (st_owner_wait),
        .start_clear     (start_clear),
        .start_dump      (start_dump),
        .frame_flush     (frame_flush),
        .zbuf_busy       (zbuf_busy),
        .idle            (pipe_idle),
        .stat_quads      (stat_quads),
        .stat_hiz_culled (stat_hiz_culled),
        .stat_seam_quads (stat_seam_quads),
        .stat_lane_quads (stat_lane_quads),
        .stat_lane_frags (stat_lane_frags),
        .stat_upd_dropped(stat_upd_dropped),
        .st_tie_reads    (st_tie_reads),
        .s_valid         (pf_s_valid),
        .s_ready         (pf_s_ready),
        .s_pid           (pf_s_pid),
        .s_eid           (pf_s_eid),
        .s_flip          (pf_s_flip),
        .s_count         (pf_s_count),
        .s_p             (pf_s_p),
        .m_valid         (m_valid),
        .m_ready         (m_ready),
        .m_addr          (m_addr),
        .m_filled        (m_filled),
        .m_depth         (m_depth),
        .m_word          (m_word),
        .m_last          (m_last),
        .err_overflow    (gb_err_overflow),
        .err_range       (gb_err_range),
        .err_stitch      (gb_err_stitch)
    );

    // ------------------------------------------------------------------ 读出 → 着色 → 帧写出
    // px / py 是随读出握手递增的计数器（行优先，addr = py * 800 + px），与 tb_frame_e2e
    // 的 pix_x / pix_y 逐位相同。原来用 m_addr / 800 的组合除法拆地址，Quartus 里
    // `out_dout_r → div_0 → u_shade 的乘法器` 是 24 级、−15.7 ns 的路径
    // （docs/board.md 3.9 节）。读出的顺序是行扫描、m_addr 从 0 连续递增（读出状态机
    // 保证，本任务不改它），所以握手计数器与地址拆出来的值逐位相同；仿真里有
    // m_addr 的一致性断言。帧开始时（start_dump）清零，最后一像素之后回绕。
    always_ff @(posedge clk_sru) begin
        if (rst_sru || start_dump) begin
            pix_x <= 10'd0;
            pix_y <= 10'd0;
        end else if (m_valid && m_ready) begin
            if (pix_x == 10'(WIDTH - 1)) begin
                pix_x <= 10'd0;
                pix_y <= (pix_y == 10'(HEIGHT - 1)) ? 10'd0 : pix_y + 10'd1;
            end else begin
                pix_x <= pix_x + 10'd1;
            end
        end
    end

    // synthesis translate_off
    // 计数器与读出的 m_addr 必须逐像素一致（m_addr = py * W + px 从 0 连续递增）。
    always_ff @(posedge clk_sru) begin
        if (!rst_sru && m_valid && m_ready) begin
            if ((int'(pix_y) * WIDTH + int'(pix_x)) != int'(m_addr)) begin
                $display("CORE_PIX_ADDR px=%0d py=%0d addr=%0d", pix_x, pix_y, m_addr);
                $fatal(1);
            end
        end
    end
    // synthesis translate_on

    assign sh_s_valid = m_valid;
    assign m_ready    = sh_s_ready;

    sru_shade u_shade (
        .clk             (clk_sru),
        .rst             (pipe_rst_shade),
        .pm_we           (pm_we),
        .pm_addr         (pm_addr),
        .pm_wdata        (pm_wdata),
        .mat_we          (mat_we),
        .mat_addr        (mat_addr),
        .mat_wdata       (mat_wdata),
        .s2l_we          (s2l_we),
        .s2l_addr        (s2l_addr),
        .s2l_wdata       (s2l_wdata),
        .l2s_we          (l2s_we),
        .l2s_addr        (l2s_addr),
        .l2s_wdata       (l2s_wdata),
        .rsq_we          (rsq_we),
        .rsq_addr        (rsq_addr),
        .rsq_wdata       (rsq_wdata),
        .cfg_light_dir   (cfg_light_dir),
        .cfg_light_w     (cfg_light_w),
        .cfg_hemi_dir    (cfg_hemi_dir),
        .cfg_hemi_sky    (cfg_hemi_sky),
        .cfg_hemi_ground (cfg_hemi_ground),
        .cfg_inv2f       (cfg_inv2f),
        .cfg_w           (cfg_shade_w),
        .cfg_h           (cfg_shade_h),
        .cfg_bg          (cfg_shade_bg),
        .cfg_unlit_eyes  (cfg_unlit_eyes),
        .s_valid         (sh_s_valid),
        .s_ready         (sh_s_ready),
        .s_covered       (m_filled),
        .s_word          (m_word),
        .s_px            (pix_x),
        .s_py            (pix_y),
        .s_last          (m_last),
        .m_valid         (sh_m_valid),
        .m_ready         (sh_m_ready),
        .m_rgb           (sh_m_rgb),
        .m_last          (sh_m_last)
    );

    assign fw_s_valid = sh_m_valid;
    assign sh_m_ready = fw_s_ready;
    assign fw_s_rgb   = sh_m_rgb;
    assign fw_s_last  = sh_m_last;

    sru_frame_writer #(.W(WIDTH), .H(HEIGHT)) u_frame_writer (
        .clk          (clk_sru),
        .rst          (pipe_rst_fw),
        .cfg_base     (cfg_fb_base),
        .s_valid      (fw_s_valid),
        .s_ready      (fw_s_ready),
        .s_rgb        (fw_s_rgb),
        .s_last       (fw_s_last),
        .wr_cmd_valid (fw_cmd_valid),
        .wr_cmd_ready (fw_cmd_ready),
        .wr_cmd_addr  (fw_cmd_addr),
        .wr_cmd_len   (fw_cmd_len),
        .wr_dat_valid (fw_dat_valid),
        .wr_dat_ready (fw_dat_ready),
        .wr_dat_data  (fw_dat_data),
        .wr_dat_last  (fw_dat_last),
        .frame_done   (fw_frame_done),
        .busy         (fw_busy),
        .err_count    (fw_err_count)
    );

    sru_wr_adapt u_wr_adapt (
        .clk          (clk_sru),
        .rst          (pipe_rst_wrad),
        .wr_cmd_valid (fw_cmd_valid),
        .wr_cmd_ready (fw_cmd_ready),
        .wr_cmd_addr  (fw_cmd_addr),
        .wr_cmd_len   (fw_cmd_len),
        .wr_dat_valid (fw_dat_valid),
        .wr_dat_ready (fw_dat_ready),
        .wr_dat_data  (fw_dat_data),
        .wr_dat_last  (fw_dat_last),
        .c_valid      (wr_c_valid),
        .c_ready      (wr_c_ready),
        .c_write      (),
        .c_addr       (wr_c_addr),
        .c_wdata      (wr_c_wdata),
        .c_be         (wr_c_be),
        .err_len      (wr_err_len)
    );

    // ------------------------------------------------------------------ 统计的每路数组
    always_comb begin
        for (int i = 0; i < 4; i++) begin
            lane_quads[i] = 32'd0;
            lane_frags[i] = 32'd0;
        end
        for (int i = 0; i < LANES; i++) begin
            lane_quads[i] = stat_lane_quads[i];
            lane_frags[i] = stat_lane_frags[i];
        end
    end

    // ------------------------------------------------------------------ 寄存器读
    assign err_bits = err_bits_w;

    always_comb begin
        rd_mux = 32'd0;
        if ((csr_addr >= R_STAT_LANE0_QUADS) && (csr_addr <= R_STAT_LANE3_QUADS)) begin
            rd_mux = lane_quads[csr_addr[1:0]];
        end else if ((csr_addr >= R_STAT_LANE0_FRAGS)
                     && (csr_addr <= R_STAT_LANE3_FRAGS)) begin
            rd_mux = lane_frags[csr_addr[1:0]];
        end else begin
            case (csr_addr)
                R_ID:               rd_mux = {16'h0001, 16'h5301};
                R_STATUS:           rd_mux = {16'd0, err_bits, 6'd0, done_r, busy_r};
                R_CLK_HZ:           rd_mux = CLK_HZ;
                R_LANES:            rd_mux = 32'(LANES);
                R_CAM_FOCAL:        rd_mux = {16'd0, cfg_cam_focal};
                R_CAM_NEAR16_CTRL:  rd_mux = cfg_cam_near16_ctrl;
                R_CAM_NEAR16:       rd_mux = cfg_cam_near16;
                R_CAM_WIDTH:        rd_mux = {20'd0, cfg_cam_width};
                R_CAM_HEIGHT:       rd_mux = {20'd0, cfg_cam_height};
                R_CFG_G_Q4:         rd_mux = {24'd0, cfg_g_q4};
                R_CFG_SWITCH:       rd_mux = {26'd0, sw_color_en, sw_owner_en,
                                              sw_disp_en, sw_stitch_en, sw_hiz_en,
                                              sw_bspline};
                R_CFG_TEX_BASE:     rd_mux = {7'd0, cfg_tex_base};
                R_CFG_DIR_WORDS:    rd_mux = {7'd0, cfg_dir_words};
                R_CFG_BND_BASE:     rd_mux = {7'd0, cfg_bnd_base};
                R_CFG_GBUF_BASE:    rd_mux = {7'd0, cfg_gbuf_base};
                R_PATCH_BASE:       rd_mux = {7'd0, cfg_patch_base};
                R_PATCH_COUNT:      rd_mux = {16'd0, cfg_patch_count};
                R_FB_BASE:          rd_mux = {7'd0, cfg_fb_base};
                R_LIGHT_DIR0:       rd_mux = cfg_light_dir[31:0];
                R_LIGHT_DIR1:       rd_mux = cfg_light_dir[63:32];
                R_LIGHT_DIR2:       rd_mux = cfg_light_dir[95:64];
                R_LIGHT_DIR3:       rd_mux = cfg_light_dir[127:96];
                R_LIGHT_DIR4:       rd_mux = {16'd0, cfg_light_dir[143:128]};
                R_LIGHT_W0:         rd_mux = cfg_light_w[31:0];
                R_LIGHT_W1:         rd_mux = cfg_light_w[63:32];
                R_LIGHT_W2:         rd_mux = cfg_light_w[95:64];
                R_LIGHT_W3:         rd_mux = cfg_light_w[127:96];
                R_LIGHT_W4:         rd_mux = cfg_light_w[159:128];
                R_LIGHT_W5:         rd_mux = {3'd0, cfg_light_w[188:160]};
                R_HEMI_DIR0:        rd_mux = cfg_hemi_dir[31:0];
                R_HEMI_DIR1:        rd_mux = {16'd0, cfg_hemi_dir[47:32]};
                R_HEMI_SKY0:        rd_mux = cfg_hemi_sky[31:0];
                R_HEMI_SKY1:        rd_mux = {1'd0, cfg_hemi_sky[62:32]};
                R_HEMI_GROUND0:     rd_mux = cfg_hemi_ground[31:0];
                R_HEMI_GROUND1:     rd_mux = {1'd0, cfg_hemi_ground[62:32]};
                R_SHADE_INV2F:      rd_mux = {16'd0, cfg_inv2f};
                R_SHADE_W:          rd_mux = {22'd0, cfg_shade_w};
                R_SHADE_H:          rd_mux = {22'd0, cfg_shade_h};
                R_SHADE_BG:         rd_mux = {24'd0, cfg_shade_bg};
                R_SHADE_UNLIT_EYES: rd_mux = {31'd0, cfg_unlit_eyes};
                R_TBL_SEL:          rd_mux = {29'd0, tbl_sel};
                R_TBL_ADDR:         rd_mux = {18'd0, tbl_addr};
                R_TBL_WDATA0:       rd_mux = tbl_wdata0;
                R_TBL_WDATA1:       rd_mux = tbl_wdata1;
                R_TBL_WDATA2:       rd_mux = tbl_wdata2;
                R_TBL_WDATA3:       rd_mux = tbl_wdata3;
                R_TBL_WDATA4:       rd_mux = tbl_wdata4;
                R_TBL_WDATA5:       rd_mux = tbl_wdata5;
                R_TBL_WDATA6:       rd_mux = tbl_wdata6;
                R_TBL_WDATA7:       rd_mux = tbl_wdata7;
                R_CLEAR_CYCLES:     rd_mux = clear_cycles_r;
                R_RENDER_CYCLES:    rd_mux = render_cycles_r;
                R_SHADE_CYCLES:     rd_mux = shade_cycles_r;
                R_FRAME_CYCLES:     rd_mux = frame_cycles_r;
                R_STAT_QUADS:       rd_mux = stat_quads;
                R_STAT_HIZ_CULLED:  rd_mux = stat_hiz_culled;
                R_STAT_SEAM_QUADS:  rd_mux = stat_seam_quads;
                R_STAT_UPD_DROPPED: rd_mux = stat_upd_dropped;
                R_ST_TIE_READS:     rd_mux = st_tie_reads;
                R_ST_COLOR_LOADS:   rd_mux = st_color_loads;
                R_ST_COLOR_WAIT:    rd_mux = st_color_wait;
                R_ST_OWNER_QUERIES: rd_mux = st_owner_queries;
                R_ST_OWNER_EDGE:    rd_mux = st_owner_edge;
                R_ST_OWNER_CORNER:  rd_mux = st_owner_corner;
                R_ST_OWNER_WAIT:    rd_mux = st_owner_wait;
                R_A_RD_CMDS:        rd_mux = a_rd_cmds;
                R_A_WR_CMDS:        rd_mux = a_wr_cmds;
                R_B_RD_CMDS:        rd_mux = b_rd_cmds;
                R_B_WR_CMDS:        rd_mux = b_wr_cmds;
                R_PF_DIAG0:         rd_mux = pf_dbg_snap;
                R_PF_DIAG1:         rd_mux = {pf_dbg_lasts, pf_dbg_words};
                R_PF_DIAG2:         rd_mux = {pff_in_lasts, pff_in_words};
                R_PF_DIAG3:         rd_mux = {rda_out_lasts, rda_in_words};
                default:            rd_mux = 32'd0;
            endcase
        end
    end

    always_ff @(posedge clk_sru) begin
        if (rst_sru) begin
            csr_rdata <= 32'd0;
        end else if (csr_read) begin
            csr_rdata <= rd_mux;
        end
    end

    // ------------------------------------------------------------------ LED
    // [0] 忙、[1] 最近一帧完成、[2] 有错误、[4:3] = 0。
    assign led = {2'b00, (|err_bits), done_r, busy_r};

endmodule
`default_nettype wire
