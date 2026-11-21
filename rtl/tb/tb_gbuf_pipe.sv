`default_nettype none
// G-buffer 通路顶层 `sru_gbuf_pipe` 的测试平台：根面片 → 800x600 的深度 + 64 位 G-buffer。
//
// 输入流（前三路加 in 在所有用例里都有；cfg / img 只在 DISP_EN = 1 时读）：
//   lut ：256 项倒数查找表（写进 DUT 的 lut_* 写口：投影与 G-buffer 打包用）；
//   rlut：256 项 rsqrt 查找表（写进 DUT 的 rlut_* 写口：顶点法线与片段法线归一化用）；
//   cam ：1 条相机参数（focal 16、near16_ctrl 32、near16 32、width 12、height 12、
//         g_q4 8、bspline 1），收到就锁存；
//   cfg ：1 条位移配置（disp_en、tex_base、dir_words、bnd_base），见下面的字节布局；
//   img ：DDR 映像的 512 位字，按字地址顺序（文件里第 i 条就是 tex_base + i 的字）；
//   in  ：每个根面片一条：pid 14 无符号 + 邻接表的三个字段（eid0..3 16 位、flip 4 位、
//         count0..3 3 位）+ 48 个 32 位有符号视图空间控制点 p_{a}_{b}_{c}。
// 一路输出流 out：每个像素一条，addr 32 无符号、filled 1、depth 28、word 64，共 NPIX 条。
//
// 流程：复位 → 装两组查找表、锁存相机 → start_clear → 等 zbuf_busy 落下 → 放行 in →
// in 送完 → 给一拍 frame_flush → 等 idle（连续 64 拍没有数据）→ start_dump →
// 收完 NPIX 条 → 检查错误标志（含缝合单元的 err_stitch）→ TB_DONE。
// 打印 TB_STAT render_cycles=<放行输入到 idle 的拍数>，以及
// TB_STAT quads=<进到 Hi-Z 这一级的四边形数> hiz_culled=<被剔掉的四边形数>，
// TB_STAT seam_quads=<送进填充的缝合三角形数>。
//
// 参数 HIZ_EN（默认 0）：是否打开 DUT 的 cfg_hiz_en。顶层 `tb_gbuf_pipe_hiz` 用
// HIZ_EN = 1 再包一层，用例 gbuf_hiz_*_on 用它；原有 gbuf_pipe_* 用例仍用默认值。
// 参数 STITCH_EN（默认 0）：是否打开 DUT 的 cfg_stitch_en。顶层 `tb_gbuf_pipe_stitch`
// 与 `tb_gbuf_pipe_stitch_hiz` 用它（缝合用例）。关的时候邻接表字段照样读进来，只是
// DUT 不用；开与关的数据通路只在缝合单元那儿不同。
//
// 参数 DISP_EN（默认 0）：是否打开 DUT 的顶点位移（cfg_disp_en 与三个映像地址来自
// 一条配置流 +cfg=，映像 +img= 在放行根面片之前装进测试平台里的 DDR 读口模型）。
// 默认 0 时读流不打开、读口钉死、行为与接入位移之前逐拍相同。顶层
// `tb_gbuf_pipe_disp` 用 STITCH_EN = 1、DISP_EN = 1。
//
// 配置流（+cfg=，只在 DISP_EN = 1 时读）：一条记录 16 字节（大端，末尾补 3 字节 0），
// 字段依次是 disp_en 1 位、tex_base 25 位、dir_words 25 位、bnd_base 25 位、owner_en 1 位（属主复制开关）、color_en 1 位（片段颜色开关）。测试平台
// 不 include 生成的 cfg_vec.svh / img_vec.svh（别的 gbuf 用例没有这两个文件），所以
// LSB 常数写在这里；`tools/rtl/cases_gbuf_disp.py` 的 CFG_FIELDS 与它们一致，测试里核对。
// 映像 +img= 是 512 位字按字地址顺序排列的二进制文件（`build_image` 的输出按 64 字节
// 一条拆开，一条一拍读入）。
//
// 时钟 / 复位 / 看门狗写在文件里（不用 tb_clkrst）：清空 480000 个像素加读出
// 480000 个像素就要约 100 万拍；这条通路比深度通路多了法线与打包两级（NCH = 6、
// 两个 FIFO），看门狗放宽到 30,000,000 拍。DISP_EN = 1 时还要等正式资产映像
// （约 47 万字）装进 DDR 模型，看门狗放宽到 200,000,000 拍。
// 记录格式见 tools/rtl/vec.py，*_vec.svh 由仿真入口生成。

`include "lut_vec.svh"
`include "rlut_vec.svh"
`include "cam_vec.svh"
`include "in_vec.svh"
`include "out_vec.svh"

// ---- DDR 读口模型（照 tb_vertex_disp.sv 里那份）----
// 一块 512 位宽的存储器，复位后从 +img= 文件逐条读入（一条一拍、无反压）；
// 命令队列深度 4，命令在队列里等 2–20 拍（随机）后开始回数据，数据拍之间按 +bp
// 随机插 1–3 个空拍，dat_ready 为低时停住；每个突发的最后一个字带 dat_last；
// 地址越界或 cmd_len[6] = 1 时 $fatal；+ddr0=1 把命令延迟与数据空拍都设成 0。
// 只有 DISP_EN = 1 时实例化（见下面的 generate），默认的 gbuf 用例不分配这块存储器。
module tb_gbuf_pipe_ddr #(
    parameter int MEM_WORDS = 1 << 20       // 512 位字，64 MiB
) (
    input  wire logic         clk,
    input  wire logic         rst,
    input  wire logic [24:0]  base,         // 映像第一个字的字地址（cfg_tex_base）
    input  wire logic         cmd_valid,
    output logic              cmd_ready,
    input  wire logic [24:0]  cmd_addr,
    input  wire logic [6:0]   cmd_len,
    output logic              dat_valid,
    input  wire logic         dat_ready,
    output logic [511:0]      dat_data,
    output logic              dat_last,
    output logic              img_done,     // 映像装载完毕
    output logic [31:0]       n_cmds,
    output logic [31:0]       n_words
);

    localparam int QDEPTH = 4;              // DDR 命令队列深度

    logic [511:0] mem [0:MEM_WORDS-1];
    int           img_count;
    logic         img_done_q;
    int           img_fd;

    initial begin
        string path;
        path   = "";
        img_fd = 0;
        void'($value$plusargs("img=%s", path));
        if (path == "") begin
            $display("TB_IMG_NOARG");
            $fatal(1);
        end
        img_fd = $fopen(path, "rb");
        if (img_fd == 0) begin
            $display("TB_IMG_OPEN path=%s", path);
            $fatal(1);
        end
    end

    always_ff @(posedge clk) begin
        int           nread;
        logic [511:0] rec;

        if (rst) begin
            img_count  <= 0;
            img_done_q <= 1'b0;
        end else if (!img_done_q) begin
            nread = $fread(rec, img_fd);
            if (nread == 0) begin
                $fclose(img_fd);
                img_done_q <= 1'b1;
            end else if (nread != 64) begin
                $display("TB_IMG_SHORT bytes=%0d record_bytes=64", nread);
                $fatal(1);
            end else begin
                if (img_count >= MEM_WORDS) begin
                    $display("TB_IMG_FULL count=%0d", img_count);
                    $fatal(1);
                end
                mem[img_count] <= rec;
                img_count      <= img_count + 1;
            end
        end
    end

    assign img_done = img_done_q;

    // ---- 命令队列与数据拍 ----
    logic [24:0] q_addr  [0:QDEPTH-1];
    logic [6:0]  q_len   [0:QDEPTH-1];
    logic [15:0] q_delay [0:QDEPTH-1];
    int          q_head, q_tail, q_count;

    logic         burst;
    logic [24:0]  cur_addr;
    logic [6:0]   cur_len;
    logic [6:0]   beat;
    logic [15:0]  gap_left;
    logic         dat_valid_q;
    logic [511:0] dat_data_q;
    logic         dat_last_q;

    logic [31:0] rng;
    int          bp;
    int          seed_arg;
    int          ddr0;
    logic [31:0] seed_val;

    function automatic logic [31:0] xs(input logic [31:0] x);
        x = x ^ (x << 13);
        x = x ^ (x >> 17);
        x = x ^ (x << 5);
        return x;
    endfunction

    initial begin
        bp       = 50;
        seed_arg = 1;
        ddr0     = 0;
        void'($value$plusargs("bp=%d", bp));
        void'($value$plusargs("seed=%d", seed_arg));
        void'($value$plusargs("ddr0=%d", ddr0));
        seed_val = 32'(seed_arg) * 32'd2654435761 + 32'd3 * 32'd40503 + 32'd12345;
        if (seed_val == 32'd0) seed_val = 32'd1;
    end

    assign cmd_ready = (q_count < QDEPTH);
    assign dat_valid = dat_valid_q;
    assign dat_data  = dat_data_q;
    assign dat_last  = dat_last_q;

    always_ff @(posedge clk) begin
        int lend;
        int aend;
        int gap_n;
        int midx;
        int q_inc;
        int q_dec;

        if (rst) begin
            q_count     <= 0;
            q_head      <= 0;
            q_tail      <= 0;
            burst       <= 1'b0;
            beat        <= '0;
            gap_left    <= '0;
            dat_valid_q <= 1'b0;
            dat_last_q  <= 1'b0;
            rng         <= seed_val;
            n_cmds      <= 32'd0;
            n_words     <= 32'd0;
        end else begin
            rng <= xs(rng);
            q_inc = 0;      // 同一拍里收命令与结束突发可以同时发生（多个主端口经仲裁共用读口时）
            q_dec = 0;

            // 1) 队列里的命令各自倒计时。
            for (int i = 0; i < QDEPTH; i++) begin
                if (q_delay[i] != 16'd0)
                    q_delay[i] <= q_delay[i] - 16'd1;
            end

            // 2) 收命令：检查地址与字数，入队。
            if (cmd_valid && cmd_ready) begin
                if (cmd_len[6]) begin
                    $display("TB_DDR_BADLEN addr=%0d len=%0d", cmd_addr, cmd_len);
                    $fatal(1);
                end
                lend = int'(cmd_addr) + int'(cmd_len) + 1;
                aend = int'(base) + img_count;
                if ((int'(cmd_addr) < int'(base)) || (lend > aend)
                    || (lend > int'(base) + MEM_WORDS)) begin
                    $display("TB_DDR_RANGE addr=%0d len=%0d base=%0d words=%0d",
                             cmd_addr, cmd_len, base, img_count);
                    $fatal(1);
                end
                q_addr[q_tail]  <= cmd_addr;
                q_len[q_tail]   <= cmd_len;
                q_delay[q_tail] <= (ddr0 != 0) ? 16'd0 : 16'(2 + (rng % 32'd19));
                q_tail          <= (q_tail == QDEPTH - 1) ? 0 : q_tail + 1;
                q_inc           = 1;
                n_cmds          <= n_cmds + 32'd1;
            end

            // 3) 队头延迟到点、没有正在回的突发时开始回数据。
            if (!burst && (q_count != 0) && (q_delay[q_head] == 16'd0)) begin
                burst    <= 1'b1;
                cur_addr <= q_addr[q_head];
                cur_len  <= q_len[q_head];
                beat     <= '0;
                gap_left <= '0;
            end

            // 4) 数据拍。
            if (burst && !dat_valid_q) begin
                if (gap_left != 16'd0) begin
                    gap_left <= gap_left - 16'd1;
                end else begin
                    midx = int'(cur_addr) - int'(base) + int'(beat);
                    dat_data_q  <= mem[midx];
                    dat_last_q  <= (beat == cur_len);
                    dat_valid_q <= 1'b1;
                end
            end else if (dat_valid_q && dat_ready) begin
                n_words <= n_words + 32'd1;
                if (beat == cur_len) begin
                    dat_valid_q <= 1'b0;
                    dat_last_q  <= 1'b0;
                    burst       <= 1'b0;
                    q_head      <= (q_head == QDEPTH - 1) ? 0 : q_head + 1;
                    q_dec       = 1;
                end else begin
                    beat        <= beat + 7'd1;
                    dat_valid_q <= 1'b0;
                    gap_n       = ((ddr0 == 0) && (bp > 0)
                                   && (int'(rng % 32'd100) < bp))
                                  ? (1 + int'((rng >> 8) % 32'd3)) : 0;
                    gap_left    <= 16'(gap_n);
                end
            end
            q_count <= q_count + q_inc - q_dec;
        end
    end

endmodule

// 控制点按 DUT 的排法拼进 s_p：p[a][b][c] 在 [((a*4+b)*3+c)*32 +: 32]。
`define GP_CTRL(a, b, c) \
    assign s_p[(((a)*4 + (b))*3 + (c))*32 +: 32] = \
        src_data[IN_P_``a``_``b``_``c``_LSB +: 32];

module tb_gbuf_pipe #(
    parameter int HIZ_EN    = 0,        // 1 = 打开四边形级 Hi-Z（默认关，原有 4 个用例不变）
    parameter int STITCH_EN = 0,        // 1 = 打开缝合（普通微四边形 + 缝合三角形一起进填充）
    parameter int DISP_EN   = 0         // 1 = 顶点位移打开，DDR 读口模型接上
) ();

    localparam int AW         = 19;
    localparam int DW         = 28;
    localparam int HALF_NS    = 5;             // 时钟周期 10 ns
    localparam int RST_CYCLES = 8;
    // 正式资产整帧要 10^7 拍量级；位移打开的用例还要先装约 47 万字的映像。
    localparam longint unsigned TIMEOUT = (DISP_EN != 0) ? 64'd200_000_000
                                                         : 64'd30_000_000;

    // 配置流记录的字节布局（见文件头）。与 tools/rtl/cases_gbuf_disp.py 的
    // CFG_FIELDS 一致：record_bytes = 16，各字段 LSB 如下。
    localparam int CFG_RB            = 16;
    localparam int CFG_RW            = 8 * CFG_RB;
    localparam int CFG_DISP_EN_LSB   = 120;
    localparam int CFG_TEX_BASE_LSB  = 88;
    localparam int CFG_DIR_WORDS_LSB = 56;
    localparam int CFG_BND_BASE_LSB  = 24;
    localparam int CFG_OWNER_EN_LSB  = 16;     // 属主复制开关（1 位）
    localparam int CFG_COLOR_EN_LSB  = 8;      // 片段颜色开关（1 位）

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

    localparam logic   CFG_HIZ_EN    = (HIZ_EN != 0);
    localparam logic   CFG_STITCH_EN = (STITCH_EN != 0);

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

    // 顶点位移：配置流（+cfg=）与 DDR 读口模型的信号
    localparam logic   CFG_DISP_EN = (DISP_EN != 0);
    logic [24:0]       cfg_tex_base;
    logic [24:0]       cfg_dir_words;
    logic [24:0]       cfg_bnd_base;
    logic              cfg_disp_en;
    logic              cfg_owner_en;
    logic              cfg_color_en;
    logic [15:0]       st_color_loads;
    logic [31:0]       st_color_wait;
    logic              cfg_ok;
    logic              err_owner;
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

    // ---- 配置流：DISP_EN = 1 时读 +cfg= 的一条记录，锁存四个字段 ----
    // 与 tb_vertex_disp.sv 一样在时间 0 读完；DISP_EN = 0 时不打开文件，字段全 0。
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

    // ---- 被测顶层 ----
    sru_gbuf_pipe #(.NPIX(480000), .AW(AW)) dut (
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
        .rd_cmd_valid    (rd_cmd_valid),
        .rd_cmd_ready    (rd_cmd_ready),
        .rd_cmd_addr     (rd_cmd_addr),
        .rd_cmd_len      (rd_cmd_len),
        .rd_dat_valid    (rd_dat_valid),
        .rd_dat_ready    (rd_dat_ready),
        .rd_dat_data     (rd_dat_data),
        .rd_dat_last     (rd_dat_last),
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

    // ---- DDR 读口模型：DISP_EN = 1 时接上；= 0 时把读口钉死（与接入位移前逐拍相同）----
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

    // ---- 输出记录：addr(32 无符号) filled(1) depth(28) word(64) ----
    // 不足一字节的字段在字节槽里右对齐（与 tb_zbuf / tb_depth_pipe 相同）。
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

        wait (rst == 1'b0);
        repeat (2) @(posedge clk);

        // 1) 清空 z-buffer（存储器没有初值）；DUT 同时给缝合单元 frame_start
        start_clear = 1'b1;
        @(posedge clk);
        start_clear = 1'b0;
        wait_busy_high();
        wait_busy_low();

        // 2) 两组查找表与相机参数都装好之后放行 in 流（位移打开时还要等映像装完）
        wait (lut_done && rlut_done && cam_done && cfg_ok && img_read_done);
        render_start = cycle;
        run = 1'b1;

        // 3) in 送完，给一拍 frame_flush（这一帧的根面片都送完了）
        wait (src_done);
        @(posedge clk);
        frame_flush = 1'b1;
        @(posedge clk);
        frame_flush = 1'b0;

        // 4) 等整条通路排空（idle 连续 64 拍）
        wait (idle);
        render_cycles = cycle - render_start;

        // 5) 读出深度图与 G-buffer
        start_dump = 1'b1;
        @(posedge clk);
        start_dump = 1'b0;
        wait (snk_done);

        repeat (200) @(posedge clk);
        sink.close();
        if (err_overflow || err_range || err_stitch || (CFG_DISP_EN && (err_disp || err_owner))) begin
            $display("TB_PIPE_ERROR overflow=%0b range=%0b stitch=%0b disp=%0b owner=%0b",
                     err_overflow, err_range, err_stitch, err_disp, err_owner);
            $fatal(1);
        end
        $display("TB_STAT render_cycles=%0d", render_cycles);
        $display("TB_STAT quads=%0d hiz_culled=%0d", stat_quads, stat_hiz_culled);
        $display("TB_STAT seam_quads=%0d", stat_seam_quads);
        if (CFG_DISP_EN)
            $display("TB_STAT ddr_cmds=%0d ddr_words=%0d", ddr_cmds, ddr_words);
        if (CFG_DISP_EN && cfg_color_en)
            $display("TB_STAT color_loads=%0d color_wait_cycles=%0d", st_color_loads, st_color_wait);
        if (CFG_DISP_EN && cfg_owner_en)
            $display("TB_STAT owner_queries=%0d owner_edge_hits=%0d owner_corner_changed=%0d owner_wait_cycles=%0d",
                     st_owner_queries, st_owner_edge, st_owner_corner, st_owner_wait);
        $display("TB_DONE records=%0d cycles=%0d", sink_count, cycle);
        $finish;
    end

endmodule

// 打开 Hi-Z 的顶层：用例 `gbuf_hiz_*_on` 用它，其余与 tb_gbuf_pipe 完全相同。
module tb_gbuf_pipe_hiz ();
    tb_gbuf_pipe #(.HIZ_EN(1)) u_tb ();
endmodule

// 打开缝合的顶层：用例 `gbuf_stitch_*` 用它（Hi-Z 关）。
module tb_gbuf_pipe_stitch ();
    tb_gbuf_pipe #(.HIZ_EN(0), .STITCH_EN(1)) u_tb ();
endmodule

// 缝合和 Hi-Z 都开：用例 `gbuf_stitch_teapot_hiz` 用它。
module tb_gbuf_pipe_stitch_hiz ();
    tb_gbuf_pipe #(.HIZ_EN(1), .STITCH_EN(1)) u_tb ();
endmodule

// 打开顶点位移的顶层（缝合开、Hi-Z 关）：用例 `gbuf_disp_*` 用它。
module tb_gbuf_pipe_disp ();
    tb_gbuf_pipe #(.HIZ_EN(0), .STITCH_EN(1), .DISP_EN(1)) u_tb ();
endmodule

`undef GP_CTRL
`default_nettype wire
