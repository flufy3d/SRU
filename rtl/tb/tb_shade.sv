`default_nettype none
// 延迟着色电路 sru_shade 的测试平台顶层。
//
// 七路输入流，全部装完之后才放行像素流：
//   pm   面片号 -> 材质号（addr 14 位、data 8 位；写口不反压）
//   mat  材质参数表（addr 6 位、data 256 位）
//   s2l  sRGB -> 线性（addr 8 位、data 16 位）
//   l2s  线性 -> sRGB（addr 9 位、data 8 位）
//   rsq  rsqrt 表（addr 8 位、data 20 位）
//   cfg  帧配置（1 条记录：灯光、半球光、inv2f、宽高、背景、unlit_eyes）
//   in   像素流（covered / word / px / py / last）
// 一路输出流 out（r/g/b 各 8 位）。向量记录格式见 tools/rtl/vec.py，*_vec.svh 由仿真入口生成。
// 结束条件：所有源与接收端都 done 后再等 200 拍，关输出文件，打印 TB_DONE。
`include "pm_vec.svh"
`include "mat_vec.svh"
`include "s2l_vec.svh"
`include "l2s_vec.svh"
`include "rsq_vec.svh"
`include "cfg_vec.svh"
`include "in_vec.svh"
`include "out_vec.svh"

module tb_shade;

    logic            clk;
    logic            rst;
    longint unsigned cycle;

    // ---- 表流 ----
    logic              pm_valid, pm_ready;
    logic [PM_RW-1:0]  pm_data;
    logic              pm_done;

    logic              mat_valid, mat_ready;
    logic [MAT_RW-1:0] mat_data;
    logic              mat_done;

    logic              s2l_valid, s2l_ready;
    logic [S2L_RW-1:0] s2l_data;
    logic              s2l_done;

    logic              l2s_valid, l2s_ready;
    logic [L2S_RW-1:0] l2s_data;
    logic              l2s_done;

    logic              rsq_valid, rsq_ready;
    logic [RSQ_RW-1:0] rsq_data;
    logic              rsq_done;

    // ---- 帧配置流 ----
    logic              cfg_valid, cfg_ready;
    logic [CFG_RW-1:0] cfg_data;
    logic              cfg_done;

    // ---- 像素流 ----
    logic              src_valid, src_ready;
    logic [IN_RW-1:0]  src_data;
    logic              src_done;

    // ---- 输出流 ----
    logic              snk_valid, snk_ready;
    logic [OUT_RW-1:0] snk_data;
    logic              snk_done;
    longint unsigned   sink_count;

    // DUT 端口
    logic [143:0] cfg_light_dir;
    logic [188:0] cfg_light_w;
    logic [47:0]  cfg_hemi_dir;
    logic [62:0]  cfg_hemi_sky;
    logic [62:0]  cfg_hemi_ground;
    logic [15:0]  cfg_inv2f;
    logic [9:0]   cfg_width, cfg_height;
    logic [7:0]   cfg_bg;
    logic         cfg_unlit_eyes;

    logic         s_valid, s_ready;
    logic         s_covered;
    logic [63:0]  s_word;
    logic [9:0]   s_px, s_py;
    logic         s_last;
    logic         m_valid, m_ready;
    logic [23:0]  m_rgb;
    logic         m_last;

    logic         run;     // 所有表与配置到齐后才放行像素流

    tb_clkrst u_clkrst (
        .clk   (clk),
        .rst   (rst),
        .cycle (cycle)
    );

    // ---- 表流：写口不会反压，valid 即写 ----
    vec_source #(.RB(PM_RB), .ARG("pm"), .SALT(2)) pm_src (
        .clk (clk), .rst (rst), .valid (pm_valid), .ready (pm_ready),
        .data (pm_data), .done (pm_done)
    );
    assign pm_ready = 1'b1;

    vec_source #(.RB(MAT_RB), .ARG("mat"), .SALT(3)) mat_src (
        .clk (clk), .rst (rst), .valid (mat_valid), .ready (mat_ready),
        .data (mat_data), .done (mat_done)
    );
    assign mat_ready = 1'b1;

    vec_source #(.RB(S2L_RB), .ARG("s2l"), .SALT(4)) s2l_src (
        .clk (clk), .rst (rst), .valid (s2l_valid), .ready (s2l_ready),
        .data (s2l_data), .done (s2l_done)
    );
    assign s2l_ready = 1'b1;

    vec_source #(.RB(L2S_RB), .ARG("l2s"), .SALT(5)) l2s_src (
        .clk (clk), .rst (rst), .valid (l2s_valid), .ready (l2s_ready),
        .data (l2s_data), .done (l2s_done)
    );
    assign l2s_ready = 1'b1;

    vec_source #(.RB(RSQ_RB), .ARG("rsq"), .SALT(6)) rsq_src (
        .clk (clk), .rst (rst), .valid (rsq_valid), .ready (rsq_ready),
        .data (rsq_data), .done (rsq_done)
    );
    assign rsq_ready = 1'b1;

    // ---- 帧配置：1 条记录，收到就锁存 ----
    vec_source #(.RB(CFG_RB), .ARG("cfg"), .SALT(7)) cfg_src (
        .clk (clk), .rst (rst), .valid (cfg_valid), .ready (cfg_ready),
        .data (cfg_data), .done (cfg_done)
    );
    assign cfg_ready = 1'b1;

    always_ff @(posedge clk) begin
        if (rst) begin
            cfg_light_dir   <= 144'd0;
            cfg_light_w     <= 189'd0;
            cfg_hemi_dir    <= 48'd0;
            cfg_hemi_sky    <= 63'd0;
            cfg_hemi_ground <= 63'd0;
            cfg_inv2f       <= 16'd0;
            cfg_width       <= 10'd0;
            cfg_height      <= 10'd0;
            cfg_bg          <= 8'd0;
            cfg_unlit_eyes  <= 1'b0;
        end else if (cfg_valid) begin
            cfg_light_dir   <= {cfg_data[CFG_L2Z_LSB +: 16],
                                cfg_data[CFG_L2Y_LSB +: 16],
                                cfg_data[CFG_L2X_LSB +: 16],
                                cfg_data[CFG_L1Z_LSB +: 16],
                                cfg_data[CFG_L1Y_LSB +: 16],
                                cfg_data[CFG_L1X_LSB +: 16],
                                cfg_data[CFG_L0Z_LSB +: 16],
                                cfg_data[CFG_L0Y_LSB +: 16],
                                cfg_data[CFG_L0X_LSB +: 16]};
            cfg_light_w     <= {cfg_data[CFG_W_2_2_LSB +: 21],
                                cfg_data[CFG_W_2_1_LSB +: 21],
                                cfg_data[CFG_W_2_0_LSB +: 21],
                                cfg_data[CFG_W_1_2_LSB +: 21],
                                cfg_data[CFG_W_1_1_LSB +: 21],
                                cfg_data[CFG_W_1_0_LSB +: 21],
                                cfg_data[CFG_W_0_2_LSB +: 21],
                                cfg_data[CFG_W_0_1_LSB +: 21],
                                cfg_data[CFG_W_0_0_LSB +: 21]};
            cfg_hemi_dir    <= {cfg_data[CFG_HZ_LSB +: 16],
                                cfg_data[CFG_HY_LSB +: 16],
                                cfg_data[CFG_HX_LSB +: 16]};
            cfg_hemi_sky    <= {cfg_data[CFG_SKY_B_LSB +: 21],
                                cfg_data[CFG_SKY_G_LSB +: 21],
                                cfg_data[CFG_SKY_R_LSB +: 21]};
            cfg_hemi_ground <= {cfg_data[CFG_GND_B_LSB +: 21],
                                cfg_data[CFG_GND_G_LSB +: 21],
                                cfg_data[CFG_GND_R_LSB +: 21]};
            cfg_inv2f       <= cfg_data[CFG_INV2F_LSB +: 16];
            cfg_width       <= cfg_data[CFG_WIDTH_LSB +: 10];
            cfg_height      <= cfg_data[CFG_HEIGHT_LSB +: 10];
            cfg_bg          <= cfg_data[CFG_BG_LSB +: 8];
            cfg_unlit_eyes  <= cfg_data[CFG_UNLIT_EYES_LSB];
        end
    end

    // ---- 像素流：run 之前不放行（valid 压 0、ready 压 0，源会保持第一条记录）----
    vec_source #(.RB(IN_RB), .ARG("in"), .SALT(0)) src (
        .clk (clk), .rst (rst), .valid (src_valid), .ready (src_ready),
        .data (src_data), .done (src_done)
    );

    assign s_valid   = src_valid && run;
    assign src_ready = s_ready && run;
    assign s_covered = src_data[IN_COVERED_LSB];
    assign s_word    = src_data[IN_WORD_LSB +: 64];
    assign s_px      = src_data[IN_PX_LSB +: 10];
    assign s_py      = src_data[IN_PY_LSB +: 10];
    assign s_last    = src_data[IN_LAST_LSB];

    always_ff @(posedge clk) begin
        if (rst) begin
            run <= 1'b0;
        end else if (pm_done && mat_done && s2l_done && l2s_done && rsq_done && cfg_done) begin
            run <= 1'b1;
        end
    end

    sru_shade dut (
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
        .cfg_light_dir  (cfg_light_dir),
        .cfg_light_w    (cfg_light_w),
        .cfg_hemi_dir   (cfg_hemi_dir),
        .cfg_hemi_sky   (cfg_hemi_sky),
        .cfg_hemi_ground(cfg_hemi_ground),
        .cfg_inv2f      (cfg_inv2f),
        .cfg_w          (cfg_width),
        .cfg_h          (cfg_height),
        .cfg_bg         (cfg_bg),
        .cfg_unlit_eyes (cfg_unlit_eyes),
        .s_valid        (s_valid),
        .s_ready        (s_ready),
        .s_covered      (s_covered),
        .s_word         (s_word),
        .s_px           (s_px),
        .s_py           (s_py),
        .s_last         (s_last),
        .m_valid        (m_valid),
        .m_ready        (m_ready),
        .m_rgb          (m_rgb),
        .m_last         (m_last)
    );

    // 输出记录：r(8) g(8) b(8)，字段右对齐在各自的字节槽里。
    always_comb begin
        snk_data = '0;
        snk_data[OUT_R_LSB +: 8] = m_rgb[23:16];
        snk_data[OUT_G_LSB +: 8] = m_rgb[15:8];
        snk_data[OUT_B_LSB +: 8] = m_rgb[7:0];
    end

    assign snk_valid = m_valid;
    assign m_ready   = snk_ready;

    vec_sink #(.RB(OUT_RB), .ARG("out"), .SALT(1)) sink (
        .clk (clk), .rst (rst), .valid (snk_valid), .ready (snk_ready),
        .data (snk_data), .done (snk_done), .count (sink_count)
    );

    initial begin
        wait (pm_done && mat_done && s2l_done && l2s_done && rsq_done
              && cfg_done && src_done && snk_done);
        repeat (200) @(posedge clk);
        sink.close();
        $display("TB_DONE records=%0d cycles=%0d", sink_count, cycle);
        $finish;
    end

endmodule
`default_nettype wire
