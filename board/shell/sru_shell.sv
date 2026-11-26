`default_nettype none

// --------------------------------------------------------------------------
// sru_shell —— SRU 的外壳（静态区）顶层，Microsoft FPGA 1768 / Catapult v3
//
// 来源：结构与 EMIF / PCIe 的连线照硬件实验室仓库 MS-FPGA1768-Hardware-Lab 的
// projects/05_ddr4/ddr4_top.sv（2026-11-24 复制改写，对方提交 3c131eb；该外壳 2026-11-19
// 在同一块板卡上实测通过）。上电脉冲、PR 冻结与核心复位保持、温度传感器读数、LED 的
// 写法取自那里；DMA 部分的连线照 projects/07_dma/dma.sv。
// 与 05 外壳不同的地方：
//   - 没有 flash 窗口、没有邮箱；BAR0 0x0000–0x0FFF 由 sru_shell_port 译码（PCIe 核心时钟）
//   - 每路 DDR 由 sru_ddr_chan 接两个主端口：核心（clk_sru）与主机 DMA（PCIe 核心时钟），
//     跨时钟域都在外壳里，核心只有 clk_sru 一个时钟
//   - 锁相环多出 150 MHz 的 clk_sru
//
// 静态区：PCIe #1 Gen3 x8（BAR0 + DMA）、PR 控制器、两路 DDR4 EMIF、sru_ddr_chan x2、
//         sru_shell_port（外壳寄存器、DMA 引擎、DMA ↔ DDR 桥）、温度、LED [3:0]。
// PR 区： u_core（接口见 docs/board.md 第 2 节）。基础版本里是测试核心，
//         渲染核心在实现版本里重新绑定。
//
// BAR0：0x0000–0x0FFF 外壳寄存器；0x1000–0x1FFF 核心寄存器窗口；0x2000 PR 控制器；
//       0x8000–0xFFFF 读写存储器。见 make_qsys.tcl 与 docs/board.md。
// LED： [0] A 路校准成功 [1] B 路校准成功 [2] 任一路校准失败 [3] 1 Hz 心跳
//       [8:4] 核心驱动（核心复位期间灭）。
// --------------------------------------------------------------------------
module sru_shell (
    input  wire         clk_100,        // AP20，板载 100 MHz
    input  wire         clk_pcie1,      // AN29/AN28，PCIe #1 参考时钟 100 MHz
    input  wire         pcie1_perstn,   // AW16
    input  wire [7:0]   pcie1_rx,
    output wire [7:0]   pcie1_tx,

    output wire [8:0]   led,

    // DDR4 上路（A；U7-U11），参考时钟 Y4
    input  wire         top_refclk,
    input  wire         top_oct_rzqin,
    output wire [0:0]   top_mem_ck,
    output wire [0:0]   top_mem_ck_n,
    output wire [16:0]  top_mem_a,
    output wire [0:0]   top_mem_act_n,
    output wire [1:0]   top_mem_ba,
    output wire [0:0]   top_mem_bg,
    output wire [0:0]   top_mem_cke,
    output wire [0:0]   top_mem_cs_n,
    output wire [0:0]   top_mem_odt,
    output wire [0:0]   top_mem_reset_n,
    output wire [0:0]   top_mem_par,
    input  wire [0:0]   top_mem_alert_n,
    inout  wire [8:0]   top_mem_dqs,
    inout  wire [8:0]   top_mem_dqs_n,
    inout  wire [71:0]  top_mem_dq,
    inout  wire [8:0]   top_mem_dbi_n,

    // DDR4 下路（B；U2-U6），参考时钟 Y3
    input  wire         bot_refclk,
    input  wire         bot_oct_rzqin,
    output wire [0:0]   bot_mem_ck,
    output wire [0:0]   bot_mem_ck_n,
    output wire [16:0]  bot_mem_a,
    output wire [0:0]   bot_mem_act_n,
    output wire [1:0]   bot_mem_ba,
    output wire [0:0]   bot_mem_bg,
    output wire [0:0]   bot_mem_cke,
    output wire [0:0]   bot_mem_cs_n,
    output wire [0:0]   bot_mem_odt,
    output wire [0:0]   bot_mem_reset_n,
    output wire [0:0]   bot_mem_par,
    input  wire [0:0]   bot_mem_alert_n,
    inout  wire [8:0]   bot_mem_dqs,
    inout  wire [8:0]   bot_mem_dqs_n,
    inout  wire [71:0]  bot_mem_dq,
    inout  wire [8:0]   bot_mem_dbi_n
);

    // ----------------------------------------------------------------------
    // 上电脉冲：锁相环复位与 EMIF 全局复位（都不能接常数）。静态区的寄存器可以带初值。
    // ----------------------------------------------------------------------
    reg [8:0]  pll_rst_cnt  = 9'd0;
    reg [11:0] emif_rst_cnt = 12'd0;
    always_ff @(posedge clk_100) begin
        if (!pll_rst_cnt[8])   pll_rst_cnt  <= pll_rst_cnt + 9'd1;
        if (!emif_rst_cnt[11]) emif_rst_cnt <= emif_rst_cnt + 12'd1;
    end
    wire pll_reset  = ~pll_rst_cnt[8];           // 2.56 us
    reg  emif_rst_n = 1'b0;                      // 20.48 us 后释放
    always_ff @(posedge clk_100) emif_rst_n <= emif_rst_cnt[11];

    wire clk_50, clk_sru, clk_pcie;
    wire pcie_app_nreset;
    wire pll_locked;

    // PCIe 核心时钟域的复位。
    reg rst_pcie = 1'b1;
    always_ff @(posedge clk_pcie) rst_pcie <= !pcie_app_nreset;
    // 每个接收单元一份副本（扇出与走线，整片编译 −0.272 ns，docs/board.md 3.9 节）。
    (* preserve *) reg rst_pcie_port = 1'b1, rst_pcie_cha = 1'b1, rst_pcie_chb = 1'b1;
    always_ff @(posedge clk_pcie) begin
        rst_pcie_port <= !pcie_app_nreset;
        rst_pcie_cha  <= !pcie_app_nreset;
        rst_pcie_chb  <= !pcie_app_nreset;
    end

    // ----------------------------------------------------------------------
    // 核心复位（clk_100 域产生）：PR 冻结期间与其后 511 拍、锁相环未锁定、
    // 主机写 CORE_CTRL[0] = 1 期间为高。
    // ----------------------------------------------------------------------
    wire        pr_freeze;
    wire [31:0] core_ctrl;                       // PCIe 核心时钟域的寄存器
    wire        pll_locked_s, core_rst_req_s;
    sru_sync_bits #(.W(2)) u_sync_c100 (
        .clk (clk_100),
        .d   ({pll_locked, core_ctrl[0]}),
        .q   ({pll_locked_s, core_rst_req_s})
    );

    reg [8:0] core_hold     = 9'h1FF;
    reg       core_rst_100  = 1'b1;
    always_ff @(posedge clk_100) begin
        if (pr_freeze || !pll_locked_s || core_rst_req_s)
            core_hold <= 9'h1FF;
        else if (core_hold != 9'd0)
            core_hold <= core_hold - 9'd1;
        core_rst_100 <= pr_freeze | ~pll_locked_s | core_rst_req_s | (core_hold != 9'd0);
    end

    // 同步到 clk_sru：rst_sru 是核心的同步复位。
    wire core_rst_sync;
    sru_sync_bits #(.W(1)) u_sync_rst_sru (.clk (clk_sru), .d (core_rst_100), .q (core_rst_sync));
    reg  rst_sru = 1'b1;
    always_ff @(posedge clk_sru) rst_sru <= core_rst_sync;
    // 两路 DDR 通道单元各一份副本（同上）。
    (* preserve *) reg rst_sru_cha = 1'b1, rst_sru_chb = 1'b1;
    always_ff @(posedge clk_sru) begin
        rst_sru_cha <= core_rst_sync;
        rst_sru_chb <= core_rst_sync;
    end

    // ----------------------------------------------------------------------
    // 温度传感器（照 05 外壳，clk_100）。
    // TEMP 字：[9:0] 转换结束时锁存的码值，[25:16] 原始输出，[27] eoc，[31:28] 转换计数。
    // 摄氏度 = 码值 * 693 / 1024 - 265。
    // ----------------------------------------------------------------------
    wire [9:0]  ts_tempout;
    wire        ts_eoc;
    reg  [23:0] ts_timer = 24'd0;
    reg         ts_reset = 1'b1;
    (* altera_attribute = "-name SYNCHRONIZER_IDENTIFICATION FORCED" *) reg [2:0] ts_eoc_sync = 3'd0;
    reg  [9:0]  ts_raw_m = 10'd0, ts_raw = 10'd0;
    reg  [9:0]  ts_code = 10'd0;
    reg  [3:0]  ts_count = 4'd0;
    reg  [7:0]  ts_settle = 8'd0;
    always_ff @(posedge clk_100) begin
        ts_timer    <= ts_timer + 24'd1;
        ts_reset    <= (ts_timer[23:16] == 8'd0);
        ts_eoc_sync <= {ts_eoc_sync[1:0], ts_eoc};
        ts_raw_m    <= ts_tempout;
        ts_raw      <= ts_raw_m;
        if (ts_eoc_sync[2:1] == 2'b01)
            ts_settle <= 8'd128;
        else if (ts_settle != 8'd0) begin
            ts_settle <= ts_settle - 8'd1;
            if (ts_settle == 8'd1) begin
                ts_code  <= ts_raw;
                ts_count <= ts_count + 4'd1;
            end
        end
    end
    wire [31:0] temp_word_100 = {ts_count, ts_eoc_sync[2], 1'b0, ts_raw, 6'd0, ts_code};

    // ----------------------------------------------------------------------
    // EMIF 信号
    // ----------------------------------------------------------------------
    wire         a_clk, b_clk, a_urst_n, b_urst_n;
    wire         a_cal_ok, a_cal_fail, b_cal_ok, b_cal_fail;
    wire         ae_read, ae_write, ae_ready, ae_rvalid;
    wire [24:0]  ae_addr;
    wire [575:0] ae_wdata, ae_rdata;
    wire [71:0]  ae_be;
    wire [6:0]   ae_burst;
    wire         be_read, be_write, be_ready, be_rvalid;
    wire [24:0]  be_addr;
    wire [575:0] be_wdata, be_rdata;
    wire [71:0]  be_be;
    wire [6:0]   be_burst;

    reg a_erst = 1'b1, b_erst = 1'b1;
    always_ff @(posedge a_clk) a_erst <= !a_urst_n;
    always_ff @(posedge b_clk) b_erst <= !b_urst_n;

    // ----------------------------------------------------------------------
    // 核心（PR 区）与它的两个 DDR 口、寄存器窗口
    // ----------------------------------------------------------------------
    wire         ca_c_valid, ca_c_ready, ca_c_write, ca_r_valid, ca_r_ready;
    wire [24:0]  ca_c_addr;
    wire [511:0] ca_c_wdata, ca_r_data;
    wire [63:0]  ca_c_be;
    wire         cb_c_valid, cb_c_ready, cb_c_write, cb_r_valid, cb_r_ready;
    wire [24:0]  cb_c_addr;
    wire [511:0] cb_c_wdata, cb_r_data;
    wire [63:0]  cb_c_be;

    wire [11:0]  cbr_addr;
    wire         cbr_read, cbr_write;
    wire [31:0]  cbr_wdata, core_csr_rdata;
    wire [15:0]  core_id;
    wire [4:0]   core_led;

    // 核心复位期间：读回 0、写丢弃（PR 期间核心的输出是垃圾）。
    reg cbr_rvalid = 1'b0;
    reg cbr_rgate  = 1'b1;
    always_ff @(posedge clk_sru) begin
        cbr_rvalid <= cbr_read;
        cbr_rgate  <= rst_sru;
    end
    wire [31:0] cbr_rdata = cbr_rgate ? 32'd0 : core_csr_rdata;

    // 核心：缺省是渲染核心 sru_core（2 路，已定事项第 51 条）；定义 SRU_TEST_CORE 时编测试核心。
    // 两者端口相同（docs/board.md 第 2 节）。2 路核心要约 2 450 个 RAM 块，PR 区圈不下，整片平铺编译（3.9 节）。
`ifdef SRU_TEST_CORE
    sru_core_test u_core (
`else
    sru_core #(.LANES(2)) u_core (
`endif
        .clk_sru    (clk_sru),
        .rst_sru    (rst_sru),
        .csr_addr   (cbr_addr[11:2]),
        .csr_read   (cbr_read  & ~rst_sru),
        .csr_write  (cbr_write & ~rst_sru),
        .csr_wdata  (cbr_wdata),
        .csr_rdata  (core_csr_rdata),
        .core_id    (core_id),
        .led        (core_led),
        .a_c_valid (ca_c_valid), .a_c_ready (ca_c_ready), .a_c_write (ca_c_write),
        .a_c_addr  (ca_c_addr),  .a_c_wdata (ca_c_wdata), .a_c_be    (ca_c_be),
        .a_r_valid (ca_r_valid), .a_r_ready (ca_r_ready), .a_r_data  (ca_r_data),
        .b_c_valid (cb_c_valid), .b_c_ready (cb_c_ready), .b_c_write (cb_c_write),
        .b_c_addr  (cb_c_addr),  .b_c_wdata (cb_c_wdata), .b_c_be    (cb_c_be),
        .b_r_valid (cb_r_valid), .b_r_ready (cb_r_ready), .b_r_data  (cb_r_data)
    );

    // ----------------------------------------------------------------------
    // PCIe 端口单元：外壳寄存器、DMA 引擎、DMA ↔ DDR 桥（PCIe 核心时钟）
    // ----------------------------------------------------------------------
    wire [11:0]  rbr_addr;
    wire         rbr_read, rbr_write;
    wire [31:0]  rbr_wdata, rbr_rdata;
    wire         rbr_rvalid;

    wire         rd_desc_valid, rd_desc_ready, rd_st_valid;
    wire [159:0] rd_desc_data;
    wire [31:0]  rd_st_data;
    wire         wr_desc_valid, wr_desc_ready, wr_st_valid;
    wire [159:0] wr_desc_data;
    wire [31:0]  wr_st_data;
    wire [63:0]  rdm_address;
    wire         rdm_write, rdm_waitrequest;
    wire [255:0] rdm_writedata;
    wire [31:0]  rdm_byteenable;
    wire [4:0]   rdm_burstcount;
    wire [63:0]  wrm_address;
    wire         wrm_read, wrm_waitrequest, wrm_readdatavalid;
    wire [255:0] wrm_readdata;
    wire [4:0]   wrm_burstcount;
    wire [63:0]  txs_address;
    wire         txs_chipselect, txs_write, txs_read, txs_waitrequest;
    wire [31:0]  txs_writedata;
    wire [3:0]   txs_byteenable;
    wire [4:0]   txs_burstcount;

    wire         ha_c_valid, ha_c_ready, ha_c_write, ha_r_valid, ha_r_ready;
    wire [24:0]  ha_c_addr;
    wire [511:0] ha_c_wdata, ha_r_data;
    wire [63:0]  ha_c_be;
    wire         hb_c_valid, hb_c_ready, hb_c_write, hb_r_valid, hb_r_ready;
    wire [24:0]  hb_c_addr;
    wire [511:0] hb_c_wdata, hb_r_data;
    wire [63:0]  hb_c_be;

    wire         a_p_quiet, a_h_quiet, b_p_quiet, b_h_quiet;

    // 状态同步到 PCIe 核心时钟（都是准静态量）。
    //   DDR_STATUS：A 路 [7:0]、B 路 [15:8]：[0] 校准成功 [1] 校准失败 [2] EMIF 用户复位已释放
    //               [3] 核心口安静 [4] 主机口安静；[16] 锁相环锁定
    //   CORE_STATUS：[15:0] 核心标识（核心复位期间为 0）[16] PR 冻结 [17] 核心复位中 [18] 锁相环锁定
    wire [10:0] ddr_st_s;
    sru_sync_bits #(.W(11)) u_sync_ddr_st (
        .clk (clk_pcie),
        .d   ({pll_locked,
               b_h_quiet, b_p_quiet, b_urst_n, b_cal_fail, b_cal_ok,
               a_h_quiet, a_p_quiet, a_urst_n, a_cal_fail, a_cal_ok}),
        .q   (ddr_st_s)
    );
    wire [31:0] ddr_status = {15'd0, ddr_st_s[10], 3'd0, ddr_st_s[9:5], 3'd0, ddr_st_s[4:0]};

    wire [17:0] core_st_s;
    sru_sync_bits #(.W(18)) u_sync_core_st (
        .clk (clk_pcie),
        .d   ({core_rst_100, pr_freeze, core_rst_100 ? 16'd0 : core_id}),
        .q   (core_st_s)
    );
    wire [31:0] core_status = {13'd0, ddr_st_s[10], core_st_s[17:16], core_st_s[15:0]};

    wire [31:0] temp_word;
    sru_sync_bits #(.W(32)) u_sync_temp (.clk (clk_pcie), .d (temp_word_100), .q (temp_word));

    sru_shell_port u_port (
        .clk               (clk_pcie),
        .rst               (rst_pcie_port),
        .av_address        (rbr_addr),
        .av_read           (rbr_read),
        .av_write          (rbr_write),
        .av_writedata      (rbr_wdata),
        .av_readdata       (rbr_rdata),
        .av_readdatavalid  (rbr_rvalid),
        .rd_desc_valid     (rd_desc_valid),
        .rd_desc_data      (rd_desc_data),
        .rd_desc_ready     (rd_desc_ready),
        .rd_st_valid       (rd_st_valid),
        .rd_st_data        (rd_st_data),
        .rdm_address       (rdm_address),
        .rdm_write         (rdm_write),
        .rdm_writedata     (rdm_writedata),
        .rdm_byteenable    (rdm_byteenable),
        .rdm_burstcount    (rdm_burstcount),
        .rdm_waitrequest   (rdm_waitrequest),
        .wr_desc_valid     (wr_desc_valid),
        .wr_desc_data      (wr_desc_data),
        .wr_desc_ready     (wr_desc_ready),
        .wr_st_valid       (wr_st_valid),
        .wr_st_data        (wr_st_data),
        .wrm_address       (wrm_address),
        .wrm_read          (wrm_read),
        .wrm_burstcount    (wrm_burstcount),
        .wrm_waitrequest   (wrm_waitrequest),
        .wrm_readdata      (wrm_readdata),
        .wrm_readdatavalid (wrm_readdatavalid),
        .txs_address       (txs_address),
        .txs_chipselect    (txs_chipselect),
        .txs_write         (txs_write),
        .txs_writedata     (txs_writedata),
        .txs_byteenable    (txs_byteenable),
        .txs_burstcount    (txs_burstcount),
        .txs_read          (txs_read),
        .txs_waitrequest   (txs_waitrequest),
        .a_c_valid (ha_c_valid), .a_c_ready (ha_c_ready), .a_c_write (ha_c_write),
        .a_c_addr  (ha_c_addr),  .a_c_wdata (ha_c_wdata), .a_c_be    (ha_c_be),
        .a_r_valid (ha_r_valid), .a_r_ready (ha_r_ready), .a_r_data  (ha_r_data),
        .b_c_valid (hb_c_valid), .b_c_ready (hb_c_ready), .b_c_write (hb_c_write),
        .b_c_addr  (hb_c_addr),  .b_c_wdata (hb_c_wdata), .b_c_be    (hb_c_be),
        .b_r_valid (hb_r_valid), .b_r_ready (hb_r_ready), .b_r_data  (hb_r_data),
        .temp_word         (temp_word),
        .ddr_status        (ddr_status),
        .core_status       (core_status),
        .core_ctrl         (core_ctrl)
    );

    // ----------------------------------------------------------------------
    // 两路 DDR：核心口（clk_sru）与主机口（PCIe 核心时钟）仲裁到 EMIF
    // ----------------------------------------------------------------------
    sru_ddr_chan u_chan_a (
        .e_clk (a_clk), .e_rst (a_erst),
        .e_read (ae_read), .e_write (ae_write), .e_addr (ae_addr), .e_wdata (ae_wdata),
        .e_be (ae_be), .e_burst (ae_burst), .e_ready (ae_ready),
        .e_rdata (ae_rdata), .e_rvalid (ae_rvalid),
        .p_clk (clk_sru), .p_rst (rst_sru_cha),
        .p_c_valid (ca_c_valid), .p_c_ready (ca_c_ready), .p_c_write (ca_c_write),
        .p_c_addr  (ca_c_addr),  .p_c_wdata (ca_c_wdata), .p_c_be    (ca_c_be),
        .p_r_valid (ca_r_valid), .p_r_ready (ca_r_ready), .p_r_data  (ca_r_data),
        .h_clk (clk_pcie), .h_rst (rst_pcie_cha),
        .h_c_valid (ha_c_valid), .h_c_ready (ha_c_ready), .h_c_write (ha_c_write),
        .h_c_addr  (ha_c_addr),  .h_c_wdata (ha_c_wdata), .h_c_be    (ha_c_be),
        .h_r_valid (ha_r_valid), .h_r_ready (ha_r_ready), .h_r_data  (ha_r_data),
        .p_quiet (a_p_quiet), .h_quiet (a_h_quiet)
    );

    sru_ddr_chan u_chan_b (
        .e_clk (b_clk), .e_rst (b_erst),
        .e_read (be_read), .e_write (be_write), .e_addr (be_addr), .e_wdata (be_wdata),
        .e_be (be_be), .e_burst (be_burst), .e_ready (be_ready),
        .e_rdata (be_rdata), .e_rvalid (be_rvalid),
        .p_clk (clk_sru), .p_rst (rst_sru_chb),
        .p_c_valid (cb_c_valid), .p_c_ready (cb_c_ready), .p_c_write (cb_c_write),
        .p_c_addr  (cb_c_addr),  .p_c_wdata (cb_c_wdata), .p_c_be    (cb_c_be),
        .p_r_valid (cb_r_valid), .p_r_ready (cb_r_ready), .p_r_data  (cb_r_data),
        .h_clk (clk_pcie), .h_rst (rst_pcie_chb),
        .h_c_valid (hb_c_valid), .h_c_ready (hb_c_ready), .h_c_write (hb_c_write),
        .h_c_addr  (hb_c_addr),  .h_c_wdata (hb_c_wdata), .h_c_be    (hb_c_be),
        .h_r_valid (hb_r_valid), .h_r_ready (hb_r_ready), .h_r_data  (hb_r_data),
        .p_quiet (b_p_quiet), .h_quiet (b_h_quiet)
    );

    // ----------------------------------------------------------------------
    // LED
    // ----------------------------------------------------------------------
    wire a_ok_s, b_ok_s, a_fail_s, b_fail_s;
    sru_sync_bits #(.W(4)) u_sync_led (
        .clk (clk_100),
        .d   ({a_cal_ok, b_cal_ok, a_cal_fail, b_cal_fail}),
        .q   ({a_ok_s, b_ok_s, a_fail_s, b_fail_s})
    );
    wire [4:0] core_led_s;
    sru_sync_bits #(.W(5)) u_sync_cled (.clk (clk_100), .d (core_led), .q (core_led_s));
    reg [26:0] hb = 27'd0;
    always_ff @(posedge clk_100) hb <= (hb == 27'd99_999_999) ? 27'd0 : hb + 27'd1;
    reg [8:0] led_r = 9'd0;
    always_ff @(posedge clk_100)
        led_r <= {core_rst_100 ? 5'd0 : core_led_s, hb < 27'd50_000_000,
                  a_fail_s | b_fail_s, b_ok_s, a_ok_s};
    assign led = led_r;

    // ----------------------------------------------------------------------
    // Platform Designer 系统（端口名由 make_qsys.tcl 的导出名决定）
    // ----------------------------------------------------------------------
    shell_sys u_sys (
        .clk_100_clk              (clk_100),
        .reset_reset_n            (1'b1),
        .clk_50_clk               (clk_50),
        .clk_sru_clk              (clk_sru),
        .pll_locked_export        (pll_locked),
        .pll_reset_reset          (pll_reset),

        .pcie_refclk_clk          (clk_pcie1),
        .pcie_npor_npor           (1'b1),
        .pcie_npor_pin_perst      (pcie1_perstn),
        .pcie_hip_serial_rx_in0   (pcie1_rx[0]),
        .pcie_hip_serial_rx_in1   (pcie1_rx[1]),
        .pcie_hip_serial_rx_in2   (pcie1_rx[2]),
        .pcie_hip_serial_rx_in3   (pcie1_rx[3]),
        .pcie_hip_serial_rx_in4   (pcie1_rx[4]),
        .pcie_hip_serial_rx_in5   (pcie1_rx[5]),
        .pcie_hip_serial_rx_in6   (pcie1_rx[6]),
        .pcie_hip_serial_rx_in7   (pcie1_rx[7]),
        .pcie_hip_serial_tx_out0  (pcie1_tx[0]),
        .pcie_hip_serial_tx_out1  (pcie1_tx[1]),
        .pcie_hip_serial_tx_out2  (pcie1_tx[2]),
        .pcie_hip_serial_tx_out3  (pcie1_tx[3]),
        .pcie_hip_serial_tx_out4  (pcie1_tx[4]),
        .pcie_hip_serial_tx_out5  (pcie1_tx[5]),
        .pcie_hip_serial_tx_out6  (pcie1_tx[6]),
        .pcie_hip_serial_tx_out7  (pcie1_tx[7]),

        .pcie_coreclk_clk               (clk_pcie),
        .pcie_app_nreset_reset_n        (pcie_app_nreset),

        .pcie_txs_address               (txs_address),
        .pcie_txs_chipselect            (txs_chipselect),
        .pcie_txs_byteenable            (txs_byteenable),
        .pcie_txs_readdata              (),
        .pcie_txs_writedata             (txs_writedata),
        .pcie_txs_read                  (txs_read),
        .pcie_txs_write                 (txs_write),
        .pcie_txs_readdatavalid         (),
        .pcie_txs_waitrequest           (txs_waitrequest),

        .pcie_rd_ast_rx_valid           (rd_desc_valid),
        .pcie_rd_ast_rx_data            (rd_desc_data),
        .pcie_rd_ast_rx_ready           (rd_desc_ready),
        .pcie_rd_ast_tx_valid           (rd_st_valid),
        .pcie_rd_ast_tx_data            (rd_st_data),
        .pcie_wr_ast_rx_valid           (wr_desc_valid),
        .pcie_wr_ast_rx_data            (wr_desc_data),
        .pcie_wr_ast_rx_ready           (wr_desc_ready),
        .pcie_wr_ast_tx_valid           (wr_st_valid),
        .pcie_wr_ast_tx_data            (wr_st_data),

        .pcie_dma_rd_master_address       (rdm_address),
        .pcie_dma_rd_master_write         (rdm_write),
        .pcie_dma_rd_master_writedata     (rdm_writedata),
        .pcie_dma_rd_master_waitrequest   (rdm_waitrequest),
        .pcie_dma_rd_master_burstcount    (rdm_burstcount),
        .pcie_dma_rd_master_byteenable    (rdm_byteenable),
        .pcie_dma_wr_master_address       (wrm_address),
        .pcie_dma_wr_master_read          (wrm_read),
        .pcie_dma_wr_master_readdata      (wrm_readdata),
        .pcie_dma_wr_master_waitrequest   (wrm_waitrequest),
        .pcie_dma_wr_master_burstcount    (wrm_burstcount),
        .pcie_dma_wr_master_readdatavalid (wrm_readdatavalid),

        .temp_corectl_corectl        (1'b1),
        .temp_reset_reset            (ts_reset),
        .temp_tempout_tempout        (ts_tempout),
        .temp_eoc_eoc                (ts_eoc),

        .pr_freeze_freeze            (pr_freeze),

        // 外壳寄存器（PCIe 核心时钟）
        .regs_br_m0_waitrequest      (1'b0),
        .regs_br_m0_readdata         (rbr_rdata),
        .regs_br_m0_readdatavalid    (rbr_rvalid),
        .regs_br_m0_burstcount       (),
        .regs_br_m0_writedata        (rbr_wdata),
        .regs_br_m0_address          (rbr_addr),
        .regs_br_m0_write            (rbr_write),
        .regs_br_m0_read             (rbr_read),
        .regs_br_m0_byteenable       (),
        .regs_br_m0_debugaccess      (),

        // 核心寄存器窗口（clk_sru）
        .core_br_m0_waitrequest      (1'b0),
        .core_br_m0_readdata         (cbr_rdata),
        .core_br_m0_readdatavalid    (cbr_rvalid),
        .core_br_m0_burstcount       (),
        .core_br_m0_writedata        (cbr_wdata),
        .core_br_m0_address          (cbr_addr),
        .core_br_m0_write            (cbr_write),
        .core_br_m0_read             (cbr_read),
        .core_br_m0_byteenable       (),
        .core_br_m0_debugaccess      (),

        // EMIF 上路（A）
        .emif_top_global_reset_reset_sink_reset_n       (emif_rst_n),
        .emif_top_pll_ref_clk_clock_sink_clk            (top_refclk),
        .emif_top_oct_conduit_end_oct_rzqin             (top_oct_rzqin),
        .emif_top_mem_conduit_end_mem_ck                (top_mem_ck),
        .emif_top_mem_conduit_end_mem_ck_n              (top_mem_ck_n),
        .emif_top_mem_conduit_end_mem_a                 (top_mem_a),
        .emif_top_mem_conduit_end_mem_act_n             (top_mem_act_n),
        .emif_top_mem_conduit_end_mem_ba                (top_mem_ba),
        .emif_top_mem_conduit_end_mem_bg                (top_mem_bg),
        .emif_top_mem_conduit_end_mem_cke               (top_mem_cke),
        .emif_top_mem_conduit_end_mem_cs_n              (top_mem_cs_n),
        .emif_top_mem_conduit_end_mem_odt               (top_mem_odt),
        .emif_top_mem_conduit_end_mem_reset_n           (top_mem_reset_n),
        .emif_top_mem_conduit_end_mem_par               (top_mem_par),
        .emif_top_mem_conduit_end_mem_alert_n           (top_mem_alert_n),
        .emif_top_mem_conduit_end_mem_dqs               (top_mem_dqs),
        .emif_top_mem_conduit_end_mem_dqs_n             (top_mem_dqs_n),
        .emif_top_mem_conduit_end_mem_dq                (top_mem_dq),
        .emif_top_mem_conduit_end_mem_dbi_n             (top_mem_dbi_n),
        .emif_top_status_conduit_end_local_cal_success  (a_cal_ok),
        .emif_top_status_conduit_end_local_cal_fail     (a_cal_fail),
        .emif_top_emif_usr_reset_reset_source_reset_n   (a_urst_n),
        .emif_top_emif_usr_clk_clock_source_clk         (a_clk),
        .emif_top_ctrl_amm_avalon_slave_0_waitrequest_n (ae_ready),
        .emif_top_ctrl_amm_avalon_slave_0_read          (ae_read),
        .emif_top_ctrl_amm_avalon_slave_0_write         (ae_write),
        .emif_top_ctrl_amm_avalon_slave_0_address       (ae_addr),
        .emif_top_ctrl_amm_avalon_slave_0_readdata      (ae_rdata),
        .emif_top_ctrl_amm_avalon_slave_0_writedata     (ae_wdata),
        .emif_top_ctrl_amm_avalon_slave_0_burstcount    (ae_burst),
        .emif_top_ctrl_amm_avalon_slave_0_byteenable    (ae_be),
        .emif_top_ctrl_amm_avalon_slave_0_readdatavalid (ae_rvalid),

        // EMIF 下路（B）
        .emif_bot_global_reset_reset_sink_reset_n       (emif_rst_n),
        .emif_bot_pll_ref_clk_clock_sink_clk            (bot_refclk),
        .emif_bot_oct_conduit_end_oct_rzqin             (bot_oct_rzqin),
        .emif_bot_mem_conduit_end_mem_ck                (bot_mem_ck),
        .emif_bot_mem_conduit_end_mem_ck_n              (bot_mem_ck_n),
        .emif_bot_mem_conduit_end_mem_a                 (bot_mem_a),
        .emif_bot_mem_conduit_end_mem_act_n             (bot_mem_act_n),
        .emif_bot_mem_conduit_end_mem_ba                (bot_mem_ba),
        .emif_bot_mem_conduit_end_mem_bg                (bot_mem_bg),
        .emif_bot_mem_conduit_end_mem_cke               (bot_mem_cke),
        .emif_bot_mem_conduit_end_mem_cs_n              (bot_mem_cs_n),
        .emif_bot_mem_conduit_end_mem_odt               (bot_mem_odt),
        .emif_bot_mem_conduit_end_mem_reset_n           (bot_mem_reset_n),
        .emif_bot_mem_conduit_end_mem_par               (bot_mem_par),
        .emif_bot_mem_conduit_end_mem_alert_n           (bot_mem_alert_n),
        .emif_bot_mem_conduit_end_mem_dqs               (bot_mem_dqs),
        .emif_bot_mem_conduit_end_mem_dqs_n             (bot_mem_dqs_n),
        .emif_bot_mem_conduit_end_mem_dq                (bot_mem_dq),
        .emif_bot_mem_conduit_end_mem_dbi_n             (bot_mem_dbi_n),
        .emif_bot_status_conduit_end_local_cal_success  (b_cal_ok),
        .emif_bot_status_conduit_end_local_cal_fail     (b_cal_fail),
        .emif_bot_emif_usr_reset_reset_source_reset_n   (b_urst_n),
        .emif_bot_emif_usr_clk_clock_source_clk         (b_clk),
        .emif_bot_ctrl_amm_avalon_slave_0_waitrequest_n (be_ready),
        .emif_bot_ctrl_amm_avalon_slave_0_read          (be_read),
        .emif_bot_ctrl_amm_avalon_slave_0_write         (be_write),
        .emif_bot_ctrl_amm_avalon_slave_0_address       (be_addr),
        .emif_bot_ctrl_amm_avalon_slave_0_readdata      (be_rdata),
        .emif_bot_ctrl_amm_avalon_slave_0_writedata     (be_wdata),
        .emif_bot_ctrl_amm_avalon_slave_0_burstcount    (be_burst),
        .emif_bot_ctrl_amm_avalon_slave_0_byteenable    (be_be),
        .emif_bot_ctrl_amm_avalon_slave_0_readdatavalid (be_rvalid)
    );

endmodule

`default_nettype wire
