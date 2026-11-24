`default_nettype none
// --------------------------------------------------------------------------
// sru_shell_port — SRU 外壳的 PCIe 端口单元
//
// 来源：硬件实验室仓库 MS-FPGA1768-Hardware-Lab，
//       projects/07_dma/dma_port.sv（BAR0 寄存器、两个描述符引擎、TXS 状态
//       写回、图案发生 / 校验、数据通路），复制日期 2026-11-24，
//       对方仓库提交 3c131eb。
//       07_dma 的 DMA 引擎与数据通路 2026-11-20 在板卡上实测通过
//       （双向各约 7.1 GB/s，数据全对）。
//
// 本文件相对 dma_port.sv 的改动：
//   1. 模块名 dma_port → sru_shell_port；端口宽度 av_address 16 → 12 位
//      （BAR0 只到 0x0FFF）。
//   2. 去掉片上 4 MB RAM（dma_ram）和它的读延迟对齐；DDR 方向全部交给
//      sru_dma_ddr（rtl/src/shell/sru_dma_ddr.sv）。
//   3. FPGA 地址：addr[32] = 1 进图案窗口（写由 sru_dma_checker 校验、读由
//      sru_dma_pattern 产生）；addr[32] = 0 进 sru_dma_ddr（addr[31] 选路，
//      addr[30:0] 是路内字节地址）。写突发按拍拆到两边；读突发按
//      dma_port.sv 的约定整个落在一边，两个来源按 wrm 的命令顺序串行返回。
//   4. 外壳状态与控制：0x300 DDR_STATUS、0x304 CORE_STATUS、0x308 CORE_CTRL、
//      0x310 DMA_WR_WORDS、0x314 DMA_RD_WORDS、0x318 DMA_ERR。
//   5. 主机内存块表从 0x1000 挪到 0x800 + 8*i（0x800–0x9FF），规则不变。
//   6. SHELL_ID / CAPS / VERSION / RAM_BYTES 改成 SRU 的值（参数在下面）。
//   7. 描述符引擎、TXS 写回、图案校验器改用 sru_dma_* 模块；逻辑照抄。
//   8. 加这段来源说明（原文英文注释与寄存器表保留在下面）。
//
// BAR0 register map (byte offsets; 32-bit registers; unmapped reads return 0)
//   0x000 SHELL_ID    RO  0x53525501 ("SRU", version 1)
//   0x004 CAPS        RO  0x00000015 (bit 0 DDR4, bit 2 PR, bit 4 DMA)
//   0x008 CAPS2       RO  0
//   0x00C PORT_INDEX  RO  hard IP this unit serves (0 = PCIe #1)
//   0x010 SCRATCH     RW
//   0x030 COUNTER     RO  core clock cycle counter [31:0]
//   0x040 ID          RO  0x50434945 (checked by the Windows test driver)
//   0x050 TEMP        RO  die temperature word (synchronised input)
//   0x060 VERSION     RO  0x53520001
//   0x064 CLK_HZ      RO  250000000
//   0x068 RAM_BYTES   RO  0 (no on-chip RAM)
//   0x06C CHUNK_SHIFT RO  22 (4 MB chunks)
//   0x070 CHUNK_COUNT RO  64
//   0x074 TIME_LO     RO  core clock cycle counter [31:0]; a read latches TIME_HI
//   0x078 TIME_HI     RO  [63:32] latched by the TIME_LO read
//   0x080 CTRL        WO  [0] start H2D [1] start D2H (both in one write =
//                         simultaneous start) [4] abort both [8] clear checker
//   0x084 STATUS      RO  [0] H2D busy [1] D2H busy [2] H2D done [3] D2H done
//                         [4] H2D aborted [5] D2H aborted
//   0x088 PAT_SEED    RW  pattern seed
//   0x08C PAT_BASE_HI RO  1 (pattern window = 0x1_0000_0000)
//   0x100 H2D block, 0x180 D2H block (same layout, offsets within the block):
//     +0x00 FPGA_LO  +0x04 FPGA_HI   RW  Avalon start address
//     +0x08 LENGTH                   RW  bytes per pass, multiple of 32
//     +0x0C CHUNK0                   RW  [5:0] first chunk-table entry
//     +0x10 DESC_SHIFT               RW  log2 descriptor bytes, 8..19 (reset 19)
//     +0x14 LOOPS                    RW  [15:0] passes (reset 1)
//     +0x18 MAX_OUT                  RW  [7:0] descriptors in flight 1..64 (reset 64)
//     +0x1C SEQ                      RW  written to status record DW0
//     +0x20 STAT_LO  +0x24 STAT_HI   RW  host bus address of the 16-byte status
//                                        record (0 = none)
//     +0x40 DESC_ISSUED  +0x44 DESC_DONE  +0x48 DESC_ERR      RO
//     +0x4C STATE        RO  [0] busy [1] done [2] aborted
//     +0x50/54 T_FIRST   +0x58/5C T_LAST     RO  64-bit cycle stamps
//     +0x60/64 D_FIRST   +0x68/6C D_LAST     RO  first / last data beat
//     +0x70/74 BEATS                         RO  256-bit data beats
//     +0x78/7C CYCLES                        RO  T_LAST - T_FIRST
//   0x200 checker: +0x00 ERR_COUNT  +0x04/08 ERR_ADDR  +0x0C ERR_EXP
//                  +0x10 ERR_GOT    +0x14/18 BEATS            (all RO)
//   0x300 DDR_STATUS  RO  ddr_status input
//   0x304 CORE_STATUS RO  core_status input
//   0x308 CORE_CTRL   RW  core_ctrl output (reset 0)
//   0x310 DMA_WR_WORDS RO sru_dma_ddr st_wr_words
//   0x314 DMA_RD_WORDS RO sru_dma_ddr st_rd_words
//   0x318 DMA_ERR      RO bit 0 = err_cross (sticky until reset)
//   0x800 + 8*i  chunk table entry i (i = 0..63), WO: write LO (+0) first,
//                the HI write (+4) commits the 64-bit host bus address
// --------------------------------------------------------------------------
module sru_shell_port #(
    parameter int        PORT_INDEX = 0,
    parameter bit [31:0] SHELL_ID   = 32'h5352_5501,
    parameter bit [31:0] CAPS       = 32'h0000_0015
) (
    input  wire logic         clk,
    input  wire logic         rst,              // 同步高有效
    input  wire logic [31:0]  temp_word,
    input  wire logic [31:0]  ddr_status,
    input  wire logic [31:0]  core_status,
    output logic [31:0]       core_ctrl,

    // BAR0 (Avalon-MM slave behind the mm_bridge, byte addresses 0x000-0xFFF)
    input  wire logic [11:0]  av_address,
    input  wire logic         av_read,
    input  wire logic         av_write,
    input  wire logic [31:0]  av_writedata,
    output logic [31:0]       av_readdata,
    output logic              av_readdatavalid,

    // read DMA (host -> FPGA)
    output logic              rd_desc_valid,
    output logic [159:0]      rd_desc_data,
    input  wire logic         rd_desc_ready,
    input  wire logic         rd_st_valid,
    input  wire logic [31:0]  rd_st_data,
    input  wire logic [63:0]  rdm_address,
    input  wire logic         rdm_write,
    input  wire logic [255:0] rdm_writedata,
    input  wire logic [31:0]  rdm_byteenable,
    input  wire logic [4:0]   rdm_burstcount,
    output logic              rdm_waitrequest,

    // write DMA (FPGA -> host)
    output logic              wr_desc_valid,
    output logic [159:0]      wr_desc_data,
    input  wire logic         wr_desc_ready,
    input  wire logic         wr_st_valid,
    input  wire logic [31:0]  wr_st_data,
    input  wire logic [63:0]  wrm_address,
    input  wire logic         wrm_read,
    input  wire logic [4:0]   wrm_burstcount,
    output logic              wrm_waitrequest,
    output logic [255:0]      wrm_readdata,
    output logic              wrm_readdatavalid,

    // hard IP TX slave (status records)
    output logic [63:0]       txs_address,
    output logic              txs_chipselect,
    output logic              txs_write,
    output logic [31:0]       txs_writedata,
    output logic [3:0]        txs_byteenable,
    output logic [4:0]        txs_burstcount,
    output logic              txs_read,
    input  wire logic         txs_waitrequest,

    // DDR H 口 A（0 路）
    output logic              a_c_valid,
    input  wire logic         a_c_ready,
    output logic              a_c_write,
    output logic [24:0]       a_c_addr,
    output logic [511:0]      a_c_wdata,
    output logic [63:0]       a_c_be,
    input  wire logic         a_r_valid,
    output logic              a_r_ready,
    input  wire logic [511:0] a_r_data,

    // DDR H 口 B（1 路）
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
    import sru_dma_pkg::*;

    localparam logic [31:0] VERSION  = 32'h5352_0001;
    localparam logic [31:0] RAM_BYTES = 32'd0;

    // ------------------------------------------------------------ time base
    logic [63:0] now;
    always_ff @(posedge clk) begin
        if (rst) now <= 64'd0;
        else     now <= now + 64'd1;
    end

    // ------------------------------------------------------------ registers
    logic [31:0] scratch, seed, time_hi_l;
    logic [31:0] cfg_fpga_lo [2], cfg_fpga_hi [2], cfg_len [2], cfg_seq [2];
    logic [31:0] cfg_stat_lo [2], cfg_stat_hi [2];
    logic [5:0]  cfg_chunk0 [2];
    logic [4:0]  cfg_shift [2];
    logic [15:0] cfg_loops [2];
    logic [7:0]  cfg_max_out [2];
    logic [31:0] tbl_lo;
    logic        tbl_we;
    logic [5:0]  tbl_idx;
    logic [63:0] tbl_data;
    logic [1:0]  start;
    logic        abort, chk_clear;

    // engine results
    logic         busy [2], done [2], aborted [2];
    logic [31:0]  issued [2], dcnt [2], derr [2];
    logic [63:0]  t_first [2], t_last [2], d_first [2], d_last [2], nbeats [2];
    logic [63:0]  rec_addr [2];
    logic [1:0]   rec_req, rec_ack;
    wire  [63:0]  cycles0 = t_last[0] - t_first[0];
    wire  [63:0]  cycles1 = t_last[1] - t_first[1];

    // checker results
    logic [31:0]  chk_err, chk_exp, chk_got;
    logic [63:0]  chk_addr, chk_beats;

    // DDR 桥的统计与跨路标志
    logic [31:0]  st_wr_words, st_rd_words;
    logic         err_cross;

    wire wsel_dir = av_address[7];        // 0x100 block -> 0, 0x180 block -> 1
    wire [6:0] woff = av_address[6:0];

    always_ff @(posedge clk) begin
        start     <= 2'b00;
        abort     <= 1'b0;
        chk_clear <= 1'b0;
        tbl_we    <= 1'b0;

        if (av_write) begin
            if (av_address[11:9] == 3'b100) begin
                // chunk table, 0x800 + 8*i（i = 0..63，0x800–0x9FF）
                if (!av_address[2]) begin
                    tbl_lo <= av_writedata;
                end else begin
                    tbl_we   <= 1'b1;
                    tbl_idx  <= av_address[8:3];
                    tbl_data <= {av_writedata, tbl_lo};
                end
            end else if (av_address[11:8] == 4'h1) begin
                case (woff)
                7'h00: cfg_fpga_lo[wsel_dir] <= av_writedata;
                7'h04: cfg_fpga_hi[wsel_dir] <= av_writedata;
                7'h08: cfg_len[wsel_dir]     <= av_writedata;
                7'h0C: cfg_chunk0[wsel_dir]  <= av_writedata[5:0];
                7'h10: cfg_shift[wsel_dir]   <= av_writedata[4:0];
                7'h14: cfg_loops[wsel_dir]   <= av_writedata[15:0];
                7'h18: cfg_max_out[wsel_dir] <= av_writedata[7:0];
                7'h1C: cfg_seq[wsel_dir]     <= av_writedata;
                7'h20: cfg_stat_lo[wsel_dir] <= av_writedata;
                7'h24: cfg_stat_hi[wsel_dir] <= av_writedata;
                default: ;
                endcase
            end else begin
                case (av_address)
                12'h010: scratch   <= av_writedata;
                12'h080: begin
                    start     <= av_writedata[1:0];
                    abort     <= av_writedata[4];
                    chk_clear <= av_writedata[8] | av_writedata[0];   // a H2D start clears too
                end
                12'h088: seed      <= av_writedata;
                12'h308: core_ctrl <= av_writedata;
                default: ;
                endcase
            end
        end

        if (rst) begin
            scratch <= 32'd0;
            seed    <= 32'd0;
            for (int d = 0; d < 2; d++) begin
                cfg_fpga_lo[d] <= 32'd0;
                cfg_fpga_hi[d] <= 32'd0;
                cfg_len[d]     <= 32'd0;
                cfg_chunk0[d]  <= 6'd0;
                cfg_shift[d]   <= 5'(DESC_SHIFT_MAX);
                cfg_loops[d]   <= 16'd1;
                cfg_max_out[d] <= 8'd64;
                cfg_seq[d]     <= 32'd0;
                cfg_stat_lo[d] <= 32'd0;
                cfg_stat_hi[d] <= 32'd0;
            end
            core_ctrl <= 32'd0;
        end
    end

    // read path: registered, readdatavalid one cycle after read
    function automatic logic [31:0] dir_reg(input int d, input logic [6:0] o);
        case (o)
        7'h00: return cfg_fpga_lo[d];
        7'h04: return cfg_fpga_hi[d];
        7'h08: return cfg_len[d];
        7'h0C: return {26'd0, cfg_chunk0[d]};
        7'h10: return {27'd0, cfg_shift[d]};
        7'h14: return {16'd0, cfg_loops[d]};
        7'h18: return {24'd0, cfg_max_out[d]};
        7'h1C: return cfg_seq[d];
        7'h20: return cfg_stat_lo[d];
        7'h24: return cfg_stat_hi[d];
        7'h40: return issued[d];
        7'h44: return dcnt[d];
        7'h48: return derr[d];
        7'h4C: return {29'd0, aborted[d], done[d], busy[d]};
        7'h50: return t_first[d][31:0];
        7'h54: return t_first[d][63:32];
        7'h58: return t_last[d][31:0];
        7'h5C: return t_last[d][63:32];
        7'h60: return d_first[d][31:0];
        7'h64: return d_first[d][63:32];
        7'h68: return d_last[d][31:0];
        7'h6C: return d_last[d][63:32];
        7'h70: return nbeats[d][31:0];
        7'h74: return nbeats[d][63:32];
        7'h78: return (d == 0) ? cycles0[31:0]  : cycles1[31:0];
        7'h7C: return (d == 0) ? cycles0[63:32] : cycles1[63:32];
        default: return 32'd0;
        endcase
    endfunction

    always_ff @(posedge clk) begin
        av_readdatavalid <= av_read;
        if (av_read) begin
            av_readdata <= 32'd0;
            if (av_address[11:8] == 4'h1) begin
                av_readdata <= dir_reg(wsel_dir ? 1 : 0, woff);
            end else begin
                case (av_address)
                12'h000: av_readdata <= SHELL_ID;
                12'h004: av_readdata <= CAPS;
                12'h008: av_readdata <= 32'd0;
                12'h00C: av_readdata <= 32'(PORT_INDEX);
                12'h010: av_readdata <= scratch;
                12'h030: av_readdata <= now[31:0];
                12'h040: av_readdata <= 32'h50434945;
                12'h050: av_readdata <= temp_word;
                12'h060: av_readdata <= VERSION;
                12'h064: av_readdata <= 32'(CLK_HZ);
                12'h068: av_readdata <= RAM_BYTES;
                12'h06C: av_readdata <= 32'(CHUNK_SHIFT);
                12'h070: av_readdata <= 32'(CHUNK_ENTRIES);
                12'h074: begin
                    av_readdata <= now[31:0];
                    time_hi_l   <= now[63:32];
                end
                12'h078: av_readdata <= time_hi_l;
                12'h084: av_readdata <= {26'd0, aborted[1], aborted[0], done[1], done[0],
                                          busy[1], busy[0]};
                12'h088: av_readdata <= seed;
                12'h08C: av_readdata <= 32'd1;
                12'h200: av_readdata <= chk_err;
                12'h204: av_readdata <= chk_addr[31:0];
                12'h208: av_readdata <= chk_addr[63:32];
                12'h20C: av_readdata <= chk_exp;
                12'h210: av_readdata <= chk_got;
                12'h214: av_readdata <= chk_beats[31:0];
                12'h218: av_readdata <= chk_beats[63:32];
                12'h300: av_readdata <= ddr_status;
                12'h304: av_readdata <= core_status;
                12'h308: av_readdata <= core_ctrl;
                12'h310: av_readdata <= st_wr_words;
                12'h314: av_readdata <= st_rd_words;
                12'h318: av_readdata <= {31'd0, err_cross};
                default: ;
                endcase
            end
        end
        if (rst)
            av_readdatavalid <= 1'b0;
    end

    // ------------------------------------------------------------ DDR 桥
    logic        ddr_rdm_write;
    logic [63:0] ddr_rdm_address;
    logic [255:0] ddr_rdm_writedata;
    logic [31:0] ddr_rdm_byteenable;
    logic [4:0]  ddr_rdm_burstcount;
    logic        ddr_rdm_waitrequest;

    logic        ddr_wrm_read;
    logic [63:0] ddr_wrm_address;
    logic [4:0]  ddr_wrm_burstcount;
    logic        ddr_wrm_waitrequest;
    logic [255:0] ddr_wrm_readdata;
    logic        ddr_wrm_readdatavalid;

    sru_dma_ddr u_ddr (
        .clk (clk),
        .rst (rst),
        .rdm_address (ddr_rdm_address),
        .rdm_write (ddr_rdm_write),
        .rdm_writedata (ddr_rdm_writedata),
        .rdm_byteenable (ddr_rdm_byteenable),
        .rdm_burstcount (ddr_rdm_burstcount),
        .rdm_waitrequest (ddr_rdm_waitrequest),
        .wrm_address (ddr_wrm_address),
        .wrm_read (ddr_wrm_read),
        .wrm_burstcount (ddr_wrm_burstcount),
        .wrm_waitrequest (ddr_wrm_waitrequest),
        .wrm_readdata (ddr_wrm_readdata),
        .wrm_readdatavalid (ddr_wrm_readdatavalid),
        .a_c_valid (a_c_valid),
        .a_c_ready (a_c_ready),
        .a_c_write (a_c_write),
        .a_c_addr (a_c_addr),
        .a_c_wdata (a_c_wdata),
        .a_c_be (a_c_be),
        .a_r_valid (a_r_valid),
        .a_r_ready (a_r_ready),
        .a_r_data (a_r_data),
        .b_c_valid (b_c_valid),
        .b_c_ready (b_c_ready),
        .b_c_write (b_c_write),
        .b_c_addr (b_c_addr),
        .b_c_wdata (b_c_wdata),
        .b_c_be (b_c_be),
        .b_r_valid (b_r_valid),
        .b_r_ready (b_r_ready),
        .b_r_data (b_r_data),
        .st_wr_words (st_wr_words),
        .st_rd_words (st_rd_words),
        .err_cross (err_cross)
    );

    // ------------------------------------------------------------ 写方向分路
    // 硬核的读 DMA（rdm_*）只在每一拍的第一拍给出地址和 burstcount，之后每拍
    // +32 字节。本单元自己记住突发的起始地址和拍数，按地址位 addr[32] 把每一拍
    // 分成两类：
    //   addr[32] = 1 → sru_dma_checker（图案窗口，不落 DDR）；
    //   addr[32] = 0 → sru_dma_ddr（路内地址 addr[31:0]）。
    // 同一个硬核突发里如果跨了 addr[32]，就拆成几段；每段从 sru_dma_ddr 的角度
    // 看是一个独立突发（burstcount 用这一段剩下的拍数）。主机工具当前不产生这种
    // 突发（描述符 ≤ 512 KB 且与 4 GB 边界对齐），这里只是不让它把状态搞乱。
    logic        iw_active;
    logic [63:0] iw_start;
    logic [4:0]  iw_n, iw_idx;
    logic [4:0]  iw_cur_n, iw_cur_i;
    logic [63:0] iw_addr;
    logic [32:0] iw_cur33;
    logic        iw_accept, iw_pattern, iw_stop;
    logic [4:0]  iw_run;

    assign iw_cur_n = iw_active ? iw_n   : rdm_burstcount;
    assign iw_cur_i = iw_active ? iw_idx : 5'd0;
    assign iw_addr  = iw_active ? (iw_start + {54'd0, iw_idx, 5'd0}) : rdm_address;
    assign iw_cur33 = iw_active ? (iw_start[32:0] + {23'd0, iw_idx, 5'd0})
                                : rdm_address[32:0];
    assign iw_pattern = iw_cur33[32];

    // 从当前拍起、连续落在同一个窗口的拍数。当前拍地址的 addr[32] 不变的最长
    // 前缀（最多 16 拍）；只算低 33 位，不需要完整的 64 位加法。
    function automatic logic win33(input logic [32:0] base, input logic [4:0] idx);
        logic [32:0] a;
        a = base + {23'd0, idx, 5'd0};
        return a[32];
    endfunction

    always_comb begin
        iw_run  = 5'd1;
        iw_stop = 1'b0;
        for (int k = 1; k < 16; k++) begin
            if (!iw_stop && ((iw_cur_i + 5'(k)) < iw_cur_n) &&
                (win33(iw_cur33, iw_cur_i + 5'(k)) == iw_cur33[32]))
                iw_run = iw_run + 5'd1;
            else
                iw_stop = 1'b1;
        end
    end

    assign rdm_waitrequest  = rdm_write && !iw_pattern && ddr_rdm_waitrequest;
    assign iw_accept        = rdm_write && !rdm_waitrequest;
    assign ddr_rdm_write    = rdm_write && !iw_pattern && !ddr_rdm_waitrequest;
    assign ddr_rdm_address  = iw_addr;
    assign ddr_rdm_writedata = rdm_writedata;
    assign ddr_rdm_byteenable = rdm_byteenable;
    assign ddr_rdm_burstcount = iw_run;

    always_ff @(posedge clk) begin
        if (rst) begin
            iw_active <= 1'b0;
            iw_start  <= 64'd0;
            iw_n      <= 5'd0;
            iw_idx    <= 5'd0;
        end else if (iw_accept) begin
            if (!iw_active) begin
                iw_start  <= rdm_address;
                iw_n      <= (rdm_burstcount == 5'd0) ? 5'd1 : rdm_burstcount;
                iw_idx    <= (rdm_burstcount > 5'd1) ? 5'd1 : 5'd0;
                iw_active <= (rdm_burstcount > 5'd1);
            end else begin
                iw_idx <= iw_idx + 5'd1;
                if ((iw_idx + 5'd1) >= iw_n)
                    iw_active <= 1'b0;
            end
        end
    end

    sru_dma_checker u_checker (
        .clk        (clk),
        .rst        (rst),
        .clear      (chk_clear),
        .seed       (seed),
        .beat_valid (iw_accept && iw_pattern),
        .beat_addr  (iw_addr),
        .beat_data  (rdm_writedata),
        .beat_be    (rdm_byteenable),
        .err_count  (chk_err),
        .err_addr   (chk_addr),
        .err_exp    (chk_exp),
        .err_got    (chk_got),
        .beats      (chk_beats)
    );

    // ------------------------------------------------------------ 读方向分路
    // 一个读突发整个落在图案窗口或整个落在 DDR（主机工具保证）。两个来源的
    // 数据要按 wrm 的命令顺序返回，所以这里按突发串行：上一串的全部读数据送完
    // 才接受下一串。图案串由 sru_dma_pattern 产生；DDR 串交给 sru_dma_ddr，
    // 它的返回顺序已经按命令顺序记过账。
    typedef enum logic [1:0] {RD_IDLE, RD_PAT, RD_DDR} rd_state_t;
    rd_state_t   rd_state;
    logic [4:0]  rd_rem;
    logic        pat_start;
    logic [63:0] pat_start_addr;
    logic [4:0]  pat_n;
    logic        pat_valid, pat_last;
    logic [255:0] pat_data;

    wire [4:0] rd_n       = (wrm_burstcount == 5'd0) ? 5'd1 : wrm_burstcount;
    wire       rd_pattern = wrm_address[32];
    wire       rd_accept  = wrm_read && !wrm_waitrequest;

    assign wrm_waitrequest   = (rd_state != RD_IDLE) ||
                               (!rd_pattern && ddr_wrm_waitrequest);
    assign ddr_wrm_read      = wrm_read && !wrm_waitrequest && !rd_pattern;
    assign ddr_wrm_address   = wrm_address;
    assign ddr_wrm_burstcount = wrm_burstcount;

    assign wrm_readdata      = (rd_state == RD_PAT) ? pat_data : ddr_wrm_readdata;
    assign wrm_readdatavalid = (rd_state == RD_PAT) ? pat_valid : ddr_wrm_readdatavalid;

    sru_dma_pattern u_pattern (
        .clk         (clk),
        .rst         (rst),
        .seed        (seed),
        .start       (pat_start),
        .start_addr  (pat_start_addr),
        .burstcount  (pat_n),
        .out_valid   (pat_valid),
        .out_data    (pat_data),
        .out_last    (pat_last)
    );

    always_ff @(posedge clk) begin
        if (rst) begin
            rd_state       <= RD_IDLE;
            rd_rem         <= 5'd0;
            pat_start      <= 1'b0;
            pat_start_addr <= 64'd0;
            pat_n          <= 5'd0;
        end else begin
            pat_start <= 1'b0;
            case (rd_state)
            RD_IDLE: begin
                if (rd_accept) begin
                    if (rd_pattern) begin
                        rd_state       <= RD_PAT;
                        pat_start      <= 1'b1;
                        pat_start_addr <= wrm_address;
                        pat_n          <= rd_n;
                    end else begin
                        rd_state <= RD_DDR;
                        rd_rem   <= rd_n;
                    end
                end
            end
            RD_PAT: begin
                if (pat_last)
                    rd_state <= RD_IDLE;
            end
            RD_DDR: begin
                if (ddr_wrm_readdatavalid) begin
                    rd_rem <= rd_rem - 5'd1;
                    if (rd_rem == 5'd1)
                        rd_state <= RD_IDLE;
                end
            end
            default: rd_state <= RD_IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------ engines
    logic [127:0] rec0, rec1;
    assign rec0 = {derr[0][15:0], dcnt[0][15:0], cycles0[63:32], cycles0[31:0], cfg_seq[0]};
    assign rec1 = {derr[1][15:0], dcnt[1][15:0], cycles1[63:32], cycles1[31:0], cfg_seq[1]};

    sru_dma_dir #(.IS_WRITE(1'b0)) u_h2d (
        .clk            (clk),
        .rst            (rst),
        .now            (now),
        .cfg_fpga_addr  ({cfg_fpga_hi[0], cfg_fpga_lo[0]}),
        .cfg_length     (cfg_len[0]),
        .cfg_chunk0     (cfg_chunk0[0]),
        .cfg_desc_shift (cfg_shift[0]),
        .cfg_loops      (cfg_loops[0]),
        .cfg_max_out    (cfg_max_out[0]),
        .cfg_stat_addr  ({cfg_stat_hi[0], cfg_stat_lo[0]}),
        .start          (start[0]),
        .abort          (abort),
        .tbl_we         (tbl_we),
        .tbl_idx        (tbl_idx),
        .tbl_data       (tbl_data),
        .desc_valid     (rd_desc_valid),
        .desc_data      (rd_desc_data),
        .desc_ready     (rd_desc_ready),
        .st_valid       (rd_st_valid),
        .st_data        (rd_st_data),
        .beat           (rdm_write && !rdm_waitrequest),
        .rec_req        (rec_req[0]),
        .rec_ack        (rec_ack[0]),
        .rec_addr       (rec_addr[0]),
        .busy           (busy[0]),
        .done           (done[0]),
        .aborted        (aborted[0]),
        .desc_issued    (issued[0]),
        .desc_done      (dcnt[0]),
        .desc_err       (derr[0]),
        .t_first        (t_first[0]),
        .t_last         (t_last[0]),
        .d_first        (d_first[0]),
        .d_last         (d_last[0]),
        .beats          (nbeats[0])
    );

    sru_dma_dir #(.IS_WRITE(1'b1)) u_d2h (
        .clk            (clk),
        .rst            (rst),
        .now            (now),
        .cfg_fpga_addr  ({cfg_fpga_hi[1], cfg_fpga_lo[1]}),
        .cfg_length     (cfg_len[1]),
        .cfg_chunk0     (cfg_chunk0[1]),
        .cfg_desc_shift (cfg_shift[1]),
        .cfg_loops      (cfg_loops[1]),
        .cfg_max_out    (cfg_max_out[1]),
        .cfg_stat_addr  ({cfg_stat_hi[1], cfg_stat_lo[1]}),
        .start          (start[1]),
        .abort          (abort),
        .tbl_we         (tbl_we),
        .tbl_idx        (tbl_idx),
        .tbl_data       (tbl_data),
        .desc_valid     (wr_desc_valid),
        .desc_data      (wr_desc_data),
        .desc_ready     (wr_desc_ready),
        .st_valid       (wr_st_valid),
        .st_data        (wr_st_data),
        .beat           (wrm_readdatavalid),
        .rec_req        (rec_req[1]),
        .rec_ack        (rec_ack[1]),
        .rec_addr       (rec_addr[1]),
        .busy           (busy[1]),
        .done           (done[1]),
        .aborted        (aborted[1]),
        .desc_issued    (issued[1]),
        .desc_done      (dcnt[1]),
        .desc_err       (derr[1]),
        .t_first        (t_first[1]),
        .t_last         (t_last[1]),
        .d_first        (d_first[1]),
        .d_last         (d_last[1]),
        .beats          (nbeats[1])
    );

    sru_dma_txs_writer u_txs (
        .clk             (clk),
        .rst             (rst),
        .req             (rec_req),
        .ack             (rec_ack),
        .addr0           (rec_addr[0]),
        .addr1           (rec_addr[1]),
        .rec0            (rec0),
        .rec1            (rec1),
        .txs_address     (txs_address),
        .txs_write       (txs_write),
        .txs_writedata   (txs_writedata),
        .txs_waitrequest (txs_waitrequest)
    );

    assign txs_chipselect = txs_write;
    assign txs_byteenable = 4'hF;
    assign txs_burstcount = 5'd1;
    assign txs_read       = 1'b0;

endmodule
`default_nettype wire
