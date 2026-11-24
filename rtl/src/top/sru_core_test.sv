`default_nettype none
// 第一次上板用的测试核心 `sru_core_test`（PR 区，只有一个时钟 clk_sru）。
//
// 端口与寄存器表见 `docs/board.md` 第 2 节与第 3.5 节；本模块回答四个问题：
//   1. 两路 DDR 经外壳的口读写是否正确、每拍能做多少；
//   2. 部分字节掩码的写是否正确（G-buffer 按像素写依赖它）；
//   3. 读延迟是多少拍（命令握手到数据握手）、连续读的吞吐；
//   4. 核心写进 DDR 的一帧经主机 DMA 读回来是否逐位正确。
//
// 四个测试（TEST[2:0]）：
//   1 顺序写 + 读回比对：`[ADDR, ADDR+COUNT)` 全掩码写图案，再读回逐字比对；
//     写、读各尽量每拍一条命令，读阶段在途的读不超过 16 条。
//   2 部分掩码：每个字三步——全掩码写图案、用掩码 M 写取反图案、读回比对
//     「按 M 逐字节合并」；M 按字循环取 12 种（见 `mask_of`）。
//   3 读延迟：对范围内每个字发一次读，GAP > 0 时上一条数据回来后空 GAP 拍再发，
//     GAP = 0 时连续发（在途不超过 16 条）；记最小 / 最大 / 和 / 64 项直方图。
//   4 测试图案帧：产生 800×600 像素流进 `sru_frame_writer`，经 `sru_wr_adapt`
//     写到 A 路；`WR_WORDS` 是写出的字数（30000），`WR_CYCLES` 是帧的拍数
//     （第一个像素握手到最后一个字被 DDR 收下）。
//
// 图案见 `sru/board/pattern.py`（同一式子的 Python 版）：
//   字：第 k 个 32 位字 = xorshift32(({a[24:0], 4'(k)} ^ s))，k = 0 是最低 32 位。
//   像素：R = x[7:0] ^ s[7:0]，G = y[7:0] ^ s[15:8]，
//         B = (x[9:8] << 6) | (y[9:8] << 4) | ((x[4] ^ y[4]) ? 4'hF : 4'h0)。
//
// 一次只跑一个测试：忙的时候再写启动位忽略。中止后停止发新命令，等已发出的读
// 数据全部回来（丢掉）再回空闲；已发出的写命令照常由 DDR 口完成。帧测试中止时
// `sru_frame_writer` / `sru_wr_adapt` 由内部复位清掉，没送出的字丢弃。
//
// 寄存器（字节偏移；`csr_rdata` 在读请求的下一拍有效；未列出的地址读 0、写忽略）：
//   0x000 ID        {16'h0001, 16'h5401}
//   0x004 CTRL      [0] 启动 [1] 中止（只写）
//   0x008 TEST      [2:0] 测试号 1–4，[4] 路（0 = A，1 = B；测试 4 固定 A）
//   0x00C STATUS    [0] 忙 [1] 完成 [2] 有错误 [3] 被中止 [4] err_len（帧测试）
//   0x010 ADDR      起始字地址（25 位）
//   0x014 COUNT     字数（测试 1–3）
//   0x018 SEED      图案种子
//   0x01C GAP       测试 3：两次读之间的空拍数
//   0x020 ERR_WORDS 出错的字数
//   0x024 ERR_ADDR  第一个出错的字地址
//   0x028 ERR_INFO  测试 2：第一个出错的字用的掩码序号；其余 0
//   0x02C WR_CYCLES 写阶段拍数（第一条写命令握手到最后一个写命令握手；测试 4 是帧的拍数）
//   0x030 RD_CYCLES 读阶段拍数（第一条读命令握手到最后一个数据握手）
//   0x034 WR_WORDS  已写的字数
//   0x038 RD_WORDS  已读的字数
//   0x03C LAT_MIN   测试 3：延迟最小值（拍，复位值 0xFFFFFFFF）
//   0x040 LAT_MAX   最大值
//   0x044/0x048 LAT_SUM_LO/HI 延迟之和（64 位）
//   0x04C CLK_HZ    150000000
//   0x080–0x0BC ERR_EXP[0..15] 第一个出错的字的期望值（低位在前）
//   0x0C0–0x0FC ERR_GOT[0..15] 实际读到的值
//   0x100–0x1FC LAT_HIST[0..63] 第 i 项 = 延迟为 i 拍的次数；第 63 项 = ≥ 63 拍的次数
//
// 位宽：地址 25 位；计数器 32 位；`cnt`/`wi` 等下标 32 位（COUNT 是 32 位寄存器）。
// 没有上电初值、没有 `initial`；状态、计数器、valid 都在 `rst_sru` 分支里赋值，
// 只有纯数据寄存器（`err_exp` / `err_got` 由 rst 清，`out_*` 在 valid 有效时才有意义）
// 例外；直方图、ERR_EXP/ERR_GOT 由 rst 与启动清零（不靠存储器初值）。
module sru_core_test (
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

    // ------------------------------------------------------------------ 常数
    localparam int  FRAME_W      = 800;
    localparam int  FRAME_H      = 600;
    localparam int  FRAME_WORDS  = FRAME_W * FRAME_H / 16;   // 30000
    localparam logic [31:0] CLK_HZ = 32'd150_000_000;
    localparam int  READ_MAX     = 16;       // 在途读上限
    localparam int  TS_DEPTH     = 16;       // 读时间戳队列深度

    // 寄存器字地址（字节偏移 / 4；0x00–0x1F）
    localparam logic [4:0] R_ID        = 5'h00;
    localparam logic [4:0] R_CTRL      = 5'h01;
    localparam logic [4:0] R_TEST      = 5'h02;
    localparam logic [4:0] R_STATUS    = 5'h03;
    localparam logic [4:0] R_ADDR      = 5'h04;
    localparam logic [4:0] R_COUNT     = 5'h05;
    localparam logic [4:0] R_SEED      = 5'h06;
    localparam logic [4:0] R_GAP       = 5'h07;
    localparam logic [4:0] R_ERR_WORDS = 5'h08;
    localparam logic [4:0] R_ERR_ADDR  = 5'h09;
    localparam logic [4:0] R_ERR_INFO  = 5'h0A;
    localparam logic [4:0] R_WR_CYCLES = 5'h0B;
    localparam logic [4:0] R_RD_CYCLES = 5'h0C;
    localparam logic [4:0] R_WR_WORDS  = 5'h0D;
    localparam logic [4:0] R_RD_WORDS  = 5'h0E;
    localparam logic [4:0] R_LAT_MIN   = 5'h0F;
    localparam logic [4:0] R_LAT_MAX   = 5'h10;
    localparam logic [4:0] R_LAT_SUMLO = 5'h11;
    localparam logic [4:0] R_LAT_SUMHI = 5'h12;
    localparam logic [4:0] R_CLK_HZ    = 5'h13;
    // 0x20–0x2F ERR_EXP、0x30–0x3F ERR_GOT、0x40–0x7F LAT_HIST

    // ------------------------------------------------------------------ 图案函数
    // 一步 xorshift32（移位 13 / 17 / 5），输入 0 先换成 0x9E3779B9。
    function automatic logic [31:0] xs32(input logic [31:0] x);
        logic [31:0] y;
        y = (x == 32'd0) ? 32'h9E37_79B9 : x;
        y = y ^ (y << 13);
        y = y ^ (y >> 17);
        y = y ^ (y << 5);
        return y;
    endfunction

    // 字地址 a、种子 s 的 512 位图案：第 k 个 32 位字 = xs32({a[24:0], 4'(k)} ^ s)。
    function automatic logic [511:0] word_pattern(input logic [24:0] a, input logic [31:0] s);
        logic [511:0] w;
        for (int k = 0; k < 16; k++) begin
            w[32 * k +: 32] = xs32({3'd0, a, 4'(k)} ^ s);
        end
        return w;
    endfunction

    // 按字节掩码合并：be[b] 为 1 取 inv 的字节，否则取 pat 的字节。
    function automatic logic [511:0] merge_be(input logic [511:0] pat,
                                              input logic [511:0] inv,
                                              input logic [63:0]  be);
        logic [511:0] w;
        for (int b = 0; b < 64; b++) begin
            w[8 * b +: 8] = be[b] ? inv[8 * b +: 8] : pat[8 * b +: 8];
        end
        return w;
    endfunction

    // 测试 2 的 12 种掩码：0–7 单个 8 字节（第 j 个 8 字节为 1）、
    // 8 低 32 字节、9 高 32 字节、10 全 0、11 0xAAAA...
    function automatic logic [63:0] mask_of(input logic [3:0] idx);
        case (idx)
            4'd0:    mask_of = 64'h0000_0000_0000_00FF;
            4'd1:    mask_of = 64'h0000_0000_0000_FF00;
            4'd2:    mask_of = 64'h0000_0000_00FF_0000;
            4'd3:    mask_of = 64'h0000_0000_FF00_0000;
            4'd4:    mask_of = 64'h0000_00FF_0000_0000;
            4'd5:    mask_of = 64'h0000_FF00_0000_0000;
            4'd6:    mask_of = 64'h00FF_0000_0000_0000;
            4'd7:    mask_of = 64'hFF00_0000_0000_0000;
            4'd8:    mask_of = 64'h0000_0000_FFFF_FFFF;
            4'd9:    mask_of = 64'hFFFF_FFFF_0000_0000;
            4'd10:   mask_of = 64'h0000_0000_0000_0000;
            default: mask_of = 64'hAAAA_AAAA_AAAA_AAAA;
        endcase
    endfunction

    // 测试图案帧的像素颜色 {R, G, B}。
    function automatic logic [23:0] pixel_rgb(input logic [9:0] x,
                                              input logic [9:0] y,
                                              input logic [31:0] s);
        logic [7:0] r, g, b;
        r = x[7:0] ^ s[7:0];
        g = y[7:0] ^ s[15:8];
        b = {x[9:8], 6'd0} | {2'd0, y[9:8], 4'd0}
            | ((x[4] ^ y[4]) ? 8'h0F : 8'h00);
        return {r, g, b};
    endfunction

    // ------------------------------------------------------------------ 寄存器
    logic [4:0]  reg_test;      // [2:0] 测试号，[4] 路
    logic [24:0] reg_addr;
    logic [31:0] reg_count;
    logic [31:0] reg_seed;
    logic [31:0] reg_gap;

    logic        busy_r, done_r, err_r, aborted_r, err_len_r;
    logic        ck_pending;
    logic        err_view;      // 对外的「有错误」：结束时锁存的 err_r，或比对流水刚记下的错误

    logic [31:0] err_words_r;
    logic [24:0] err_addr_r;
    logic [31:0] err_info_r;
    logic [511:0] err_exp_r, err_got_r;

    logic [31:0] wr_cycles_r, rd_cycles_r, wr_words, rd_words;
    logic [31:0] lat_min_r, lat_max_r;
    logic [63:0] lat_sum_r;
    logic [31:0] lat_hist [0:63];
    logic        lp1_v, lp2_v;      // 延迟统计的两级流水
    logic [31:0] lp1_lat;
    logic [5:0]  lp2_idx;

    // 启动时锁存的工作参数
    logic        w_port;        // 0 = A，1 = B
    logic [24:0] w_addr;
    logic [31:0] w_count;
    logic [31:0] w_seed;
    logic [31:0] w_gap;

    // 运行状态
    typedef enum logic [3:0] {
        S_IDLE     = 4'd0,
        S_T1_WRITE = 4'd1,
        S_T1_READ  = 4'd2,
        S_T2_WR1   = 4'd3,
        S_T2_WR2   = 4'd4,
        S_T2_RD    = 4'd5,
        S_T2_WAIT  = 4'd6,
        S_T3_ISSUE = 4'd7,
        S_T4_PIX   = 4'd8,
        S_T4_WAIT  = 4'd9,
        S_ABORT    = 4'd10
    } state_t;

    state_t      state;
    logic [31:0] cyc;           // 自由运行的拍计数（复位清零）

    // 直接命令（测试 1–3）
    logic        tc_valid, tc_write;
    logic [24:0] tc_addr;
    logic [511:0] tc_wdata;
    logic [63:0] tc_be;

    // 下标与计数
    logic [31:0] wi;            // 测试 1 已发出的写命令数
    logic [31:0] ri;            // 测试 1/3 已发出的读命令数
    logic [31:0] rr;            // 测试 1/3 已收到的数据数
    logic [31:0] t2_i;          // 测试 2 当前字
    logic [3:0]  t2_mi;         // 测试 2 当前掩码序号

    logic        wr_started, rd_started;
    logic [31:0] wr_start_cyc, rd_start_cyc;
    logic [31:0] gap_cnt;
    logic [9:0]  px, py;        // 测试 4 的像素坐标
    logic [31:0] frame_start_cyc;
    logic        frame_started;

    // 在途读的时间戳（按发出顺序，深度 16）
    logic [31:0] ts_mem [0:TS_DEPTH-1];
    logic [3:0]  ts_wp, ts_rp;
    logic [4:0]  outstanding;

    // 启动 / 中止脉冲（CTRL 只写；同一次写里中止优先）
    logic start_pulse, abort_pulse;
    assign start_pulse = csr_write && (csr_addr[9:5] == 5'd0)
                      && (csr_addr[4:0] == R_CTRL) && csr_wdata[0] && !csr_wdata[1];
    assign abort_pulse = csr_write && (csr_addr[9:5] == 5'd0)
                      && (csr_addr[4:0] == R_CTRL) && csr_wdata[1];

    // ------------------------------------------------------------------ 帧写出与适配
    logic         pipe_rst;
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

    logic         ad_c_valid, ad_c_ready;
    logic [24:0]  ad_c_addr;
    logic [511:0] ad_c_wdata;
    logic [63:0]  ad_c_be;
    logic         ad_err_len;

    assign pipe_rst = rst_sru || (state == S_ABORT) || (start_pulse && !busy_r);

    assign fw_s_valid = (state == S_T4_PIX);
    assign fw_s_rgb   = pixel_rgb(px, py, w_seed);
    assign fw_s_last  = (px == 10'd799) && (py == 10'd599);

    sru_frame_writer #(.W(FRAME_W), .H(FRAME_H)) u_frame_writer (
        .clk          (clk_sru),
        .rst          (pipe_rst),
        .cfg_base     (w_addr),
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
        .rst          (pipe_rst),
        .wr_cmd_valid (fw_cmd_valid),
        .wr_cmd_ready (fw_cmd_ready),
        .wr_cmd_addr  (fw_cmd_addr),
        .wr_cmd_len   (fw_cmd_len),
        .wr_dat_valid (fw_dat_valid),
        .wr_dat_ready (fw_dat_ready),
        .wr_dat_data  (fw_dat_data),
        .wr_dat_last  (fw_dat_last),
        .c_valid      (ad_c_valid),
        .c_ready      (ad_c_ready),
        .c_write      (),
        .c_addr       (ad_c_addr),
        .c_wdata      (ad_c_wdata),
        .c_be         (ad_c_be),
        .err_len      (ad_err_len)
    );

    // ------------------------------------------------------------------ 端口选择
    // 一次只有一个测试在跑：测试 4 固定用 A 路（帧写出 + 适配），其余按 w_port。
    logic        fw_on;
    logic        ic_valid, ic_ready, ic_write;
    logic [24:0] ic_addr;
    logic [511:0] ic_wdata;
    logic [63:0] ic_be;

    assign fw_on = (state == S_T4_PIX) || (state == S_T4_WAIT);

    assign ic_valid = fw_on ? ad_c_valid : tc_valid;
    assign ic_write = fw_on ? 1'b1      : tc_write;
    assign ic_addr  = fw_on ? ad_c_addr : tc_addr;
    assign ic_wdata = fw_on ? ad_c_wdata : tc_wdata;
    assign ic_be    = fw_on ? ad_c_be    : tc_be;
    assign ic_ready = w_port ? b_c_ready : a_c_ready;

    assign ad_c_ready = ic_ready;

    assign a_c_valid = (w_port == 1'b0) ? ic_valid : 1'b0;
    assign a_c_write = ic_write;
    assign a_c_addr  = ic_addr;
    assign a_c_wdata = ic_wdata;
    assign a_c_be    = ic_be;

    assign b_c_valid = (w_port == 1'b1) ? ic_valid : 1'b0;
    assign b_c_write = ic_write;
    assign b_c_addr  = ic_addr;
    assign b_c_wdata = ic_wdata;
    assign b_c_be    = ic_be;

    logic        ir_valid;
    logic [511:0] ir_data;
    logic        rd_ready;

    assign ir_valid = w_port ? b_r_valid : a_r_valid;
    assign ir_data  = w_port ? b_r_data  : a_r_data;
    assign rd_ready = (state != S_IDLE) && !fw_on;

    assign a_r_ready = (w_port == 1'b0) ? rd_ready : 1'b0;
    assign b_r_ready = (w_port == 1'b1) ? rd_ready : 1'b0;

    // ------------------------------------------------------------------ CSR 译码
    logic [31:0] rd_mux;

    always_comb begin
        rd_mux = 32'd0;
        if (csr_addr[9:5] == 5'd0) begin
            // 0x00–0x1F：控制与状态
            case (csr_addr[4:0])
                R_ID:        rd_mux = {16'h0001, 16'h5401};
                R_STATUS:    rd_mux = {27'd0, err_len_r, aborted_r, err_view, done_r && !ck_pending, busy_r || ck_pending};
                R_TEST:      rd_mux = {27'd0, reg_test};
                R_ADDR:      rd_mux = {7'd0, reg_addr};
                R_COUNT:     rd_mux = reg_count;
                R_SEED:      rd_mux = reg_seed;
                R_GAP:       rd_mux = reg_gap;
                R_ERR_WORDS: rd_mux = err_words_r;
                R_ERR_ADDR:  rd_mux = {7'd0, err_addr_r};
                R_ERR_INFO:  rd_mux = err_info_r;
                R_WR_CYCLES: rd_mux = wr_cycles_r;
                R_RD_CYCLES: rd_mux = rd_cycles_r;
                R_WR_WORDS:  rd_mux = wr_words;
                R_RD_WORDS:  rd_mux = rd_words;
                R_LAT_MIN:   rd_mux = lat_min_r;
                R_LAT_MAX:   rd_mux = lat_max_r;
                R_LAT_SUMLO: rd_mux = lat_sum_r[31:0];
                R_LAT_SUMHI: rd_mux = lat_sum_r[63:32];
                R_CLK_HZ:    rd_mux = CLK_HZ;
                default:     rd_mux = 32'd0;
            endcase
        end else if (csr_addr[9:5] == 5'd1) begin
            // 0x20–0x3F：ERR_EXP / ERR_GOT，各 16 个 32 位字
            rd_mux = (csr_addr[4] == 1'b0)
                   ? err_exp_r[{csr_addr[3:0], 5'd0} +: 32]
                   : err_got_r[{csr_addr[3:0], 5'd0} +: 32];
        end else if (csr_addr[9:7] == 3'd0) begin
            // 0x40–0x7F：LAT_HIST[0..63]
            rd_mux = lat_hist[csr_addr[5:0]];
        end
    end

    always_ff @(posedge clk_sru) begin
        if (rst_sru) begin
            csr_rdata <= 32'd0;
        end else if (csr_read) begin
            csr_rdata <= rd_mux;
        end
    end

    always_ff @(posedge clk_sru) begin
        if (rst_sru) begin
            reg_test  <= 5'd0;
            reg_addr  <= 25'd0;
            reg_count <= 32'd0;
            reg_seed  <= 32'd0;
            reg_gap   <= 32'd0;
        end else if (csr_write) begin
            if (csr_addr[9:5] == 5'd0) begin
                case (csr_addr[4:0])
                    R_TEST:  reg_test  <= csr_wdata[4:0];
                    R_ADDR:  reg_addr  <= csr_wdata[24:0];
                    R_COUNT: reg_count <= csr_wdata;
                    R_SEED:  reg_seed  <= csr_wdata;
                    R_GAP:   reg_gap   <= csr_wdata;
                    default: ;
                endcase
            end
        end
    end

    assign core_id = 16'h5401;
    assign led     = {3'b000, err_view, busy_r};

    // ------------------------------------------------------------------ 数据比较
    // 测试 1 的第 rr 个字、测试 2 的当前字的期望值（组合，所有状态都在算，只在不匹配时用）。
    logic [511:0] t1_pat, t2_pat, t2_exp;
    // 读回比对分三级（2026-11-24 外壳第二次编译：「地址加法 → 16 路 xorshift → 掩码合并 → 比较 → 记录」
    // 一拍做完，是 clk_sru 域最差的路径，−0.49 ns）：
    //   第 1 级  记下这个数据的字地址、读到的值、是哪个测试、掩码序号；
    //   第 2 级  由地址算期望值；
    //   第 3 级  比较、计数、记第一个错误。
    // 三级里还有数据时 STATUS 仍报忙、不报完成，主机看到完成时错误计数已经落定。
    logic         ck1_v, ck2_v;
    logic         ck1_t2;
    logic [24:0]  ck1_addr, ck2_addr;
    logic [3:0]   ck1_mi, ck2_mi;
    logic [511:0] ck1_got, ck2_got, ck2_exp;
    logic [511:0] ck1_pat;

    assign ck1_pat    = word_pattern(ck1_addr, w_seed);
    assign ck_pending = ck1_v || ck2_v;
    assign err_view   = err_r || (err_words_r != 32'd0);

    assign t1_pat = word_pattern(w_addr + 25'(rr), w_seed);
    assign t2_pat = word_pattern(w_addr + 25'(t2_i), w_seed);
    assign t2_exp = merge_be(t2_pat, ~t2_pat, mask_of(t2_mi));


    // ------------------------------------------------------------------ 主状态机
    logic issue, recv, issue_read;

    assign issue      = ic_valid && ic_ready;
    assign issue_read = issue && !ic_write;
    assign recv       = ir_valid && rd_ready;

    // 发下一条读之前，在途读还有多少空位：这一拍返回的数据算空位。
    logic [4:0] out_adj;
    assign out_adj = outstanding - ((recv && (outstanding != 5'd0)) ? 5'd1 : 5'd0);

    always_ff @(posedge clk_sru) begin
        if (rst_sru) begin
            state           <= S_IDLE;
            cyc             <= 32'd0;
            busy_r          <= 1'b0;
            done_r          <= 1'b0;
            err_r           <= 1'b0;
            aborted_r       <= 1'b0;
            err_len_r       <= 1'b0;
            err_words_r     <= 32'd0;
            err_addr_r      <= 25'd0;
            err_info_r      <= 32'd0;
            err_exp_r       <= '0;
            err_got_r       <= '0;
            wr_cycles_r     <= 32'd0;
            rd_cycles_r     <= 32'd0;
            wr_words        <= 32'd0;
            rd_words        <= 32'd0;
            lat_min_r       <= 32'hFFFF_FFFF;
            lat_max_r       <= 32'd0;
            lat_sum_r       <= 64'd0;
            for (int i = 0; i < 64; i++) lat_hist[i] <= 32'd0;
            w_port          <= 1'b0;
            w_addr          <= 25'd0;
            w_count         <= 32'd0;
            w_seed          <= 32'd0;
            w_gap           <= 32'd0;
            tc_valid        <= 1'b0;
            tc_write        <= 1'b0;
            tc_addr         <= 25'd0;
            tc_wdata        <= '0;
            tc_be           <= 64'd0;
            wi              <= 32'd0;
            ri              <= 32'd0;
            rr              <= 32'd0;
            t2_i            <= 32'd0;
            t2_mi           <= 4'd0;
            wr_started      <= 1'b0;
            rd_started      <= 1'b0;
            wr_start_cyc    <= 32'd0;
            rd_start_cyc    <= 32'd0;
            gap_cnt         <= 32'd0;
            px              <= 10'd0;
            py              <= 10'd0;
            frame_started   <= 1'b0;
            frame_start_cyc <= 32'd0;
            ts_wp           <= 4'd0;
            ts_rp           <= 4'd0;
            outstanding     <= 5'd0;
            lp1_v           <= 1'b0;
            ck1_v           <= 1'b0;
            ck2_v           <= 1'b0;
            lp2_v           <= 1'b0;
            lp1_lat         <= 32'd0;
            lp2_idx         <= 6'd0;
        end else begin
            cyc <= cyc + 32'd1;

            // 在途读的记账（发出压入时间戳，返回弹出；同一拍一进一出时总数不变）。
            if (issue_read) begin
                ts_mem[ts_wp] <= cyc;
                ts_wp         <= ts_wp + 4'd1;
            end
            if (recv) begin
                ts_rp <= ts_rp + 4'd1;
            end
            if (issue_read && !recv) begin
                outstanding <= outstanding + 5'd1;
            end else if (!issue_read && recv) begin
                outstanding <= outstanding - 5'd1;
            end

            // 写 / 读阶段的拍数：第一条命令握手时记起点，最后一条时记差值。
            if (issue && ic_write && !wr_started) begin
                wr_started   <= 1'b1;
                wr_start_cyc <= cyc;
            end
            if (issue && !ic_write && !rd_started) begin
                rd_started   <= 1'b1;
                rd_start_cyc <= cyc;
            end

            if (issue && ic_write) begin
                wr_words <= wr_words + 32'd1;
            end
            if (recv && (state != S_ABORT)) begin
                rd_words <= rd_words + 32'd1;
            end

            // 错误记录（只在测试 1 的读阶段、测试 2 的等待阶段）。
            ck1_v <= recv && ((state == S_T1_READ) || (state == S_T2_WAIT));
            if (recv) begin
                ck1_t2   <= (state == S_T2_WAIT);
                ck1_addr <= w_addr + ((state == S_T2_WAIT) ? 25'(t2_i) : 25'(rr));
                ck1_mi   <= t2_mi;
                ck1_got  <= ir_data;
            end
            ck2_v <= ck1_v;
            if (ck1_v) begin
                ck2_addr <= ck1_addr;
                ck2_mi   <= ck1_t2 ? ck1_mi : 4'd0;
                ck2_got  <= ck1_got;
                ck2_exp  <= ck1_t2 ? merge_be(ck1_pat, ~ck1_pat, mask_of(ck1_mi)) : ck1_pat;
            end
            if (ck2_v && (ck2_got !== ck2_exp)) begin
                err_words_r <= err_words_r + 32'd1;
                if (err_words_r == 32'd0) begin
                    err_addr_r <= ck2_addr;
                    err_info_r <= {28'd0, ck2_mi};
                    err_exp_r  <= ck2_exp;
                    err_got_r  <= ck2_got;
                end
            end

            // 测试 3 的延迟统计（只在这个状态收数据）。
            // 分两级：第 1 级算延迟（时间戳存储器读出后做减法），第 2 级更新最小 / 最大 / 和并选直方图项，再下一拍加 1。
            // 2026-11-24 外壳第一次编译里「读时间戳 → 减 → 选项 → 加」一拍做完，是 clk_sru 域最差的路径（−1.3 ns）。
            // 统计比最后一个数据晚两拍落定；主机读寄存器远慢于此。
            lp1_v   <= recv && (state == S_T3_ISSUE);
            lp1_lat <= cyc - ts_mem[ts_rp];
            lp2_v   <= lp1_v;
            lp2_idx <= (lp1_lat >= 32'd63) ? 6'd63 : lp1_lat[5:0];
            if (lp1_v) begin
                if (lp1_lat < lat_min_r) lat_min_r <= lp1_lat;
                if (lp1_lat > lat_max_r) lat_max_r <= lp1_lat;
                lat_sum_r <= lat_sum_r + {32'd0, lp1_lat};
            end
            if (lp2_v) begin
                lat_hist[lp2_idx] <= lat_hist[lp2_idx] + 32'd1;
            end

            // 帧测试的 err_len 粘滞到 STATUS[4]（只在帧测试期间采样，启动那一拍不采）。
            if ((state == S_T4_PIX) && ad_err_len) begin
                err_len_r <= 1'b1;
            end

            // 测试 3 的 GAP 计数：数据回来后先装 GAP，再每拍减 1。
            if (gap_cnt != 32'd0) begin
                gap_cnt <= gap_cnt - 32'd1;
            end

            // ---------------------------------------------------------- 状态
            case (state)
                S_IDLE: begin
                    if (start_pulse && !busy_r) begin
                        w_port        <= (reg_test[2:0] == 3'd4) ? 1'b0 : reg_test[4];
                        w_addr        <= reg_addr;
                        w_count       <= reg_count;
                        w_seed        <= reg_seed;
                        w_gap         <= reg_gap;
                        busy_r        <= 1'b1;
                        done_r        <= 1'b0;
                        err_r         <= 1'b0;
                        aborted_r     <= 1'b0;
                        err_len_r     <= 1'b0;
                        err_words_r   <= 32'd0;
                        err_addr_r    <= 25'd0;
                        err_info_r    <= 32'd0;
                        err_exp_r     <= '0;
                        err_got_r     <= '0;
                        wr_cycles_r   <= 32'd0;
                        rd_cycles_r   <= 32'd0;
                        wr_words      <= 32'd0;
                        rd_words      <= 32'd0;
                        lat_min_r     <= 32'hFFFF_FFFF;
                        lat_max_r     <= 32'd0;
                        lat_sum_r     <= 64'd0;
                        for (int i = 0; i < 64; i++) lat_hist[i] <= 32'd0;
                        tc_valid      <= 1'b0;
                        wi            <= 32'd0;
                        ri            <= 32'd0;
                        rr            <= 32'd0;
                        t2_i          <= 32'd0;
                        t2_mi         <= 4'd0;
                        wr_started    <= 1'b0;
                        rd_started    <= 1'b0;
                        gap_cnt       <= 32'd0;
                        px            <= 10'd0;
                        py            <= 10'd0;
                        frame_started <= 1'b0;
                        ts_wp         <= 4'd0;
                        ts_rp         <= 4'd0;
                        outstanding   <= 5'd0;
                        case (reg_test[2:0])
                            3'd1:    state <= S_T1_WRITE;
                            3'd2:    state <= S_T2_WR1;
                            3'd3:    state <= S_T3_ISSUE;
                            3'd4:    state <= S_T4_PIX;
                            default: begin
                                state  <= S_IDLE;
                                busy_r <= 1'b0;
                                done_r <= 1'b1;
                            end
                        endcase
                    end
                end

                // ------------------------------------------------ 测试 1：写
                S_T1_WRITE: begin
                    if (wi == w_count) begin
                        tc_valid <= 1'b0;
                        state    <= S_T1_READ;
                    end else if (!tc_valid) begin
                        tc_valid <= 1'b1;
                        tc_write <= 1'b1;
                        tc_addr  <= w_addr + 25'(wi);
                        tc_wdata <= word_pattern(w_addr + 25'(wi), w_seed);
                        tc_be    <= {64{1'b1}};
                    end else if (issue) begin
                        wi <= wi + 32'd1;
                        if (wi == w_count - 32'd1) begin
                            tc_valid <= 1'b0;
                            state    <= S_T1_READ;
                            if (!wr_started) wr_cycles_r <= 32'd0;
                            else              wr_cycles_r <= cyc - wr_start_cyc;
                        end else begin
                            tc_addr  <= tc_addr + 25'd1;
                            tc_wdata <= word_pattern(tc_addr + 25'd1, w_seed);
                        end
                    end
                end

                // ------------------------------------------------ 测试 1：读回
                S_T1_READ: begin
                    if ((rr == w_count) && (ri == w_count)) begin
                        busy_r   <= 1'b0;
                        done_r   <= 1'b1;
                        err_r    <= (err_words_r != 32'd0);
                        state    <= S_IDLE;
                    end else if (tc_valid) begin
                        if (issue) begin
                            ri <= ri + 32'd1;
                            if (ri == w_count - 32'd1) begin
                                tc_valid <= 1'b0;
                            end else if (out_adj < 5'd15) begin
                                tc_addr <= tc_addr + 25'd1;
                            end else begin
                                tc_valid <= 1'b0;   // 在途满 16，等返回再发
                            end
                        end
                    end else if ((out_adj < 5'd16) && (ri < w_count)) begin
                        tc_valid <= 1'b1;
                        tc_write <= 1'b0;
                        tc_addr  <= w_addr + 25'(ri);
                        tc_wdata <= '0;
                        tc_be    <= 64'd0;
                    end
                    if (recv && (rr == w_count - 32'd1) && (w_count != 32'd0)) begin
                        rd_cycles_r <= cyc - rd_start_cyc;
                    end
                    if (recv) begin
                        rr <= rr + 32'd1;
                    end
                end

                // ------------------------------------------------ 测试 2：三步
                S_T2_WR1: begin
                    if (t2_i == w_count) begin
                        busy_r <= 1'b0;
                        done_r <= 1'b1;
                        err_r  <= (err_words_r != 32'd0);
                        state  <= S_IDLE;
                    end else if (!tc_valid) begin
                        tc_valid <= 1'b1;
                        tc_write <= 1'b1;
                        tc_addr  <= w_addr + 25'(t2_i);
                        tc_wdata <= word_pattern(w_addr + 25'(t2_i), w_seed);
                        tc_be    <= {64{1'b1}};
                    end else if (issue) begin
                        tc_valid <= 1'b0;
                        state    <= S_T2_WR2;
                    end
                end

                S_T2_WR2: begin
                    if (!tc_valid) begin
                        tc_valid <= 1'b1;
                        tc_write <= 1'b1;
                        tc_addr  <= w_addr + 25'(t2_i);
                        tc_wdata <= ~word_pattern(w_addr + 25'(t2_i), w_seed);
                        tc_be    <= mask_of(t2_mi);
                    end else if (issue) begin
                        tc_valid <= 1'b0;
                        state    <= S_T2_RD;
                        if (t2_i == w_count - 32'd1) begin
                            if (!wr_started) wr_cycles_r <= 32'd0;
                            else              wr_cycles_r <= cyc - wr_start_cyc;
                        end
                    end
                end

                S_T2_RD: begin
                    if (!tc_valid) begin
                        tc_valid <= 1'b1;
                        tc_write <= 1'b0;
                        tc_addr  <= w_addr + 25'(t2_i);
                        tc_wdata <= '0;
                        tc_be    <= 64'd0;
                    end else if (issue) begin
                        tc_valid <= 1'b0;
                        state    <= S_T2_WAIT;
                    end
                end

                S_T2_WAIT: begin
                    if (recv) begin
                        rr <= rr + 32'd1;   // 只用于统一记账，本测试不用 rr 比对
                        t2_i  <= t2_i + 32'd1;
                        t2_mi <= (t2_mi == 4'd11) ? 4'd0 : t2_mi + 4'd1;
                        if (t2_i == w_count - 32'd1) begin
                            rd_cycles_r <= cyc - rd_start_cyc;
                            done_r      <= 1'b1;
                            busy_r      <= 1'b0;
                            err_r       <= (err_words_r != 32'd0);
                            state       <= S_IDLE;
                        end else begin
                            state <= S_T2_WR1;
                        end
                    end
                end

                // ------------------------------------------------ 测试 3：读延迟
                S_T3_ISSUE: begin
                    if (w_count == 32'd0) begin
                        busy_r <= 1'b0;
                        done_r <= 1'b1;
                        state  <= S_IDLE;
                    end else if (rr == w_count) begin
                        busy_r <= 1'b0;
                        done_r <= 1'b1;
                        err_r  <= 1'b0;
                        state  <= S_IDLE;
                    end else if (tc_valid) begin
                        if (issue) begin
                            ri <= ri + 32'd1;
                            if (ri == w_count - 32'd1) begin
                                tc_valid <= 1'b0;
                            end else if ((w_gap == 32'd0) && (out_adj < 5'd15)) begin
                                tc_addr <= tc_addr + 25'd1;
                            end else begin
                                // GAP > 0 时一条一条发；在途满 16 时等返回再发。
                                tc_valid <= 1'b0;
                            end
                        end
                    end else if (ri < w_count) begin
                        if ((w_gap == 32'd0) && (out_adj < 5'd16)) begin
                            tc_valid <= 1'b1;
                            tc_write <= 1'b0;
                            tc_addr  <= w_addr + 25'(ri);
                            tc_wdata <= '0;
                            tc_be    <= 64'd0;
                        end else if ((w_gap != 32'd0) && (outstanding == 5'd0)
                                     && (gap_cnt == 32'd0)) begin
                            tc_valid <= 1'b1;
                            tc_write <= 1'b0;
                            tc_addr  <= w_addr + 25'(ri);
                            tc_wdata <= '0;
                            tc_be    <= 64'd0;
                        end
                    end
                    if (recv) begin
                        rr <= rr + 32'd1;
                        // 数据回来后空 GAP 拍再发下一条（w_gap = 0 时不走这条路）。
                        gap_cnt <= (w_gap == 32'd0) ? 32'd0 : (w_gap - 32'd1);
                        if (rr == w_count - 32'd1) begin
                            rd_cycles_r <= cyc - rd_start_cyc;
                        end
                    end
                end

                // ------------------------------------------------ 测试 4：帧
                S_T4_PIX: begin
                    // s_valid 恒 1；s_ready 由帧写出单元给。像素坐标只在握手时前进。
                    if (fw_s_valid && fw_s_ready) begin
                        if (!frame_started) begin
                            frame_started   <= 1'b1;
                            frame_start_cyc <= cyc;
                        end
                        if ((px == 10'd799) && (py == 10'd599)) begin
                            state <= S_T4_WAIT;
                        end else if (px == 10'd799) begin
                            px <= 10'd0;
                            py <= py + 10'd1;
                        end else begin
                            px <= px + 10'd1;
                        end
                    end
                end

                S_T4_WAIT: begin
                    if (wr_words >= 32'(FRAME_WORDS)) begin
                        wr_cycles_r <= cyc - frame_start_cyc;
                        err_len_r   <= ad_err_len;
                        err_r       <= ad_err_len || fw_err_count;
                        busy_r      <= 1'b0;
                        done_r      <= 1'b1;
                        state       <= S_IDLE;
                    end
                end

                // ------------------------------------------------ 中止：排空在途读
                S_ABORT: begin
                    if (outstanding == 5'd0) begin
                        busy_r <= 1'b0;
                        state  <= S_IDLE;
                    end
                end

                default: state <= S_IDLE;
            endcase

            // 中止优先于上面的状态转换：停止发新命令，已发出的照常完成。
            if (abort_pulse && busy_r) begin
                tc_valid  <= 1'b0;
                aborted_r <= 1'b1;
                state     <= S_ABORT;
            end
        end
    end

endmodule
`default_nettype wire
