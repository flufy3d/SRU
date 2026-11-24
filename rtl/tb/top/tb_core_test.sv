`default_nettype none
// `sru_core_test`（测试核心）的测试平台。
//
// 两路 DDR 各一个存储模型：512 位字、按字节掩码写、`c_ready` 随机（+bp）、
// 读数据 5–40 拍随机延迟、按序、遵守 `r_ready`；没写过的字读出来是由地址算出的
// 固定图案（不是 X）。故障注入（plusarg）：`+fault_be=1` 时掩码不全也按全掩码写；
// `+fault_bit=<字地址>` 时这个字读出来翻最低位。
//
// 寄存器口由向量 `op` 驱动，记录 16 字节：op(3) / addr(10, 字地址) /
// wdata(32) / exp(32) / mask(32)。op：
//   0 写      ：csr_write 一拍，addr / wdata
//   1 读      ：csr_read 一拍，下一拍取 csr_rdata；mask 非 0 时要求
//               `(data & mask) == (exp & mask)`，不等就 $fatal
//   2 等待完成：轮询 STATUS[0] 直到 0，wdata 是超时拍数
//   3 延时    ：空等 wdata 拍
//   4 查延迟  ：用读过的影子寄存器检查 LAT_MIN ≥ 5、LAT_MAX ≥ LAT_MIN、
//               直方图 64 项之和 == wdata、和落在 [min*count, max*count]、
//               低于 min 的直方图项为 0、min < 63 时第 min 项非 0；exp 非 0 时
//               还要求 LAT_MAX ≤ exp
//   5 查字数  ：WR_WORDS == exp、RD_WORDS == wdata
//   6 查拍数  ：WR_CYCLES ≥ exp、RD_CYCLES ≥ wdata
// 测试 4 的等待完成后，把 A 路存储模型里 `cfg_addr` 起的 30000 个字送进 `frame`
// 输出流（每个帧测试一份），由 tools/rtl_sim 与 `framebuf.pack_frame(pattern.frame)`
// 逐位比较。
//
// 时钟、复位、周期计数、看门狗与 tb_frame_writer 相同（10 ns、复位 8 拍、
// negedge 释放），超时默认 2000 万拍。
`include "op_vec.svh"
`include "frame_vec.svh"

// --------------------------------------------------------------------------- op 源
module tb_op_src #(
    parameter int RB = 20
) (
    input  wire logic         clk,
    input  wire logic         rst,
    output logic              valid,
    input  wire logic         ready,
    output logic [RB*8-1:0]   data,
    output logic              done
);
    localparam int MAX = 4096;

    logic [RB*8-1:0] mem [0:MAX-1];
    logic [RB*8-1:0] rd_rec;
    int              n;
    int              p;
    int              fd;
    int              nread;
    string           path;

    initial begin
        path = "";
        void'($value$plusargs("op=%s", path));
        if (path == "") begin
            $display("TB_OP_NOARG");
            $fatal(1);
        end
        fd = $fopen(path, "rb");
        if (fd == 0) begin
            $display("TB_OP_OPEN path=%s", path);
            $fatal(1);
        end
        n = 0;
        for (int i = 0; i < MAX; i++) begin
            nread = $fread(rd_rec, fd);
            if (nread == 0) break;
            if (nread != RB) begin
                $display("TB_OP_SHORT bytes=%0d record_bytes=%0d", nread, RB);
                $fatal(1);
            end
            mem[i] = rd_rec;
            n = n + 1;
        end
        $fclose(fd);
        if (n == 0) begin
            $display("TB_OP_EMPTY");
            $fatal(1);
        end
        if (n == MAX) begin
            $display("TB_OP_TOO_MANY");
            $fatal(1);
        end
    end

    assign valid = (p < n);
    assign data  = mem[p];
    assign done  = (p >= n);

    always_ff @(posedge clk) begin
        if (rst) begin
            p <= 0;
        end else if (valid && ready) begin
            p <= p + 1;
        end
    end
endmodule

// --------------------------------------------------------------------------- DDR 存储模型
module tb_ddr_model #(
    parameter int             SALT = 0
) (
    input  wire logic         clk,
    input  wire logic         rst,
    input  wire logic [31:0]  cyc,
    input  wire logic         c_valid,
    output logic              c_ready,
    input  wire logic         c_write,
    input  wire logic [24:0]  c_addr,
    input  wire logic [511:0] c_wdata,
    input  wire logic [63:0]  c_be,
    output logic              r_valid,
    input  wire logic         r_ready,
    output logic [511:0]      r_data,
    input  wire logic [24:0]  peek_addr,
    output logic [511:0]      peek_data,
    input  wire logic         fault_be,
    input  wire logic         fault_bit_en,
    input  wire logic [24:0]  fault_bit_addr
);
    localparam int QDEPTH = 64;

    // 稀疏存储：没写过的字读出来是由地址算出的图案。
    logic [511:0] mem [logic [24:0]];

    logic [511:0] q_data [0:QDEPTH-1];
    logic [24:0]  q_addr [0:QDEPTH-1];
    logic [31:0]  q_due  [0:QDEPTH-1];
    logic [6:0]   q_wp, q_rp;
    logic [6:0]   q_cnt;

    int           bp;
    int           seed_arg;
    logic [31:0]  seed_val;
    logic [31:0]  rng;

    function automatic logic [31:0] xs(input logic [31:0] x);
        x = x ^ (x << 13);
        x = x ^ (x >> 17);
        x = x ^ (x << 5);
        return x;
    endfunction

    function automatic logic [511:0] pat512(input logic [24:0] addr);
        logic [63:0] x;
        logic [511:0] w;
        for (int lane = 0; lane < 8; lane++) begin
            x = 64'(addr) * 64'h9E37_79B9_7F4A_7C15
                + 64'(lane + 1) * 64'hD1B5_4A32_D192_ED03;
            x = x ^ (x >> 31);
            w[64 * lane +: 64] = x;
        end
        return w;
    endfunction

    function automatic logic [511:0] mem_word(input logic [24:0] addr);
        return mem.exists(addr) ? mem[addr] : pat512(addr);
    endfunction

    initial begin
        bp       = 50;
        seed_arg = 1;
        void'($value$plusargs("bp=%d", bp));
        void'($value$plusargs("seed=%d", seed_arg));
        seed_val = 32'(seed_arg) * 32'd2654435761 + 32'(SALT) * 32'd40503 + 32'd12345;
        if (seed_val == 32'd0) seed_val = 32'd1;
    end

    assign peek_data = mem_word(peek_addr);

    assign c_ready = ((rng % 32'd100) >= 32'(bp)) && (q_cnt < QDEPTH - 2);

    // 队头到期就给出数据；r_valid 是组合的，和 r_ready 一起握手。
    assign r_valid = (q_cnt != 7'd0) && (q_due[q_rp] <= cyc);
    logic do_pop;
    assign do_pop = r_valid && r_ready;

    always_ff @(posedge clk) begin
        logic [511:0] old_w;
        logic [511:0] new_w;
        logic         do_push;

        if (rst) begin
            q_wp  <= 7'd0;
            q_rp  <= 7'd0;
            q_cnt <= 7'd0;
            rng   <= seed_val;
        end else begin
            rng <= xs(rng);
            do_push = c_valid && c_ready && !c_write;

            // 写命令：按字节掩码合并；fault_be 模拟板卡不支持写掩码（全按全掩码写）。
            if (c_valid && c_ready && c_write) begin
                old_w = mem_word(c_addr);
                new_w = old_w;
                for (int b = 0; b < 64; b++) begin
                    if (c_be[b] || fault_be) begin
                        new_w[8 * b +: 8] = c_wdata[8 * b +: 8];
                    end
                end
                mem[c_addr] = new_w;
            end

            // 读命令：进队列，随机 5–40 拍后按序返回。
            if (do_push) begin
                q_data[q_wp] <= mem_word(c_addr);
                q_addr[q_wp] <= c_addr;
                q_due[q_wp]  <= cyc + 32'd5 + (rng % 32'd36);
                q_wp         <= (q_wp == QDEPTH - 1) ? 7'd0 : q_wp + 7'd1;
            end
            if (do_pop) begin
                q_rp <= (q_rp == QDEPTH - 1) ? 7'd0 : q_rp + 7'd1;
            end
            if (do_push && !do_pop) begin
                q_cnt <= q_cnt + 7'd1;
            end else if (!do_push && do_pop) begin
                q_cnt <= q_cnt - 7'd1;
            end
        end
    end

    // 读数据：按序；fault_bit 的字翻最低位。
    logic [511:0] cur_data;
    always_comb begin
        cur_data = q_data[q_rp];
        if (fault_bit_en && (q_addr[q_rp] == fault_bit_addr)) begin
            cur_data = cur_data ^ 512'd1;
        end
    end
    assign r_data = cur_data;

endmodule

// --------------------------------------------------------------------------- 顶层
module tb_core_test ();

    localparam int  MEM_WORDS   = 1 << 17;
    localparam int  FRAME_WORDS = 30000;
    localparam int  HALF_NS     = 5;
    localparam int  RST_CYCLES  = 8;

    localparam logic [2:0] OP_WRITE     = 3'd0;
    localparam logic [2:0] OP_READ      = 3'd1;
    localparam logic [2:0] OP_WAIT      = 3'd2;
    localparam logic [2:0] OP_DELAY     = 3'd3;
    localparam logic [2:0] OP_CHK_LAT   = 3'd4;
    localparam logic [2:0] OP_CHK_WORDS = 3'd5;
    localparam logic [2:0] OP_CHK_CYC   = 3'd6;

    localparam logic [3:0] ST_FETCH   = 4'd0;
    localparam logic [3:0] ST_EXEC    = 4'd1;
    localparam logic [3:0] ST_WRITE   = 4'd2;
    localparam logic [3:0] ST_READ    = 4'd3;
    localparam logic [3:0] ST_READ2   = 4'd4;
    localparam logic [3:0] ST_WAIT    = 4'd5;
    localparam logic [3:0] ST_WAIT_RD = 4'd6;
    localparam logic [3:0] ST_WAIT_CP = 4'd7;
    localparam logic [3:0] ST_DELAY   = 4'd8;
    localparam logic [3:0] ST_DUMP    = 4'd9;

    // ---- 时钟、复位、周期计数、看门狗 ----
    logic            clk;
    logic            rst;
    longint unsigned cycle;
    longint unsigned timeout;

    initial begin
        clk = 1'b0;
        forever #(HALF_NS) clk = ~clk;
    end

    initial begin
        rst = 1'b1;
        repeat (RST_CYCLES) @(negedge clk);
        rst = 1'b0;
    end

    initial begin
        timeout = 64'd20_000_000;
        void'($value$plusargs("timeout=%d", timeout));
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            cycle <= 64'd0;
        end else begin
            cycle <= cycle + 64'd1;
            if (cycle >= timeout) begin
                $display("TB_TIMEOUT cycle=%0d ops=%0d", cycle, ops_done);
                $fatal(1);
            end
        end
    end

    // ---- 故障注入 ----
    logic        fault_be;
    logic        fault_bit_en;
    logic [24:0] fault_bit_addr;

    initial begin
        int fb, fa;
        fault_be       = 1'b0;
        fault_bit_en   = 1'b0;
        fault_bit_addr = 25'd0;
        if ($value$plusargs("fault_be=%d", fb)) fault_be = (fb != 0);
        if ($value$plusargs("fault_bit=%d", fa)) begin
            fault_bit_en   = 1'b1;
            fault_bit_addr = 25'(fa);
        end
    end

    // ---- 被测核心 ----
    logic [9:0]  csr_addr;
    logic        csr_read, csr_write;
    logic [31:0] csr_wdata, csr_rdata;
    logic [15:0] core_id;
    logic [4:0]  core_led;

    logic        a_c_valid, a_c_ready, a_c_write;
    logic [24:0] a_c_addr;
    logic [511:0] a_c_wdata;
    logic [63:0] a_c_be;
    logic        a_r_valid, a_r_ready;
    logic [511:0] a_r_data;

    logic        b_c_valid, b_c_ready, b_c_write;
    logic [24:0] b_c_addr;
    logic [511:0] b_c_wdata;
    logic [63:0] b_c_be;
    logic        b_r_valid, b_r_ready;
    logic [511:0] b_r_data;

    sru_core_test u_core (
        .clk_sru   (clk),
        .rst_sru   (rst),
        .csr_addr  (csr_addr),
        .csr_read  (csr_read),
        .csr_write (csr_write),
        .csr_wdata (csr_wdata),
        .csr_rdata (csr_rdata),
        .core_id   (core_id),
        .led       (core_led),
        .a_c_valid (a_c_valid), .a_c_ready (a_c_ready), .a_c_write (a_c_write),
        .a_c_addr  (a_c_addr),  .a_c_wdata (a_c_wdata), .a_c_be    (a_c_be),
        .a_r_valid (a_r_valid), .a_r_ready (a_r_ready), .a_r_data  (a_r_data),
        .b_c_valid (b_c_valid), .b_c_ready (b_c_ready), .b_c_write (b_c_write),
        .b_c_addr  (b_c_addr),  .b_c_wdata (b_c_wdata), .b_c_be    (b_c_be),
        .b_r_valid (b_r_valid), .b_r_ready (b_r_ready), .b_r_data  (b_r_data)
    );

    // ---- 在途读不超过 16 条（测试 1 / 3 的契约） ----
    always_ff @(posedge clk) begin
        if (!rst && (u_core.outstanding > 5'd16)) begin
            $display("TB_INFLIGHT out=%0d", u_core.outstanding);
            $fatal(1);
        end
    end

    // ---- 两路 DDR 模型 ----
    logic [24:0]  peek_a_addr, peek_b_addr;
    logic [511:0] peek_a, peek_b;
    logic [31:0]  cyc32;

    assign cyc32 = 32'(cycle);

    tb_ddr_model #(.SALT(11)) u_ddr_a (
        .clk (clk), .rst (rst), .cyc (cyc32),
        .c_valid (a_c_valid), .c_ready (a_c_ready), .c_write (a_c_write),
        .c_addr (a_c_addr), .c_wdata (a_c_wdata), .c_be (a_c_be),
        .r_valid (a_r_valid), .r_ready (a_r_ready), .r_data (a_r_data),
        .peek_addr (peek_a_addr), .peek_data (peek_a),
        .fault_be (fault_be), .fault_bit_en (fault_bit_en),
        .fault_bit_addr (fault_bit_addr)
    );

    tb_ddr_model #(.SALT(12)) u_ddr_b (
        .clk (clk), .rst (rst), .cyc (cyc32),
        .c_valid (b_c_valid), .c_ready (b_c_ready), .c_write (b_c_write),
        .c_addr (b_c_addr), .c_wdata (b_c_wdata), .c_be (b_c_be),
        .r_valid (b_r_valid), .r_ready (b_r_ready), .r_data (b_r_data),
        .peek_addr (peek_b_addr), .peek_data (peek_b),
        .fault_be (fault_be), .fault_bit_en (fault_bit_en),
        .fault_bit_addr (fault_bit_addr)
    );

    // ---- 寄存器口的向量驱动 ----
    logic              op_valid, op_ready, op_done;
    logic [OP_RW-1:0]  op_data;

    tb_op_src #(.RB(OP_RB)) u_op_src (
        .clk (clk), .rst (rst),
        .valid (op_valid), .ready (op_ready), .data (op_data), .done (op_done)
    );

    logic [3:0]  st;
    logic [2:0]  r_op;
    logic [9:0]  r_addr;
    logic [31:0] r_wdata, r_exp, r_mask;

    logic [31:0] sh [0:127];        // 影子：每个读过的寄存器最后读到的值
    int          ops_done;
    int          wait_to;
    int          wait_init;
    int          delay_cnt;
    logic [2:0]  cfg_test;
    logic [24:0] cfg_addr;
    int          dump_pos;

    assign op_ready    = (st == ST_FETCH);
    assign csr_write   = (st == ST_WRITE);
    assign csr_read    = (st == ST_READ) || (st == ST_WAIT_RD);
    assign csr_addr    = ((st == ST_WAIT_RD) || (st == ST_WAIT_CP))
                       ? 10'd3 : r_addr;
    assign csr_wdata   = r_wdata;

    assign peek_a_addr = (st == ST_DUMP) ? cfg_addr + 25'(dump_pos) : 25'd0;
    assign peek_b_addr = 25'd0;

    // ---- 帧缓冲导出 ----
    logic             frame_valid, frame_ready;
    logic [511:0]     frame_data;

    assign frame_valid = (st == ST_DUMP);
    assign frame_data  = peek_a;

    vec_sink #(.RB(FRAME_RB), .ARG("frame"), .SALT(3)) u_frame_sink (
        .clk (clk), .rst (rst),
        .valid (frame_valid), .ready (frame_ready),
        .data (frame_data), .done (), .count ()
    );

    always_ff @(posedge clk) begin
        int   i;
        int   lim;
        int   hist_sum;
        logic [63:0] sum64;
        logic [63:0] wsum;
        logic [31:0] mn, mx;

        if (rst) begin
            st        <= ST_FETCH;
            r_op      <= 3'd0;
            r_addr    <= 10'd0;
            r_wdata   <= 32'd0;
            r_exp     <= 32'd0;
            r_mask    <= 32'd0;
            ops_done  <= 0;
            wait_to   <= 0;
            wait_init <= 0;
            delay_cnt <= 0;
            cfg_test  <= 3'd0;
            cfg_addr  <= 25'd0;
            dump_pos  <= 0;
            for (i = 0; i < 128; i++) sh[i] <= 32'd0;
        end else begin
            case (st)
                ST_FETCH: begin
                    if (op_valid) begin
                        r_op    <= op_data[OP_OP_LSB +: 3];
                        r_addr  <= op_data[OP_ADDR_LSB +: 10];
                        r_wdata <= op_data[OP_WDATA_LSB +: 32];
                        r_exp   <= op_data[OP_EXP_LSB +: 32];
                        r_mask  <= op_data[OP_MASK_LSB +: 32];
                        st      <= ST_EXEC;
                    end else if (op_done) begin
                        $display("TB_STAT ops=%0d cycles=%0d core_cyc=%0d", ops_done, cycle, u_core.cyc);
                        $display("TB_DONE ops=%0d cycles=%0d", ops_done, cycle);
                        $finish;
                    end
                end

                ST_EXEC: begin
                    ops_done <= ops_done + 1;
                    case (r_op)
                        OP_WRITE: st <= ST_WRITE;
                        OP_READ:  st <= ST_READ;
                        OP_DELAY: st <= ST_DELAY;
                        OP_WAIT: begin
                            wait_to   <= int'(r_wdata);
                            wait_init <= 4;
                            st        <= ST_WAIT;
                        end
                        OP_CHK_LAT: begin
                            hist_sum = 0;
                            for (i = 0; i < 64; i++) hist_sum = hist_sum + int'(sh[64 + i]);
                            if (hist_sum != int'(r_wdata)) begin
                                $display("TB_CHK_HIST sum=%0d expected=%0d", hist_sum, r_wdata);
                                $fatal(1);
                            end
                            mn = sh[15];
                            mx = sh[16];
                            if (mn < 32'd5) begin
                                $display("TB_CHK_LAT_MIN min=%0d", mn);
                                $fatal(1);
                            end
                            if (mx < mn) begin
                                $display("TB_CHK_LAT_MAX min=%0d max=%0d", mn, mx);
                                $fatal(1);
                            end
                            if ((r_exp != 32'd0) && (mx > r_exp)) begin
                                $display("TB_CHK_LAT_MAX max=%0d limit=%0d", mx, r_exp);
                                $fatal(1);
                            end
                            sum64 = {sh[18], sh[17]};
                            if (sum64 < 64'(mn) * 64'(r_wdata)) begin
                                $display("TB_CHK_SUM_LO sum=%0d min=%0d n=%0d", sum64, mn, r_wdata);
                                $fatal(1);
                            end
                            if (sum64 > 64'(mx) * 64'(r_wdata)) begin
                                $display("TB_CHK_SUM_HI sum=%0d max=%0d n=%0d", sum64, mx, r_wdata);
                                $fatal(1);
                            end
                            lim = (mn > 32'd63) ? 63 : int'(mn);
                            for (i = 0; i < lim; i++) begin
                                if (sh[64 + i] != 32'd0) begin
                                    $display("TB_CHK_HIST_LOW i=%0d n=%0d min=%0d", i, sh[64 + i], mn);
                                    $fatal(1);
                                end
                            end
                            if ((mn < 32'd63) && (sh[64 + mn] == 32'd0)) begin
                                $display("TB_CHK_HIST_MIN i=%0d n=0", mn);
                                $fatal(1);
                            end
                            // 直方图的加权和：hist[63] 是 ≥63 的合并项，为 0 时
                            // Σ i*hist[i] 必须正好等于延迟之和，否则分箱写错了。
                            wsum = 64'd0;
                            for (i = 0; i < 63; i++) begin
                                wsum = wsum + 64'(i) * 64'(sh[64 + i]);
                            end
                            wsum = wsum + 64'd63 * 64'(sh[127]);
                            if (sh[127] == 32'd0) begin
                                if (wsum != sum64) begin
                                    $display("TB_CHK_HIST_SUM wsum=%0d sum=%0d", wsum, sum64);
                                    $fatal(1);
                                end
                            end else begin
                                if ((wsum > sum64)
                                    || (sum64 > wsum + (64'(mx) - 64'd63) * 64'(sh[127]))) begin
                                    $display("TB_CHK_HIST_GE wsum=%0d sum=%0d max=%0d n63=%0d",
                                             wsum, sum64, mx, sh[127]);
                                    $fatal(1);
                                end
                            end
                            $display("TB_LAT min=%0d max=%0d sum=%0d n=%0d",
                                     mn, mx, sum64, r_wdata);
                            st <= ST_FETCH;
                        end
                        OP_CHK_WORDS: begin
                            $display("TB_WORDS wr=%0d rd=%0d", sh[13], sh[14]);
                            if ((sh[13] != r_exp) || (sh[14] != r_wdata)) begin
                                $display("TB_CHK_WORDS wr=%0d/%0d rd=%0d/%0d",
                                         sh[13], r_exp, sh[14], r_wdata);
                                $fatal(1);
                            end
                            st <= ST_FETCH;
                        end
                        OP_CHK_CYC: begin
                            $display("TB_CYC wr=%0d rd=%0d", sh[11], sh[12]);
                            if ((sh[11] < r_exp) || (sh[12] < r_wdata)) begin
                                $display("TB_CHK_CYC wr=%0d/%0d rd=%0d/%0d",
                                         sh[11], r_exp, sh[12], r_wdata);
                                $fatal(1);
                            end
                            st <= ST_FETCH;
                        end
                        default: begin
                            $display("TB_OP_BAD op=%0d", r_op);
                            $fatal(1);
                        end
                    endcase
                end

                ST_WRITE: begin
                    // 记下测试号与基址，测试 4 的帧缓冲导出用。
                    if (r_addr == 10'h008 / 4) cfg_test <= r_wdata[2:0];
                    if (r_addr == 10'h010 / 4) cfg_addr <= r_wdata[24:0];
                    st <= ST_FETCH;
                end

                ST_READ: st <= ST_READ2;

                ST_READ2: begin
                    sh[r_addr[6:0]] <= csr_rdata;
                    if (r_mask != 32'd0) begin
                        if ((csr_rdata & r_mask) != (r_exp & r_mask)) begin
                            $display("TB_CSR_MISMATCH addr=0x%03X got=0x%08X exp=0x%08X mask=0x%08X",
                                     {r_addr, 2'b00}, csr_rdata, r_exp, r_mask);
                            $fatal(1);
                        end
                    end
                    st <= ST_FETCH;
                end

                ST_WAIT: begin
                    if (wait_init != 0) begin
                        wait_init <= wait_init - 1;
                    end else if (wait_to == 0) begin
                        $display("TB_WAIT_TIMEOUT ops=%0d", ops_done);
                        $fatal(1);
                    end else begin
                        st <= ST_WAIT_RD;
                    end
                end

                ST_WAIT_RD: st <= ST_WAIT_CP;

                ST_WAIT_CP: begin
                    wait_to <= wait_to - 1;
                    if (csr_rdata[0] == 1'b0) begin
                        // 测试完成：帧测试把这一帧的 30000 个字导出。
                        if (cfg_test == 3'd4) begin
                            dump_pos <= 0;
                            st       <= ST_DUMP;
                        end else begin
                            st <= ST_FETCH;
                        end
                    end else begin
                        st <= ST_WAIT;
                    end
                end

                ST_DELAY: begin
                    if (delay_cnt == 0) st <= ST_FETCH;
                    else delay_cnt <= delay_cnt - 1;
                end

                ST_DUMP: begin
                    if (frame_ready) begin
                        if (dump_pos == FRAME_WORDS - 1) st <= ST_FETCH;
                        else dump_pos <= dump_pos + 1;
                    end
                end

                default: st <= ST_FETCH;
            endcase

            // 延时 op 的计数器在进入时装载（放在 case 后面，覆盖上面的默认值）。
            if ((st == ST_EXEC) && (r_op == OP_DELAY)) begin
                delay_cnt <= int'(r_wdata);
            end
        end
    end

endmodule
`default_nettype wire
