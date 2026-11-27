`default_nettype none
// 渲染核心 `sru_core` 的测试平台：只通过核心的端口说话（寄存器口 + 两个 DDR 口），
// 扮演外壳与主机。与 `tb_frame_e2e` 的流程对应：
//
//   经寄存器口把「主机写好的内容」之外的东西都配好（两组查找表、着色器的五张表、
//   相机、开关、各基址、着色器配置）→ 写 CTRL[0] 启动 → 轮询 STATUS 等完成
//   → 读统计（打印 TB_STAT）→ 把 A 路模型里帧缓冲的 30000 个字导出 `frame` 流。
//
// 输入：
//   op  寄存器口向量，记录 20 字节：op(3) / addr(10 字地址) / wdata(32) / exp(32) /
//       mask(32)。op：
//         0 写        ：csr_write 一拍
//         1 读        ：csr_read 一拍，下一拍取 csr_rdata；mask 非 0 时要求
//                       (data & mask) == (exp & mask)，不等 $fatal
//         2 等完成    ：轮询 STATUS[0]（先空 8 拍），落下后要求 STATUS[1]=1，
//                       wdata 是轮询次数上限
//         3 延时      ：空等 wdata 拍
//         4 导出帧缓冲：把 A 路模型里 `FB_BASE + 0 .. 29999` 的 30000 个字推进
//                       `frame` 输出流（地址 + 数据）
//         5 打印统计  ：用影子寄存器打印一行 `TB_STAT clear_cycles=...`
//   mem A 路模型的预装内容，记录 68 字节：addr(32) / data(512)。仿真开始时按记录
//       逐条写进 A 路存储模型（资产映像与根面片表由导出函数放在这里），装载完成之前
//       `rst` 一直为高。`mem` 可以没有记录（茶壶用例没有资产映像）。
//
// 两路 DDR 存储模型（照 `tb_core_test.sv`）：512 位字、按字节掩码写、`c_ready` 随机
// （+bp）、读数据 5–40 拍随机延迟、按命令顺序返回、遵守 `r_ready`；写命令在握手那一拍
// 落盘，读命令在握手那一拍取值，所以同一个口上先收下的写对后收下的读可见。
// 没写过的字读出来是由地址算出的固定图案。
//
// 参数 LANES 由下面的顶层固定（用例名里带路数）。时钟、复位、看门狗与 tb_core_test
// 相同（10 ns、复位 8 拍、negedge 释放），整帧看门狗默认 4 亿拍，另有「连续 2000 万拍
// 没有一条 A / B 命令」的无进展检查（把丢像素、帧写不完变成快速失败）。
`include "op_vec.svh"
`include "mem_vec.svh"
`include "frame_vec.svh"

// --------------------------------------------------------------------------- op 源
module tb_core_op_src #(
    parameter int RB = 20
) (
    input  wire logic         clk,
    input  wire logic         rst,
    output logic              valid,
    input  wire logic         ready,
    output logic [RB*8-1:0]   data,
    output logic              done
);
    localparam int MAX = 262144;             // 一次仿真最多的寄存器操作条数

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
module tb_core_ddr #(
    parameter int SALT    = 0,
    parameter bit PRELOAD = 1'b0
) (
    input  wire logic         clk,
    input  wire logic         rst,
    input  wire logic [31:0]  cyc,
    input  wire logic [31:0]  rlat,          // >0：读延迟固定这么多拍；0：5–40 拍随机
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
    output logic              loaded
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
        // 时间 0 复位之前 peek 地址可能是 X（fb_base 还没进复位分支），直接给 0。
        if ($isunknown(addr)) return '0;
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

    // 预装：+mem=<文件>，每条记录 68 字节（addr 32 位 + data 512 位，大端）。
    logic preload_done;
    assign loaded = preload_done;

    generate
        if (PRELOAD == 1'b0) begin : g_no_preload
            initial preload_done = 1'b1;
        end else begin : g_preload
            initial begin
                int           fd;
                int           nread;
                int           nrec;
                string        path;
                logic [MEM_RW-1:0] rec;

                preload_done = 1'b0;
                path = "";
                void'($value$plusargs("mem=%s", path));
                if (path == "") begin
                    // 允许没有预装内容（茶壶用例），但要显式给一个空的 mem 流。
                    preload_done = 1'b1;
                end else begin
                    fd = $fopen(path, "rb");
                    if (fd == 0) begin
                        $display("TB_MEM_OPEN path=%s", path);
                        $fatal(1);
                    end
                    nrec = 0;
                    while (1) begin
                        nread = $fread(rec, fd);
                        if (nread == 0) break;
                        if (nread != MEM_RB) begin
                            $display("TB_MEM_SHORT bytes=%0d record_bytes=%0d",
                                     nread, MEM_RB);
                            $fatal(1);
                        end
                        mem[25'(rec[MEM_ADDR_LSB +: MEM_ADDR_W])]
                            = rec[MEM_DATA_LSB +: MEM_DATA_W];
                        nrec = nrec + 1;
                    end
                    $fclose(fd);
                    $display("TB_MEM_LOADED records=%0d", nrec);
                    preload_done = 1'b1;
                end
            end
        end
    endgenerate

    // 探针口：组合读关联数组在 Questa 里只在地址变化时重算（存储器内容后来变了不触发），
    // 所以这里打一拍，每个时钟都重新读一次。
    logic [511:0] peek_q;
    always @(posedge clk) peek_q <= mem_word(peek_addr);
    assign peek_data = peek_q;

    assign c_ready = ((rng % 32'd100) >= 32'(bp)) && (q_cnt < QDEPTH - 2);

    // 队头到期就给出数据；r_valid 是组合的，和 r_ready 一起握手。
    assign r_valid = (q_cnt != 7'd0) && (q_due[q_rp] <= cyc);
    logic do_pop;
    assign do_pop = r_valid && r_ready;

    // 存储器由两个进程写：时间 0 的预装（initial）与运行中的写命令（时钟块）。用具名
    // always 而不是 always_ff：后者要求单驱动。
    always @(posedge clk) begin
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

            // 写命令：按字节掩码合并。
            if (c_valid && c_ready && c_write) begin
                old_w = mem_word(c_addr);
                new_w = old_w;
                for (int b = 0; b < 64; b++) begin
                    if (c_be[b]) new_w[8 * b +: 8] = c_wdata[8 * b +: 8];
                end
                mem[c_addr] = new_w;
            end

            // 读命令：进队列，随机 5–40 拍后按序返回；+rlat 给定时固定延迟。
            if (do_push) begin
                q_data[q_wp] <= mem_word(c_addr);
                q_addr[q_wp] <= c_addr;
                if (rlat != 32'd0) q_due[q_wp] <= cyc + rlat;
                else               q_due[q_wp] <= cyc + 32'd5 + (rng % 32'd36);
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

    assign r_data = q_data[q_rp];

endmodule

// --------------------------------------------------------------------------- 顶层
module tb_core #(
    parameter int LANES = 1
) ();
    localparam int  HALF_NS     = 5;                 // 时钟周期 10 ns
    localparam int  RST_CYCLES  = 8;
    localparam int  FRAME_WORDS = 30000;

    localparam logic [2:0] OP_WRITE = 3'd0;
    localparam logic [2:0] OP_READ  = 3'd1;
    localparam logic [2:0] OP_WAIT  = 3'd2;
    localparam logic [2:0] OP_DELAY = 3'd3;
    localparam logic [2:0] OP_DUMP  = 3'd4;
    localparam logic [2:0] OP_PRINT = 3'd5;

    int rlat;                        // B 路读延迟（+rlat=0 时 5–40 随机）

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

    // 寄存器字地址（与 sru/board/coreregs.py 一致，tests/test_core_regs.py 核对）。
    localparam logic [9:0] R_STATUS_W = 10'h002;
    localparam logic [9:0] R_FB_BASE_W = 10'h015;

    // ---- 时钟、复位、周期计数、看门狗 ----
    logic            clk;
    logic            rst;
    longint unsigned cycle;
    longint unsigned timeout;

    initial begin
        clk = 1'b0;
        forever #(HALF_NS) clk = ~clk;
    end

    always_ff @(posedge clk) begin
        if (rst) cycle <= 64'd0;
        else     cycle <= cycle + 64'd1;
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

    sru_core #(.LANES(LANES)) u_core (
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

    // ---- 两路 DDR 模型（A 预装）----
    logic [24:0]  peek_a_addr, peek_b_addr;
    logic [511:0] peek_a, peek_b;
    logic [31:0]  cyc32;
    logic         a_loaded, b_loaded;

    assign cyc32 = 32'(cycle);

    tb_core_ddr #(.SALT(11), .PRELOAD(1'b1)) u_ddr_a (
        .clk (clk), .rst (rst), .cyc (cyc32), .rlat (32'd0),
        .c_valid (a_c_valid), .c_ready (a_c_ready), .c_write (a_c_write),
        .c_addr (a_c_addr), .c_wdata (a_c_wdata), .c_be (a_c_be),
        .r_valid (a_r_valid), .r_ready (a_r_ready), .r_data (a_r_data),
        .peek_addr (peek_a_addr), .peek_data (peek_a), .loaded (a_loaded)
    );

    tb_core_ddr #(.SALT(12), .PRELOAD(1'b0)) u_ddr_b (
        .clk (clk), .rst (rst), .cyc (cyc32), .rlat (32'(rlat)),
        .c_valid (b_c_valid), .c_ready (b_c_ready), .c_write (b_c_write),
        .c_addr (b_c_addr), .c_wdata (b_c_wdata), .c_be (b_c_be),
        .r_valid (b_r_valid), .r_ready (b_r_ready), .r_data (b_r_data),
        .peek_addr (peek_b_addr), .peek_data (peek_b), .loaded (b_loaded)
    );

    // 复位：等 A 路预装读完再释放。
    initial begin
        rst = 1'b1;
        wait (a_loaded && b_loaded);
        repeat (RST_CYCLES) @(negedge clk);
        rst = 1'b0;
    end

    // 看门狗与「没有进展」检查的计数器（逻辑在模块末尾，那里 seq 的寄存器已声明）。
    logic [31:0] prog_cnt;
    logic [31:0] prog_limit;
    int          ops_done;
    wire logic   any_cmd = (a_c_valid && a_c_ready) || (b_c_valid && b_c_ready);

    initial begin
        timeout = 64'd400_000_000;
        void'($value$plusargs("timeout=%d", timeout));
    end

    // B 路读延迟：+rlat=<n> 给定时固定 n 拍（验收读出对延迟不敏感），否则 5–40 随机。
    initial begin
        rlat = 0;
        void'($value$plusargs("rlat=%d", rlat));
    end

    // ---- 寄存器口的向量驱动 ----
    logic              op_valid, op_ready, op_done;
    logic [OP_RW-1:0]  op_data;

    tb_core_op_src #(.RB(OP_RB)) u_op_src (
        .clk (clk), .rst (rst),
        .valid (op_valid), .ready (op_ready), .data (op_data), .done (op_done)
    );

    logic [3:0]  st;
    logic [2:0]  r_op;
    logic [9:0]  r_addr;
    logic [31:0] r_wdata, r_exp, r_mask;

    logic [31:0] sh [0:1023];        // 影子：每个读过的寄存器的最后值
    int          wait_to;
    int          wait_init;
    int          delay_cnt;
    logic [24:0] fb_base;
    int          dump_pos;
    int          frame_idx;

    assign op_ready  = (st == ST_FETCH);
    assign csr_write = (st == ST_WRITE);
    assign csr_read  = (st == ST_READ) || (st == ST_WAIT_RD);
    assign csr_addr  = ((st == ST_WAIT_RD) || (st == ST_WAIT_CP))
                     ? R_STATUS_W : r_addr;
    assign csr_wdata = r_wdata;

    // ---- 帧缓冲导出 ----
    // 存储模型的探针口是寄存输出（见 tb_core_ddr 的注释），这里把地址也打一拍，
    // 只有「这一拍的数据对应的就是当前要导出的地址」时才给 valid。
    assign peek_a_addr = fb_base + 25'(dump_pos);
    assign peek_b_addr = 25'd0;

    logic [24:0] peek_addr_q;
    logic        peek_match;

    always_ff @(posedge clk) begin
        if (rst) peek_addr_q <= 25'd0;
        else     peek_addr_q <= peek_a_addr;
    end

    assign peek_match = (peek_addr_q == peek_a_addr);

    logic             frame_valid, frame_ready;
    logic [FRAME_RW-1:0] frame_data;
    logic             dump_fire;

    assign frame_valid = (st == ST_DUMP) && peek_match;
    assign dump_fire   = frame_valid && frame_ready;

    always_comb begin
        frame_data = '0;
        frame_data[FRAME_ADDR_LSB +: FRAME_ADDR_W] = peek_a_addr;
        frame_data[FRAME_DATA_LSB +: FRAME_DATA_W] = peek_a;
    end

    vec_sink #(.RB(FRAME_RB), .ARG("frame"), .SALT(3)) u_frame_sink (
        .clk (clk), .rst (rst),
        .valid (frame_valid), .ready (frame_ready),
        .data (frame_data), .done (), .count ()
    );

    always_ff @(posedge clk) begin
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
            fb_base   <= 25'd0;
            dump_pos  <= 0;
            frame_idx <= 0;
            for (int i = 0; i < 1024; i++) sh[i] <= 32'd0;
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
                        $display("TB_STAT ops=%0d cycles=%0d", ops_done, cycle);
                        $display("TB_DONE ops=%0d cycles=%0d frames=%0d led=0x%02X",
                                 ops_done, cycle, frame_idx, core_led);
                        u_frame_sink.close();
                        $finish;
                    end
                end

                ST_EXEC: begin
                    ops_done <= ops_done + 1;
                    case (r_op)
                        OP_WRITE: st <= ST_WRITE;
                        OP_READ:  st <= ST_READ;
                        OP_DELAY: st <= ST_DELAY;
                        OP_DUMP: begin
                            dump_pos <= 0;
                            st       <= ST_DUMP;
                        end
                        OP_WAIT: begin
                            wait_to   <= int'(r_wdata);
                            wait_init <= 8;
                            st        <= ST_WAIT;
                        end
                        OP_PRINT: begin
                            $display("TB_STAT clear_cycles=%0d render_cycles=%0d shade_cycles=%0d frame_cycles=%0d quads=%0d a_rd=%0d a_wr=%0d b_rd=%0d b_wr=%0d frame=%0d",
                                     sh[10'h040], sh[10'h041], sh[10'h042], sh[10'h043],
                                     sh[10'h044], sh[10'h058], sh[10'h059],
                                     sh[10'h05A], sh[10'h05B], frame_idx);
                            $display("TB_STAT frame=%0d hiz_culled=%0d seam_quads=%0d upd_dropped=%0d tie_reads=%0d color_loads=%0d color_wait=%0d",
                                     frame_idx, sh[10'h045], sh[10'h046], sh[10'h047],
                                     sh[10'h048], sh[10'h049], sh[10'h04A]);
                            $display("TB_STAT frame=%0d owner_q=%0d owner_edge=%0d owner_corner=%0d owner_wait=%0d lane_quads=%0d,%0d,%0d,%0d lane_frags=%0d,%0d,%0d,%0d",
                                     frame_idx,
                                     sh[10'h04B], sh[10'h04C], sh[10'h04D], sh[10'h04E],
                                     sh[10'h050], sh[10'h051], sh[10'h052], sh[10'h053],
                                     sh[10'h054], sh[10'h055], sh[10'h056], sh[10'h057]);
                            // 根面片读路径的诊断 PF_DIAG0..3（与板上 CORE_STAT 对照）。
                            $display("TB_STAT frame=%0d pf_diag0=0x%08X pf_diag1=0x%08X pf_diag2=0x%08X pf_diag3=0x%08X",
                                     frame_idx, sh[10'h05C], sh[10'h05D], sh[10'h05E], sh[10'h05F]);
                            frame_idx <= frame_idx + 1;
                            st        <= ST_FETCH;
                        end
                        default: begin
                            $display("TB_OP_BAD op=%0d", r_op);
                            $fatal(1);
                        end
                    endcase
                end

                ST_WRITE: begin
                    // 记下帧缓冲基址，导出帧缓冲时用。
                    if (r_addr == R_FB_BASE_W) fb_base <= r_wdata[24:0];
                    st <= ST_FETCH;
                end

                ST_READ: st <= ST_READ2;

                ST_READ2: begin
                    sh[r_addr] <= csr_rdata;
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
                        wait_to <= wait_to - 1;
                        st      <= ST_WAIT_RD;
                    end
                end

                ST_WAIT_RD: st <= ST_WAIT_CP;

                ST_WAIT_CP: begin
                    if (csr_rdata[0] == 1'b0) begin
                        if (csr_rdata[1] != 1'b1) begin
                            $display("TB_WAIT_NODONE status=0x%08X", csr_rdata);
                            $fatal(1);
                        end
                        st <= ST_FETCH;
                    end else begin
                        st <= ST_WAIT;
                    end
                end

                ST_DELAY: begin
                    if (delay_cnt == 0) st <= ST_FETCH;
                    else delay_cnt <= delay_cnt - 1;
                end

                ST_DUMP: begin
                    if (dump_fire) begin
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

    // ---- 调试探针（默认全关，只有给了对应的 plusarg 才写文件）---------------
    //   +dbg=<文件>   核心读出的每个像素：addr filled depth word（与金模型的 G-buffer 对照）
    //   +pdbg=<文件>  核心收到的根面片记录：pid eid0..3 flip count0..3
    //   +wdbg=<文件>  弹性 FIFO 输入端（仲裁器数据口）的每个字：last 计数 data
    //   +fdbg=<文件>  弹性 FIFO 输出端（sru_patch_feed 的数据口）+ 每拍的 err 比较
    //   +rdbg=<文件>  A 路读数据的每个字（低 32 位）
    //   +acmd=<文件> +acmd_n=<n>  A 路命令（前 n 条）：周期 write 地址
    // 都用层次化引用读核心内部信号；改了内部信号名要同步改这里。不影响正常用例。
    int          dbg_fd, pdbg_fd, wdbg_fd, fdbg_fd, rdbg_fd, acmd_fd;
    string       dbg_path, pdbg_path, wdbg_path, fdbg_path, rdbg_path, acmd_path;
    int          acmd_n, acmd_max;
    logic        pf_err_prev;
    logic [7:0]  pf_rx_left_q;
    logic [1:0]  pf_widx_q;
    logic        pf_last_q, pf_dv_q, pf_dr_q;
    logic [15:0] pf_rec_q, pf_count_q;

    initial begin
        dbg_fd   = 0;
        pdbg_fd  = 0;
        wdbg_fd  = 0;
        fdbg_fd  = 0;
        rdbg_fd  = 0;
        acmd_fd  = 0;
        acmd_n   = 0;
        acmd_max = 0;
        if ($value$plusargs("dbg=%s", dbg_path))   dbg_fd  = $fopen(dbg_path, "w");
        if ($value$plusargs("pdbg=%s", pdbg_path)) pdbg_fd = $fopen(pdbg_path, "w");
        if ($value$plusargs("wdbg=%s", wdbg_path)) wdbg_fd = $fopen(wdbg_path, "w");
        if ($value$plusargs("fdbg=%s", fdbg_path)) fdbg_fd = $fopen(fdbg_path, "w");
        if ($value$plusargs("rdbg=%s", rdbg_path)) rdbg_fd = $fopen(rdbg_path, "w");
        if ($value$plusargs("acmd=%s", acmd_path)) acmd_fd = $fopen(acmd_path, "w");
        void'($value$plusargs("acmd_n=%d", acmd_max));
        if ((dbg_path != "") && (dbg_fd == 0)) $fatal(1);
        if ((pdbg_path != "") && (pdbg_fd == 0)) $fatal(1);
        if ((wdbg_path != "") && (wdbg_fd == 0)) $fatal(1);
        if ((fdbg_path != "") && (fdbg_fd == 0)) $fatal(1);
        if ((rdbg_path != "") && (rdbg_fd == 0)) $fatal(1);
        if ((acmd_path != "") && (acmd_fd == 0)) $fatal(1);
    end

    always @(posedge clk) begin
        if (rst) begin
            pf_err_prev <= 1'b0;
        end else begin
            if ((dbg_fd != 0) && u_core.m_valid && u_core.m_ready) begin
                $fwrite(dbg_fd, "%0d %0d %0d %016x
", u_core.m_addr,
                        u_core.m_filled, u_core.m_depth, u_core.m_word);
            end
            if ((pdbg_fd != 0) && u_core.pf_s_valid && u_core.pf_s_ready) begin
                $fwrite(pdbg_fd, "%0d %0d %0d %0d %0d %0d %0d %0d %0d %0d
",
                        u_core.pf_s_pid, u_core.pf_s_eid[15:0],
                        u_core.pf_s_eid[31:16], u_core.pf_s_eid[47:32],
                        u_core.pf_s_eid[63:48], u_core.pf_s_flip,
                        u_core.pf_s_count[2:0], u_core.pf_s_count[5:3],
                        u_core.pf_s_count[8:6], u_core.pf_s_count[11:9]);
            end
            if ((wdbg_fd != 0) && u_core.pf_arb_dat_valid
                && u_core.pf_arb_dat_ready) begin
                $fwrite(wdbg_fd, "%0d %0d %08x%08x
", u_core.arb_s_last,
                        u_core.pf_fifo_cnt, u_core.arb_s_data[511:480],
                        u_core.arb_s_data[31:0]);
            end
            if ((fdbg_fd != 0) && u_core.pf_dat_valid && u_core.pf_dat_ready) begin
                $fwrite(fdbg_fd, "%0d %0d %0d %0d %08x%08x
", u_core.pf_dat_last,
                        u_core.u_patch_feed.rx_left_r,
                        u_core.u_patch_feed.word_idx_r, u_core.pf_fifo_cnt,
                        u_core.pf_dat_data[511:480], u_core.pf_dat_data[31:0]);
            end
            if ((rdbg_fd != 0) && u_core.a_r_valid && u_core.a_r_ready) begin
                $fwrite(rdbg_fd, "%08x
", u_core.a_r_data[31:0]);
            end
            if ((acmd_fd != 0) && u_core.a_c_valid && u_core.a_c_ready
                && (acmd_n < acmd_max)) begin
                $fwrite(acmd_fd, "%0d %0d %08x
", cycle, u_core.a_c_write,
                        u_core.a_c_addr);
                acmd_n = acmd_n + 1;
            end
            if (u_core.pf_err && !pf_err_prev) begin
                $display("TB_PF_ERR cycle=%0d rx_left=%0d widx=%0d last=%0b dat_v=%0b dat_r=%0b rec=%0d count=%0d",
                         cycle, pf_rx_left_q, pf_widx_q, pf_last_q, pf_dv_q,
                         pf_dr_q, pf_rec_q, pf_count_q);
            end
            pf_err_prev  <= u_core.pf_err;
            pf_rx_left_q <= u_core.u_patch_feed.rx_left_r;
            pf_widx_q    <= u_core.u_patch_feed.word_idx_r;
            pf_last_q    <= u_core.pf_dat_last;
            pf_dv_q      <= u_core.pf_dat_valid;
            pf_dr_q      <= u_core.pf_dat_ready;
            pf_rec_q     <= u_core.u_patch_feed.rec_idx_r;
            pf_count_q   <= u_core.u_patch_feed.count_r;
        end
    end

    // ---- 看门狗与「没有进展」检查 ----
    always_ff @(posedge clk) begin
        if (!rst && (cycle >= timeout)) begin
            $display("TB_TIMEOUT cycle=%0d ops=%0d", cycle, ops_done);
            $fatal(1);
        end
    end

    initial begin
        prog_limit = 32'd20_000_000;
        void'($value$plusargs("prog=%d", prog_limit));
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            prog_cnt <= 32'd0;
        end else if (any_cmd) begin
            prog_cnt <= 32'd0;
        end else if (prog_cnt != 32'hFFFF_FFFF) begin
            prog_cnt <= prog_cnt + 32'd1;
        end
        if (!rst && (prog_cnt >= prog_limit)) begin
            $display("TB_STALL cycle=%0d status=0x%08X a_rd=%0d a_wr=%0d b_rd=%0d b_wr=%0d",
                     cycle, {14'd0, u_core.err_bits, 6'd0, u_core.done_r,
                             u_core.busy_r},
                     u_core.a_rd_cmds, u_core.a_wr_cmds,
                     u_core.b_rd_cmds, u_core.b_wr_cmds);
            $display("TB_STALL pf: busy=%0b done=%0b s_v=%0b s_r=%0b d_v=%0b d_r=%0b rx_left=%0d widx=%0d out_v=%0b issued=%0d recv=%0d",
                     u_core.pf_busy, u_core.pf_done, u_core.pf_s_valid,
                     u_core.pf_s_ready, u_core.pf_dat_valid, u_core.pf_dat_ready,
                     u_core.u_patch_feed.rx_left_r, u_core.u_patch_feed.word_idx_r,
                     u_core.u_patch_feed.out_valid_r,
                     u_core.u_patch_feed.bursts_issued_r,
                     u_core.u_patch_feed.bursts_recv_r);
            $display("TB_STALL rd: lf_cnt=%0d cur_act=%0b cur_left=%0d q_cnt=%0d c_v=%0b c_r=%0b wd_v=%0b dat_r=%0b",
                     u_core.u_rd_adapt.lf_cnt, u_core.u_rd_adapt.cur_active,
                     u_core.u_rd_adapt.cur_left, u_core.u_rd_adapt.q_cnt,
                     u_core.u_rd_adapt.c_valid_r, u_core.ad_c_ready,
                     u_core.u_rd_adapt.wd_valid, u_core.arb_dat_ready);
            $display("TB_STALL gb: s_r=%0b rq_cnt=%0d front_busy=%0b fr_cmd_v=%0b fr_cmd_r=%0b fr_dat_v=%0b fr_dat_r=%0b lane_busy=%0b hz_busy=%0b",
                     u_core.u_gbuf.s_ready, u_core.u_gbuf.rq_cnt,
                     u_core.u_gbuf.front_busy, u_core.u_gbuf.fr_rd_cmd_valid,
                     u_core.u_gbuf.fr_rd_cmd_ready, u_core.u_gbuf.fr_rd_dat_valid,
                     u_core.u_gbuf.fr_rd_dat_ready, u_core.u_gbuf.lane_busy_any,
                     u_core.u_gbuf.hz_busy);
            $display("TB_STALL gb2: q_v=%0b q_r=%0b lq_v=%0b lane_s_r=%0b lq_full=%0b hz_sv=%0b hz_sr=%0b hz_mv=%0b hz_mr=%0b st_mv=%0b st_mr=%0b fe_mv=%0b fe_mr=%0b quads=%0d culled=%0d seam=%0d frags=%0d",
                     u_core.u_gbuf.q_valid, u_core.u_gbuf.q_ready,
                     u_core.u_gbuf.lq_valid, u_core.u_gbuf.lane_s_ready,
                     u_core.u_gbuf.lq_full, u_core.u_gbuf.hz_s_valid,
                     u_core.u_gbuf.hz_s_ready, u_core.u_gbuf.hz_m_valid,
                     u_core.u_gbuf.hz_m_ready, u_core.u_gbuf.st_m_valid,
                     u_core.u_gbuf.st_m_ready, u_core.u_gbuf.u_front.m_valid,
                     u_core.u_gbuf.u_front.m_ready, u_core.stat_quads,
                     u_core.stat_hiz_culled, u_core.stat_seam_quads,
                     u_core.u_gbuf.stat_lane_frags[0]);
            $display("TB_STALL st: oq_v=%0b oq_r=%0b t_state=%0d cap_quiet=%0b cap_busy=%0b owner_state=%0d vdisp_q=%0d",
                     u_core.u_gbuf.u_front.oq_valid, u_core.u_gbuf.u_front.oq_ready,
                     u_core.u_gbuf.u_stitch.t_state, u_core.u_gbuf.u_stitch.cap_quiet,
                     u_core.u_gbuf.u_stitch.cap_busy,
                     u_core.u_gbuf.u_front.u_owner.state,
                     u_core.u_gbuf.u_front.u_vdisp.state_q);
            $display("TB_STALL cap: v_ready=%0b v_halt=%0b err_pi=%0b flush_seen=%0b cap_open=%0b bank_free=%0b wq_cnt=%0d pi_cnt=%0d g_state=%0d pi_pid_v=%0b",
                     u_core.u_gbuf.u_stitch.u_cap.v_ready,
                     u_core.u_gbuf.u_stitch.u_cap.v_halt,
                     u_core.u_gbuf.u_stitch.u_cap.err_pi_r,
                     u_core.u_gbuf.u_stitch.u_cap.flush_seen,
                     u_core.u_gbuf.u_stitch.u_cap.cap_open,
                     u_core.u_gbuf.u_stitch.u_cap.bank_free,
                     u_core.u_gbuf.u_stitch.u_cap.wq_cnt,
                     u_core.u_gbuf.u_stitch.u_cap.pi_cnt,
                     u_core.u_gbuf.u_stitch.u_cap.g_state,
                     u_core.u_gbuf.st_pi_valid);
            $display("TB_STALL own: wp=%0d cnt=%0d ob_s_ready=%0b ob_valid=%0b pwv=%0b asm_s_ready=%0b asm_valid=%0b vd_valid=%0b vd_ready=%0b pj_ready=%0b r3_valid=%0b",
                     u_core.u_gbuf.u_front.u_owner.wp,
                     u_core.u_gbuf.u_front.u_owner.cnt,
                     u_core.u_gbuf.u_front.u_owner.s_ready,
                     u_core.u_gbuf.u_front.u_owner.m_valid,
                     u_core.u_gbuf.u_front.u_owner.pw_valid,
                     u_core.u_gbuf.u_front.as_s_ready,
                     u_core.u_gbuf.u_front.as_valid,
                     u_core.u_gbuf.u_front.vd_valid,
                     u_core.u_gbuf.u_front.vd_ready,
                     u_core.u_gbuf.u_front.pj_m_ready_w,
                     u_core.u_gbuf.u_front.r3_valid);
            $fatal(1);
        end
    end

endmodule

// 三个固定路数的顶层（用例名里带路数）。
module tb_core_l1 ();
    tb_core #(.LANES(1)) u_tb ();
endmodule

module tb_core_l2 ();
    tb_core #(.LANES(2)) u_tb ();
endmodule

module tb_core_l4 ();
    tb_core #(.LANES(4)) u_tb ();
endmodule

`default_nettype wire
