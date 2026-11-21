`default_nettype none
// 缝合配对单元 sru_stitch_pair 的测试平台。
//
// 一路输入流 op，两种记录（kind 8 位）：
//   kind = 0：写顶点存储器。addr 是地址，x / y / ix / iy 是这一项的四个 20 位有符号数
//             （{iy, ix, y, x}，即 V[t] 的 Q4 屏幕坐标和 V[t] + inward 的 Q4 坐标）。
//   kind = 1：一对接口片。tag、a_base、b_base、a_n、b_n、a_num0、b_num0、a_e、b_e、
//             a_flip、b_flip、a_first 照 sru_stitch_pair 的端口填；写存储器用的
//             addr / x / y / ix / iy 不用。
//
// 顶点存储器在本模块里：同步写口 + 同步读口，读延迟 2 拍（地址打一拍、数据再打一拍），
// 与 sru_zbuf 的读延迟一致，没有上电初值。用例保证先写后读。
//
// 一路输出流 out：tag、tri、last、apex、a、b、local、corner、fine_is_a。
// 记录格式见 tools/rtl/vec.py，*_vec.svh 由仿真入口生成。
//
// 顺序语义：
//   - 写记录只占一拍（src_ready 为 1，本拍末尾落盘），两条记录之间只有输入流自己的空拍；
//   - 配对记录按 valid/ready 送进 s_*，握手后本模块立刻去取源里的下一条记录。下一对
//     的写记录落在上一对正在处理的地址范围之外（导出时地址指针一直往前推，用满
//     2^AW 才回绕），所以不需要等上一对算完。
//
// 时钟 / 复位 / 看门狗写在本文件里，没有用 tb_clkrst：本用例的拍数由「配对数 x 每对
// 写记录」决定（整帧场景约几十万拍），看门狗放宽到 20,000,000 拍。
`include "op_vec.svh"
`include "out_vec.svh"

module tb_stitch_pair ();

    localparam int AW        = 13;
    localparam int NW        = 6;
    localparam int NUMW      = 13;
    localparam int EW        = 14;
    localparam int TW        = 32;
    localparam int MEMN      = 1 << AW;
    localparam int HALF_NS   = 5;            // 时钟周期 10 ns
    localparam int RST_CYCLES = 8;
    localparam longint unsigned TIMEOUT = 64'd20_000_000;

    localparam int MODE_IDLE  = 0;
    localparam int MODE_WRITE = 1;
    localparam int MODE_PAIR  = 2;

    logic              clk;
    logic              rst;
    longint unsigned   cycle;
    logic              done;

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

    // ---- 输入流 ----
    logic              src_valid;
    logic              src_ready;
    logic [OP_RW-1:0]  src_data;
    logic              src_done;

    vec_source #(.RB(OP_RB), .ARG("op"), .SALT(0)) src (
        .clk   (clk),
        .rst   (rst),
        .valid (src_valid),
        .ready (src_ready),
        .data  (src_data),
        .done  (src_done)
    );

    logic [7:0]             op_kind;
    logic [OP_ADDR_W-1:0]   op_addr_f;
    logic [OP_X_W-1:0]      op_x_f;
    logic [OP_Y_W-1:0]      op_y_f;
    logic [OP_IX_W-1:0]     op_ix_f;
    logic [OP_IY_W-1:0]     op_iy_f;
    logic [OP_A_BASE_W-1:0] op_a_base_f;
    logic [OP_B_BASE_W-1:0] op_b_base_f;

    assign op_kind     = src_data[OP_KIND_LSB    +: OP_KIND_W];
    assign op_addr_f   = src_data[OP_ADDR_LSB    +: OP_ADDR_W];
    assign op_x_f      = src_data[OP_X_LSB       +: OP_X_W];
    assign op_y_f      = src_data[OP_Y_LSB       +: OP_Y_W];
    assign op_ix_f     = src_data[OP_IX_LSB      +: OP_IX_W];
    assign op_iy_f     = src_data[OP_IY_LSB      +: OP_IY_W];
    assign op_a_base_f = src_data[OP_A_BASE_LSB  +: OP_A_BASE_W];
    assign op_b_base_f = src_data[OP_B_BASE_LSB  +: OP_B_BASE_W];

    // ---- 被测模块的信号（先声明，下面的存储器读口要用 vm_addr） ----
    int                mode;

    logic              s_valid;
    logic              s_ready;
    logic [TW-1:0]     s_tag;
    logic [AW-1:0]     s_a_base, s_b_base;
    logic [NW-1:0]     s_a_n, s_b_n;
    logic [NUMW-1:0]   s_a_num0, s_b_num0;
    logic [EW-1:0]     s_a_e, s_b_e;
    logic              s_a_flip, s_b_flip, s_a_first;

    logic              vm_re;
    logic [AW-1:0]     vm_addr;

    logic              m_valid;
    logic              m_ready;
    logic [TW-1:0]     m_tag;
    logic              m_tri;
    logic              m_last;
    logic [AW-1:0]     m_apex, m_a, m_b;
    logic [NW-1:0]     m_local;
    logic              m_corner;
    logic              m_fine_is_a;

    // ---- 顶点存储器：同步写口 + 同步读口（读延迟 2 拍） ----
    logic [79:0]       mem [0:MEMN-1];
    logic              we;
    logic [AW-1:0]     wa;
    logic [79:0]       wd;
    logic [AW-1:0]     ra_q;
    logic [79:0]       rd_q;
    logic [79:0]       vm_rdata;

    always_ff @(posedge clk) begin
        if (we) mem[wa] <= wd;
    end

    // 读延迟 2 拍：第 t 拍地址进 ra_q，第 t+1 拍 rd_q <= mem[ra_q]，第 t+2 拍 vm_rdata 有效。
    always_ff @(posedge clk) begin
        ra_q <= vm_addr;
        rd_q <= mem[ra_q];
    end

    assign vm_rdata = rd_q;

    assign src_ready = (mode == MODE_WRITE) ? 1'b1 :
                       (mode == MODE_PAIR)  ? s_ready : 1'b0;
    assign we        = (mode == MODE_WRITE) && src_valid;
    assign wa        = AW'(op_addr_f);
    assign wd        = {op_iy_f, op_ix_f, op_y_f, op_x_f};

    assign s_valid   = src_valid && (mode == MODE_PAIR);
    assign s_tag     = src_data[OP_TAG_LSB +: OP_TAG_W];
    assign s_a_base  = AW'(op_a_base_f);
    assign s_b_base  = AW'(op_b_base_f);
    assign s_a_n     = NW'(src_data[OP_A_N_LSB +: OP_A_N_W]);
    assign s_b_n     = NW'(src_data[OP_B_N_LSB +: OP_B_N_W]);
    assign s_a_num0  = NUMW'(src_data[OP_A_NUM0_LSB +: OP_A_NUM0_W]);
    assign s_b_num0  = NUMW'(src_data[OP_B_NUM0_LSB +: OP_B_NUM0_W]);
    assign s_a_e     = EW'(src_data[OP_A_E_LSB +: OP_A_E_W]);
    assign s_b_e     = EW'(src_data[OP_B_E_LSB +: OP_B_E_W]);
    assign s_a_flip  = src_data[OP_A_FLIP_LSB  +: 1];
    assign s_b_flip  = src_data[OP_B_FLIP_LSB  +: 1];
    assign s_a_first = src_data[OP_A_FIRST_LSB +: 1];

    sru_stitch_pair #(.AW(AW), .TW(TW)) dut (
        .clk         (clk),
        .rst         (rst),
        .s_valid     (s_valid),
        .s_ready     (s_ready),
        .s_tag       (s_tag),
        .s_a_base    (s_a_base),
        .s_b_base    (s_b_base),
        .s_a_n       (s_a_n),
        .s_b_n       (s_b_n),
        .s_a_num0    (s_a_num0),
        .s_b_num0    (s_b_num0),
        .s_a_e       (s_a_e),
        .s_b_e       (s_b_e),
        .s_a_flip    (s_a_flip),
        .s_b_flip    (s_b_flip),
        .s_a_first   (s_a_first),
        .vm_re       (vm_re),
        .vm_addr     (vm_addr),
        .vm_rdata    (vm_rdata),
        .m_valid     (m_valid),
        .m_ready     (m_ready),
        .m_tag       (m_tag),
        .m_tri       (m_tri),
        .m_last      (m_last),
        .m_apex      (m_apex),
        .m_a         (m_a),
        .m_b         (m_b),
        .m_local     (m_local),
        .m_corner    (m_corner),
        .m_fine_is_a (m_fine_is_a)
    );

    // ---- 输出流 ----
    logic              snk_valid;
    logic              snk_ready;
    logic [OUT_RW-1:0] snk_data;
    logic              snk_done;
    longint unsigned   sink_count;

    always_comb begin
        snk_data = '0;
        snk_data[OUT_TAG_LSB    +: OUT_TAG_W]    = m_tag;
        snk_data[OUT_TRI_LSB    +: OUT_TRI_W]    = m_tri;
        snk_data[OUT_LAST_LSB   +: OUT_LAST_W]   = m_last;
        snk_data[OUT_APEX_LSB   +: OUT_APEX_W]   = 32'(m_apex);
        snk_data[OUT_A_LSB      +: OUT_A_W]      = 32'(m_a);
        snk_data[OUT_B_LSB      +: OUT_B_W]      = 32'(m_b);
        snk_data[OUT_LOCAL_LSB  +: OUT_LOCAL_W]  = 8'(m_local);
        snk_data[OUT_CORNER_LSB +: OUT_CORNER_W] = m_corner;
        snk_data[OUT_FINE_IS_A_LSB +: OUT_FINE_IS_A_W] = m_fine_is_a;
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

    // ---- 统计 ----
    int              n_pairs_sent;
    int              n_writes;
    int              n_term;
    int              n_tri;
    int              n_corner;
    longint unsigned pair_start;
    longint unsigned pair_cycles;

    always_ff @(posedge clk) begin
        if (rst) begin
            n_term      <= 0;
            n_tri       <= 0;
            n_corner    <= 0;
            pair_cycles <= 0;
        end else if (m_valid && m_ready) begin
            if (m_last) begin
                n_term      <= n_term + 1;
                pair_cycles <= pair_cycles + (cycle - pair_start);
            end else if (m_tri) begin
                n_tri <= n_tri + 1;
                if (m_corner) n_corner <= n_corner + 1;
            end
        end
    end

    initial begin
        mode         = MODE_IDLE;
        n_pairs_sent = 0;
        n_writes     = 0;
        pair_start   = 0;
        done         = 1'b0;

        wait (rst == 1'b0);
        repeat (2) @(posedge clk);

        while (!done) begin
            do @(posedge clk); while (!src_valid && !src_done);
            if (!src_valid) begin
                done = 1'b1;
            end else if (op_kind == 8'd0) begin
                mode = MODE_WRITE;
                @(posedge clk);
                mode = MODE_IDLE;
                n_writes = n_writes + 1;
            end else if (op_kind == 8'd1) begin
                mode = MODE_PAIR;
                do @(posedge clk); while (!(src_valid && s_ready));
                pair_start   = cycle;
                mode         = MODE_IDLE;
                n_pairs_sent = n_pairs_sent + 1;
            end else begin
                $display("TB_STITCH_KIND cycle=%0d kind=%0d", cycle, op_kind);
                $fatal(1);
            end
        end

        // 输入读完：等最后一对的结束记录送出
        do @(posedge clk); while (m_valid || (n_term != n_pairs_sent));
        repeat (20) @(posedge clk);
        if (n_term != n_pairs_sent) begin
            $display("TB_STITCH_COUNT pairs=%0d terms=%0d", n_pairs_sent, n_term);
            $fatal(1);
        end
        sink.close();
        $display("TB_DONE records=%0d pairs=%0d writes=%0d triangles=%0d corners=%0d cycles=%0d pair_cycles=%0d",
                 sink_count, n_pairs_sent, n_writes, n_tri, n_corner, cycle, pair_cycles);
        $finish;
    end

endmodule
`default_nettype wire
