`default_nettype none
// 缝合的边缓冲目录 sru_stitch_dir 的测试平台。
//
// 一个文件两个顶层：tb_stitch_dir（SLOTS = 1024）与 tb_stitch_dir_small
// （SLOTS = 24；随机用例用，槽能很快用光）。两者共用参数化的 tb_stitch_dir_core。
// 用例在 tools/rtl/cases_stitch_dir.py 里按顶层模块名登记。
//
// 一路输入流 in（一条处理完才收下一条：s_ready 只在模块 IDLE 且输出无积压时为高）：
//   ev（2 位：0 = PIECE，1 = PATCH_DONE，2 = FRAME_START）、kind、key、orig、hi、
//   count、n、num0、e、flip、key0..3、count0..3；字段含义见 sru_stitch_dir 的模块头。
// 一路输出流 out：rec（0 = 配对，1 = 应答）加两套字段，配对的应答字段为 0、
//   应答的配对字段为 0。
//
// 顺序语义：输入按向量文件的顺序送进模块（vec_source），输出按握手顺序写文件
// （vec_sink）。模块自己保证一个事件的全部记录发完才收下一条。时钟 / 复位 / 看门狗
// 写在本文件里；启动时要先把 2^16 项边目录清 0，看门狗放宽到 20,000,000 拍。
// 记录格式见 tools/rtl/vec.py，*_vec.svh 由仿真入口生成。
`include "in_vec.svh"
`include "out_vec.svh"

module tb_stitch_dir_core #(
    parameter int SLOTS = 1024,
    parameter int LINES = 16,
    parameter int EIDW  = 16
) ();

    localparam int SLOTW     = $clog2(SLOTS);
    localparam int NPW       = SLOTW + 1;
    localparam int NFW       = SLOTW + 1;
    localparam int HALF_NS   = 5;            // 时钟周期 10 ns
    localparam int RST_CYCLES = 8;
    localparam longint unsigned TIMEOUT = 64'd20_000_000;

    logic            clk;
    logic            rst;
    longint unsigned cycle;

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
    logic [IN_RW-1:0]  src_data;
    logic              src_done;

    vec_source #(.RB(IN_RB), .ARG("in"), .SALT(0)) src (
        .clk   (clk),
        .rst   (rst),
        .valid (src_valid),
        .ready (src_ready),
        .data  (src_data),
        .done  (src_done)
    );

    // ---- 被测模块 ----
    logic             s_ready;
    logic             m_valid;
    logic             m_ready;
    logic             m_rec;
    logic [14:0]      m_a_base, m_b_base;
    logic [5:0]       m_a_n, m_b_n;
    logic [12:0]      m_a_num0, m_b_num0;
    logic [13:0]      m_a_e, m_b_e;
    logic             m_a_flip, m_b_flip, m_a_first;
    logic [13:0]      m_a_orig, m_b_orig;
    logic [1:0]       m_ev;
    logic             m_stored;
    logic [SLOTW-1:0] m_slot;
    logic [NPW-1:0]   m_npairs;
    logic [NFW-1:0]   m_nfree;
    logic             m_err_full, m_err_lines;
    logic             busy;

    sru_stitch_dir #(
        .SLOTS(SLOTS), .EIDW(EIDW), .LINES(LINES)
    ) dut (
        .clk         (clk),
        .rst         (rst),
        .s_valid     (src_valid),
        .s_ready     (s_ready),
        .s_ev        (src_data[IN_EV_LSB      +: IN_EV_W]),
        .s_kind      (src_data[IN_KIND_LSB    +: IN_KIND_W]),
        .s_key       (src_data[IN_KEY_LSB     +: IN_KEY_W]),
        .s_orig      (src_data[IN_ORIG_LSB    +: IN_ORIG_W]),
        .s_hi        (src_data[IN_HI_LSB      +: IN_HI_W]),
        .s_count     (src_data[IN_COUNT_LSB   +: IN_COUNT_W]),
        .s_n         (src_data[IN_N_LSB       +: IN_N_W]),
        .s_num0      (src_data[IN_NUM0_LSB    +: IN_NUM0_W]),
        .s_e         (src_data[IN_E_LSB       +: IN_E_W]),
        .s_flip      (src_data[IN_FLIP_LSB    +: IN_FLIP_W]),
        .s_key0      (src_data[IN_KEY0_LSB    +: IN_KEY0_W]),
        .s_key1      (src_data[IN_KEY1_LSB    +: IN_KEY1_W]),
        .s_key2      (src_data[IN_KEY2_LSB    +: IN_KEY2_W]),
        .s_key3      (src_data[IN_KEY3_LSB    +: IN_KEY3_W]),
        .s_count0    (src_data[IN_COUNT0_LSB  +: IN_COUNT0_W]),
        .s_count1    (src_data[IN_COUNT1_LSB  +: IN_COUNT1_W]),
        .s_count2    (src_data[IN_COUNT2_LSB  +: IN_COUNT2_W]),
        .s_count3    (src_data[IN_COUNT3_LSB  +: IN_COUNT3_W]),
        .m_valid     (m_valid),
        .m_ready     (m_ready),
        .m_rec       (m_rec),
        .m_a_base    (m_a_base),
        .m_b_base    (m_b_base),
        .m_a_n       (m_a_n),
        .m_b_n       (m_b_n),
        .m_a_num0    (m_a_num0),
        .m_b_num0    (m_b_num0),
        .m_a_e       (m_a_e),
        .m_b_e       (m_b_e),
        .m_a_flip    (m_a_flip),
        .m_b_flip    (m_b_flip),
        .m_a_first   (m_a_first),
        .m_a_orig    (m_a_orig),
        .m_b_orig    (m_b_orig),
        .m_ev        (m_ev),
        .m_stored    (m_stored),
        .m_slot      (m_slot),
        .m_npairs    (m_npairs),
        .m_nfree     (m_nfree),
        .m_err_full  (m_err_full),
        .m_err_lines (m_err_lines),
        .busy        (busy)
    );

    assign src_ready = s_ready;

    // ---- 输出流 ----
    logic              snk_valid;
    logic              snk_ready;
    logic [OUT_RW-1:0] snk_data;
    logic              snk_done;
    longint unsigned   sink_count;

    always_comb begin
        snk_data = '0;
        snk_data[OUT_REC_LSB       +: OUT_REC_W]       = m_rec;
        snk_data[OUT_A_BASE_LSB    +: OUT_A_BASE_W]    = m_a_base;
        snk_data[OUT_B_BASE_LSB    +: OUT_B_BASE_W]    = m_b_base;
        snk_data[OUT_A_N_LSB       +: OUT_A_N_W]       = m_a_n;
        snk_data[OUT_B_N_LSB       +: OUT_B_N_W]       = m_b_n;
        snk_data[OUT_A_NUM0_LSB    +: OUT_A_NUM0_W]    = m_a_num0;
        snk_data[OUT_B_NUM0_LSB    +: OUT_B_NUM0_W]    = m_b_num0;
        snk_data[OUT_A_E_LSB       +: OUT_A_E_W]       = m_a_e;
        snk_data[OUT_B_E_LSB       +: OUT_B_E_W]       = m_b_e;
        snk_data[OUT_A_FLIP_LSB    +: OUT_A_FLIP_W]    = m_a_flip;
        snk_data[OUT_B_FLIP_LSB    +: OUT_B_FLIP_W]    = m_b_flip;
        snk_data[OUT_A_FIRST_LSB   +: OUT_A_FIRST_W]   = m_a_first;
        snk_data[OUT_A_ORIG_LSB    +: OUT_A_ORIG_W]    = m_a_orig;
        snk_data[OUT_B_ORIG_LSB    +: OUT_B_ORIG_W]    = m_b_orig;
        snk_data[OUT_EV_LSB        +: OUT_EV_W]        = m_ev;
        snk_data[OUT_STORED_LSB    +: OUT_STORED_W]    = m_stored;
        snk_data[OUT_SLOT_LSB      +: OUT_SLOT_W]      = OUT_SLOT_W'(m_slot);
        snk_data[OUT_NPAIRS_LSB    +: OUT_NPAIRS_W]    = OUT_NPAIRS_W'(m_npairs);
        snk_data[OUT_NFREE_LSB     +: OUT_NFREE_W]     = OUT_NFREE_W'(m_nfree);
        snk_data[OUT_ERR_FULL_LSB  +: OUT_ERR_FULL_W]  = m_err_full;
        snk_data[OUT_ERR_LINES_LSB +: OUT_ERR_LINES_W] = m_err_lines;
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
    longint unsigned n_events;
    longint unsigned n_pairs;
    longint unsigned n_acks;

    always_ff @(posedge clk) begin
        if (rst) begin
            n_events <= 0;
            n_pairs  <= 0;
            n_acks   <= 0;
        end else begin
            if (src_valid && src_ready) n_events <= n_events + 1;
            if (m_valid && m_ready) begin
                if (m_rec) n_acks <= n_acks + 1;
                else      n_pairs <= n_pairs + 1;
            end
        end
    end

    initial begin
        wait (rst == 1'b0);
        repeat (2) @(posedge clk);

        // 输入读完、模块回到 IDLE、最后一条记录也发完：让 sink 把 DUT 实际产生的
        // 记录全部写完，条数不同交给比较器报（不在这里提前收工）。
        do @(posedge clk); while (!(src_done && !busy && !m_valid));
        repeat (10) @(posedge clk);
        if (n_acks != n_events) begin
            $display("TB_STITCH_DIR_ACK events=%0d acks=%0d", n_events, n_acks);
            $fatal(1);
        end
        sink.close();
        $display("TB_DONE records=%0d events=%0d pairs=%0d acks=%0d cycles=%0d",
                 sink_count, n_events, n_pairs, n_acks, cycle);
        $finish;
    end

endmodule

// 默认尺寸：SLOTS = 1024（顶点存储器 1024 × 17 项）。
module tb_stitch_dir ();
    tb_stitch_dir_core #(.SLOTS(1024), .LINES(16), .EIDW(16)) u_core ();
endmodule

// 小槽数：SLOTS = 24（随机用例要很快把槽用光；线目录仍是 16 项）。
module tb_stitch_dir_small ();
    tb_stitch_dir_core #(.SLOTS(24), .LINES(16), .EIDW(16)) u_core ();
endmodule

`default_nettype wire
