`default_nettype none
// z-buffer 随机读口 `rd_*` 的测试平台。
//
// 写入向量与 `zbuf_small` 相同（NPIX = 64、AW = 6；由
// tools/rtl/cases_zbuf.py 的 `_small_samples` 生成）：先清空、垃圾写一遍、再清空，
// 然后送片段流。片段流收完、busy 落下后不用 start_dump，改用 rd_valid/rd_addr
// 把 0..63 按一个打乱的顺序全部读一遍（连续的地址之间随机插 0..2 个空拍）。
//
// 输出流 out：addr 32、filled 1、depth 28、payload 64，每个随机读一条。读出顺序
// 是打乱的，比较时由 tools/rtl_sim.py 按 addr 排序（期望也是同一份全部地址）。
//
// rd_ack 的延迟固定为 3 拍（rd_valid 之后第 3 拍）。TB 用一条 3 级地址流水线
// 对齐，并检查 rd_ack 与 3 拍前的 rd_valid 逐拍一致、读出的地址在范围内；
// 每条记录在 ack 时推入一个 64 深的输出缓冲，由 vec_sink 按随机反压取走。
//
// 时钟 / 复位 / 看门狗写在本文件里：清空 64 项、垃圾写 64 条、再清空、写 20000
// 条片段、读 64 个地址，20,000,000 拍足够。记录格式见 tools/rtl/vec.py，
// *_vec.svh 由仿真入口生成。
`include "in_vec.svh"
`include "out_vec.svh"

module tb_zbuf_rd ();

    localparam int NPIX = 64;
    localparam int AW   = 6;
    localparam int DW   = 28;
    localparam int PW   = 64;
    localparam int HALF_NS = 5;               // 时钟周期 10 ns
    localparam int RST_CYCLES = 8;
    localparam longint unsigned TIMEOUT = 64'd20_000_000;
    localparam int OFIFO = NPIX;              // 输出缓冲：全部读出记录都能装下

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

    // ---- 片段流：垃圾写阶段由本模块产生，之后来自 vec_source ----
    logic              drive_src;
    logic              run;
    logic              garbage_valid;
    logic [AW-1:0]     garbage_addr;

    logic              s_valid;
    logic              s_ready;
    logic [AW-1:0]     s_addr;
    logic [DW-1:0]     s_depth;
    logic [PW-1:0]     s_payload;

    logic              src_valid;
    logic              src_ready;
    logic [IN_RW-1:0]  src_data;
    logic              src_done;

    logic [IN_ADDR_W-1:0]    src_addr_f;
    logic [IN_DEPTH_W-1:0]   src_depth_f;
    logic [IN_PAYLOAD_W-1:0] src_pay_f;

    assign src_addr_f  = src_data[IN_ADDR_LSB +: IN_ADDR_W];
    assign src_depth_f = src_data[IN_DEPTH_LSB +: IN_DEPTH_W];
    assign src_pay_f   = src_data[IN_PAYLOAD_LSB +: IN_PAYLOAD_W];

    assign s_valid   = drive_src ? (src_valid && run) : garbage_valid;
    assign src_ready = drive_src && run && s_ready;
    assign s_addr    = drive_src ? AW'(src_addr_f) : garbage_addr;
    assign s_depth   = drive_src ? DW'(src_depth_f) : '0;
    assign s_payload = drive_src ? PW'(src_pay_f) : '1;

    vec_source #(.RB(IN_RB), .ARG("in"), .SALT(0)) src (
        .clk   (clk),
        .rst   (rst),
        .valid (src_valid),
        .ready (src_ready),
        .data  (src_data),
        .done  (src_done)
    );

    // ---- 随机读口 ----
    logic            rd_valid;
    logic [AW-1:0]   rd_addr;
    logic            rd_ack;
    logic            rd_filled;
    logic [DW-1:0]   rd_depth;
    logic [PW-1:0]   rd_payload;

    logic            rdvA;
    logic            rdvB;
    logic            rdvC;
    logic [AW-1:0]   rdaA;
    logic [AW-1:0]   rdaB;
    logic [AW-1:0]   rdaC;

    // ---- 被测模块 ----
    logic            start_clear;
    logic            start_dump;
    logic            busy;

    sru_zbuf #(.AW(AW), .NPIX(NPIX), .DW(DW), .PW(PW)) dut (
        .clk         (clk),
        .rst         (rst),
        .start_clear (start_clear),
        .start_dump  (start_dump),
        .busy        (busy),
        .s_valid     (s_valid),
        .s_ready     (s_ready),
        .s_addr      (s_addr),
        .s_depth     (s_depth),
        .s_payload   (s_payload),
        .s_user      ('0),
        .m_valid     (),
        .m_ready     (1'b0),
        .m_addr      (),
        .m_filled    (),
        .m_depth     (),
        .m_payload   (),
        .m_last      (),
        .rd_valid    (rd_valid),
        .rd_addr     (rd_addr),
        .rd_ack      (rd_ack),
        .rd_filled   (rd_filled),
        .rd_depth    (rd_depth),
        .rd_payload  (rd_payload)
    );

    // ---- 输出缓冲与接收端 ----
    logic              snk_valid;
    logic              snk_ready;
    logic [OUT_RW-1:0] snk_data;
    logic              snk_done;
    longint unsigned   sink_count;

    logic [OUT_RW-1:0] obuf [0:OFIFO-1];
    int                owr;
    int                ord;
    int                ocount;
    longint unsigned   ack_count;

    logic [OUT_RW-1:0] rec;

    always_comb begin
        rec = '0;
        rec[OUT_ADDR_LSB    +: OUT_ADDR_W]    = 32'(rdaC);
        rec[OUT_FILLED_LSB  +: OUT_FILLED_W]  = rd_filled;
        rec[OUT_DEPTH_LSB   +: OUT_DEPTH_W]   = rd_depth;
        rec[OUT_PAYLOAD_LSB +: OUT_PAYLOAD_W] = rd_payload;
    end

    assign snk_valid = (ocount != 0);
    assign snk_data  = obuf[ord];

    vec_sink #(.RB(OUT_RB), .ARG("out"), .SALT(1)) sink (
        .clk   (clk),
        .rst   (rst),
        .valid (snk_valid),
        .ready (snk_ready),
        .data  (snk_data),
        .done  (snk_done),
        .count (sink_count)
    );

    // rd_valid 之后第 3 拍 rd_ack；地址流水线 rdaC 与 rd_ack 同一拍。
    logic rd_pop;

    assign rd_pop = snk_valid && snk_ready;

    always_ff @(posedge clk) begin
        if (rst) begin
            rdvA <= 1'b0;
            rdvB <= 1'b0;
            rdvC <= 1'b0;
            rdaA <= '0;
            rdaB <= '0;
            rdaC <= '0;
            owr  <= 0;
            ord  <= 0;
            ocount <= 0;
            ack_count <= 0;
        end else begin
            rdvA <= rd_valid;
            rdaA <= rd_addr;
            rdvB <= rdvA;
            rdaB <= rdaA;
            rdvC <= rdvB;
            rdaC <= rdaB;

            if (rd_ack != rdvC) begin
                $display("TB_ZBUF_RD_ACK cycle=%0d ack=%0b expect=%0b",
                         cycle, rd_ack, rdvC);
                $fatal(1);
            end
            if (rd_ack && (int'(rdaC) >= NPIX)) begin
                $display("TB_ZBUF_RD_ADDR cycle=%0d addr=%0d", cycle, rdaC);
                $fatal(1);
            end
            if (rd_ack) begin
                ack_count <= ack_count + 1;
                if (ocount == OFIFO) begin
                    $display("TB_ZBUF_RD_OVERFLOW cycle=%0d", cycle);
                    $fatal(1);
                end
                obuf[owr] <= rec;
                owr <= (owr + 1) % OFIFO;
            end
            if (rd_pop) begin
                ord <= (ord + 1) % OFIFO;
            end
            case ({rd_ack, rd_pop})
                2'b10:   ocount <= ocount + 1;
                2'b01:   ocount <= ocount - 1;
                default: ocount <= ocount;
            endcase
        end
    end

    // ---- 随机数：xorshift，种子来自 +seed（与 vec_source / vec_sink 不同盐）----
    function automatic logic [31:0] xs(input logic [31:0] x);
        x = x ^ (x << 13);
        x = x ^ (x >> 17);
        x = x ^ (x << 5);
        return x;
    endfunction

    task automatic wait_busy_high();
        do @(posedge clk); while (!busy);
    endtask

    task automatic wait_busy_low();
        do @(posedge clk); while (busy);
    endtask

    int          seed_arg;
    logic [31:0] rng;
    int          perm [0:NPIX-1];
    int          tmp;
    int          j;
    int          gap;
    int          rd_consec;        // 与前一条背靠背（中间没有空拍）的读条数

    initial begin
        drive_src     = 1'b0;
        run           = 1'b0;
        garbage_valid = 1'b0;
        garbage_addr  = '0;
        start_clear   = 1'b0;
        start_dump    = 1'b0;
        rd_valid      = 1'b0;
        rd_addr       = '0;
        rd_consec     = 0;

        // 0..NPIX-1 的 Fisher-Yates 打乱（只在 TB 里用，固定种子可复现）
        seed_arg = 1;
        void'($value$plusargs("seed=%d", seed_arg));
        rng = 32'(seed_arg) * 32'd2654435761 + 32'd97;
        if (rng == 32'd0) rng = 32'd1;
        for (int i = 0; i < NPIX; i++) perm[i] = i;
        for (int i = NPIX - 1; i > 0; i--) begin
            rng = xs(rng);
            j = int'(rng % 32'(i + 1));
            tmp = perm[i];
            perm[i] = perm[j];
            perm[j] = tmp;
        end

        wait (rst == 1'b0);
        repeat (2) @(posedge clk);

        // 1) 先清一次：存储器没有初值
        start_clear = 1'b1;
        @(posedge clk);
        start_clear = 1'b0;
        wait_busy_high();
        wait_busy_low();

        // 2) 垃圾写：每个像素都写「最小深度」
        garbage_valid = 1'b1;
        for (int a = 0; a < NPIX; a++) begin
            garbage_addr = AW'(a);
            do @(posedge clk); while (!s_ready);
        end
        garbage_valid = 1'b0;
        wait_busy_low();

        // 3) 清空：把垃圾全清掉
        start_clear = 1'b1;
        @(posedge clk);
        start_clear = 1'b0;
        wait_busy_high();
        wait_busy_low();

        // 4) 片段流
        drive_src = 1'b1;
        run       = 1'b1;
        do @(posedge clk); while (!(src_done && !busy));
        run = 1'b0;
        do @(posedge clk); while (busy);

        // 5) 随机读口：打乱的顺序，连续每拍一个，中间随机插 0..2 个空拍。
        //    rd_* 用非阻塞赋值，保证 DUT 在下一个沿才看到请求（延迟固定）。
        for (int i = 0; i < NPIX; i++) begin
            rng = xs(rng);
            gap = int'(rng % 32'd3);
            if ((i > 0) && (gap == 0)) rd_consec = rd_consec + 1;
            repeat (gap) @(posedge clk);
            rd_valid <= 1'b1;
            rd_addr  <= AW'(perm[i]);
            @(posedge clk);
            rd_valid <= 1'b0;
        end

        // 6) 等全部 ack 收完、输出全部送出
        do @(posedge clk); while (!(ack_count == longint'(NPIX) && snk_done && ocount == 0));
        repeat (50) @(posedge clk);
        sink.close();
        if (sink_count != longint'(NPIX)) begin
            $display("TB_ZBUF_RD_COUNT reads=%0d records=%0d", ack_count, sink_count);
            $fatal(1);
        end
        $display("TB_DONE records=%0d reads=%0d consecutive=%0d cycles=%0d",
                 sink_count, ack_count, rd_consec, cycle);
        $finish;
    end

endmodule
`default_nettype wire
