`default_nettype none
// 位移来源选择单元 sru_disp_select 的测试平台顶层。
//
// 一条混合输入流 in：`kind = 0` 是记录装载（`rec_half` 选低 / 高 64 字节，
// `rec_data` 是 512 位数据），`kind = 1` 是顶点（vu / vv / code / step / user）。
// 装载记录遇到时先等流水排空（accepted == consumed 且 !m_valid），再拉一拍
// rec_we；顶点记录直接走 valid/ready。输出流 out 只有顶点结果（code / step / user），
// 顺序与输入相同。记录格式与位宽见 tools/rtl/vec.py，*_vec.svh 由仿真入口生成。
//
// 随机空拍 / 反压由 vec_source / vec_sink 的 +bp 做（+seed 同）；时钟、复位、
// 看门狗用 tb_clkrst。
`include "in_vec.svh"
`include "out_vec.svh"

module tb_disp_select;

    logic            clk;
    logic            rst;
    longint unsigned cycle;

    tb_clkrst u_clkrst (
        .clk   (clk),
        .rst   (rst),
        .cycle (cycle)
    );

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

    logic        is_vertex;
    logic        rec_half;
    logic [511:0] rec_data;
    logic [16:0] s_vu, s_vv;
    logic [7:0]  s_code;
    logic signed [7:0] s_step;
    logic [7:0]  s_user;

    assign is_vertex = src_data[IN_KIND_LSB +: IN_KIND_W];
    assign rec_half  = src_data[IN_REC_HALF_LSB +: IN_REC_HALF_W];
    assign rec_data  = src_data[IN_REC_DATA_LSB +: IN_REC_DATA_W];
    assign s_vu      = src_data[IN_VU_LSB +: IN_VU_W];
    assign s_vv      = src_data[IN_VV_LSB +: IN_VV_W];
    assign s_code    = src_data[IN_CODE_LSB +: IN_CODE_W];
    assign s_step    = src_data[IN_STEP_LSB +: IN_STEP_W];
    assign s_user    = src_data[IN_USER_LSB +: IN_USER_W];

    // ---- 被测模块 ----
    logic                 m_valid, m_ready;
    logic [7:0]           m_code;
    logic signed [7:0]    m_step;
    logic [7:0]           m_user;

    logic                 rec_we;
    logic                 s_valid;
    logic                 s_ready;
    logic                 load_now;

    sru_disp_select #(.SW(8), .UW(8)) dut (
        .clk      (clk),
        .rst      (rst),
        .rec_we   (rec_we),
        .rec_half (rec_half),
        .rec_data (rec_data),
        .s_valid  (s_valid),
        .s_ready  (s_ready),
        .s_vu     (s_vu),
        .s_vv     (s_vv),
        .s_code   (s_code),
        .s_step   (s_step),
        .s_user   (s_user),
        .m_valid  (m_valid),
        .m_ready  (m_ready),
        .m_code   (m_code),
        .m_step   (m_step),
        .m_user   (m_user)
    );

    // ---- 装载记录与顶点流的调度 ----
    // 流水里还有顶点（accepted != consumed）或输出有效时不能装载记录。
    longint unsigned accepted;
    longint unsigned consumed;

    assign load_now = src_valid && !is_vertex && (accepted == consumed) && !m_valid;
    assign rec_we   = load_now;
    assign s_valid  = src_valid && is_vertex;
    assign src_ready = is_vertex ? s_ready : load_now;

    always_ff @(posedge clk) begin
        if (rst) begin
            accepted <= 0;
            consumed <= 0;
        end else begin
            if (s_valid && s_ready) accepted <= accepted + 1;
            if (m_valid && m_ready) consumed <= consumed + 1;
            if (rec_we && s_valid) begin
                $display("TB_DISP_SELECT_BAD_LOAD cycle=%0d", cycle);
                $fatal(1);
            end
        end
    end

    // ---- 输出流 ----
    logic              snk_valid;
    logic              snk_ready;
    logic [OUT_RW-1:0] snk_data;
    logic              snk_done;
    longint unsigned   sink_count;

    always_comb begin
        snk_data = '0;
        snk_data[OUT_CODE_LSB +: OUT_CODE_W] = m_code;
        snk_data[OUT_STEP_LSB +: OUT_STEP_W] = m_step;
        snk_data[OUT_USER_LSB +: OUT_USER_W] = m_user;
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

    initial begin
        wait (rst == 1'b0);
        repeat (2) @(posedge clk);
        do @(posedge clk);
        while (!(src_done && snk_done && !m_valid && (accepted == consumed)));
        repeat (10) @(posedge clk);
        sink.close();
        $display("TB_DONE records=%0d cycles=%0d", sink_count, cycle);
        $finish;
    end

endmodule
`default_nettype wire
