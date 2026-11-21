`default_nettype none
// 贴图采样单元 sru_tex_sample 的测试平台。
//
// 一个参数化公共顶层 tb_tex_sample #(KIND)，文件末尾按用例例化三个顶层
// tb_tex_disp / tb_tex_alpha / tb_tex_color；用例在 tools/rtl/cases_tex_sample.py。
//
// 一路输入流 in（一条记录一次操作，按文件顺序执行）：
//   ld（1 = 装载一个纹素、0 = 采样）、lvl、idx、texel、u、v、user。
//   装载记录：等流水排空（inflight == 0）后把 texel 写进块内行优先下标 idx，
//             ld_valid 一拍，无反压。
//   采样记录：发一次采样请求，握手后 m_user 原样带回。
// 一路输出流 out：user、data（每条采样记录对应一条，顺序相同）。
//
// 装载与采样不同拍：src_ready 在装载记录上只在流水排空时为高；本文件另有一条
// 断言抓两者同拍、以及装载时流水非空。
//
// 复位后测试平台先通过装载口把 64×64 缓冲全写 0（lvl = 6、4096 拍），再开始执行
// 记录：存储器没有上电初值，设计读错块内下标时先得到 0 而不是 X，比较器报的是
// 值不一致，不会被 X 检查提前打断。正常设计只读已装载的 L×L 区域，不受影响。
//
// 随机空拍 / 反压由 vec_source / vec_sink 的 +bp 做（+seed 同）。
// 时钟 / 复位 / 看门狗用 tb_clkrst。记录格式见 tools/rtl/vec.py，
// *_vec.svh 由仿真入口生成。
`include "in_vec.svh"
`include "out_vec.svh"

module tb_tex_sample #(parameter int KIND = 0) ();

    localparam int DW = (KIND == 2) ? 16 : 8;      // 纹素位宽
    localparam int UW = 16;                        // 用户字段宽度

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

    logic          is_load;
    logic [2:0]    rec_lvl;
    logic [11:0]   rec_idx;
    logic [15:0]   rec_texel;
    logic [15:0]   rec_u, rec_v;
    logic [UW-1:0] rec_user;

    assign is_load   = src_data[IN_LD_LSB    +: IN_LD_W];
    assign rec_lvl   = src_data[IN_LVL_LSB   +: IN_LVL_W];
    assign rec_idx   = src_data[IN_IDX_LSB   +: IN_IDX_W];
    assign rec_texel = src_data[IN_TEXEL_LSB +: IN_TEXEL_W];
    assign rec_u     = src_data[IN_U_LSB     +: IN_U_W];
    assign rec_v     = src_data[IN_V_LSB     +: IN_V_W];
    assign rec_user  = src_data[IN_USER_LSB  +: IN_USER_W];

    // ---- 被测模块 ----
    logic          ld_valid;
    logic [2:0]    ld_lvl;
    logic [11:0]   ld_idx;
    logic [DW-1:0] ld_data;
    logic          s_valid, s_ready;
    logic [2:0]    s_lvl;
    logic [15:0]   s_u, s_v;
    logic [UW-1:0] s_user;
    logic          m_valid, m_ready;
    logic [DW-1:0] m_data;
    logic [UW-1:0] m_user;

    // 流水里还有多少条采样没出来：采样握手数减输出握手数。
    int          inflight;
    logic        pipe_empty;

    // 上电后先把 4 个体全写 0（4096 个纹素，lvl = 6，行优先）：存储器没有上电初值
    // （rtl/README 编码约定第 3 条），不先写一遍的话，设计读错块内下标时会读到 X，
    // 比较器只能看到 VEC_SINK_X 而不是值不一致。正常设计只读已装载的 L×L 区域，
    // 这次清零不影响它的结果。
    logic        init_done;
    logic [11:0] init_idx;

    always_ff @(posedge clk) begin
        if (rst) begin
            init_done <= 1'b0;
            init_idx  <= 12'd0;
        end else if (!init_done) begin
            init_idx <= init_idx + 12'd1;
            if (init_idx == 12'd4095) init_done <= 1'b1;
        end
    end

    assign pipe_empty = (inflight == 0);
    assign ld_valid   = !init_done || (src_valid && is_load && pipe_empty);
    assign s_valid    = src_valid && !is_load && init_done;
    // 装载记录只在流水排空时从源取走；采样记录与 DUT 的 s_ready 同步取走。
    assign src_ready  = init_done && src_valid && (is_load ? pipe_empty : s_ready);

    assign ld_lvl  = init_done ? rec_lvl : 3'd6;
    assign ld_idx  = init_done ? rec_idx : init_idx;
    assign ld_data = init_done ? DW'(rec_texel) : '0;
    assign s_lvl   = rec_lvl;
    assign s_u     = rec_u;
    assign s_v     = rec_v;
    assign s_user  = rec_user;

    sru_tex_sample #(.KIND(KIND), .UW(UW)) dut (
        .clk      (clk),
        .rst_n    (~rst),
        .ld_valid (ld_valid),
        .ld_lvl   (ld_lvl),
        .ld_idx   (ld_idx),
        .ld_data  (ld_data),
        .s_valid  (s_valid),
        .s_ready  (s_ready),
        .s_lvl    (s_lvl),
        .s_u      (s_u),
        .s_v      (s_v),
        .s_user   (s_user),
        .m_valid  (m_valid),
        .m_ready  (m_ready),
        .m_data   (m_data),
        .m_user   (m_user)
    );

    always_ff @(posedge clk) begin
        if (rst) begin
            inflight <= 0;
        end else begin
            inflight <= inflight
                        + ((s_valid && s_ready) ? 1 : 0)
                        - ((m_valid && m_ready) ? 1 : 0);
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
        snk_data[OUT_USER_LSB +: OUT_USER_W] = m_user;
        snk_data[OUT_DATA_LSB +: OUT_DATA_W] = OUT_DATA_W'(m_data);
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

    // ---- 统计与断言 ----
    longint unsigned n_samples;
    longint unsigned n_loads;

    always_ff @(posedge clk) begin
        if (rst) begin
            n_samples <= 0;
            n_loads   <= 0;
        end else begin
            if (s_valid && s_ready) n_samples <= n_samples + 1;
            if (ld_valid && init_done) n_loads <= n_loads + 1;
        end
    end

    // 装载与采样不同拍；装载只能在流水排空时发生（上层契约）。
    always_ff @(posedge clk) begin
        if (!rst && init_done) begin
            if (ld_valid && s_valid && s_ready) begin
                $display("TB_TEX_BOTH 装载与采样同拍");
                $fatal(1);
            end
            if (ld_valid && !pipe_empty) begin
                $display("TB_TEX_LOAD_BUSY inflight=%0d", inflight);
                $fatal(1);
            end
        end
    end

    initial begin
        wait (rst == 1'b0);
        repeat (2) @(posedge clk);
        // 源读完、流水排空、最后一条输出也交出去。
        do @(posedge clk); while (!(src_done && pipe_empty && !m_valid));
        repeat (10) @(posedge clk);
        sink.close();
        $display("TB_STAT samples=%0d loads=%0d", n_samples, n_loads);
        $display("TB_DONE records=%0d samples=%0d loads=%0d cycles=%0d",
                 sink_count, n_samples, n_loads, cycle);
        $finish;
    end

endmodule

// 位移：8 位纹素、Q16 权重。
module tb_tex_disp ();
    tb_tex_sample #(.KIND(0)) u_core ();
endmodule

// alpha：8 位纹素、Q8 权重。
module tb_tex_alpha ();
    tb_tex_sample #(.KIND(1)) u_core ();
endmodule

// 颜色：RGB565 纹素、Q8 权重。
module tb_tex_color ();
    tb_tex_sample #(.KIND(2)) u_core ();
endmodule

`default_nettype wire
