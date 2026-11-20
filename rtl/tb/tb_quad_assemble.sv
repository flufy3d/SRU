`default_nettype none
// 微四边形组装单元 `sru_quad_assemble` 的测试平台顶层。
//
// 一路输入流 in：每个顶点一条（子片内行 j 外层、列 i 内层）。
//   sub 20、ku 3、kv 3、su 4、sv 4、iu 8、iv 8、ju 5、jv 5、dvalid 1（都无符号），
//   px_sub / py_sub 是 64 位有符号 Q4，d_q 是 40 位有符号。DUT 的 tag = sub。
// 一路输出流 out：每个微四边形一条。
//   sub 20、local 12、keep 1（无符号），x0..x3 / y0..y3 是 20 位有符号，
//   d0..d3 / u0..u3 / v0..v3 是 32 位有符号。
// 记录格式见 tools/rtl/vec.py，*_vec.svh 由仿真入口生成。
//
// 20 位有符号字段在记录里占 3 个字节（高位补符号位，与 vec.py 的符号扩展一致），
// 32 位字段正好 4 个字节，不足一字节的字段在字节槽里右对齐。
//
// 结束条件：源与接收端都 done 之后再等 200 拍，关输出文件；先查粘滞的 err_range
// （keep 为真但角点坐标超出 20 位有符号范围是数据错误），再打印 TB_DONE。

`include "in_vec.svh"
`include "out_vec.svh"

module tb_quad_assemble;

    localparam int TW = 32;
    localparam int XW = 20;

    logic              clk;
    logic              rst;
    longint unsigned   cycle;

    // in 流
    logic              src_valid;
    logic              src_ready;
    logic [IN_RW-1:0]  src_data;
    logic              src_done;

    // out 流
    logic              snk_valid;
    logic              snk_ready;
    logic [OUT_RW-1:0] snk_data;
    logic              snk_done;
    longint unsigned   sink_count;

    // DUT 端口
    logic              s_valid;
    logic              s_ready;
    logic [TW-1:0]     s_tag;
    logic [2:0]        s_ku;
    logic [2:0]        s_kv;
    logic [3:0]        s_su;
    logic [3:0]        s_sv;
    logic [7:0]        s_iu;
    logic [7:0]        s_iv;
    logic [4:0]        s_ju;
    logic [4:0]        s_jv;
    logic signed [63:0] s_px_sub;
    logic signed [63:0] s_py_sub;
    logic signed [39:0] s_d_q;
    logic              s_dvalid;

    logic              m_valid;
    logic              m_ready;
    logic [TW-1:0]     m_tag;
    logic [7:0]        m_local;
    logic              m_keep;
    logic [4*XW-1:0]   m_x;
    logic [4*XW-1:0]   m_y;
    logic [4*32-1:0]   m_d;
    logic [4*32-1:0]   m_u;
    logic [4*32-1:0]   m_v;
    logic              m_slast;
    logic              err_range;
    longint unsigned   slast_count;

    tb_clkrst u_clkrst (
        .clk   (clk),
        .rst   (rst),
        .cycle (cycle)
    );

    // ---- 顶点流：一条记录一个顶点 ----
    vec_source #(.RB(IN_RB), .ARG("in"), .SALT(0)) src (
        .clk   (clk),
        .rst   (rst),
        .valid (src_valid),
        .ready (src_ready),
        .data  (src_data),
        .done  (src_done)
    );

    assign s_valid   = src_valid;
    assign src_ready = s_ready;

    assign s_tag    = {12'd0, src_data[IN_SUB_LSB +: 20]};
    assign s_ku     = src_data[IN_KU_LSB     +: 3];
    assign s_kv     = src_data[IN_KV_LSB     +: 3];
    assign s_su     = src_data[IN_SU_LSB     +: 4];
    assign s_sv     = src_data[IN_SV_LSB     +: 4];
    assign s_iu     = src_data[IN_IU_LSB     +: 8];
    assign s_iv     = src_data[IN_IV_LSB     +: 8];
    assign s_ju     = src_data[IN_JU_LSB     +: 5];
    assign s_jv     = src_data[IN_JV_LSB     +: 5];
    assign s_dvalid = src_data[IN_DVALID_LSB +: 1];
    assign s_px_sub = src_data[IN_PX_SUB_LSB +: 64];
    assign s_py_sub = src_data[IN_PY_SUB_LSB +: 64];
    assign s_d_q    = src_data[IN_D_Q_LSB    +: 40];

    sru_quad_assemble #(.TW(TW), .XW(XW)) dut (
        .clk      (clk),
        .rst      (rst),
        .s_valid  (s_valid),
        .s_ready  (s_ready),
        .s_tag    (s_tag),
        .s_ku     (s_ku),
        .s_kv     (s_kv),
        .s_su     (s_su),
        .s_sv     (s_sv),
        .s_iu     (s_iu),
        .s_iv     (s_iv),
        .s_ju     (s_ju),
        .s_jv     (s_jv),
        .s_px_sub (s_px_sub),
        .s_py_sub (s_py_sub),
        .s_d_q    (s_d_q),
        .s_dvalid (s_dvalid),
        .s_ext    ('0),
        .m_valid  (m_valid),
        .m_ready  (m_ready),
        .m_tag    (m_tag),
        .m_local  (m_local),
        .m_keep   (m_keep),
        .m_x      (m_x),
        .m_y      (m_y),
        .m_d      (m_d),
        .m_u      (m_u),
        .m_v      (m_v),
        .m_ext    (),
        .m_slast  (m_slast),
        .err_range(err_range)
    );

    // ---- 输出记录：sub(20) local(12) keep(1) x0..x3 y0..y3 (20 有符号) d/u/v (32 有符号) ----
    // 20 位字段占 3 个字节，高 4 位补符号位；32 位字段按位原样写。
    always_comb begin
        snk_data = '0;
        snk_data[OUT_SUB_LSB   +: 24] = {4'd0, m_tag[19:0]};
        snk_data[OUT_LOCAL_LSB +: 16] = {4'd0, m_local};
        snk_data[OUT_KEEP_LSB  +: 8]  = {7'd0, m_keep};
        snk_data[OUT_X0_LSB    +: 24] = {{4{m_x[19]}},   m_x[19:0]};
        snk_data[OUT_X1_LSB    +: 24] = {{4{m_x[39]}},   m_x[39:20]};
        snk_data[OUT_X2_LSB    +: 24] = {{4{m_x[59]}},   m_x[59:40]};
        snk_data[OUT_X3_LSB    +: 24] = {{4{m_x[79]}},   m_x[79:60]};
        snk_data[OUT_Y0_LSB    +: 24] = {{4{m_y[19]}},   m_y[19:0]};
        snk_data[OUT_Y1_LSB    +: 24] = {{4{m_y[39]}},   m_y[39:20]};
        snk_data[OUT_Y2_LSB    +: 24] = {{4{m_y[59]}},   m_y[59:40]};
        snk_data[OUT_Y3_LSB    +: 24] = {{4{m_y[79]}},   m_y[79:60]};
        snk_data[OUT_D0_LSB    +: 32] = m_d[31:0];
        snk_data[OUT_D1_LSB    +: 32] = m_d[63:32];
        snk_data[OUT_D2_LSB    +: 32] = m_d[95:64];
        snk_data[OUT_D3_LSB    +: 32] = m_d[127:96];
        snk_data[OUT_U0_LSB    +: 32] = m_u[31:0];
        snk_data[OUT_U1_LSB    +: 32] = m_u[63:32];
        snk_data[OUT_U2_LSB    +: 32] = m_u[95:64];
        snk_data[OUT_U3_LSB    +: 32] = m_u[127:96];
        snk_data[OUT_V0_LSB    +: 32] = m_v[31:0];
        snk_data[OUT_V1_LSB    +: 32] = m_v[63:32];
        snk_data[OUT_V2_LSB    +: 32] = m_v[95:64];
        snk_data[OUT_V3_LSB    +: 32] = m_v[127:96];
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

    // 每个子片恰好一个 m_slast（只统计；它不在 out 流的字段里）。
    always_ff @(posedge clk) begin
        if (rst) begin
            slast_count <= 0;
        end else if (m_valid && m_ready && m_slast) begin
            slast_count <= slast_count + 1;
        end
    end

    initial begin
        wait (src_done && snk_done);
        repeat (200) @(posedge clk);
        sink.close();
        if (err_range) begin
            $display("TB_RANGE_ERR");
            $fatal(1);
        end
        $display("TB_STAT slasts=%0d", slast_count);
        $display("TB_DONE records=%0d cycles=%0d", sink_count, cycle);
        $finish;
    end

endmodule
`default_nettype wire
