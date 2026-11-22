`default_nettype none
// N 个主端口共用一个 DDR 命令口的仲裁器（z-buffer 拆分单元的 512 位命令 / 读数据口）。
//
// 主端口的协议与 `sru_zbuf_split` 的 DDR 口相同：命令 valid/ready，读命令的数据按
// 命令顺序返回、不能反压（每条读命令恰好一个 512 位字）；同一主端口上的命令按握手
// 顺序生效。写命令带 64 位字节使能。
//
// 做法：
//   - 命令：轮转优先级，从上一次被授予的主端口的下一个开始找第一个 valid 的。
//     授予时把命令（write / addr / wdata / be）锁进一级寄存器再送下游，所以 512 位
//     的选择与仲裁判断不在同一拍的组合路径上。命令寄存器空（或下游本拍收下）时
//     才授予下一条；下游反压时寄存器保持，主端口侧的 s_d_ready 也保持低。
//   - 顺序：每条读命令被授予时把主端口号压进顺序 FIFO（深度 QD）；读数据回来时
//     按 FIFO 队头把 valid 交给对应的主端口，数据广播给所有主端口。读数据不能
//     反压，所以每来一个字就弹出一项。FIFO 满时暂时不授予任何命令（写也要等），
//     等读数据回来腾出位置；真的溢出由仿真断言抓。
//   - 同一主端口的命令保持顺序：每个主端口一次只有一条命令在手上，仲裁器只在
//     命令寄存器能收下时授予，已经授予的命令一定先于同一主端口后来的命令送下游。
//   - N = 1 时直通（不经过命令寄存器与顺序 FIFO），与 `sru_zbuf_split` 单独使用时
//     逐拍相同。
//
// 同步高有效复位；valid 不组合依赖同一通道的 ready；没有乘法器。
module sru_ddr_arb #(
    parameter int N   = 2,           // 主端口数
    parameter int QD  = 16,          // 读命令顺序 FIFO 深度
    parameter int DAW = 26           // DDR 字地址位宽
) (
    input  wire logic              clk,
    input  wire logic              rst,
    // 主端口一侧（N 个，按下标拼在一起）
    input  wire logic [N-1:0]      s_d_valid,
    output logic [N-1:0]           s_d_ready,
    input  wire logic [N-1:0]      s_d_write,
    input  wire logic [N*DAW-1:0]  s_d_addr,
    input  wire logic [N*512-1:0]  s_d_wdata,
    input  wire logic [N*64-1:0]   s_d_be,
    output logic [N-1:0]           s_d_rvalid,
    output logic [511:0]           s_d_rdata,       // 广播给所有主端口，valid 只给一个
    // DDR 命令口一侧
    output logic                   m_d_valid,
    input  wire logic              m_d_ready,
    output logic                   m_d_write,
    output logic [DAW-1:0]         m_d_addr,
    output logic [511:0]           m_d_wdata,
    output logic [63:0]            m_d_be,
    input  wire logic              m_d_rvalid,
    input  wire logic [511:0]      m_d_rdata
);

    generate
        if (N == 1) begin : g_direct
            // 单主端口：直通，命令与数据都不加拍。
            assign s_d_ready[0] = m_d_ready;
            assign m_d_valid    = s_d_valid[0];
            assign m_d_write    = s_d_write[0];
            assign m_d_addr     = s_d_addr[0 +: DAW];
            assign m_d_wdata    = s_d_wdata[0 +: 512];
            assign m_d_be       = s_d_be[0 +: 64];
            assign s_d_rvalid[0] = m_d_rvalid;
            assign s_d_rdata     = m_d_rdata;
        end else begin : g_arb
            localparam int IW = $clog2(N);
            localparam int QW = (QD <= 1) ? 1 : $clog2(QD);
            localparam int QC = $clog2(QD + 1);

            // -------------------------------------------------------- 轮转选择
            logic [IW-1:0] last_gnt;
            logic          pick_any;
            logic [IW-1:0] pick;

            always_comb begin
                pick_any = 1'b0;
                pick     = '0;
                for (int k = N; k >= 1; k--) begin
                    automatic int idx = (int'(last_gnt) + k) % N;
                    if (s_d_valid[idx]) begin
                        pick_any = 1'b1;
                        pick     = IW'(idx);
                    end
                end
            end

            // -------------------------------------------------------- 命令寄存器
            logic           c_valid;
            logic [IW-1:0]  c_sel;
            logic           c_write;
            logic [DAW-1:0] c_addr;
            logic [511:0]   c_wdata;
            logic [63:0]    c_be;

            // 顺序 FIFO
            logic [IW-1:0] q_mem [0:QD-1];
            logic [QW-1:0] q_wp, q_rp;
            logic [QC-1:0] q_cnt;

            wire logic q_full = (q_cnt == QC'(QD));
            // 命令寄存器能收下（空或本拍被下游收走）且顺序 FIFO 还有空位。
            wire logic can_take = (!c_valid || m_d_ready) && !q_full;
            wire logic take     = can_take && pick_any;
            wire logic pop      = m_d_rvalid;

            always_comb begin
                s_d_ready = '0;
                if (take) begin
                    s_d_ready[pick] = 1'b1;
                end
            end

            always_ff @(posedge clk) begin
                if (rst) begin
                    last_gnt <= IW'(N - 1);
                    c_valid  <= 1'b0;
                    c_sel    <= '0;
                    c_write  <= 1'b0;
                    c_addr   <= '0;
                    c_wdata  <= '0;
                    c_be     <= '0;
                    q_wp     <= '0;
                    q_rp     <= '0;
                    q_cnt    <= '0;
                end else begin
                    if (c_valid && m_d_ready) begin
                        c_valid <= 1'b0;
                    end
                    if (take) begin
                        c_valid <= 1'b1;
                        c_sel   <= pick;
                        c_write <= s_d_write[pick];
                        c_addr  <= s_d_addr[pick*DAW +: DAW];
                        c_wdata <= s_d_wdata[pick*512 +: 512];
                        c_be    <= s_d_be[pick*64 +: 64];
                        last_gnt <= pick;
                        if (!s_d_write[pick]) begin
                            q_mem[q_wp] <= pick;
                            q_wp        <= (q_wp == QW'(QD - 1)) ? '0 : q_wp + QW'(1);
                        end
                    end
                    if (pop) begin
                        q_rp <= (q_rp == QW'(QD - 1)) ? '0 : q_rp + QW'(1);
                    end
                    q_cnt <= q_cnt + (take && !s_d_write[pick] ? QC'(1) : '0)
                                   - (pop ? QC'(1) : '0);
                end
            end

            // -------------------------------------------------------- 下游命令口
            assign m_d_valid = c_valid;
            assign m_d_write = c_write;
            assign m_d_addr  = c_addr;
            assign m_d_wdata = c_wdata;
            assign m_d_be    = c_be;

            // -------------------------------------------------------- 读数据分发
            wire logic [IW-1:0] head = q_mem[q_rp];
            wire logic          q_ne = (q_cnt != '0);

            always_comb begin
                s_d_rvalid = '0;
                if (q_ne) begin
                    s_d_rvalid[head] = m_d_rvalid;
                end
            end
            assign s_d_rdata = m_d_rdata;

            // -------------------------------------------------------- 仿真断言
            // synthesis translate_off
            always_ff @(posedge clk) begin
                if (!rst) begin
                    if (m_d_rvalid && !q_ne) begin
                        $display("DDR_ARB_RDATA_UNEXPECTED");
                        $fatal(1);
                    end
                    if (take && !s_d_write[pick] && q_full) begin
                        $display("DDR_ARB_RQ_OVF n=%0d", N);
                        $fatal(1);
                    end
                end
            end
            // synthesis translate_on
        end
    endgenerate

endmodule
`default_nettype wire
