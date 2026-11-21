`default_nettype none
// DDR 读口仲裁：N 个主端口（顶点位移级、各路填充的颜色级）共用一个读口。
//
// 读口协议（与 sru_tex_loader 的 rd_cmd_* / rd_dat_* 相同）：命令 valid/ready（字地址 + 字数减 1），
// 数据按命令的先后顺序回来，每个突发最后一个字带 last。
//
// 做法：
//   - 命令：轮转优先级，从上一次被授予的主端口的下一个开始找第一个 valid 的；授予的同时把主端口号
//     压进一个顺序 FIFO（深度 QD）。FIFO 满时不授予。下游的命令口前有一级寄存器，
//     所以 s_cmd_ready 不组合依赖 m_cmd_ready。
//   - 数据：按顺序 FIFO 队头的主端口号把数据口接过去；最后一个字握手时弹出。
//
// 每条命令多 1 拍（命令寄存器）；数据不加拍。同步高有效复位；valid 不组合依赖同一通道的 ready。

module sru_rd_arb #(
    parameter int N  = 2,
    parameter int QD = 8
) (
    input  wire logic              clk,
    input  wire logic              rst,
    // 主端口一侧（N 个，按下标拼在一起）
    input  wire logic [N-1:0]      s_cmd_valid,
    output logic [N-1:0]           s_cmd_ready,
    input  wire logic [N*25-1:0]   s_cmd_addr,
    input  wire logic [N*7-1:0]    s_cmd_len,
    output logic [N-1:0]           s_dat_valid,
    input  wire logic [N-1:0]      s_dat_ready,
    output logic [511:0]           s_dat_data,      // 广播给所有主端口，valid 只给一个
    output logic                   s_dat_last,
    // 读口一侧
    output logic                   m_cmd_valid,
    input  wire logic              m_cmd_ready,
    output logic [24:0]            m_cmd_addr,
    output logic [6:0]             m_cmd_len,
    input  wire logic              m_dat_valid,
    output logic                   m_dat_ready,
    input  wire logic [511:0]      m_dat_data,
    input  wire logic              m_dat_last
);

    localparam int IW = (N > 1) ? $clog2(N) : 1;
    localparam int QW = $clog2(QD);

    logic [IW-1:0]  last_gnt;
    logic [IW-1:0]  q_mem [0:QD-1];
    logic [QW-1:0]  q_wp, q_rp;
    logic [QW:0]    q_cnt;

    logic           c_valid;
    logic [24:0]    c_addr;
    logic [6:0]     c_len;

    // 轮转：从 last_gnt + 1 起找第一个 valid
    logic           pick_any;
    logic [IW-1:0]  pick;
    always_comb begin
        pick_any = 1'b0;
        pick     = '0;
        for (int k = N; k >= 1; k--) begin
            automatic int idx = (int'(last_gnt) + k) % N;
            if (s_cmd_valid[idx]) begin
                pick_any = 1'b1;
                pick     = IW'(idx);
            end
        end
    end

    wire logic can_take = (!c_valid || m_cmd_ready) && (q_cnt != (QW+1)'(QD));
    wire logic take     = can_take && pick_any;

    always_comb begin
        s_cmd_ready = '0;
        if (take)
            s_cmd_ready[pick] = 1'b1;
    end

    wire logic [IW-1:0] head = q_mem[q_rp];
    wire logic          q_ne = (q_cnt != '0);
    wire logic          pop  = q_ne && m_dat_valid && m_dat_ready && m_dat_last;

    always_comb begin
        s_dat_valid = '0;
        if (q_ne)
            s_dat_valid[head] = m_dat_valid;
    end
    assign m_dat_ready = q_ne && s_dat_ready[head];
    assign s_dat_data  = m_dat_data;
    assign s_dat_last  = m_dat_last;

    assign m_cmd_valid = c_valid;
    assign m_cmd_addr  = c_addr;
    assign m_cmd_len   = c_len;

    always_ff @(posedge clk) begin
        if (rst) begin
            last_gnt <= IW'(N - 1);
            q_wp     <= '0;
            q_rp     <= '0;
            q_cnt    <= '0;
            c_valid  <= 1'b0;
        end else begin
            if (c_valid && m_cmd_ready)
                c_valid <= 1'b0;
            if (take) begin
                c_valid     <= 1'b1;
                c_addr      <= s_cmd_addr[pick * 25 +: 25];
                c_len       <= s_cmd_len[pick * 7 +: 7];
                last_gnt    <= pick;
                q_mem[q_wp] <= pick;
                q_wp        <= (q_wp == QW'(QD - 1)) ? '0 : q_wp + QW'(1);
            end
            if (pop)
                q_rp <= (q_rp == QW'(QD - 1)) ? '0 : q_rp + QW'(1);
            q_cnt <= q_cnt + (take ? (QW+1)'(1) : '0) - (pop ? (QW+1)'(1) : '0);
        end
    end

endmodule
`default_nettype wire
