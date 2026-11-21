`default_nettype none
// 两项深度的 valid/ready 寄存器片（skid buffer）。
//
// s_ready、m_valid、m_data 都是寄存器输出，不组合依赖对端的握手信号：
//   - s_ready=1 表示输入级可以接收一条；
//   - s_ready=0 表示上一条输入已经存进 skid_data，等下游取走。
// 下游一直 ready 时每拍通过一条；下游停顿时最多再存一条，不丢、不重、不乱序。
// 复位同步、高有效（rst），没有上电初值。
module sru_stream_reg #(parameter int W = 32) (
    input  wire logic         clk,
    input  wire logic         rst,
    input  wire logic         s_valid,
    output logic         s_ready,
    input  wire logic [W-1:0] s_data,
    output logic         m_valid,
    input  wire logic         m_ready,
    output logic [W-1:0] m_data
);

    logic [W-1:0] skid_data;

    always_ff @(posedge clk) begin
        if (rst) begin
            s_ready   <= 1'b1;
            m_valid   <= 1'b0;
            m_data    <= '0;
            skid_data <= '0;
        end else if (s_ready) begin
            // 输入级可以接收：s_ready 为 1 时 skid 一定是空的。
            if (s_valid) begin
                if (!m_valid || m_ready) begin
                    // 输出级本拍空出（或本来就空），新数据直接进输出级。
                    m_valid <= 1'b1;
                    m_data  <= s_data;
                end else begin
                    // 下游不动：新数据进 skid，撤 s_ready（两项深度到此为止）。
                    skid_data <= s_data;
                    s_ready   <= 1'b0;
                end
            end else if (m_ready) begin
                // 没有新数据，输出级的旧数据被取走。
                m_valid <= 1'b0;
            end
        end else begin
            // skid 里有数据，等下游取走；取走的同时恢复接收。
            if (m_ready) begin
                m_valid <= 1'b1;
                m_data  <= skid_data;
                s_ready <= 1'b1;
            end
        end
    end

endmodule
`default_nettype wire
