`default_nettype none
// z-buffer 读-改-写单元：每像素存 (有效位, Q16 深度, 64 位 G-buffer 字)，
// 新片段按 (深度, 载荷) 字典序无符号比较，小者留下。与写入顺序无关：
// 每个像素最终留下的就是全部写入里 (深度, 载荷) 最小的那一个。
// 规则见 docs/spec/gbuffer-v0.md「裁决规则」、sru/core/zbuffer.py。
//
// 存储器：一块 NPIX x (1 + DW + PW) 位，按 Intel 推荐模板写成简单的双口
// （一个同步写口、一个同步读口，没有初值、不写 initial、不写 $readmemh）。
// 读延迟 2 拍 = 读地址先打一拍（ra_q），读数据再打一拍（rd_q）：
//   always_ff: ra_q <= 地址;
//   always_ff: rd_q <= mem[ra_q];
// 不依赖器件读写同址行为：读到旧值 / 新值都不影响结果，见下面的前递。
//
// 片段流水线（II = 1，每拍收一个片段，s_ready 只在清空 / 读出期间为 0）：
//   第 t   拍：握手，ra_q <= s_addr，片段进 S1；
//   第 t+1 拍：S1（地址已在存储器读口上）；
//   第 t+2 拍：S2，rd_q 是本片段的「存储器旧值」，与前递值比较后定出赢家；
//   第 t+3 拍：S3，赢家（有效位 1 + 深度 + 载荷）驱动写口，在本拍末尾写入。
// 所以一次写入从握手到落盘隔 3 拍。
//
// 前递（2 级）：
//   第 t+2 拍比较时，存储器读数据是第 t+2 个时钟沿采样的，只包含第 t+3 拍
//   以前已经落盘的写入（即 ≤ t-3 的片段）。还没进存储器的只有两个：
//     - S3 里第 t-1 个片段的结果（比较结果已出、本拍末尾才写回），
//     - 影子寄存器里第 t-2 个片段的结果（它刚在第 t+2 个时钟沿写入，与本拍
//       的读数据采样是同一个沿，所以读数据里还是旧值）。
//   这两级覆盖了全部在途片段：更早的（≤ t-3）已经落盘、读数据里就有。
//   每个前递项存的是「到它为止的字典序最小值」（逐级递推），所以同一地址时
//   取最新的匹配项即可，S3 优先于影子寄存器。连续任意多拍写同一像素都正确。
//   清空 / 读出期间（state != ST_IDLE）把影子寄存器的有效位清掉，避免上一轮
//   的残留值参与下一轮的第一次比较。
//
// 清空：start_clear 后等流水线排空，再逐地址写全 0（NPIX 拍），期间 s_ready = 0。
// 读出：start_dump 后等流水线排空，再逐地址读（读延迟 2 拍），经 m_* 按
//   valid/ready 送出；m_addr 严格递增、m_last 标最后一个像素。下游可反压。
// 空像素（有效位 0）的 m_filled = 0、m_depth = m_payload = 0。
//
// 随机读口：与片段流、读出共用存储器的那一个读口（存储器仍然只有一个读口、
// 一个写口）。rd_valid 是单拍输入，只许在 busy = 0 且没有片段在送的时候给
// （调用方保证）。rd_valid 之后固定第 3 拍 rd_ack = 1，rd_filled / rd_depth /
// rd_payload 在那一拍有效；可以连续每拍给一个地址（II = 1）。空像素读出
// rd_filled = 0、rd_depth = rd_payload = 0。
//   第 t   拍：rd_valid，锁存 rd_addr（ra_q）；
//   第 t+1 拍：地址在存储器读口上；
//   第 t+2 拍：rd_q 是该地址的数据；
//   第 t+3 拍：rd_ack = 1，输出寄存器是 rd_q 的内容。
// 随机读与片段流共用 ra_q / rd_q：rd_req 只在 state == ST_IDLE、流水线空、
// 且本拍没有片段握手时发出，所以片段流的时序与原来逐拍相同（rd_valid = 0
// 时 ra_q 的行为不变）。
//
// 写入被接受事件（给 Hi-Z 块表用，不影响本单元的行为与时序）：
//   s_user 是随片段走的附带数据（位宽 UW），赢的那一条随事件送出。S3 那拍出现
//   一个片段赢了的单拍事件：acc_valid = 1，acc_depth / acc_user 是赢的片段的深度
//   与附带数据，acc_first = 该像素原来是空的（已算上前递：连续两拍写同一个空像素，
//   只有第一条的 acc_first 为 1）。输掉的片段不发事件。事件与写口同拍（下一个沿
//   落盘）。
//
// 同步高有效复位；没有上电初值；valid 拉高后保持到握手、数据不变；
// valid 不组合依赖 ready；不用乘法器。

module sru_zbuf #(
    parameter int AW   = 19,          // 地址位宽
    parameter int NPIX = 480000,      // 像素数（<= 2^AW）
    parameter int DW   = 28,          // 深度位宽（无符号 Q16）
    parameter int PW   = 64,          // 载荷位宽（G-buffer 字）
    parameter int UW   = 1            // 附带数据位宽（s_user / acc_user）
) (
    input  wire logic            clk,
    input  wire logic            rst,
    // 控制：单拍脉冲
    input  wire logic            start_clear,   // 开始清空；清空期间 s_ready = 0
    input  wire logic            start_dump,    // 开始读出；调用方保证写入流已停、流水线已空
    output logic                 busy,          // 正在清空或读出，或流水线里还有写入没落盘
    // 片段流
    input  wire logic            s_valid,
    output logic                 s_ready,
    input  wire logic [AW-1:0]   s_addr,
    input  wire logic [DW-1:0]   s_depth,
    input  wire logic [PW-1:0]   s_payload,
    input  wire logic [UW-1:0]   s_user,        // 随片段走的附带数据（原样带回 acc_user）
    // 写入被接受事件：单拍，跟赢的片段在写口那一拍
    output logic                 acc_valid,     // 有一个片段赢了（它将被写进存储器）
    output logic                 acc_first,     // 这个像素原来是空的（已算前递）
    output logic [DW-1:0]        acc_depth,     // 赢的片段的深度
    output logic [UW-1:0]        acc_user,      // 赢的片段的 s_user
    // 读出流：每个像素一条，按地址递增
    output logic                 m_valid,
    input  wire logic            m_ready,
    output logic [AW-1:0]        m_addr,
    output logic                 m_filled,      // 像素非空
    output logic [DW-1:0]        m_depth,       // 空像素为 0
    output logic [PW-1:0]        m_payload,     // 空像素为 0
    output logic                 m_last,        // 最后一个像素
    // 随机读口：单拍请求；rd_valid 之后第 3 拍 rd_ack = 1，rd_* 有效
    input  wire logic            rd_valid,      // 只在 busy = 0 且没有片段在送时用
    input  wire logic [AW-1:0]   rd_addr,
    output logic                 rd_ack,
    output logic                 rd_filled,     // 像素非空
    output logic [DW-1:0]        rd_depth,      // 空像素为 0
    output logic [PW-1:0]        rd_payload     // 空像素为 0
);

    localparam int MEMW = 1 + DW + PW;          // {有效位, 深度, 载荷}

    localparam logic [1:0] ST_IDLE  = 2'd0;
    localparam logic [1:0] ST_CLEAR = 2'd1;
    localparam logic [1:0] ST_DUMP  = 2'd2;

    // ---- 存储器：NPIX 项，同步读（地址寄存器 + 数据寄存器）、单写口、没有初值 ----
    logic [MEMW-1:0] mem [0:NPIX-1];

    logic [AW-1:0]   ra_q;                      // 读地址寄存器
    logic [MEMW-1:0] rd_q;                      // 读数据寄存器（读延迟 2 拍的第 2 拍）

    logic            we;
    logic [AW-1:0]   wa;
    logic [MEMW-1:0] wd;

    always_ff @(posedge clk) begin
        if (we) begin
            mem[wa] <= wd;
        end
    end

    // ---- 状态与计数 ----
    logic [1:0]      state;
    logic [AW-1:0]   clear_addr;                // 下一个要清空的地址
    logic [AW:0]     issue_addr;                // 读出：下一个要发读地址的像素（多一位装下 NPIX）
    logic [AW:0]     dump_addr;                 // 读出：下一个要送出的像素（= 已送出数）

    logic            accept;
    logic            pipe_empty;                // 没有写入在途
    logic [2:0]      inflight;                  // 握手后还没落盘的片段数，最多 3
    logic            clr_we;

    assign accept     = s_valid && s_ready;
    assign s_ready    = (state == ST_IDLE);
    assign pipe_empty = (inflight == 3'd0);
    assign busy       = (state != ST_IDLE) || !pipe_empty;

    // 随机读请求：只在空闲、流水线空、且本拍没有片段握手时发。调用方保证
    // rd_valid 只在 busy = 0 且没有片段在送时给；这里再挡一道，免得与片段
    // 流的读地址抢同一个读口。
    logic rand_rd_req;
    assign rand_rd_req = rd_valid && (state == ST_IDLE) && pipe_empty && !accept;

    // ---- 片段流水线：S1 / S2 / S3 ----
    logic            v1;
    logic [AW-1:0]   a1;
    logic [DW-1:0]   d1;
    logic [PW-1:0]   p1;
    logic [UW-1:0]   u1;

    logic            v2;
    logic [AW-1:0]   a2;
    logic [DW-1:0]   d2;
    logic [PW-1:0]   p2;
    logic [UW-1:0]   u2;

    logic            v3;
    logic [AW-1:0]   a3;
    logic [DW-1:0]   d3;
    logic [PW-1:0]   p3;
    logic [UW-1:0]   u3;

    // 写入被接受事件寄存器（与 v3 / d3 同拍）
    logic            w3;                        // 本片段赢了
    logic            af3;                       // 赢且像素原来是空的

    // 前递影子：第 2 级（第 1 级就是 S3 本身）
    logic            fv2;
    logic [AW-1:0]   fa2;
    logic [DW-1:0]   fd2;
    logic [PW-1:0]   fp2;

    // ---- 第 t+2 拍：取「已存值」（前递优先），再与本次片段比较 ----
    logic            cur_filled;
    logic [DW-1:0]   cur_d;
    logic [PW-1:0]   cur_p;
    logic            use_f1;
    logic            use_f2;
    logic            win;
    logic [DW-1:0]   win_d;
    logic [PW-1:0]   win_p;

    always_comb begin
        // 默认用存储器读出的值；同地址的在途片段结果优先。
        cur_filled = rd_q[PW+DW];
        cur_d      = rd_q[PW +: DW];
        cur_p      = rd_q[0 +: PW];
        use_f1     = v3 && (a3 == a2);
        use_f2     = !use_f1 && fv2 && (fa2 == a2);
        if (use_f1) begin
            cur_filled = 1'b1;
            cur_d      = d3;
            cur_p      = p3;
        end else if (use_f2) begin
            cur_filled = 1'b1;
            cur_d      = fd2;
            cur_p      = fp2;
        end
    end

    // 像素为空、深度更小、或深度相同且载荷（无符号）更小时，本次片段留下。
    always_comb begin
        if (!cur_filled) begin
            win = 1'b1;
        end else if (d2 < cur_d) begin
            win = 1'b1;
        end else if ((d2 == cur_d) && (p2 < cur_p)) begin
            win = 1'b1;
        end else begin
            win = 1'b0;
        end
    end

    assign win_d = win ? d2 : cur_d;
    assign win_p = win ? p2 : cur_p;

    // 赢家的深度在 S3 的 d3 里（win 时 d3 = d2）；附带数据与 first 一起打过去。
    assign acc_valid = w3;
    assign acc_first = af3;
    assign acc_depth = d3;
    assign acc_user  = u3;

    always_ff @(posedge clk) begin
        if (rst) begin
            v1  <= 1'b0;
            v2  <= 1'b0;
            v3  <= 1'b0;
            fv2 <= 1'b0;
            w3  <= 1'b0;
            af3 <= 1'b0;
        end else begin
            v1  <= accept;
            a1  <= s_addr;
            d1  <= s_depth;
            p1  <= s_payload;
            u1  <= s_user;

            v2  <= v1;
            a2  <= a1;
            d2  <= d1;
            p2  <= p1;
            u2  <= u1;

            v3  <= v2;
            a3  <= a2;
            d3  <= win_d;
            p3  <= win_p;
            u3  <= u2;
            w3  <= v2 && win;
            af3 <= v2 && win && !cur_filled;

            // 影子只在不做清空 / 读出时跟随 S3；否则清掉，免得上一轮残留。
            if (state == ST_IDLE) begin
                fv2 <= v3;
                fa2 <= a3;
                fd2 <= d3;
                fp2 <= p3;
            end else begin
                fv2 <= 1'b0;
            end
        end
    end

    // ---- 写口：清空优先（清空只在流水线排空后进行，两者不会同拍）----
    assign clr_we = (state == ST_CLEAR) && pipe_empty;
    assign we     = clr_we | v3;
    assign wa     = clr_we ? clear_addr : a3;
    assign wd     = clr_we ? '0 : {1'b1, d3, p3};

    always_ff @(posedge clk) begin
        if (rst) begin
            inflight <= 3'd0;
        end else begin
            case ({accept, v3})
                2'b10:   inflight <= inflight + 3'd1;
                2'b01:   inflight <= inflight - 3'd1;
                default: inflight <= inflight;
            endcase
        end
    end

    // ---- 读出：读地址 + 2 拍数据流水线，valid/ready 反压 ----
    logic            dump_en;                   // 读出这一拍可以前进
    logic            issue_ok;
    logic [AW:0]     m_addr_next;

    assign dump_en   = (state == ST_DUMP) && pipe_empty && (!m_valid || m_ready);
    assign issue_ok  = (int'(issue_addr) < NPIX);
    // 同时交出旧记录并装进新记录时，新记录的地址是 dump_addr + 1。
    assign m_addr_next = dump_addr + ((m_valid && m_ready) ? 1'b1 : 1'b0);

    always_ff @(posedge clk) begin
        // 读出时下游可以反压：反压期间读地址和读数据一起停住，否则 rd_q 会
        // 走到下一个地址、与 dvB 错位。片段流水线不需要反压，每拍都读。
        if ((state != ST_DUMP) || dump_en) begin
            rd_q <= mem[ra_q];
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            ra_q <= '0;
        end else if (state == ST_DUMP) begin
            if (dump_en && issue_ok) begin
                ra_q <= issue_addr[AW-1:0];
            end
        end else if (state == ST_IDLE) begin
            ra_q <= rand_rd_req ? rd_addr : s_addr;
        end
    end

    // 读出流水线的有效位：A = 地址已发（下一拍在存储器读口上），B = rd_q 有效。
    logic dvA;
    logic dvB;

    always_ff @(posedge clk) begin
        if (rst) begin
            dvA      <= 1'b0;
            dvB      <= 1'b0;
            m_valid  <= 1'b0;
            m_addr   <= '0;
            m_filled <= 1'b0;
            m_depth  <= '0;
            m_payload <= '0;
            m_last   <= 1'b0;
        end else if (state == ST_DUMP) begin
            if (dump_en) begin
                dvA <= issue_ok;
                dvB <= dvA;
                if (dvB) begin
                    m_valid   <= 1'b1;
                    m_addr    <= m_addr_next[AW-1:0];
                    m_filled  <= rd_q[PW+DW];
                    m_depth   <= rd_q[PW+DW] ? rd_q[PW +: DW]  : '0;
                    m_payload <= rd_q[PW+DW] ? rd_q[0 +: PW]   : '0;
                    m_last    <= (int'(m_addr_next) == NPIX - 1);
                end else begin
                    m_valid   <= 1'b0;
                end
            end
        end else begin
            dvA     <= 1'b0;
            dvB     <= 1'b0;
            m_valid <= 1'b0;
            m_last  <= 1'b0;
        end
    end

    // ---- 随机读口：地址已发（A）、数据在 rd_q（B），输出再打一拍 ----
    // rd_valid 那一拍 rd_req 进 ra_q；第 2 拍 rd_q 是数据；第 3 拍输出寄存器。
    logic rdvA;
    logic rdvB;

    always_ff @(posedge clk) begin
        if (rst) begin
            rdvA       <= 1'b0;
            rdvB       <= 1'b0;
            rd_ack     <= 1'b0;
            rd_filled  <= 1'b0;
            rd_depth   <= '0;
            rd_payload <= '0;
        end else begin
            rdvA <= rand_rd_req;
            rdvB <= rdvA;
            rd_ack <= rdvB;
            if (rdvB) begin
                rd_filled  <= rd_q[PW+DW];
                rd_depth   <= rd_q[PW+DW] ? rd_q[PW +: DW] : '0;
                rd_payload <= rd_q[PW+DW] ? rd_q[0 +: PW]  : '0;
            end else begin
                rd_filled  <= 1'b0;
                rd_depth   <= '0;
                rd_payload <= '0;
            end
        end
    end

    // ---- 状态机 ----
    always_ff @(posedge clk) begin
        if (rst) begin
            state      <= ST_IDLE;
            clear_addr <= '0;
            issue_addr <= '0;
            dump_addr  <= '0;
        end else begin
            case (state)
                ST_IDLE: begin
                    if (start_clear) begin
                        state      <= ST_CLEAR;
                        clear_addr <= '0;
                    end else if (start_dump) begin
                        state      <= ST_DUMP;
                        issue_addr <= '0;
                        dump_addr  <= '0;
                    end
                end
                ST_CLEAR: begin
                    if (pipe_empty) begin
                        clear_addr <= clear_addr + AW'(1);
                        if (int'(clear_addr) == NPIX - 1) begin
                            state <= ST_IDLE;
                        end
                    end
                end
                ST_DUMP: begin
                    if (dump_en && issue_ok) begin
                        issue_addr <= issue_addr + 1'b1;
                    end
                    if (m_valid && m_ready) begin
                        dump_addr <= dump_addr + 1'b1;
                    end
                    if ((int'(dump_addr) == NPIX) && !m_valid) begin
                        state <= ST_IDLE;
                    end
                end
                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
`default_nettype wire
