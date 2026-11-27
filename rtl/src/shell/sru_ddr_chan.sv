`default_nettype none
// 每路 DDR 的通道单元：两个异步主端口仲裁到一路 EMIF 用户口。
//
//   P 口：渲染核心（PR 区），p_clk = 150 MHz；
//   H 口：主机 DMA 桥，h_clk = 250 MHz；
//   EMIF：e_clk = 266.667 MHz，用户字 576 位（72 位 × 8 拍），只用低 512 位，
//         突发长度恒 1（一个 576 位字 = 一次 DDR4 BL8）。
//
// 数据通路：
//   - 每个口的命令进一个深度 16 的 `sru_afifo`（写侧在口自己的时钟域，读侧在
//     EMIF 域）。命令字 = {write, addr[24:0], wdata[511:0], be[63:0]}。
//   - 两个口的命令读侧轮转仲裁；被选中的命令先进一级输出寄存器，再由寄存器
//     直接驱动 e_read / e_write / e_addr / e_wdata / e_be（EMIF 硬核的 I/O 单元
//     要求靠近 I/O 列的寄存器直接驱动，见 docs/board.md）。e_ready 只进
//     「输出寄存器能不能换下一条」和 FIFO 读指针的使能，是浅逻辑。
//   - 读数据不能反压：发读命令前先在返回 FIFO 里留位置。每个口在 EMIF 域记
//     inflight（已发给 EMIF、还没写进返回 FIFO 的读）与返回 FIFO 写侧占用
//     ret_level，两者之和 < RDEPTH 才允许再发这个口的读命令。写命令不受限制。
//     一个口的读被挡住只挡它自己的后续命令（同一个口的命令按序生效），不挡另一个口。
//   - 每条发出的读把口号压进一个顺序 FIFO；读数据回来时按队头送给对应口的
//     返回 FIFO（深 RDEPTH），返回 FIFO 对使用者是可反压的 valid/ready。
//     读发出 / 返回各先打一拍再进 inflight 计数（照硬件实验室 ddr_port.sv 的教训）。
//   - 送给 EMIF 的读数据只取低 512 位；写数据高 64 位恒 0、e_be 高 8 位恒 0。
//
// 复位：
//   - e_rst 清空 EMIF 域全部状态（输出寄存器、顺序 FIFO、inflight、返回 FIFO 写侧）。
//   - p_rst 用 sru_sync_bits 同步进 EMIF 域后：P 口不再接收新命令（p_c_ready 低，
//     p_c_valid 被忽略），命令 FIFO 里已经收下的命令照常执行完（写落盘）；P 口的
//     返回 FIFO 在 p_clk 域被读空丢弃，还在途的读数据在 EMIF 域被丢弃；都排空后
//     p_quiet = 1，p_rst 落下且 quiet 之后 P 口才恢复接收新命令，所以不会吐出
//     复位前的旧数据。H 口对 h_rst 同理，两口互不影响。
//   - 命令 FIFO 的写侧复位用 e_rst 同步到口时钟域后的信号，不用 p_rst / h_rst：
//     端口复位不能丢掉已经收下的命令。代价是 e_rst 会作废复位窗口里刚收下的命令
//     （e_rst 本来就清空 EMIF 域，见 docs/board.md）。
//
// 吞吐：EMIF 一直 ready、只有一个口在发时，命令 FIFO 每拍能收一条，
// 150 MHz 与 250 MHz 的口都不会被 266.667 MHz 的 EMIF 反压（读的预留
// 由 RDEPTH = 32 保证，最坏读延迟 24 拍加同步延迟仍在 32 以内）。
//
// 没有上电初值；所有寄存器由对应时钟域的同步高有效复位赋值。
module sru_ddr_chan #(
    parameter int RDEPTH = 32       // 每个口的返回 FIFO 深度，2 的幂，>= 8
) (
    // EMIF 域
    input  wire logic         e_clk,
    input  wire logic         e_rst,           // 同步高有效（emif_usr_reset_n 取反）
    output logic              e_read,
    output logic              e_write,
    output logic [24:0]       e_addr,
    output logic [575:0]      e_wdata,
    output logic [71:0]       e_be,
    output logic [6:0]        e_burst,
    input  wire logic         e_ready,         // = !waitrequest
    input  wire logic [575:0] e_rdata,
    input  wire logic         e_rvalid,

    // P 口（核心），p_clk 域
    input  wire logic         p_clk,
    input  wire logic         p_rst,           // 核心复位（PR 期间为高）
    input  wire logic         p_c_valid,
    output logic              p_c_ready,
    input  wire logic         p_c_write,
    input  wire logic [24:0]  p_c_addr,
    input  wire logic [511:0] p_c_wdata,
    input  wire logic [63:0]  p_c_be,
    output logic              p_r_valid,
    input  wire logic         p_r_ready,
    output logic [511:0]      p_r_data,

    // H 口（主机 DMA），h_clk 域
    input  wire logic         h_clk,
    input  wire logic         h_rst,
    input  wire logic         h_c_valid,
    output logic              h_c_ready,
    input  wire logic         h_c_write,
    input  wire logic [24:0]  h_c_addr,
    input  wire logic [511:0] h_c_wdata,
    input  wire logic [63:0]  h_c_be,
    output logic              h_r_valid,
    input  wire logic         h_r_ready,
    output logic [511:0]      h_r_data,

    // 状态（e_clk 域）
    output logic              p_quiet,
    output logic              h_quiet
);

    localparam int CMDW = 1 + 25 + 512 + 64;   // {write, addr, wdata, be}
    localparam int CMDD = 16;                  // 命令 FIFO 深度
    localparam int CW   = $clog2(RDEPTH + 1);  // 预留计数位宽
    localparam int ORD  = 2 * RDEPTH;          // 读顺序 FIFO（两个口各自最多 RDEPTH 条在途）
    localparam int ORW  = $clog2(ORD);
    localparam int ORC  = $clog2(ORD + 1);

    // ------------------------------------------------------------------ 跨时钟域
    logic e_rst_p, e_rst_h;
    logic p_rst_e, h_rst_e;
    logic p_quiet_p, h_quiet_h;

    sru_sync_bits #(.W(1)) u_sync_e_rst_p (
        .clk (p_clk), .d (e_rst), .q (e_rst_p));
    sru_sync_bits #(.W(1)) u_sync_e_rst_h (
        .clk (h_clk), .d (e_rst), .q (e_rst_h));
    sru_sync_bits #(.W(1)) u_sync_p_rst (
        .clk (e_clk), .d (p_rst), .q (p_rst_e));
    sru_sync_bits #(.W(1)) u_sync_h_rst (
        .clk (e_clk), .d (h_rst), .q (h_rst_e));
    sru_sync_bits #(.W(1)) u_sync_p_quiet (
        .clk (p_clk), .d (p_quiet), .q (p_quiet_p));
    sru_sync_bits #(.W(1)) u_sync_h_quiet (
        .clk (h_clk), .d (h_quiet), .q (h_quiet_h));

    // ------------------------------------------------------------------ 端口排空
    // 端口复位后一直排空返回 FIFO，直到 EMIF 域确认全部排空（quiet 同步回来）。
    logic p_drain, h_drain;

    always_ff @(posedge p_clk) begin
        if (p_rst || e_rst_p) begin
            p_drain <= 1'b1;
        end else if (p_quiet_p) begin
            p_drain <= 1'b0;
        end
    end

    always_ff @(posedge h_clk) begin
        if (h_rst || e_rst_h) begin
            h_drain <= 1'b1;
        end else if (h_quiet_h) begin
            h_drain <= 1'b0;
        end
    end

    // ------------------------------------------------------------------ 命令 FIFO
    logic [1:0]      cmd_pop;          // 命令 FIFO 读侧的弹出（给两个口）
    logic          p_cmd_push, p_cmd_wready, p_cmd_v, p_cmd_empty;
    logic [CMDW-1:0] p_cmd_data;
    logic          h_cmd_push, h_cmd_wready, h_cmd_v, h_cmd_empty;
    logic [CMDW-1:0] h_cmd_data;

    assign p_cmd_push = p_c_valid && !p_rst && !p_drain && !e_rst_p;
    assign h_cmd_push = h_c_valid && !h_rst && !h_drain && !e_rst_h;

    sru_afifo #(.W(CMDW), .DEPTH(CMDD)) u_p_cmd (
        .w_clk   (p_clk),
        .w_rst   (e_rst_p),
        .w_valid (p_cmd_push),
        .w_ready (p_cmd_wready),
        .w_data  ({p_c_write, p_c_addr, p_c_wdata, p_c_be}),
        .w_level (),
        .r_clk   (e_clk),
        .r_rst   (e_rst),
        .r_valid (p_cmd_v),
        .r_ready (cmd_pop[0]),
        .r_data  (p_cmd_data),
        .r_empty (p_cmd_empty)
    );

    sru_afifo #(.W(CMDW), .DEPTH(CMDD)) u_h_cmd (
        .w_clk   (h_clk),
        .w_rst   (e_rst_h),
        .w_valid (h_cmd_push),
        .w_ready (h_cmd_wready),
        .w_data  ({h_c_write, h_c_addr, h_c_wdata, h_c_be}),
        .w_level (),
        .r_clk   (e_clk),
        .r_rst   (e_rst),
        .r_valid (h_cmd_v),
        .r_ready (cmd_pop[1]),
        .r_data  (h_cmd_data),
        .r_empty (h_cmd_empty)
    );

    assign p_c_ready = p_cmd_wready && !p_rst && !p_drain && !e_rst_p;
    assign h_c_ready = h_cmd_wready && !h_rst && !h_drain && !e_rst_h;

    // ------------------------------------------------------------------ 返回 FIFO
    logic          p_ret_wvalid, p_ret_wready, p_ret_v, p_ret_empty;
    logic [511:0]  p_ret_rdata;
    logic [CW-1:0] p_ret_level;
    logic          h_ret_wvalid, h_ret_wready, h_ret_v, h_ret_empty;
    logic [511:0]  h_ret_rdata;
    logic [CW-1:0] h_ret_level;

    logic          ret_v;          // 读返回打一拍后的有效
    logic          ret_port;       // 这一拍返回的数据属于哪个口
    logic [511:0]  ret_data;
    logic [1:0]    drop;           // 该口的返回数据丢弃（复位 / 排空）

    sru_afifo #(.W(512), .DEPTH(RDEPTH)) u_p_ret (
        .w_clk   (e_clk),
        .w_rst   (e_rst),
        .w_valid (p_ret_wvalid),
        .w_ready (p_ret_wready),
        .w_data  (ret_data),
        .w_level (p_ret_level),
        .r_clk   (p_clk),
        .r_rst   (e_rst_p),
        .r_valid (p_ret_v),
        .r_ready (p_drain ? 1'b1 : p_r_ready),
        .r_data  (p_ret_rdata),
        .r_empty (p_ret_empty)
    );

    sru_afifo #(.W(512), .DEPTH(RDEPTH)) u_h_ret (
        .w_clk   (e_clk),
        .w_rst   (e_rst),
        .w_valid (h_ret_wvalid),
        .w_ready (h_ret_wready),
        .w_data  (ret_data),
        .w_level (h_ret_level),
        .r_clk   (h_clk),
        .r_rst   (e_rst_h),
        .r_valid (h_ret_v),
        .r_ready (h_drain ? 1'b1 : h_r_ready),
        .r_data  (h_ret_rdata),
        .r_empty (h_ret_empty)
    );

    assign p_r_valid = p_ret_v && !p_drain && !p_rst && !e_rst_p;
    assign p_r_data  = p_ret_rdata;
    assign h_r_valid = h_ret_v && !h_drain && !h_rst && !e_rst_h;
    assign h_r_data  = h_ret_rdata;

    // ------------------------------------------------------------------ EMIF 域状态
    logic [1:0]    cmd_v;
    logic [1:0]    cmd_empty;
    logic [1:0]    cmd_wr;
    logic [24:0]   cmd_addr  [0:1];
    logic [511:0]  cmd_wdata [0:1];
    logic [63:0]   cmd_be    [0:1];

    logic [CW-1:0] inflight  [0:1];   // 已发 EMIF、还没写进返回 FIFO 的读
    logic [CW-1:0] ret_level [0:1];   // 返回 FIFO 写侧占用
    logic [CW:0]   reserve   [0:1];   // inflight + 本拍之前发出的读 + ret_level
    logic [1:0]    iss_r;             // 读发出打一拍
    logic [1:0]    port_rst_e;
    logic [1:0]    flush_e;            // 端口复位后到排空完成之前保持丢弃
    logic [1:0]    idle_raw;
    logic [2:0]    idle_cnt  [0:1];
    logic [1:0]    quiet;

    logic          sel;               // 寄存：这一拍只从这个口取命令（见「仲裁」一段）
    logic          grant;
    logic          p_ok, h_ok;

    logic          o_valid, o_write, o_port;
    // 暂存级：仲裁选中的命令在输出寄存器被 EMIF 占住时先放这里（见下面「输出寄存器」一段）
    logic          k_valid, k_write, k_port;
    logic [24:0]   k_addr;
    logic [511:0]  k_wdata;
    logic [63:0]   k_be;
    logic          in_rdy;            // 寄存：下一拍暂存级是空的，可以再从命令 FIFO 取一条
    logic [24:0]   o_addr;
    logic [511:0]  o_wdata;
    logic [63:0]   o_be;

    (* ramstyle = "MLAB, no_rw_check" *) logic          ord_mem   [0:ORD-1];   // 1 位宽，不占 M20K
    logic [ORW-1:0] ord_wp, ord_rp;
    logic [ORC-1:0] ord_cnt;
    logic          ord_head, ord_empty, ord_push, ord_pop;

    // 命令 FIFO 读侧接成两个口的数组
    assign cmd_v      = {h_cmd_v, p_cmd_v};
    assign cmd_empty  = {h_cmd_empty, p_cmd_empty};
    assign cmd_wr[0]  = p_cmd_data[CMDW-1];
    assign cmd_wr[1]  = h_cmd_data[CMDW-1];
    assign cmd_addr[0]  = p_cmd_data[576 +: 25];
    assign cmd_addr[1]  = h_cmd_data[576 +: 25];
    assign cmd_wdata[0] = p_cmd_data[64 +: 512];
    assign cmd_wdata[1] = h_cmd_data[64 +: 512];
    assign cmd_be[0]    = p_cmd_data[0 +: 64];
    assign cmd_be[1]    = h_cmd_data[0 +: 64];

    assign ret_level[0] = p_ret_level;
    assign ret_level[1] = h_ret_level;
    assign port_rst_e   = {h_rst_e, p_rst_e};
    assign drop         = port_rst_e | flush_e;

    // 读的预留：inflight 是寄存的（晚两拍），iss_r 补上上一拍刚发出的读；
    // ret_level 只会偏大。三者之和 < RDEPTH 才允许再发这个口的读。
    always_comb begin
        // 输出寄存器里还没被 EMIF 收下的那条读也算上：不算的话连续两拍各装入一条读时，
        // 第二条看不到第一条，会比 RDEPTH 多放一条。
        reserve[0] = {1'b0, inflight[0]} + {1'b0, iss_r[0]} + {1'b0, ret_level[0]}
                     + ((o_valid && !o_write && (o_port == 1'b0)) ? 1'b1 : 1'b0)
                     + ((k_valid && !k_write && (k_port == 1'b0)) ? 1'b1 : 1'b0);
        reserve[1] = {1'b0, inflight[1]} + {1'b0, iss_r[1]} + {1'b0, ret_level[1]}
                     + ((o_valid && !o_write && (o_port == 1'b1)) ? 1'b1 : 1'b0)
                     + ((k_valid && !k_write && (k_port == 1'b1)) ? 1'b1 : 1'b0);
    end

    // 读许可先寄存一拍再进仲裁（2026-11-24 外壳第二次编译：「预留求和 → 比较 → 仲裁 → 六百位输出寄存器的
    // 选择」一拍做完，是 EMIF 时钟域最差的路径，−0.97 ns）。寄存的许可比实际晚一拍，这一拍里这个口最多
    // 再装入一条读，所以门槛收紧一格：预留 + 1 < RDEPTH 才许可，等于返回 FIFO 少用一格。
    logic [1:0] rd_ok;
    always_ff @(posedge e_clk) begin
        if (e_rst) begin
            rd_ok <= 2'b00;
        end else begin
            rd_ok[0] <= (reserve[0] + 1'b1) < (CW + 1)'(RDEPTH);
            rd_ok[1] <= (reserve[1] + 1'b1) < (CW + 1)'(RDEPTH);
        end
    end

    // 仲裁：sel 是寄存器，这一拍只看被选中那个口能不能发（2026-11-27 外壳第六次编译：组合的 sel 由两个口
    // 命令 FIFO 输出的写标志算出，再扇出到暂存级 / 输出寄存器约一千二百位的选择和两个 FIFO 的弹出，
    // 是 EMIF 时钟域最差的路径，−0.47 ns）。sel 的下一拍：
    //   - 这一拍从 sel 取了一条，另一个口此刻可发 → 换到另一个口（两个口都忙时一边一条，满速）；
    //   - 这一拍 sel 不可发、另一个口可发 → 换过去（代价是换口的这一拍空着）；
    //   - 其余情况不动（只有一个口在发时一直停在它上面，满速）。
    // 一个口的读被预留挡住时它自己的后续命令也不发（同一个口按序），但不影响另一个口。
    always_comb begin
        p_ok  = cmd_v[0] && (cmd_wr[0] || rd_ok[0]);
        h_ok  = cmd_v[1] && (cmd_wr[1] || rd_ok[1]);
        grant = sel ? h_ok : p_ok;
    end

    wire logic o_take  = o_valid && e_ready;
    // 从命令 FIFO 取命令只看寄存的 in_rdy，不看 e_ready（2026-11-25 外壳第三次编译：EMIF 的 ready
    // 直接决定命令 FIFO 的弹出，「ready → 弹出 → FIFO 读地址 → MLAB 读出 → 寄存器」是 EMIF 时钟域
    // 最差的路径，−0.31 ns）。取出的命令在输出寄存器空或正被收下时直接进输出寄存器，否则进暂存级。
    wire logic o_free  = !o_valid || e_ready;
    wire logic load    = grant && in_rdy;
    wire logic rd_issue = o_take && !o_write;

    assign cmd_pop[0] = load && (sel == 1'b0);
    assign cmd_pop[1] = load && (sel == 1'b1);

    assign ord_push  = rd_issue;
    assign ord_pop   = e_rvalid;
    assign ord_head  = ord_mem[ord_rp];
    assign ord_empty = (ord_cnt == '0);

    // 返回 FIFO 的写：读数据回来先打一拍，按顺序 FIFO 的队头送给对应口。
    assign p_ret_wvalid = ret_v && (ret_port == 1'b0) && !drop[0];
    assign h_ret_wvalid = ret_v && (ret_port == 1'b1) && !drop[1];

    // ------------------------------------------------------------------ EMIF 输出寄存器
    assign e_read  = o_valid && !o_write;
    assign e_write = o_valid &&  o_write;
    assign e_addr  = o_addr;
    assign e_wdata = {64'd0, o_wdata};
    assign e_be    = {8'd0, o_be};
    assign e_burst = 7'd1;

    // ------------------------------------------------------------------ 输出寄存器 / 顺序 FIFO
    always_ff @(posedge e_clk) begin
        if (e_rst) begin
            o_valid <= 1'b0;
            o_write <= 1'b0;
            o_port  <= 1'b0;
            k_valid <= 1'b0;
            k_write <= 1'b0;
            k_port  <= 1'b0;
            in_rdy  <= 1'b0;
            sel     <= 1'b0;
            ord_wp  <= '0;
            ord_rp  <= '0;
            ord_cnt <= '0;
        end else begin
            // in_rdy = 1 时暂存级一定是空的，所以 load 与 k_valid 不会同时为 1。
            if (k_valid) begin
                if (o_free) begin
                    o_valid <= 1'b1;
                    o_write <= k_write;
                    o_port  <= k_port;
                    k_valid <= 1'b0;
                end
            end else if (load) begin
                if (o_free) begin
                    o_valid <= 1'b1;
                    o_write <= cmd_wr[sel];
                    o_port  <= sel;
                end else begin
                    k_valid <= 1'b1;
                end
            end else if (o_take) begin
                o_valid <= 1'b0;
            end
            if (load) begin
                k_write <= cmd_wr[sel];
                k_port  <= sel;
            end
            // 另一个口此刻可发，且（这一拍取了一条，或当前口不可发）就换过去。只在取走之后轮转，
            // 不在暂存级满着等的拍里来回换，免得 EMIF 隔拍收命令时一个口总落在等的那一拍上被饿死。
            if ((sel ? p_ok : h_ok) && (load || !grant)) begin
                sel <= ~sel;
            end
            // 下一拍暂存级是否为空
            in_rdy <= k_valid ? o_free : !(load && !o_free);

            if (ord_push) begin
                ord_mem[ord_wp] <= o_port;
                ord_wp <= (ord_wp == ORW'(ORD - 1)) ? '0 : ord_wp + 1'b1;
            end
            if (ord_pop) begin
                ord_rp <= (ord_rp == ORW'(ORD - 1)) ? '0 : ord_rp + 1'b1;
            end
            ord_cnt <= ord_cnt + (ord_push ? 1'b1 : 1'b0) - (ord_pop ? 1'b1 : 1'b0);
        end
    end

    // 宽数据寄存器（命令的地址 / 数据 / 掩码、返回数据）不接复位：它们只在对应的 valid 为 1 时被使用，
    // valid 由上面带复位的控制寄存器保证。2026-11-24 外壳第一次编译里 e_rst 到这一千多位寄存器的
    // 扇出是 EMIF 时钟域最差的路径（−1.1 ns）。
    always_ff @(posedge e_clk) begin
        // 暂存级的数据每次取命令都写；输出寄存器的数据在「空或正被收下」时装入（暂存级优先）。
        // 没有新命令时装进去的是无关值，由 o_valid 把关。这样 e_ready 到这六百位寄存器只经过一级使能。
        if (load) begin
            k_addr  <= cmd_addr[sel];
            k_wdata <= cmd_wdata[sel];
            k_be    <= cmd_be[sel];
        end
        if (o_free) begin
            o_addr  <= k_valid ? k_addr  : cmd_addr[sel];
            o_wdata <= k_valid ? k_wdata : cmd_wdata[sel];
            o_be    <= k_valid ? k_be    : cmd_be[sel];
        end
        if (e_rvalid) begin
            ret_data <= e_rdata[511:0];
        end
    end

    // ------------------------------------------------------------------ 在途读计数 / 返回打拍
    always_ff @(posedge e_clk) begin
        if (e_rst) begin
            iss_r    <= 2'd0;
            inflight[0] <= '0;
            inflight[1] <= '0;
            ret_v    <= 1'b0;
            ret_port <= 1'b0;
        end else begin
            iss_r[0] <= rd_issue && (o_port == 1'b0);
            iss_r[1] <= rd_issue && (o_port == 1'b1);

            // 读发出与读返回各打一拍后再进计数（时序：EMIF 的返回有效靠近 I/O 列）。
            inflight[0] <= inflight[0] + (iss_r[0] ? 1'b1 : 1'b0)
                                       - ((ret_v && !ret_port) ? 1'b1 : 1'b0);
            inflight[1] <= inflight[1] + (iss_r[1] ? 1'b1 : 1'b0)
                                       - ((ret_v &&  ret_port) ? 1'b1 : 1'b0);

            ret_v <= e_rvalid;
            if (e_rvalid) begin
                ret_port <= ord_head;
            end
        end
    end

    // ------------------------------------------------------------------ 复位后排空
    always_ff @(posedge e_clk) begin
        if (e_rst) begin
            flush_e <= 2'd0;
        end else begin
            for (int i = 0; i < 2; i++) begin
                if (port_rst_e[i]) begin
                    flush_e[i] <= 1'b1;
                end else if (quiet[i]) begin
                    flush_e[i] <= 1'b0;
                end
            end
        end
    end

    // ------------------------------------------------------------------ 安静
    always_comb begin
        idle_raw[0] = cmd_empty[0] && (inflight[0] == '0) && (ret_level[0] == '0)
                      && !(o_valid && (o_port == 1'b0)) && !(k_valid && (k_port == 1'b0));
        idle_raw[1] = cmd_empty[1] && (inflight[1] == '0) && (ret_level[1] == '0)
                      && !(o_valid && (o_port == 1'b1)) && !(k_valid && (k_port == 1'b1));
    end

    // 命令 FIFO 的读侧比写侧晚两级同步器才看到新命令，所以「空」要连续保持
    // 4 拍才认；这样 quiet 不会在一条刚收下、还在同步器里的命令上闪一下。
    always_ff @(posedge e_clk) begin
        if (e_rst) begin
            idle_cnt[0] <= '0;
            idle_cnt[1] <= '0;
            quiet       <= 2'd0;
        end else begin
            for (int i = 0; i < 2; i++) begin
                if (!idle_raw[i]) begin
                    idle_cnt[i] <= '0;
                end else if (idle_cnt[i] != 3'd7) begin
                    idle_cnt[i] <= idle_cnt[i] + 1'b1;
                end
                quiet[i] <= idle_raw[i] && (idle_cnt[i] >= 3'd3);
            end
        end
    end

    assign p_quiet = quiet[0];
    assign h_quiet = quiet[1];

    // ------------------------------------------------------------------ 仿真检查
    // synthesis translate_off
    always_ff @(posedge e_clk) begin
        if (!e_rst) begin
            if (e_rvalid && ord_empty) begin
                $display("DDR_CHAN_RDATA_UNEXPECTED");
                $fatal(1);
            end
            if (ord_push && (ord_cnt == ORC'(ORD))) begin
                $display("DDR_CHAN_RQ_OVF");
                $fatal(1);
            end
            for (int i = 0; i < 2; i++) begin
                if (int'(inflight[i]) + int'(iss_r[i]) + int'(ret_level[i])
                    + ((o_valid && !o_write && (o_port == 1'(i))) ? 1 : 0)
                    + ((k_valid && !k_write && (k_port == 1'(i))) ? 1 : 0) > RDEPTH) begin
                    $display("DDR_CHAN_OVERCOMMIT port=%0d", i);
                    $fatal(1);
                end
            end
            if (ret_v && !drop[ret_port] &&
                !(ret_port ? h_ret_wready : p_ret_wready)) begin
                $display("DDR_CHAN_RET_FULL port=%0d", ret_port);
                $fatal(1);
            end
        end
    end
    // synthesis translate_on

endmodule
`default_nettype wire
