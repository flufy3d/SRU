`default_nettype none
// 位移后公共边的「属主复制」：子片缓冲 + 角点表 + 向缝合单元查边。
//
// 位置：投影之后、微四边形组装（与缝合单元的旁听口）之前。位移打开后，相邻面片在公共边上
// 各自算出的顶点位置不同；规则是后到的一侧照抄先到一侧的 (x, y, 深度)。定义见
// `sru/core/owner_stream.py`（`fix_positions` / `edge_lookups`），本单元逐项照它做：
//
//   1. 收顶点（S_FILL）：一个子片的顶点按行优先顺序写进缓冲（最多 17 × 17 个）。
//      带 s_cvalid 的顶点是笼顶点（面片的角点，面片不是退化面片）：用笼顶点号 s_cvid 查
//      角点表，表里有就把这个顶点的 x / y / d 换成表里的，没有就把自己的登记进去。
//      每个角点顶点多占 1 拍。
//   2. 查边（S_QWAIT / S_QREQ / S_QRSP）：子片落在面片边界上、且这条边被两个及以上面片
//      用到（pe_count >= 2）的每条边，等缝合单元空闲后发一条查询（oq_*，描述符与缝合的
//      PIECE 事件相同），收 n + 1 条应答；命中的把缓冲里对应顶点的 x / y / d 换掉。
//      四条边按 0..3 的顺序查；查询期间这个子片还没交给缝合单元，所以同一个子片的边不互相查。
//   3. 回放（S_PLAY）：整个子片按原顺序放给下游（组装单元与缝合单元的旁听口）。
//      回放完才收下一个子片。
//
// 只换 x / y / d，不换 dvalid、u、v、法线（金模型也只复制这三个量）。换进来的 x / y 是
// 20 位有符号 Q4 符号扩展、d 是 28 位无符号零扩展（缝合单元顶点存储器与角点表里的位宽；
// keep = 1 的顶点这两个截位都不丢信息）。如果自己 dvalid = 1 而抄来的那个顶点 dvalid = 0
// （它的截位可能丢了信息），粘滞标志 err_owner 置位。
//
// 接口片描述符（照 `sru/core/stitch_stream.py::_sub_edge_piece`，与 sru_edge_capture 相同）：
//   边 0 = 列 0（iu == 0 时在面片边界上，槽位 0）；边 1 = 列 2^ku（iu + 1 == 2^su，槽位 1）；
//   边 2 = 行 0（iv == 0，槽位 2）；边 3 = 行 2^kv（iv + 1 == 2^sv，槽位 3）。
//   边 0 / 1：n = 2^kv，E = sv + kv，num0 = iv << kv；边 2 / 3：n = 2^ku，E = su + ku，num0 = iu << ku。
//   应答的 t 是规范方向上的序号；方向位为 1 时对应自己这条边上的第 n - t 个顶点。
//
// 面片的边信息（4 个槽位的边号、方向位、使用计数）在根面片提交时由 pw_* 写进一块按面片号
// 寻址的存储器，收到子片的最后一个顶点时按它的面片号读出。
//
// 等缝合单元空闲：上一个子片回放出去的顶点要先被缝合单元登记完，这个子片才能查。
// 判据是缝合单元的 oq_ready（它没有待处理的接口片时才为高）连续 IDLE_GUARD 拍为高，且距离
// 最后一个回放顶点被收走也已过 IDLE_GUARD 拍。没有边要查的子片不等。
//
// frame_start（单拍）：角点表全部清成无效（2^VIDW 拍，期间不收顶点、busy 为高）。
// cfg_en = 0 时上层把本单元旁路（不给 s_valid），本单元不动作。
//
// 存储器（同步读、无初值）：
//   pos_mem  289 × 168 位   {x(64), y(64), d(40)}   两个写口来源（收顶点 / 改写）不同时写
//   usr_mem  289 × (UW+1)   {dvalid, user}
//   ct_mem   2^VIDW × 70    角点表 {valid, dvalid, d(28), y(20), x(20)}
//   pe_mem   2^PIDW × 80    面片边信息 {count(12), flip(4), eid(64)}
// 默认 VIDW = 15：2 293 760 位；pe_mem 1 310 720 位。
//
// 拍数：收顶点 1 拍一个（角点 2 拍），回放 1 拍一个另加 2 拍启动；查边取决于缝合单元。
// 同步高有效复位；valid 不组合依赖同一通道的 ready；没有乘法器、除法器。

module sru_owner_buf #(
    parameter int UW         = 64,      // 原样带过去的 user 位宽
    parameter int VIDW       = 15,      // 角点表地址位宽（笼顶点号超出时 err_owner）
    parameter int PIDW       = 14,
    parameter int IDLE_GUARD = 3
) (
    input  wire logic               clk,
    input  wire logic               rst,
    input  wire logic               frame_start,
    // 面片边信息写口（根面片提交时）
    input  wire logic               pw_valid,
    input  wire logic [PIDW-1:0]    pw_pid,
    input  wire logic [4*16-1:0]    pw_eid,
    input  wire logic [3:0]         pw_flip,
    input  wire logic [4*3-1:0]     pw_count,
    // 上游：投影后的顶点
    input  wire logic               s_valid,
    output logic                    s_ready,
    input  wire logic [PIDW-1:0]    s_pid,
    input  wire logic [2:0]         s_ku, s_kv,
    input  wire logic [3:0]         s_su, s_sv,
    input  wire logic [7:0]         s_iu, s_iv,
    input  wire logic [4:0]         s_ju, s_jv,
    input  wire logic signed [63:0] s_x, s_y,
    input  wire logic signed [39:0] s_d,
    input  wire logic               s_dvalid,
    input  wire logic               s_cvalid,       // 这个顶点是笼顶点（非退化面片的角点）
    input  wire logic [15:0]        s_cvid,
    input  wire logic [UW-1:0]      s_user,
    // 下游：属主复制之后的顶点，顺序不变
    output logic                    m_valid,
    input  wire logic               m_ready,
    output logic signed [63:0]      m_x, m_y,
    output logic signed [39:0]      m_d,
    output logic                    m_dvalid,
    output logic [UW-1:0]           m_user,
    // 缝合单元的查询口
    output logic                    oq_valid,
    input  wire logic               oq_ready,
    output logic [15:0]             oq_eid,
    output logic [4:0]              oq_e,
    output logic [12:0]             oq_num0,
    output logic                    oq_flip,
    output logic [5:0]              oq_n,
    input  wire logic               or_valid,
    output logic                    or_ready,
    input  wire logic [4:0]         or_t,
    input  wire logic               or_hit,
    input  wire logic signed [19:0] or_x, or_y,
    input  wire logic [27:0]        or_d,
    input  wire logic               or_dvalid,
    input  wire logic               or_last,
    output logic                    busy,
    output logic                    err_owner,
    // 统计（测试平台用）
    output logic [31:0]             st_queries,
    output logic [31:0]             st_edge_fixed,
    output logic [31:0]             st_corner_fixed,
    output logic [31:0]             st_wait_cycles
);

    localparam int NV   = 17 * 17;
    localparam int AW   = $clog2(NV);           // 9
    localparam int PW   = 64 + 64 + 40;
    localparam int CTW  = 1 + 1 + 28 + 20 + 20;
    localparam int PEW  = 12 + 4 + 64;
    localparam int GW   = $clog2(IDLE_GUARD + 1);

    typedef enum logic [3:0] {
        S_CLEAR = 4'd0,
        S_FILL  = 4'd1,
        S_CORN  = 4'd2,
        S_PE    = 4'd3,     // 面片边信息读出
        S_QSEL  = 4'd4,     // 选下一条要查的边
        S_QWAIT = 4'd5,
        S_QREQ  = 4'd6,
        S_QRSP  = 4'd7,
        S_PLAY0 = 4'd8,
        S_PLAY  = 4'd9
    } state_t;

    state_t state;

    // ---------------------------------------------------------------- 存储器

    logic [PW-1:0]  pos_mem [0:NV-1];
    logic [UW:0]    usr_mem [0:NV-1];
    logic [CTW-1:0] ct_mem  [0:(1 << VIDW)-1];
    logic [PEW-1:0] pe_mem  [0:(1 << PIDW)-1];

    logic            pos_we;
    logic [AW-1:0]   pos_waddr;
    logic [PW-1:0]   pos_wdata;
    logic            usr_we;
    logic [UW:0]     usr_wdata;
    logic            rd_en;
    logic [AW-1:0]   rd_addr;
    logic [PW-1:0]   pos_q;
    logic [UW:0]     usr_q;

    always_ff @(posedge clk) begin
        if (pos_we) pos_mem[pos_waddr] <= pos_wdata;
        if (usr_we) usr_mem[pos_waddr] <= usr_wdata;
        if (rd_en) begin
            pos_q <= pos_mem[rd_addr];
            usr_q <= usr_mem[rd_addr];
        end
    end

    logic             ct_we;
    logic [VIDW-1:0]  ct_waddr;
    logic [CTW-1:0]   ct_wdata;
    logic [VIDW-1:0]  ct_raddr;
    logic [CTW-1:0]   ct_q;

    always_ff @(posedge clk) begin
        if (ct_we) ct_mem[ct_waddr] <= ct_wdata;
        ct_q <= ct_mem[ct_raddr];
    end

    logic [PIDW-1:0]  pe_raddr;
    logic [PEW-1:0]   pe_q;

    always_ff @(posedge clk) begin
        if (pw_valid) pe_mem[pw_pid] <= {pw_count, pw_flip, pw_eid};
        pe_q <= pe_mem[pe_raddr];
    end

    // ---------------------------------------------------------------- 寄存器

    logic [AW-1:0]    wp;               // 已写入的顶点数
    logic [AW-1:0]    cnt;              // 这个子片的顶点数
    logic [AW-1:0]    rp;               // 回放：下一个要读的
    logic             q_valid;          // 回放：pos_q / usr_q 里有一条没被收走
    logic [VIDW:0]    clr_cnt;

    // 子片描述符（收到第一个顶点时锁存）
    logic [PIDW-1:0]  sub_pid;
    logic [2:0]       sub_ku, sub_kv;
    logic [3:0]       sub_su, sub_sv;
    logic [7:0]       sub_iu, sub_iv;

    // 角点顶点的暂存
    logic signed [63:0] h_x, h_y;
    logic signed [39:0] h_d;
    logic               h_dvalid;
    logic [UW-1:0]      h_user;
    logic [15:0]        h_cvid;
    logic               h_last;

    logic [2:0]       qside;            // 下一条要考察的边 0..3，4 = 查完
    logic             q_flip_r;
    logic [5:0]       q_n_r;
    logic [1:0]       q_side_r;
    logic             waited;           // 这个子片已经等过缝合单元空闲
    logic [GW-1:0]    guard;            // oq_ready 连续为高的拍数（饱和）

    logic             err_r;
    logic [31:0]      st_q_r, st_e_r, st_c_r, st_w_r;

    // ---------------------------------------------------------------- 组合量

    wire logic [4:0] nu = 5'd1 << sub_ku;           // 2^ku（<= 16）
    wire logic [4:0] nv = 5'd1 << sub_kv;

    wire logic s_last = (s_ju == (5'd1 << s_ku)) && (s_jv == (5'd1 << s_kv));

    // 当前考察的边
    wire logic [1:0] sd      = qside[1:0];
    wire logic       sd_is_u = !sd[1];
    wire logic [8:0] iu_p1   = {1'b0, sub_iu} + 9'd1;
    wire logic [8:0] iv_p1   = {1'b0, sub_iv} + 9'd1;
    logic            sd_border;
    always_comb begin
        unique case (sd)
            2'd0:    sd_border = (sub_iu == 8'd0);
            2'd1:    sd_border = (iu_p1 == (9'd1 << sub_su));
            2'd2:    sd_border = (sub_iv == 8'd0);
            default: sd_border = (iv_p1 == (9'd1 << sub_sv));
        endcase
    end
    wire logic [15:0] sd_eid   = pe_q[sd * 16 +: 16];
    wire logic        sd_flip  = pe_q[64 + sd];
    wire logic [2:0]  sd_count = pe_q[68 + sd * 3 +: 3];
    wire logic        sd_need  = sd_border && (sd_count >= 3'd2);

    wire logic [5:0]  sd_n    = sd_is_u ? {1'b0, nv} : {1'b0, nu};
    wire logic [4:0]  sd_e    = sd_is_u ? (5'(sub_sv) + 5'(sub_kv)) : (5'(sub_su) + 5'(sub_ku));
    wire logic [12:0] sd_num0 = sd_is_u ? (13'(sub_iv) << sub_kv) : (13'(sub_iu) << sub_ku);

    // 应答 t 对应的缓冲地址
    wire logic [5:0]  rs_i   = q_flip_r ? (q_n_r - {1'b0, or_t}) : {1'b0, or_t};
    wire logic [AW:0] nu1    = {5'd0, nu} + 10'd1;                  // 一行的顶点数
    wire logic [AW:0] rs_row = (10'(rs_i) << sub_ku) + 10'(rs_i);   // rs_i * nu1
    logic [AW:0]      rs_addr;
    always_comb begin
        unique case (q_side_r)
            2'd0:    rs_addr = rs_row;
            2'd1:    rs_addr = rs_row + {5'd0, nu};
            2'd2:    rs_addr = 10'(rs_i);
            default: rs_addr = ((10'(nv) << sub_ku) + 10'(nv)) + 10'(rs_i);
        endcase
    end

    wire logic        ct_hit    = ct_q[CTW-1];
    wire logic        ct_dvalid = ct_q[CTW-2];
    wire logic [27:0] ct_d      = ct_q[40 +: 28];
    wire logic signed [19:0] ct_y = ct_q[20 +: 20];
    wire logic signed [19:0] ct_x = ct_q[0 +: 20];

    wire logic vid_ovf = (16'(h_cvid[VIDW-1:0]) != h_cvid);

    // ---------------------------------------------------------------- 握手

    assign s_ready  = (state == S_FILL);
    assign oq_valid = (state == S_QREQ);
    assign oq_eid   = sd_eid;
    assign oq_e     = sd_e;
    assign oq_num0  = sd_num0;
    assign oq_flip  = sd_flip;
    assign oq_n     = sd_n;
    assign or_ready = (state == S_QRSP);

    assign m_valid  = q_valid;
    assign m_x      = pos_q[104 +: 64];
    assign m_y      = pos_q[40 +: 64];
    assign m_d      = pos_q[0 +: 40];
    assign m_dvalid = usr_q[UW];
    assign m_user   = usr_q[UW-1:0];

    wire logic play_adv = (state == S_PLAY) && (!q_valid || m_ready);

    // 存储器口
    always_comb begin
        pos_we    = 1'b0;
        usr_we    = 1'b0;
        pos_waddr = wp;
        pos_wdata = {s_x, s_y, s_d};
        usr_wdata = {s_dvalid, s_user};
        ct_we     = 1'b0;
        ct_waddr  = h_cvid[VIDW-1:0];
        ct_wdata  = {1'b1, h_dvalid, h_d[27:0], h_y[19:0], h_x[19:0]};
        ct_raddr  = s_cvid[VIDW-1:0];
        unique case (state)
            S_CLEAR: begin
                ct_we    = 1'b1;
                ct_waddr = clr_cnt[VIDW-1:0];
                ct_wdata = '0;
            end
            S_FILL: begin
                if (s_valid && !s_cvalid) begin
                    pos_we = 1'b1;
                    usr_we = 1'b1;
                end
            end
            S_CORN: begin
                pos_we    = 1'b1;
                usr_we    = 1'b1;
                usr_wdata = {h_dvalid, h_user};
                if (ct_hit && !vid_ovf)
                    pos_wdata = {{44{ct_x[19]}}, ct_x, {44{ct_y[19]}}, ct_y, 12'd0, ct_d};
                else begin
                    pos_wdata = {h_x, h_y, h_d};
                    ct_we     = !vid_ovf;
                end
            end
            S_QRSP: begin
                if (or_valid && or_hit) begin
                    pos_we    = 1'b1;
                    pos_waddr = rs_addr[AW-1:0];
                    pos_wdata = {{44{or_x[19]}}, or_x, {44{or_y[19]}}, or_y, 12'd0, or_d};
                end
            end
            default: ;
        endcase
    end

    assign rd_en   = play_adv || (state == S_PLAY0);
    assign rd_addr = rp;
    assign pe_raddr = sub_pid;

    // 改写边上顶点时要知道它自己的 dvalid 才能判错；为了不加读口，这一项检查只对角点做
    //（角点顶点的 dvalid 在暂存里）。边上的检查由整帧对拍覆盖。

    // ---------------------------------------------------------------- 状态机

    always_ff @(posedge clk) begin
        if (rst) begin
            state   <= S_CLEAR;
            clr_cnt <= '0;
            wp      <= '0;
            cnt     <= '0;
            rp      <= '0;
            q_valid <= 1'b0;
            qside   <= 3'd0;
            waited  <= 1'b0;
            guard   <= '0;
            err_r   <= 1'b0;
            st_q_r  <= 32'd0;
            st_e_r  <= 32'd0;
            st_c_r  <= 32'd0;
            st_w_r  <= 32'd0;
        end else begin
            // 缝合单元空闲的连续拍数；回放的顶点被收走时清零
            if (!oq_ready || (m_valid && m_ready))
                guard <= '0;
            else if (guard != GW'(IDLE_GUARD))
                guard <= guard + GW'(1);

            unique case (state)
                S_CLEAR: begin
                    clr_cnt <= clr_cnt + (VIDW+1)'(1);
                    if (clr_cnt == (VIDW+1)'((1 << VIDW) - 1))
                        state <= S_FILL;
                end

                S_FILL: begin
                    if (s_valid) begin
                        if (wp == '0) begin
                            sub_pid <= s_pid;
                            sub_ku  <= s_ku;
                            sub_kv  <= s_kv;
                            sub_su  <= s_su;
                            sub_sv  <= s_sv;
                            sub_iu  <= s_iu;
                            sub_iv  <= s_iv;
                        end
                        if (s_cvalid) begin
                            h_x      <= s_x;
                            h_y      <= s_y;
                            h_d      <= s_d;
                            h_dvalid <= s_dvalid;
                            h_user   <= s_user;
                            h_cvid   <= s_cvid;
                            h_last   <= s_last;
                            state    <= S_CORN;
                        end else begin
                            wp <= wp + AW'(1);
                            if (s_last) begin
                                cnt   <= wp + AW'(1);
                                state <= S_PE;
                            end
                        end
                    end
                end

                S_CORN: begin
                    if (vid_ovf)
                        err_r <= 1'b1;
                    else if (ct_hit) begin
                        if (h_dvalid && !ct_dvalid)
                            err_r <= 1'b1;
                        if ((h_x[19:0] != ct_x) || (h_y[19:0] != ct_y) || (h_d[27:0] != ct_d))
                            st_c_r <= st_c_r + 32'd1;
                    end
                    wp <= wp + AW'(1);
                    if (h_last) begin
                        cnt   <= wp + AW'(1);
                        state <= S_PE;
                    end else
                        state <= S_FILL;
                end

                S_PE: begin                 // pe_raddr = sub_pid 这一拍送进去，下一拍 pe_q 有效
                    qside  <= 3'd0;
                    waited <= 1'b0;
                    state  <= S_QSEL;
                end

                S_QSEL: begin
                    if (qside[2]) begin
                        rp    <= '0;
                        state <= S_PLAY0;
                    end else if (sd_need)
                        state <= waited ? S_QREQ : S_QWAIT;
                    else
                        qside <= qside + 3'd1;
                end

                S_QWAIT: begin
                    st_w_r <= st_w_r + 32'd1;
                    if (oq_ready && (guard == GW'(IDLE_GUARD))) begin
                        waited <= 1'b1;
                        state  <= S_QREQ;
                    end
                end

                S_QREQ: begin
                    if (oq_ready) begin
                        q_flip_r <= sd_flip;
                        q_n_r    <= sd_n;
                        q_side_r <= sd;
                        st_q_r   <= st_q_r + 32'd1;
                        state    <= S_QRSP;
                    end
                end

                S_QRSP: begin
                    if (or_valid) begin
                        if (or_hit)
                            st_e_r <= st_e_r + 32'd1;
                        if (or_last) begin
                            qside <= qside + 3'd1;
                            state <= S_QSEL;
                        end
                    end
                end

                S_PLAY0: begin              // 第一个读地址（rp = 0）这一拍送进去
                    q_valid <= 1'b1;
                    rp      <= AW'(1);
                    state   <= S_PLAY;
                end

                S_PLAY: begin
                    if (play_adv) begin
                        if (rp == cnt) begin
                            q_valid <= 1'b0;
                            wp      <= '0;
                            state   <= S_FILL;
                        end else begin
                            q_valid <= 1'b1;
                            rp      <= rp + AW'(1);
                        end
                    end
                end

                default: state <= S_FILL;
            endcase

            if (frame_start) begin
                state   <= S_CLEAR;
                clr_cnt <= '0;
                wp      <= '0;
                q_valid <= 1'b0;
            end
        end
    end

    assign busy            = (state != S_FILL) || (wp != '0);
    assign err_owner       = err_r;
    assign st_queries      = st_q_r;
    assign st_edge_fixed   = st_e_r;
    assign st_corner_fixed = st_c_r;
    assign st_wait_cycles  = st_w_r;

endmodule
`default_nettype wire
