`default_nettype none
// 深度分桶排序单元：按（最近深度桶, 面片号）升序输出面片号，与金模型
// `sru.core.golden.depth_bucket_order` 逐位一致（排序只影响提交顺序，不影响画面）。
//
// 金模型的算法（buckets = NB，`sru/core/golden.py::depth_bucket_order`）：
//   lo   = max(min(dmin), 1)
//   hi   = max(max(dmin), lo + 1)
//   step = max(ceil((hi - lo) / NB), 1)        # 除以常数 NB 用右移（NB 必须是 2 的幂）
//   b[n] = floor((dmin[n] - lo) / step)        # 向下取整；dmin < lo 时为负
//   输出顺序 = lexsort((n, b))，即按 (b, n) 升序
//
// 一、桶号的实际取值范围（先用 Python 算清楚，证明见 tests/test_rtl_sort.py）：
//   - min(dmin) >= 1 时 lo = min(dmin)，b >= 0；又 step >= (hi-lo)/NB，所以 b <= NB。
//     R = hi - lo = NB 时 step 退化成 1，b 真能取到 NB（例如 dmin = 1..65、NB = 64），
//     所以非负桶号是 [0, NB] 共 **NB + 1** 个，不是 NB 个。
//   - min(dmin) < 1 时 lo 被夹到 1，dmin <= 0 的面片 b < 0。dmin 是 32 位有符号，
//     被除数 dmin - lo 最小是 -2^31 - 1，step >= 1，所以 b >= -2^31 - 1：
//     负桶号的取值个数**没有比 32 位有符号范围更小的上界**，定长直方图加偏移覆盖不了。
//
// 二、负桶号的处理：单独一类，类内按 (b, n) 排（证明：tests/test_rtl_sort.py 里
//   对 2000 组随机输入与 np.lexsort((arange, b)) 比较）。
//   - 类内键 key = b + 2^32（32 位无符号）。b < 0 时 key 落在 [2^31 - 1, 2^32 - 1]，
//     同一类内 key 的大小顺序与 b 相同，正好装进 32 位；做 4 趟 8 位**稳定**基数排序。
//     负类按 n 升序进入（求桶号时按 n 扫），4 趟稳定基数排完就是 (b, n) 升序。
//   - 类间：负 b 全部小于非负 b，所以负类整体排在 order_mem[0 .. Nneg-1]，
//     非负类排在 order_mem[Nneg .. N-1]（Nneg = 桶号为负的面片数）。
//   - 非负类：NB + 1 个桶的稳定计数排序，按 n 升序扫描，同桶内自然是面片号升序。
//
// 三、存储器（都按 Intel 推荐的推断模板写：同步读、单写口、没有初值、不写 initial）；
//   小直方图用寄存器数组（读是组合的，单拍读-改-写，连续两个面片同桶天然没有前递问题）：
//     dmin_mem  PMAX × 32 位有符号   收集时写入，求桶号时顺序读出
//     key_mem   PMAX × 32 位无符号   桶号键（见上），基数排序随机读、放置时顺序读
//     rad_a     PMAX × PW            负类置换双缓冲 A（求桶号时追加负桶号面片号）
//     rad_b     PMAX × PW            负类置换双缓冲 B
//     order_mem PMAX × PW            最终顺序（先负类后非负类）
//     hist      (NB+1) × CNTW 位     非负桶直方图 / 起始位置（寄存器数组）
//     rhist     256 × CNTW 位        基数排序直方图 / 起始位置（寄存器数组）
//
// 四、整帧拍数（N = 面片数，Nneg = 负桶号面片数）：
//   一帧 ≈ 4·N + 2·(NB+1) + 200 拍：收集、求桶号（除法器 II = 1，另有 11 拍流水
//   延迟）、非负放置、输出各 N 拍，清直方图与前缀和共 2·(NB+1) 拍。
//   桶号为负的面片不为空时每帧再加 16·Nneg + 2100：4 趟 8 位基数排序，每趟清 256 桶
//   + 前缀 256 桶 + 计数 2·Nneg + 放置 2·Nneg 拍。
//   实测（2026-11-20，无下游反压）：正式资产 16 128 片一帧 64 671 拍、两帧 129 342 拍
//   （4.01 拍/片）；随机用例 4 帧 9001 片（其中两帧含负桶号）50 682 拍、4 片 4758 拍。
//   下游反压时按空拍顺延（反压 80% 的随机用例 122 639 拍）。
//
// 握手、复位、端口写法按 rtl/README.md：同步高有效复位；没有上电初值；valid 拉高后
// 保持到握手、其间数据不变；valid 不组合依赖 ready；一切有上界（面片数上限 PMAX）。
// 面片数超过 PMAX 时置粘滞的 err_overflow，多出来的面片被丢弃（不写存储器、不更新
// min/max），已收的前 PMAX 片照常排序输出。

module sru_depth_sort #(
    parameter int PMAX = 16384,     // 面片数上限（<= 2^PW）
    parameter int PW   = 14,        // 面片号位宽
    parameter int NB   = 64         // 桶数（金模型的 buckets，必须是 2 的幂）
) (
    input  wire logic               clk,
    input  wire logic               rst,
    // 上游：按面片号 0, 1, 2, ... 的顺序，每个面片一条
    input  wire logic               s_valid,
    output logic                    s_ready,
    input  wire logic signed [31:0] s_dmin,      // 该片的 dmin（16 个控制点 -z 的最大值，Q12）
    input  wire logic               s_last,      // 本帧最后一个面片
    // 下游：排好序的面片号
    output logic                    m_valid,
    input  wire logic               m_ready,
    output logic [PW-1:0]           m_pid,
    output logic                    m_last,
    output logic                    busy,
    output logic                    err_overflow // 面片数超过 PMAX（粘滞）
);

    localparam int AW    = $clog2(PMAX);       // 面片下标位宽
    localparam int CNTW  = $clog2(PMAX + 1);   // 计数 / 位置位宽（装得下 PMAX）
    localparam int NBW   = $clog2(NB + 1);     // 非负桶号位宽（0..NB）
    localparam int NBSH  = $clog2(NB);         // ÷ NB 的移位数
    localparam int NWD   = 36;                 // 除法器被除数位宽（>= 34，4 的倍数）
    localparam int NBYTE = 4;                  // 32 位键 / 8 位 = 4 趟

    localparam logic [3:0]
        ST_IDLE    = 4'd0,    // 等这一帧的第一个面片
        ST_COLLECT = 4'd1,    // 收集：dmin_mem、min/max、N
        ST_HCLR    = 4'd2,    // 清非负桶直方图（NB + 1 拍）
        ST_PREP    = 4'd3,    // 求 lo / hi / step
        ST_KEY     = 4'd4,    // 求桶号：除法、写 key_mem、负类追加、非负桶计数
        ST_RCLEAR  = 4'd5,    // 基数排序：清 256 个桶
        ST_RCOUNT  = 4'd6,    // 基数排序：按当前字节计数
        ST_RPREFIX = 4'd7,    // 基数排序：前缀和（变成起始位置）
        ST_RSCAT   = 4'd8,    // 基数排序：放置
        ST_PPREFIX = 4'd9,    // 非负桶前缀和
        ST_PPLACE  = 4'd10,   // 非负桶放置
        ST_OUT     = 4'd11;   // 顺序输出 order_mem

    // ---------------------------------------------------------------- 存储器

    logic signed [31:0] dmin_mem [0:PMAX-1];
    logic [31:0]        key_mem  [0:PMAX-1];
    logic [PW-1:0]      rad_a    [0:PMAX-1];
    logic [PW-1:0]      rad_b    [0:PMAX-1];
    logic [PW-1:0]      order_mem[0:PMAX-1];

    // 小直方图：寄存器数组，读是组合的，单拍读-改-写
    logic [CNTW-1:0]    hist  [0:NB];
    logic [CNTW-1:0]    rhist [0:255];

    // ---------------------------------------------------------------- 状态与计数

    logic [3:0]         state;
    logic [AW:0]        n_total;            // N（0..PMAX）
    logic [AW:0]        n_neg;              // Nneg（桶号为负的面片数）
    logic signed [31:0] dmin_min;           // 本帧 dmin 最小值
    logic signed [31:0] dmin_max;           // 本帧 dmin 最大值
    logic [31:0]        lo_q;               // lo（>= 1，无符号）
    logic [31:0]        step_q;             // step（>= 1）

    logic               acc;                // 本拍收到一个面片

    assign acc     = s_valid && s_ready;
    assign s_ready = (state == ST_IDLE) || (state == ST_COLLECT);
    assign busy    = (state != ST_IDLE);

    // 清非负直方图的下标
    logic [NBW:0]       hc_i;

    // 求桶号一遍：k_rd 是下一个要读 dmin_mem 的下标，k_out 是已收到的商数
    logic [AW:0]        k_rd;
    logic [AW:0]        k_idx;
    logic [31:0]        k_dmin;
    logic               k_feed;             // 这一拍 k_dmin 有效
    logic [AW:0]        k_out;

    // 除法器（sru_div_floor 不许改，NW = 36 是 BITS_PER_STAGE = 4 的倍数）
    logic               dv_s_valid;
    logic               dv_s_ready;
    logic [31:0]        dv_tag_in;
    logic signed [35:0] dv_num_in;
    logic [31:0]        dv_den_in;
    logic               dv_m_valid;
    logic [31:0]        dv_m_tag;
    logic signed [35:0] dv_m_quo;

    sru_div_floor #(
        .NW(NWD), .DW(32), .TW(32), .BITS_PER_STAGE(4)
    ) u_div (
        .clk     (clk),
        .rst     (rst),
        .s_valid (dv_s_valid),
        .s_ready (dv_s_ready),
        .s_tag   (dv_tag_in),
        .s_num   (dv_num_in),
        .s_den   (dv_den_in),
        .m_valid (dv_m_valid),
        .m_ready (1'b1),                    // 内部没有反压，商按序出来
        .m_tag   (dv_m_tag),
        .m_quo   (dv_m_quo)
    );

    // 负类基数排序
    logic [1:0]         rpass;              // 0..3（第几个字节）
    logic               rph;                // 0 取面片号 / 1 计数或放置
    logic [AW:0]        ri;                 // 下一个要处理的置换下标
    logic [AW:0]        r_ra;               // 置换存储器的读地址（提前一拍发）
    logic [AW:0]        rpc;                // 已处理条数
    logic [7:0]         rc_i;               // 清桶 / 前缀的桶下标
    logic [AW:0]        rsum;               // 前缀和累加
    logic [PW-1:0]      rd_a;               // rad_a / rad_b 的读数据（同步读，1 拍）
    logic [PW-1:0]      rd_b;
    logic [PW-1:0]      pid_q;              // 当前条目的面片号
    logic [31:0]        key_rd;             // key_mem 读数据（同步读，1 拍）

    // 非负桶前缀和与放置
    logic [NBW:0]       pf_i;
    logic [CNTW-1:0]    pf_sum;
    logic [AW:0]        pp_i;
    logic [AW:0]        pp_do;
    logic [PW-1:0]      pp_pid;
    logic               pp_v;

    // 输出
    logic [AW:0]        o_iss;              // 下一个要发的读地址
    logic               o_a_v;              // 地址已发（1 位有效）
    logic [AW:0]        o_a_idx;            // 已发出地址的下标
    logic [PW-1:0]      ord_rd_q;           // order_mem 读数据（1 拍）
    logic               o_valid;
    logic [PW-1:0]      o_pid;
    logic               o_last;
    logic [AW:0]        o_sent;
    logic               out_go;

    assign out_go  = (state == ST_OUT) && (!o_valid || m_ready);
    assign m_valid = o_valid;
    assign m_pid   = o_pid;
    assign m_last  = o_last;

    // 基数排序的源数据：rpass 偶数是 rad_a、奇数是 rad_b
    wire logic [PW-1:0] rsrc_q;
    assign rsrc_q = rpass[0] ? rd_b : rd_a;

    // key_mem 的读地址（组合）：基数排序取当前条目的面片号，非负放置取 pp_i
    logic [AW-1:0]      key_addr_c;
    always_comb begin
        if (state == ST_PPLACE)
            key_addr_c = pp_i[AW-1:0];
        else
            key_addr_c = AW'(rsrc_q);
    end

    // ---------------------------------------------------------------- 存储器读口

    // dmin_mem：求桶号时顺序读
    always_ff @(posedge clk) begin
        k_dmin <= dmin_mem[k_rd[AW-1:0]];
    end

    // key_mem：基数排序按面片号随机读、非负放置时顺序读（地址来自寄存器，读延迟 1 拍）
    always_ff @(posedge clk) begin
        key_rd <= key_mem[key_addr_c];
    end

    // 负类置换双缓冲：读地址提前一拍发（r_ra），两个读口都读它
    // （只有一个用得上，另一个的多余读不影响结果）
    always_ff @(posedge clk) begin
        rd_a <= rad_a[r_ra[AW-1:0]];
        rd_b <= rad_b[r_ra[AW-1:0]];
    end

    // order_mem：输出时顺序读（1 拍）
    always_ff @(posedge clk) begin
        if (rst) begin
            ord_rd_q <= '0;
        end else if (out_go) begin
            ord_rd_q <= order_mem[o_iss[AW-1:0]];
        end
    end

    // ---------------------------------------------------------------- lo / hi / step

    // 组合算出 lo、hi - lo、step，在 ST_PREP 登记一拍。hi 可能是 2^31（lo = 2^31 - 1
    // 时按金模型要取 lo + 1），所以用 33 位有符号比较；range = hi - lo 在 [1, 2^31 - 2]。
    logic [31:0] lo_c;
    logic [31:0] rg_c;
    logic [31:0] st_c;

    always_comb begin
        logic signed [32:0] hi_c;
        logic [31:0]        lo_w;
        logic [31:0]        st_w;
        lo_w = (dmin_min < 32'sd1) ? 32'd1 : dmin_min[31:0];
        hi_c = $signed({dmin_max[31], dmin_max});
        if (hi_c <= $signed({2'b00, lo_w}))
            hi_c = $signed({2'b00, lo_w}) + 33'sd1;
        lo_c = lo_w;
        rg_c = hi_c[31:0] - lo_w;                   // >= 1，32 位装得下
        st_w = (rg_c + 32'(NB - 1)) >> NBSH;        // 被除数非负；向下取整
        if (st_w == 32'd0) st_w = 32'd1;
        st_c = st_w;
    end

    // ---------------------------------------------------------------- 状态机

    always_ff @(posedge clk) begin
        logic signed [35:0] bq;             // 商（桶号）
        logic [31:0]        key_w;          // 存进 key_mem 的键
        logic [7:0]         dig;            // 基数排序当前字节
        logic [AW-1:0]      pos;            // 放置位置

        if (rst) begin
            state       <= ST_IDLE;
            n_total     <= '0;
            n_neg       <= '0;
            dmin_min    <= 32'sh7fff_ffff;
            dmin_max    <= 32'sh8000_0000;
            lo_q        <= '0;
            step_q      <= '0;
            hc_i        <= '0;
            k_rd        <= '0;
            k_idx       <= '0;
            k_feed      <= 1'b0;
            k_out       <= '0;
            dv_s_valid  <= 1'b0;
            dv_tag_in   <= '0;
            dv_num_in   <= '0;
            dv_den_in   <= '0;
            rpass       <= '0;
            rph         <= 1'b0;
            ri          <= '0;
            r_ra        <= '0;
            rpc         <= '0;
            rc_i        <= '0;
            rsum        <= '0;
            pid_q       <= '0;
            pf_i        <= '0;
            pf_sum      <= '0;
            pp_i        <= '0;
            pp_do       <= '0;
            pp_pid      <= '0;
            pp_v        <= 1'b0;
            o_iss       <= '0;
            o_a_v       <= 1'b0;
            o_a_idx     <= '0;
            o_valid     <= 1'b0;
            o_pid       <= '0;
            o_last      <= 1'b0;
            o_sent      <= '0;
            err_overflow<= 1'b0;
        end else begin
            case (state)
                // ---------------------------------------------------- 收集
                ST_IDLE, ST_COLLECT: begin
                    if (acc) begin
                        if (int'(n_total) >= PMAX) begin
                            err_overflow <= 1'b1;       // 超出上限：丢弃，粘滞报错
                        end else begin
                            dmin_mem[n_total[AW-1:0]] <= s_dmin;
                            n_total                  <= n_total + 1'b1;
                            if (s_dmin < dmin_min) dmin_min <= s_dmin;
                            if (s_dmin > dmin_max) dmin_max <= s_dmin;
                        end
                        if (s_last) begin
                            state <= ST_HCLR;
                            hc_i  <= '0;
                        end else begin
                            state <= ST_COLLECT;
                        end
                    end
                end

                // ---------------------------------------------------- 清非负直方图
                ST_HCLR: begin
                    hist[hc_i[NBW-1:0]] <= '0;
                    if (int'(hc_i) == NB) begin
                        hc_i  <= '0;
                        state <= ST_PREP;
                    end else begin
                        hc_i <= hc_i + 1'b1;
                    end
                end

                // ---------------------------------------------------- lo / hi / step
                ST_PREP: begin
                    lo_q       <= lo_c;
                    step_q     <= st_c;
                    state      <= ST_KEY;
                    k_rd       <= '0;
                    k_out      <= '0;
                    k_feed     <= 1'b0;
                    n_neg      <= '0;
                    dv_s_valid <= 1'b0;
                end

                // ---------------------------------------------------- 求桶号并计数
                ST_KEY: begin
                    // dmin 由 dmin_mem 的读寄存器给出（见上面的存储器读口），
                    // 下一拍把 dmin - lo 送进除法器
                    k_idx      <= k_rd;
                    k_feed     <= (int'(k_rd) < int'(n_total));
                    if (int'(k_rd) < int'(n_total)) k_rd <= k_rd + 1'b1;
                    dv_s_valid <= k_feed;
                    dv_num_in  <= $signed(k_dmin) - $signed({4'b0000, lo_q});
                    dv_den_in  <= step_q;
                    dv_tag_in  <= 32'(k_idx);

                    if (dv_m_valid) begin
                        bq    = dv_m_quo;
                        // 负桶号：键 = b + 2^32（32 位无符号，类内保序）；同时把面片号
                        // 追加进负类置换的 A 缓冲（负类按 n 升序进入，稳定）
                        key_w = bq[35] ? 32'(bq + 36'd4294967296) : 32'(bq);
                        key_mem[dv_m_tag[AW-1:0]] <= key_w;
                        if (bq[35]) begin
                            rad_a[n_neg[AW-1:0]] <= dv_m_tag[PW-1:0];
                            n_neg                <= n_neg + 1'b1;
                        end else begin
                            // 非负桶号一定在 [0, NB]（见文件头第一节）
                            hist[key_w[NBW-1:0]] <= hist[key_w[NBW-1:0]] + 1'b1;
                        end
                        k_out <= k_out + 1'b1;
                        if (int'(k_out) + 1 == int'(n_total)) begin
                            rpass <= '0;
                            rph   <= 1'b0;
                            ri    <= '0;
                            rpc   <= '0;
                            rc_i  <= '0;
                            rsum  <= '0;
                            if ((int'(n_neg) == 0) && !bq[35]) begin
                                // 没有负桶号：不用基数排序
                                state  <= ST_PPREFIX;
                                pf_i   <= '0;
                                pf_sum <= '0;
                            end else begin
                                state <= ST_RCLEAR;
                            end
                        end
                    end
                end

                // ---------------------------------------------------- 基数排序：清桶
                ST_RCLEAR: begin
                    rhist[rc_i] <= '0;
                    // 把置换读地址压到 0：这一段的最后一拍 r_ra 已经是 0，下一拍
                    // （计数第一拍）的读数据就是 rad_a[0]
                    r_ra <= '0;
                    if (int'(rc_i) == 255) begin
                        rc_i  <= '0;
                        ri    <= '0;
                        rpc   <= '0;
                        rph   <= 1'b0;
                        state <= ST_RCOUNT;
                    end else begin
                        rc_i <= rc_i + 1'b1;
                    end
                end

                // ---------------------------------------------------- 基数排序：计数
                ST_RCOUNT: begin
                    if (!rph) begin
                        // 当前条目的面片号已经读出（r_ra 上一拍发的地址），
                        // 同时用组合地址读 key_mem，下一拍的 key_rd 就是它的键
                        pid_q <= rsrc_q;
                        r_ra  <= ri + 1'b1;
                        rph   <= 1'b1;
                    end else begin
                        dig = key_rd[8 * rpass +: 8];
                        rhist[dig] <= rhist[dig] + 1'b1;
                        ri  <= ri + 1'b1;
                        rpc <= rpc + 1'b1;
                        rph <= 1'b0;
                        if (int'(rpc) + 1 == int'(n_neg)) begin
                            state <= ST_RPREFIX;
                            rc_i  <= '0;
                            rsum  <= '0;
                        end
                    end
                end

                // ---------------------------------------------------- 基数排序：前缀和
                ST_RPREFIX: begin
                    rsum        <= rsum + rhist[rc_i];
                    rhist[rc_i] <= rsum;
                    r_ra        <= '0;       // 下一段（放置）从 rad_a[0] 开始读
                    if (int'(rc_i) == 255) begin
                        rc_i  <= '0;
                        ri    <= '0;
                        rpc   <= '0;
                        rph   <= 1'b0;
                        state <= ST_RSCAT;
                    end else begin
                        rc_i <= rc_i + 1'b1;
                    end
                end

                // ---------------------------------------------------- 基数排序：放置
                ST_RSCAT: begin
                    if (!rph) begin
                        pid_q <= rsrc_q;
                        r_ra  <= ri + 1'b1;
                        rph   <= 1'b1;
                    end else begin
                        dig = key_rd[8 * rpass +: 8];
                        pos = AW'(rhist[dig]);
                        // 第 4 趟直接写 order_mem（负类占据 [0, Nneg-1]），省一次搬运
                        case (rpass)
                            2'd0, 2'd2: rad_b[pos]     <= pid_q;
                            2'd1:       rad_a[pos]     <= pid_q;
                            default:    order_mem[pos] <= pid_q;
                        endcase
                        rhist[dig] <= rhist[dig] + 1'b1;
                        ri  <= ri + 1'b1;
                        rpc <= rpc + 1'b1;
                        rph <= 1'b0;
                        if (int'(rpc) + 1 == int'(n_neg)) begin
                            if (int'(rpass) == NBYTE - 1) begin
                                state  <= ST_PPREFIX;
                                rpass  <= '0;
                                pf_i   <= '0;
                                pf_sum <= '0;
                            end else begin
                                rpass <= rpass + 1'b1;
                                state <= ST_RCLEAR;
                                rc_i  <= '0;
                            end
                        end
                    end
                end

                // ---------------------------------------------------- 非负桶前缀和
                ST_PPREFIX: begin
                    pf_sum              <= pf_sum + hist[pf_i[NBW-1:0]];
                    hist[pf_i[NBW-1:0]] <= pf_sum;
                    if (int'(pf_i) == NB) begin
                        pf_i  <= '0;
                        state <= ST_PPLACE;
                        pp_i  <= '0;
                        pp_do <= '0;
                        pp_v  <= 1'b0;
                    end else begin
                        pf_i <= pf_i + 1'b1;
                    end
                end

                // ---------------------------------------------------- 非负桶放置
                ST_PPLACE: begin
                    // 1 拍读 key_mem，下一拍放置（pp_v / pp_pid / key_rd 对齐）
                    pp_pid <= pp_i[PW-1:0];
                    pp_v   <= (int'(pp_i) < int'(n_total));
                    if (int'(pp_i) < int'(n_total)) pp_i <= pp_i + 1'b1;
                    if (pp_v) begin
                        if (key_rd > 32'(NB)) begin
                            // 负桶号：第 4 趟基数排序已经写好，这里跳过
                        end else begin
                            pos = AW'(n_neg + hist[key_rd[NBW-1:0]]);
                            order_mem[pos] <= pp_pid;
                            hist[key_rd[NBW-1:0]] <= hist[key_rd[NBW-1:0]] + 1'b1;
                        end
                        pp_do <= pp_do + 1'b1;
                        if (int'(pp_do) + 1 == int'(n_total)) begin
                            state   <= ST_OUT;
                            o_iss   <= '0;
                            o_a_v   <= 1'b0;
                            o_a_idx <= '0;
                            o_valid <= 1'b0;
                            o_pid   <= '0;
                            o_last  <= 1'b0;
                            o_sent  <= '0;
                        end
                    end
                end

                // ---------------------------------------------------- 输出
                ST_OUT: begin
                    if (out_go) begin
                        o_a_v   <= (int'(o_iss) < int'(n_total));
                        o_a_idx <= o_iss;
                        if (int'(o_iss) < int'(n_total)) o_iss <= o_iss + 1'b1;
                        o_valid <= o_a_v;
                        o_pid   <= ord_rd_q;
                        o_last  <= (int'(o_a_idx) == int'(n_total) - 1);
                        if (o_valid && m_ready) o_sent <= o_sent + 1'b1;
                        if ((int'(o_sent) == int'(n_total)) && !o_valid) begin
                            state    <= ST_IDLE;
                            n_total  <= '0;
                            n_neg    <= '0;
                            dmin_min <= 32'sh7fff_ffff;
                            dmin_max <= 32'sh8000_0000;
                            o_iss    <= '0;
                            o_a_v    <= 1'b0;
                            o_a_idx  <= '0;
                            o_valid  <= 1'b0;
                            o_sent   <= '0;
                        end
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
`default_nettype wire
