`default_nettype none
// 整帧测试平台的「帧时间花在哪里」统计（只观察、不驱动 DUT）。
//
// `tb_gbuf_pipe` 与 `tb_gbuf_lanes` 各实例化一个，用层次引用把 DUT 内部的信号接到本模块的
// 输入口；统计只在 render 区间内累加（`en` 与 `render_cycles` 同一个起止），帧末由测试平台
// 调用 `report()` 打印 `TB_STAT prof_*` 行。本模块不改动 DUT 的任何输入，也不参与用例的
// 通过条件。
//
// 计数器的语义（每一组都按拍数分区，组内之和 = render 区间拍数）：
//   - 流：每个口统计 valid&&ready（正在送）、valid&&!ready（有数据但被下游挡住）、
//     !valid（没有数据）三类，三类互斥。
//   - 状态机：每个状态一档，按拍计；几档合并后的语义在 report 里注明。
//   - 位移级的装载与每一路的颜色装载各拆成四档（互斥，和 = 该级 ST_REQ + ST_LOAD 拍数）：
//     req（请求握手）、drain（换片后流水还没排空、记录被压住）、recv（排空后正在收
//     信息 / 装载记录）、ddr（排空后没有记录在收，等 DDR 数据与单元固定开销）。
//   - Hi-Z 查询口单独一组：输入口（四边形进 Hi-Z）与输出口（查询结果出来）的
//     握手 / 被挡 / 没数据拍数。cfg_hiz_en = 0 时输入口是直通寄存器那一级。
//   - 缝合单元的后台配对链（FIFO → 配对单元 → 输出级）单独一组：空 / 非空在算 /
//     非空但输出被下游挡住，三档互斥。
//   - 属主复制的「等缝合单元空闲」与缝合单元状态的交叉表：只在属主复制处于
//     S_QWAIT 的那些拍里数缝合单元的 t_state，和 = S_QWAIT 的拍数；另外数这段时间里
//     后台配对链在算 / 输出被挡的拍数。
//
// 层次引用对状态的编号：sru_owner_buf / sru_stitch / sru_tex_loader 的枚举在各自文件里，
// 这里按代码里的顺序写成常数（模块头与状态机一一对应），DUT 改动时要同步。
//
// 一帧一个仿真：计数器只在复位时清零（render 开始前 `en` 为低，不会计到别的东西）。
// 所有计数器都是 32 位；仿真时长在 10^7 拍量级，不会溢出。

module tb_gbuf_prof #(
    parameter int LANES = 1,
    parameter int NM    = LANES + 1        // DDR 主端口数：0 = 前端，1..LANES = 各路
) (
    input  wire logic          clk,
    input  wire logic          rst,
    input  wire logic          en,          // render 区间（与 render_cycles 同起止）

    // 1. 前端输出（微四边形流）与缝合单元输出（三角形流）
    input  wire logic          q_valid,
    input  wire logic          q_ready,
    input  wire logic          stm_valid,
    input  wire logic          stm_ready,

    // 5. 前端其余各级输出：拆分 / 切分 / 位置 / 法线 / 投影 / 组装
    input  wire logic          sp_valid,
    input  wire logic          sp_ready,
    input  wire logic          dc_valid,
    input  wire logic          dc_ready,
    input  wire logic          vx_valid,
    input  wire logic          vx_ready,
    input  wire logic          nt_valid,
    input  wire logic          nt_ready,
    input  wire logic          pj_valid,
    input  wire logic          pj_ready,
    input  wire logic          as_valid,
    input  wire logic          as_ready,

    // 2. 属主复制
    input  wire logic [3:0]    ow_state,    // sru_owner_buf.state
    input  wire logic          ow_s_valid,  // 收顶点
    input  wire logic          ow_s_ready,
    input  wire logic          ow_m_valid,  // 回放
    input  wire logic          ow_m_ready,
    input  wire logic [31:0]   ow_queries,  // 已有的 st_owner_queries
    input  wire logic [31:0]   ow_edge,     // 已有的 st_owner_edge
    input  wire logic [31:0]   ow_corner,   // 已有的 st_owner_corner

    // 4. 顶点位移级（sru_vertex_disp）与它的装载单元（sru_tex_loader）
    input  wire logic [1:0]    vd_state,    // 0 = ST_RUN、1 = ST_REQ、2 = ST_LOAD
    input  wire logic          vd_out_pending,  // 流水里还有顶点（out_q != 0）
    input  wire logic          vd_i_fire,   // 信息记录握手
    input  wire logic          vd_ld_fire,  // 装载记录握手
    input  wire logic          vd_s_valid,
    input  wire logic          vd_s_ready,
    input  wire logic [15:0]   vd_loads,    // DUT 自己的 st_loads
    input  wire logic          ldr_cmd_valid,
    input  wire logic          ldr_cmd_ready,

    // 3. 缝合单元（sru_stitch）
    input  wire logic [2:0]    st_state,    // t_state
    input  wire logic          st_cap_take, // sru_stitch.cap_take
    input  wire logic [1:0]    st_cap_rec,  // 0 = PIECE / 顶点记录 / PATCH_DONE
    input  wire logic          st_bg_empty, // sru_stitch.bg_empty（后台配对链空）
    input  wire logic [31:0]   st_pairs,    // sru_stitch.st_pairs_r（一帧一个仿真）

    // 6. 每一路填充：输入口 / 颜色级 / z-buffer / 路间 FIFO
    input  wire logic [LANES-1:0] ln_valid,
    input  wire logic [LANES-1:0] ln_ready,
    input  wire logic [LANES-1:0] ln_zb_ready,
    input  wire logic [LANES-1:0] ln_lq_full,
    input  wire logic [15:0]      ln_color_loads [LANES],
    input  wire logic [31:0]      ln_color_wait  [LANES],
    input  wire logic [1:0]       ct_state [LANES],       // sru_frag_color.state_q
    input  wire logic             ct_out_pending [LANES], // 流水里还有片段
    input  wire logic             ct_i_fire [LANES],
    input  wire logic             ct_ld_fire [LANES],
    input  wire logic          dp_valid,    // Hi-Z 输出 → 分发器
    input  wire logic          dp_ready,

    // 8. Hi-Z 查询口（sru_hiz 的 s_* / m_*；cfg_hiz_en = 0 时是直通寄存器那一级）
    input  wire logic          hz_s_valid,
    input  wire logic          hz_s_ready,
    input  wire logic          hz_m_valid,
    input  wire logic          hz_m_ready,

    // 7. DDR 读口（测试平台的模型一侧）
    input  wire logic          m_cmd_valid,
    input  wire logic          m_cmd_ready,
    input  wire logic          m_dat_valid,
    input  wire logic          m_dat_ready,
    input  wire logic          m_dat_last,
    input  wire logic [NM-1:0] s_cmd_valid,
    input  wire logic [NM-1:0] s_cmd_ready,
    input  wire logic [NM-1:0] s_dat_valid,
    input  wire logic [NM-1:0] s_dat_ready,

    output logic [31:0]        cycles       // 本模块数到的 render 区间拍数
);

    // ---------------------------------------------------------------- 状态编号

    // sru_owner_buf（4 位）
    localparam int OW_CLEAR  = 0;
    localparam int OW_FILL   = 1;
    localparam int OW_CORN   = 2;
    localparam int OW_CORN2  = 3;
    localparam int OW_CORN3  = 4;
    localparam int OW_PE     = 5;
    localparam int OW_PE2    = 6;
    localparam int OW_QWAIT  = 7;
    localparam int OW_QREQ   = 8;
    localparam int OW_QRSP   = 9;
    localparam int OW_PLAY0  = 10;
    localparam int OW_PLAY   = 11;
    localparam int OW_NSTATE = 12;

    // sru_stitch 顶层状态机（3 位）
    localparam int ST_IDLE  = 0;
    localparam int ST_FRAME = 1;
    localparam int ST_EV    = 2;
    localparam int ST_VERT  = 3;
    localparam int ST_GUARD = 4;        // 借位保护：等后台配对链空
    localparam int ST_QEV   = 5;
    localparam int ST_QCOLL = 6;
    localparam int ST_QSCAN = 7;

    // ---------------------------------------------------------------- 计数器

    logic [31:0] cyc;

    // 1. 两条输出流
    logic [31:0] q_fire,  q_stall,  q_idle;
    logic [31:0] stm_fire, stm_stall, stm_idle;

    // 5. 前端各级
    logic [31:0] sp_fire, sp_stall, sp_idle;
    logic [31:0] dc_fire, dc_stall, dc_idle;
    logic [31:0] vx_fire, vx_stall, vx_idle;
    logic [31:0] nt_fire, nt_stall, nt_idle;
    logic [31:0] pj_fire, pj_stall, pj_idle;
    logic [31:0] as_fire, as_stall, as_idle;

    // 2. 属主复制
    logic [31:0] ow_hist [OW_NSTATE];
    logic [31:0] ow_fill_hs;            // S_FILL 里 s_valid && s_ready
    logic [31:0] ow_play_hs;            // S_PLAY 里 m_valid && m_ready
    logic [31:0] ow_subs_q;             // 进入过 S_QWAIT 的子片数
    logic [3:0]  ow_state_d;

    // 3. 缝合单元
    logic [31:0] st_hist [8];
    logic [31:0] wait_hist [8];         // 属主复制 S_QWAIT 期间缝合单元的状态
    logic [31:0] wait_bg_calc;          // 其中后台配对链在算
    logic [31:0] wait_bg_out;           // 其中后台配对链非空、输出被下游挡住
    logic [31:0] bg_calc, bg_out, bg_idle;
    logic [31:0] st_pieces;

    // 4. 位移级
    logic [31:0] vd_loads_seen;
    logic [31:0] vd_busy;               // 门关着的拍数（状态 != ST_RUN）
    logic [31:0] vd_cur;                // 当前这次装载已经多少拍
    logic [31:0] vd_total;              // 全部装载的拍数之和
    logic [31:0] vd_max;
    logic [31:0] vd_block_all;          // s_valid && !s_ready
    logic [31:0] vd_block_load;         // 其中门关着（装载 / 排空 / 换片）
    logic [31:0] vd_block_down;         // 其中门开着、下游不 ready
    logic [31:0] vd_ddr_cmd;            // 命令未被读口接受
    logic [31:0] vd_drain;              // 装载中、流水还没排空（out_q != 0）
    logic [31:0] vd_ddr;                // 排空以后、没有记录在收（等 DDR 数据 / 固定开销）
    logic [31:0] vd_recv;               // 排空以后、正在收信息 / 装载记录
    logic [31:0] vd_req;                // ST_REQ 拍数（请求握手）
    logic [31:0] vd_ld;                 // ST_LOAD 拍数（从请求握手后到 done）
    logic [31:0] vd_ld_cur;             // 当前这次装载的 ST_LOAD 拍数
    logic [31:0] vd_ld_total;           // 全部装载的 ST_LOAD 拍数之和
    logic [31:0] vd_ld_max;
    logic        vd_was_run;

    // 6. 每一路填充
    logic [31:0] ln_fire  [LANES];
    logic [31:0] ln_stall [LANES];
    logic [31:0] ln_idle  [LANES];
    logic [31:0] ln_zb0   [LANES];
    logic [31:0] ln_full  [LANES];
    logic [31:0] ct_req   [LANES];
    logic [31:0] ct_drain [LANES];
    logic [31:0] ct_ddr   [LANES];
    logic [31:0] ct_recv  [LANES];
    logic [31:0] ct_busy  [LANES];
    logic [31:0] dp_fire, dp_stall, dp_idle;

    // 8. Hi-Z 查询口
    logic [31:0] hz_fire, hz_stall, hz_idle;
    logic [31:0] hzm_fire, hzm_stall, hzm_idle;

    // 7. DDR 读口
    logic [31:0] ddr_cmds, ddr_words, ddr_cmd_stall;
    logic [31:0] ddr_lat_sum, ddr_lat_max;
    logic [31:0] ms_cmds      [NM];
    logic [31:0] ms_words     [NM];
    logic [31:0] ms_cmd_stall [NM];
    logic [31:0] ms_lat_sum   [NM];
    logic [31:0] ms_lat_max   [NM];

    // 事件延迟用：自由运行的拍数 + 命令起始时刻队列。
    logic [31:0] tick;
    logic [31:0] lat_q [0:15];
    int          lat_wp, lat_rp, lat_cnt;
    logic [31:0] ms_start [NM];
    logic        ms_pend  [NM];
    logic [31:0] lat_now;               // 本拍算出的延迟（模型 / 主端口两个口共用，顺序无关）

    integer i;

    // ---------------------------------------------------------------- 汇总（分区，组内之和 = cyc）

    always_ff @(posedge clk) begin
        if (rst) begin
            cyc <= 32'd0;

            q_fire <= '0;  q_stall <= '0;  q_idle <= '0;
            stm_fire <= '0; stm_stall <= '0; stm_idle <= '0;

            sp_fire <= '0; sp_stall <= '0; sp_idle <= '0;
            dc_fire <= '0; dc_stall <= '0; dc_idle <= '0;
            vx_fire <= '0; vx_stall <= '0; vx_idle <= '0;
            nt_fire <= '0; nt_stall <= '0; nt_idle <= '0;
            pj_fire <= '0; pj_stall <= '0; pj_idle <= '0;
            as_fire <= '0; as_stall <= '0; as_idle <= '0;

            for (i = 0; i < OW_NSTATE; i++) ow_hist[i] <= '0;
            ow_fill_hs <= '0;
            ow_play_hs <= '0;
            ow_subs_q  <= '0;
            ow_state_d <= OW_FILL;

            for (i = 0; i < 8; i++) begin
                st_hist[i]   <= '0;
                wait_hist[i] <= '0;
            end
            wait_bg_calc <= '0;
            wait_bg_out  <= '0;
            bg_calc      <= '0;
            bg_out       <= '0;
            bg_idle      <= '0;
            st_pieces <= '0;

            vd_loads_seen <= '0;
            vd_busy       <= '0;
            vd_cur        <= '0;
            vd_total      <= '0;
            vd_max        <= '0;
            vd_block_all  <= '0;
            vd_block_load <= '0;
            vd_block_down <= '0;
            vd_ddr_cmd    <= '0;
            vd_drain      <= '0;
            vd_ddr        <= '0;
            vd_recv       <= '0;
            vd_req        <= '0;
            vd_ld         <= '0;
            vd_ld_cur     <= '0;
            vd_ld_total   <= '0;
            vd_ld_max     <= '0;
            vd_was_run    <= 1'b1;

            for (i = 0; i < LANES; i++) begin
                ln_fire[i]  <= '0;
                ln_stall[i] <= '0;
                ln_idle[i]  <= '0;
                ln_zb0[i]   <= '0;
                ln_full[i]  <= '0;
                ct_req[i]   <= '0;
                ct_drain[i] <= '0;
                ct_ddr[i]   <= '0;
                ct_recv[i]  <= '0;
                ct_busy[i]  <= '0;
            end
            dp_fire <= '0; dp_stall <= '0; dp_idle <= '0;
            hz_fire <= '0; hz_stall <= '0; hz_idle <= '0;
            hzm_fire <= '0; hzm_stall <= '0; hzm_idle <= '0;

            ddr_cmds <= '0; ddr_words <= '0; ddr_cmd_stall <= '0;
            ddr_lat_sum <= '0; ddr_lat_max <= '0;
            for (i = 0; i < NM; i++) begin
                ms_cmds[i]      <= '0;
                ms_words[i]     <= '0;
                ms_cmd_stall[i] <= '0;
                ms_lat_sum[i]   <= '0;
                ms_lat_max[i]   <= '0;
                ms_start[i]     <= '0;
                ms_pend[i]      <= 1'b0;
            end

            tick    <= 32'd0;
            lat_wp  <= 0;
            lat_rp  <= 0;
            lat_cnt <= 0;
        end else begin
            tick <= tick + 32'd1;

            if (en) begin
                cyc <= cyc + 32'd1;

                // ---- 1 / 5：三分类流 ----
                if (q_valid && q_ready)       q_fire  <= q_fire  + 32'd1;
                else if (q_valid)             q_stall <= q_stall + 32'd1;
                else                          q_idle  <= q_idle  + 32'd1;
                if (stm_valid && stm_ready)   stm_fire  <= stm_fire  + 32'd1;
                else if (stm_valid)           stm_stall <= stm_stall + 32'd1;
                else                          stm_idle  <= stm_idle  + 32'd1;

                if (sp_valid && sp_ready)     sp_fire  <= sp_fire  + 32'd1;
                else if (sp_valid)            sp_stall <= sp_stall + 32'd1;
                else                          sp_idle  <= sp_idle  + 32'd1;
                if (dc_valid && dc_ready)     dc_fire  <= dc_fire  + 32'd1;
                else if (dc_valid)            dc_stall <= dc_stall + 32'd1;
                else                          dc_idle  <= dc_idle  + 32'd1;
                if (vx_valid && vx_ready)     vx_fire  <= vx_fire  + 32'd1;
                else if (vx_valid)            vx_stall <= vx_stall + 32'd1;
                else                          vx_idle  <= vx_idle  + 32'd1;
                if (nt_valid && nt_ready)     nt_fire  <= nt_fire  + 32'd1;
                else if (nt_valid)            nt_stall <= nt_stall + 32'd1;
                else                          nt_idle  <= nt_idle  + 32'd1;
                if (pj_valid && pj_ready)     pj_fire  <= pj_fire  + 32'd1;
                else if (pj_valid)            pj_stall <= pj_stall + 32'd1;
                else                          pj_idle  <= pj_idle  + 32'd1;
                if (as_valid && as_ready)     as_fire  <= as_fire  + 32'd1;
                else if (as_valid)            as_stall <= as_stall + 32'd1;
                else                          as_idle  <= as_idle  + 32'd1;

                // ---- 2：属主复制 ----
                if (ow_state < 4'(OW_NSTATE))
                    ow_hist[ow_state] <= ow_hist[ow_state] + 32'd1;
                if ((ow_state == 4'(OW_FILL)) && ow_s_valid && ow_s_ready)
                    ow_fill_hs <= ow_fill_hs + 32'd1;
                if ((ow_state == 4'(OW_PLAY)) && ow_m_valid && ow_m_ready)
                    ow_play_hs <= ow_play_hs + 32'd1;
                if ((ow_state == 4'(OW_QWAIT)) && (ow_state_d != 4'(OW_QWAIT)))
                    ow_subs_q <= ow_subs_q + 32'd1;
                ow_state_d <= ow_state;

                // ---- 3：缝合单元 ----
                st_hist[st_state] <= st_hist[st_state] + 32'd1;
                // 后台配对链：空 / 非空且输出被挡 / 非空在算（三档互斥，和 = render 拍数）
                if (st_bg_empty)                  bg_idle <= bg_idle + 32'd1;
                else if (stm_valid && !stm_ready)  bg_out  <= bg_out  + 32'd1;
                else                               bg_calc <= bg_calc + 32'd1;
                if (ow_state == 4'(OW_QWAIT)) begin
                    wait_hist[st_state] <= wait_hist[st_state] + 32'd1;
                    if (!st_bg_empty && stm_valid && !stm_ready)
                        wait_bg_out  <= wait_bg_out  + 32'd1;
                    else if (!st_bg_empty)
                        wait_bg_calc <= wait_bg_calc + 32'd1;
                end
                if ((st_state == 3'(ST_IDLE)) && st_cap_take && (st_cap_rec == 2'd0))
                    st_pieces <= st_pieces + 32'd1;

                // ---- 4：位移级 ----
                if (vd_state != 2'd0) begin
                    vd_busy <= vd_busy + 32'd1;
                    if (vd_was_run) begin
                        vd_loads_seen <= vd_loads_seen + 32'd1;
                        vd_cur        <= 32'd1;
                    end else begin
                        vd_cur <= vd_cur + 32'd1;
                    end
                    vd_was_run <= 1'b0;
                end else begin
                    if (!vd_was_run) begin
                        vd_total <= vd_total + vd_cur;
                        if (vd_cur > vd_max) vd_max <= vd_cur;
                    end
                    vd_was_run <= 1'b1;
                end
                // 装载这一段分四档（互斥，和 = ST_REQ + ST_LOAD 拍数）：
                //   req    请求握手
                //   drain  换片后流水还没排空（out_q != 0，记录被压住）
                //   recv   排空以后正在收信息 / 装载记录（握手拍）
                //   ddr    排空以后没有记录在收（等 DDR 数据与装载单元固定开销）
                if (vd_state == 2'd1) vd_req <= vd_req + 32'd1;
                if (vd_state == 2'd2) begin
                    vd_ld <= vd_ld + 32'd1;
                    if (vd_out_pending) begin
                        vd_drain <= vd_drain + 32'd1;
                    end else if (vd_i_fire || vd_ld_fire) begin
                        vd_recv <= vd_recv + 32'd1;
                    end else begin
                        vd_ddr <= vd_ddr + 32'd1;
                    end
                    if (vd_was_run) vd_ld_cur <= 32'd1;
                    else             vd_ld_cur <= vd_ld_cur + 32'd1;
                end
                if ((vd_state != 2'd2) && (vd_ld_cur != 0)) begin
                    vd_ld_total <= vd_ld_total + vd_ld_cur;
                    if (vd_ld_cur > vd_ld_max) vd_ld_max <= vd_ld_cur;
                    vd_ld_cur   <= 32'd0;
                end
                if (vd_s_valid && !vd_s_ready) begin
                    vd_block_all <= vd_block_all + 32'd1;
                    if (vd_state != 2'd0) vd_block_load  <= vd_block_load  + 32'd1;
                    else                  vd_block_down  <= vd_block_down  + 32'd1;
                end
                if (vd_state != 2'd0) begin
                    if (ldr_cmd_valid && !ldr_cmd_ready)
                        vd_ddr_cmd <= vd_ddr_cmd + 32'd1;
                end

                // ---- 6：每一路填充 ----
                for (i = 0; i < LANES; i++) begin
                    if (ln_valid[i] && ln_ready[i])   ln_fire[i]  <= ln_fire[i]  + 32'd1;
                    else if (ln_valid[i])             ln_stall[i] <= ln_stall[i] + 32'd1;
                    else                              ln_idle[i]  <= ln_idle[i]  + 32'd1;
                    if (!ln_zb_ready[i])              ln_zb0[i]   <= ln_zb0[i]   + 32'd1;
                    if (ln_lq_full[i])                ln_full[i]  <= ln_full[i]  + 32'd1;
                    if (ct_state[i] != 2'd0) begin
                        ct_busy[i] <= ct_busy[i] + 32'd1;
                        if (ct_state[i] == 2'd1) begin
                            ct_req[i] <= ct_req[i] + 32'd1;
                        end else if (ct_out_pending[i]) begin
                            ct_drain[i] <= ct_drain[i] + 32'd1;
                        end else if (ct_i_fire[i] || ct_ld_fire[i]) begin
                            ct_recv[i] <= ct_recv[i] + 32'd1;
                        end else begin
                            ct_ddr[i] <= ct_ddr[i] + 32'd1;
                        end
                    end
                end
                if (dp_valid && dp_ready)      dp_fire  <= dp_fire  + 32'd1;
                else if (dp_valid)             dp_stall <= dp_stall + 32'd1;
                else                           dp_idle  <= dp_idle  + 32'd1;

                // ---- 8：Hi-Z 查询口（输入 = 四边形进 Hi-Z，输出 = 查询结果出来）----
                if (hz_s_valid && hz_s_ready)   hz_fire  <= hz_fire  + 32'd1;
                else if (hz_s_valid)            hz_stall <= hz_stall + 32'd1;
                else                            hz_idle  <= hz_idle  + 32'd1;
                if (hz_m_valid && hz_m_ready)   hzm_fire  <= hzm_fire  + 32'd1;
                else if (hz_m_valid)            hzm_stall <= hzm_stall + 32'd1;
                else                            hzm_idle  <= hzm_idle  + 32'd1;

                // ---- 7：DDR 读口 ----
                if (m_cmd_valid && !m_cmd_ready)
                    ddr_cmd_stall <= ddr_cmd_stall + 32'd1;
                if (m_cmd_valid && m_cmd_ready) begin
                    ddr_cmds <= ddr_cmds + 32'd1;
                    if (lat_cnt < 16) begin
                        lat_q[lat_wp] <= tick;
                        lat_wp  <= (lat_wp == 15) ? 0 : lat_wp + 1;
                    end
                end
                if (m_dat_valid && m_dat_ready) begin
                    ddr_words <= ddr_words + 32'd1;
                    if (m_dat_last && (lat_cnt != 0)) begin
                        lat_now = tick - lat_q[lat_rp];
                        lat_rp  <= (lat_rp == 15) ? 0 : lat_rp + 1;
                        ddr_lat_sum <= ddr_lat_sum + lat_now;
                        if (lat_now > ddr_lat_max) ddr_lat_max <= lat_now;
                    end
                end
                // 同一拍收命令与结束突发：入队 / 出队各算一次，计数不能写成两条独立赋值
                case ({m_cmd_valid && m_cmd_ready,
                       m_dat_valid && m_dat_ready && m_dat_last})
                    2'b10:   lat_cnt <= lat_cnt + 1;
                    2'b01:   lat_cnt <= lat_cnt - 1;
                    default: ;
                endcase
                for (i = 0; i < NM; i++) begin
                    if (s_cmd_valid[i] && !s_cmd_ready[i])
                        ms_cmd_stall[i] <= ms_cmd_stall[i] + 32'd1;
                    if (s_cmd_valid[i] && s_cmd_ready[i]) begin
                        ms_cmds[i] <= ms_cmds[i] + 32'd1;
                        ms_start[i] <= tick;
                    end
                    if (s_dat_valid[i] && s_dat_ready[i]) begin
                        ms_words[i] <= ms_words[i] + 32'd1;
                        if (m_dat_last && ms_pend[i]) begin
                            lat_now = tick - ms_start[i];
                            ms_lat_sum[i] <= ms_lat_sum[i] + lat_now;
                            if (lat_now > ms_lat_max[i]) ms_lat_max[i] <= lat_now;
                        end
                    end
                    // 一个主端口同时只有一条命令在途（两个装载单元都是一个命令等到最后一个字）；
                    // 同一拍来新命令与结束旧命令时，延迟按旧的算，起点按新的记。
                    case ({s_cmd_valid[i] && s_cmd_ready[i],
                           s_dat_valid[i] && s_dat_ready[i] && m_dat_last})
                        2'b10:   ms_pend[i] <= 1'b1;
                        2'b01:   ms_pend[i] <= 1'b0;
                        default: ;
                    endcase
                end
            end
        end
    end

    // ---------------------------------------------------------------- 打印

    task automatic report(input longint unsigned render_cycles);
        int k;
        logic [31:0] ow_sum, wait_sum;
        begin
            ow_sum   = 0;
            wait_sum = 0;
            for (k = 0; k < OW_NSTATE; k++) ow_sum = ow_sum + ow_hist[k];
            for (k = 0; k < 8; k++)         wait_sum = wait_sum + wait_hist[k];

            $display("TB_STAT prof_window render_cycles=%0d counted=%0d diff=%0d",
                     render_cycles, cyc, render_cycles - cyc);

            // 1. 两条输出流
            $display("TB_STAT prof_front_out q_fire=%0d q_stall=%0d q_idle=%0d stm_fire=%0d stm_stall=%0d stm_idle=%0d",
                     q_fire, q_stall, q_idle, stm_fire, stm_stall, stm_idle);

            // 5. 前端其余各级
            $display("TB_STAT prof_stage split_fire=%0d split_stall=%0d split_idle=%0d dicer_fire=%0d dicer_stall=%0d dicer_idle=%0d",
                     sp_fire, sp_stall, sp_idle, dc_fire, dc_stall, dc_idle);
            $display("TB_STAT prof_stage pos_fire=%0d pos_stall=%0d pos_idle=%0d normal_fire=%0d normal_stall=%0d normal_idle=%0d",
                     vx_fire, vx_stall, vx_idle, nt_fire, nt_stall, nt_idle);
            $display("TB_STAT prof_stage project_fire=%0d project_stall=%0d project_idle=%0d assemble_fire=%0d assemble_stall=%0d assemble_idle=%0d",
                     pj_fire, pj_stall, pj_idle, as_fire, as_stall, as_idle);

            // 2. 属主复制：12 个状态，和 = render 拍数
            $display("TB_STAT prof_owner_states clear=%0d fill=%0d corn=%0d corn2=%0d corn3=%0d pe=%0d pe2=%0d qwait=%0d qreq=%0d qrsp=%0d play0=%0d play=%0d sum=%0d",
                     ow_hist[OW_CLEAR], ow_hist[OW_FILL], ow_hist[OW_CORN],
                     ow_hist[OW_CORN2], ow_hist[OW_CORN3], ow_hist[OW_PE],
                     ow_hist[OW_PE2], ow_hist[OW_QWAIT],
                     ow_hist[OW_QREQ], ow_hist[OW_QRSP], ow_hist[OW_PLAY0],
                     ow_hist[OW_PLAY], ow_sum);
            // 2. 属主复制：按用途合并（互斥，和 = render 拍数）
            $display("TB_STAT prof_owner recv_hs=%0d recv_idle=%0d corner_tab=%0d wait_stitch=%0d query=%0d replay_hs=%0d replay_stall=%0d other=%0d sum=%0d",
                     ow_fill_hs,
                     ow_hist[OW_FILL] - ow_fill_hs,
                     ow_hist[OW_CORN] + ow_hist[OW_CORN2] + ow_hist[OW_CORN3],
                     ow_hist[OW_QWAIT],
                     ow_hist[OW_QREQ] + ow_hist[OW_QRSP],
                     ow_play_hs,
                     ow_hist[OW_PLAY] - ow_play_hs,
                     ow_hist[OW_CLEAR] + ow_hist[OW_PE] + ow_hist[OW_PE2] +
                     ow_hist[OW_PLAY0],
                     ow_sum);
            $display("TB_STAT prof_owner_count subs=%0d subs_query=%0d queries=%0d edge_hits=%0d corner_changed=%0d",
                     ow_hist[OW_PE], ow_subs_q, ow_queries, ow_edge, ow_corner);

            // 3. 缝合单元：8 个顶层状态，和 = render 拍数（guard = 借位保护等待）
            $display("TB_STAT prof_stitch idle=%0d frame=%0d dir=%0d vert=%0d guard=%0d qev=%0d qcoll=%0d qscan=%0d sum=%0d",
                     st_hist[ST_IDLE], st_hist[ST_FRAME], st_hist[ST_EV],
                     st_hist[ST_VERT], st_hist[ST_GUARD], st_hist[ST_QEV],
                     st_hist[ST_QCOLL], st_hist[ST_QSCAN],
                     st_hist[ST_IDLE] + st_hist[ST_FRAME] + st_hist[ST_EV] +
                     st_hist[ST_VERT] + st_hist[ST_GUARD] + st_hist[ST_QEV] +
                     st_hist[ST_QCOLL] + st_hist[ST_QSCAN]);
            // 3. 后台配对链：在算 / 输出被挡 / 空（三档互斥，和 = render 拍数）
            $display("TB_STAT prof_stitch_bg calc=%0d out=%0d empty=%0d sum=%0d",
                     bg_calc, bg_out, bg_idle,
                     bg_calc + bg_out + bg_idle);
            $display("TB_STAT prof_stitch_out fire=%0d stall=%0d pieces=%0d pairs=%0d tris=%0d",
                     stm_fire, stm_stall, st_pieces, st_pairs, stm_fire);
            $display("TB_STAT prof_owner_wait idle=%0d frame=%0d dir=%0d vert=%0d guard=%0d qev=%0d qcoll=%0d qscan=%0d sum=%0d bg_calc=%0d bg_out=%0d",
                     wait_hist[ST_IDLE], wait_hist[ST_FRAME], wait_hist[ST_EV],
                     wait_hist[ST_VERT], wait_hist[ST_GUARD], wait_hist[ST_QEV],
                     wait_hist[ST_QCOLL], wait_hist[ST_QSCAN], wait_sum,
                     wait_bg_calc, wait_bg_out);

            // 4. 位移级：装载这一段拆成 req（请求握手）/ drain（等流水排空）/
            //    ddr（排空后等 DDR 数据与固定开销）/ recv（收信息与装载记录）。
            $display("TB_STAT prof_disp loads=%0d dut_loads=%0d busy=%0d req=%0d drain=%0d ddr=%0d recv=%0d block_all=%0d block_load=%0d block_down=%0d load_total=%0d load_max=%0d",
                     vd_loads_seen, vd_loads, vd_busy, vd_req, vd_drain, vd_ddr,
                     vd_recv, vd_block_all, vd_block_load, vd_block_down,
                     vd_total, vd_max);
            $display("TB_STAT prof_disp_load_dur total=%0d max=%0d sum_check=%0d",
                     vd_ld_total, vd_ld_max,
                     vd_req + vd_drain + vd_ddr + vd_recv - vd_busy);
            $display("TB_STAT prof_disp_ddr cmd_stall=%0d", vd_ddr_cmd);

            // 6. 每一路填充
            for (k = 0; k < LANES; k++) begin
                $display("TB_STAT prof_lane lane=%0d in_fire=%0d in_stall=%0d in_idle=%0d color_loads=%0d color_wait=%0d zb_not_ready=%0d fifo_full=%0d",
                         k, ln_fire[k], ln_stall[k], ln_idle[k],
                         ln_color_loads[k], ln_color_wait[k], ln_zb0[k], ln_full[k]);
                // 颜色级与位移级同样的四档：请求握手 / 等流水排空 / 等 DDR / 收记录。
                $display("TB_STAT prof_color lane=%0d loads=%0d busy=%0d req=%0d drain=%0d ddr=%0d recv=%0d wait=%0d sum=%0d",
                         k, ln_color_loads[k], ct_busy[k], ct_req[k], ct_drain[k],
                         ct_ddr[k], ct_recv[k], ln_color_wait[k],
                         ct_req[k] + ct_drain[k] + ct_ddr[k] + ct_recv[k]);
            end
            $display("TB_STAT prof_dispatch fire=%0d stall=%0d idle=%0d",
                     dp_fire, dp_stall, dp_idle);
            $display("TB_STAT prof_hiz in_fire=%0d in_stall=%0d in_idle=%0d out_fire=%0d out_stall=%0d out_idle=%0d",
                     hz_fire, hz_stall, hz_idle, hzm_fire, hzm_stall, hzm_idle);

            // 7. DDR 读口
            $display("TB_STAT prof_ddr cmd=%0d words=%0d cmd_stall=%0d lat_sum=%0d lat_max=%0d lat_avg=%0d",
                     ddr_cmds, ddr_words, ddr_cmd_stall, ddr_lat_sum, ddr_lat_max,
                     (ddr_cmds != 0) ? (ddr_lat_sum / ddr_cmds) : 0);
            for (k = 0; k < NM; k++) begin
                if (k == 0)
                    $display("TB_STAT prof_ddr_master port=front cmd=%0d words=%0d cmd_stall=%0d lat_sum=%0d lat_max=%0d lat_avg=%0d",
                             ms_cmds[k], ms_words[k], ms_cmd_stall[k],
                             ms_lat_sum[k], ms_lat_max[k],
                             (ms_cmds[k] != 0) ? (ms_lat_sum[k] / ms_cmds[k]) : 0);
                else
                    $display("TB_STAT prof_ddr_master port=lane%0d cmd=%0d words=%0d cmd_stall=%0d lat_sum=%0d lat_max=%0d lat_avg=%0d",
                             k - 1, ms_cmds[k], ms_words[k], ms_cmd_stall[k],
                             ms_lat_sum[k], ms_lat_max[k],
                             (ms_cmds[k] != 0) ? (ms_lat_sum[k] / ms_cmds[k]) : 0);
            end
        end
    endtask

endmodule
`default_nettype wire
