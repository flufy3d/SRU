`default_nettype none
// 片段颜色级：把 G-buffer 打包后的参数模式字（低 16 位 = (u8 << 8) | v8）换成
// 颜色模式字（低 16 位 = (r5 << 11) | (g6 << 5) | b5）。高 48 位原样不动。
//
// 一、组成与数据流
//
//   片段 → sru_tex_sample(KIND = 2) 按 (u8, v8) 在这片的 RGB565 贴图块上采样
//        → 低 16 位换成采样结果 → 输出
//   sru_tex_sample 自带 16 级流水（输入、乘 63/64、稠密下标、块内下标、v 方向移位、
//   线性下标、读口选择、读字、选纹素字节、选口、差、乘、加、差、乘、加）。级本身
//   不再加流水：输出的高 48 位与 user 走采样单元的 user 口（48 + UW 位），
//   与颜色逐拍对齐。所以这一级是 16 级流水、每拍一个片段。
//
//   采样单元内部的两个抽头地址公式与 texfetch.color_addr 相同（t8 * 64、
//   i0 = p >> 8、f = p & 255、块内下标 i >> (6 - lvl)），混合按通道、Q8 权重、
//   一次算术右移 16。结果与 sru/core/texfetch.color_sample_565（也就是
//   golden.sample_patch_map_565 在稠密图上的结果）逐位相同。本模块没有乘法器，
//   采样单元里颜色一支有 9 个（每通道 3 个）。
//
//   采样坐标：u8 = s_word[15:8]、v8 = s_word[7:0]，直接接采样单元的 s_u / s_v
//   低 8 位（KIND 2 忽略高 8 位）。
//
// 二、面片门与装载
//
//   只有与已装载面片号相同的片段才进流水。来一个不同面片号（或 frame_start
//   之后的第一个片段）时门立即关上：不再收片段，等流水里已收的片段全部出去
//   （用「已收未出」计数器判断，最多 16 个），再向 sru_tex_loader 发一个
//   want_color = 1（不要位移、不要 alpha、因此也不要边界记录）的请求。
//   收到 done（信息记录的 i_done 或最后一条装载记录的 ld_done）后开门。
//   同一片第二次到达（中间隔了别的片）会重新装载；frame_start 之后的第一片
//   即使与上一帧最后一片同号也重新装载。
//
//   kind = 2 的装载记录写入采样单元的贴图块缓冲；信息记录里的 color_lvl 是
//   这一片的**有效等级**（常数块记 0），存下来给整片的采样用。常数颜色块由
//   装载单元合成一条 word = 0、last = 1 的记录（低 16 位是常数值），采样单元
//   在等级 0 下四个抽头落在同一个纹素，混合恰好还原它，所以不需要另走一条路。
//
//   换片的固定开销（DDR 回数据的等待另计）：
//     门关上后等流水排空          0..16 拍（已收未出的片段数）
//     检测换片 + 请求握手         1..2 拍
//     装载单元目录命中            4 拍（PREP、INFO、块开始、块结束）
//     装载单元目录不命中          6 拍（多 2 拍读目录字）
//     常数块                      +1 拍（ST_CONST）
//   上面是不含 DDR 回数据等待的固定拍数；颜色块每个字还要等 DDR（测试平台的
//   读口模型每字之间另有随机空拍）。
//
// 三、旁路
//
//   cfg_color_en = 0：输入经两项深度的 skid（与 sru_stream_reg 同一结构）到输出，
//   高 48 位与 user 都不变，不发装载请求、不发 DDR 读命令；采样单元收不到 valid，
//   不动作。此时 st_loads / st_wait 恒 0、busy 恒 0。
//   旁路也用 skid 而不是一级寄存器：m_ready 只到 skid 自己的使能（1 位寄存器），
//   不组合地进上游寄存器片的使能，也不直接进 m_* 的负载。
//   旁路的数据带 tag / user 一起走，延迟是 1 或 2 拍都不影响下游（下游按 valid 收）。
//
// 四、统计
//
//   st_loads：本帧发出的装载请求数（frame_start 清零，饱和在 65535）。
//   st_wait ：本帧「有一个片段在门口等着、因为门关着或正在装载而没被收下」的
//             拍数（frame_start 清零，饱和在 2^32 − 1）。下游反压造成的停等
//             不算（那不是装载）。
//
// 五、握手与复位
//
//   s_ready / m_valid 都不组合依赖同一通道的 ready：m_valid 是采样单元的输出
//   寄存器；s_ready 依赖下游 m_ready（经过采样单元的 s_ready），这是允许的方向。
//   装载请求 valid 由状态寄存器给出，拉高后保持到握手。数据寄存器不复位；
//   状态、valid、计数器、已装载面片号在同步高有效复位里置位，没有上电初值。
module sru_frag_color #(
    parameter int UW = 16
) (
    input  wire logic         clk,
    input  wire logic         rst,              // 同步、高有效
    input  wire logic         cfg_color_en,     // 0 = 整级旁路
    input  wire logic [24:0]  cfg_tex_base,
    input  wire logic [24:0]  cfg_dir_words,
    input  wire logic [24:0]  cfg_bnd_base,     // 交给装载单元；本级不要边界记录
    input  wire logic         frame_start,      // 单拍：忘掉已装载的面片
    // 片段（同一面片的片段大体连续）
    input  wire logic         s_valid,
    output logic              s_ready,
    input  wire logic [13:0]  s_pid,
    input  wire logic [63:0]  s_word,           // 参数模式：低 16 位 = (u8 << 8) | v8
    input  wire logic [UW-1:0] s_user,
    output logic              m_valid,
    input  wire logic         m_ready,
    output logic [63:0]       m_word,           // 低 16 位换成 RGB565，高 48 位不变
    output logic [UW-1:0]     m_user,
    // DDR 读口（核心侧，直通 sru_tex_loader）
    output logic              rd_cmd_valid,
    input  wire logic         rd_cmd_ready,
    output logic [24:0]       rd_cmd_addr,
    output logic [6:0]        rd_cmd_len,
    input  wire logic         rd_dat_valid,
    output logic              rd_dat_ready,
    input  wire logic [511:0] rd_dat_data,
    input  wire logic         rd_dat_last,
    // 状态
    output logic              busy,
    output logic [15:0]       st_loads,         // 本帧装载次数（饱和）
    output logic [31:0]       st_wait           // 本帧因装载（含排空）挡住输入的拍数
);

    localparam int VW = 48 + UW;                // 高 48 位 G-buffer 字段 + user

    // 随采样带过去的数据。低 16 位由采样结果替换，所以不带进 user。
    typedef struct packed {
        logic [47:0]   hi;                      // s_word[63:16]
        logic [UW-1:0] user;
    } frag_t;

    // ---------------------------------------------------------------- 门与流水
    localparam logic [1:0] ST_RUN   = 2'd0;     // 收片段
    localparam logic [1:0] ST_DRAIN = 2'd1;     // 等流水排空
    localparam logic [1:0] ST_REQ   = 2'd2;     // 装载请求握手
    localparam logic [1:0] ST_LOAD  = 2'd3;     // 收信息与颜色块

    logic [1:0]  state_q;
    logic        loaded_q;                      // cur_pid_q 这一片已装好
    logic [13:0] cur_pid_q;                     // 已装载（或正在装载）的面片号
    logic [13:0] want_pid_q;                    // 这次要装载的面片号
    logic        ld_busy_q;                     // 装载请求进行中
    logic        stale_q;                       // 装载中来了 frame_start
    logic [15:0] st_loads_q;
    logic [31:0] st_wait_q;
    logic [4:0]  out_q;                         // 已收未出的片段数（最多 16）
    logic [2:0]  lvl_q;                         // 这一片的颜色等级（有效等级）

    frag_t       pl_in;

    always_comb begin
        pl_in.hi   = s_word[63:16];
        pl_in.user = s_user;
    end

    // ---------------------------------------------------------------- 采样单元
    logic          smp_s_valid, smp_s_ready;
    logic [2:0]    smp_s_lvl;
    logic [15:0]   smp_s_u, smp_s_v;
    logic [VW-1:0] smp_s_user;
    logic          smp_m_valid, smp_m_ready;
    logic [15:0]   smp_m_data;
    logic [VW-1:0] smp_m_user;
    logic          smp_ld_valid;
    logic [6:0]    smp_ld_word;
    logic [511:0]  smp_ld_data;

    sru_tex_sample #(.KIND(2), .UW(VW)) u_sample (
        .clk      (clk),
        .rst      (rst),
        .ld_valid (smp_ld_valid),
        .ld_word  (smp_ld_word),
        .ld_data  (smp_ld_data),
        .s_valid  (smp_s_valid),
        .s_ready  (smp_s_ready),
        .s_lvl    (smp_s_lvl),
        .s_u      (smp_s_u),
        .s_v      (smp_s_v),
        .s_user   (smp_s_user),
        .m_valid  (smp_m_valid),
        .m_ready  (smp_m_ready),
        .m_data   (smp_m_data),
        .m_user   (smp_m_user)
    );

    frag_t smp_pay;
    assign smp_pay = smp_m_user;

    // ---------------------------------------------------------------- 装载单元
    logic        ldr_s_valid, ldr_s_ready;
    logic [13:0] ldr_s_patch;
    logic        ldr_i_valid, ldr_i_ready;
    logic [13:0] ldr_i_patch;
    logic [2:0]  ldr_i_disp_lvl, ldr_i_color_lvl, ldr_i_alpha_lvl, ldr_i_flags;
    logic signed [31:0] ldr_i_step;
    logic        ldr_i_done;
    logic        ldr_ld_valid, ldr_ld_ready;
    logic [1:0]  ldr_ld_kind;
    logic [6:0]  ldr_ld_word;
    logic [511:0] ldr_ld_data;
    logic        ldr_ld_last, ldr_ld_done;
    logic        ldr_busy;

    sru_tex_loader u_loader (
        .clk          (clk),
        .rst          (rst),
        .cfg_tex_base (cfg_tex_base),
        .cfg_dir_words(cfg_dir_words),
        .cfg_bnd_base (cfg_bnd_base),
        .frame_start  (frame_start),
        .s_valid      (ldr_s_valid),
        .s_ready      (ldr_s_ready),
        .s_patch      (ldr_s_patch),
        .s_want_disp  (1'b0),
        .s_want_color (1'b1),
        .s_want_alpha (1'b0),
        .rd_cmd_valid (rd_cmd_valid),
        .rd_cmd_ready (rd_cmd_ready),
        .rd_cmd_addr  (rd_cmd_addr),
        .rd_cmd_len   (rd_cmd_len),
        .rd_dat_valid (rd_dat_valid),
        .rd_dat_ready (rd_dat_ready),
        .rd_dat_data  (rd_dat_data),
        .rd_dat_last  (rd_dat_last),
        .i_valid      (ldr_i_valid),
        .i_ready      (ldr_i_ready),
        .i_patch      (ldr_i_patch),
        .i_disp_lvl   (ldr_i_disp_lvl),
        .i_color_lvl  (ldr_i_color_lvl),
        .i_alpha_lvl  (ldr_i_alpha_lvl),
        .i_flags      (ldr_i_flags),
        .i_step_q16   (ldr_i_step),
        .i_done       (ldr_i_done),
        .ld_valid     (ldr_ld_valid),
        .ld_ready     (ldr_ld_ready),
        .ld_kind      (ldr_ld_kind),
        .ld_word      (ldr_ld_word),
        .ld_data      (ldr_ld_data),
        .ld_last      (ldr_ld_last),
        .ld_done      (ldr_ld_done),
        .busy         (ldr_busy)
    );

    // ---------------------------------------------------------------- 握手
    logic gate_same;
    logic norm_s_ready;
    logic accept_norm;

    assign gate_same    = loaded_q && (s_pid == cur_pid_q);
    assign norm_s_ready = !rst && (state_q == ST_RUN) && gate_same && smp_s_ready;

    assign accept_norm = s_valid && s_ready && cfg_color_en;
    assign smp_s_valid = accept_norm;
    assign smp_s_lvl   = lvl_q;
    assign smp_s_u     = {8'd0, s_word[15:8]};   // u8
    assign smp_s_v     = {8'd0, s_word[7:0]};    // v8
    assign smp_s_user  = pl_in;

    assign smp_m_ready = m_ready;

    // 旁路：两项深度的 skid（结构照 sru_stream_reg）。s_ready 是寄存器输出，
    // m_valid 是输出寄存器的 valid，两边都不组合依赖 m_ready。
    logic          bp_s_ready;
    logic          bp_m_valid;
    logic [63:0]   bp_m_word;
    logic [UW-1:0] bp_m_user;
    logic [63:0]   bp_skid_word;
    logic [UW-1:0] bp_skid_user;

    wire logic bp_accept = !cfg_color_en && s_valid && bp_s_ready;

    always_ff @(posedge clk) begin
        if (rst) begin
            bp_s_ready   <= 1'b1;
            bp_m_valid   <= 1'b0;
            bp_m_word    <= '0;
            bp_m_user    <= '0;
            bp_skid_word <= '0;
            bp_skid_user <= '0;
        end else if (bp_s_ready) begin
            // 输入级可以接收：skid 一定是空的。
            if (bp_accept) begin
                if (!bp_m_valid || m_ready) begin
                    bp_m_valid <= 1'b1;
                    bp_m_word  <= s_word;
                    bp_m_user  <= s_user;
                end else begin
                    bp_skid_word <= s_word;
                    bp_skid_user <= s_user;
                    bp_s_ready   <= 1'b0;
                end
            end else if (m_ready) begin
                bp_m_valid <= 1'b0;
            end
        end else if (m_ready) begin
            bp_m_valid <= 1'b1;
            bp_m_word  <= bp_skid_word;
            bp_m_user  <= bp_skid_user;
            bp_s_ready <= 1'b1;
        end
    end

    assign s_ready = cfg_color_en ? norm_s_ready
                                  : (!rst && bp_s_ready);

    always_comb begin
        if (cfg_color_en) begin
            m_valid = smp_m_valid;
            m_word  = {smp_pay.hi, smp_m_data};
            m_user  = smp_pay.user;
        end else begin
            m_valid = bp_m_valid;
            m_word  = bp_m_word;
            m_user  = bp_m_user;
        end
    end

    // 已收未出计数：正常通路里进 / 出各算一次（旁路不经过它）。
    logic out_inc, out_dec;
    assign out_inc = accept_norm;
    assign out_dec = smp_m_valid && m_ready;

    // ---------------------------------------------------------------- 装载握手
    assign ldr_s_valid  = (state_q == ST_REQ);
    assign ldr_s_patch  = want_pid_q;

    assign ldr_i_ready  = (state_q == ST_LOAD);
    assign ldr_ld_ready = (state_q == ST_LOAD);

    // 只要颜色块：kind = 2 的装载记录进采样缓冲。
    assign smp_ld_valid = (state_q == ST_LOAD) && ldr_ld_valid && (ldr_ld_kind == 2'd2);
    assign smp_ld_word  = ldr_ld_word;
    assign smp_ld_data  = ldr_ld_data;

    logic done_now;
    assign done_now = (ldr_i_valid && ldr_i_ready && ldr_i_done)
                   || (ldr_ld_valid && ldr_ld_ready && ldr_ld_done);

    assign st_loads = st_loads_q;
    assign st_wait  = st_wait_q;

    // busy = 门关着（装载 / 换片 / 排空），旁路恒 0。第一个片段到达时才把
    // 「还没装载」算成忙，空闲时不忙，frame_start 才能通过测试平台的忙判断。
    assign busy = cfg_color_en
                ? ((state_q != ST_RUN) || (s_valid && !gate_same))
                : 1'b0;

    // ---------------------------------------------------------------- 状态机
    always_ff @(posedge clk) begin
        if (rst) begin
            state_q    <= ST_RUN;
            loaded_q   <= 1'b0;
            cur_pid_q  <= 14'd0;
            want_pid_q <= 14'd0;
            ld_busy_q  <= 1'b0;
            stale_q    <= 1'b0;
            st_loads_q <= 16'd0;
            st_wait_q  <= 32'd0;
            out_q      <= 5'd0;
            lvl_q      <= 3'd0;
        end else begin
            // 出队的片段数（与后面状态机无关，单独更新）。
            case ({out_inc, out_dec})
                2'b10:   out_q <= out_q + 5'd1;
                2'b01:   out_q <= out_q - 5'd1;
                default: out_q <= out_q;
            endcase

            // 本帧因装载挡住输入的拍数。
            if (s_valid && busy && cfg_color_en) begin
                if (st_wait_q != 32'hFFFF_FFFF)
                    st_wait_q <= st_wait_q + 32'd1;
            end

            if (frame_start) begin
                // 这一帧从头算；装载中的请求不撤销，但完成后不算已装载。
                loaded_q   <= 1'b0;
                st_loads_q <= 16'd0;
                st_wait_q  <= 32'd0;
                if (state_q == ST_LOAD) stale_q <= 1'b1;
            end

            case (state_q)
                ST_RUN: begin
                    if (s_valid && cfg_color_en && !gate_same) begin
                        want_pid_q <= s_pid;
                        state_q    <= ST_DRAIN;
                    end
                end

                ST_DRAIN: begin
                    if (frame_start) begin
                        // 帧边界：丢弃这次还没发出的请求，回空闲等新片段。
                        state_q <= ST_RUN;
                    end else if ((out_q == 5'd0) && !ld_busy_q && !ldr_busy) begin
                        state_q <= ST_REQ;
                    end
                end

                ST_REQ: begin
                    if (frame_start) begin
                        state_q <= ST_RUN;
                    end else if (ldr_s_ready) begin
                        ld_busy_q <= 1'b1;
                        if (st_loads_q != 16'hFFFF)
                            st_loads_q <= st_loads_q + 16'd1;
                        state_q <= ST_LOAD;
                    end
                end

                // ST_LOAD
                default: begin
                    if (ldr_i_valid && ldr_i_ready)
                        lvl_q <= ldr_i_color_lvl;
                    if (done_now) begin
                        cur_pid_q <= want_pid_q;
                        loaded_q  <= !stale_q && !frame_start;
                        stale_q   <= 1'b0;
                        ld_busy_q <= 1'b0;
                        state_q   <= ST_RUN;
                    end
                end
            endcase
        end
    end

endmodule
`default_nettype wire
