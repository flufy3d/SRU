`default_nettype none
// 顶点位移级：一个面片的顶点连续进来，按面片经 DDR 读口把这一片的位移块、
// 步长与边界记录装进采样 / 选择单元，再沿法线位移后输出。
//
// 一、组成与数据流
//
//   输入顶点 → sru_tex_sample(KIND = 0) 取内部顶点的码值
//            → sru_disp_select 按未截断的 Q16 参数选角点 / 边列 / 内部码值与步长
//            → sru_displace 沿法线位移 → 输出
//   采样 16 级、选择 13 级、位移 7 级，两级之间各一个寄存器片，共 38 级。
//   x / y / d / 法线 / u / v / user
//   装成一个打包结构（vtx_t）走三个单元的 user 口，保证与码值、步长逐拍对齐。
//   u / v 也放在这个结构里：采样坐标先截到 65535，选择单元用原来的 17 位值
//   （它自己判 >= 65535），两者都取自同一个样本，不会错位。
//
//   位移贴图块的装载口（sru_tex_sample 的 ld_valid / ld_word / ld_data）只在
//   装载状态里写；边界记录的两条 kind = 3 记录写进 sru_disp_select 的
//   1024 位记录寄存器。信息记录里的 step_q16 / disp_lvl 存下来给整片用。
//
// 二、面片门与装载
//
//   只有与已装载面片号相同的顶点才进流水。来一个不同面片号（或 frame_start
//   之后的第一个顶点）时门立即关上：不再收顶点，等流水里 38 级全部排空
//   （用「已收未出」计数器判断），再向 sru_tex_loader 发一个 want_disp = 1 的
//   请求。收到 done（信息记录的 i_done 或最后一条装载记录的 ld_done）后才重新
//   开门。同一片第二次到达（中间隔了别的片）会重新装载。
//
//   frame_start 直通给 sru_tex_loader（清它的目录 / 步长缓存），同时清掉
//   「当前已装载面片」与 st_loads。装载过程中来的 frame_start：请求无法撤销，
//   照常收完，但不把这一片记成已装载（下一片顶点会重新装载）。
//
// 三、旁路
//
//   cfg_disp_en = 0：输入经一级寄存器直接到输出，不发装载请求（因此没有
//   DDR 读命令），采样 / 选择 / 位移三个单元收不到 valid，不动作。
//
// 四、步长宽度
//
//   装载单元给的是 32 位有符号原值。sru_displace 按 SW 位有符号实例化；这里取
//   SW = 16（正式资产实测 1..8，5 位就够，留 11 位余量，乘法器 9×16 仍是一个
//   DSP）。超出 [-2^15, 2^15-1] 的步长不静默截断：粘滞标志 err_step 置位，
//   并与 sru_displace 的 err_range 一起从 err_range 输出（复位前一直保持）。
//
// 五、握手与复位
//
//   s_ready / m_valid 都是寄存器或只依赖下游 ready 的组合（valid 不组合依赖同一
//   通道的 ready）。装载请求 valid 由状态寄存器给出，拉高后保持到握手。
//   数据寄存器不复位；状态、valid、计数器、已装载面片号、粘滞错误在同步高有效
//   复位里置位。没有上电初值。
module sru_vertex_disp #(
    parameter int UW = 16
) (
    input  wire logic         clk,
    input  wire logic         rst,              // 同步、高有效
    input  wire logic         cfg_disp_en,      // 0 = 整级旁路
    input  wire logic [24:0]  cfg_tex_base,
    input  wire logic [24:0]  cfg_dir_words,
    input  wire logic [24:0]  cfg_bnd_base,
    input  wire logic         frame_start,      // 单拍：忘掉已装载的面片
    // 顶点（同一面片的顶点连续）
    input  wire logic         s_valid,
    output logic              s_ready,
    input  wire logic [13:0]  s_pid,
    input  wire logic signed [39:0] s_x,
    input  wire logic signed [39:0] s_y,
    input  wire logic signed [39:0] s_d,
    input  wire logic signed [15:0] s_nx,
    input  wire logic signed [15:0] s_ny,
    input  wire logic signed [15:0] s_nz,
    input  wire logic [16:0]  s_u,              // Q16 参数 0..65536
    input  wire logic [16:0]  s_v,
    input  wire logic [UW-1:0] s_user,
    output logic              m_valid,
    input  wire logic         m_ready,
    output logic signed [39:0] m_x,
    output logic signed [39:0] m_y,
    output logic signed [39:0] m_d,
    output logic [UW-1:0]     m_user,
    // 属主复制用：这个顶点是不是笼顶点（面片的角点；面片不是退化面片、记录里顶点号有效），
    // 以及它的笼顶点号。来自边界记录的字节 80–88；旁路时恒 0。
    output logic              m_cvalid,
    output logic [15:0]       m_cvid,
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
    output logic [15:0]       st_loads,         // 本帧装载了几个面片（饱和）
    output logic              err_range         // 粘滞：来自 sru_displace / 步长越界
);

    localparam int SW = 16;                     // sru_displace / sru_disp_select 的步长位宽
    localparam int XW = 40;                     // x / y / d 位宽（sru_vertex_q16 的输出）
    localparam int VW = XW * 3 + 16 * 3 + 17 * 2 + UW;   // 随顶点走的全部属性

    // 顶点属性：与码值、步长一起走三个单元的 user 口。
    typedef struct packed {
        logic signed [XW-1:0] x;
        logic signed [XW-1:0] y;
        logic signed [XW-1:0] d;
        logic signed [15:0]   nx;               // Q1.14
        logic signed [15:0]   ny;
        logic signed [15:0]   nz;
        logic [16:0]          u;                // Q16，0..65536（未截断）
        logic [16:0]          v;
        logic [UW-1:0]        user;
    } vtx_t;

    // ---------------------------------------------------------------- 门与流水
    localparam logic [1:0] ST_RUN   = 2'd0;     // 收顶点
    localparam logic [1:0] ST_DRAIN = 2'd1;     // 等流水排空
    localparam logic [1:0] ST_REQ   = 2'd2;     // 装载请求握手
    localparam logic [1:0] ST_LOAD  = 2'd3;     // 收信息、边界记录与位移块

    logic [1:0]  state_q;
    logic        loaded_q;                      // cur_pid_q 这一片已装好
    logic [13:0] cur_pid_q;                     // 已装载（或正在装载）的面片号
    logic [13:0] want_pid_q;                    // 这次要装载的面片号
    logic        ld_busy_q;                     // 装载请求进行中
    logic        stale_q;                       // 装载中来了 frame_start
    logic [15:0] st_loads_q;
    logic [5:0]  out_q;                         // 已收未出的顶点数（最多 40）
    logic [2:0]  lvl_q;                         // 这一片的位移等级
    logic [SW-1:0] step_q;                      // 这一片的步长
    logic        err_step_q;                    // 步长超出 SW 位，粘滞

    // 输入属性的打包与采样的 16 位坐标（金模型先 clip 到 65535）。
    vtx_t        pl_in;
    logic [15:0] su16, sv16;
    logic signed [31:0] step_ext;

    always_comb begin
        pl_in.x    = s_x;
        pl_in.y    = s_y;
        pl_in.d    = s_d;
        pl_in.nx   = s_nx;
        pl_in.ny   = s_ny;
        pl_in.nz   = s_nz;
        pl_in.u    = s_u;
        pl_in.v    = s_v;
        pl_in.user = s_user;
    end

    assign su16 = (s_u >= 17'd65535) ? 16'hFFFF : s_u[15:0];
    assign sv16 = (s_v >= 17'd65535) ? 16'hFFFF : s_v[15:0];

    // ---------------------------------------------------------------- 三个子单元
    // 采样单元（KIND = 0 位移）：装载口只在装载状态里写。
    logic        smp_s_valid, smp_s_ready;
    logic [2:0]  smp_s_lvl;
    logic [15:0] smp_s_u, smp_s_v;
    logic [VW-1:0] smp_s_user;
    logic        smp_m_valid, smp_m_ready;
    logic [7:0]  smp_m_data;
    logic [VW-1:0] smp_m_user;
    logic        smp_ld_valid;
    logic [6:0]  smp_ld_word;
    logic [511:0] smp_ld_data;

    sru_tex_sample #(.KIND(0), .UW(VW)) u_sample (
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

    // 采样 → 选择之间插一个寄存器片：下游 ready 不组合地穿过采样 / 选择 / 位移三级。
    localparam int SA_W = VW + 8;                   // {user, code}
    logic        sreg1_valid, sreg1_s_ready, sreg1_m_ready;
    logic [SA_W-1:0] sreg1_data;

    sru_stream_reg #(.W(SA_W)) u_reg_sa (
        .clk     (clk),
        .rst     (rst),
        .s_valid (smp_m_valid),
        .s_ready (sreg1_s_ready),
        .s_data  ({smp_m_user, smp_m_data}),
        .m_valid (sreg1_valid),
        .m_ready (sreg1_m_ready),
        .m_data  (sreg1_data)
    );

    wire logic [VW-1:0] sreg1_user = sreg1_data[SA_W-1 -: VW];
    wire logic [7:0]    sreg1_code = sreg1_data[7:0];

    // 来源选择：记录由 kind = 3 的两条装载记录写入。
    logic        sel_s_valid, sel_s_ready;
    logic [16:0] sel_s_vu, sel_s_vv;
    logic [7:0]  sel_s_code;
    logic signed [SW-1:0] sel_s_step;
    logic [VW-1:0] sel_s_user;
    logic        sel_m_valid, sel_m_ready;
    logic [7:0]  sel_m_code;
    logic signed [SW-1:0] sel_m_step;
    logic [VW-1:0] sel_m_user;
    logic        sel_rec_we;
    logic        sel_rec_half;
    logic [511:0] sel_rec_data;

    sru_disp_select #(.SW(SW), .UW(VW)) u_select (
        .clk      (clk),
        .rst      (rst),
        .rec_we   (sel_rec_we),
        .rec_half (sel_rec_half),
        .rec_data (sel_rec_data),
        .s_valid  (sel_s_valid),
        .s_ready  (sel_s_ready),
        .s_vu     (sel_s_vu),
        .s_vv     (sel_s_vv),
        .s_code   (sel_s_code),
        .s_step   (sel_s_step),
        .s_user   (sel_s_user),
        .m_valid  (sel_m_valid),
        .m_ready  (sel_m_ready),
        .m_code   (sel_m_code),
        .m_step   (sel_m_step),
        .m_user   (sel_m_user)
    );

    // 选择 → 位移之间插一个寄存器片（同上）。
    localparam int SD_W = VW + 8 + SW;              // {user, code, step}
    logic        sreg2_valid, sreg2_s_ready, sreg2_m_ready;
    logic [SD_W-1:0] sreg2_data;

    sru_stream_reg #(.W(SD_W)) u_reg_sd (
        .clk     (clk),
        .rst     (rst),
        .s_valid (sel_m_valid),
        .s_ready (sreg2_s_ready),
        .s_data  ({sel_m_user, sel_m_code, sel_m_step}),
        .m_valid (sreg2_valid),
        .m_ready (sreg2_m_ready),
        .m_data  (sreg2_data)
    );

    wire logic [VW-1:0]     sreg2_user = sreg2_data[SD_W-1 -: VW];
    wire logic [7:0]         sreg2_code = sreg2_data[SW +: 8];
    wire logic signed [SW-1:0] sreg2_step = sreg2_data[SW-1:0];

    // 位移：s_en = 1；步长 / 码值来自选择单元。
    logic        dsp_s_valid, dsp_s_ready;
    logic signed [XW-1:0] dsp_s_x, dsp_s_y, dsp_s_d;
    logic signed [15:0] dsp_s_nx, dsp_s_ny, dsp_s_nz;
    logic [7:0]  dsp_s_code;
    logic signed [SW-1:0] dsp_s_step;
    logic [VW-1:0] dsp_s_user;
    logic        dsp_m_valid, dsp_m_ready;
    logic signed [XW-1:0] dsp_m_x, dsp_m_y, dsp_m_d;
    logic [VW-1:0] dsp_m_user;
    logic        dsp_err;

    sru_displace #(.XW(XW), .DW(XW), .SW(SW), .UW(VW)) u_displace (
        .clk       (clk),
        .rst       (rst),
        .s_valid   (dsp_s_valid),
        .s_ready   (dsp_s_ready),
        .s_x       (dsp_s_x),
        .s_y       (dsp_s_y),
        .s_d       (dsp_s_d),
        .s_nx      (dsp_s_nx),
        .s_ny      (dsp_s_ny),
        .s_nz      (dsp_s_nz),
        .s_code    (dsp_s_code),
        .s_step    (dsp_s_step),
        .s_en      (1'b1),
        .s_user    (dsp_s_user),
        .m_valid   (dsp_m_valid),
        .m_ready   (dsp_m_ready),
        .m_x       (dsp_m_x),
        .m_y       (dsp_m_y),
        .m_d       (dsp_m_d),
        .m_user    (dsp_m_user),
        .err_range (dsp_err)
    );

    // 采样 / 选择输出里的属性（用打包结构取 u / v / user）。
    vtx_t smp_pay, sel_pay, sreg2_pay, dsp_pay;
    assign smp_pay = smp_m_user;
    assign sel_pay = sel_m_user;
    assign sreg2_pay = sreg2_user;
    assign dsp_pay = dsp_m_user;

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
        .s_want_disp  (1'b1),
        .s_want_color (1'b0),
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
    logic chain_ready;
    logic accept_norm;
    logic bp_valid, bp_accept;
    logic signed [XW-1:0] bp_x, bp_y, bp_d;
    logic [UW-1:0] bp_user;

    assign gate_same   = loaded_q && (s_pid == cur_pid_q);
    assign chain_ready = smp_s_ready;
    assign norm_s_ready = !rst && (state_q == ST_RUN) && gate_same && chain_ready;

    // 采样输入只在正常通路、且顶点真的被收下时有效；坐标截到 65535。
    assign accept_norm = s_valid && s_ready && cfg_disp_en;
    assign smp_s_valid = accept_norm;
    assign smp_s_lvl   = lvl_q;
    assign smp_s_u     = su16;
    assign smp_s_v     = sv16;
    assign smp_s_user  = pl_in;

    assign smp_m_ready   = sreg1_s_ready;
    assign sreg1_m_ready = sel_s_ready;
    assign sel_s_valid   = sreg1_valid;
    assign sel_s_vu      = sreg1_user[UW + 17 +: 17];
    assign sel_s_vv      = sreg1_user[UW +: 17];
    assign sel_s_code    = sreg1_code;
    assign sel_s_step    = step_q;
    assign sel_s_user    = sreg1_user;

    assign sel_m_ready   = sreg2_s_ready;
    assign sreg2_m_ready = dsp_s_ready;
    assign dsp_s_valid = sreg2_valid;
    assign dsp_s_x     = sreg2_pay.x;
    assign dsp_s_y     = sreg2_pay.y;
    assign dsp_s_d     = sreg2_pay.d;
    assign dsp_s_nx    = sreg2_pay.nx;
    assign dsp_s_ny    = sreg2_pay.ny;
    assign dsp_s_nz    = sreg2_pay.nz;
    assign dsp_s_code  = sreg2_code;
    assign dsp_s_step  = sreg2_step;
    assign dsp_s_user  = sreg2_user;

    assign dsp_m_ready = m_ready;

    // 旁路：一级寄存器，valid 不组合依赖 m_ready。
    assign bp_accept = !cfg_disp_en && s_valid && s_ready;
    always_ff @(posedge clk) begin
        if (rst) begin
            bp_valid <= 1'b0;
        end else if (!bp_valid || m_ready) begin
            bp_valid    <= bp_accept;
            bp_x        <= s_x;
            bp_y        <= s_y;
            bp_d        <= s_d;
            bp_user     <= s_user;
        end
    end

    assign s_ready = cfg_disp_en ? norm_s_ready : (!rst && (!bp_valid || m_ready));

    // 边界记录高半个字里的笼顶点号（字节 80–87）与标志（字节 88：bit0 退化、bit1 顶点号有效）。
    // 一个面片的顶点全部排空之后才装下一片的记录，所以输出口上的顶点看到的总是自己面片的。
    logic [63:0] bnd_vid_q;
    logic [7:0]  bnd_flags_q;
    always_ff @(posedge clk) begin
        if (sel_rec_we && sel_rec_half) begin
            bnd_vid_q   <= sel_rec_data[8 * (80 - 64) +: 64];
            bnd_flags_q <= sel_rec_data[8 * (88 - 64) +: 8];
        end
    end
    // 角点：两个参数都正好在 0 或 1 端（网格参数是精确的 Q16）。下标照 `_CORNER_LUT`：
    // 0 = (u0, v0)、1 = (u0, v1)、2 = (u1, v1)、3 = (u1, v0)。
    wire logic cv_u1 = dsp_pay.u[16];
    wire logic cv_v1 = dsp_pay.v[16];
    wire logic cv_corner = ((dsp_pay.u == 17'd0) || (dsp_pay.u == 17'd65536))
                        && ((dsp_pay.v == 17'd0) || (dsp_pay.v == 17'd65536));
    wire logic [1:0] cv_idx = cv_v1 ? (cv_u1 ? 2'd2 : 2'd1) : (cv_u1 ? 2'd3 : 2'd0);

    always_comb begin
        if (cfg_disp_en) begin
            m_valid = dsp_m_valid;
            m_x     = dsp_m_x;
            m_y     = dsp_m_y;
            m_d     = dsp_m_d;
            m_user  = dsp_pay.user;
            m_cvalid = cv_corner && bnd_flags_q[1] && !bnd_flags_q[0];
            m_cvid   = bnd_vid_q[cv_idx * 16 +: 16];
        end else begin
            m_cvalid = 1'b0;
            m_cvid   = 16'd0;
            m_valid = bp_valid;
            m_x     = bp_x;
            m_y     = bp_y;
            m_d     = bp_d;
            m_user  = bp_user;
        end
    end

    // 已收未出计数：正常通路里进 / 出各算一次（旁路不经过它）。
    logic out_inc, out_dec;
    assign out_inc = accept_norm;
    assign out_dec = dsp_m_valid && m_ready;

    // ---------------------------------------------------------------- 装载握手
    assign ldr_s_valid  = (state_q == ST_REQ);
    assign ldr_s_patch  = want_pid_q;

    assign ldr_i_ready  = (state_q == ST_LOAD);
    assign ldr_ld_ready = (state_q == ST_LOAD);

    // kind = 3 的两个字进选择单元的记录寄存器；kind = 0 的字进采样缓冲。
    assign sel_rec_we   = (state_q == ST_LOAD) && ldr_ld_valid && (ldr_ld_kind == 2'd3);
    assign sel_rec_half = ldr_ld_word[0];
    assign sel_rec_data = ldr_ld_data;
    assign smp_ld_valid = (state_q == ST_LOAD) && ldr_ld_valid && (ldr_ld_kind == 2'd0);
    assign smp_ld_word  = ldr_ld_word;
    assign smp_ld_data  = ldr_ld_data;

    // 步长 32 位原值 → SW 位；不相等就是超出范围。
    assign step_ext = 32'($signed(ldr_i_step[SW-1:0]));
    logic step_oor;
    assign step_oor = (ldr_i_step != step_ext);

    logic done_now;
    assign done_now = (ldr_i_valid && ldr_i_ready && ldr_i_done)
                   || (ldr_ld_valid && ldr_ld_ready && ldr_ld_done);

    assign st_loads  = st_loads_q;
    assign err_range = dsp_err | err_step_q;

    // busy = 门关着（装载 / 换片 / 排空），旁路恒 0。第一个顶点到达时才把
    // 「还没装载」算成忙，空闲时不忙，frame_start 才能通过测试平台的忙判断。
    assign busy = cfg_disp_en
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
            out_q      <= 6'd0;
            lvl_q      <= 3'd0;
            step_q     <= '0;
            err_step_q <= 1'b0;
        end else begin
            // 出队的顶点数（与后面状态机无关，单独更新）。
            case ({out_inc, out_dec})
                2'b10:   out_q <= out_q + 6'd1;
                2'b01:   out_q <= out_q - 6'd1;
                default: out_q <= out_q;
            endcase

            if (frame_start) begin
                // 这一帧从头算；装载中的请求不撤销，但完成后不算已装载。
                loaded_q   <= 1'b0;
                st_loads_q <= 16'd0;
                if (state_q == ST_LOAD) stale_q <= 1'b1;
            end

            case (state_q)
                ST_RUN: begin
                    if (s_valid && cfg_disp_en && !gate_same) begin
                        want_pid_q <= s_pid;
                        state_q    <= ST_DRAIN;
                    end
                end

                ST_DRAIN: begin
                    if (frame_start) begin
                        // 帧边界：丢弃这次还没发出的请求，回空闲等新顶点。
                        state_q <= ST_RUN;
                    end else if ((out_q == 6'd0) && !ld_busy_q && !ldr_busy) begin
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
                    if (ldr_i_valid && ldr_i_ready) begin
                        lvl_q      <= ldr_i_disp_lvl;
                        step_q     <= ldr_i_step[SW-1:0];
                        err_step_q <= err_step_q | step_oor;
                    end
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
