`default_nettype none
// 贴图装载单元：按面片号从 DDR 读口取目录、步长、边界记录和贴图块，输出面片
// 贴图信息与装载记录（喂给 sru_tex_sample 的装载口）。金模型是
// sru/asset/ddrimage.py::LoaderModel，RTL 以它为准。
//
// 一、映像与记录（sru/asset/ddrimage.py 模块头，字节 0 是 512 位字的 [7:0]）
//
//   目录字：4 条记录一字，记录 r = patch[1:0]，起点 bit 128*r。每条 16 字节：
//     [31:0]   位移块字偏移（该块是常数片时低 8 位是常数值）
//     [63:32]  颜色块字偏移（常数片时低 16 位是 RGB565 常数值）
//     [95:64]  alpha 块字偏移（alpha 常数片时为 0）
//     [103:96] bit[3:0] 位移等级 log2、bit[7:4] 颜色等级 log2
//     [111:104] 标志：bit0 位移常数、bit1 颜色常数、bit2 alpha 常数
//     [127:112] 保留
//   步长字：16 条记录一字，记录号 patch[3:0]，起点 bit 32*(patch & 15)，
//     每条 32 位有符号 `<i4`（asset.bake_disp_step_q16）。
//   边界记录表：每片两个 512 位字（128 字节），按面片号顺序，第 p 片从
//     cfg_bnd_base + 2*p 开始（cfg_bnd_base = base + bnd_word0）。内容照
//     sru/core/dispedge.py 的模块头：4 条边的边列样本、长度 / 方向位 / 有效位 /
//     步长，4 个角点的码值与步长。资产没有共享边数据时，每片都是「四条边全无效、
//     角点码值 128、步长全 1」。
//   贴图块：从目录里的字偏移（相对 cfg_tex_base）开始，行优先、每块从字边界开始。
//     位移 / alpha 每字 64 个 8 位纹素，颜色每字 32 个 RGB565（每纹素 2 字节）。
//
// 二、命令连发与请求
//
//   一次处理一个请求（s_ready 只在空闲时为高）。面片号一定就按
//   「目录 → 步长 → 边界记录 → 位移块 → 颜色块 → alpha 块」的顺序把命令连着发：
//   - 目录字（地址只取决于面片号）不命中才发，步长字（只在要位移时读）不命中才发，
//     边界记录（要位移时每片都读，不缓存）的地址也只取决于面片号；这三条不等数据
//     回来就一条接一条发。
//   - 贴图块的地址 / 字数 / 等级都在目录字里：目录字一回来就发块命令，不等边界记录
//     的数据收完。一块超过 64 字（等级 6 的颜色块 128 字）分两条命令，第二条紧跟着
//     第一条发。
//   读命令的总数与顺序与 LoaderModel 的 cmds 完全相同（这是「命令集合不变」的依据）；
//   发出的时刻提前了，命令延迟与数据搬移互相重叠。
//
// 三、在途命令的上限与描述符 FIFO
//
//   每个已发出的命令压一条 21 位描述符进一个深度 8 的 FIFO（类型：目录 / 步长 /
//   边界记录 / 贴图块 / 常数合成的记录；字数；块内起始字号；是否块的最后一段；
//   是否本次请求的最后一块；常数记录的值）。数据按命令顺序回来，FIFO 头就是当前
//   正在收数据的命令，据此决定每个字怎么处理、装载记录的 kind / word / last / done。
//   - 一个请求最多 7 条命令 / 记录（目录、步长、边界记录、位移块、颜色块两段、
//     alpha 块），FIFO 深度 8 覆盖最坏情况，所以「在途命令数 ≤ 8」；常数块只占
//     描述符、不发 DDR 命令。一个请求处理完才收下一个，不会有跨请求的积压。
//   - 装载记录进一个深度 DQ（默认 128）的记录 FIFO：写侧只看 FIFO 满不满，与下游
//     ld_ready 无关。下游在等排空时把 ld_ready 拉低，这一片的字仍然可以收完，不会
//     占住 sru_rd_arb 的数据通道、挡住别的装载单元（多路时前端与各路颜色共用读口）。
//     深度按一次请求最多的记录数定：颜色块最大 128 字（等级 6），位移级是 2 个边界
//     记录字 + 最多 64 字位移块 = 66。信息记录不进这块 FIFO，ld_valid 与 info_ack
//     相与，保证信息记录先于这一片的任何装载记录交出去。
//   常数块不读 DDR，合成一条 word = 0、last = 1 的记录：最低一个纹素是常数值
//   （位移取偏移字段低 8 位、颜色取低 16 位、alpha 恒 255），其余位 0。
//
// 四、面片贴图信息（一条记录，先于这一片的任何装载记录被收下）
//
//   disp_lvl / color_lvl / alpha_lvl 是**有效等级**：各自的块是常数时记 0，
//   非常数块照目录里的等级。颜色与 alpha 共用目录里的颜色等级字段，但两个
//   常数标志独立，所以「颜色常数、alpha 非常数」和「颜色非常数、alpha 常数」
//   两种片里 color_lvl 与 alpha_lvl 不同。alpha 块的字数按 alpha_lvl 算
//   （数据按目录里的颜色等级排）。step_q16 是 32 位有符号的原值；不请求位移时是 0。
//   要位移时信息记录一定在边界记录之前交出去（装载记录被 info_ack 挡住），
//   下游不用另接一条 done 脉冲：请求结束标记随最后一条装载记录或信息记录带出。
//
// 五、状态机与拍数
//
//   状态只有 IDLE / RUN 两个，命令生成与收数据在 RUN 里同时进行：
//   - 命令生成：元数据三项按存在与否依次发（1 拍一条，不空拍），发完等 dir_ok
//     （目录命中时请求那一拍就算好了），再按块顺序发块命令 / 常数描述符，1 拍一条。
//   - 收数据：按描述符 FIFO 的顺序处理；目录 / 步长字存进缓存寄存器并置 dir_ok /
//     step_ok；两者都到齐的下一拍装信息记录；边界记录与贴图块的每个字变成一条装载
//     记录。请求在「命令发完 + FIFO 空 + 信息记录已收下 + 没有待交的装载记录」时结束。
//   固定开销（不含 DDR 回数据的等待）：目录命中、不要步长时 3 拍（装信息、信息握手）；
//   每读一个目录 / 步长字加 2 拍；要位移时边界记录再加 1 拍命令 + 2 拍收字（收字与
//   装载记录握手重叠，反压时停住）；每块开始 / 结束各 1 拍；贴图块的连续字 1 拍一个。
//
//   所有运算只有加法、移位和比较：块字数 n = (1 << (2·lvl + bpp_log2) + 63) >> 6，
//   等级是 2 的幂；边界记录地址 = cfg_bnd_base + {patch, 1'b0}；没有乘法器、没有除法器。
//   时序：块地址 / 字数在目录字到达那一拍从数据算出并进寄存器（一条 25 位加法），
//   之后发块命令只用「块基地址 + 块内偏移」一条加法；512 位数据只进记录 FIFO 的
//   写口与读出的一个 528 位输出寄存器，不和状态判断挤在一拍。
//   握手：rd_cmd_valid / rd_dat_ready / i_valid / ld_valid 都不组合依赖同一通道的
//   ready；i_valid 是寄存器，ld_valid 是「输出寄存器有效 & 信息已收下」，都不看
//   ld_ready；拉高后保持到握手、数据不变。
//   纯数据寄存器（i_*、dir_word、step_word、描述符与记录 FIFO 的内容）不复位，
//   控制寄存器（valid、状态机、计数器、指针）在同步高有效复位里置位。
module sru_tex_loader #(
    parameter int DQ = 128                    // 装载记录 FIFO 深度（一次请求最多的记录数）
) (
    input  wire logic         clk,
    input  wire logic         rst,              // 同步、高有效
    input  wire logic [24:0]  cfg_tex_base,     // 贴图区第一个字的地址（meta["base"]）
    input  wire logic [24:0]  cfg_dir_words,    // 目录占多少个字（meta["dir_words"]）
    input  wire logic [24:0]  cfg_bnd_base,     // 边界记录表第一个字的绝对地址（base + bnd_word0）
    input  wire logic         frame_start,      // 单拍：两个字缓存置无效
    // 请求
    input  wire logic         s_valid,
    output logic              s_ready,
    input  wire logic [13:0]  s_patch,
    input  wire logic         s_want_disp,
    input  wire logic         s_want_color,
    input  wire logic         s_want_alpha,
    // DDR 读口（核心侧）
    output logic              rd_cmd_valid,
    input  wire logic         rd_cmd_ready,
    output logic [24:0]       rd_cmd_addr,
    output logic [6:0]        rd_cmd_len,       // 字数减 1
    input  wire logic         rd_dat_valid,
    output logic              rd_dat_ready,
    input  wire logic [511:0] rd_dat_data,
    input  wire logic         rd_dat_last,      // 未用：字数由本单元自己算
    // 面片贴图信息
    output logic              i_valid,
    input  wire logic         i_ready,
    output logic [13:0]       i_patch,
    output logic [2:0]        i_disp_lvl,
    output logic [2:0]        i_color_lvl,
    output logic [2:0]        i_alpha_lvl,
    output logic [2:0]        i_flags,
    output logic signed [31:0] i_step_q16,
    output logic              i_done,
    // 装载记录
    output logic              ld_valid,
    input  wire logic         ld_ready,
    output logic [1:0]        ld_kind,
    output logic [6:0]        ld_word,
    output logic [511:0]      ld_data,
    output logic              ld_last,
    output logic              ld_done,
    // 状态
    output logic              busy
);

    localparam int QD = 8;                      // 描述符 FIFO 深度 = 在途命令 / 记录数上限

    typedef enum logic [1:0] {
        ST_IDLE = 2'd0,
        ST_RUN  = 2'd1
    } state_t;

    // 描述符 FIFO 的一条：这条命令的数据怎么变成输出。
    typedef enum logic [2:0] {
        CT_DIR   = 3'd0,    // 目录字 → 缓存
        CT_STEP  = 3'd1,    // 步长字 → 缓存
        CT_BND   = 3'd2,    // 边界记录的一个字 → kind = 3
        CT_BLK   = 3'd3,    // 贴图块的一段 → kind 照块
        CT_CONST = 3'd4     // 常数块合成的一条记录（不发命令）
    } ctype_t;

    typedef struct packed {
        ctype_t     ct;
        logic [6:0] nwords;         // 这条命令的字数（1..64；常数记录为 1）
        logic [1:0] kind;           // CT_BLK / CT_CONST 的装载记录 kind
        logic [6:0] wbase;          // CT_BLK 在块内的起始字号
        logic       last_chunk;     // CT_BLK：这条命令是该块的最后一段
        logic       blk_last;       // CT_BLK / CT_CONST：这是本次请求的最后一块
        logic [15:0] cval;          // CT_CONST 合成的常数值
    } desc_t;

    // 一块的参数（目录字到达时算一次，进寄存器）。
    typedef struct packed {
        logic         cst;
        logic [7:0]   nwords;
        logic [24:0]  addr;
        logic [1:0]   kind;
        logic [15:0]  cval;
    } blk_t;

    state_t state_q;

    // ---- 请求 ----
    logic [13:0] patch_q;
    logic        wd_q, wc_q, wa_q;
    logic        m_dir_q, m_step_q, m_bnd_q;    // 这三条命令要发
    logic [1:0]  first_sel_q, last_sel_q;

    // ---- 目录 / 步长缓存（各一个字）与本次请求的可用标志 ----
    logic [24:0]  dir_addr_q;
    logic         dir_valid_q;
    logic [511:0] dir_word_q;
    logic [24:0]  step_addr_q;
    logic         step_valid_q;
    logic [511:0] step_word_q;
    logic         dir_ok_q;                     // 本请求的目录字已可用
    logic         step_ok_q;                    // 本请求的步长字已可用

    // ---- 块参数 ----
    logic [24:0]  blk_addr_q [0:2];
    logic [7:0]   blk_n_q    [0:2];
    logic         blk_cst_q  [0:2];
    logic [1:0]   blk_kind_q [0:2];
    logic [15:0]  blk_cval_q [0:2];

    // ---- 命令生成 ----
    logic [1:0]  meta_idx_q;                    // 0 目录、1 步长、2 边界记录、3 元数据发完
    logic [1:0]  blk_sel_q;                     // 0 位移、1 颜色、2 alpha、3 无
    logic [6:0]  blk_off_q;                     // 当前块已发到第几个字
    logic        gen_on_q, gen_done_q;

    // ---- 描述符 FIFO ----
    desc_t       df_q [0:QD-1];
    logic [2:0]  df_wp, df_rp;
    logic [3:0]  df_cnt;

    // ---- 读命令输出寄存器 ----
    logic         cmd_valid_q;
    logic [24:0]  cmd_addr_q;
    logic [6:0]   cmd_len_q;

    // ---- 数据 ----
    logic [6:0]  beat_q;                        // 当前命令已收的第几个字

    // ---- 装载记录 FIFO ----
    // 每个字一条记录，按数据回来的顺序写进 FIFO；下游 ld_ready 慢时先攒在 FIFO 里，
    // DDR 数据口不用停（一次请求的最多记录数 <= DQ，见模块头）。
    typedef struct packed {
        logic [511:0] data;
        logic [1:0]   kind;
        logic [6:0]   word;
        logic         last;
        logic         done;
    } rec_t;

    // 读写地址不会相同（空的时候不读、满的时候不写），存储器单独一个不带复位的过程，
    // 综合成块存储器；写数据 / 写使能在下面的组合过程里算（与状态机里的 rq_push_v 同条件）。
    localparam int RQW = $bits(rec_t);
    localparam int RQA = $clog2(DQ);
    (* ramstyle = "MLAB, no_rw_check" *) logic [RQW-1:0] rq_mem [0:DQ-1];
    logic [RQW-1:0] rq_rdata_q;
    rec_t        rq_wdata_c;
    logic        rq_we_c;
    logic [7:0]  rq_wp, rq_rp;
    logic [8:0]  rq_cnt;
    logic        rq_out_valid;
    rec_t        rq_out_q;
    assign rq_out_q = rec_t'(rq_rdata_q);

    // ---- 面片贴图信息 ----
    logic        i_valid_q;
    logic [13:0] i_patch_q;
    logic [2:0]  i_disp_lvl_q;
    logic [2:0]  i_color_lvl_q;
    logic [2:0]  i_alpha_lvl_q;
    logic [2:0]  i_flags_q;
    logic [31:0] i_step_q16_q;
    logic        i_done_q;
    logic        info_start_q;                  // 信息记录已经装过
    logic        info_ack_q;                    // 信息记录已经交出去

    // ---- 装载记录 ----
    // （输出寄存器的字段在 rec_t 里；这里只有 FIFO 指针与 valid）

    // ---------------------------------------------------------------- 目录 / 步长字段
    // 字节 0 是字的 [7:0]，记录 r 的起点是 128*r。
    logic [127:0] drec;
    logic [3:0]   f_disp_lvl;
    logic [3:0]   f_color_lvl;
    logic [2:0]   f_flags;
    logic [31:0]  step_field;

    assign drec        = dir_word_q[{patch_q[1:0], 7'd0} +: 128];
    assign f_disp_lvl  = drec[99:96];
    assign f_color_lvl = drec[103:100];
    assign f_flags     = drec[106:104];
    assign step_field  = step_word_q[{patch_q[3:0], 5'd0} +: 32];

    // 目录字 / 步长字的地址。IDLE 里请求还没锁存，用输入端口算；锁存后用 patch_q。
    logic [24:0] dir_addr_in;
    logic [24:0] step_addr_in;
    logic [24:0] dir_addr;
    logic [24:0] step_addr;
    logic [24:0] bnd_addr;
    assign dir_addr_in  = cfg_tex_base + {11'd0, s_patch[13:2]};
    assign step_addr_in = cfg_tex_base + cfg_dir_words + {10'd0, s_patch[13:4]};
    assign dir_addr     = cfg_tex_base + {11'd0, patch_q[13:2]};
    assign step_addr    = cfg_tex_base + cfg_dir_words + {10'd0, patch_q[13:4]};
    assign bnd_addr     = cfg_bnd_base + {10'd0, patch_q, 1'b0};

    // ---------------------------------------------------------------- 块参数与顺序
    // 块字数：ceil(2^(2*lvl + two_bytes) / 64)，只用移位和加法。
    function automatic logic [7:0] block_words(input logic [2:0] lvl,
                                               input logic       two_bytes);
        logic [13:0] nbytes;
        nbytes = 14'd1 << ({1'b0, lvl, 1'b0} + (two_bytes ? 5'd1 : 5'd0));
        return 8'((16'(nbytes) + 16'd63) >> 6);
    endfunction

    // 从 512 位目录字里第 rec_idx 条记录算一块的参数。bidx：0 位移、1 颜色、2 alpha。
    function automatic blk_t blk_from(input logic [511:0] word,
                                      input logic [1:0]   rec_idx,
                                      input logic [24:0]  base,
                                      input logic [1:0]   bidx);
        logic [127:0] rec;
        blk_t b;
        rec = word[{rec_idx, 7'd0} +: 128];
        b = '0;
        case (bidx)
            2'd0: begin
                b.cst    = rec[104];
                b.kind   = 2'd0;
                b.addr   = base + 25'(rec[31:0]);
                b.cval   = {8'd0, rec[7:0]};
                b.nwords = block_words(rec[98:96], 1'b0);
            end
            2'd1: begin
                b.cst    = rec[105];
                b.kind   = 2'd2;
                b.addr   = base + 25'(rec[63:32]);
                b.cval   = rec[47:32];
                b.nwords = block_words(rec[102:100], 1'b1);
            end
            default: begin
                b.cst    = rec[106];
                b.kind   = 2'd1;
                b.addr   = base + 25'(rec[95:64]);
                b.cval   = 16'h00FF;
                // alpha 块按目录里的颜色等级排（与颜色块是否常数无关）。
                b.nwords = block_words(rec[102:100], 1'b0);
            end
        endcase
        return b;
    endfunction

    function automatic logic [1:0] first_blk(input logic wd, wc, wa);
        if (wd) return 2'd0;
        if (wc) return 2'd1;
        if (wa) return 2'd2;
        return 2'd3;
    endfunction

    function automatic logic [1:0] next_blk(input logic [1:0] cur,
                                            input logic wd, wc, wa);
        case (cur)
            2'd0:    return wc ? 2'd1 : (wa ? 2'd2 : 2'd3);
            2'd1:    return wa ? 2'd2 : 2'd3;
            default: return 2'd3;
        endcase
    endfunction

    function automatic logic [1:0] last_blk(input logic wd, wc, wa);
        if (wa) return 2'd2;
        if (wc) return 2'd1;
        if (wd) return 2'd0;
        return 2'd3;
    endfunction

    // ---------------------------------------------------------------- 输出与握手
    assign busy        = (state_q != ST_IDLE);
    assign s_ready     = (state_q == ST_IDLE) && !frame_start;

    assign rd_cmd_valid = cmd_valid_q;
    assign rd_cmd_addr  = cmd_addr_q;
    assign rd_cmd_len   = cmd_len_q;

    assign i_valid      = i_valid_q;
    assign i_patch      = i_patch_q;
    assign i_disp_lvl   = i_disp_lvl_q;
    assign i_color_lvl  = i_color_lvl_q;
    assign i_alpha_lvl  = i_alpha_lvl_q;
    assign i_flags      = i_flags_q;
    assign i_step_q16   = $signed(i_step_q16_q);
    assign i_done       = i_done_q;

    assign ld_valid     = rq_out_valid && info_ack_q;
    assign ld_kind      = rq_out_q.kind;
    assign ld_word      = rq_out_q.word;
    assign ld_data      = rq_out_q.data;
    assign ld_last      = rq_out_q.last;
    assign ld_done      = rq_out_q.done;

    // ---------------------------------------------------------------- 描述符与数据
    wire logic          df_empty = (df_cnt == '0);
    wire logic          df_full  = (df_cnt == 4'(QD));
    wire desc_t         head     = df_q[df_rp];
    wire logic          rq_full  = (rq_cnt == 9'(DQ));
    wire logic          ld_take  = rq_out_valid && info_ack_q && ld_ready;
    wire logic          rq_pop   = (!rq_out_valid || ld_take) && (rq_cnt != '0);

    // 收字条件：元数据字随便收；装载记录只要 FIFO 还有地方就收（下游压住不影响 DDR）。
    assign rd_dat_ready = (state_q == ST_RUN) && !df_empty && (head.ct != CT_CONST)
                        && ((head.ct == CT_DIR) || (head.ct == CT_STEP) || !rq_full);

    // 记录 FIFO 的写数据与写使能（组合），存储器的写与读出寄存器（不带复位）。
    always_comb begin
        rq_we_c    = 1'b0;
        rq_wdata_c = '{data: rd_dat_data, kind: head.kind,
                       word: 7'(head.wbase + beat_q),
                       last: (beat_q == head.nwords - 7'd1) && head.last_chunk,
                       done: (beat_q == head.nwords - 7'd1)
                             && head.last_chunk && head.blk_last};
        if (!rst && (state_q == ST_RUN) && !df_empty) begin
            if (head.ct == CT_CONST) begin
                rq_wdata_c = '{data: 512'(head.cval), kind: head.kind,
                               word: 7'd0, last: 1'b1, done: head.blk_last};
                rq_we_c    = !rq_full;
            end else if (rd_dat_valid && rd_dat_ready) begin
                if (head.ct == CT_BND) begin
                    rq_wdata_c = '{data: rd_dat_data, kind: 2'd3,
                                   word: 7'(beat_q), last: (beat_q == 7'd1),
                                   done: 1'b0};
                    rq_we_c    = 1'b1;
                end else if ((head.ct != CT_DIR) && (head.ct != CT_STEP)) begin
                    rq_we_c    = 1'b1;
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (rq_we_c)
            rq_mem[rq_wp[RQA-1:0]] <= RQW'(rq_wdata_c);
        if (rq_pop)
            rq_rdata_q <= rq_mem[rq_rp[RQA-1:0]];
    end

    // ---------------------------------------------------------------- 命令生成（组合）
    // 元数据三项的存在标志与「从 meta_idx_q 起第一个要发的」。
    logic [2:0]  meta_present;
    logic [1:0]  nmeta;
    logic        nmeta_found;
    logic        meta_done;
    logic        cmd_slot;                      // 读命令寄存器空着或这一拍被收下
    logic        gen_base;                      // 生成器可以推一条
    logic        push_meta, push_blk, push_const, push_blkcmd, push_any;

    assign meta_present = {m_bnd_q, m_step_q, m_dir_q};

    always_comb begin
        nmeta_found = 1'b0;
        nmeta       = 2'd0;
        for (int k = 2; k >= 0; k--) begin
            if ((k >= int'(meta_idx_q)) && meta_present[k]) begin
                nmeta_found = 1'b1;
                nmeta       = 2'(k);
            end
        end
    end

    assign meta_done = (meta_idx_q == 2'd3) || !nmeta_found;
    assign cmd_slot  = !cmd_valid_q || rd_cmd_ready;
    assign gen_base  = (state_q == ST_RUN) && gen_on_q && !gen_done_q && !df_full;

    assign push_meta   = gen_base && !meta_done && cmd_slot;
    assign push_blk    = gen_base && meta_done && dir_ok_q && (blk_sel_q != 2'd3);
    assign push_const  = push_blk && blk_cst_q[blk_sel_q];
    assign push_blkcmd = push_blk && !blk_cst_q[blk_sel_q] && cmd_slot;
    assign push_any    = push_meta || push_const || push_blkcmd;

    // 当前块要发的那一段：字数、块内偏移、是否最后一段 / 最后一块。
    logic [7:0]  blk_rem;
    logic [7:0]  blk_chunk;
    logic [7:0]  blk_next;
    logic        blk_lastc;
    logic        blk_fin;
    logic [24:0] blk_cmd_addr;

    assign blk_rem      = blk_n_q[blk_sel_q] - {1'b0, blk_off_q};
    assign blk_chunk    = (blk_rem > 8'd64) ? 8'd64 : blk_rem;
    assign blk_next     = {1'b0, blk_off_q} + blk_chunk;
    assign blk_lastc    = (blk_next == blk_n_q[blk_sel_q]);
    assign blk_fin      = (blk_sel_q == last_sel_q);
    assign blk_cmd_addr = blk_addr_q[blk_sel_q] + 25'(blk_off_q);

    // ---------------------------------------------------------------- 状态机
    always_ff @(posedge clk) begin
        blk_t       bt;
        desc_t      nd;
        rec_t       rq_rec;
        logic [1:0] nb;
        logic       pop_v;
        logic       rq_push_v;
        logic       dir_hit, step_hit;

        if (rst) begin
            state_q       <= ST_IDLE;
            gen_on_q      <= 1'b0;
            gen_done_q    <= 1'b0;
            meta_idx_q    <= 2'd0;
            blk_sel_q     <= 2'd3;
            blk_off_q     <= 7'd0;
            df_wp         <= '0;
            df_rp         <= '0;
            df_cnt        <= '0;
            cmd_valid_q   <= 1'b0;
            beat_q        <= 7'd0;
            dir_valid_q   <= 1'b0;
            step_valid_q  <= 1'b0;
            dir_ok_q      <= 1'b0;
            step_ok_q     <= 1'b0;
            info_start_q  <= 1'b0;
            info_ack_q    <= 1'b0;
            i_valid_q     <= 1'b0;
            i_done_q      <= 1'b0;
            rq_wp         <= '0;
            rq_rp         <= '0;
            rq_cnt        <= '0;
            rq_out_valid  <= 1'b0;
            patch_q       <= '0;
            wd_q          <= 1'b0;
            wc_q          <= 1'b0;
            wa_q          <= 1'b0;
            m_dir_q       <= 1'b0;
            m_step_q      <= 1'b0;
            m_bnd_q       <= 1'b0;
            first_sel_q   <= 2'd3;
            last_sel_q    <= 2'd3;
        end else begin
            pop_v = 1'b0;
            rq_push_v = 1'b0;

            // -------------------------------------------------- 请求（只在 IDLE）
            if (state_q == ST_IDLE) begin
                if (frame_start) begin
                    dir_valid_q  <= 1'b0;
                    step_valid_q <= 1'b0;
                end else if (s_valid) begin
                    dir_hit  = dir_valid_q && (dir_addr_in == dir_addr_q);
                    step_hit = step_valid_q && (step_addr_in == step_addr_q);

                    patch_q     <= s_patch;
                    wd_q        <= s_want_disp;
                    wc_q        <= s_want_color;
                    wa_q        <= s_want_alpha;
                    m_dir_q     <= !dir_hit;
                    m_step_q    <= s_want_disp && !step_hit;
                    m_bnd_q     <= s_want_disp;
                    first_sel_q <= first_blk(s_want_disp, s_want_color, s_want_alpha);
                    last_sel_q  <= last_blk(s_want_disp, s_want_color, s_want_alpha);
                    dir_addr_q  <= dir_addr_in;
                    dir_valid_q <= dir_hit;
                    if (s_want_disp) begin
                        step_addr_q  <= step_addr_in;
                        step_valid_q <= step_hit;
                    end
                    dir_ok_q    <= dir_hit;
                    step_ok_q   <= !s_want_disp || step_hit;
                    if (dir_hit) begin
                        // 目录命中：块参数这一拍就算好（不等任何数据）。
                        for (int b = 0; b < 3; b++) begin
                            bt = blk_from(dir_word_q, s_patch[1:0], cfg_tex_base, 2'(b));
                            blk_addr_q[b] <= bt.addr;
                            blk_n_q[b]    <= bt.nwords;
                            blk_cst_q[b]  <= bt.cst;
                            blk_kind_q[b] <= bt.kind;
                            blk_cval_q[b] <= bt.cval;
                        end
                    end
                    meta_idx_q   <= 2'd0;
                    blk_sel_q    <= first_blk(s_want_disp, s_want_color, s_want_alpha);
                    blk_off_q    <= 7'd0;
                    gen_on_q     <= 1'b1;
                    gen_done_q   <= 1'b0;
                    beat_q       <= 7'd0;
                    info_start_q <= 1'b0;
                    info_ack_q   <= 1'b0;
                    i_valid_q    <= 1'b0;
                    state_q      <= ST_RUN;
                end
            end

            // -------------------------------------------------- 面片贴图信息
            // 目录 + 步长都到齐的下一拍装信息记录（字段取自两个缓存寄存器）。
            if ((state_q == ST_RUN) && dir_ok_q && step_ok_q && !info_start_q) begin
                i_patch_q     <= patch_q;
                i_disp_lvl_q  <= f_flags[0] ? 3'd0 : f_disp_lvl[2:0];
                i_color_lvl_q <= f_flags[1] ? 3'd0 : f_color_lvl[2:0];
                i_alpha_lvl_q <= f_flags[2] ? 3'd0 : f_color_lvl[2:0];
                i_flags_q     <= f_flags;
                i_step_q16_q  <= wd_q ? step_field : 32'd0;
                i_done_q      <= (first_sel_q == 2'd3);
                i_valid_q     <= 1'b1;
                info_start_q  <= 1'b1;
            end
            if (i_valid_q && i_ready) begin
                i_valid_q  <= 1'b0;
                info_ack_q <= 1'b1;
            end

            // -------------------------------------------------- 命令生成
            // 读命令寄存器：旧命令被收下就清；这一拍推了新命令就装（同拍时新的优先）。
            if (cmd_valid_q && rd_cmd_ready && !(push_meta || push_blkcmd))
                cmd_valid_q <= 1'b0;

            if ((state_q == ST_RUN) && gen_on_q && !gen_done_q
                && (meta_idx_q != 2'd3) && !nmeta_found) begin
                meta_idx_q <= 2'd3;             // 后面的元数据都不发
            end

            if (push_meta) begin
                meta_idx_q <= nmeta + 2'd1;
                nd = '0;
                nd.nwords = 7'd1;
                case (nmeta)
                    2'd0: begin
                        nd.ct     = CT_DIR;
                        cmd_addr_q <= dir_addr;
                        cmd_len_q  <= 7'd0;
                    end
                    2'd1: begin
                        nd.ct     = CT_STEP;
                        cmd_addr_q <= step_addr;
                        cmd_len_q  <= 7'd0;
                    end
                    default: begin
                        nd.ct     = CT_BND;
                        nd.nwords = 7'd2;
                        cmd_addr_q <= bnd_addr;
                        cmd_len_q  <= 7'd1;
                    end
                endcase
                cmd_valid_q <= 1'b1;
            end else if (push_const) begin
                nd = '0;
                nd.ct       = CT_CONST;
                nd.nwords   = 7'd1;
                nd.kind     = blk_kind_q[blk_sel_q];
                nd.cval     = blk_cval_q[blk_sel_q];
                nd.blk_last = blk_fin;
                nb = next_blk(blk_sel_q, wd_q, wc_q, wa_q);
                blk_sel_q <= nb;
                blk_off_q <= 7'd0;
                if (nb == 2'd3) gen_done_q <= 1'b1;
            end else if (push_blkcmd) begin
                nd = '0;
                nd.ct         = CT_BLK;
                nd.nwords     = blk_chunk[6:0];
                nd.kind       = blk_kind_q[blk_sel_q];
                nd.wbase      = blk_off_q;
                nd.last_chunk = blk_lastc;
                nd.blk_last   = blk_fin;
                cmd_addr_q    <= blk_cmd_addr;
                cmd_len_q     <= 7'(blk_chunk - 8'd1);
                cmd_valid_q   <= 1'b1;
                if (blk_lastc) begin
                    nb = next_blk(blk_sel_q, wd_q, wc_q, wa_q);
                    blk_sel_q <= nb;
                    blk_off_q <= 7'd0;
                    if (nb == 2'd3) gen_done_q <= 1'b1;
                end else begin
                    blk_off_q <= blk_next[6:0];
                end
            end else if (gen_base && meta_done && (blk_sel_q == 2'd3)) begin
                gen_done_q <= 1'b1;
            end

            // -------------------------------------------------- 收数据 / 装载记录 FIFO
            // 输出寄存器：下游收下（ld_take）或空着且 FIFO 有记录时读下一条。
            if (rq_pop) begin
                rq_out_valid <= 1'b1;
            end else if (ld_take) begin
                rq_out_valid <= 1'b0;
            end

            if ((state_q == ST_RUN) && !df_empty) begin
                if (head.ct == CT_CONST) begin
                    // 常数块：不读 DDR，合成一条记录（FIFO 有地方就写）。
                    if (!rq_full) begin
                        rq_rec = '{data: 512'(head.cval), kind: head.kind,
                                   word: 7'd0, last: 1'b1, done: head.blk_last};
                        rq_push_v = 1'b1;
                        pop_v     = 1'b1;
                    end
                end else if (rd_dat_valid && rd_dat_ready) begin
                    case (head.ct)
                        CT_DIR: begin
                            dir_word_q  <= rd_dat_data;
                            dir_valid_q <= 1'b1;
                            dir_ok_q    <= 1'b1;
                            // 目录字到的那一拍把三块参数算进寄存器（后面发块命令只用一条加法）。
                            for (int b = 0; b < 3; b++) begin
                                bt = blk_from(rd_dat_data, patch_q[1:0],
                                              cfg_tex_base, 2'(b));
                                blk_addr_q[b] <= bt.addr;
                                blk_n_q[b]    <= bt.nwords;
                                blk_cst_q[b]  <= bt.cst;
                                blk_kind_q[b] <= bt.kind;
                                blk_cval_q[b] <= bt.cval;
                            end
                        end
                        CT_STEP: begin
                            step_word_q  <= rd_dat_data;
                            step_valid_q <= 1'b1;
                            step_ok_q    <= 1'b1;
                        end
                        CT_BND: begin
                            rq_rec = '{data: rd_dat_data, kind: 2'd3,
                                       word: 7'(beat_q), last: (beat_q == 7'd1),
                                       done: 1'b0};
                            rq_push_v = 1'b1;
                        end
                        default: begin  // CT_BLK
                            rq_rec = '{data: rd_dat_data, kind: head.kind,
                                       word: 7'(head.wbase + beat_q),
                                       last: (beat_q == head.nwords - 7'd1)
                                             && head.last_chunk,
                                       done: (beat_q == head.nwords - 7'd1)
                                             && head.last_chunk && head.blk_last};
                            rq_push_v = 1'b1;
                        end
                    endcase
                    if (beat_q == head.nwords - 7'd1) begin
                        beat_q <= 7'd0;
                        pop_v  = 1'b1;
                    end else begin
                        beat_q <= beat_q + 7'd1;
                    end
                end
            end

            // -------------------------------------------------- FIFO 指针
            if (push_any) begin
                df_q[df_wp] <= nd;
                df_wp       <= (df_wp == 3'(QD-1)) ? '0 : df_wp + 3'd1;
            end
            if (pop_v) begin
                df_rp <= (df_rp == 3'(QD-1)) ? '0 : df_rp + 3'd1;
            end
            df_cnt <= df_cnt + (push_any ? 4'd1 : 4'd0) - (pop_v ? 4'd1 : 4'd0);

            if (rq_push_v) begin
                rq_wp <= (rq_wp == 8'(DQ-1)) ? '0 : rq_wp + 8'd1;
            end
            if (rq_pop) begin
                rq_rp <= (rq_rp == 8'(DQ-1)) ? '0 : rq_rp + 8'd1;
            end
            rq_cnt <= rq_cnt + (rq_push_v ? 9'd1 : 9'd0) - (rq_pop ? 9'd1 : 9'd0);

            // -------------------------------------------------- 请求结束
            if ((state_q == ST_RUN) && gen_done_q && df_empty && info_ack_q
                && !i_valid_q && !cmd_valid_q && (rq_cnt == '0) && !rq_out_valid) begin
                gen_on_q <= 1'b0;
                state_q  <= ST_IDLE;
            end
        end
    end

endmodule
`default_nettype wire
