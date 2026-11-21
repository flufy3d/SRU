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
// 二、请求与缓存
//
//   一次处理一个请求（s_ready 只在空闲时为高）。目录字与步长字各缓存一个字
//   （字地址 + 512 位数据）：这次要的字地址与缓存相同就不发读命令；frame_start
//   单拍把两个缓存置无效。步长只在 s_want_disp 为真时读；不要位移时不读，信息
//   里的步长字段给 0。边界记录不缓存：要位移的请求每片都读两个字，地址由
//   cfg_bnd_base 加片号的移位得到（没有乘法器）。常数块的目录字段当值字段用时，
//   低 8 / 16 位就是常数值。
//
// 三、面片贴图信息（一条记录，先于这一片的任何装载记录被收下）
//
//   disp_lvl / color_lvl / alpha_lvl 是**有效等级**：各自的块是常数时记 0，
//   非常数块照目录里的等级。颜色与 alpha 共用目录里的颜色等级字段，但两个
//   常数标志独立，所以「颜色常数、alpha 非常数」和「颜色非常数、alpha 常数」
//   两种片里 color_lvl 与 alpha_lvl 不同。alpha 块的字数按 alpha_lvl 算
//   （数据按目录里的颜色等级排）。
//   step_q16 是 32 位有符号的原值；不请求位移时是 0。
//
// 四、贴图块与装载记录
//
//   块顺序固定为 [位移][颜色][alpha]，只输出被请求的那些。请求位移时先读这一片
//   的边界记录（两个字），再输出 [边界记录 0][边界记录 1][位移][颜色][alpha]：
//   两条给定序记录 kind = 3、word = 0 / 1、last 在第二条为 1、done 恒 0（请求的
//   done 仍随最后一条贴图块记录带出）。非常数块读
//   n = ceil(L*L*每纹素字节数 / 64) 个字，一条命令最多 64 字（等级 6 的颜色块
//   128 字，分两条），每个字原样输出一条装载记录。常数块不读 DDR，合成一条
//   word = 0、last = 1、done 随请求的记录：最低一个纹素是常数值（位移取偏移
//   字段低 8 位、颜色取低 16 位、alpha 恒 255），其余位 0。
//   ld_kind：0 位移、1 alpha、2 颜色、3 边界记录（前三个与 sru_tex_sample 的
//   KIND 相同）。
//   ld_word：块内字号（位移 / alpha 0..63，颜色 0..127，边界记录 0..1）。
//
//   请求结束标记用 i_done / ld_done 两位：随最后一条装载记录带出；没有任何块
//   要读时随信息记录带出（i_done = 1）。这样下游不用另接一条 done 脉冲。
//
// 五、状态机（11 个状态）与拍数
//
//   IDLE →（缓存都不命中）META_CMD → META_DAT →（还要读步长）META_CMD →
//   META_DAT → PREP → INFO →（要位移）BND_CMD → BND_DAT ×2 → NEXT →
//   {CONST | BLK_CMD → BLK_DAT} → NEXT → …
//   META_CMD 是目录 / 步长命令握手，META_DAT 是收那一个字；PREP 把信息记录
//   装进寄存器；INFO 等信息被收下；BND_CMD 是边界记录命令握手，BND_DAT 收两个
//   字（各输出一条装载记录，ld_ready 为 0 时停住，不丢字）；CONST 输出合成的
//   常数记录；BLK_CMD 发当前命令（每条命令最多 64 字），BLK_DAT 收字并逐条输出
//   装载记录；NEXT 选下一块或回 IDLE（从边界记录进来时启动的是 blk_sel_q 本身，
//   不是它的下一块）。
//   固定开销（不含 DDR 回数据的等待）：目录命中、不要步长时 2 拍（PREP、INFO）；
//   每读一个目录 / 步长字加 2 拍（命令握手 + 数据握手）；要位移时边界记录再加
//   1 拍命令握手 + 2 拍收字 + 1 拍 NEXT（收字与装载记录握手重叠，反压时停住）；
//   每块开始 / 结束各 1 拍（INFO 握手后进 BLK_CMD 或 CONST，块结束后进 NEXT）；
//   贴图块的连续字在 BLK_DAT 里一拍一个（受 DDR 数据通道和 ld_ready 反压）。
//   frame_start 在 IDLE 采样（帧与帧之间给）；请求处理中来的 frame_start 忽略。
//
//   所有运算只有加法、移位和比较：块字数 n = (1 << (2·lvl + bpp_log2) + 63) >> 6，
//   等级是 2 的幂；边界记录地址 = cfg_bnd_base + {patch, 1'b0}；没有乘法器、
//   没有除法器。
//   握手：rd_cmd_valid / rd_dat_ready / i_valid / ld_valid 都不组合依赖同一通道
//   的 ready；i_valid、ld_valid 是寄存器，拉高后保持到握手、数据不变。
//   纯数据寄存器（i_*、ld_data 等）不复位，控制寄存器（valid、状态机、计数器、
//   指针）在同步高有效复位里置位。
module sru_tex_loader (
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

    typedef enum logic [3:0] {
        ST_IDLE,        // 等请求（s_ready 为高）
        ST_META_CMD,    // 目录 / 步长命令握手
        ST_META_DAT,    // 收目录 / 步长的那个字
        ST_PREP,        // 把信息记录与第一块参数装进寄存器
        ST_INFO,        // 信息记录等待被收下
        ST_BND_CMD,     // 边界记录命令握手
        ST_BND_DAT,     // 收边界记录的两个字
        ST_CONST,       // 输出合成的常数装载记录
        ST_BLK_CMD,     // 贴图块当前命令握手
        ST_BLK_DAT,     // 收字并逐条输出装载记录
        ST_NEXT         // 选下一块或结束
    } state_t;

    state_t state_q;

    // ---- 请求 ----
    logic [13:0] patch_q;
    logic        want_disp_q, want_color_q, want_alpha_q;

    // ---- 目录 / 步长缓存（各一个字） ----
    logic [24:0]  dir_addr_q;
    logic         dir_valid_q;
    logic [511:0] dir_word_q;
    logic [24:0]  step_addr_q;
    logic         step_valid_q;
    logic [511:0] step_word_q;
    logic         rd_is_step_q;                 // 本次元数据读的是步长字

    // ---- 当前读命令 ----
    logic [24:0] cmd_addr_q;
    logic [6:0]  cmd_len_q;                     // 字数减 1

    // ---- 边界记录 ----
    logic [1:0]  bnd_rem_q;                     // 还没收的字数（2 -> 0）
    logic        bnd_word_q;                    // 下一字的字号（0 / 1）
    logic        bnd_first_q;                   // 边界记录之后先启动 blk_sel_q 本身

    // ---- 面片贴图信息 ----
    logic        i_valid_q;
    logic [13:0] i_patch_q;
    logic [2:0]  i_disp_lvl_q;
    logic [2:0]  i_color_lvl_q;
    logic [2:0]  i_alpha_lvl_q;
    logic [2:0]  i_flags_q;
    logic [31:0] i_step_q16_q;
    logic        i_done_q;

    // ---- 贴图块进度 ----
    logic [1:0]  blk_sel_q;                     // 0 位移、1 颜色、2 alpha、3 无
    logic [1:0]  last_sel_q;                    // 本次请求最后要的一块（3 = 无）
    logic [1:0]  blk_kind_q;                    // 装载记录的 kind
    logic [7:0]  blk_rem_q;                     // 本块还没收的字数
    logic [7:0]  blk_word_q;                    // 下一字的块内字号（0..127）
    logic [24:0] blk_addr_q;                    // 下一字的字地址
    logic [7:0]  cmd_left_q;                    // 当前命令还没收的字数

    // ---- 装载记录 ----
    logic         ld_valid_q;
    logic [1:0]   ld_kind_q;
    logic [6:0]   ld_word_q;
    logic [511:0] ld_data_q;
    logic         ld_last_q;
    logic         ld_done_q;

    // ---------------------------------------------------------------- 目录 / 步长字段
    // 字节 0 是字的 [7:0]，记录 r 的起点是 128*r。
    logic [127:0] drec;
    logic [31:0]  f_disp_off;
    logic [31:0]  f_color_off;
    logic [31:0]  f_alpha_off;
    logic [3:0]   f_disp_lvl;
    logic [3:0]   f_color_lvl;
    logic [2:0]   f_flags;
    logic [31:0]  step_field;

    assign drec        = dir_word_q[{patch_q[1:0], 7'd0} +: 128];
    assign f_disp_off  = drec[31:0];
    assign f_color_off = drec[63:32];
    assign f_alpha_off = drec[95:64];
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

    // ---------------------------------------------------------------- 块参数
    // 每块的参数从目录字段组合算：是否常数、字数、起始字地址、装载记录的 kind、
    // 常数块合成的 512 位字。bidx：0 位移、1 颜色、2 alpha（信息记录里的有效
    // 等级在 ST_PREP 里单独算）。

    typedef struct packed {
        logic         cst;          // 常数块（不读 DDR）
        logic [7:0]   nwords;       // 非常数块的字数
        logic [24:0]  addr;         // 非常数块的第一个字地址
        logic [1:0]   kind;         // 装载记录的 kind
        logic [511:0] cdata;        // 常数块合成的字
    } blk_t;

    // 块字数：ceil(2^(2*lvl + two_bytes) / 64)，只用移位和加法。
    function automatic logic [7:0] block_words(input logic [2:0] lvl,
                                               input logic       two_bytes);
        logic [13:0] nbytes;
        nbytes = 14'd1 << ({1'b0, lvl, 1'b0} + (two_bytes ? 5'd1 : 5'd0));
        return 8'((16'(nbytes) + 16'd63) >> 6);
    endfunction

    function automatic blk_t blk_of(input logic [1:0] bidx);
        blk_t b;
        b     = '0;
        b.cst = f_flags[bidx];
        case (bidx)
            2'd0: begin
                b.kind      = 2'd0;
                b.addr      = cfg_tex_base + 25'(f_disp_off);
                b.cdata[7:0] = f_disp_off[7:0];
                b.nwords    = block_words(f_disp_lvl[2:0], 1'b0);
            end
            2'd1: begin
                b.kind       = 2'd2;
                b.addr       = cfg_tex_base + 25'(f_color_off);
                b.cdata[15:0] = f_color_off[15:0];
                b.nwords     = block_words(f_color_lvl[2:0], 1'b1);
            end
            default: begin
                b.kind      = 2'd1;
                b.addr      = cfg_tex_base + 25'(f_alpha_off);
                b.cdata[7:0] = 8'hFF;
                // alpha 块按目录里的颜色等级排（与颜色块是否常数无关）。
                b.nwords    = block_words(f_color_lvl[2:0], 1'b0);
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

    assign rd_cmd_valid = (state_q == ST_META_CMD) || (state_q == ST_BND_CMD)
                       || (state_q == ST_BLK_CMD);
    assign rd_cmd_addr  = cmd_addr_q;
    assign rd_cmd_len   = cmd_len_q;

    // 收字条件：元数据一个字；边界记录还有字没收且装载记录寄存器空或正被收下；
    // 贴图块要还有字没收到，且装载记录寄存器空或正被收下（同一拍收旧记录、
    // 装新字）。反压时数据保持，不丢字。
    assign rd_dat_ready = (state_q == ST_META_DAT)
                       || ((state_q == ST_BND_DAT) && (bnd_rem_q != 2'd0)
                           && (!ld_valid_q || ld_ready))
                       || ((state_q == ST_BLK_DAT) && (cmd_left_q != 8'd0)
                           && (!ld_valid_q || ld_ready));

    assign i_valid      = i_valid_q;
    assign i_patch      = i_patch_q;
    assign i_disp_lvl   = i_disp_lvl_q;
    assign i_color_lvl  = i_color_lvl_q;
    assign i_alpha_lvl  = i_alpha_lvl_q;
    assign i_flags      = i_flags_q;
    assign i_step_q16   = $signed(i_step_q16_q);
    assign i_done       = i_done_q;

    assign ld_valid     = ld_valid_q;
    assign ld_kind      = ld_kind_q;
    assign ld_word      = ld_word_q;
    assign ld_data      = ld_data_q;
    assign ld_last      = ld_last_q;
    assign ld_done      = ld_done_q;

    // ---------------------------------------------------------------- 状态机
    always_ff @(posedge clk) begin
        blk_t        bp;
        logic [1:0]  nb;
        logic [7:0]  chunk;

        if (rst) begin
            state_q      <= ST_IDLE;
            dir_valid_q  <= 1'b0;
            step_valid_q <= 1'b0;
            rd_is_step_q <= 1'b0;
            i_valid_q    <= 1'b0;
            i_done_q     <= 1'b0;
            ld_valid_q   <= 1'b0;
            ld_last_q    <= 1'b0;
            ld_done_q    <= 1'b0;
            patch_q      <= '0;
            want_disp_q  <= 1'b0;
            want_color_q <= 1'b0;
            want_alpha_q <= 1'b0;
            blk_sel_q    <= 2'd3;
            last_sel_q   <= 2'd3;
            blk_rem_q    <= 8'd0;
            blk_word_q   <= 8'd0;
            cmd_left_q   <= 8'd0;
            bnd_rem_q    <= 2'd0;
            bnd_word_q   <= 1'b0;
            bnd_first_q  <= 1'b0;
        end else begin
            case (state_q)
                // -------------------------------------------------- 空闲
                ST_IDLE: begin
                    if (frame_start) begin
                        dir_valid_q  <= 1'b0;
                        step_valid_q <= 1'b0;
                    end else if (s_valid) begin
                        patch_q      <= s_patch;
                        want_disp_q  <= s_want_disp;
                        want_color_q <= s_want_color;
                        want_alpha_q <= s_want_alpha;
                        if (!(dir_valid_q && (dir_addr_in == dir_addr_q))) begin
                            // 目录字不命中：先读它。
                            rd_is_step_q <= 1'b0;
                            cmd_addr_q   <= dir_addr_in;
                            cmd_len_q    <= 7'd0;
                            state_q      <= ST_META_CMD;
                        end else if (s_want_disp
                                     && !(step_valid_q && (step_addr_in == step_addr_q))) begin
                            // 目录命中、步长不命中。
                            rd_is_step_q <= 1'b1;
                            cmd_addr_q   <= step_addr_in;
                            cmd_len_q    <= 7'd0;
                            state_q      <= ST_META_CMD;
                        end else begin
                            state_q <= ST_PREP;
                        end
                    end
                end

                // -------------------------------------------------- 目录 / 步长
                ST_META_CMD: begin
                    if (rd_cmd_ready) state_q <= ST_META_DAT;
                end

                ST_META_DAT: begin
                    if (rd_dat_valid) begin
                        if (rd_is_step_q) begin
                            step_addr_q  <= cmd_addr_q;
                            step_word_q  <= rd_dat_data;
                            step_valid_q <= 1'b1;
                            state_q      <= ST_PREP;
                        end else begin
                            dir_addr_q <= cmd_addr_q;
                            dir_word_q <= rd_dat_data;
                            dir_valid_q <= 1'b1;
                            if (want_disp_q
                                && !(step_valid_q && (step_addr == step_addr_q))) begin
                                rd_is_step_q <= 1'b1;
                                cmd_addr_q   <= step_addr;
                                cmd_len_q    <= 7'd0;
                                state_q      <= ST_META_CMD;
                            end else begin
                                state_q <= ST_PREP;
                            end
                        end
                    end
                end

                // -------------------------------------------------- 信息记录
                ST_PREP: begin
                    i_patch_q     <= patch_q;
                    i_disp_lvl_q  <= f_flags[0] ? 3'd0 : f_disp_lvl[2:0];
                    i_color_lvl_q <= f_flags[1] ? 3'd0 : f_color_lvl[2:0];
                    i_alpha_lvl_q <= f_flags[2] ? 3'd0 : f_color_lvl[2:0];
                    i_flags_q     <= f_flags;
                    i_step_q16_q  <= want_disp_q ? step_field : 32'd0;
                    blk_sel_q     <= first_blk(want_disp_q, want_color_q, want_alpha_q);
                    last_sel_q    <= last_blk(want_disp_q, want_color_q, want_alpha_q);
                    i_done_q      <= (first_blk(want_disp_q, want_color_q,
                                                want_alpha_q) == 2'd3);
                    i_valid_q     <= 1'b1;
                    state_q       <= ST_INFO;
                end

                ST_INFO: begin
                    if (i_ready) begin
                        i_valid_q <= 1'b0;
                        if (blk_sel_q == 2'd3) begin
                            state_q <= ST_IDLE;
                        end else if (want_disp_q) begin
                            // 先读这一片的边界记录（两个字），再输出第一块。
                            cmd_addr_q  <= bnd_addr;
                            cmd_len_q   <= 7'd1;
                            bnd_rem_q   <= 2'd2;
                            bnd_word_q  <= 1'b0;
                            bnd_first_q <= 1'b1;
                            state_q     <= ST_BND_CMD;
                        end else begin
                            bp = blk_of(blk_sel_q);
                            blk_kind_q <= bp.kind;
                            if (bp.cst) begin
                                ld_kind_q  <= bp.kind;
                                ld_word_q  <= 7'd0;
                                ld_data_q  <= bp.cdata;
                                ld_last_q  <= 1'b1;
                                ld_done_q  <= (blk_sel_q == last_sel_q);
                                ld_valid_q <= 1'b1;
                                state_q    <= ST_CONST;
                            end else begin
                                blk_rem_q    <= bp.nwords;
                                blk_word_q   <= 8'd0;
                                blk_addr_q   <= bp.addr;
                                chunk        = (bp.nwords > 8'd64) ? 8'd64 : bp.nwords;
                                cmd_addr_q   <= bp.addr;
                                cmd_len_q    <= 7'(chunk - 8'd1);
                                cmd_left_q   <= chunk;
                                state_q      <= ST_BLK_CMD;
                            end
                        end
                    end
                end

                // -------------------------------------------------- 边界记录
                ST_BND_CMD: begin
                    if (rd_cmd_ready) state_q <= ST_BND_DAT;
                end

                ST_BND_DAT: begin
                    // 旧装载记录握手；两个字都交出去以后从 NEXT 启动第一块。
                    if (ld_valid_q && ld_ready) begin
                        ld_valid_q <= 1'b0;
                        if (bnd_rem_q == 2'd0) state_q <= ST_NEXT;
                    end
                    // 捕获一个边界记录字，装进装载记录寄存器。
                    if (rd_dat_valid && rd_dat_ready) begin
                        ld_valid_q <= 1'b1;
                        ld_kind_q  <= 2'd3;
                        ld_word_q  <= {6'd0, bnd_word_q};
                        ld_data_q  <= rd_dat_data;
                        ld_last_q  <= (bnd_rem_q == 2'd1);
                        ld_done_q  <= 1'b0;
                        bnd_word_q <= bnd_word_q + 1'b1;
                        bnd_rem_q  <= bnd_rem_q - 2'd1;
                    end
                end

                // -------------------------------------------------- 常数块
                ST_CONST: begin
                    if (ld_ready) begin
                        ld_valid_q <= 1'b0;
                        state_q    <= ST_NEXT;
                    end
                end

                // -------------------------------------------------- 贴图块
                ST_BLK_CMD: begin
                    if (rd_cmd_ready) state_q <= ST_BLK_DAT;
                end

                ST_BLK_DAT: begin
                    // 旧装载记录握手（可能与新字的捕获同拍）。
                    if (ld_valid_q && ld_ready) begin
                        ld_valid_q <= 1'b0;
                        if (cmd_left_q == 8'd0) begin
                            if (blk_rem_q == 8'd0) begin
                                state_q <= ST_NEXT;
                            end else begin
                                chunk      = (blk_rem_q > 8'd64) ? 8'd64 : blk_rem_q;
                                cmd_addr_q <= blk_addr_q;
                                cmd_len_q  <= 7'(chunk - 8'd1);
                                cmd_left_q <= chunk;
                                state_q    <= ST_BLK_CMD;
                            end
                        end
                    end
                    // 捕获一个 DDR 字，装进装载记录寄存器。
                    if (rd_dat_valid && rd_dat_ready) begin
                        ld_valid_q   <= 1'b1;
                        ld_kind_q    <= blk_kind_q;
                        ld_word_q    <= blk_word_q[6:0];
                        ld_data_q    <= rd_dat_data;
                        ld_last_q    <= (blk_rem_q == 8'd1);
                        ld_done_q    <= (blk_rem_q == 8'd1) && (blk_sel_q == last_sel_q);
                        blk_word_q   <= blk_word_q + 8'd1;
                        blk_rem_q    <= blk_rem_q - 8'd1;
                        blk_addr_q   <= blk_addr_q + 25'd1;
                        cmd_left_q   <= cmd_left_q - 8'd1;
                    end
                end

                // -------------------------------------------------- 下一块 / 结束
                default: begin  // ST_NEXT
                    // 从边界记录进来时启动 blk_sel_q 本身（第一块），否则前进一块。
                    nb = bnd_first_q ? blk_sel_q
                                     : next_blk(blk_sel_q, want_disp_q, want_color_q,
                                                want_alpha_q);
                    bnd_first_q <= 1'b0;
                    if (nb == 2'd3) begin
                        state_q <= ST_IDLE;
                    end else begin
                        blk_sel_q <= nb;
                        bp = blk_of(nb);
                        blk_kind_q <= bp.kind;
                        if (bp.cst) begin
                            ld_kind_q  <= bp.kind;
                            ld_word_q  <= 7'd0;
                            ld_data_q  <= bp.cdata;
                            ld_last_q  <= 1'b1;
                            ld_done_q  <= (nb == last_sel_q);
                            ld_valid_q <= 1'b1;
                            state_q    <= ST_CONST;
                        end else begin
                            blk_rem_q    <= bp.nwords;
                            blk_word_q   <= 8'd0;
                            blk_addr_q   <= bp.addr;
                            chunk        = (bp.nwords > 8'd64) ? 8'd64 : bp.nwords;
                            cmd_addr_q   <= bp.addr;
                            cmd_len_q    <= 7'(chunk - 8'd1);
                            cmd_left_q   <= chunk;
                            state_q      <= ST_BLK_CMD;
                        end
                    end
                end
            endcase
        end
    end

endmodule
`default_nettype wire
