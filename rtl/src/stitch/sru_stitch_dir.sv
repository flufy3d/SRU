`default_nettype none
// 缝合的边缓冲目录：槽位分配、按边号找配对对象、释放。
//
// 本单元只管**描述符**，不碰顶点数据。它决定一个新到的接口片和缓冲里的谁配对、
// 按什么顺序输出配对记录、槽什么时候回到空闲表。输出流就是 `sru_stitch_pair` 的
// 输入（配对记录）加上每个事件的应答记录。
//
// 端口（valid/ready 流，单时钟，同步高有效复位）：
//   输入事件 s_*（一条处理完才收下一条；s_ready 只在 IDLE 且输出无积压时为高）：
//     s_ev    2   0 = PIECE，1 = PATCH_DONE，2 = FRAME_START，3 = QUERY
//     s_kind  1   PIECE：0 = 面片边界，1 = 片内拆分线
//     s_key   21  PIECE：kind 0 是边号（低 16 位有效）；kind 1 是线键
//                 QUERY：只用低 16 位（边号），其余位不管
//     s_orig  14  原始面片号
//     s_hi    1   只对 kind 1 有意义
//     s_count 3   只对 kind 0：这条边被几个不同的原始面片用到（来自离线邻接表）
//     s_n     6 / s_num0 13 / s_e 14 / s_flip 1   描述符（位宽同 sru_stitch_pair）
//     s_key0..3   16  PATCH_DONE 的 4 条边
//     s_count0..3 3   PATCH_DONE 的 4 条边的使用计数
//   输出记录 m_*（一条记录一拍，valid/ready 握手；valid 不组合依赖 ready）：
//     m_rec   1   0 = 配对，1 = 应答
//     配对：m_a_base / m_b_base（15 位 = 槽号 × 17）、m_a_n / m_b_n、m_a_num0 /
//           m_b_num0、m_a_e / m_b_e、m_a_flip / m_b_flip、m_a_first（并列时 a 算细侧：
//             kind 0 恒 1、kind 1 取 a 的 hi）、
//           m_a_orig / m_b_orig
//     应答：m_ev（原事件类型）、m_stored、m_slot、m_npairs、m_nfree、m_err_full、
//           m_err_lines
//     配对记录里应答字段全 0，应答记录里配对字段全 0。
//     QUERY 的查询记录也是 m_rec = 0，但只有 a 侧字段：m_a_base / m_a_n / m_a_num0 /
//     m_a_e / m_a_flip / m_a_orig 是这个接口片的，b 侧与 m_a_first 全 0；
//     应答里 m_ev = 3、m_stored = 0、m_slot = 0、m_npairs = 查询记录条数。
//   busy：非 IDLE 时为高（含启动清空与 FRAME_START 的重建空闲表）。
//
// 行为（与 `tools/rtl/cases_stitch_dir.StitchDirModel` 逐条相同）：
//   PIECE，kind = 0，count >= 2：
//     从空闲表取一个槽 s（表空 -> err_full，当作 stored = 0，不配对），按**到达先后**
//     列出同边号、orig 不同的缓冲接口片 p，各输出一条 a = p、b = 新片、a_first = 1 的
//     配对；然后把新片挂到这条边的链表尾，最后输出应答（stored = 1、slot = s）。
//   PIECE，kind = 0，count <= 1：不分配、不配对，只输出应答（stored = 0）。
//   PIECE，kind = 1：同 kind 0，但配对对象是同线键、hi 相反的接口片。线目录是
//     LINES 项的相联表（安装取最小空闲下标）；表满 -> err_lines，当作 stored = 0。
//     空闲表与线目录都满时 err_full 优先（先查空闲表）。
//   PATCH_DONE：4 条边按下标 0..3，同一个边号只算一次（与前面的下标比），count <= 1
//     的跳过；该边「已完成面片数」加 1，达到 count 时按链表顺序把槽追加到空闲表尾，
//     边状态清掉。然后按相联表下标顺序（= 登记顺序）释放全部 kind = 1 的链表，
//     线内按链表顺序，相联表清空。最后输出应答。
//   FRAME_START：全部槽按 0..SLOTS-1 放回空闲表（表头是 0），清线目录与两个错误
//     标志，输出应答（nfree = SLOTS）。
//   QUERY：只看 s_key 的低 16 位（边号）。**不改任何状态**：不分配、不挂链、不动计数、
//     不动错误标志。这条边在本帧有链表时按到达先后（链表顺序）对链上每一个接口片
//     （不管 orig）各输出一条 a 侧查询记录；然后输出应答。边不在本帧或链表为空时只
//     输出应答（npairs = 0）。查询不区分 kind，永远只看边目录。
//   err_full / err_lines 粘滞到下一个 FRAME_START。
//
// 边目录（按边号直接寻址，2^EIDW 项，每项 {stamp, done, used, tail, head}）：
//   - 一项属于本帧 <=> stamp == 当前帧戳。帧戳 STAMPW 位，合法值 1..2^STAMPW-1，
//     0 表示「不在任何一帧」。复位后先把全表写成 0、帧戳置 1（启动清空，2^EIDW 拍，
//     期间 busy），以后每个 FRAME_START 只把帧戳加 1；加到 2^STAMPW-1 后再来一帧时
//     花 2^EIDW 拍把全表写成 0、帧戳回到 1（回绕全清）。所以正常情况下每帧不清表。
//   - 释放一条边时把它写成 stamp = 0；同一帧里这条边再被碰到就从空状态重新开始。
//   - 复位后 STAMPW=8 -> 每 255 帧一次全清；默认 SLOTS=1024、2^16 项的目录全清
//     占 65536 拍，摊到每帧约 257 拍。
//
// 存储器（都是同步读、单写口、没有初值；复位/上电内容不靠初值，靠上面的清空）：
//   ed_mem  2^EIDW × (STAMPW + 4 + 1 + 2*SLOTW) 位   边目录
//   sn_mem  SLOTS × (SLOTW + 1) 位                    槽的链表后继 {more, next}
//   si_mem  SLOTS × (ORIGW + 1 + NW + NUMW + EW + 1) 位  槽的 {flip, e, num0, n, hi, orig}
//   fl_mem  SLOTS × (SLOTW + 1) 位                    空闲表的链表后继 {more, next}
//   默认 SLOTS=1024、EIDW=16：33×65536 + 11×1024 + 49×1024 + 11×1024 = 2 235 392 位
//   （约 2.24 Mb；边目录占 2 162 688 位，其余三块共 72 704 位）。
//   线目录（LINES 项）是寄存器相联表，不是存储器。
//
// 拍数（每个事件，无下游反压时）：
//   PIECE（不存储，count <= 1 或错误）：2 拍（分发 + 应答）
//   PIECE（存储，空链）：分发 1 + 边读 2 + 分配 1 + 挂链 1 + 应答 1 = 6 拍
//   PIECE（存储，链上 k 片）：再加 2k 拍（每片一次同步读 + 一次判决/配对输出）
//   PATCH_DONE：分发 1 + 每条非跳过边 (2 + 释放链长 × 1) + 线表检查 LINES 拍
//                + 线链长 × 1 + 应答 1
//   FRAME_START：SLOTS + 1 拍（重建空闲表）+ 应答 1；帧戳回绕时再加 2^EIDW 拍
//   QUERY：分发 1 + 边读 2 + 链长 k × 2（每条查询记录一次同步读 + 一次输出）
//                + 应答 1 = 4 + 2k 拍
//   启动清空：SLOTS + 2^EIDW + 1 拍
// 实测（2026-11-21，Questa 2024.1，bp = 50）：
//   `stitch_dir_scenes` 的 4 个 800x600 机位共 9 360 个事件、4 帧：217 596 拍
//   （含启动 65 536 拍 + 4 次重建空闲表 4 096 拍），约 15.8 拍/事件（不含启动）；
//   `stitch_dir_random` 的 23 653 个事件（其中 3 653 个 QUERY）、7 帧：404 435 拍，
//   约 14.0 拍/事件（不含启动）。QUERY 不改任何状态，每条约 4 + 2k 拍。
//
// 槽号乘 17 用移位加（x*17 = (x<<4) + x），没有乘法器、没有除法器。

module sru_stitch_dir #(
    parameter int SLOTS  = 1024,    // 顶点存储器的槽数（槽基地址 = 槽号 * 17）
    parameter int EIDW   = 16,      // 边号位宽（边目录 2^EIDW 项）
    parameter int LINES  = 16,      // 线目录项数
    parameter int STAMPW = 8        // 帧戳位宽（1..2^STAMPW-1 有效，0 = 未用）
) (
    input  wire logic              clk,
    input  wire logic              rst,
    // 输入事件
    input  wire logic              s_valid,
    output logic                   s_ready,
    input  wire logic [1:0]        s_ev,
    input  wire logic              s_kind,
    input  wire logic [20:0]       s_key,
    input  wire logic [13:0]       s_orig,
    input  wire logic              s_hi,
    input  wire logic [2:0]        s_count,
    input  wire logic [5:0]        s_n,
    input  wire logic [12:0]       s_num0,
    input  wire logic [13:0]       s_e,
    input  wire logic              s_flip,
    input  wire logic [15:0]       s_key0,
    input  wire logic [15:0]       s_key1,
    input  wire logic [15:0]       s_key2,
    input  wire logic [15:0]       s_key3,
    input  wire logic [2:0]        s_count0,
    input  wire logic [2:0]        s_count1,
    input  wire logic [2:0]        s_count2,
    input  wire logic [2:0]        s_count3,
    // 输出记录（配对 + 应答）
    output logic                   m_valid,
    input  wire logic              m_ready,
    output logic                   m_rec,
    output logic [14:0]            m_a_base,
    output logic [14:0]            m_b_base,
    output logic [5:0]             m_a_n,
    output logic [5:0]             m_b_n,
    output logic [12:0]            m_a_num0,
    output logic [12:0]            m_b_num0,
    output logic [13:0]            m_a_e,
    output logic [13:0]            m_b_e,
    output logic                   m_a_flip,
    output logic                   m_b_flip,
    output logic                   m_a_first,
    output logic [13:0]            m_a_orig,
    output logic [13:0]            m_b_orig,
    output logic [1:0]             m_ev,
    output logic                   m_stored,
    output logic [$clog2(SLOTS)-1:0] m_slot,
    output logic [$clog2(SLOTS):0]   m_npairs,
    output logic [$clog2(SLOTS):0]   m_nfree,
    output logic                   m_err_full,
    output logic                   m_err_lines,
    output logic                   busy
);

    // ---------------------------------------------------------------- 位宽
    localparam int SLOTW  = $clog2(SLOTS);
    localparam int NPW    = SLOTW + 1;
    localparam int NFW    = SLOTW + 1;
    localparam int NW     = 6;
    localparam int NUMW   = 13;
    localparam int EW     = 14;
    localparam int ORIGW  = 14;
    localparam int KW     = 21;
    localparam int AW     = 15;
    localparam int DONEW  = 4;
    localparam int EDW    = STAMPW + DONEW + 1 + 2 * SLOTW;
    localparam int SIW    = ORIGW + 1 + NW + NUMW + EW + 1;
    localparam int SNW    = SLOTW + 1;
    localparam int EDEPTH = 1 << EIDW;
    localparam int LINEW  = (LINES > 1) ? $clog2(LINES) : 1;
    localparam int LIW    = $clog2(LINES + 1);
    localparam int FIW    = $clog2(SLOTS + 1);
    localparam int STAMP_MAX = (1 << STAMPW) - 1;

    // ed_mem 的字段位置：{stamp, done, used, tail, head}
    localparam int EDO_TAIL = SLOTW;
    localparam int EDO_USED = 2 * SLOTW;
    localparam int EDO_DONE = 2 * SLOTW + 1;
    localparam int EDO_STAMP = 2 * SLOTW + 1 + DONEW;

    // si_mem 的字段位置：{flip, e, num0, n, hi, orig}
    localparam int SIO_HI   = ORIGW;
    localparam int SIO_N    = ORIGW + 1;
    localparam int SIO_NUM0 = ORIGW + 1 + NW;
    localparam int SIO_E    = ORIGW + 1 + NW + NUMW;
    localparam int SIO_FLIP = ORIGW + 1 + NW + NUMW + EW;

    localparam logic [1:0]
        EV_PIECE      = 2'd0,
        EV_PATCH_DONE = 2'd1,
        EV_FRAME      = 2'd2,
        EV_QUERY      = 2'd3;

    // ---------------------------------------------------------------- 状态
    localparam logic [4:0]
        ST_RESTORE    = 5'd0,
        ST_CLEAR      = 5'd1,
        ST_IDLE       = 5'd2,
        ST_DISPATCH   = 5'd3,
        ST_PC0_RD     = 5'd4,
        ST_PC0_GET    = 5'd5,
        ST_L1_LOOK    = 5'd6,
        ST_L1_ALLOC   = 5'd7,
        ST_WALK_RD    = 5'd8,
        ST_WALK_GET   = 5'd9,
        ST_APPEND     = 5'd10,
        ST_PD_CHK     = 5'd11,
        ST_PD_GET     = 5'd12,
        ST_PD_REL_RD  = 5'd13,
        ST_PD_REL_GET = 5'd14,
        ST_PD_LINE_CHK= 5'd15,
        ST_PD_LINE_RD = 5'd16,
        ST_PD_LINE_GET= 5'd17,
        ST_ACK        = 5'd18,
        ST_Q_RD       = 5'd19,
        ST_Q_GET      = 5'd20,
        ST_Q_WALK_RD  = 5'd21,
        ST_Q_WALK_GET = 5'd22;

    logic [4:0] state;

    // ---------------------------------------------------------------- 输入锁存
    logic [1:0]  ev_r;
    logic        kind_r;
    logic [KW-1:0] key_r;
    logic [ORIGW-1:0] orig_r;
    logic        hi_r;
    logic [2:0]  count_r;
    logic [NW-1:0] n_r;
    logic [NUMW-1:0] num0_r;
    logic [EW-1:0] e_r;
    logic        flip_r;
    logic [15:0] key0_r, key1_r, key2_r, key3_r;
    logic [2:0]  count0_r, count1_r, count2_r, count3_r;

    // ---------------------------------------------------------------- 事件内的寄存器
    logic        stored_r;
    logic [SLOTW-1:0] slot_r;
    logic [NPW-1:0]   npairs_r;
    logic [SLOTW-1:0] alloc;
    logic [SLOTW-1:0] e_head, e_tail;
    logic        e_used;
    logic [DONEW-1:0] e_done;

    // 链表游标
    logic [SLOTW-1:0] walk_s;
    logic [SLOTW-1:0] rel_s;

    // PATCH_DONE
    logic [2:0]  pd_i;
    logic [LIW-1:0] li;
    logic        new_line;
    logic [LINEW-1:0] ln_sel;

    // FRAME_START / 启动
    logic        boot;
    logic        clear_ack;
    logic [FIW-1:0] fi;
    logic [EIDW:0]  ci;
    logic [STAMPW-1:0] stamp_r;

    // 空闲表
    logic [SLOTW-1:0] nf_head;
    logic [SLOTW-1:0] fl_tail;
    logic [NFW-1:0]   nfree;

    // ---------------------------------------------------------------- 线目录（寄存器）
    logic [KW-1:0] ln_key   [0:LINES-1];
    logic          ln_valid [0:LINES-1];
    logic          ln_used  [0:LINES-1];
    logic [SLOTW-1:0] ln_head [0:LINES-1];
    logic [SLOTW-1:0] ln_tail [0:LINES-1];

    // ---------------------------------------------------------------- 存储器
    logic [EDW-1:0]  ed_mem [0:EDEPTH-1];
    logic [SNW-1:0]  sn_mem [0:SLOTS-1];
    logic [SIW-1:0]  si_mem [0:SLOTS-1];
    logic [SNW-1:0]  fl_mem [0:SLOTS-1];

    logic [EDW-1:0]  ed_q;
    logic [SNW-1:0]  sn_q;
    logic [SIW-1:0]  si_q;
    logic [SNW-1:0]  fl_q;

    logic            ed_we;
    logic [EIDW-1:0] ed_wa, ed_ra;
    logic [EDW-1:0]  ed_wd;
    logic            sn_we, si_we, fl_we;
    logic [SLOTW-1:0] sn_wa, si_wa, fl_wa, sl_ra;
    logic [SNW-1:0]  sn_wd, fl_wd;
    logic [SIW-1:0]  si_wd;

    always_ff @(posedge clk) begin
        if (ed_we) ed_mem[ed_wa] <= ed_wd;
        ed_q <= ed_mem[ed_ra];
    end

    always_ff @(posedge clk) begin
        if (sn_we) sn_mem[sn_wa] <= sn_wd;
        if (si_we) si_mem[si_wa] <= si_wd;
        sn_q <= sn_mem[sl_ra];
        si_q <= si_mem[sl_ra];
    end

    always_ff @(posedge clk) begin
        if (fl_we) fl_mem[fl_wa] <= fl_wd;
        fl_q <= fl_mem[nf_head];
    end

    // ---------------------------------------------------------------- 线目录查找
    logic        ln_hit, ln_free;
    logic [LINEW-1:0] ln_hit_i, ln_free_i;

    always_comb begin
        ln_hit = 1'b0;
        ln_hit_i = '0;
        ln_free = 1'b0;
        ln_free_i = '0;
        for (int i = 0; i < LINES; i++) begin
            if (ln_valid[i] && (ln_key[i] == key_r)) begin
                ln_hit   = 1'b1;
                ln_hit_i = LINEW'(i);
            end
            if (!ln_valid[i] && !ln_free) begin
                ln_free   = 1'b1;
                ln_free_i = LINEW'(i);
            end
        end
    end

    // ---------------------------------------------------------------- PATCH_DONE 选择
    logic [15:0] pd_key_w;
    logic [2:0]  pd_cnt_w;
    logic        pd_dup_w;

    always_comb begin
        case (pd_i)
            3'd0:    pd_key_w = key0_r;
            3'd1:    pd_key_w = key1_r;
            3'd2:    pd_key_w = key2_r;
            default: pd_key_w = key3_r;
        endcase
        case (pd_i)
            3'd0:    pd_cnt_w = count0_r;
            3'd1:    pd_cnt_w = count1_r;
            3'd2:    pd_cnt_w = count2_r;
            default: pd_cnt_w = count3_r;
        endcase
        pd_dup_w = 1'b0;
        if ((pd_i > 3'd0) && (pd_key_w == key0_r)) pd_dup_w = 1'b1;
        if ((pd_i > 3'd1) && (pd_key_w == key1_r)) pd_dup_w = 1'b1;
        if ((pd_i > 3'd2) && (pd_key_w == key2_r)) pd_dup_w = 1'b1;
    end

    // ---------------------------------------------------------------- 地址
    always_comb begin
        sl_ra = '0;
        if (state == ST_WALK_RD || state == ST_WALK_GET ||
            state == ST_Q_WALK_RD || state == ST_Q_WALK_GET) begin
            sl_ra = walk_s;
        end else if (state == ST_PD_REL_RD || state == ST_PD_REL_GET ||
                     state == ST_PD_LINE_RD || state == ST_PD_LINE_GET) begin
            sl_ra = rel_s;
        end
    end

    always_comb begin
        ed_ra = '0;
        if (state == ST_PC0_RD) begin
            ed_ra = key_r[EIDW-1:0];
        end else if (state == ST_PD_CHK) begin
            ed_ra = pd_key_w;
        end else if (state == ST_Q_RD) begin
            ed_ra = key_r[EIDW-1:0];
        end
    end

    // ---------------------------------------------------------------- ed_q / si_q / sn_q 解码
    wire logic [SLOTW-1:0] ed_head_w = ed_q[SLOTW-1:0];
    wire logic [SLOTW-1:0] ed_tail_w = ed_q[EDO_TAIL +: SLOTW];
    wire logic             ed_used_w = ed_q[EDO_USED];
    wire logic [DONEW-1:0] ed_done_w = ed_q[EDO_DONE +: DONEW];
    wire logic [STAMPW-1:0] ed_stamp_w = ed_q[EDO_STAMP +: STAMPW];
    wire logic             ed_seen_w = (ed_stamp_w == stamp_r);
    wire logic [DONEW-1:0] ed_done_new_w =
        (ed_seen_w ? ed_done_w : {DONEW{1'b0}}) + {{(DONEW-1){1'b0}}, 1'b1};

    wire logic [ORIGW-1:0] si_orig_w = si_q[SIO_HI - 1:0];
    wire logic             si_hi_w   = si_q[SIO_HI];
    wire logic [NW-1:0]    si_n_w    = si_q[SIO_N +: NW];
    wire logic [NUMW-1:0]  si_num0_w = si_q[SIO_NUM0 +: NUMW];
    wire logic [EW-1:0]    si_e_w    = si_q[SIO_E +: EW];
    wire logic             si_flip_w = si_q[SIO_FLIP];

    wire logic             sn_more_w = sn_q[SLOTW];
    wire logic [SLOTW-1:0] sn_next_w = sn_q[SLOTW-1:0];

    // 槽号 × 17 = (槽号 << 4) + 槽号（15 位地址；SLOTS <= 1927 时不溢出）
    function automatic logic [AW-1:0] base_of(input logic [SLOTW-1:0] s);
        logic [AW-1:0] v;
        v = AW'(s);
        return (v << 4) + v;
    endfunction

    // ---------------------------------------------------------------- 输出记录寄存器
    logic        o_valid;
    logic        o_rec;
    logic [AW-1:0] o_a_base, o_b_base;
    logic [NW-1:0] o_a_n, o_b_n;
    logic [NUMW-1:0] o_a_num0, o_b_num0;
    logic [EW-1:0] o_a_e, o_b_e;
    logic        o_a_flip, o_b_flip, o_a_first;
    logic [ORIGW-1:0] o_a_orig, o_b_orig;
    logic [1:0]  o_ev;
    logic        o_stored;
    logic [SLOTW-1:0] o_slot;
    logic [NPW-1:0]   o_npairs;
    logic [NFW-1:0]   o_nfree;
    logic        o_err_full, o_err_lines;

    assign m_valid    = o_valid;
    assign m_rec      = o_rec;
    assign m_a_base   = o_a_base;
    assign m_b_base   = o_b_base;
    assign m_a_n      = o_a_n;
    assign m_b_n      = o_b_n;
    assign m_a_num0   = o_a_num0;
    assign m_b_num0   = o_b_num0;
    assign m_a_e      = o_a_e;
    assign m_b_e      = o_b_e;
    assign m_a_flip   = o_a_flip;
    assign m_b_flip   = o_b_flip;
    assign m_a_first  = o_a_first;
    assign m_a_orig   = o_a_orig;
    assign m_b_orig   = o_b_orig;
    assign m_ev       = o_ev;
    assign m_stored   = o_stored;
    assign m_slot     = o_slot;
    assign m_npairs   = o_npairs;
    assign m_nfree    = o_nfree;
    assign m_err_full = o_err_full;
    assign m_err_lines= o_err_lines;

    wire logic o_load = !o_valid || m_ready;

    // ---------------------------------------------------------------- 错误标志
    logic err_full, err_lines;

    // ---------------------------------------------------------------- 空闲表分配/释放
    // 分配（在 ST_PC0_GET / ST_L1_ALLOC 里用）：
    //   alloc <= nf_head; nfree <= nfree - 1; nf_head <= fl_q（表头之后的下一个）。
    // fl_q 的地址一直是 nf_head，所以 nf_head 稳定至少一拍后 fl_q 就是它的后继。
    // 释放（在 ST_PD_REL_GET / ST_PD_LINE_GET 里用，一拍一个）：
    //   表空：nf_head <= s，fl_tail <= s，nfree <= 1；
    //   否则：fl_mem[fl_tail] <= {1, s}，fl_tail <= s，nfree <= nfree + 1。

    wire logic can_alloc = (nfree != '0);

    // ---------------------------------------------------------------- 主状态机
    always_ff @(posedge clk) begin
        if (rst) begin
            state       <= ST_RESTORE;
            boot        <= 1'b1;
            clear_ack   <= 1'b0;
            fi          <= '0;
            ci          <= '0;
            stamp_r     <= '0;
            ev_r        <= EV_PIECE;
            kind_r      <= 1'b0;
            key_r       <= '0;
            orig_r      <= '0;
            hi_r        <= 1'b0;
            count_r     <= '0;
            n_r         <= '0;
            num0_r      <= '0;
            e_r         <= '0;
            flip_r      <= 1'b0;
            key0_r      <= '0;
            key1_r      <= '0;
            key2_r      <= '0;
            key3_r      <= '0;
            count0_r    <= '0;
            count1_r    <= '0;
            count2_r    <= '0;
            count3_r    <= '0;
            stored_r    <= 1'b0;
            slot_r      <= '0;
            npairs_r    <= '0;
            alloc       <= '0;
            e_head      <= '0;
            e_tail      <= '0;
            e_used      <= 1'b0;
            e_done      <= '0;
            walk_s      <= '0;
            rel_s       <= '0;
            pd_i        <= '0;
            li          <= '0;
            new_line    <= 1'b0;
            ln_sel      <= '0;
            nf_head     <= '0;
            fl_tail     <= SLOTW'(SLOTS - 1);
            nfree       <= '0;
            err_full    <= 1'b0;
            err_lines   <= 1'b0;
            o_valid     <= 1'b0;
            o_rec       <= 1'b0;
            o_a_base    <= '0;
            o_b_base    <= '0;
            o_a_n       <= '0;
            o_b_n       <= '0;
            o_a_num0    <= '0;
            o_b_num0    <= '0;
            o_a_e       <= '0;
            o_b_e       <= '0;
            o_a_flip    <= 1'b0;
            o_b_flip    <= 1'b0;
            o_a_first   <= 1'b0;
            o_a_orig    <= '0;
            o_b_orig    <= '0;
            o_ev        <= '0;
            o_stored    <= 1'b0;
            o_slot      <= '0;
            o_npairs    <= '0;
            o_nfree     <= '0;
            o_err_full  <= 1'b0;
            o_err_lines <= 1'b0;
            ed_we       <= 1'b0;
            ed_wa       <= '0;
            ed_wd       <= '0;
            sn_we       <= 1'b0;
            sn_wa       <= '0;
            sn_wd       <= '0;
            si_we       <= 1'b0;
            si_wa       <= '0;
            si_wd       <= '0;
            fl_we       <= 1'b0;
            fl_wa       <= '0;
            fl_wd       <= '0;
            for (int i = 0; i < LINES; i++) begin
                ln_key[i]   <= '0;
                ln_valid[i] <= 1'b0;
                ln_used[i]  <= 1'b0;
                ln_head[i]  <= '0;
                ln_tail[i]  <= '0;
            end
        end else begin
            // 写口默认不写
            ed_we <= 1'b0;
            sn_we <= 1'b0;
            si_we <= 1'b0;
            fl_we <= 1'b0;
            // 输出记录：握手后撤 valid；同一拍装入新记录时后面的赋值覆盖它
            if (o_valid && m_ready) o_valid <= 1'b0;

            case (state)
                // ---------------------------------------------------- 启动 / 每帧重建空闲表
                ST_RESTORE: begin
                    fl_we <= 1'b1;
                    fl_wa <= fi[SLOTW-1:0];
                    if (fi == FIW'(SLOTS - 1)) begin
                        fl_wd <= {1'b0, SLOTW'(0)};
                    end else begin
                        fl_wd <= {1'b1, SLOTW'(fi + 1)};
                    end
                    if (fi == FIW'(SLOTS - 1)) begin
                        nf_head <= '0;
                        fl_tail <= SLOTW'(SLOTS - 1);
                        nfree   <= NFW'(SLOTS);
                        fi      <= '0;
                        // 每帧都清线目录与两个错误标志（启动时复位已经清过）
                        for (int i = 0; i < LINES; i++) begin
                            ln_valid[i] <= 1'b0;
                            ln_used[i]  <= 1'b0;
                        end
                        err_full  <= 1'b0;
                        err_lines <= 1'b0;
                        if (boot) begin
                            boot      <= 1'b0;
                            clear_ack <= 1'b0;
                            ci        <= '0;
                            state     <= ST_CLEAR;
                        end else if (stamp_r == STAMPW'(STAMP_MAX)) begin
                            clear_ack <= 1'b1;
                            ci        <= '0;
                            state     <= ST_CLEAR;
                        end else begin
                            stamp_r <= stamp_r + STAMPW'(1);
                            state   <= ST_ACK;
                        end
                    end else begin
                        fi <= fi + FIW'(1);
                    end
                end

                ST_CLEAR: begin
                    ed_we <= 1'b1;
                    ed_wa <= ci[EIDW-1:0];
                    ed_wd <= '0;
                    if (ci == (EIDW+1)'(EDEPTH - 1)) begin
                        ci      <= '0;
                        stamp_r <= STAMPW'(1);
                        state   <= clear_ack ? ST_ACK : ST_IDLE;
                    end else begin
                        ci <= ci + (EIDW+1)'(1);
                    end
                end

                // ---------------------------------------------------- 等事件
                ST_IDLE: begin
                    if (s_valid && o_load) begin
                        ev_r     <= s_ev;
                        kind_r   <= s_kind;
                        key_r    <= s_key;
                        orig_r   <= s_orig;
                        hi_r     <= s_hi;
                        count_r  <= s_count;
                        n_r      <= s_n;
                        num0_r   <= s_num0;
                        e_r      <= s_e;
                        flip_r   <= s_flip;
                        key0_r   <= s_key0;
                        key1_r   <= s_key1;
                        key2_r   <= s_key2;
                        key3_r   <= s_key3;
                        count0_r <= s_count0;
                        count1_r <= s_count1;
                        count2_r <= s_count2;
                        count3_r <= s_count3;
                        state    <= ST_DISPATCH;
                    end
                end

                ST_DISPATCH: begin
                    stored_r <= 1'b0;
                    slot_r   <= '0;
                    npairs_r <= '0;
                    case (ev_r)
                        EV_FRAME: begin
                            fi    <= '0;
                            state <= ST_RESTORE;
                        end
                        EV_PATCH_DONE: begin
                            pd_i  <= '0;
                            state <= ST_PD_CHK;
                        end
                        EV_QUERY: begin
                            state <= ST_Q_RD;
                        end
                        EV_PIECE: begin
                            if (kind_r == 1'b0) begin
                                if (count_r <= 3'd1) begin
                                    state <= ST_ACK;
                                end else begin
                                    state <= ST_PC0_RD;
                                end
                            end else begin
                                state <= ST_L1_LOOK;
                            end
                        end
                        default: state <= ST_ACK;
                    endcase
                end

                // ---------------------------------------------------- PIECE：面片边界
                ST_PC0_RD: begin
                    state <= ST_PC0_GET;
                end

                ST_PC0_GET: begin
                    e_used <= ed_seen_w && ed_used_w;
                    e_head <= ed_seen_w ? ed_head_w : '0;
                    e_tail <= ed_seen_w ? ed_tail_w : '0;
                    e_done <= ed_seen_w ? ed_done_w : '0;
                    if (!can_alloc) begin
                        err_full <= 1'b1;
                        state    <= ST_ACK;
                    end else begin
                        alloc   <= nf_head;
                        nfree   <= nfree - NFW'(1);
                        nf_head <= fl_q[SLOTW-1:0];
                        si_we   <= 1'b1;
                        si_wa   <= nf_head;
                        si_wd   <= {flip_r, e_r, num0_r, n_r, hi_r, orig_r};
                        sn_we   <= 1'b1;
                        sn_wa   <= nf_head;
                        sn_wd   <= {1'b0, SLOTW'(0)};
                        if (ed_seen_w && ed_used_w) begin
                            walk_s <= ed_head_w;
                            state  <= ST_WALK_RD;
                        end else begin
                            state <= ST_APPEND;
                        end
                    end
                end

                // ---------------------------------------------------- PIECE：片内拆分线
                ST_L1_LOOK: begin
                    if (!can_alloc) begin
                        err_full <= 1'b1;
                        state    <= ST_ACK;
                    end else if (ln_hit) begin
                        ln_sel   <= ln_hit_i;
                        new_line <= 1'b0;
                        e_used   <= ln_used[ln_hit_i];
                        e_head   <= ln_head[ln_hit_i];
                        e_tail   <= ln_tail[ln_hit_i];
                        state    <= ST_L1_ALLOC;
                    end else if (ln_free) begin
                        ln_sel   <= ln_free_i;
                        new_line <= 1'b1;
                        e_used   <= 1'b0;
                        e_head   <= '0;
                        e_tail   <= '0;
                        state    <= ST_L1_ALLOC;
                    end else begin
                        err_lines <= 1'b1;
                        state     <= ST_ACK;
                    end
                end

                ST_L1_ALLOC: begin
                    alloc   <= nf_head;
                    nfree   <= nfree - NFW'(1);
                    nf_head <= fl_q[SLOTW-1:0];
                    si_we   <= 1'b1;
                    si_wa   <= nf_head;
                    si_wd   <= {flip_r, e_r, num0_r, n_r, hi_r, orig_r};
                    sn_we   <= 1'b1;
                    sn_wa   <= nf_head;
                    sn_wd   <= {1'b0, SLOTW'(0)};
                    if (new_line) begin
                        ln_key[ln_sel]   <= key_r;
                        ln_valid[ln_sel] <= 1'b1;
                        ln_used[ln_sel]  <= 1'b0;
                    end
                    if (e_used) begin
                        walk_s <= e_head;
                        state  <= ST_WALK_RD;
                    end else begin
                        state <= ST_APPEND;
                    end
                end

                // ---------------------------------------------------- 链表遍历：配对
                ST_WALK_RD: begin
                    state <= ST_WALK_GET;
                end

                ST_WALK_GET: begin
                    // 判别：面片边界看 orig 不同，拆分线看 hi 相反。
                    if ((kind_r == 1'b0) ? (si_orig_w != orig_r) : (si_hi_w != hi_r)) begin
                        if (o_load) begin
                            o_valid    <= 1'b1;
                            o_rec      <= 1'b0;
                            o_a_base   <= base_of(walk_s);
                            o_b_base   <= base_of(alloc);
                            o_a_n      <= si_n_w;
                            o_b_n      <= n_r;
                            o_a_num0   <= si_num0_w;
                            o_b_num0   <= num0_r;
                            o_a_e      <= si_e_w;
                            o_b_e      <= e_r;
                            o_a_flip   <= si_flip_w;
                            o_b_flip   <= flip_r;
                            o_a_first  <= (kind_r == 1'b0) ? 1'b1 : si_hi_w;
                            o_a_orig   <= si_orig_w;
                            o_b_orig   <= orig_r;
                            o_ev       <= '0;
                            o_stored   <= 1'b0;
                            o_slot     <= '0;
                            o_npairs   <= '0;
                            o_nfree    <= '0;
                            o_err_full <= 1'b0;
                            o_err_lines<= 1'b0;
                            npairs_r   <= npairs_r + NPW'(1);
                            if (sn_more_w) begin
                                walk_s <= sn_next_w;
                                state  <= ST_WALK_RD;
                            end else begin
                                state <= ST_APPEND;
                            end
                        end
                    end else begin
                        if (sn_more_w) begin
                            walk_s <= sn_next_w;
                            state  <= ST_WALK_RD;
                        end else begin
                            state <= ST_APPEND;
                        end
                    end
                end

                // ---------------------------------------------------- 链表尾部追加
                ST_APPEND: begin
                    if (kind_r == 1'b0) begin
                        if (e_used) begin
                            sn_we <= 1'b1;
                            sn_wa <= e_tail;
                            sn_wd <= {1'b1, alloc};
                        end
                        ed_we <= 1'b1;
                        ed_wa <= key_r[EIDW-1:0];
                        ed_wd <= {stamp_r, e_done, 1'b1,
                                  alloc, (e_used ? e_head : alloc)};
                    end else begin
                        if (e_used) begin
                            sn_we <= 1'b1;
                            sn_wa <= e_tail;
                            sn_wd <= {1'b1, alloc};
                        end
                        ln_valid[ln_sel] <= 1'b1;
                        ln_used[ln_sel]  <= 1'b1;
                        ln_head[ln_sel]  <= e_used ? e_head : alloc;
                        ln_tail[ln_sel]  <= alloc;
                    end
                    stored_r <= 1'b1;
                    slot_r   <= alloc;
                    state    <= ST_ACK;
                end

                // ---------------------------------------------------- PATCH_DONE：4 条边
                ST_PD_CHK: begin
                    if (pd_i == 3'd4) begin
                        li    <= '0;
                        state <= ST_PD_LINE_CHK;
                    end else if (pd_dup_w || (pd_cnt_w <= 3'd1)) begin
                        pd_i <= pd_i + 3'd1;
                    end else begin
                        state <= ST_PD_GET;
                    end
                end

                ST_PD_GET: begin
                    if (ed_done_new_w >= DONEW'(pd_cnt_w)) begin
                        // 计满：清边状态，然后（若有链）按链表顺序释放槽
                        ed_we <= 1'b1;
                        ed_wa <= pd_key_w[EIDW-1:0];
                        ed_wd <= '0;
                        if (ed_seen_w && ed_used_w) begin
                            rel_s    <= ed_head_w;
                            state    <= ST_PD_REL_RD;
                        end else begin
                            pd_i  <= pd_i + 3'd1;
                            state <= ST_PD_CHK;
                        end
                    end else begin
                        ed_we <= 1'b1;
                        ed_wa <= pd_key_w[EIDW-1:0];
                        ed_wd <= {stamp_r, ed_done_new_w,
                                  (ed_seen_w && ed_used_w),
                                  (ed_seen_w ? ed_tail_w : '0),
                                  (ed_seen_w ? ed_head_w : '0)};
                        pd_i  <= pd_i + 3'd1;
                        state <= ST_PD_CHK;
                    end
                end

                ST_PD_REL_RD: begin
                    state <= ST_PD_REL_GET;
                end

                ST_PD_REL_GET: begin
                    // 把 rel_s 追加到空闲表尾
                    if (nfree == '0) begin
                        nf_head <= rel_s;
                        fl_tail <= rel_s;
                        nfree   <= NFW'(1);
                    end else begin
                        fl_we <= 1'b1;
                        fl_wa <= fl_tail;
                        fl_wd <= {1'b1, rel_s};
                        fl_tail <= rel_s;
                        nfree   <= nfree + NFW'(1);
                    end
                    if (sn_more_w) begin
                        rel_s <= sn_next_w;
                        state <= ST_PD_REL_RD;
                    end else begin
                        pd_i  <= pd_i + 3'd1;
                        state <= ST_PD_CHK;
                    end
                end

                // ---------------------------------------------------- PATCH_DONE：释放线
                ST_PD_LINE_CHK: begin
                    if (li == LIW'(LINES)) begin
                        for (int i = 0; i < LINES; i++) begin
                            ln_valid[i] <= 1'b0;
                            ln_used[i]  <= 1'b0;
                        end
                        state <= ST_ACK;
                    end else if (!ln_valid[li] || !ln_used[li]) begin
                        li <= li + LIW'(1);
                    end else begin
                        rel_s <= ln_head[li];
                        state <= ST_PD_LINE_RD;
                    end
                end

                ST_PD_LINE_RD: begin
                    state <= ST_PD_LINE_GET;
                end

                ST_PD_LINE_GET: begin
                    if (nfree == '0) begin
                        nf_head <= rel_s;
                        fl_tail <= rel_s;
                        nfree   <= NFW'(1);
                    end else begin
                        fl_we <= 1'b1;
                        fl_wa <= fl_tail;
                        fl_wd <= {1'b1, rel_s};
                        fl_tail <= rel_s;
                        nfree   <= nfree + NFW'(1);
                    end
                    if (sn_more_w) begin
                        rel_s <= sn_next_w;
                        state <= ST_PD_LINE_RD;
                    end else begin
                        li    <= li + LIW'(1);
                        state <= ST_PD_LINE_CHK;
                    end
                end

                // ---------------------------------------------------- QUERY：只读，不登记
                ST_Q_RD: begin
                    state <= ST_Q_GET;
                end

                ST_Q_GET: begin
                    if (ed_seen_w && ed_used_w) begin
                        walk_s <= ed_head_w;
                        state  <= ST_Q_WALK_RD;
                    end else begin
                        state <= ST_ACK;       // 边不在本帧或链表为空：只应答
                    end
                end

                ST_Q_WALK_RD: begin
                    state <= ST_Q_WALK_GET;
                end

                ST_Q_WALK_GET: begin
                    if (o_load) begin
                        o_valid     <= 1'b1;
                        o_rec       <= 1'b0;      // 查询记录：只有 a 侧
                        o_a_base    <= base_of(walk_s);
                        o_b_base    <= '0;
                        o_a_n       <= si_n_w;
                        o_b_n       <= '0;
                        o_a_num0    <= si_num0_w;
                        o_b_num0    <= '0;
                        o_a_e       <= si_e_w;
                        o_b_e       <= '0;
                        o_a_flip    <= si_flip_w;
                        o_b_flip    <= 1'b0;
                        o_a_first   <= 1'b0;
                        o_a_orig    <= si_orig_w;
                        o_b_orig    <= '0;
                        o_ev        <= '0;
                        o_stored    <= 1'b0;
                        o_slot      <= '0;
                        o_npairs    <= '0;
                        o_nfree     <= '0;
                        o_err_full  <= 1'b0;
                        o_err_lines <= 1'b0;
                        npairs_r    <= npairs_r + NPW'(1);
                        if (sn_more_w) begin
                            walk_s <= sn_next_w;
                            state  <= ST_Q_WALK_RD;
                        end else begin
                            state  <= ST_ACK;
                        end
                    end
                end

                // ---------------------------------------------------- 应答
                ST_ACK: begin
                    if (o_load) begin
                        o_valid     <= 1'b1;
                        o_rec       <= 1'b1;
                        o_a_base    <= '0;
                        o_b_base    <= '0;
                        o_a_n       <= '0;
                        o_b_n       <= '0;
                        o_a_num0    <= '0;
                        o_b_num0    <= '0;
                        o_a_e       <= '0;
                        o_b_e       <= '0;
                        o_a_flip    <= 1'b0;
                        o_b_flip    <= 1'b0;
                        o_a_first   <= 1'b0;
                        o_a_orig    <= '0;
                        o_b_orig    <= '0;
                        o_ev        <= ev_r;
                        o_stored    <= stored_r;
                        o_slot      <= slot_r;
                        o_npairs    <= npairs_r;
                        o_nfree     <= nfree;
                        o_err_full  <= err_full;
                        o_err_lines <= err_lines;
                        state       <= ST_IDLE;
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

    assign s_ready = (state == ST_IDLE) && o_load;
    assign busy    = (state != ST_IDLE);

endmodule
`default_nettype wire
