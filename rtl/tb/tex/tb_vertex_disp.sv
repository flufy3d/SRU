`default_nettype none
// 顶点位移级 sru_vertex_disp 的测试平台。
//
// 输入：
//   cfg：一条记录（disp_en、tex_base、dir_words、bnd_base）；
//   img：DDR 映像的 512 位字，按字地址顺序（文件里第 i 条就是 base + i 的字）；
//   in ：顶点流。start = 1 的记录是 frame_start（单拍，其余字段忽略），否则是一个
//        顶点（pid、x/y/d、nx/ny/nz、u/v、user）。
// 期望输出：
//   out ：位移后的顶点（x/y/d、user），按输入顺序；
//   stat：结束时的一拍统计（loads = st_loads、cmds = DDR 读命令数、err = err_range）。
//
// 测试平台里带一个 DDR 读口模型（与 tb_tex_loader 相同）：
//   - 一块 512 位宽的存储器，复位后从 img 流逐条读入（一条一拍，无反压）；
//   - 命令队列深度 4；命令在队列里等 2–20 拍（随机）后开始回数据；队列计数按
//     「同一拍收命令与结束突发各算一次」（装载单元命令连发时会碰到，与 tb_gbuf_pipe_ddr 相同）；
//   - 数据拍之间按 +bp 随机插 1–3 个空拍；rd_dat_ready 为低时停住；
//   - 每个突发的最后一个字带 rd_dat_last；地址越界或 cmd_len[6] = 1 时 $fatal；
//   - +ddr0=1 把命令延迟和数据空拍都设成 0（测每片固定开销用）；
//   - +trace=1 每次 st_loads 增加时打印 TB_LOAD cycle=... n=...。
//
// 结束时打印
//   TB_STAT verts=<n> loads=<st_loads> cmds=<n> words=<n> cycles=<n> stall_cycles=<n>
// stall_cycles 是门关着（busy 为高）且输入 s_valid 为 1 的拍数。
// 记录格式见 tools/rtl/vec.py，*_vec.svh 由仿真入口按字段表生成。
`include "cfg_vec.svh"
`include "img_vec.svh"
`include "in_vec.svh"
`include "out_vec.svh"
`include "stat_vec.svh"

module tb_vertex_disp ();

    localparam int MEM_WORDS = 1 << 20;     // 512 位字，64 MiB
    localparam int QDEPTH    = 4;           // DDR 命令队列深度

    // ---------------------------------------------------------------- 时钟 / 复位

    logic            clk;
    logic            rst;
    longint unsigned cycle;

    tb_clkrst u_clkrst (
        .clk   (clk),
        .rst   (rst),
        .cycle (cycle)
    );

    // ---------------------------------------------------------------- cfg

    logic [24:0] cfg_tex_base;
    logic [24:0] cfg_dir_words;
    logic [24:0] cfg_bnd_base;
    logic        cfg_disp_en;
    logic        cfg_ok;

    initial begin
        int    fd;
        int    nread;
        string path;
        logic [CFG_RW-1:0] rec;

        cfg_tex_base  = '0;
        cfg_dir_words = '0;
        cfg_bnd_base  = '0;
        cfg_disp_en   = 1'b1;
        cfg_ok        = 1'b0;
        path          = "";
        void'($value$plusargs("cfg=%s", path));
        if (path == "") begin
            $display("TB_CFG_NOARG");
            $fatal(1);
        end
        fd = $fopen(path, "rb");
        if (fd == 0) begin
            $display("TB_CFG_OPEN path=%s", path);
            $fatal(1);
        end
        nread = $fread(rec, fd);
        $fclose(fd);
        if (nread != CFG_RB) begin
            $display("TB_CFG_SHORT bytes=%0d record_bytes=%0d", nread, CFG_RB);
            $fatal(1);
        end
        cfg_disp_en   = 1'(rec[CFG_DISP_EN_LSB +: CFG_DISP_EN_W]);
        cfg_tex_base  = 25'(rec[CFG_TEX_BASE_LSB +: CFG_TEX_BASE_W]);
        cfg_dir_words = 25'(rec[CFG_DIR_WORDS_LSB +: CFG_DIR_WORDS_W]);
        cfg_bnd_base  = 25'(rec[CFG_BND_BASE_LSB +: CFG_BND_BASE_W]);
        cfg_ok        = 1'b1;
    end

    // ---------------------------------------------------------------- 映像存储器

    logic [511:0] mem [0:MEM_WORDS-1];
    int           img_count;
    logic         img_done;
    int           img_fd;

    initial begin
        string path;
        path   = "";
        img_fd = 0;
        void'($value$plusargs("img=%s", path));
        if (path == "") begin
            $display("TB_IMG_NOARG");
            $fatal(1);
        end
        img_fd = $fopen(path, "rb");
        if (img_fd == 0) begin
            $display("TB_IMG_OPEN path=%s", path);
            $fatal(1);
        end
    end

    always_ff @(posedge clk) begin
        int                nread;
        logic [IMG_RW-1:0] rec;

        if (rst) begin
            img_count <= 0;
            img_done  <= 1'b0;
        end else if (!img_done) begin
            nread = $fread(rec, img_fd);
            if (nread == 0) begin
                $fclose(img_fd);
                img_done <= 1'b1;
            end else if (nread != IMG_RB) begin
                $display("TB_IMG_SHORT bytes=%0d record_bytes=%0d", nread, IMG_RB);
                $fatal(1);
            end else begin
                if (img_count >= MEM_WORDS) begin
                    $display("TB_IMG_FULL count=%0d", img_count);
                    $fatal(1);
                end
                mem[img_count] <= 512'(rec[IMG_DATA_LSB +: IMG_DATA_W]);
                img_count      <= img_count + 1;
            end
        end
    end

    // ---------------------------------------------------------------- 输入流

    logic              src_valid;
    logic              src_ready;
    logic [IN_RW-1:0]  src_data;
    logic              src_done;
    logic              go;
    longint unsigned   go_cycle;

    vec_source #(.RB(IN_RB), .ARG("in"), .SALT(0)) src (
        .clk   (clk),
        .rst   (rst),
        .valid (src_valid),
        .ready (src_ready),
        .data  (src_data),
        .done  (src_done)
    );

    always_ff @(posedge clk) begin
        if (rst) begin
            go       <= 1'b0;
            go_cycle <= '0;
        end else if (img_done && cfg_ok && !go) begin
            go       <= 1'b1;
            go_cycle <= cycle;
        end
    end

    logic        is_start;
    logic [13:0] s_pid;
    logic signed [39:0] s_x, s_y, s_d;
    logic signed [15:0] s_nx, s_ny, s_nz;
    logic [16:0] s_u, s_v;
    logic [15:0] s_user;

    assign is_start = src_data[IN_START_LSB +: IN_START_W];
    assign s_pid    = src_data[IN_PID_LSB +: IN_PID_W];
    assign s_x      = src_data[IN_X_LSB +: IN_X_W];
    assign s_y      = src_data[IN_Y_LSB +: IN_Y_W];
    assign s_d      = src_data[IN_D_LSB +: IN_D_W];
    assign s_nx     = src_data[IN_NX_LSB +: IN_NX_W];
    assign s_ny     = src_data[IN_NY_LSB +: IN_NY_W];
    assign s_nz     = src_data[IN_NZ_LSB +: IN_NZ_W];
    assign s_u      = src_data[IN_U_LSB +: IN_U_W];
    assign s_v      = src_data[IN_V_LSB +: IN_V_W];
    assign s_user   = src_data[IN_USER_LSB +: IN_USER_W];

    // ---------------------------------------------------------------- DDR 读口模型信号

    logic         rd_cmd_valid;
    logic         rd_cmd_ready;
    logic [24:0]  rd_cmd_addr;
    logic [6:0]   rd_cmd_len;
    logic         rd_dat_valid;
    logic         rd_dat_ready;
    logic [511:0] rd_dat_data;
    logic         rd_dat_last;
    logic         busy;
    logic [15:0]  st_loads;
    logic         err_range;

    logic         s_valid;
    logic         s_ready;
    logic         m_valid;
    logic         m_ready;
    logic signed [39:0] m_x, m_y, m_d;
    logic [15:0]  m_user;
    logic         frame_start;

    assign s_valid     = src_valid && !is_start && go;
    assign frame_start = src_valid && is_start && go && !busy;
    assign src_ready   = go && (is_start ? !busy : s_ready);

    // ---------------------------------------------------------------- 被测模块

    sru_vertex_disp #(.UW(16)) dut (
        .clk          (clk),
        .rst          (rst),
        .cfg_disp_en  (cfg_disp_en),
        .cfg_tex_base (cfg_tex_base),
        .cfg_dir_words(cfg_dir_words),
        .cfg_bnd_base (cfg_bnd_base),
        .frame_start  (frame_start),
        .s_valid      (s_valid),
        .s_ready      (s_ready),
        .s_pid        (s_pid),
        .s_x          (s_x),
        .s_y          (s_y),
        .s_d          (s_d),
        .s_nx         (s_nx),
        .s_ny         (s_ny),
        .s_nz         (s_nz),
        .s_u          (s_u),
        .s_v          (s_v),
        .s_user       (s_user),
        .m_valid      (m_valid),
        .m_ready      (m_ready),
        .m_x          (m_x),
        .m_y          (m_y),
        .m_d          (m_d),
        .m_user       (m_user),
        .rd_cmd_valid (rd_cmd_valid),
        .rd_cmd_ready (rd_cmd_ready),
        .rd_cmd_addr  (rd_cmd_addr),
        .rd_cmd_len   (rd_cmd_len),
        .rd_dat_valid (rd_dat_valid),
        .rd_dat_ready (rd_dat_ready),
        .rd_dat_data  (rd_dat_data),
        .rd_dat_last  (rd_dat_last),
        .busy         (busy),
        .st_loads     (st_loads),
        .err_range    (err_range)
    );

    // ---------------------------------------------------------------- 输出流

    logic              snk_valid;
    logic              snk_ready;
    logic [OUT_RW-1:0] snk_data;
    logic              snk_done;
    longint unsigned   sink_count;

    always_comb begin
        snk_data = '0;
        snk_data[OUT_X_LSB    +: OUT_X_W]    = m_x;
        snk_data[OUT_Y_LSB    +: OUT_Y_W]    = m_y;
        snk_data[OUT_D_LSB    +: OUT_D_W]    = m_d;
        snk_data[OUT_USER_LSB +: OUT_USER_W] = m_user;
    end

    assign snk_valid = m_valid;
    assign m_ready   = snk_ready;

    vec_sink #(.RB(OUT_RB), .ARG("out"), .SALT(1)) sink (
        .clk   (clk),
        .rst   (rst),
        .valid (snk_valid),
        .ready (snk_ready),
        .data  (snk_data),
        .done  (snk_done),
        .count (sink_count)
    );

    // ---------------------------------------------------------------- DDR 模型

    logic [24:0] q_addr  [0:QDEPTH-1];
    logic [6:0]  q_len   [0:QDEPTH-1];
    logic [15:0] q_delay [0:QDEPTH-1];
    int          q_head, q_tail, q_count;

    logic         burst;
    logic [24:0]  cur_addr;
    logic [6:0]   cur_len;
    logic [6:0]   beat;
    logic [15:0]  gap_left;
    logic         dat_valid_q;
    logic [511:0] dat_data_q;
    logic         dat_last_q;
    int           n_cmds;
    int           n_words;

    logic [31:0] rng;
    int          bp;
    int          seed_arg;
    int          ddr0;
    int          trace;
    logic [31:0] seed_val;

    function automatic logic [31:0] xs(input logic [31:0] x);
        x = x ^ (x << 13);
        x = x ^ (x >> 17);
        x = x ^ (x << 5);
        return x;
    endfunction

    initial begin
        bp       = 50;
        seed_arg = 1;
        ddr0     = 0;
        trace    = 0;
        void'($value$plusargs("bp=%d", bp));
        void'($value$plusargs("seed=%d", seed_arg));
        void'($value$plusargs("ddr0=%d", ddr0));
        void'($value$plusargs("trace=%d", trace));
        seed_val = 32'(seed_arg) * 32'd2654435761 + 32'd3 * 32'd40503 + 32'd12345;
        if (seed_val == 32'd0) seed_val = 32'd1;
    end

    // 命令通道：队列有空位、命令记录接收端也 ready 时才收下。
    assign rd_cmd_ready = (q_count < QDEPTH);
    assign rd_dat_valid = dat_valid_q;
    assign rd_dat_data  = dat_data_q;
    assign rd_dat_last  = dat_last_q;

    always_ff @(posedge clk) begin
        int lend;
        int aend;
        int gap_n;
        int midx;
        int q_inc;
        int q_dec;

        if (rst) begin
            q_count     <= 0;
            q_head      <= 0;
            q_tail      <= 0;
            burst       <= 1'b0;
            beat        <= '0;
            gap_left    <= '0;
            dat_valid_q <= 1'b0;
            dat_last_q  <= 1'b0;
            rng         <= seed_val;
            n_cmds      <= 0;
            n_words     <= 0;
        end else begin
            rng <= xs(rng);
            q_inc = 0;      // 同一拍里收命令与结束突发可以同时发生（命令连发时会碰到）
            q_dec = 0;

            // 1) 队列里的命令各自倒计时。
            for (int i = 0; i < QDEPTH; i++) begin
                if (q_delay[i] != 16'd0)
                    q_delay[i] <= q_delay[i] - 16'd1;
            end

            // 2) 收命令：检查地址与字数，入队。
            if (rd_cmd_valid && rd_cmd_ready) begin
                if (rd_cmd_len[6]) begin
                    $display("TB_DDR_BADLEN addr=%0d len=%0d", rd_cmd_addr, rd_cmd_len);
                    $fatal(1);
                end
                lend = int'(rd_cmd_addr) + int'(rd_cmd_len) + 1;
                aend = int'(cfg_tex_base) + img_count;
                if ((int'(rd_cmd_addr) < int'(cfg_tex_base)) || (lend > aend)
                    || (lend > int'(cfg_tex_base) + MEM_WORDS)) begin
                    $display("TB_DDR_RANGE addr=%0d len=%0d base=%0d words=%0d",
                             rd_cmd_addr, rd_cmd_len, cfg_tex_base, img_count);
                    $fatal(1);
                end
                q_addr[q_tail]  <= rd_cmd_addr;
                q_len[q_tail]   <= rd_cmd_len;
                q_delay[q_tail] <= (ddr0 != 0) ? 16'd0 : 16'(2 + (rng % 32'd19));
                q_tail          <= (q_tail == QDEPTH - 1) ? 0 : q_tail + 1;
                q_inc           = 1;
                n_cmds          <= n_cmds + 1;
            end

            // 3) 队头延迟到点、没有正在回的突发时开始回数据。
            if (!burst && (q_count != 0) && (q_delay[q_head] == 16'd0)) begin
                burst    <= 1'b1;
                cur_addr <= q_addr[q_head];
                cur_len  <= q_len[q_head];
                beat     <= '0;
                gap_left <= '0;
            end

            // 4) 数据拍。
            if (burst && !dat_valid_q) begin
                if (gap_left != 16'd0) begin
                    gap_left <= gap_left - 16'd1;
                end else begin
                    midx = int'(cur_addr) - int'(cfg_tex_base) + int'(beat);
                    dat_data_q  <= mem[midx];
                    dat_last_q  <= (beat == cur_len);
                    dat_valid_q <= 1'b1;
                end
            end else if (dat_valid_q && rd_dat_ready) begin
                n_words <= n_words + 1;
                if (beat == cur_len) begin
                    dat_valid_q <= 1'b0;
                    dat_last_q  <= 1'b0;
                    burst       <= 1'b0;
                    q_head      <= (q_head == QDEPTH - 1) ? 0 : q_head + 1;
                    q_dec       = 1;
                end else begin
                    beat        <= beat + 7'd1;
                    dat_valid_q <= 1'b0;
                    gap_n       = ((ddr0 == 0) && (bp > 0)
                                   && (int'(rng % 32'd100) < bp))
                                  ? (1 + int'((rng >> 8) % 32'd3)) : 0;
                    gap_left    <= 16'(gap_n);
                end
            end
            q_count <= q_count + q_inc - q_dec;
        end
    end

    // ---------------------------------------------------------------- 统计与收尾

    longint unsigned n_verts;
    longint unsigned stall_cycles;
    logic [15:0]     st_loads_d;

    always_ff @(posedge clk) begin
        if (rst) begin
            n_verts      <= 0;
            stall_cycles <= 0;
            st_loads_d   <= 16'd0;
        end else begin
            if (s_valid && s_ready) n_verts <= n_verts + 1;
            if (go && s_valid && busy) stall_cycles <= stall_cycles + 1;
            st_loads_d <= st_loads;
            if ((trace != 0) && (st_loads > st_loads_d))
                $display("TB_LOAD cycle=%0d n=%0d", cycle, st_loads);
        end
    end

    // ---- stat 流：结束时交一拍（loads / cmds / err），由比较器检查 ----
    logic             stat_valid;
    logic             stat_ready;
    logic [STAT_RW-1:0] stat_data;
    logic             stat_done;
    longint unsigned  stat_count;

    always_comb begin
        stat_data = '0;
        stat_data[STAT_LOADS_LSB +: STAT_LOADS_W] = st_loads;
        stat_data[STAT_CMDS_LSB  +: STAT_CMDS_W]  = 32'(n_cmds);
        stat_data[STAT_ERR_LSB   +: STAT_ERR_W]   = err_range;
    end

    vec_sink #(.RB(STAT_RB), .ARG("stat"), .SALT(5)) stat_sink (
        .clk   (clk),
        .rst   (rst),
        .valid (stat_valid),
        .ready (stat_ready),
        .data  (stat_data),
        .done  (stat_done),
        .count (stat_count)
    );

    initial begin
        stat_valid = 1'b0;
        wait (rst == 1'b0);
        repeat (2) @(posedge clk);
        do @(posedge clk);
        while (!(src_done && img_done && snk_done && !busy && !m_valid
                 && !burst && !dat_valid_q && (q_count == 0)));
        repeat (4) @(posedge clk);
        // 一拍 stat 记录。
        @(negedge clk);
        stat_valid = 1'b1;
        while (!stat_ready) @(negedge clk);
        @(posedge clk);
        stat_valid = 1'b0;
        repeat (4) @(posedge clk);
        sink.close();
        stat_sink.close();
        $display("TB_STAT verts=%0d loads=%0d cmds=%0d words=%0d cycles=%0d stall_cycles=%0d",
                 n_verts, st_loads, n_cmds, n_words, cycle, stall_cycles);
        $display("TB_DONE verts=%0d loads=%0d cmds=%0d words=%0d cycles=%0d stall_cycles=%0d",
                 n_verts, st_loads, n_cmds, n_words, cycle, stall_cycles);
        $finish;
    end

endmodule
`default_nettype wire
