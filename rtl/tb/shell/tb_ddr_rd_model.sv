`default_nettype none
// 单字读 DDR 存储模型（测试平台用，不可综合）：给 `sru_rd_adapt` 与
// `sru_patch_feed` 的仿真共用。
//
// 行为：
//   - 复位后从 `+mem=<路径>` 逐条读入 512 位字（一条一拍，按 vec 记录的大端字节序，
//     与 `tools/rtl/vec.py` 写出的 512 位字段一致），文件里的第 i 条对应
//     字地址 `BASE + i`。映像装完 `img_done = 1`。
//   - 命令口一条命令一个字；`c_ready` 按 `+bp` 随机（0 = 一直 ready），队列满也挡住。
//     存储模型按读流水线建模：队列空时收到第一条命令才开始一个 5–40 拍的随机延迟，
//     之后只要队列不空就每拍回一个字（`--bp 0` 时 4567 个字约 4600 拍）；队列被
//     读空后下一条命令重新等一次延迟。
//   - 数据按命令顺序回来，`r_valid` 不组合依赖 `r_ready`；`r_ready` 为低时数据保持。
//     命令队列深 64，`sru_rd_adapt` 的在途上限 32，所以 `--bp 0` 时数据可以每拍一个。
//   - 地址超出映像或 `BASE .. BASE+MEM_WORDS` 时 $fatal。
//
// 随机数用按 `+seed` 播种的 xorshift，可复现。
module tb_ddr_rd_model #(
    parameter int MEM_WORDS = 1 << 14,
    parameter logic [24:0] BASE = 25'd0,
    parameter int QDEPTH = 64
) (
    input  wire logic         clk,
    input  wire logic         rst,
    input  wire logic         c_valid,
    output logic              c_ready,
    input  wire logic [24:0]  c_addr,
    output logic              r_valid,
    input  wire logic         r_ready,
    output logic [511:0]      r_data,
    output logic              img_done,
    output logic [31:0]       n_cmds,
    output logic [31:0]       n_words
);

    logic [511:0] mem [0:MEM_WORDS-1];

    int           img_fd;
    int           img_count;
    logic         img_done_q;

    initial begin
        string path;
        path   = "";
        img_fd = 0;
        void'($value$plusargs("mem=%s", path));
        if (path == "") begin
            $display("TB_MEM_NOARG");
            $fatal(1);
        end
        img_fd = $fopen(path, "rb");
        if (img_fd == 0) begin
            $display("TB_MEM_OPEN path=%s", path);
            $fatal(1);
        end
    end

    always_ff @(posedge clk) begin
        int           nread;
        logic [511:0] rec;

        if (rst) begin
            img_count  <= 0;
            img_done_q <= 1'b0;
        end else if (!img_done_q) begin
            nread = $fread(rec, img_fd);
            if (nread == 0) begin
                $fclose(img_fd);
                img_done_q <= 1'b1;
            end else if (nread != 64) begin
                $display("TB_MEM_SHORT bytes=%0d record_bytes=64", nread);
                $fatal(1);
            end else begin
                if (img_count >= MEM_WORDS) begin
                    $display("TB_MEM_FULL count=%0d", img_count);
                    $fatal(1);
                end
                mem[img_count] <= rec;
                img_count      <= img_count + 1;
            end
        end
    end

    assign img_done = img_done_q;

    // ---- 随机反压与命令队列 ----
    logic [24:0]  q_addr  [0:QDEPTH-1];
    int           q_head, q_tail, q_count;
    logic [15:0]  lat_left;

    logic [31:0]  rng;
    int           bp;
    int           seed_arg;
    logic [31:0]  seed_val;
    logic         rnd_ready;

    function automatic logic [31:0] xs(input logic [31:0] x);
        x = x ^ (x << 13);
        x = x ^ (x >> 17);
        x = x ^ (x << 5);
        return x;
    endfunction

    initial begin
        bp       = 50;
        seed_arg = 1;
        void'($value$plusargs("bp=%d", bp));
        void'($value$plusargs("seed=%d", seed_arg));
        seed_val = 32'(seed_arg) * 32'd2654435761 + 32'd12345;
        if (seed_val == 32'd0) seed_val = 32'd1;
    end

    assign c_ready = rnd_ready && (q_count < QDEPTH);
    assign r_valid = (q_count != 0) && (lat_left == 16'd0);

    always_comb begin
        r_data = 512'd0;
        if (q_count != 0) begin
            r_data = mem[q_addr[q_head] - BASE];
        end
    end

    always_ff @(posedge clk) begin
        int push;
        int pop;

        if (rst) begin
            q_head    <= 0;
            q_tail    <= 0;
            q_count   <= 0;
            lat_left  <= 16'd0;
            rng       <= seed_val;
            rnd_ready <= 1'b1;
            n_cmds    <= 32'd0;
            n_words   <= 32'd0;
        end else begin
            rng       <= xs(rng);
            rnd_ready <= (bp == 0) ? 1'b1 : ((rng % 32'd100) >= 32'(bp));
            push = 0;
            pop  = 0;

            if (lat_left != 16'd0) begin
                lat_left <= lat_left - 16'd1;
            end

            if (c_valid && c_ready) begin
                if ((c_addr < BASE) || ((c_addr - BASE) >= 25'(img_count))) begin
                    $display("TB_MEM_RANGE addr=%0d base=%0d words=%0d",
                             c_addr, BASE, img_count);
                    $fatal(1);
                end
                q_addr[q_tail] <= c_addr;
                if (q_count == 0 && lat_left == 16'd0) begin
                    lat_left <= 16'(5 + (rng % 32'd36));
                end
                q_tail <= (q_tail == QDEPTH - 1) ? 0 : q_tail + 1;
                push   = 1;
                n_cmds <= n_cmds + 32'd1;
            end

            if (r_valid && r_ready) begin
                q_head  <= (q_head == QDEPTH - 1) ? 0 : q_head + 1;
                pop      = 1;
                n_words <= n_words + 32'd1;
            end

            q_count <= q_count + push - pop;
        end
    end

endmodule
`default_nettype wire
