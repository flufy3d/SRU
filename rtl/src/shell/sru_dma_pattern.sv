`default_nettype none
// --------------------------------------------------------------------------
// sru_dma_pattern — 图案校验器与图案发生器（SRU 外壳用）
//
// 来源：硬件实验室仓库 MS-FPGA1768-Hardware-Lab，
//       projects/07_dma/dma_beats.sv（dma_checker）与
//       projects/07_dma/dma_port.sv（图案发生部分），复制日期 2026-11-24，
//       对方仓库提交 3c131eb。
//       这两个文件所属的 07_dma 设计 2026-11-20 在板卡上实测通过
//       （双向各约 7.1 GB/s，数据全对）。
// 本文件相对原文的改动：
//   1. dma_checker → sru_dma_checker；import dma_pkg::* → import sru_dma_pkg::*；
//      校验逻辑、三级流水、错误计数与捕获规则一个没改。
//   2. 图案发生部分原来内嵌在 dma_port.sv 里（gen_d / sel_d / val_d 延迟链，
//      与 4 MB RAM 的读延迟对齐，再由 sel_d[RAM_LAT] 在 RAM 数据与图案之间选）。
//      SRU 外壳没有片上 RAM，所以把「按地址产生图案」单独包成 sru_dma_pattern：
//      去掉 RAM 延迟对齐和 RAM / 图案二选一，改成 start / burstcount 驱动、
//      每拍输出一个 256 位拍的突发源。图案函数仍是 sru_dma_pkg::pat_beat。
//   3. 加这段来源说明（原文英文注释原样保留）。
// --------------------------------------------------------------------------
// dma_beats — Avalon-MM burst front ends of 07_dma
//
// dma_wr_beats  turns the hard IP's read-DMA master (dma_rd_master: it WRITES
//               host data into the FPGA) into one registered beat per write
//               cycle: {address, data, byteenable}. Never asserts waitrequest.
//
// dma_rd_beats  turns the write-DMA master (dma_wr_master: it READS FPGA data
//               to send to the host) into a stream of beat addresses, one per
//               cycle, from a 4-deep burst command FIFO. The user returns the
//               data a fixed number of cycles later with readdatavalid.
//
// Avalon bursts: the address is given with the first beat only; following
// beats are at +32 bytes. burstcount is 1..16 (5 bits) on this hard IP.
// --------------------------------------------------------------------------

// --------------------------------------------------------------------------
// sru_dma_pattern — 图案窗口的读突发源
//
// start 为单拍脉冲：锁存 start_addr / burstcount，下一拍开始每拍输出一个
// 256 位拍（out_valid），地址每拍 +32 字节，最后一拍 out_last 与 out_valid
// 同拍。没有反压（外壳里按突发串行使用，硬核的 readdatavalid 不反压）。
// 图案只由地址和 seed 决定，与到达顺序无关（见 sru_dma_pkg 的文件头）。
// --------------------------------------------------------------------------
module sru_dma_pattern (
    input  wire logic         clk,
    input  wire logic         rst,
    input  wire logic [31:0]  seed,
    input  wire logic         start,
    input  wire logic [63:0]  start_addr,
    input  wire logic [4:0]   burstcount,
    output logic              out_valid,
    output logic [255:0]      out_data,
    output logic              out_last
);
    import sru_dma_pkg::*;

    logic        active;
    logic [63:0] addr;
    logic [4:0]  rem;

    always_ff @(posedge clk) begin
        if (rst) begin
            active    <= 1'b0;
            addr      <= 64'd0;
            rem       <= 5'd0;
            out_valid <= 1'b0;
            out_data  <= 256'd0;
            out_last  <= 1'b0;
        end else begin
            out_valid <= 1'b0;
            out_last  <= 1'b0;
            if (start) begin
                out_data  <= pat_beat(start_addr, seed);
                out_valid <= 1'b1;
                out_last  <= (burstcount <= 5'd1);
                addr      <= start_addr + 64'd32;
                rem       <= (burstcount <= 5'd1) ? 5'd0 : burstcount - 5'd1;
                active    <= (burstcount > 5'd1);
            end else if (active) begin
                out_data  <= pat_beat(addr, seed);
                out_valid <= 1'b1;
                out_last  <= (rem == 5'd1);
                addr      <= addr + 64'd32;
                rem       <= rem - 5'd1;
                active    <= (rem > 5'd1);
            end
        end
    end
endmodule

// --------------------------------------------------------------------------
// dma_checker — compares written beats with the address pattern (dma_pkg)
//
// Three pipeline stages. Counts mismatching dwords (only bytes with their
// byteenable set are compared; saturates at 2^32-1) and keeps the byte
// address, expected and received value of the first bad dword since clear.
// --------------------------------------------------------------------------
module sru_dma_checker (
    input  wire          clk,
    input  wire          rst,
    input  wire          clear,
    input  wire  [31:0]  seed,
    input  wire          beat_valid,
    input  wire  [63:0]  beat_addr,
    input  wire  [255:0] beat_data,
    input  wire  [31:0]  beat_be,
    output logic [31:0]  err_count,
    output logic [63:0]  err_addr,
    output logic [31:0]  err_exp,
    output logic [31:0]  err_got,
    output logic [63:0]  beats
);
    import sru_dma_pkg::*;

    logic         v1, v2;
    logic [63:0]  a1, a2;
    logic [255:0] d1, d2, e1, e2;
    logic [31:0]  be1;
    logic [7:0]   bad2;
    logic         captured;

    function automatic logic [31:0] mask32(input logic [3:0] be);
        return {{8{be[3]}}, {8{be[2]}}, {8{be[1]}}, {8{be[0]}}};
    endfunction

    function automatic logic [3:0] popcount8(input logic [7:0] x);
        logic [3:0] n;
        n = '0;
        for (int i = 0; i < 8; i++)
            n = n + {3'd0, x[i]};
        return n;
    endfunction

    always_ff @(posedge clk) begin
        // stage 1: expected data
        v1  <= beat_valid;
        a1  <= beat_addr;
        d1  <= beat_data;
        be1 <= beat_be;
        e1  <= pat_beat(beat_addr, seed);

        // stage 2: per-dword compare
        v2 <= v1;
        a2 <= a1;
        d2 <= d1;
        e2 <= e1;
        for (int k = 0; k < 8; k++)
            bad2[k] <= |((e1[32*k +: 32] ^ d1[32*k +: 32]) & mask32(be1[4*k +: 4]));

        // stage 3: count and capture
        if (v2) begin
            beats <= beats + 64'd1;
            if (bad2 != 8'd0) begin
                if (err_count <= 32'hFFFF_FFF0)
                    err_count <= err_count + {28'd0, popcount8(bad2)};
                else
                    err_count <= 32'hFFFF_FFFF;
                if (!captured) begin
                    captured <= 1'b1;
                    for (int k = 7; k >= 0; k--) begin
                        if (bad2[k]) begin
                            err_addr <= a2 + 64'(4 * k);
                            err_exp  <= e2[32*k +: 32];
                            err_got  <= d2[32*k +: 32];
                        end
                    end
                end
            end
        end

        if (rst || clear) begin
            v1        <= 1'b0;
            v2        <= 1'b0;
            err_count <= '0;
            err_addr  <= '0;
            err_exp   <= '0;
            err_got   <= '0;
            beats     <= '0;
            captured  <= 1'b0;
        end
    end
endmodule

`default_nettype wire
