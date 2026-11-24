/*
 * 来源：仓库 MS-FPGA1768-Hardware-Lab，原路径 host/fpga1768.c，对方提交 3c131eb，复制日期 2026-11-24。
 *
 * 相对原文的改动：
   - 程序名与帮助文字由 fpga1768 改为 sru_host。
   - 命令表去掉 persona、ddr、flash-dump、i2c、retimer（对应模块没有复制），
     新增 sru（见 cap_sru.c）。
   - probe / info 的 PERSONA 检查改为 SRU 外壳的 CORE_STATUS（0x304）；
     probe 的 DDR 检查改用 SRU 的 DDR_STATUS（0x300）。
   - check_profile 按 SRU 外壳的键名检查（sru.*、coretest.*），不再要求实验室
     05 的 ddr.* / flash.* / i2c.* 键。
 */
/*
 * fpga1768.c — host tool for the SRU shell (copied from the lab tool)
 *
 * Core: finds the lab device (1172:E003), maps BAR0, reads SHELL_ID at
 * BAR0 + 0x00 and selects the matching profile (board/host/profiles/<name>.ini),
 * whose CAPS bits decide which capability modules may run. Runs on Linux
 * (sysfs mmap, bar_linux.c) and Windows (KMDF test driver, bar_windows.c);
 * bar_mock.c replaces the backend for offline tests.
 *
 *   sru_host [--bdf BDF] [--profile NAME] <command> [args]
 *
 *   list                 list the profiles found (no device needed)
 *   probe                check SHELL_ID, CAPS and the profile's offsets (read only)
 *   info                 device, link, BAR0 and all registers
 *   read OFF             read 32 bits at BAR0 + OFF (hex)
 *   write OFF VAL        write 32 bits at BAR0 + OFF (hex)
 *   temp [SEC [COUNT]]   print the die temperature; every SEC seconds
 *   load-pr FILE         load a persona .rbf over PCIe, check that link and
 *                        BAR0 did not change, then check the core status
 *   sru ...              SRU shell commands ('sru help')
 *   dma ...              DMA throughput test ('dma help')
 *   selftest             offline checks (no device needed)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "bar_access.h"
#include "sha256.h"
#include "tool.h"

/* ----------------------------------------------------- profile checks */

static const char *keys_core[] = { "regs.shell_id", "regs.caps", "regs.caps2", "regs.id",
                                   "regs.counter", "regs.temp", NULL };
static const char *keys_pr[] = { "regs.pr_data", "regs.pr_csr", "regs.pr_version", "regs.pr_id",
                                 "pr.version", "sru.core_status", NULL };
static const char *keys_sru[] = { "sru.shell_id_value", "sru.caps_value", "sru.version_value",
                                  "sru.core_window", "sru.ddr_status", "sru.core_status",
                                  "sru.core_ctrl", "sru.dma_wr_words", "sru.dma_rd_words",
                                  "sru.dma_err", "sru.ddr_word_bytes", "sru.ddr_chan_bytes", NULL };
static const char *keys_coretest[] = { "coretest.id_value", "coretest.id", "coretest.ctrl",
                                       "coretest.test", "coretest.status", "coretest.addr",
                                       "coretest.count", "coretest.seed", "coretest.gap",
                                       "coretest.err_words", "coretest.err_addr", "coretest.err_info",
                                       "coretest.wr_cycles", "coretest.rd_cycles",
                                       "coretest.wr_words", "coretest.rd_words", "coretest.lat_min",
                                       "coretest.lat_max", "coretest.lat_sum_lo", "coretest.lat_sum_hi",
                                       "coretest.clk_hz", "coretest.err_exp", "coretest.err_got",
                                       "coretest.lat_hist", "coretest.frame_words",
                                       "coretest.frame_bytes", "coretest.frame_width",
                                       "coretest.frame_height", NULL };
static const char *keys_dma[] = { "regs.port_index", "regs.dma_version", "regs.dma_clk_hz",
                                  "regs.dma_ram_bytes", "regs.dma_chunk_shift", "regs.dma_chunk_count",
                                  "regs.dma_time_lo", "regs.dma_ctrl", "regs.dma_status",
                                  "regs.dma_seed", "regs.dma_h2d", "regs.dma_d2h", "regs.dma_chk",
                                  "regs.dma_chunk_table", "dma.version", "dma.pat_base_hi",
                                  "dma.fpga_lo", "dma.fpga_hi", "dma.length", "dma.chunk0",
                                  "dma.desc_shift", "dma.loops", "dma.max_out", "dma.seq",
                                  "dma.stat_lo", "dma.stat_hi", "dma.issued", "dma.done", "dma.err",
                                  "dma.state", "dma.t_first", "dma.t_last", "dma.d_first",
                                  "dma.d_last", "dma.beats", "dma.cycles", "dma.chk_err",
                                  "dma.chk_addr", "dma.chk_exp", "dma.chk_got", "dma.chk_beats",
                                  NULL };

static int check_keys(const profile_t *p, const char *what, const char **keys)
{
    int bad = 0;
    for (int i = 0; keys[i]; i++) {
        uint32_t v;
        if (profile_u32(p, keys[i], &v) != 0) {
            printf("  %-8s missing key %s\n", what, keys[i]);
            bad++;
        }
    }
    return bad;
}

/* Keys required by the contract and by every capability in caps. */
static int check_profile(const profile_t *p, uint32_t caps)
{
    int bad = check_keys(p, "core", keys_core);
    uint32_t v;
    if (profile_u32(p, "regs.shell_id", &v) == 0 && v != CONTRACT_SHELL_ID) {
        printf("  core     regs.shell_id must be 0x%02X (minimal contract)\n", CONTRACT_SHELL_ID);
        bad++;
    }
    if (profile_u32(p, "regs.caps", &v) == 0 && v != CONTRACT_CAPS) {
        printf("  core     regs.caps must be 0x%02X (minimal contract)\n", CONTRACT_CAPS);
        bad++;
    }
    if (profile_u32(p, "regs.caps2", &v) == 0 && v != CONTRACT_CAPS2) {
        printf("  core     regs.caps2 must be 0x%02X (minimal contract)\n", CONTRACT_CAPS2);
        bad++;
    }
    if (caps & CAP_PR) {
        bad += check_keys(p, "PR", keys_pr);
        bad += check_keys(p, "CORE", keys_coretest);
    }
    if (caps & CAP_DMA)
        bad += check_keys(p, "DMA", keys_dma);
    if (profile_u32(p, "profile.shell_id", &v) == 0 && v == SRU_SHELL_ID)
        bad += check_keys(p, "SRU", keys_sru);
    return bad;
}

/* ---------------------------------------------------------------- list */

static int cmd_list(void)
{
    char dirs[8][PROFILE_PATH_LEN];
    int nd = profile_dirs(dirs, 8);
    printf("Profile search path (FPGA1768_PROFILES, <exe>/profiles, <exe>/../profiles, ./profiles, "
           "./host/profiles):\n");
    for (int i = 0; i < nd; i++) {
        struct stat st;
        int ok = stat(dirs[i], &st) == 0 && S_ISDIR(st.st_mode);
        printf("  %-7s %s\n", ok ? "found" : "-", dirs[i]);
    }
    profile_t *all;
    int n = profile_load_all(&all);
    printf("\n%-18s %-10s %-10s %-16s %s\n", "PROFILE", "SHELL_ID", "CAPS", "", "FILE");
    for (int i = 0; i < n; i++) {
        char t[64];
        printf("%-18s 0x%08X 0x%08X %-16s %s\n", all[i].name, (unsigned)all[i].shell_id,
               (unsigned)all[i].caps, caps_text(all[i].caps, t, sizeof(t)), all[i].path);
        const char *d = profile_str(&all[i], "profile.description");
        if (d && *d)
            printf("%-18s %s\n", "", d);
    }
    if (n == 0)
        printf("(no profiles found; set FPGA1768_PROFILES to the board/host/profiles directory)\n");
    printf("\n%-18s %-10s %-10s %s\n", "legacy", "-", "-",
           "built in: projects 03/04, no SHELL_ID/CAPS registers");
    free(all);
    return n > 0 ? 0 : 1;
}

/* --------------------------------------------------------------- probe */

static int ddr_cal_ok(uint32_t st, int chan)
{
    unsigned sh = chan ? 8 : 0;
    return ((st >> sh) & 1u) && !(((st >> sh) >> 1) & 1u);
}

static int cmd_probe(void)
{
    bar_info_t i;
    if (bar_get_info(g_bar, &i) != 0)
        return 5;
    print_link(&i);

    uint32_t id = rd(CONTRACT_SHELL_ID);
    printf("SHELL_ID: 0x%08X (BAR0 + 0x%02X)\n", (unsigned)id, CONTRACT_SHELL_ID);
    if (g_legacy) {
        printf("Profile:  none matches; built-in legacy profile (projects 03/04)\n");
        printf("ID:       0x%08X%s\n", (unsigned)rd(reg("regs.id")),
               rd(reg("regs.id")) == ID_VALUE ? "" : "  (unexpected)");
        printf("Probe:    no profile for this design (see 'sru_host list').\n");
        return 3;
    }
    printf("Profile:  %s (%s)\n", g_prof->name, g_prof->path);
    const char *proj = profile_str(g_prof, "profile.project");
    if (proj)
        printf("Project:  %s\n", proj);

    int bad = 0;
    char t1[64], t2[64];
    uint32_t hw = rd(CONTRACT_CAPS), hw2 = rd(CONTRACT_CAPS2);
    if (g_prof->shell_id != id) {
        printf("  FAIL     profile expects SHELL_ID 0x%08X\n", (unsigned)g_prof->shell_id);
        bad++;
    }
    printf("CAPS:     0x%08X (%s), profile 0x%08X (%s)", (unsigned)hw, caps_text(hw, t1, sizeof(t1)),
           (unsigned)g_prof->caps, caps_text(g_prof->caps, t2, sizeof(t2)));
    if (hw == g_prof->caps) {
        printf("  ok\n");
    } else if (hw == 0) {
        printf("  NOTE: reads 0, bitstream predates the CAPS register; using the profile\n");
    } else {
        printf("  MISMATCH\n");
        bad++;
    }
    printf("CAPS2:    0x%08X, profile 0x%08X  %s\n", (unsigned)hw2, (unsigned)g_prof->caps2,
           hw2 == g_prof->caps2 ? "ok" : "MISMATCH");
    if (hw2 != g_prof->caps2)
        bad++;

    printf("Profile keys:\n");
    int kb = check_profile(g_prof, g_caps | g_prof->caps);
    printf("  %s\n", kb ? "incomplete" : "complete for the core and every capability in CAPS");
    bad += kb;
    if (kb)
        goto done;

    printf("Registers (read only):\n");
    uint32_t v = rd(reg("regs.id"));
    printf("  ID        0x%04X = 0x%08X  %s\n", (unsigned)reg("regs.id"), (unsigned)v,
           v == ID_VALUE ? "ok" : "FAIL");
    bad += v != ID_VALUE;
    uint32_t c1 = rd(reg("regs.counter")), c2 = rd(reg("regs.counter"));
    printf("  COUNTER   0x%04X = 0x%08X then 0x%08X  %s\n", (unsigned)reg("regs.counter"),
           (unsigned)c1, (unsigned)c2, c1 != c2 ? "ok (changing)" : "FAIL (stuck)");
    bad += c1 == c2;
    double tc = temp_now();
    int tok = tc > -40.0 && tc < 125.0;
    printf("  TEMP      0x%04X = %.1f degC  %s\n", (unsigned)reg("regs.temp"), tc,
           tok ? "ok" : "FAIL (implausible)");
    bad += !tok;
    if (g_caps & CAP_PR) {
        v = rd(reg("regs.pr_version"));
        printf("  PR        0x%04X = 0x%08X  %s\n", (unsigned)reg("regs.pr_version"), (unsigned)v,
               v == reg("pr.version") ? "ok" : "FAIL");
        bad += v != reg("pr.version");
        v = rd(reg("sru.core_status"));
        int cok = (v & 0xFFFFu) != 0 && !(v & (3u << 16)) && ((v >> 18) & 1u);
        printf("  CORE      0x%04X = 0x%08X (id 0x%04X, PR freeze %u, reset %u, PLL %u)  %s\n",
               (unsigned)reg("sru.core_status"), (unsigned)v, (unsigned)(v & 0xFFFFu),
               (unsigned)((v >> 16) & 1u), (unsigned)((v >> 17) & 1u), (unsigned)((v >> 18) & 1u),
               cok ? "ok" : "FAIL");
        bad += !cok;
    }
    if (g_caps & CAP_DDR4) {
        v = rd(reg("sru.ddr_status"));
        int aok = ddr_cal_ok(v, 0), bok = ddr_cal_ok(v, 1);
        printf("  DDR_STAT  0x%04X = 0x%08X  (A cal %s, B cal %s, PLL %s)\n",
               (unsigned)reg("sru.ddr_status"), (unsigned)v, aok ? "SUCCESS" : "FAIL",
               bok ? "SUCCESS" : "FAIL", (v >> 16) & 1u ? "locked" : "UNLOCKED");
        bad += !aok || !bok || !((v >> 16) & 1u);
    }
    if (g_caps & CAP_DMA)
        bad += dma_probe();

done:
    printf("Probe:    %s\n", bad ? "FAILED" : "OK");
    return bad ? 3 : 0;
}

/* ---------------------------------------------------------------- info */

static int cmd_info(void)
{
    bar_info_t i;
    if (bar_get_info(g_bar, &i) != 0)
        return 5;
    print_link(&i);
    if (!g_legacy) {
        char t[64];
        printf("Profile: %s (%s)\n", g_prof->name, g_prof->path);
        printf("SHELL:   ID 0x%08X, CAPS 0x%08X (%s), CAPS2 0x%08X\n",
               (unsigned)rd(CONTRACT_SHELL_ID), (unsigned)g_caps, caps_text(g_caps, t, sizeof(t)),
               (unsigned)rd(CONTRACT_CAPS2));
    }
    uint32_t r_id = reg("regs.id"), r_cnt = reg("regs.counter");
    uint32_t c1 = rd(r_cnt), c2 = rd(r_cnt);
    printf("ID:      0x%08X%s\n", (unsigned)rd(r_id), rd(r_id) == ID_VALUE ? "" : "  (unexpected)");
    printf("COUNTER: 0x%08X then 0x%08X (%s)\n", (unsigned)c1, (unsigned)c2,
           c1 != c2 ? "changing" : "STUCK");
    print_temp_line();
    if (!g_legacy && has_pr_controller())
        print_core_status();
    else if (g_legacy)
        printf("PR:      legacy profile, no SRU core status\n");
    else
        printf("PR:      no PR controller\n");
    return 0;
}

/* ------------------------------------------------------------ selftest */

static int cmd_selftest(void)
{
    static const uint8_t abc_ref[32] = {
        0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
        0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad };
    uint8_t d[32];
    sha256((const uint8_t *)"abc", 3, d);
    int ok = memcmp(d, abc_ref, 32) == 0;
    printf("sha256(\"abc\"): %s\n", ok ? "ok" : "FAILED");
    uint32_t a = 0x12345678u, b = 0x11111111u;
    printf("A+B = 0x%08X, A-B = 0x%08X\n", (unsigned)(a + b), (unsigned)(a - b));

    profile_t *all;
    int n = profile_load_all(&all);
    for (int i = 0; i < n; i++) {
        int bad = check_profile(&all[i], all[i].caps);
        for (int j = 0; j < i; j++) {
            if (all[j].shell_id == all[i].shell_id) {
                printf("  SHELL_ID 0x%08X used by %s and %s\n", (unsigned)all[i].shell_id,
                       all[j].name, all[i].name);
                bad++;
            }
        }
        printf("profile %s: %s\n", all[i].name, bad ? "FAILED" : "ok");
        if (bad)
            ok = 0;
    }
    if (n == 0)
        printf("profiles: none found (see 'sru_host list')\n");
    free(all);
    return ok ? 0 : 1;
}

/* ---------------------------------------------------------------- main */

static void usage(void)
{
    printf("usage: sru_host [--bdf BDF] [--profile NAME] <command> [args]\n\n"
           "  list                 list the host profiles found (no device needed)\n"
           "  probe                check SHELL_ID, CAPS and the profile against the device\n"
           "  info                 device, link, BAR0 and all registers\n"
           "  read OFF             read 32 bits at BAR0 + OFF (hex)\n"
           "  write OFF VAL        write 32 bits at BAR0 + OFF (hex)\n"
           "  temp [SEC [COUNT]]   die temperature, once or every SEC seconds\n"
           "  load-pr FILE         load a persona PR bitstream (.rbf), verify link/BAR,  [PR]\n"
           "                       then check the core status\n"
           "  sru status|core-reset|ddr-write|ddr-read|ddr-fill|ddr-verify|coretest|frame-check\n"
           "                       SRU shell commands, 'sru help'                      [SRU]\n"
           "  dma info|run|bench   DMA throughput test, 'dma help'                     [DMA]\n"
           "  selftest             offline checks (SHA-256, profile files)\n\n"
           "--bdf selects the PCI device on Linux (default: first %04x:%04x).\n"
           "--profile forces a profile (name or .ini path) instead of matching SHELL_ID.\n"
           "Profiles: $FPGA1768_PROFILES, <exe>/profiles, <exe>/../profiles, ./profiles,\n"
           "./host/profiles. [CAP] = command needs that CAPS bit of the loaded design.\n",
           LAB_VENDOR_ID, LAB_DEVICE_ID);
}

int main(int argc, char **argv)
{
    const char *bdf = NULL, *force = NULL;
    int ai = 1;
    while (ai + 1 < argc && argv[ai][0] == '-' && argv[ai][1] == '-') {
        if (!strcmp(argv[ai], "--bdf"))
            bdf = argv[ai + 1];
        else if (!strcmp(argv[ai], "--profile"))
            force = argv[ai + 1];
        else
            break;
        ai += 2;
    }
    if (ai >= argc || !strcmp(argv[ai], "-h") || !strcmp(argv[ai], "--help") ||
        !strcmp(argv[ai], "help")) {
        usage();
        return ai >= argc ? 2 : 0;
    }
    const char *cmd = argv[ai++];
    int nargs = argc - ai;

    if (!strcmp(cmd, "selftest"))
        return cmd_selftest();
    if (!strcmp(cmd, "list"))
        return cmd_list();

    if (bar_open(&g_bar, bdf) != 0)
        return 1;
    int verbose = !strcmp(cmd, "info") || !strcmp(cmd, "probe");
    if (core_select_profile(force, !verbose) != 0) {
        bar_close(g_bar);
        return 2;
    }

    int rc;
    if (!strcmp(cmd, "probe") && nargs == 0) {
        rc = cmd_probe();
    } else if (!strcmp(cmd, "info")) {
        rc = cmd_info();
    } else if (!strcmp(cmd, "read") && nargs == 1) {
        uint32_t off = (uint32_t)strtoul(argv[ai], NULL, 16);
        printf("0x%04X: 0x%08X\n", (unsigned)off, (unsigned)rd(off));
        rc = 0;
    } else if (!strcmp(cmd, "write") && nargs == 2) {
        if (require_id() != 0) {
            rc = 3;
        } else {
            uint32_t off = (uint32_t)strtoul(argv[ai], NULL, 16);
            wr(off, (uint32_t)strtoul(argv[ai + 1], NULL, 16));
            printf("0x%04X <- 0x%08X\n", (unsigned)off, (unsigned)strtoul(argv[ai + 1], NULL, 16));
            rc = 0;
        }
    } else if (!strcmp(cmd, "temp") && nargs <= 2) {
        rc = cmd_temp(nargs >= 1 ? atof(argv[ai]) : 0.0, nargs >= 2 ? atol(argv[ai + 1]) : 0);
    } else if (!strcmp(cmd, "load-pr") && nargs == 1) {
        rc = cmd_load_pr(argv[ai]);
    } else if (!strcmp(cmd, "sru")) {
        rc = cmd_sru(nargs, argv + ai);
    } else if (!strcmp(cmd, "dma")) {
        rc = cmd_dma(nargs, argv + ai);
    } else {
        usage();
        rc = 2;
    }

    bar_close(g_bar);
    return rc;
}
