/*
 * 来源：仓库 MS-FPGA1768-Hardware-Lab，原路径 host/tool.h，对方提交 3c131eb，复制日期 2026-11-24。
 *
 * 相对原文的改动：
   - 删去没有复制的模块（persona、ddr、flash、i2c、retimer）的声明。
   - 新增 cap_sru.c 的命令入口、SRU 外壳常量与 cap_dma.c 共用 DMA 函数的声明。
   - PERSONA 打印改为 CORE_STATUS 打印。
 */
/*
 * tool.h — core API shared by the sru_host capability modules
 *
 * Layout of the tool:
 *   core        fpga1768.c (commands, dispatch), core.c (BAR0 access, profile
 *               selection, capability checks), profile.c (INI files),
 *               bar_windows.c / bar_linux.c (enumerate 1172:E003, map BAR0),
 *               bar_mock.c (offline simulated shell, no device)
 *   modules     cap_temp.c, cap_pr.c, cap_sru.c, cap_dma.c
 *   profiles    board/host/profiles/<project>.ini
 *
 * Modules never hard-code a BAR0 offset: they ask for it by name with reg()
 * ("regs.temp", "sru.ddr_status", ...), and the active profile supplies it.
 */
#ifndef TOOL_H
#define TOOL_H

#include <stdint.h>
#include "bar_access.h"
#include "profile.h"

/* The Windows test driver allows BAR0 writes only when BAR0 + regs.id reads this. */
#define ID_VALUE     0x50434945u

/* SHELL_ID of the SRU shell (0x53525501, see docs/board.md). */
#define SRU_SHELL_ID 0x53525501u

/* Directions as seen from the host: H2D = host -> FPGA, D2H = FPGA -> host. */
#define DMA_DIR_H2D  0
#define DMA_DIR_D2H  1

extern bar_t *g_bar;

/*
 * Active profile: the one whose shell_id matches BAR0 + 0x00, the one forced
 * with --profile, or the built-in "legacy" profile (projects 03 and 04, which
 * predate the SHELL_ID/CAPS contract). Never NULL after core_select_profile().
 */
extern const profile_t *g_prof;
extern int              g_legacy;     /* 1: built-in legacy profile in use */
extern uint32_t         g_caps;       /* effective CAPS */

uint32_t rd(uint32_t off);              /* exits with code 5 on error */
void     wr(uint32_t off, uint32_t v);

/* Offset or constant "section.key" of the active profile; exits with code 2 if absent. */
uint32_t reg(const char *key);
int      has_key(const char *key);

/* Built-in profile for projects 03/04 (no SHELL_ID / CAPS registers). */
const profile_t *legacy_profile(void);

/* Read SHELL_ID / CAPS and pick the profile. force: name or .ini path, or NULL. */
int      core_select_profile(const char *force, int quiet);

/*
 * Capability check for a command. In profile mode the CAPS bit must be set;
 * otherwise a clear message names the command, the missing capability, the
 * SHELL_ID and the profile, and -1 is returned (callers exit with code 3).
 * In legacy mode PR is left to the command's own checks (project 04 has a PR
 * controller but no CAPS register); DDR4, I2C and FLASH are refused.
 */
int      need_cap(uint32_t cap, const char *command);

int      require_id(void);              /* 0 if the ID register matches */

/* cap_temp.c */
double   temp_now(void);                /* die temperature, degC */
void     print_temp_line(void);
int      cmd_temp(double interval, long count);

/* cap_pr.c */
void     print_link(const bar_info_t *i);
int      require_pr(const char *command);  /* PR capability, ID, controller, PLL lock */
int      has_pr_controller(void);
void     print_core_status(void);       /* SRU CORE_STATUS register (0x304) */
int      cmd_load_pr(const char *path);

/* cap_sru.c */
int      cmd_sru(int argc, char **argv);

/*
 * cap_dma.c — DMA pool and transfer helpers shared by cap_dma.c and
 * cap_sru.c. The pool is the driver's 4 MB common buffers; chunk 0 holds the
 * 16-byte status records (H2D at +0, D2H at +64), chunks 1..n-1 are data.
 */
int      dma_pool_init(unsigned chunks, uint32_t expect_chunk_bytes);
void     dma_pool_done(void);
uint32_t dma_pool_chunk_bytes(void);
unsigned dma_pool_chunks(void);         /* total chunks, including chunk 0 */
uint8_t *dma_pool_va(unsigned chunk);   /* host virtual address of one chunk */

/*
 * One transfer described by the engine registers; len <= (chunks-1)*chunk.
 * chunk0 is the first data chunk-table entry (normally 1). Returns 0 when the
 * status record arrived with no descriptor error, -1 on timeout/error.
 */
int      dma_transfer(int dir, uint64_t fpga, uint32_t len, unsigned chunk0,
                      unsigned loops, double timeout_s, uint64_t *cycles);

/* cap_dma.c */
int      cmd_dma(int argc, char **argv);
int      dma_probe(void);               /* probe lines for CAPS bit 4; returns failures */

#endif
