/*
 * 来源：仓库 MS-FPGA1768-Hardware-Lab，原路径 host/sha256.h，对方提交 3c131eb，复制日期 2026-11-24。
 *
 * 相对原文的改动：
   - 无功能改动（只加了本说明）。
 */
#ifndef SHA256_H
#define SHA256_H

#include <stddef.h>
#include <stdint.h>

void sha256(const uint8_t *data, size_t len, uint8_t out[32]);

#endif
