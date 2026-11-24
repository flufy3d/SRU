# 来源：仓库 MS-FPGA1768-Hardware-Lab，原路径 host/Makefile，对方提交 3c131eb，复制日期 2026-11-24。
#
# 相对原文的改动：
#   - 目标改为 sru_host；源文件表去掉 persona/ddr/flash/i2c/retimer，加入
#     cap_sru.c；新增 MOCK=1 时用 bar_mock.c 编 sru_host_mock。
#
# Linux build of the sru_host host tool.
#   make -C board/host             -> board/host/sru_host
#   make -C board/host MOCK=1      -> board/host/sru_host_mock (offline simulation)
#   sudo board/host/sru_host info  (profiles: board/host/profiles, see README.md)
CC      ?= cc
CFLAGS  ?= -O2 -Wall -Wextra -std=c99

MOCK    ?= 0
ifeq ($(MOCK),1)
BACKEND = bar_mock.c
TARGET  = sru_host_mock
else
BACKEND = bar_linux.c
TARGET  = sru_host
endif

# Core, capability modules, one backend. Keep in sync with build.ps1.
SRCS = fpga1768.c core.c profile.c \
       cap_temp.c cap_pr.c cap_sru.c cap_dma.c \
       sha256.c $(BACKEND)
HDRS = bar_access.h profile.h sha256.h tool.h

$(TARGET): $(SRCS) $(HDRS)
	$(CC) $(CFLAGS) -o $@ $(SRCS)

clean:
	rm -f sru_host sru_host_mock

.PHONY: clean
