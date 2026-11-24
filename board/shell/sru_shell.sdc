# sru_shell.sdc —— SRU 外壳的时序约束
#
# 来源：时钟、PERST#、LED、温度传感器几条照硬件实验室仓库 MS-FPGA1768-Hardware-Lab 的
# projects/05_ddr4/ddr4.sdc（2026-11-24 复制改写，对方提交 3c131eb）；跨时钟域部分按本工程的单元重写。

# 板载 100 MHz（AP20）：上电脉冲、核心复位保持、温度读数、LED，锁相环（50 MHz、150 MHz）的参考。
create_clock -name clk_100 -period 10.000 [get_ports clk_100]

# PCIe #1 参考时钟 100 MHz（AN29/AN28）
create_clock -name clk_pcie1 -period 10.000 [get_ports clk_pcie1]

# 两路 DDR4 的参考时钟（266.667 MHz）与 EMIF 的全部时钟由 EMIF IP 自带的 SDC 建立；
# PCIe 硬核、锁相环、PR 控制器也各带自己的约束。

# PERST# 是硬核的异步输入。
set_false_path -from [get_ports pcie1_perstn]

# LED 是静态指示。
set_false_path -to [get_ports {led[*]}]

derive_clock_uncertainty

# --------------------------------------------------------------------------
# 跨时钟域。clk_100、clk_sru（150 MHz）、PCIe 核心时钟（约 250 MHz）、两路 EMIF 用户时钟
# （266.667 MHz）之间的每一处跨越都经过下面两种结构之一：
#   - sru_sync_bits：单 bit、格雷码指针、准静态总线；第一级寄存器名 sync_s0
#   - sru_afifo 的存储体 mem → 读侧输出寄存器 rdata_r：写入比读侧看到写指针至少早两个
#     读时钟周期（指针过两级同步器），读的时候数据早已稳定
# 核心寄存器窗口（core_br，clk_sru）与 PCIe 核心时钟之间的跨越在 Platform Designer 的互连里，
# 由它自带的约束处理。
# --------------------------------------------------------------------------
set_false_path -to [get_registers {*sru_sync_bits:*|sync_s0[*]}]
set_false_path -from [get_registers {*sru_afifo:*|mem*}] -to [get_registers {*sru_afifo:*|rdata_r[*]}]

# 温度传感器（内部 1 MHz 时钟），同 05 外壳。
set_false_path -to [get_registers {ts_raw_m[*]}]
set_false_path -to [get_registers {ts_eoc_sync[0]}]
