# --------------------------------------------------------------------------
# make_qsys.tcl —— 生成 SRU 外壳的 Platform Designer 系统 shell_sys.qsys
#
# 在本目录运行（FPGA 机，先把 Quartus 环境带进 PowerShell，见 README.md）：
#   qsys-script --script=make_qsys.tcl --quartus-project=sru_shell.qpf
#
# 来源：由硬件实验室仓库 MS-FPGA1768-Hardware-Lab 的两个工程合并改写（2026-11-24 复制）：
#   projects/05_ddr4/make_qsys.tcl  两路 DDR4 EMIF 的全部参数（add_emif 原样复制，板卡实测校准通过）、
#                                   PR 控制器、50 MHz 锁相环、export_all
#   projects/07_dma/make_qsys.tcl   PCIe 硬核的 DMA 配置（外置描述符控制器、最大负载 256、TXS 64 位地址）
#                                   与 DMA 各接口的导出
# 与两者不同的地方：
#   - 没有 flash 窗口、没有 PIO；BAR0 的 0x0000–0x0FFF 整段交给外壳 RTL（regs_br，PCIe 核心时钟）
#   - 锁相环多一路 150 MHz（clk_sru，渲染核心的时钟）
#   - 核心寄存器窗口 core_br（0x1000–0x1FFF）挂在 clk_sru 上，跨时钟域由 Platform Designer 的互连完成
#   - PR 控制器移到 0x2000
#
# BAR0（64 KB，64 位可预取）：
#   0x0000–0x0FFF  regs_br   外壳寄存器（身份块、温度、DDR 状态、DMA 引擎、主机内存块表），PCIe 核心时钟
#   0x1000–0x1FFF  core_br   核心寄存器窗口，clk_sru
#   0x2000–0x200F  pr_ip     PR 控制器，50 MHz
#   0x8000–0xFFFF  scratch   32 KB 读写存储器（把 BAR0 撑到 64 KB；主机工具自检用）
# --------------------------------------------------------------------------

package require -exact qsys 25.1

create_system
set_project_property DEVICE_FAMILY "Arria 10"
set_project_property DEVICE 10AXF40AA

# 板载 100 MHz（AP20）。
add_instance clk_100 clock_source
set_instance_parameter_value clk_100 clockFrequency 100000000
set_instance_parameter_value clk_100 clockFrequencyKnown true

# Arria 10 PCIe 硬核：Gen3 x8、256 位、Avalon-MM with DMA、外置描述符控制器（07_dma 的配置）。
add_instance pcie altera_pcie_a10_hip
set_instance_parameter_value pcie device_family "Arria 10"
set_instance_parameter_value pcie part_trait_device 10AXF40AA
set_instance_parameter_value pcie targeted_devkit_hwtcl "Arria 10 GX FPGA Development Kit"
set_instance_parameter_value pcie interface_type_hwtcl "Avalon-MM with DMA"
set_instance_parameter_value pcie select_design_example_hwtcl "DMA"
set_instance_parameter_value pcie internal_controller_hwtcl 0
set_instance_parameter_value pcie enable_example_design_qii_hwtcl 0
set_instance_parameter_value pcie enable_example_design_sim_hwtcl 0
set_instance_parameter_value pcie enable_example_design_synth_hwtcl 0
set_instance_parameter_value pcie enable_example_design_tb_hwtcl 0
set_instance_parameter_value pcie wrala_hwtcl 0
set_instance_parameter_value pcie vendor_id_hwtcl 4466
set_instance_parameter_value pcie device_id_hwtcl 57347
set_instance_parameter_value pcie class_code_hwtcl 16711680
set_instance_parameter_value pcie bar0_type_hwtcl "64-bit prefetchable memory"
set_instance_parameter_value pcie bar1_type_hwtcl "Disabled"
set_instance_parameter_value pcie bar2_type_hwtcl "Disabled"
set_instance_parameter_value pcie maximum_payload_size_hwtcl 256
set_instance_parameter_value pcie avmm_addr_width_hwtcl 64
set_instance_parameter_value pcie user_txs_addr_width_hwtcl 64
set_instance_parameter_value pcie rx_buffer_credit_alloc_hwtcl "Low"
set_instance_parameter_value pcie pcie_spec_version_hwtcl "3.0"

# 片内温度传感器。
add_instance temp altera_temp_sense

# 锁相环：outclk0 = 50 MHz（PR 控制器；它不能跑 100 MHz，见实验室 04 工程），outclk1 = 150 MHz（clk_sru）。
add_instance pll altera_iopll
set_instance_parameter_value pll gui_reference_clock_frequency 100.0
set_instance_parameter_value pll gui_number_of_clocks 2
set_instance_parameter_value pll gui_output_clock_frequency0 50.0
set_instance_parameter_value pll gui_output_clock_frequency1 150.0
set_instance_parameter_value pll gui_use_locked true

# PR 控制器（与实验室 04 / 05 工程相同）。
add_instance pr_ip alt_pr
set_instance_parameter_value pr_ip PR_INTERNAL_HOST 1
set_instance_parameter_value pr_ip ENABLE_JTAG 0
set_instance_parameter_value pr_ip ENABLE_AVMM_SLAVE 1
set_instance_parameter_value pr_ip ENABLE_INTERRUPT 0
set_instance_parameter_value pr_ip ENABLE_FREEZE 1
set_instance_parameter_value pr_ip ENABLE_HPR_UI 0
set_instance_parameter_value pr_ip ENABLE_PRPOF_ID_CHECK_UI 1
set_instance_parameter_value pr_ip DATA_WIDTH_INDEX 32
set_instance_parameter_value pr_ip CDRATIO 1
set_instance_parameter_value pr_ip ENABLE_ENHANCED_DECOMPRESSION 0

# 32 KB 读写存储器，BAR0 + 0x8000。
add_instance scratch_ram altera_avalon_onchip_memory2
set_instance_parameter_value scratch_ram dataWidth 32
set_instance_parameter_value scratch_ram memorySize 32768
set_instance_parameter_value scratch_ram initMemContent false
set_instance_parameter_value scratch_ram dualPort false
set_instance_parameter_value scratch_ram singleClockOperation false
set_instance_parameter_value scratch_ram writable true

# 主端口导出给外壳 RTL 的两个 Avalon-MM 桥。
proc add_bridge {name addr_width} {
    add_instance $name altera_avalon_mm_bridge
    set_instance_parameter_value $name DATA_WIDTH 32
    set_instance_parameter_value $name SYMBOL_WIDTH 8
    set_instance_parameter_value $name ADDRESS_WIDTH $addr_width
    set_instance_parameter_value $name ADDRESS_UNITS SYMBOLS
    set_instance_parameter_value $name MAX_BURST_SIZE 1
    set_instance_parameter_value $name MAX_PENDING_RESPONSES 4
    set_instance_parameter_value $name PIPELINE_COMMAND 1
    set_instance_parameter_value $name PIPELINE_RESPONSE 1
    set_instance_parameter_value $name USE_RESPONSE 0
}
add_bridge regs_br 12
add_bridge core_br 12

# PCIe 核心时钟与应用复位给外壳 RTL（DMA 引擎、regs_br 后面的寄存器都在这个时钟上）。
add_instance pcie_clk_br altera_clock_bridge
set_instance_parameter_value pcie_clk_br EXPLICIT_CLOCK_RATE 250000000
add_connection pcie.coreclkout_hip pcie_clk_br.in_clk
add_instance pcie_rst_br altera_reset_bridge
set_instance_parameter_value pcie_rst_br ACTIVE_LOW_RESET 1
set_instance_parameter_value pcie_rst_br SYNCHRONOUS_EDGES "deassert"
add_connection pcie.coreclkout_hip    pcie_rst_br.clk
add_connection pcie.app_nreset_status pcie_rst_br.in_reset

# 50 MHz 与 150 MHz 给外壳 RTL。
add_instance clk_50_br altera_clock_bridge
set_instance_parameter_value clk_50_br EXPLICIT_CLOCK_RATE 50000000
add_connection pll.outclk0 clk_50_br.in_clk
add_instance clk_sru_br altera_clock_bridge
set_instance_parameter_value clk_sru_br EXPLICIT_CLOCK_RATE 150000000
add_connection pll.outclk1 clk_sru_br.in_clk

# --------------------------------------------------------------------------
# 两路 DDR4 EMIF。下面的 add_emif 原样复制自实验室 05_ddr4/make_qsys.tcl（参数来自社区 DDR4_Dual 工程，
# ECC 关、72 位数据口；两路在板卡上校准并满容量测试通过，2026-11-19）。不要改里面的值。
# --------------------------------------------------------------------------
proc add_emif {name} {
    add_instance $name altera_emif
    set p [list \
        PROTOCOL_ENUM                           PROTOCOL_DDR4 \
        PHY_DDR4_CONFIG_ENUM                    CONFIG_PHY_AND_HARD_CTRL \
        PHY_DDR4_MEM_CLK_FREQ_MHZ               1066.667 \
        PHY_DDR4_DEFAULT_REF_CLK_FREQ           false \
        PHY_DDR4_USER_REF_CLK_FREQ_MHZ          266.667 \
        PHY_DDR4_RATE_ENUM                      RATE_QUARTER \
        PHY_DDR4_IO_VOLTAGE                     1.2 \
        PHY_DDR4_DEFAULT_IO                     true \
        PHY_DDR4_USER_PING_PONG_EN              false \
        MEM_DDR4_FORMAT_ENUM                    MEM_FORMAT_DISCRETE \
        MEM_DDR4_DQ_WIDTH                       72 \
        MEM_DDR4_DQ_PER_DQS                     8 \
        MEM_DDR4_DISCRETE_CS_WIDTH              1 \
        MEM_DDR4_CK_WIDTH                       1 \
        MEM_DDR4_ROW_ADDR_WIDTH                 15 \
        MEM_DDR4_COL_ADDR_WIDTH                 10 \
        MEM_DDR4_BANK_ADDR_WIDTH                2 \
        MEM_DDR4_BANK_GROUP_WIDTH               1 \
        MEM_DDR4_DM_EN                          true \
        MEM_DDR4_READ_DBI                       true \
        MEM_DDR4_WRITE_DBI                      false \
        MEM_DDR4_ALERT_PAR_EN                   true \
        MEM_DDR4_ALERT_N_DQS_GROUP              0 \
        MEM_DDR4_DISCRETE_MIRROR_ADDRESSING_EN  false \
        MEM_DDR4_NUM_OF_DIMMS                   1 \
        MEM_DDR4_RANKS_PER_DIMM                 1 \
        MEM_DDR4_RTT_NOM_ENUM                   DDR4_RTT_NOM_RZQ_4 \
        MEM_DDR4_DRV_STR_ENUM                   DDR4_DRV_STR_RZQ_7 \
        MEM_DDR4_SPEEDBIN_ENUM                  DDR4_SPEEDBIN_2133 \
        MEM_DDR4_TCL                            15 \
        MEM_DDR4_WTCL                           12 \
        MEM_DDR4_TIS_PS                         60 \
        MEM_DDR4_TIS_AC_MV                      100 \
        MEM_DDR4_TIH_PS                         95 \
        MEM_DDR4_TIH_DC_MV                      75 \
        MEM_DDR4_TDQSQ_UI                       0.16 \
        MEM_DDR4_TQH_UI                         0.76 \
        MEM_DDR4_TDSS_CYC                       0.18 \
        MEM_DDR4_TDSH_CYC                       0.18 \
        MEM_DDR4_TRCD_NS                        14.06 \
        MEM_DDR4_TRP_NS                         14.06 \
        MEM_DDR4_TRAS_NS                        33.0 \
        MEM_DDR4_TWR_NS                         15.0 \
        MEM_DDR4_TRFC_NS                        260.0 \
        MEM_DDR4_TREFI_US                       7.8 \
        MEM_DDR4_TFAW_NS                        30.0 \
        MEM_DDR4_TRRD_S_CYC                     6 \
        MEM_DDR4_TRRD_L_CYC                     7 \
        MEM_DDR4_TCCD_S_CYC                     4 \
        MEM_DDR4_TCCD_L_CYC                     6 \
        PHY_DDR4_USER_AC_IO_STD_ENUM            IO_STD_SSTL_12 \
        PHY_DDR4_USER_AC_MODE_ENUM              OUT_OCT_40_CAL \
        PHY_DDR4_USER_CK_IO_STD_ENUM            IO_STD_SSTL_12 \
        PHY_DDR4_USER_CK_MODE_ENUM              OUT_OCT_40_CAL \
        PHY_DDR4_USER_DATA_IO_STD_ENUM          IO_STD_POD_12 \
        PHY_DDR4_USER_DATA_OUT_MODE_ENUM        OUT_OCT_34_CAL \
        PHY_DDR4_USER_DATA_IN_MODE_ENUM         IN_OCT_120_CAL \
        PHY_DDR4_USER_RZQ_IO_STD_ENUM           IO_STD_CMOS_12 \
        BOARD_DDR4_USE_DEFAULT_SLEW_RATES       true \
        BOARD_DDR4_USE_DEFAULT_ISI_VALUES       true \
        BOARD_DDR4_BRD_SKEW_WITHIN_DQS_NS       0.02 \
        BOARD_DDR4_PKG_BRD_SKEW_WITHIN_DQS_NS   0.02 \
        BOARD_DDR4_BRD_SKEW_WITHIN_AC_NS        0.02 \
        BOARD_DDR4_PKG_BRD_SKEW_WITHIN_AC_NS    0.02 \
        BOARD_DDR4_DQS_TO_CK_SKEW_NS            0.02 \
        BOARD_DDR4_SKEW_BETWEEN_DIMMS_NS        0.05 \
        BOARD_DDR4_SKEW_BETWEEN_DQS_NS          0.02 \
        BOARD_DDR4_AC_TO_CK_SKEW_NS             0.0 \
        BOARD_DDR4_MAX_CK_DELAY_NS              0.6 \
        BOARD_DDR4_MAX_DQS_DELAY_NS             0.6 \
        BOARD_DDR4_IS_SKEW_WITHIN_DQS_DESKEWED  true \
        BOARD_DDR4_IS_SKEW_WITHIN_AC_DESKEWED   false \
        CTRL_DDR4_ECC_EN                        false \
        CTRL_DDR4_ECC_AUTO_CORRECTION_EN        false \
        CTRL_DDR4_MMR_EN                        false \
        CTRL_DDR4_REORDER_EN                    true \
        CTRL_DDR4_STARVE_LIMIT                  10 \
        CTRL_DDR4_AUTO_PRECHARGE_EN             false \
        CTRL_DDR4_USER_REFRESH_EN               false \
        DIAG_DDR4_EXPORT_SEQ_AVALON_MASTER      false \
        DIAG_DDR4_CAL_FULL_CAL_ON_RESET         true \
    ]
    foreach {k v} $p {
        set_instance_parameter_value $name $k $v
    }
}
add_emif emif_top
add_emif emif_bot

# --------------------------------------------------------------------------
# BAR0 译码
# --------------------------------------------------------------------------
add_connection pcie.rxm_bar0 regs_br.s0
set_connection_parameter_value pcie.rxm_bar0/regs_br.s0 baseAddress 0x0000

add_connection pcie.rxm_bar0 core_br.s0
set_connection_parameter_value pcie.rxm_bar0/core_br.s0 baseAddress 0x1000

add_connection pcie.rxm_bar0 pr_ip.avmm_slave
set_connection_parameter_value pcie.rxm_bar0/pr_ip.avmm_slave baseAddress 0x2000

add_connection pcie.rxm_bar0 scratch_ram.s1
set_connection_parameter_value pcie.rxm_bar0/scratch_ram.s1 baseAddress 0x8000

# --------------------------------------------------------------------------
# 时钟与复位
# --------------------------------------------------------------------------
add_connection pcie.coreclkout_hip    regs_br.clk
add_connection pcie.app_nreset_status regs_br.reset
add_connection pll.outclk1            core_br.clk
add_connection clk_100.clk_reset      core_br.reset
add_connection clk_100.clk            scratch_ram.clk1
add_connection clk_100.clk_reset      scratch_ram.reset1
add_connection clk_100.clk            pll.refclk
add_connection pll.outclk0            pr_ip.clk
add_connection clk_100.clk_reset      pr_ip.nreset

# --------------------------------------------------------------------------
# 导出的接口
# --------------------------------------------------------------------------
add_interface clk_100 clock end
set_interface_property clk_100 EXPORT_OF clk_100.clk_in
add_interface reset reset end
set_interface_property reset EXPORT_OF clk_100.clk_in_reset

add_interface pcie_refclk clock end
set_interface_property pcie_refclk EXPORT_OF pcie.refclk
add_interface pcie_npor conduit end
set_interface_property pcie_npor EXPORT_OF pcie.npor
add_interface pcie_hip_serial conduit end
set_interface_property pcie_hip_serial EXPORT_OF pcie.hip_serial

add_interface pcie_coreclk clock start
set_interface_property pcie_coreclk EXPORT_OF pcie_clk_br.out_clk
add_interface pcie_app_nreset reset start
set_interface_property pcie_app_nreset EXPORT_OF pcie_rst_br.out_reset

foreach i {rd_ast_rx wr_ast_rx} {
    add_interface pcie_$i avalon_streaming end
    set_interface_property pcie_$i EXPORT_OF pcie.$i
}
foreach i {rd_ast_tx wr_ast_tx} {
    add_interface pcie_$i avalon_streaming start
    set_interface_property pcie_$i EXPORT_OF pcie.$i
}
foreach i {dma_rd_master dma_wr_master} {
    add_interface pcie_$i avalon start
    set_interface_property pcie_$i EXPORT_OF pcie.$i
}
add_interface pcie_txs avalon end
set_interface_property pcie_txs EXPORT_OF pcie.txs

foreach i [get_instance_interfaces temp] {
    add_interface temp_$i conduit end
    set_interface_property temp_$i EXPORT_OF temp.$i
}

add_interface pr_freeze conduit end
set_interface_property pr_freeze EXPORT_OF pr_ip.freeze
add_interface pll_locked conduit end
set_interface_property pll_locked EXPORT_OF pll.locked
# 由外壳顶层的上电脉冲驱动（Quartus 不接受常数）。
add_interface pll_reset reset end
set_interface_property pll_reset EXPORT_OF pll.reset
add_interface clk_50 clock start
set_interface_property clk_50 EXPORT_OF clk_50_br.out_clk
add_interface clk_sru clock start
set_interface_property clk_sru EXPORT_OF clk_sru_br.out_clk

foreach b {regs_br core_br} {
    add_interface ${b}_m0 avalon start
    set_interface_property ${b}_m0 EXPORT_OF $b.m0
}

# EMIF：除时钟 / 复位汇以外的接口全部导出，由外壳顶层连接（export_all 复制自实验室 05_ddr4/make_qsys.tcl）。
proc export_all {inst} {
    foreach i [get_instance_interfaces $inst] {
        set cls [get_instance_interface_property $inst $i CLASS_NAME]
        switch -glob -- $cls {
            clock_sink     { set t {clock end} }
            clock_source   { set t {clock start} }
            reset_sink     { set t {reset end} }
            reset_source   { set t {reset start} }
            avalon_slave   { set t {avalon end} }
            avalon_master  { set t {avalon start} }
            default        { set t {conduit end} }
        }
        # qsys-script runs Jacl (no {*} expansion).
        add_interface ${inst}_$i [lindex $t 0] [lindex $t 1]
        set_interface_property ${inst}_$i EXPORT_OF $inst.$i
    }
}
export_all emif_top
export_all emif_bot

save_system shell_sys.qsys
