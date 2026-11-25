# 综合脚本：对 rtl/src（各子目录）里的一个模块单独建工程（所有端口设成虚拟引脚），跑综合，可选再跑布局布线与时序。
#
# 用法（在仓库根目录；Quartus Prime Pro 25.1 只在 FPGA 机上）：
#   quartus_sh -t rtl/syn/syn.tcl <顶层模块名> [syn|fit] [时钟周期 ns，默认 6.667 = 150 MHz] [参数=值 ...]
#   末尾的「参数=值」覆盖顶层模块的参数（例如 sru_core 的 LANES=4）；时钟端口叫 clk 或 clk_sru。
# 输出在 rtl/syn/build/<顶层模块名>/（已忽略，不进仓库）。报告：
#   output_files/<top>.syn.rpt   综合后的资源估计
#   output_files/<top>.fit.rpt   布局布线后的 ALM / DSP / M20K（fit 模式）
#   output_files/<top>.sta.rpt   时序（fit 模式）
# 器件 10AXF40AA；速度等级用 Quartus 对这个器件字符串的模型（见 docs/hardware-budget.md 第 1 节）。
# 只综合核心模块，不含外壳、不出比特流、不碰板卡。

if {[llength $argv] < 1} {
    puts "usage: quartus_sh -t rtl/syn/syn.tcl <top> \[syn|fit\] \[clock_period_ns\]"
    exit 2
}
set top    [lindex $argv 0]
set mode   [expr {[llength $argv] > 1 ? [lindex $argv 1] : "syn"}]
set period [expr {[llength $argv] > 2 ? [lindex $argv 2] : 6.667}]

set root   [file normalize [file join [file dirname [info script]] .. ..]]
set srcdir [file join $root rtl src]
set bdir   [file join $root rtl syn build $top]
file mkdir $bdir
cd $bdir

load_package flow
project_new $top -overwrite
set_global_assignment -name FAMILY "Arria 10"
set_global_assignment -name DEVICE 10AXF40AA
set_global_assignment -name TOP_LEVEL_ENTITY $top
foreach pv [lrange $argv 3 end] {
    set kv [split $pv =]
    set_parameter -name [lindex $kv 0] [lindex $kv 1]
}
set_global_assignment -name PROJECT_OUTPUT_DIRECTORY output_files
# 源码按子系统分在 rtl/src 的各个子目录里；头文件搜索路径每个子目录加一条
foreach d [lsort [glob -directory $srcdir -type d *]] {
    set_global_assignment -name SEARCH_PATH $d
}
set_global_assignment -name NUM_PARALLEL_PROCESSORS 4
# 包文件先加，其余按文件名顺序
set_global_assignment -name SYSTEMVERILOG_FILE [file join $srcdir common sru_pkg.sv]
foreach f [lsort [glob -directory $srcdir -- */*.sv]] {
    if {[file tail $f] ne "sru_pkg.sv"} {
        set_global_assignment -name SYSTEMVERILOG_FILE $f
    }
}
# 核心模块的端口都在片内，不是器件引脚
set_instance_assignment -name VIRTUAL_PIN ON -to *
set sdc [open "$top.sdc" w]
puts $sdc "create_clock -name clk -period $period \[get_ports -nowarn {clk clk_sru}\]"
close $sdc
set_global_assignment -name SDC_FILE "$top.sdc"

if {[catch {execute_module -tool syn} msg]} {
    puts "SYN_FAILED $msg"
    project_close
    exit 1
}
if {$mode eq "fit"} {
    if {[catch {execute_module -tool fit} msg]} {
        puts "FIT_FAILED $msg"
        project_close
        exit 1
    }
    if {[catch {execute_module -tool sta} msg]} {
        puts "STA_FAILED $msg"
        project_close
        exit 1
    }
}
project_close
puts "SYN_DONE $top $mode"
