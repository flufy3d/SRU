# 综合入口（FPGA 机，PowerShell）：rtl\syn\syn.ps1 <顶层模块名> [syn|fit] [时钟周期 ns] [参数=值 ...]
# 做两件事再调 syn.tcl：找到 Quartus Prime Pro 25.1；把用户级环境变量 LM_LICENSE_FILE 带进本进程
# （在这个变量设好之前就启动的 shell 里没有它，Quartus 会报没有 Arria 10 许可证）。
# 办法照硬件实验室仓库 ../MS-FPGA1768-Hardware-Lab/scripts/env.ps1 的同一段（来源注明于此，不跨仓库引用）。
# 不安装、不修改任何许可证设置。
param(
    [Parameter(Mandatory = $true)][string]$Top,
    [string]$Mode = 'syn',
    [string]$Period = '6.667',
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Params = @()
)
$ErrorActionPreference = 'Stop'
$quartus = if ($env:QUARTUS_ROOTDIR) { $env:QUARTUS_ROOTDIR } else { 'D:\altera_pro\25.1\quartus' }
$sh = Join-Path $quartus 'bin64\quartus_sh.exe'
if (-not (Test-Path $sh)) { throw "找不到 $sh；设置 QUARTUS_ROOTDIR" }
if (-not $env:LM_LICENSE_FILE) {
    $lic = [Environment]::GetEnvironmentVariable('LM_LICENSE_FILE', 'User')
    if (-not $lic) { $lic = [Environment]::GetEnvironmentVariable('LM_LICENSE_FILE', 'Machine') }
    if ($lic) { $env:LM_LICENSE_FILE = $lic }
}
$tcl = Join-Path $PSScriptRoot 'syn.tcl'
& $sh -t $tcl $Top $Mode $Period @Params
exit $LASTEXITCODE
