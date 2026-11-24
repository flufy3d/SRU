# 生成外壳的 Platform Designer 系统（FPGA 机，PowerShell）：board\shell\gen_qsys.ps1
#   1. qsys-script 运行 make_qsys.tcl，写出 shell_sys.qsys 与 ip\shell_sys\*.ip，并把 IP_FILE 行加进 sru_shell.qsf
#   2. qsys-generate 生成综合用的 HDL（串行生成：这台机器上并行生成会卡住，见硬件实验室 05_ddr4 的 README）
# 找 Quartus 与许可证环境变量的办法同 rtl\syn\syn.ps1（照硬件实验室 scripts/env.ps1 的同一段；不安装、不修改任何许可证设置）。
param([switch]$ScriptOnly)
$ErrorActionPreference = 'Stop'
$quartus = if ($env:QUARTUS_ROOTDIR) { $env:QUARTUS_ROOTDIR } else { 'D:\altera_pro\25.1\quartus' }
if (-not (Test-Path (Join-Path $quartus 'bin64\quartus_sh.exe'))) { throw "找不到 Quartus；设置 QUARTUS_ROOTDIR" }
$env:QUARTUS_ROOTDIR = $quartus
if (-not $env:LM_LICENSE_FILE) {
    $lic = [Environment]::GetEnvironmentVariable('LM_LICENSE_FILE', 'User')
    if (-not $lic) { $lic = [Environment]::GetEnvironmentVariable('LM_LICENSE_FILE', 'Machine') }
    if ($lic) { $env:LM_LICENSE_FILE = $lic }
}
$env:Path = (Join-Path $quartus 'bin64') + ';' + $env:Path
$qsys = Join-Path (Split-Path $quartus -Parent) 'qsys\bin'

Push-Location $PSScriptRoot
try {
    Remove-Item -Recurse -Force ip\shell_sys, shell_sys, shell_sys.qsys -ErrorAction SilentlyContinue
    & (Join-Path $qsys 'qsys-script.exe') --script=make_qsys.tcl --quartus-project=sru_shell.qpf
    if ($LASTEXITCODE -ne 0) { throw "qsys-script 失败（$LASTEXITCODE）" }
    if (-not $ScriptOnly) {
        & (Join-Path $qsys 'qsys-generate.exe') shell_sys.qsys --quartus-project=sru_shell.qpf `
            --rev=sru_shell --synthesis=VERILOG --parallel=off --family="Arria 10" --part=10AXF40AA
        if ($LASTEXITCODE -ne 0) { throw "qsys-generate 失败（$LASTEXITCODE）" }
    }
} finally {
    Pop-Location
}
