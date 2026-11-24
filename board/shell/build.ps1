# 编译外壳工程（FPGA 机，PowerShell）：board\shell\build.ps1 [-Stage syn|compile]
#   syn      只跑综合（quartus_syn），用来快速查语法与资源估计
#   compile  整个流程（综合、布局布线、时序、出 .sof），默认
# 先运行 gen_qsys.ps1 生成 Platform Designer 系统。只出文件，不碰板卡、不加载比特流。
# 找 Quartus 与许可证环境变量的办法同 rtl\syn\syn.ps1（不安装、不修改任何许可证设置）。
# 装配器偶尔在开头崩溃（DDM_T::verify_token，硬件实验室 05_ddr4 的 README 记过），所以时序跑完而
# 装配没跑完时重试一次 quartus_asm（做法照实验室 projects/05_ddr4/build_pr.ps1）。
param([ValidateSet('syn', 'compile')][string]$Stage = 'compile')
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

Push-Location $PSScriptRoot
try {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    if ($Stage -eq 'syn') {
        quartus_syn sru_shell -c sru_shell
    } else {
        quartus_sh --flow compile sru_shell -c sru_shell
        if ($LASTEXITCODE -ne 0 -and (Test-Path output_files\sru_shell.sta.rpt) -and -not (Test-Path output_files\sru_shell.asm.rpt)) {
            Write-Host '== 装配没有跑完，重试一次 quartus_asm'
            quartus_asm sru_shell -c sru_shell
        }
    }
    $code = $LASTEXITCODE
    Write-Host "== $Stage 结束，退出码 $code，用时 $($sw.Elapsed.ToString('hh\:mm\:ss'))"
    exit $code
} finally {
    Pop-Location
}
