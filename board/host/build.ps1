# 来源：仓库 MS-FPGA1768-Hardware-Lab，原路径 host/build.ps1，对方提交 3c131eb，复制日期 2026-11-24。
#
# 相对原文的改动：
#   - 输出改为 build\sru_host.exe；新增 -Mock 开关，改用 bar_mock.c 编出
#     build\sru_host_mock.exe（离线模拟，不访问板卡）。
#   - 源文件表去掉 persona/ddr/flash/i2c/retimer，加入 cap_sru.c。
#
# Windows build of the sru_host host tool with gcc (MSYS2 UCRT64 or
# any MinGW-w64 gcc on PATH; set $env:CC to override).
#
#   .\build.ps1            ->  build\sru_host.exe      (real hardware, KMDF driver)
#   .\build.ps1 -Mock      ->  build\sru_host_mock.exe (offline simulated shell)
#
# The Windows backend talks to the KMDF test driver in
# projects/02_pcie_pio/driver; install that driver first.

[CmdletBinding()]
param([switch]$Mock)

$ErrorActionPreference = 'Stop'
$cc = if ($env:CC) { $env:CC } else { 'gcc' }
if (-not (Get-Command $cc -ErrorAction SilentlyContinue)) {
    throw "$cc not found on PATH. Install MSYS2 (ucrt64 gcc) or set `$env:CC."
}

$out = Join-Path $PSScriptRoot 'build'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$exe = Join-Path $out $(if ($Mock) { 'sru_host_mock.exe' } else { 'sru_host.exe' })
$backend = if ($Mock) { 'bar_mock.c' } else { 'bar_windows.c' }

# Put the compiler's own directory first on PATH for this call. On the lab
# host, DLLs from other tools earlier on PATH (Anaconda, Quartus) made cc1.exe
# exit with code 1 and no message.
$oldPath = $env:Path
$env:Path = (Split-Path (Get-Command $cc).Source) + ';' + $env:Path

Push-Location $PSScriptRoot
try {
    # Core, capability modules, one backend. Keep in sync with Makefile.
    $src = @('fpga1768.c', 'core.c', 'profile.c',
             'cap_temp.c', 'cap_pr.c', 'cap_sru.c', 'cap_dma.c',
             'sha256.c', $backend)
    $lib = @()
    if (-not $Mock) { $lib += '-lsetupapi' }
    & $cc -O2 -Wall -Wextra -std=c99 -static -o $exe @src @lib
    if ($LASTEXITCODE -ne 0) { throw "$cc failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
    $env:Path = $oldPath
}
Write-Host "Built $exe" -ForegroundColor Green
