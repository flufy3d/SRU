# 来源：仓库 MS-FPGA1768-Hardware-Lab，原路径 host/build.ps1，对方提交 3c131eb，复制日期 2026-11-24。
#
# 相对原文的改动：
#   - 输出改为 build\sru_host.exe；新增 -Mock 开关，改用 bar_mock.c 编出
#     build\sru_host_mock.exe（离线模拟，不访问板卡）。
#   - 源文件表去掉 persona/ddr/flash/i2c/retimer，加入 cap_sru.c。
#   - 新增 -Lib 开关：编主机运行时库 build\sru_rt.dll（真机）与 build\sru_rt_mock.dll
#     （离线模拟），源文件 rt_asset.c / rt_dev.c / third_party/cjson，接口 sru_rt.h。
#
# Windows build of the sru_host host tool with gcc (MSYS2 UCRT64 or
# any MinGW-w64 gcc on PATH; set $env:CC to override).
#
#   .\build.ps1            ->  build\sru_host.exe      (real hardware, KMDF driver)
#   .\build.ps1 -Mock      ->  build\sru_host_mock.exe (offline simulated shell)
#   .\build.ps1 -Lib       ->  build\sru_rt.dll + build\sru_rt_mock.dll (runtime library)
#
# The Windows backend talks to the KMDF test driver in
# projects/02_pcie_pio/driver; install that driver first.

[CmdletBinding()]
param([switch]$Mock, [switch]$Lib)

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
    if ($Lib) {
        # 运行时库：两份 DLL，后端不同，其余源文件相同。-static 让 DLL 不依赖 MinGW 运行库。
        $rt = @('rt_asset.c', 'rt_dev.c', 'rt_skel.c', 'rt_cage.c', 'rt_face.c', 'rt_camera.c',
                'third_party/cjson/cJSON.c')
        foreach ($pair in @(@('sru_rt.dll', 'bar_windows.c', @('-lsetupapi', '-lws2_32')),
                            @('sru_rt_mock.dll', 'bar_mock.c', @('-lws2_32')))) {
            $dll = Join-Path $out $pair[0]
            & $cc -O2 -mavx2 -Wall -Wextra -std=c11 -DSRU_RT_BUILD_DLL -shared -static `
                -o $dll @rt $pair[1] @($pair[2])
            if ($LASTEXITCODE -ne 0) { throw "$cc failed with exit code $LASTEXITCODE" }
            Write-Host "Built $dll" -ForegroundColor Green
        }
        # 片段回放程序（静态链接运行时库，真机后端）。
        $exe2 = Join-Path $out 'sru_clip.exe'
        & $cc -O2 -mavx2 -Wall -Wextra -std=c11 -static -o $exe2 sru_clip.c shot_json.c @rt bar_windows.c -lsetupapi -lws2_32
        if ($LASTEXITCODE -ne 0) { throw "$cc failed with exit code $LASTEXITCODE" }
        Write-Host "Built $exe2" -ForegroundColor Green
        # 端到端实时程序（面捕 → 动画 → 板卡 → GDI 窗口）；-Mock 时用模拟后端，不要板卡。
        $live = Join-Path $out $(if ($Mock) { 'sru_live_mock.exe' } else { 'sru_live.exe' })
        $lb = @(if ($Mock) { 'bar_mock.c' } else { 'bar_windows.c'; '-lsetupapi' })
        & $cc -O2 -mavx2 -Wall -Wextra -std=c11 -static -o $live sru_live.c shot_json.c @rt @lb -lws2_32 -lgdi32 -luser32
        if ($LASTEXITCODE -ne 0) { throw "$cc failed with exit code $LASTEXITCODE" }
        Write-Host "Built $live" -ForegroundColor Green
        return
    }
    # Core, capability modules, one backend. Keep in sync with Makefile.
    $src = @('fpga1768.c', 'core.c', 'profile.c',
             'cap_temp.c', 'cap_pr.c', 'cap_sru.c', 'cap_dma.c',
             'sha256.c', $backend)
    $linkLibs = @()
    if (-not $Mock) { $linkLibs += '-lsetupapi' }
    & $cc -O2 -Wall -Wextra -std=c99 -static -o $exe @src @linkLibs
    if ($LASTEXITCODE -ne 0) { throw "$cc failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
    $env:Path = $oldPath
}
Write-Host "Built $exe" -ForegroundColor Green
