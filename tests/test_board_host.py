"""board/host/ 主机工具的离线测试（模拟后端，不访问板卡）。

编译 `board/host/` 的 C 源码时使用 `bar_mock.c` 代替 `bar_windows.c` /
`bar_linux.c`，得到一个不碰 `/dev`、不碰驱动的可执行文件，然后用它跑
selftest、sru 命令、DMA 读写和测试核心。找不到 gcc 时整个文件跳过。

查找编译器的顺序：PATH 上的 gcc → 环境变量 `CC` → 常见的 MSYS2 位置。
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT / "board" / "host"
PROFILES = HOST / "profiles"

SOURCES = [
    "fpga1768.c",
    "core.c",
    "profile.c",
    "cap_temp.c",
    "cap_pr.c",
    "cap_sru.c",
    "cap_dma.c",
    "sha256.c",
    "bar_mock.c",
]
HEADERS = ["bar_access.h", "profile.h", "sha256.h", "tool.h"]


def _gcc_candidates():
    seen: set[str] = set()

    def add(path: str | None) -> None:
        if not path:
            return
        p = str(Path(path))
        if p not in seen:
            seen.add(p)

    add(shutil.which("gcc"))
    cc = os.environ.get("CC")
    if cc:
        add(cc if os.path.sep in cc or "/" in cc else shutil.which(cc))

    roots: list[Path] = []
    if os.environ.get("MSYS2_ROOT"):
        roots.append(Path(os.environ["MSYS2_ROOT"]))
    if os.environ.get("SystemDrive"):
        roots.append(Path(os.environ["SystemDrive"] + "/msys64"))
        roots.append(Path(os.environ["SystemDrive"] + "/tools/msys64"))
    roots.append(Path.home() / "msys64")
    for root in roots:
        for sub in ("ucrt64", "mingw64", "clang64"):
            add(str(root / sub / "bin" / "gcc.exe"))

    return [p for p in seen if Path(p).is_file()]


@pytest.fixture(scope="session")
def mock_exe(tmp_path_factory) -> Path:
    gcc = next((p for p in _gcc_candidates() if Path(p).is_file()), None)
    if not gcc:
        pytest.skip("找不到 gcc（PATH、$CC、MSYS2 的 ucrt64/mingw64/clang64 都没有）")

    out = tmp_path_factory.mktemp("board_host") / (
        "sru_host_mock.exe" if os.name == "nt" else "sru_host_mock"
    )
    cmd = [gcc, "-O2", "-Wall", "-Wextra", "-std=c99"]
    if os.name == "nt":
        cmd.append("-static")
    cmd += ["-o", str(out)] + [str(HOST / s) for s in SOURCES]
    env = os.environ.copy()
    # MSYS2 的 cc1.exe 会受 PATH 上其它工具（Anaconda、Quartus）的 DLL 影响，
    # 把编译器自己的目录放到最前面（与 build.ps1 相同）。
    env["PATH"] = str(Path(gcc).parent) + os.pathsep + env.get("PATH", "")
    proc = subprocess.run(cmd, cwd=HOST, env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, (
        f"编译 board/host 失败（{gcc}）：\n{proc.stdout}\n{proc.stderr}"
    )
    assert "warning:" not in proc.stderr, f"编译有警告：\n{proc.stderr}"
    return out


def run_mock(
    exe: Path,
    ddr: Path,
    args: list[str],
    *,
    inject: str | None = None,
    extra_env: dict[str, str] | None = None,
    timeout: float = 60.0,
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["FPGA1768_PROFILES"] = str(PROFILES)
    env["SRU_MOCK_DDR"] = str(ddr)
    env.pop("SRU_MOCK_INJECT", None)
    if inject:
        env["SRU_MOCK_INJECT"] = inject
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [str(exe), *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def _payload(n: int) -> bytes:
    return bytes((i * 7 + 3) & 0xFF for i in range(n))


def _expected_frame(seed: int) -> bytes:
    """按 sru/core/framebuf.py::pack_frame 的打包方式生成 800×600 期望帧。"""
    from sru.core.framebuf import pack_frame

    y, x = np.mgrid[0:600, 0:800]
    r = ((x & 0xFF) ^ (seed & 0xFF)).astype(np.uint8)
    g = ((y & 0xFF) ^ ((seed >> 8) & 0xFF)).astype(np.uint8)
    b = (
        (((x >> 8) & 3) << 6)
        | (((y >> 8) & 3) << 4)
        | ((((x >> 4) ^ (y >> 4)) & 1) * 0xF)
    ).astype(np.uint8)
    return pack_frame(np.stack([r, g, b], axis=-1))


def test_selftest_offline(mock_exe, tmp_path):
    p = run_mock(mock_exe, tmp_path / "ddr.bin", ["selftest"])
    assert p.returncode == 0, p.stdout + p.stderr
    assert 'sha256("abc"): ok' in p.stdout
    assert "profile sru_shell: ok" in p.stdout


def test_status(mock_exe, tmp_path):
    p = run_mock(mock_exe, tmp_path / "ddr.bin", ["sru", "status"])
    assert p.returncode == 0, p.stdout + p.stderr
    assert "ID 0x53525501" in p.stdout
    assert p.stdout.count("cal ok 1") == 2
    assert "DDR PLL:   locked" in p.stdout
    assert "id 0x5401" in p.stdout
    assert "DMA_ERR 0x00000000" in p.stdout


def test_ddr_write_read_verify(mock_exe, tmp_path):
    ddr = tmp_path / "ddr.bin"
    src = tmp_path / "in.bin"
    dst = tmp_path / "out.bin"
    data = _payload(1000)          # 不是 64 的倍数，ddr-write 要补 0
    src.write_bytes(data)

    p = run_mock(mock_exe, ddr, ["sru", "ddr-write", "a", "0x1000", str(src)])
    assert p.returncode == 0, p.stdout + p.stderr
    p = run_mock(mock_exe, ddr, ["sru", "ddr-read", "a", "0x1000", "1024", str(dst)])
    assert p.returncode == 0, p.stdout + p.stderr
    padded = data + b"\0" * (-len(data) % 64)
    assert dst.read_bytes() == padded

    p = run_mock(mock_exe, ddr, ["sru", "ddr-verify", "a", "0x1000", str(src)])
    assert p.returncode == 0, p.stdout + p.stderr
    assert "identical" in p.stdout


def test_ddr_verify_reports_first_difference(mock_exe, tmp_path):
    ddr = tmp_path / "ddr.bin"
    src = tmp_path / "in.bin"
    bad = tmp_path / "bad.bin"
    data = _payload(1000)
    src.write_bytes(data)
    bad.write_bytes(data[:-1] + b"\xAA")
    assert run_mock(mock_exe, ddr, ["sru", "ddr-write", "a", "0x1000", str(src)]).returncode == 0

    p = run_mock(mock_exe, ddr, ["sru", "ddr-verify", "a", "0x1000", str(bad)])
    assert p.returncode == 4, p.stdout + p.stderr
    assert "FIRST DIFFERENCE at byte 0x13E7" in p.stdout
    assert "expected 0xAA" in p.stdout


def test_ddr_write_large_file_splits(mock_exe, tmp_path):
    ddr = tmp_path / "ddr.bin"
    src = tmp_path / "large.bin"
    dst = tmp_path / "large_out.bin"
    # 3 个主机块 = 1 个状态块 + 2 个数据块（8 MiB），9 MiB 要走两趟。
    n = 9 * 1024 * 1024 + 123
    data = (bytes(range(256)) * (n // 256 + 1))[:n]
    src.write_bytes(data)
    env = {"SRU_MOCK_CHUNKS": "3"}

    p = run_mock(mock_exe, ddr, ["sru", "ddr-write", "a", "0x200000", str(src)], extra_env=env)
    assert p.returncode == 0, p.stdout + p.stderr
    p = run_mock(
        mock_exe,
        ddr,
        ["sru", "ddr-read", "a", "0x200000", str((n + 63) // 64 * 64), str(dst)],
        extra_env=env,
    )
    assert p.returncode == 0, p.stdout + p.stderr
    assert dst.read_bytes() == data + b"\0" * (-n % 64)


def test_ddr_fill(mock_exe, tmp_path):
    ddr = tmp_path / "ddr.bin"
    out = tmp_path / "fill.bin"
    p = run_mock(mock_exe, ddr, ["sru", "ddr-fill", "b", "0x2000", "256", "0xDEADBEEF"])
    assert p.returncode == 0, p.stdout + p.stderr
    p = run_mock(mock_exe, ddr, ["sru", "ddr-read", "b", "0x2000", "256", str(out)])
    assert p.returncode == 0, p.stdout + p.stderr
    assert out.read_bytes() == (0xDEADBEEF).to_bytes(4, "little") * 64


@pytest.mark.parametrize("test", ["rw", "be", "lat"])
def test_coretest(mock_exe, tmp_path, test):
    p = run_mock(
        mock_exe,
        tmp_path / "ddr.bin",
        ["sru", "coretest", test, "--count", "64", "--seed", "0x1234", "--addr", "4"],
    )
    assert p.returncode == 0, p.stdout + p.stderr
    assert "done 1, error 0" in p.stdout
    if test == "lat":
        assert "Latency:" in p.stdout
        assert "Histogram:" in p.stdout


def test_coretest_frame_matches_python(mock_exe, tmp_path):
    ddr = tmp_path / "ddr.bin"
    raw = tmp_path / "frame.bin"
    seed = 0x00C0FFEE

    p = run_mock(mock_exe, ddr, ["sru", "coretest", "frame", "--seed", hex(seed)])
    assert p.returncode == 0, p.stdout + p.stderr
    p = run_mock(
        mock_exe, ddr, ["sru", "frame-check", "0", hex(seed), "--save", str(raw)]
    )
    assert p.returncode == 0, p.stdout + p.stderr
    assert "MATCH" in p.stdout
    got = raw.read_bytes()
    assert len(got) == 1_920_000
    assert got == _expected_frame(seed)


def test_frame_check_reports_mismatch(mock_exe, tmp_path):
    ddr = tmp_path / "ddr.bin"
    p = run_mock(mock_exe, ddr, ["sru", "coretest", "frame", "--seed", "0x11"])
    assert p.returncode == 0, p.stdout + p.stderr
    p = run_mock(mock_exe, ddr, ["sru", "frame-check", "0", "0x22"])
    assert p.returncode == 4, p.stdout + p.stderr
    assert "FIRST DIFFERENCE" in p.stdout


def test_coretest_error_is_nonzero(mock_exe, tmp_path):
    p = run_mock(
        mock_exe,
        tmp_path / "ddr.bin",
        ["sru", "coretest", "rw", "--count", "16"],
        inject="coretest-error",
    )
    assert p.returncode == 4, p.stdout + p.stderr
    assert "data error" in p.stderr
    assert "ERR_EXP" in p.stdout


def test_coretest_timeout_is_nonzero(mock_exe, tmp_path):
    p = run_mock(
        mock_exe,
        tmp_path / "ddr.bin",
        ["sru", "coretest", "rw", "--count", "16", "--timeout", "0.2"],
        inject="coretest-hang",
    )
    assert p.returncode == 6, p.stdout + p.stderr
    assert "timeout" in p.stderr


def test_ddr_verify_injected_corruption(mock_exe, tmp_path):
    ddr = tmp_path / "ddr.bin"
    src = tmp_path / "in.bin"
    src.write_bytes(_payload(512))
    assert run_mock(mock_exe, ddr, ["sru", "ddr-write", "a", "0x3000", str(src)]).returncode == 0

    p = run_mock(
        mock_exe, ddr, ["sru", "ddr-verify", "a", "0x3000", str(src)], inject="d2h-corrupt"
    )
    assert p.returncode == 4, p.stdout + p.stderr
    assert "FIRST DIFFERENCE" in p.stdout


def test_load_pr_uses_configured_base(mock_exe, tmp_path):
    # PR 控制器在 0x2000；模拟后端写 1 后报 IN_PROGRESS，写完数据后报 SUCCESS。
    rbf = tmp_path / "test.rbf"
    rbf.write_bytes(bytes((i * 3) & 0xFF for i in range(64)))
    p = run_mock(mock_exe, tmp_path / "ddr.bin", ["load-pr", str(rbf)])
    assert p.returncode == 0, p.stdout + p.stderr
    assert "status 5 SUCCESS" in p.stdout
    assert "Core:    ok" in p.stdout


def test_core_reset(mock_exe, tmp_path):
    ddr = tmp_path / "ddr.bin"
    p = run_mock(mock_exe, ddr, ["sru", "core-reset", "on"])
    assert p.returncode == 0, p.stdout + p.stderr
    assert "held in reset" in p.stdout
    p = run_mock(mock_exe, ddr, ["sru", "core-reset", "off"])
    assert p.returncode == 0, p.stdout + p.stderr
    assert "released" in p.stdout
