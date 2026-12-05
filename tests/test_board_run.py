"""上板运行包的导出与回放测试（全部用模拟后端，不访问板卡）。

- `tools/board_run.py export` 直接调用 `tools.rtl.cases_core` 的导出函数，
  这里检查包里的文件、字节数、op 记录与 manifest；
- 编译 `board/host/` 的模拟后端（`bar_mock.c`），检查 `sru core-ops` 的
  写 / 读比较 / 等完成 / 超时路径；
- 用模拟后端把 `core_teapot_l2` 的期望帧当成「核心画出的帧」，把整条
  `status → ddr-write → core-ops → ddr-read → 逐字节比较` 跑通；
- 改一个字节后必须返回 4 并报出正确的像素坐标；注入 `core-hang` 时必须
  很快返回非 0（不能挂起）。
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from tools.board_run import FRAME_BYTES, OPS_RECORD, export_package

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

    out = tmp_path_factory.mktemp("board_run_host") / (
        "sru_host_mock.exe" if os.name == "nt" else "sru_host_mock")
    cmd = [gcc, "-O2", "-Wall", "-Wextra", "-std=c99"]
    if os.name == "nt":
        cmd.append("-static")
    cmd += ["-o", str(out)] + [str(HOST / s) for s in SOURCES]
    env = os.environ.copy()
    env["PATH"] = str(Path(gcc).parent) + os.pathsep + env.get("PATH", "")
    proc = subprocess.run(cmd, cwd=HOST, env=env, capture_output=True, text=True,
                          timeout=120)
    assert proc.returncode == 0, (
        f"编译 board/host 失败（{gcc}）：\n{proc.stdout}\n{proc.stderr}")
    assert "warning:" not in proc.stderr, f"编译有警告：\n{proc.stderr}"
    return out


@pytest.fixture(scope="session")
def run_pkg(tmp_path_factory) -> Path:
    """导出一次 `core_teapot_l2`（约 2–3 s），整个测试会话共享。"""
    out = tmp_path_factory.mktemp("board_run_pkg")
    export_package("core_teapot_l2", out)
    return out


def _env(ddr: Path, *, core_frame: Path | None = None,
         inject: str | None = None) -> dict:
    env = os.environ.copy()
    env["FPGA1768_PROFILES"] = str(PROFILES)
    env["SRU_MOCK_DDR"] = str(ddr)
    env["SRU_MOCK_CORE"] = "render"
    env.pop("SRU_MOCK_INJECT", None)
    env.pop("SRU_MOCK_CORE_FRAME", None)
    if core_frame is not None:
        env["SRU_MOCK_CORE_FRAME"] = str(core_frame)
    if inject:
        env["SRU_MOCK_INJECT"] = inject
    return env


def _run(exe: Path, args: list[str], env: dict, timeout: float = 60.0):
    return subprocess.run([str(exe), *args], cwd=ROOT, env=env,
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout)


def _write_ops(path: Path, recs: list[tuple[int, int, int, int, int]],
               names: dict[int, str] | None = None) -> None:
    with path.open("wb") as f:
        for op, addr, wdata, exp, mask in recs:
            f.write(struct.pack("<6I", op, addr, wdata, exp, mask, 0))
    if names:
        (path.parent / "regnames.txt").write_text(
            "".join(f"{a} {n}\n" for a, n in names.items()), encoding="utf-8")


# op 码（与 tb_core.sv / tools/board_run.py 相同）。
OP_WRITE, OP_READ, OP_WAIT, OP_DELAY, OP_DUMP, OP_PRINT = range(6)


def test_export_package_structure(run_pkg):
    import json

    man = json.loads((run_pkg / "manifest.json").read_text(encoding="utf-8"))
    assert man["format"] == "sru-board-run-1"
    assert man["case"] == "core_teapot_l2"
    assert man["lanes"] == 2
    assert man["width"] == 800 and man["height"] == 600
    assert man["frame_words"] == 30000
    assert man["frame_bytes"] == FRAME_BYTES == 1_920_000
    assert man["fb_base_word"] == 0x40_0000
    assert man["fb_base_byte"] == 0x1000_0000
    assert man["ops_record_bytes"] == OPS_RECORD
    assert man["git_commit"]

    ops = (run_pkg / man["ops"]).read_bytes()
    assert len(ops) == man["ops_count"] * OPS_RECORD
    frame = (run_pkg / man["expect_frame"]).read_bytes()
    assert len(frame) == FRAME_BYTES
    assert (run_pkg / man["regnames"]).is_file()

    assert man["regions"], "运行包至少要有一个预装区域"
    for reg in man["regions"]:
        data = (run_pkg / reg["file"]).read_bytes()
        assert reg["bytes"] == len(data)
        assert reg["bytes"] == reg["words"] * 64
        assert reg["byte_addr"] == reg["word_addr"] * 64

    # op 记录是 C 端读的定长小端格式；LANES 的读回期望必须是 2。
    lanes = None
    for i in range(man["ops_count"]):
        op, addr, _wdata, exp, mask, _arg = struct.unpack_from(
            "<6I", ops, i * OPS_RECORD)
        if op == OP_READ and addr == 4:          # LANES 的字地址
            lanes = exp & mask
    assert lanes == 2


def test_core_ops_write_read_wait(mock_exe, tmp_path):
    ops = tmp_path / "ops.bin"
    names = {0: "ID", 4: "LANES", 44: "SHADE_BG", 2: "STATUS"}
    _write_ops(ops, [
        (OP_READ, 0, 0, 0x00015301, 0xFFFFFFFF),
        (OP_READ, 4, 0, 2, 0xFFFFFFFF),
        (OP_WRITE, 44, 235, 0, 0),
        (OP_READ, 44, 0, 235, 0xFFFFFFFF),
        (OP_WRITE, 1, 1, 0, 0),                 # CTRL[0] 启动
        (OP_WAIT, 0, 1000, 0, 0),
        (OP_READ, 2, 0, 2, 0xFFFF),             # STATUS done = 1
        (OP_READ, 2, 0, 0, 0),                  # read_any，供打印
        (OP_READ, 44, 0, 0, 0),                 # read_any，供打印
        (OP_PRINT, 0, 0, 0, 0),
    ], names)
    p = _run(mock_exe, ["sru", "core-ops", str(ops), "--timeout", "2"],
             _env(tmp_path / "ddr.bin"))
    assert p.returncode == 0, p.stdout + p.stderr
    assert "mismatches=0" in p.stdout
    assert "CORE_STAT" in p.stdout
    assert "SHADE_BG=235" in p.stdout
    assert "STATUS=2" in p.stdout


def test_core_ops_mismatch(mock_exe, tmp_path):
    ops = tmp_path / "ops.bin"
    _write_ops(ops, [(OP_READ, 4, 0, 3, 0xFFFFFFFF)],
               {4: "LANES"})
    p = _run(mock_exe, ["sru", "core-ops", str(ops)],
             _env(tmp_path / "ddr.bin"))
    assert p.returncode == 4, p.stdout + p.stderr
    assert "CORE_MISMATCH" in p.stdout
    assert "LANES" in p.stdout
    assert "got=0x00000002" in p.stdout
    assert "exp=0x00000003" in p.stdout


def test_core_ops_timeout(mock_exe, tmp_path):
    ops = tmp_path / "ops.bin"
    _write_ops(ops, [(OP_WRITE, 1, 1, 0, 0), (OP_WAIT, 0, 0, 0, 0)])
    t0 = time.monotonic()
    p = _run(mock_exe, ["sru", "core-ops", str(ops), "--timeout", "0.2"],
             _env(tmp_path / "ddr.bin", inject="core-hang"), timeout=30)
    dt = time.monotonic() - t0
    assert p.returncode == 6, p.stdout + p.stderr
    assert "timeout" in p.stderr
    assert dt < 20.0, f"超时路径用了 {dt:.1f} s，没有很快返回"


def test_run_mock_matches(run_pkg, mock_exe, tmp_path):
    out = tmp_path / "out"
    p = _run(sys.executable, [
        "-m", "tools.board_run", "run", str(run_pkg), "--mock",
        "--host", str(mock_exe), "--out", str(out), "--timeout", "2",
    ], _env(tmp_path / "ddr.bin"), timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "FRAME: MATCH" in p.stdout
    assert "fps" in p.stdout
    for name in ("frame.png", "diff.png", "frame.bin"):
        assert (out / name).is_file()
    assert (out / "frame.bin").stat().st_size == FRAME_BYTES


def test_run_mock_reports_first_different_pixel(run_pkg, mock_exe, tmp_path):
    expect = bytearray((run_pkg / "expect_frame.bin").read_bytes())
    x, y = 321, 234
    expect[(y * 800 + x) * 4 + 1] ^= 0xFF
    bad = tmp_path / "bad_frame.bin"
    bad.write_bytes(bytes(expect))

    env = _env(tmp_path / "ddr.bin", core_frame=bad)
    p = _run(sys.executable, [
        "-m", "tools.board_run", "run", str(run_pkg), "--mock",
        "--host", str(mock_exe), "--out", str(tmp_path / "out"),
        "--timeout", "2",
    ], env, timeout=120)
    assert p.returncode == 4, p.stdout + p.stderr
    assert f"pixel ({x}, {y})" in p.stdout
    assert "1 differing pixels" in p.stdout
    assert (tmp_path / "out" / "diff.png").is_file()

    # 差异图里只有这个像素被标红。
    from PIL import Image

    img = np.asarray(Image.open(tmp_path / "out" / "diff.png").convert("RGB"))
    red = np.all(img == np.array([255, 0, 0], dtype=np.uint8), axis=2)
    assert int(red.sum()) == 1
    assert tuple(int(v) for v in np.argwhere(red)[0]) == (y, x)


def test_run_mock_core_hang_returns_nonzero(run_pkg, mock_exe, tmp_path):
    t0 = time.monotonic()
    p = _run(sys.executable, [
        "-m", "tools.board_run", "run", str(run_pkg), "--mock",
        "--host", str(mock_exe), "--out", str(tmp_path / "out"),
        "--timeout", "0.2",
    ], _env(tmp_path / "ddr.bin", inject="core-hang"), timeout=60)
    dt = time.monotonic() - t0
    assert p.returncode != 0, p.stdout + p.stderr
    assert dt < 30.0, f"核心不完成时用了 {dt:.1f} s"


def test_run_dry_run_prints_commands(run_pkg, mock_exe, tmp_path):
    out = tmp_path / "out"
    p = _run(sys.executable, [
        "-m", "tools.board_run", "run", str(run_pkg), "--mock", "--dry-run",
        "--host", str(mock_exe), "--out", str(out),
    ], _env(tmp_path / "ddr.bin"))
    assert p.returncode == 0, p.stdout + p.stderr
    assert p.stdout.count("[dry-run]") >= 5
    assert "core-ops" in p.stdout
    assert not out.exists()
    # 核心复位脉冲在区域写完之后、core-ops 之前（清掉上一帧留下的 STATUS.done）。
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("[dry-run] ")
             and " sru " in ln]
    subs = [ln.split(" sru ", 1)[1].split()[0:2] for ln in lines]
    i_on = subs.index(["core-reset", "on"])
    i_off = subs.index(["core-reset", "off"])
    i_ops = next(i for i, s in enumerate(subs) if s[0] == "core-ops")
    i_last_wr = max(i for i, s in enumerate(subs) if s[0] == "ddr-write")
    assert i_last_wr < i_on < i_off < i_ops
