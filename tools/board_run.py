#!/usr/bin/env python
"""上板运行渲染核心：把仿真用例打包成运行包，并通过主机工具在板卡上回放。

两个子命令：

    python -m tools.board_run export core_teapot_l2 tmp/board_run/core_teapot_l2
    python -m tools.board_run run tmp/board_run/core_teapot_l2 [--host EXE] [--mock]

`export` 直接调用 `tools.rtl.cases_core` 的导出函数（不复制场景代码），把一个
`LANES = 2`、只有一帧的用例变成运行包：

| 文件 | 内容 |
|---|---|
| `ops.bin` | 寄存器口操作序列，每条 24 字节小端：op / 字地址 / 写值 / 期望 / 掩码 / 参数 |
| `regionNNN.bin` | A 路 DDR 要预装的一个连续区域（每个 512 位字 64 字节小端） |
| `regnames.txt` | 字地址 → 寄存器名（`core-ops` 打印用），来自 `sru/board/coreregs.py` |
| `expect_frame.bin` | 1 920 000 字节，A 路帧缓冲的字节序（与 `sru ddr-read` 读回一致） |
| `manifest.json` | 用例名、LANES、FB_BASE 的字 / 字节地址、帧几何、区域表、git 提交、来源说明 |

op 码与 `rtl/tb/top/tb_core.sv` 相同：

    0 写；1 读并比较（掩码为 0 时只读不比较）；2 等完成；3 延时；4 导出；5 打印统计

`run` 依次执行：`sru status`（两路 DDR 校准、核心不在复位）→ 每个区域
`sru ddr-write a` → `sru core-reset on` / `off`（清掉上一帧留下的 `STATUS.done`，
op 序列开头按复位后的空闲状态检查 `STATUS == 0`）→ `sru core-ops` → `sru ddr-read a` 读回 1 920 000 字节 →
逐字节比较 → 存回读帧 / 差异图 PNG → 打印拍数与 150 MHz 下的帧率。

返回码：0 逐位一致；4 不一致；其它为错误。`--dry-run` 只打印命令。

`--mock` 使用模拟后端（`sru_host_mock.exe`）：给所有子进程设
`SRU_MOCK_CORE=render`，并让 `core-ops` 把 `expect_frame.bin` 当成核心画出的帧
（`SRU_MOCK_CORE_FRAME`，已在环境里设置时不覆盖）。这样整条流程不用板卡也能跑通。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from sru.board import coreregs  # noqa: E402

WIDTH, HEIGHT = 800, 600
FRAME_BYTES = WIDTH * HEIGHT * 4
FRAME_WORDS = FRAME_BYTES // 64
PIXEL_BYTES = 4
CLK_HZ = 150_000_000
PACKAGE_FORMAT = "sru-board-run-1"
OPS_RECORD = 24
DEFAULT_TIMEOUT_S = 60.0

# op 码（与 tb_core.sv 的 localparam 相同）。
OP_WRITE, OP_READ, OP_WAIT, OP_DELAY, OP_DUMP, OP_PRINT = range(6)
OP_NAMES = ("write", "read", "wait", "delay", "dump", "print")


class BoardRunError(Exception):
    """带返回码的错误（2 用法 / 3 状态或设备 / 6 超时）。"""

    def __init__(self, message: str, code: int = 3) -> None:
        super().__init__(message)
        self.code = code


# --------------------------------------------------------------------------- 小工具

def _git_commit() -> tuple[str, bool]:
    try:
        head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                              check=True, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
            check=True, capture_output=True, text=True).stdout.strip())
        return head, dirty
    except (OSError, subprocess.CalledProcessError):
        return "", False


def _clean_generated(out: Path) -> None:
    for name in ("ops.bin", "expect_frame.bin", "manifest.json", "regnames.txt"):
        (out / name).unlink(missing_ok=True)
    for old in out.glob("region[0-9][0-9][0-9].bin"):
        old.unlink()


def _write_words(path: Path, words) -> int:
    """把 512 位整数序列写成每个 64 字节小端，返回字节数。"""
    buf = bytearray()
    for v in words:
        buf += int(v).to_bytes(64, "little")
    path.write_bytes(bytes(buf))
    return len(buf)


def _group_regions(addrs, data) -> list[dict]:
    """mem 流 → 连续区域列表。返回 [{word_addr, words, path}]（path 稍后填）。"""
    addrs = [int(a) for a in np.asarray(addrs, dtype=np.int64).reshape(-1)]
    data = [int(v) for v in np.asarray(data, dtype=object).reshape(-1)]
    if len(addrs) != len(data):
        raise ValueError(f"mem 流的地址 {len(addrs)} 条、数据 {len(data)} 条")
    regions: list[dict] = []
    cur: dict | None = None
    for a, v in zip(addrs, data):
        if cur is None or a != cur["word_addr"] + cur["words"]:
            if cur is not None:
                regions.append(cur)
            cur = {"word_addr": a, "words": 0, "values": []}
        cur["values"].append(v)
        cur["words"] += 1
    if cur is not None:
        regions.append(cur)
    return regions


def _write_regnames(path: Path) -> None:
    lines = [f"{coreregs.addr(r.name)} {r.name}" for r in coreregs.REGS]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_ops(path: Path, ops_cols: dict) -> int:
    keys = ("op", "addr", "wdata", "exp", "mask")
    cols = {k: np.asarray(ops_cols[k], dtype=np.int64).reshape(-1) for k in keys}
    n = len(cols["op"])
    if any(len(v) != n for v in cols.values()):
        raise ValueError("op 流的各列长度不一致")
    with path.open("wb") as f:
        for i in range(n):
            op = int(cols["op"][i])
            addr = int(cols["addr"][i])
            if op not in range(6):
                raise ValueError(f"第 {i} 条 op 的码 {op} 不在 0..5")
            if not 0 <= addr < 1024:
                raise ValueError(f"第 {i} 条 op 的字地址 {addr} 超出 10 位")
            # op / 字地址 / 写值 / 期望 / 掩码 / 参数（参数留给以后，当前为 0）。
            f.write(struct.pack("<6I", op, addr,
                                int(cols["wdata"][i]) & 0xFFFFFFFF,
                                int(cols["exp"][i]) & 0xFFFFFFFF,
                                int(cols["mask"][i]) & 0xFFFFFFFF, 0))
    return n


# --------------------------------------------------------------------------- export

def export_package(case_name: str, out_dir: Path, n: int | None = None) -> dict:
    """导出一个运行包，返回 manifest 字典。"""
    import tools.rtl.cases_core  # noqa: F401  （注册核心用例）
    from tools.rtl.cases import CASES

    case = CASES.get(case_name)
    if case is None:
        raise BoardRunError(f"没有这个用例：{case_name}（看 python -m tools.rtl_sim --list）", 2)
    if case.top != "tb_core_l2":
        raise BoardRunError(
            f"{case_name} 的顶层是 {case.top}，不是 2 路核心（tb_core_l2）；"
            f"上板的比特流固定 LANES = 2", 2)

    params = {"n": case.default_n if n is None else int(n), "seed": 1}
    try:
        ins, exps = case.export(params)
    except (ValueError, FileNotFoundError) as exc:
        raise BoardRunError(f"导出 {case_name} 失败：{exc}", 2) from exc

    by_arg = {s.arg: s for s in ins}
    exp_by_arg = {s.arg: s for s in exps}
    for name in ("op", "mem"):
        if name not in by_arg:
            raise BoardRunError(f"{case_name} 的输入流里没有 {name}", 2)
    if "frame" not in exp_by_arg:
        raise BoardRunError(f"{case_name} 的期望流里没有 frame", 2)
    if len(exps) != 1:
        raise BoardRunError(f"{case_name} 有 {len(exps)} 个期望流，运行包只支持单帧", 2)

    op = by_arg["op"].columns
    mem = by_arg["mem"].columns
    frame = exp_by_arg["frame"].columns

    # LANES：从 op 流里读 LANES 的期望值取，必须是 2（板上的核心是 2 路）。
    lanes_addr = coreregs.addr("LANES")
    ops = np.asarray(op["op"], dtype=np.int64)
    addrs = np.asarray(op["addr"], dtype=np.int64)
    lanes_reads = np.asarray(op["exp"], dtype=np.int64)[
        (ops == OP_READ) & (addrs == lanes_addr)]
    if lanes_reads.size == 0:
        raise BoardRunError(f"{case_name} 的 op 流没有读 LANES", 2)
    lanes = int(lanes_reads[0])
    if lanes != 2:
        raise BoardRunError(f"{case_name} 的 LANES 是 {lanes}，板上是 2", 2)

    # FB_BASE：取 op 流里最后一次写 FB_BASE 的值，并核对期望帧的地址。
    fb_addr_reg = coreregs.addr("FB_BASE")
    fb_writes = np.asarray(op["wdata"], dtype=np.int64)[
        (ops == OP_WRITE) & (addrs == fb_addr_reg)]
    if fb_writes.size == 0:
        raise BoardRunError(f"{case_name} 的 op 流没有写 FB_BASE", 2)
    fb_base = int(fb_writes[-1])
    if not 0 <= fb_base < (1 << 25):
        raise BoardRunError(f"FB_BASE {fb_base:#x} 超出 25 位字地址", 2)

    exp_addr = np.asarray(frame["addr"], dtype=np.int64)
    exp_data = np.asarray(frame["data"], dtype=object).reshape(-1)
    if exp_addr.size != FRAME_WORDS or exp_data.size != FRAME_WORDS:
        raise BoardRunError(
            f"{case_name} 的期望帧 {exp_addr.size} / {exp_data.size} 个字，"
            f"应为 {FRAME_WORDS}", 2)
    if not np.array_equal(exp_addr, np.arange(fb_base, fb_base + FRAME_WORDS)):
        raise BoardRunError(
            f"{case_name} 的期望帧地址不是 FB_BASE={fb_base:#x} 起的连续 "
            f"{FRAME_WORDS} 个字", 2)

    out_dir.mkdir(parents=True, exist_ok=True)
    _clean_generated(out_dir)

    ops_count = _write_ops(out_dir / "ops.bin", op)
    _write_regnames(out_dir / "regnames.txt")

    regions = _group_regions(mem["addr"], mem["data"])
    region_meta = []
    for i, reg in enumerate(regions):
        path = out_dir / f"region{i:03d}.bin"
        nbytes = _write_words(path, reg["values"])
        if nbytes % 64:
            raise BoardRunError(f"区域 {i} 的字节数 {nbytes} 不是 64 的倍数", 2)
        region_meta.append({
            "file": path.name,
            "word_addr": int(reg["word_addr"]),
            "byte_addr": int(reg["word_addr"]) * 64,
            "words": int(reg["words"]),
            "bytes": nbytes,
        })
        del reg["values"]

    frame_bytes = _write_words(out_dir / "expect_frame.bin", exp_data)
    if frame_bytes != FRAME_BYTES:
        raise BoardRunError(f"期望帧 {frame_bytes} 字节，应为 {FRAME_BYTES}", 2)

    commit, dirty = _git_commit()
    manifest = {
        "format": PACKAGE_FORMAT,
        "case": case_name,
        "lanes": lanes,
        "clk_hz": CLK_HZ,
        "width": WIDTH,
        "height": HEIGHT,
        "fb_base_word": fb_base,
        "fb_base_byte": fb_base * 64,
        "frame_words": FRAME_WORDS,
        "frame_bytes": FRAME_BYTES,
        "ops": "ops.bin",
        "ops_record_bytes": OPS_RECORD,
        "ops_count": ops_count,
        "regnames": "regnames.txt",
        "expect_frame": "expect_frame.bin",
        "regions": region_meta,
        "git_commit": commit,
        "git_dirty": dirty,
        "golden_model": {
            "case_source": f"tools.rtl.cases_core.{case_name}（case.export）",
            "ops_source": by_arg["op"].source,
            "memory_source": by_arg["mem"].source,
            "frame_source": exp_by_arg["frame"].source,
            "dram_word_bytes": 64,
            "frame_byte_order": "512 位字小端；每像素 B, G, R, 0，行优先",
        },
        "generated_by": "tools/board_run.py export",
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"EXPORT case={case_name} dir={out_dir.as_posix()} lanes={lanes} "
          f"fb_byte=0x{fb_base * 64:X} ops={ops_count} "
          f"regions={len(region_meta)} frame_bytes={FRAME_BYTES}", flush=True)
    for reg in region_meta:
        print(f"  region {reg['file']}: word 0x{reg['word_addr']:X} "
              f"byte 0x{reg['byte_addr']:X}, {reg['words']} words / {reg['bytes']} B",
              flush=True)
    return manifest


# --------------------------------------------------------------------------- run

def _default_host(mock: bool) -> Path:
    exe = ("sru_host_mock.exe" if mock else "sru_host.exe") if os.name == "nt" else (
        "sru_host_mock" if mock else "sru_host")
    return REPO / "board" / "host" / "build" / exe


def _cmdline(cmd: list[str]) -> str:
    return subprocess.list2cmdline([str(c) for c in cmd])


def _run_cmd(cmd: list[str], env: dict, timeout: float, *, stream: bool = True):
    print(f"> {_cmdline(cmd)}", flush=True)
    p = subprocess.run([str(c) for c in cmd], cwd=str(REPO), env=env,
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=timeout)
    if stream and p.stdout:
        print(p.stdout, end="" if p.stdout.endswith("\n") else "\n", flush=True)
    if stream and p.stderr:
        print(p.stderr, end="" if p.stderr.endswith("\n") else "\n",
              file=sys.stderr, flush=True)
    return p


def _load_manifest(pkg: Path) -> dict:
    path = pkg / "manifest.json"
    if not path.is_file():
        raise BoardRunError(f"运行包里没有 {path}", 2)
    try:
        man = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BoardRunError(f"读不了 {path}：{exc}", 2) from exc
    if man.get("format") != PACKAGE_FORMAT:
        raise BoardRunError(f"{path} 的格式 {man.get('format')!r} 不是 {PACKAGE_FORMAT}", 2)
    if int(man.get("lanes", 0)) != 2:
        raise BoardRunError(f"运行包的 LANES = {man.get('lanes')}，板上是 2", 2)
    if int(man.get("frame_bytes", 0)) != FRAME_BYTES:
        raise BoardRunError(f"运行包的 frame_bytes = {man.get('frame_bytes')}，"
                            f"应为 {FRAME_BYTES}", 2)
    return man


def _check_status(text: str) -> None:
    """检查两路 DDR 校准成功、核心不在复位（与 `sru status` 的输出对应）。"""
    if text.count("cal ok 1") < 2:
        raise BoardRunError("DDR 没有两路都校准成功：\n" + text, 3)
    if re.search(r"cal fail 1", text):
        raise BoardRunError("有一路 DDR 校准失败：\n" + text, 3)
    m = re.search(r"CORE:\s+0x[0-9A-Fa-f]+\s+id 0x([0-9A-Fa-f]+),\s*"
                  r"PR freeze (\d+),\s*reset (\d+)", text)
    if not m:
        raise BoardRunError("`sru status` 的输出里找不到 CORE 行：\n" + text, 3)
    core_id = int(m.group(1), 16)
    if core_id != coreregs.CORE_ID:
        raise BoardRunError(
            f"CORE_STATUS 的核心标识是 0x{core_id:04X}，应为 0x{coreregs.CORE_ID:04X}"
            f"（比特流不对，或核心在复位）：\n{text}", 3)
    if int(m.group(2)):
        raise BoardRunError("核心被 PR 冻结（PR freeze = 1）：\n" + text, 3)
    if int(m.group(3)):
        raise BoardRunError("核心还在复位（reset = 1）：先执行 `sru core-reset off`：\n" + text, 3)
    if "DDR PLL:   UNLOCKED" in text or "DDR PLL:   unlocked" in text:
        raise BoardRunError("DDR 锁相环未锁定：\n" + text, 3)


def _parse_core_stat(stdout: str) -> tuple[dict, str]:
    stats: dict[str, str] = {}
    line = ""
    for raw in stdout.splitlines():
        s = raw.strip()
        if s.startswith("CORE_STAT "):
            line = s
            for tok in s[len("CORE_STAT "):].split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    stats[k.lower()] = v
    return stats, line


def _frame_report(expect: bytes, got: bytes) -> tuple[int, int, int, int, int]:
    """返回 (不同像素数, 第一个像素 x, y, 第一个不同字节偏移, 不同字节数)。"""
    if len(expect) != FRAME_BYTES or len(got) != FRAME_BYTES:
        raise BoardRunError(f"帧字节数 {len(got)} / 期望 {len(expect)}，"
                            f"应为 {FRAME_BYTES}", 3)
    a = np.frombuffer(expect, dtype=np.uint8).reshape(HEIGHT, WIDTH, PIXEL_BYTES)
    b = np.frombuffer(got, dtype=np.uint8).reshape(HEIGHT, WIDTH, PIXEL_BYTES)
    diff = a != b
    pix = np.any(diff, axis=2)
    count = int(np.count_nonzero(pix))
    if count == 0:
        return 0, -1, -1, -1, 0
    y, x = (int(v) for v in np.argwhere(pix)[0])
    byte_off = int(np.flatnonzero(diff.reshape(-1))[0])
    return count, x, y, byte_off, int(np.count_nonzero(diff))


def _save_pngs(out_dir: Path, got: bytes, expect: bytes) -> tuple[Path, Path]:
    from PIL import Image

    from sru.core import framebuf

    got_rgb = framebuf.unpack_frame(got, WIDTH, HEIGHT)
    frame_png = out_dir / "frame.png"
    Image.fromarray(got_rgb, mode="RGB").save(frame_png)

    exp_rgb = framebuf.unpack_frame(expect, WIDTH, HEIGHT)
    diff = np.any(got_rgb != exp_rgb, axis=2)
    img = (got_rgb.astype(np.uint16) // 4).astype(np.uint8)
    img[diff] = np.array([255, 0, 0], dtype=np.uint8)
    diff_png = out_dir / "diff.png"
    Image.fromarray(img, mode="RGB").save(diff_png)
    return frame_png, diff_png


def run_package(pkg: Path, *, host: Path | None = None, mock: bool = False,
                dry_run: bool = False, out_dir: Path | None = None,
                timeout: float = DEFAULT_TIMEOUT_S) -> int:
    man = _load_manifest(pkg)
    case = str(man.get("case", pkg.name))
    exe = Path(host) if host else _default_host(mock)
    out_dir = out_dir or (REPO / "tmp" / "board_run" / case)
    ops_path = pkg / str(man.get("ops", "ops.bin"))
    frame_path = pkg / str(man.get("expect_frame", "expect_frame.bin"))
    fb_byte = int(man["fb_base_byte"])
    regions = list(man.get("regions", []))

    for reg in regions:
        f = pkg / reg["file"]
        if not dry_run and not f.is_file():
            raise BoardRunError(f"缺少区域文件 {f}", 2)
    if not dry_run and not ops_path.is_file():
        raise BoardRunError(f"缺少 op 文件 {ops_path}", 2)
    if not dry_run and not frame_path.is_file():
        raise BoardRunError(f"缺少期望帧 {frame_path}", 2)

    env = os.environ.copy()
    if mock:
        # 模拟后端：状态里报 2 路渲染核心；DDR 内容跨进程保存在一个文件里。
        env["SRU_MOCK_CORE"] = "render"
        if "SRU_MOCK_DDR" not in env:
            ddr = REPO / "tmp" / "board_run" / f"{case}_ddr.bin"
            ddr.parent.mkdir(parents=True, exist_ok=True)
            ddr.unlink(missing_ok=True)
            env["SRU_MOCK_DDR"] = str(ddr)

    status_cmd = [str(exe), "sru", "status"]
    region_cmds = [
        [str(exe), "sru", "ddr-write", "a", str(reg["byte_addr"]),
         str(pkg / reg["file"])]
        for reg in regions
    ]
    # 核心复位脉冲：板卡上核心不会在两次运行之间自己复位，上一帧的 done 位一直留着，
    # 连着跑第二个运行包时 op 序列开头的 `STATUS == 0` 检查会误报不一致。复位只动核心，
    # 不清 DDR，所以放在区域写完之后、core-ops 之前。
    reset_cmds = [[str(exe), "sru", "core-reset", "on"],
                  [str(exe), "sru", "core-reset", "off"]]
    core_env = env.copy()
    if mock:
        core_env["SRU_MOCK_CORE_FRAME"] = env.get(
            "SRU_MOCK_CORE_FRAME", str(frame_path))
    core_cmd = [str(exe), "sru", "core-ops", str(ops_path),
                "--timeout", f"{timeout:g}"]
    readback = out_dir / "frame.bin"
    read_cmd = [str(exe), "sru", "ddr-read", "a", str(fb_byte),
                str(FRAME_BYTES), str(readback)]

    if dry_run:
        if mock:
            print(f"[dry-run] env SRU_MOCK_CORE=render "
                  f"SRU_MOCK_DDR={env.get('SRU_MOCK_DDR')}")
            print(f"[dry-run] core-ops env SRU_MOCK_CORE_FRAME="
                  f"{core_env.get('SRU_MOCK_CORE_FRAME')}")
        for cmd in [status_cmd, *region_cmds, *reset_cmds, core_cmd, read_cmd]:
            print(f"[dry-run] {_cmdline(cmd)}")
        print(f"[dry-run] frame out: {readback.as_posix()} "
              f"({FRAME_BYTES} bytes), compare with {frame_path.as_posix()}")
        return 0

    if not exe.is_file():
        raise BoardRunError(f"找不到主机工具 {exe}（先运行 board/host/build.ps1）", 2)

    p = _run_cmd(status_cmd, env, timeout=max(timeout, 30.0))
    if p.returncode != 0:
        raise BoardRunError(f"`sru status` 返回 {p.returncode}", 3)
    _check_status(p.stdout)

    for cmd, reg in zip(region_cmds, regions):
        p = _run_cmd(cmd, env, timeout=max(timeout, 60.0))
        if p.returncode != 0:
            raise BoardRunError(f"写 A 路区域 {reg['file']} 失败"
                                f"（返回 {p.returncode}）", 3)

    for cmd in reset_cmds:
        p = _run_cmd(cmd, env, timeout=max(timeout, 30.0))
        if p.returncode != 0:
            raise BoardRunError(f"`{' '.join(cmd[1:])}` 返回 {p.returncode}", 3)

    p = _run_cmd(core_cmd, core_env, timeout=timeout + 30.0)
    # 寄存器读回不一致（返回 4）时帧已经画完，照样读回比对，最后再按 4 返回：
    # 只看寄存器就停会把「帧对、某个错误位误报」和「帧错」混在一起。
    reg_mismatch = p.returncode == 4
    if p.returncode != 0 and not reg_mismatch:
        raise BoardRunError(f"`sru core-ops` 返回 {p.returncode}",
                            6 if p.returncode == 6 else 3)
    if reg_mismatch:
        print("CORE_OPS: 寄存器读回不一致（继续读回帧比对，最后返回 4）",
              file=sys.stderr, flush=True)
    stats, _ = _parse_core_stat(p.stdout)

    out_dir.mkdir(parents=True, exist_ok=True)
    p = _run_cmd(read_cmd, env, timeout=max(timeout, 120.0))
    if p.returncode != 0:
        raise BoardRunError(f"`sru ddr-read` 返回 {p.returncode}", 3)
    got = readback.read_bytes()
    expect = frame_path.read_bytes()
    count, x, y, byte_off, nbytes = _frame_report(expect, got)
    frame_png, diff_png = _save_pngs(out_dir, got, expect)

    def _num(key: str):
        try:
            return int(stats[key])
        except (KeyError, ValueError):
            return None

    fc = _num("frame_cycles")
    if fc:
        ms = fc / CLK_HZ * 1e3
        print(f"CYCLES: frame={fc} ({ms:.3f} ms at {CLK_HZ // 1_000_000} MHz), "
              f"{CLK_HZ / fc:.2f} fps", flush=True)
    for key in ("clear_cycles", "render_cycles", "shade_cycles"):
        v = _num(key)
        if v is not None:
            print(f"CYCLES: {key}={v}", flush=True)
    for key in ("stat_quads", "a_rd_cmds", "a_wr_cmds", "b_rd_cmds", "b_wr_cmds"):
        v = _num(key)
        if v is not None:
            print(f"STAT: {key}={v}", flush=True)

    if count:
        first_pixel = byte_off // PIXEL_BYTES
        print(f"FRAME: FIRST DIFFERENCE at pixel ({x}, {y}), byte offset 0x{byte_off:X} "
              f"(pixel index {first_pixel}), {nbytes} differing bytes / "
              f"{count} differing pixels", flush=True)
        print(f"FRAME: readback {readback.as_posix()}, frame {frame_png.as_posix()}, "
              f"diff {diff_png.as_posix()}", flush=True)
        return 4

    print(f"FRAME: MATCH ({FRAME_BYTES} bytes identical)", flush=True)
    print(f"FRAME: readback {readback.as_posix()}, frame {frame_png.as_posix()}, "
          f"diff {diff_png.as_posix()}", flush=True)
    if reg_mismatch:
        print("RESULT: 帧逐位一致，但寄存器读回有不一致（见上面的 CORE_MISMATCH），返回 4",
              flush=True)
        return 4
    return 0


# --------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m tools.board_run",
        description="导出 / 回放渲染核心的运行包（上板或模拟后端）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("export", help="导出一个运行包")
    e.add_argument("case", help="用例名（core_teapot_l2 / core_upper_n600_l2）")
    e.add_argument("dir", type=Path, help="输出目录")
    e.add_argument("--n", type=int, default=None, help="面片数（默认取用例的默认值）")

    r = sub.add_parser("run", help="回放一个运行包并逐位比较帧")
    r.add_argument("pkg", type=Path, help="运行包目录")
    r.add_argument("--host", type=Path, default=None, help="sru_host 可执行文件")
    r.add_argument("--mock", action="store_true", help="使用模拟后端（不访问板卡）")
    r.add_argument("--dry-run", action="store_true", help="只打印要执行的命令")
    r.add_argument("--out", type=Path, default=None,
                   help="回读帧与 PNG 的输出目录（默认 tmp/board_run/<用例>）")
    r.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S,
                   help=f"core-ops 每次等完成的超时秒数（默认 {DEFAULT_TIMEOUT_S:g}）")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "export":
            export_package(args.case, args.dir, n=args.n)
            return 0
        if args.timeout <= 0:
            raise BoardRunError("--timeout 必须为正", 2)
        return run_package(args.pkg, host=args.host, mock=args.mock,
                           dry_run=args.dry_run, out_dir=args.out,
                           timeout=args.timeout)
    except BoardRunError as exc:
        print(f"board_run: {exc}", file=sys.stderr)
        return exc.code
    except subprocess.TimeoutExpired as exc:
        print(f"board_run: 命令超时：{exc}", file=sys.stderr)
        return 6


if __name__ == "__main__":
    raise SystemExit(main())
