#!/usr/bin/env python
"""Questa 2024.1 的批处理入口：找安装目录、串行等待、调 vlib/vlog/vsim。

仿真器由用户安装维护，本模块不安装、不升级，也不碰许可证文件和安装目录里的任何东西。
这台机器上别的项目也在用 Questa，而许可证能否同时跑多个仿真没有确认过，所以一律串行：
先用 `tmp/questa.lock` 挡住自己这边的并发，再等到机器上没有别人的 Questa 进程才启动。

只用标准库：`tasklist` 列进程，`subprocess` 跑工具，日志按字节写进文件。
"""

from __future__ import annotations

import contextlib
import csv
import io
import os
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# 允许写盘符的唯一例外：Questa 的默认安装路径（另一处是许可证文件路径）。
DEFAULT_QUESTA_BIN = Path("D:/questasim64_2024.1/win64")
LICENSE_CANDIDATES = [Path("C:/ProgramData/MentorGraphics/License/license.dat")]

TOOL_NAMES = {"vsim.exe", "vsimk.exe", "vlog.exe", "vopt.exe", "vlib.exe",
              "vcom.exe", "vish.exe"}


class QuestaBusy(RuntimeError):
    """等不到 Questa（锁被占或机器上还有别的 Questa 进程）。"""


def find_questa() -> Path | None:
    """按顺序找含 `vsim.exe` 的目录；找不到返回 None。"""
    candidates: list[Path] = []
    root = os.environ.get("QUESTA_ROOTDIR")
    if root:
        candidates.append(Path(root))
        candidates.append(Path(root) / "win64")
    candidates.append(DEFAULT_QUESTA_BIN)
    for cand in candidates:
        try:
            if (cand / "vsim.exe").is_file():
                return cand
        except OSError:
            continue
    return None


def questa_env() -> dict:
    """子进程用的环境变量：只补许可证变量，不改系统设置。"""
    env = dict(os.environ)
    if not env.get("SALT_LICENSE_SERVER") and not env.get("MGLS_LICENSE_FILE"):
        candidates = list(LICENSE_CANDIDATES)
        quest = find_questa()
        if quest is not None:
            candidates.append(quest.parent / "license.dat")
        for lic in candidates:
            try:
                if lic.is_file():
                    env["SALT_LICENSE_SERVER"] = lic.as_posix()
                    break
            except OSError:
                continue
    return env


def foreign_questa_running() -> list[str]:
    """机器上与 Questa 有关的进程名（不分大小写，去重、排序、小写）。"""
    try:
        proc = subprocess.run(["tasklist", "/FO", "CSV", "/NH"],
                              capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return []
    text = proc.stdout.decode("utf-8", errors="replace")
    names: set[str] = set()
    for row in csv.reader(io.StringIO(text)):
        if not row:
            continue
        name = row[0].strip()
        if name.lower() in TOOL_NAMES:
            names.add(name.lower())
    return sorted(names)


def _pid_running(pid: int) -> bool:
    """PID 是否还在运行（Windows：OpenProcess；其它平台退回 os.kill）。"""
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
            if not handle:
                return False
            kernel32.CloseHandle(handle)
            return True
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _read_lock_pid(lock: Path) -> int | None:
    try:
        text = lock.read_text(encoding="ascii", errors="replace").strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


class _WaitPrinter:
    """每 30 秒最多打印一行等待信息。"""

    def __init__(self) -> None:
        self.last = 0.0

    def note(self, msg: str) -> None:
        now = time.monotonic()
        if self.last == 0.0 or now - self.last >= 30.0:
            print(msg, flush=True)
            self.last = now


@contextlib.contextmanager
def questa_session(wait_s: int = 1800, poll_s: int = 5):
    """串行使用 Questa：先拿锁，再等别人的 Questa 进程退出。"""
    lock = REPO / "tmp" / "questa.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    printer = _WaitPrinter()
    deadline = time.monotonic() + max(0, int(wait_s))
    acquired = False
    try:
        while True:
            try:
                fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                pid = _read_lock_pid(lock)
                stale = False
                if pid is not None:
                    stale = not _pid_running(pid)
                else:
                    # 空/坏文件：可能是别人刚建还没写完，超过 60 秒才当过期锁。
                    try:
                        stale = time.time() - lock.stat().st_mtime > 60.0
                    except OSError:
                        stale = False
                if stale:
                    try:
                        lock.unlink()
                    except OSError:
                        pass
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise QuestaBusy("等不到 Questa 的锁（另一个仿真还占着）")
                printer.note(f"在等 Questa：锁文件 {lock.as_posix()} 被占用")
                time.sleep(min(poll_s, remaining))
                continue
            else:
                os.write(fd, f"{os.getpid()}\n".encode("ascii"))
                os.close(fd)
                acquired = True
                break

        while True:
            procs = foreign_questa_running()
            if not procs:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise QuestaBusy(f"在等 Questa：{', '.join(procs)}")
            printer.note(f"在等 Questa：{', '.join(procs)}")
            time.sleep(min(poll_s, remaining))

        yield
    finally:
        if acquired:
            try:
                lock.unlink()
            except OSError:
                pass


def run_tool(exe_name: str, args: list[str], cwd, log_path,
             timeout_s: int = 3600) -> int:
    """运行 `<questa>/<exe_name>`，stdout+stderr 合并按字节写进 log_path。"""
    quest = find_questa()
    if quest is None:
        raise QuestaBusy("找不到 Questa（vsim.exe）")
    exe = quest / exe_name
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(exe)] + [str(a) for a in args]
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=log,
                                stderr=subprocess.STDOUT, env=questa_env())
        try:
            return proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
            return 124


def tail(log_path, lines: int = 30) -> str:
    """日志末尾若干行（解码失败不抛异常）。"""
    try:
        text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"（读不到日志 {log_path}：{exc}）"
    return "\n".join(text.splitlines()[-lines:])
