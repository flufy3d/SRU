#!/usr/bin/env python
"""RTL 仿真入口：导出向量 → vlog 编译 → vsim -c 仿真 → 逐位比较。

    python -m tools.rtl_sim stream_reg [--n N] [--seed S] [--bp PCT] [--wait SEC]
                                       [--corrupt] [--no-sim] [--list]

退出码：0 = 逐位一致；1 = 比较不一致（条数不同也算）；2 = 工具问题（找不到 Questa、
编译错误、仿真报错或超时、等仿真器超时）。向量与日志都写在 `rtl/vec/<用例名>/`
（已忽略，不进仓库），工作目录里只留 `*.bin` / `*.json` / `*.svh` / 日志。
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from tools.rtl import questa as Q  # noqa: E402
from tools.rtl import vec  # noqa: E402
from tools.rtl.cases import CASES, Case, Stream  # noqa: E402

WORK_ROOT = REPO / "rtl" / "vec"


def _p(path) -> str:
    """命令行里的路径一律正斜杠。"""
    return Path(path).as_posix()


def _report(name: str, status: str, records: int, seed: int, bp: int, code: int) -> int:
    print(f"RTL_SIM {name} {status} records={records} seed={seed} bp={bp}", flush=True)
    return code


def _export(case: Case, params: dict, work: Path) -> tuple[list[Stream], list[Stream]]:
    """写输入流、期望输出流与 `*_vec.svh`。"""
    ins, exps = case.export(params)
    for stream in ins:
        vec.write_vec(work / f"{stream.arg}.bin", stream.fields, stream.columns,
                      source=stream.source, params=params)
        vec.write_svh(work / f"{stream.arg}_vec.svh", stream.arg, stream.fields)
    for stream in exps:
        vec.write_vec(work / f"{stream.arg}.exp.bin", stream.fields, stream.columns,
                      source=stream.source, params=params)
        vec.write_svh(work / f"{stream.arg}_vec.svh", stream.arg, stream.fields)
    return ins, exps


def _compile_and_sim(case: Case, seed: int, bp: int, work: Path,
                     ins: list[Stream], exps: list[Stream]) -> int:
    """vlib / vlog / vsim，返回 0 或 2。调用者负责持有 questa_session。"""
    lib = work / "work"
    if lib.exists():
        shutil.rmtree(lib, ignore_errors=True)

    rc = Q.run_tool("vlib.exe", ["work"], work, work / "vlib.log")
    if rc != 0:
        print(f"vlib 退出码 {rc}，日志末尾：")
        print(Q.tail(work / "vlib.log"))
        return 2

    args = ["-sv", "-quiet", f"+incdir+{_p(work)}"]
    # 头文件：rtl/src 与 rtl/tb 下按子系统分的各个子目录
    for base in ("src", "tb"):
        for sub in sorted((REPO / "rtl" / base).iterdir()):
            if sub.is_dir():
                args.append(f"+incdir+{_p(sub)}")
    args += ["-work", "work"] + [_p(REPO / src) for src in case.sources]
    rc = Q.run_tool("vlog.exe", args, work, work / "vlog.log")
    if rc != 0:
        print(f"vlog 退出码 {rc}，日志末尾 30 行：")
        print(Q.tail(work / "vlog.log", 30))
        return 2
    print(f"编译：{len(case.sources)} 个文件 OK")

    sim_args = ["-c", "-quiet", "-work", "work", case.top,
                f"+seed={seed}", f"+bp={bp}"] + list(case.plusargs)
    for stream in ins:
        sim_args.append(f"+{stream.arg}={_p(work / (stream.arg + '.bin'))}")
    for stream in exps:
        sim_args.append(f"+{stream.arg}={_p(work / (stream.arg + '.out.bin'))}")
        count = len(stream.columns[stream.fields[0].name])
        sim_args.append(f"+{stream.arg}_n={count}")
    sim_args += ["-do", "run -all; quit -f"]

    rc = Q.run_tool("vsim.exe", sim_args, work, work / "vsim.log")
    try:
        text = (work / "vsim.log").read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    lines = text.splitlines()
    tb_done = [line.strip() for line in lines if line.strip().startswith("# TB_DONE")]

    problems: list[str] = []
    if rc != 0:
        problems.append(f"vsim 退出码 {rc}")
    if not tb_done:
        problems.append("日志里没有以 # TB_DONE 开头的行")
    for marker in ("TB_TIMEOUT", "VEC_SINK_X"):
        if any(marker in line for line in lines):
            problems.append(marker)
    if any(line.strip().startswith(("# ** Error", "# ** Fatal")) for line in lines):
        problems.append("vsim 报错")
    if problems:
        print("仿真失败：" + "；".join(problems))
        print("vsim.log 末尾 30 行：")
        print(Q.tail(work / "vsim.log", 30))
        return 2

    print("仿真：" + tb_done[0])
    return 0


def run_case(name: str, *, n: int | None = None, seed: int = 1, bp: int = 50,
             wait_s: int = 1800, corrupt: bool = False, sim: bool = True) -> int:
    """跑一个用例，返回退出码 0 / 1 / 2。"""
    case = CASES.get(name)
    if case is None:
        print(f"没有这个用例：{name}（用 --list 看现有用例）")
        return 2

    count = case.default_n if n is None else int(n)
    seed = int(seed)
    bp = int(bp)
    if count < 0:
        print(f"n 不能为负：{count}")
        return _report(name, "ERROR", 0, seed, bp, 2)
    if not 0 <= bp <= 100:
        print(f"bp 必须在 0..100：{bp}")
        return _report(name, "ERROR", count, seed, bp, 2)

    if sim and Q.find_questa() is None:
        print("找不到 Questa：设置 QUESTA_ROOTDIR，或把 2024.1 装在 D:/questasim64_2024.1。")
        return _report(name, "ERROR", count, seed, bp, 2)

    work = WORK_ROOT / name
    work.mkdir(parents=True, exist_ok=True)
    if sim:
        # 每次真跑仿真前清掉旧的输出；--no-sim 要保留上一次的输出来比较。
        for old in work.glob("*.out.bin"):
            old.unlink()

    params = {"n": count, "seed": seed}
    try:
        ins, exps = _export(case, params, work)
    except (ValueError, OSError) as exc:
        print(f"导出向量失败：{exc}")
        return _report(name, "ERROR", count, seed, bp, 2)

    records = len(exps[0].columns[exps[0].fields[0].name]) if exps else count

    if sim:
        try:
            with Q.questa_session(wait_s):
                rc = _compile_and_sim(case, seed, bp, work, ins, exps)
        except Q.QuestaBusy as exc:
            print(f"等不到 Questa：{exc}")
            return _report(name, "ERROR", records, seed, bp, 2)
        except OSError as exc:
            print(f"启动 Questa 工具失败：{exc}")
            return _report(name, "ERROR", records, seed, bp, 2)
        if rc != 0:
            return _report(name, "ERROR", records, seed, bp, 2)

    ok = True
    for stream in exps:
        out_path = work / f"{stream.arg}.out.bin"
        if not out_path.exists():
            print(f"没有仿真输出 {_p(out_path)}；--no-sim 要先用同一组参数跑过仿真。")
            return _report(name, "ERROR", records, seed, bp, 2)
        try:
            got = vec.read_raw(out_path, stream.fields)
        except ValueError as exc:
            print(f"读不了仿真输出 {_p(out_path)}：{exc}")
            return _report(name, "ERROR", records, seed, bp, 2)
        expected = {key: np.array(col, copy=True) for key, col in stream.columns.items()}
        if corrupt:
            first = stream.fields[0].name
            col = expected[first]
            idx = len(col) // 2
            if idx < len(col):
                col[idx] = int(col[idx]) ^ 1
        result = vec.compare(stream.fields, expected, got,
                             mode=stream.mode, key=stream.key)
        print(f"[{stream.arg}] {result.report()}")
        ok = ok and result.ok

    return _report(name, "PASS" if ok else "FAIL", records, seed, bp, 0 if ok else 1)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tools.rtl_sim",
        description="导出向量 → vlog 编译 → vsim 仿真 → 逐位比较。")
    parser.add_argument("case", nargs="?", help="用例名（--list 列出）")
    parser.add_argument("--n", type=int, default=None,
                        help="记录条数（缺省用用例的 default_n）")
    parser.add_argument("--seed", type=int, default=1, help="随机种子")
    parser.add_argument("--bp", type=int, default=50,
                        help="随机空拍 / 反压百分比 0..100")
    parser.add_argument("--wait", type=int, default=1800, dest="wait_s",
                        help="等 Questa 的秒数（0 = 不等）")
    parser.add_argument("--corrupt", action="store_true",
                        help="比较器自检：翻转期望数据第 n//2 条第一个字段的最低位")
    parser.add_argument("--no-sim", action="store_true", dest="no_sim",
                        help="跳过编译和仿真，直接比较工作目录里已有的输出")
    parser.add_argument("--list", action="store_true", dest="list_cases",
                        help="列出用例名")
    parser.add_argument("--all", action="store_true", dest="run_all",
                        help="跑 CASES 里的全部用例（各用默认参数），最后打印 RTL_SIM ALL 汇总")
    args = parser.parse_args(argv)

    if args.list_cases:
        for case in CASES.values():
            print(f"{case.name}\ttop={case.top}\tdefault_n={case.default_n}")
        return 0
    if args.run_all:
        results = []
        for name in CASES:
            code = run_case(name, n=None, seed=args.seed, bp=args.bp,
                            wait_s=args.wait_s, corrupt=False, sim=True)
            results.append((name, code))
        passed = sum(1 for _, c in results if c == 0)
        total = len(results)
        worst = max((c for _, c in results), default=0)
        print(f"RTL_SIM ALL {'PASS' if passed == total else 'FAIL'} "
              f"passed={passed}/{total}", flush=True)
        return worst
    if not args.case:
        print("缺少用例名（--list 列出）。")
        return 2
    return run_case(args.case, n=args.n, seed=args.seed, bp=args.bp,
                    wait_s=args.wait_s, corrupt=args.corrupt, sim=not args.no_sim)


if __name__ == "__main__":
    raise SystemExit(main())
