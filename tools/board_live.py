#!/usr/bin/env python
"""端到端上板验收（M6.3）：模拟面捕 → `sru_live`（C）→ 板卡 → GDI 窗口，连跑并汇总。

计划书已定事项第 59–64 条。`run` 子命令一次做完：

1. 导出胸像机位的整数参数（`tools/board_clip.py::shot`）到 `<out>/shot.json`；
2. 启动 `tools/fake_ipad.py`（iFacialMocap 协议、60 包 / 秒，包里带发送时刻）；
3. 启动 `board/host/build/sru_live.exe` 跑 `--seconds` 秒：每帧读回、贴窗口，每 `--save-every`
   秒存一帧及其量化输入；
4. 同时每 5 秒采样一次 GPU：`typeperf` 的「GPU Engine」计数器（按进程号挑出 `sru_live`
   的 3D 引擎占用），有 `nvidia-smi` 时另记整卡占用与功耗；
5. 结束后用 Python 金模型渲染存下的帧并逐位比较（`board_clip.expect` / `compare`），
   再汇总帧率、帧间隔、延迟、各段耗时、温度、CPU 占用与功耗估算，写 `<out>/report.json`。

`analyze` 只重做第 5 步。

    python -m tools.board_live run --seconds 1800 --out tmp/m6live/run30
    python -m tools.board_live run --seconds 20 --out tmp/m6live/smoke --save-every 5
    python -m tools.board_live analyze tmp/m6live/run30

返回码：0 全部通过；4 有不一致或丢帧；2 用法；3 运行错误。
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from tools import board_clip  # noqa: E402

LIVE_EXE = REPO / "board" / "host" / "build" / "sru_live.exe"
CPU_TDP_W = 140.0              # i7-5820K 的 TDP（已定事项第 64 条：占用率 × TDP 粗估）
CPU_THREADS = 12               # 6 核 12 线程


def _gpu_sampler(out: Path, seconds: float) -> list[subprocess.Popen]:
    procs = []
    n = int(seconds // 5) + 4
    procs.append(subprocess.Popen(
        ["typeperf", r"\GPU Engine(*)\Utilization Percentage", "-si", "5", "-sc", str(n),
         "-f", "CSV", "-o", str(out / "gpu_engine.csv"), "-y"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    smi = shutil.which("nvidia-smi")
    if smi:
        f = open(out / "nvidia_smi.csv", "w", encoding="utf-8")
        procs.append(subprocess.Popen(
            [smi, "--query-gpu=timestamp,utilization.gpu,power.draw", "--format=csv,noheader",
             "-l", "5"], stdout=f, stderr=subprocess.DEVNULL))
    return procs


def run(args) -> int:
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    for old in list(out.glob("frame_*.bin")) + list(out.glob("expect_*.bin")) + \
            list(out.glob("frame_*.png")) + list(out.glob("diff_*.png")):
        old.unlink()
    sh = board_clip.shot(args.camera)
    (out / "shot.json").write_text(json.dumps(sh, ensure_ascii=False, indent=1), encoding="utf-8")
    sender = subprocess.Popen(
        [sys.executable, "-X", "utf8", "-m", "tools.fake_ipad", "--protocol", "ifacialmocap",
         "--port", str(args.port), "--fps", str(args.input_fps),
         "--seconds", str(args.seconds + 60)], cwd=REPO,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cmd = [str(args.exe), "--asset", str(args.asset), "--shot", str(out / "shot.json"),
           "--out", str(out), "--seconds", str(args.seconds), "--save-every", str(args.save_every),
           "--port", str(args.port), "--protocol", "ifacialmocap", "--threads", str(args.threads)]
    if args.no_window:
        cmd.append("--no-window")
    print("LIVE_RUN " + " ".join(cmd), flush=True)
    samplers = _gpu_sampler(out, args.seconds + 30)
    t0 = time.time()
    live = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", errors="replace")
    (out / "pid.txt").write_text(str(live.pid), encoding="utf-8")
    try:
        so, se = live.communicate(timeout=args.seconds + 600)
    finally:
        sender.terminate()
        for p in samplers:
            p.terminate()
    (out / "stdout.txt").write_text(so, encoding="utf-8")
    (out / "stderr.txt").write_text(se, encoding="utf-8")
    sys.stdout.write(so)
    sys.stderr.write(se)
    print(f"LIVE_EXIT rc={live.returncode} wall={time.time() - t0:.1f}s", flush=True)
    if live.returncode not in (0, 3):
        return 3
    rc = analyze(out, args.asset)
    return rc if live.returncode == 0 else max(rc, 4)


def _gpu_summary(out: Path) -> dict:
    res: dict = {}
    pid_file = out / "pid.txt"
    f = out / "gpu_engine.csv"
    if f.is_file() and pid_file.is_file():
        pid = pid_file.read_text().strip()
        rows = list(csv.reader(f.open(encoding="utf-8-sig", errors="replace")))
        if rows:
            head = rows[0]
            mine = [i for i, h in enumerate(head) if f"pid_{pid}_" in h]
            mine3d = [i for i in mine if "engtype_3D" in head[i]]
            all3d = [i for i, h in enumerate(head) if "engtype_3D" in h]

            def col_mean(idx):
                tot = []
                for r in rows[1:]:
                    s = 0.0
                    for i in idx:
                        try:
                            s += float(r[i])
                        except (ValueError, IndexError):
                            pass
                    tot.append(s)
                return (float(np.mean(tot)) if tot else 0.0), (float(np.max(tot)) if tot else 0.0)

            res["samples"] = len(rows) - 1
            res["process_engine_instances"] = len(mine)
            res["process_3d_mean_pct"], res["process_3d_max_pct"] = col_mean(mine3d)
            res["process_all_engines_max_pct"] = col_mean(mine)[1]
            res["system_3d_mean_pct"], res["system_3d_max_pct"] = col_mean(all3d)
    f = out / "nvidia_smi.csv"
    if f.is_file():
        util, pw = [], []
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                try:
                    util.append(float(parts[1].split()[0]))
                    pw.append(float(parts[2].split()[0]))
                except (ValueError, IndexError):
                    pass
        if util:
            res["nvidia_util_mean_pct"] = float(np.mean(util))
            res["nvidia_power_mean_w"] = float(np.mean(pw))
    return res


def analyze(out: Path, asset: Path = board_clip.ASSET) -> int:
    sh = json.loads((out / "shot.json").read_text(encoding="utf-8"))
    saved = [int(r["index"]) for r in csv.DictReader((out / "saved.csv").open(encoding="utf-8"))]
    if saved:
        board_clip.expect(out, saved, sh, asset)
        board_clip.save_pngs(out)
    good, bad = board_clip.compare(out)

    fr = np.genfromtxt(out / "frames.csv", delimiter=",", names=True, dtype=None,
                       encoding="utf-8")
    n = int(fr.size)
    shown = fr["shown_ms"].astype(float)
    gap = np.diff(shown)
    lat = (shown - fr["sent_ms"].astype(float))
    lat = lat[np.isfinite(lat)]
    status = np.array([int(s, 16) for s in fr["status"]])
    stages = ["skel_ms", "update_ms", "stencils_ms", "view_ms", "order_ms", "edges_ms",
              "pack_ms", "h2d_ms", "wait_ms", "read_ms", "blit_ms"]
    stage_ms = {s: {"mean": float(np.mean(fr[s])), "p99": float(np.percentile(fr[s], 99)),
                    "max": float(np.max(fr[s]))} for s in stages}
    host = sum(fr[s] for s in stages[:8])
    mon = np.genfromtxt(out / "monitor.csv", delimiter=",", names=True)
    temp = mon["temp_c"][np.isfinite(mon["temp_c"])]
    cores = mon["cpu_cores"][1:] if mon.size > 1 else mon["cpu_cores"]
    seq = fr["seq"].astype(np.int64)
    med = float(np.median(gap)) if gap.size else 0.0
    summary = (out / "summary.txt").read_text(encoding="utf-8") if (out / "summary.txt").is_file() \
        else ""
    frame_counter_ok = bool(np.all(np.diff(fr["frame"]) == 1)) and int(fr["frame"][0]) == 0
    rep = {
        "frames": n,
        "seconds": float((shown[-1] - shown[0]) / 1e3) if n > 1 else 0.0,
        "fps": float((n - 1) / ((shown[-1] - shown[0]) / 1e3)) if n > 1 else 0.0,
        "every_frame_shown": frame_counter_ok,
        "status_values": sorted({f"0x{s:08X}" for s in status}),
        "frame_cycles_mean": float(np.mean(fr["frame_cycles"])),
        "interval_ms": {"median": med, "p99": float(np.percentile(gap, 99)) if gap.size else 0,
                        "max": float(np.max(gap)) if gap.size else 0,
                        "over_2x_median": int(np.sum(gap > 2 * med)) if gap.size else 0,
                        "over_50ms": int(np.sum(gap > 50.0))},
        "latency_ms": {"n": int(lat.size),
                       **({k: float(np.percentile(lat, q)) for k, q in
                           (("min", 0), ("median", 50), ("p95", 95), ("p99", 99), ("max", 100))}
                          if lat.size else {})},
        "latency_parts_ms_median": {
            "send_to_recv": float(np.nanmedian(fr["recv_ms"] - fr["sent_ms"])),
            "recv_to_start": float(np.nanmedian(fr["start_ms"] - fr["recv_ms"])),
            "start_to_shown": float(np.nanmedian(fr["shown_ms"] - fr["start_ms"])),
        },
        "frames_without_packet": int(np.sum(seq < 0)),
        "stage_ms": stage_ms,
        "host_compute_ms_mean": float(np.mean(host)),
        "temp_c": {"min": float(temp.min()), "max": float(temp.max())} if temp.size else {},
        "cpu_cores_mean": float(np.mean(cores)) if cores.size else 0.0,
        "cpu_power_est_w": float(np.mean(cores)) / CPU_THREADS * CPU_TDP_W if cores.size else 0.0,
        "gpu": _gpu_summary(out),
        "golden": {"saved": len(saved), "match": good, "mismatch": bad},
        "summary_txt": summary.splitlines(),
    }
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    print("LIVE_REPORT " + json.dumps({k: rep[k] for k in (
        "frames", "seconds", "fps", "every_frame_shown", "status_values", "interval_ms",
        "latency_ms", "host_compute_ms_mean", "temp_c", "cpu_cores_mean", "cpu_power_est_w",
        "gpu", "golden")}, ensure_ascii=False), flush=True)
    ok = bad == 0 and good == len(saved) and frame_counter_ok
    print(f"LIVE_RESULT {'PASS' if ok else 'FAIL'} golden={good}/{len(saved)} frames={n}",
          flush=True)
    return 0 if ok else 4


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--seconds", type=float, default=60.0)
    a.add_argument("--save-every", type=float, default=60.0)
    a.add_argument("--camera", default="upper")
    a.add_argument("--port", type=int, default=49983)
    a.add_argument("--input-fps", type=float, default=60.0)
    a.add_argument("--threads", type=int, default=0)
    a.add_argument("--asset", type=Path, default=board_clip.ASSET)
    a.add_argument("--exe", type=Path, default=LIVE_EXE)
    a.add_argument("--no-window", action="store_true")
    a = sub.add_parser("analyze")
    a.add_argument("run", type=Path)
    a.add_argument("--asset", type=Path, default=board_clip.ASSET)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "run":
            return run(args)
        return analyze(args.run, args.asset)
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"LIVE_ERROR {exc}", file=sys.stderr, flush=True)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
