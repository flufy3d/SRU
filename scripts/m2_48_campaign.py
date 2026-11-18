#!/usr/bin/env python
"""M2.48 一轮「装配 -> 编译 -> 评估」的批处理执行器（候选之间并行）。

一份配置（`tmp/m248_cfg/<name>.json`，见 `scripts/m2_48_mix.py`）走三步：

  1. `m2_48_mix.build_mix` 装出 `tmp/cage_mix/<name>` + `tmp/fit_mix/<name>`；
  2. `python -m sru.asset.compile --cage-dir ... --fit-dir ... --disp-edge shared`
     编译成 `tmp/m248_<name>.sru`；
  3. `python scripts/m2_48_eval.py --asset ...` 量整套口径。

多个配置并行（每个是一个子进程，互不共享内存）。结果按配置汇总成一份 JSON，
搜索脚本（`scripts/m2_48_search.py`）直接复用这里的 `run_one`。

    python scripts/m2_48_campaign.py --configs tmp/m248_cfg/a.json tmp/m248_cfg/b.json \
        --jobs 3 --prefix m248_ --views shot_upper shot_face shot_full
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import m2_48_mix as MX  # noqa: E402

PY = sys.executable
ASSET_DIR = REPO / "tmp"
EVAL_DIR = REPO / "tmp" / "m248_eval"
LOG_DIR = REPO / "tmp" / "m248_logs"
_MIX_LOCK = threading.Lock()      # 装配（重建笼）串行做：它主要是单线程 Python


def _run(cmd, log_path, timeout=7200):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with log_path.open("w", encoding="utf-8") as f:
        f.write(" ".join(str(c) for c in cmd) + "\n\n")
        f.flush()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
    return {"cmd": [str(c) for c in cmd], "returncode": int(p.returncode),
            "seconds": round(time.time() - t0, 1), "log": str(log_path)}


def _last_json_line(text: str):
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except Exception:
                continue
    return None


def run_one(cfg: dict, prefix: str = "m248_", disp_edge: str = "shared",
            level_rule: str = "view",
            rig: bool = True, views=None, shots=("upper", "face", "full"),
            orbit: bool = True, baseline: str | None = None,
            skip_eval: bool = False, timeout: int = 7200,
            mix: bool = True) -> dict:
    name = cfg["name"]
    out = {"name": name, "levels": dict(cfg.get("levels") or {})}
    t0 = time.time()
    if mix:
        with _MIX_LOCK:
            rep = MX.build_mix(cfg, verbose=False)
        out["mix"] = {k: rep[k] for k in ("control_points", "patches", "levels")}
        out["units"] = rep["units"]
    else:
        rep = json.loads((MX.MIX_CAGE_ROOT / name / "_mix.json").read_text(encoding="utf-8"))
        out["mix"] = {k: rep[k] for k in ("control_points", "patches", "levels")}
        out["units"] = rep["units"]
    cage_dir = MX.MIX_CAGE_ROOT / name
    fit_dir = MX.MIX_FIT_ROOT / name
    out["cage_dir"] = str(cage_dir)
    out["fit_dir"] = str(fit_dir)
    asset = ASSET_DIR / f"{prefix}{name}.sru"
    cmd = [PY, "-X", "utf8", "-m", "sru.asset.compile", "--budget",
           str(cfg.get("budget", MX.BUDGET)), "--disp-edge", disp_edge,
           "--level-rule", level_rule,
           "--cage-dir", str(cage_dir), "--fit-dir", str(fit_dir), "--out", str(asset)]
    if not rig:
        cmd.append("--no-rig")
    r = _run(cmd, LOG_DIR / f"{name}_compile.log", timeout=timeout)
    out["compile"] = r
    text = Path(r["log"]).read_text(encoding="utf-8", errors="replace")
    meta = _last_json_line(text)
    if meta:
        out["compile_meta"] = meta
    out["asset"] = str(asset)
    out["asset_bytes"] = int(asset.stat().st_size) if asset.exists() else 0
    if r["returncode"] != 0 or not asset.exists():
        out["error"] = f"compile 失败（{r['returncode']}）"
        out["total_seconds"] = round(time.time() - t0, 1)
        return out
    if not skip_eval:
        out.update(evaluate(asset, name, views=views, shots=shots, orbit=orbit,
                            baseline=baseline, timeout=timeout))
    out["total_seconds"] = round(time.time() - t0, 1)
    return out


def evaluate(asset: Path, tag: str, views=None, shots=("upper", "face", "full"),
             orbit: bool = True, baseline: str | None = None,
             timeout: int = 7200) -> dict:
    jout = EVAL_DIR / f"{tag}.json"
    cmd = [PY, "-X", "utf8", str(REPO / "scripts" / "m2_48_eval.py"),
           "--asset", str(asset), "--tag", tag, "--out", str(jout),
           "--shots", *shots]
    if not orbit:
        cmd.append("--no-orbit")
    if views:
        cmd += ["--views", *views]
    if baseline:
        cmd += ["--baseline", str(baseline)]
    r = _run(cmd, LOG_DIR / f"{tag}_eval.log", timeout=timeout)
    res = {}
    if jout.exists():
        res["eval"] = json.loads(jout.read_text(encoding="utf-8"))
        res["eval_path"] = str(jout)
    res["eval_run"] = r
    if r["returncode"] != 0:
        res["error"] = f"eval 失败（{r['returncode']}）"
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.48 批量装配/编译/评估")
    ap.add_argument("--configs", nargs="+", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--prefix", default="m248_")
    ap.add_argument("--disp-edge", choices=("zero", "shared"), default="shared")
    ap.add_argument("--level-rule", choices=("view", "intrinsic"), default="view",
                    help="等级规则：view（默认，复现 M2.48 的历史数字；M2.63 起 compile 的"
                         "默认已改为 intrinsic，这里显式传以保持实验可复现）")
    ap.add_argument("--no-rig", action="store_true")
    ap.add_argument("--views", nargs="+", default=None)
    ap.add_argument("--shots", nargs="+", default=["upper", "face", "full"])
    ap.add_argument("--no-orbit", action="store_true")
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--skip-mix", action="store_true",
                    help="装配已经做过（tmp/cage_mix/<name> 存在），只编译+评估")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)

    cfgs = [json.loads(p.read_text(encoding="utf-8")) for p in a.configs]
    t0 = time.time()

    def job(cfg):
        return run_one(cfg, prefix=a.prefix, disp_edge=a.disp_edge,
                       level_rule=a.level_rule, rig=not a.no_rig,
                       views=a.views, shots=tuple(a.shots), orbit=not a.no_orbit,
                       baseline=a.baseline, mix=not a.skip_mix)

    rows = []
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        for row in ex.map(job, cfgs):
            rows.append(row)
            print(f"[campaign] {row['name']}: {row.get('mix', {}).get('patches')} 片，"
                  f"{row.get('total_seconds')}s，"
                  f"{'ERROR ' + row['error'] if 'error' in row else 'ok'}", flush=True)
    out = {"configs": [str(p) for p in a.configs], "rows": rows,
           "seconds": round(time.time() - t0, 1)}
    p = a.out or (REPO / "tmp" / "m248_campaign.json")
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {p}  {out['seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
