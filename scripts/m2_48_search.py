#!/usr/bin/env python
"""M2.48 贪心搜索：从「全部零件 1.0」开始，一轮试一个零件的下一档，接受代价最小的一步。

判据（相对旧模式基线 `tmp/m247_zero.sru` 的同一套口径，见 `scripts/m2_48_eval.py`）：
三个验收镜头与环绕视角（平均 / 最差）的每一项 —— 轮廓重合度、类别一致率不低于
基线（允许 0.0005 噪声），深度中位 / 95 分位、颜色误差不高于基线（允许 2% 噪声）。

一步的「质量代价」= 所有项相对各自容差的无量纲退化之和（0 = 一点没退化，
1 = 刚好贴线）；排序用「代价 / 省下的面片数」，接受满足接受条件里最小的那一步。

「零件 -> 档位」的配置与读写都在 tmp 下（`tmp/m248_cfg/*.json`），代码里没有
任何按零件名写死的预算。

    python scripts/m2_48_search.py --baseline tmp/m248_eval/base_zero_screen.json \
        --start '{}' --jobs 5 --max-rounds 10
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import m2_48_campaign as CAMP  # noqa: E402
import m2_48_eval as EV  # noqa: E402
import m2_48_mix as MX  # noqa: E402

SEARCH_DIR = REPO / "tmp" / "m248_search"


def part_index(budget: int = MX.BUDGET):
    """每个零件（类别）的档位表：[(档位, 控制点, 面片)]，按档位从大到小。"""
    import numpy as np
    out = {}
    for part_dir in sorted(p for p in MX.RD_ROOT.iterdir() if p.is_dir()):
        rows = []
        for d in sorted(part_dir.iterdir()):
            if not d.is_dir():
                continue
            p = d / "cage.npz"
            if not p.exists():
                continue
            z = np.load(p)
            rows.append((float(d.name), int(np.asarray(z["vertices"]).shape[0]),
                         int(np.asarray(z["quads"]).shape[0])))
        if rows:
            out[part_dir.name] = sorted(rows, key=lambda r: -r[0])
    return out


def normalization(items):
    """把逐项判定换成「相对容差的退化量」（>=0；0 = 不退化，1 = 贴线）。"""
    pen = 0.0
    worst = 0.0
    detail = {}
    for k, v in items.items():
        metric = k.rsplit(".", 1)[-1]
        if metric in ("iou", "category_agreement"):
            tol = EV.TOL_IOU if metric == "iou" else EV.TOL_CAT
            d = max(0.0, -(float(v["cand"]) - float(v["base"])) / tol)
        else:
            d = max(0.0, float(v.get("rel", 0.0)) / EV.TOL_REL)
        pen += d
        worst = max(worst, d)
        if d > 0:
            detail[k] = round(d, 3)
    return pen, worst, detail


def level_of(state, part):
    return float(state.get(part, 1.0))


def next_level(levels_rows, cur):
    """下一个「面片数严格更少」的档位（抽不动/不降档的档位跳过）。"""
    rows = levels_rows
    cur_q = None
    for ratio, _p, q in rows:
        if abs(ratio - cur) < 1e-9:
            cur_q = q
            break
    if cur_q is None:
        return None
    best = None
    for ratio, p, q in rows:
        if ratio < cur - 1e-9 and q < cur_q and (best is None or ratio > best[0]):
            best = (ratio, p, q)
    return best


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.48 贪心逐零件选档")
    ap.add_argument("--baseline", type=Path, required=True,
                    help="旧模式基线的评估 json（必须是同一组视角）")
    ap.add_argument("--start", default="{}", help="起始配置（json 或 脸皮=0.9,...）")
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--max-rounds", type=int, default=10)
    ap.add_argument("--max-minutes", type=float, default=120.0)
    ap.add_argument("--views", nargs="+", default=None, help="筛选用的视角子集")
    ap.add_argument("--tag", default="greedy")
    ap.add_argument("--rig", action="store_true", help="候选也做完整编译（含绑定）")
    a = ap.parse_args(argv)

    base = json.loads(Path(a.baseline).read_text(encoding="utf-8"))
    idx = part_index()
    if a.start.startswith("{"):
        state = {k: float(v) for k, v in json.loads(a.start).items()}
    else:
        state = {k: float(v) for k, v in MX.parse_spec(a.start).items()}

    SEARCH_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    blocked = set()
    t_start = time.time()
    base_patches = int(base["patches"])
    base_ok = {p: True for p in idx}

    for rnd in range(1, int(a.max_rounds) + 1):
        if (time.time() - t_start) / 60.0 > float(a.max_minutes):
            print("[search] 时间到，停止")
            break
        cands = []
        for part, level_rows in idx.items():
            if not base_ok.get(part, True):
                continue
            nxt = next_level(level_rows, level_of(state, part))
            if nxt is None:
                blocked.add((part, "floor"))
                continue
            if (part, nxt[0]) in blocked:
                continue
            levels = dict(state)
            levels[part] = float(nxt[0])
            name = f"{a.tag}_r{rnd}_{abs(hash(part)) % 10000}_{int(nxt[0] * 10)}"
            cands.append({"name": name, "levels": levels, "part": part,
                          "level": float(nxt[0]), "points": int(nxt[1]), "quads": int(nxt[2])})
        if not cands:
            print("[search] 没有可试的候选了")
            break
        print(f"[search] 第 {rnd} 轮：{len(cands)} 个候选 "
              f"({', '.join(c['part'] + '->' + str(c['level']) for c in cands)})", flush=True)

        def job(c):
            return CAMP.run_one(c, prefix="m248_", rig=a.rig, views=a.views,
                                baseline=str(a.baseline))

        from concurrent.futures import ThreadPoolExecutor
        results = []
        with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
            for r, c in zip(ex.map(job, cands), cands):
                r.update({"part": c["part"], "level": c["level"]})
                results.append(r)
                ev = (r.get("eval") or {})
                print(f"   {c['part']} -> {c['level']}: {r.get('mix', {}).get('patches')} 片 "
                      f"{r.get('total_seconds')}s "
                      f"{'ERROR ' + r.get('error', '') if 'error' in r else 'ok'}", flush=True)

        best = None
        for r in results:
            if "error" in r or "eval" not in r or not r["eval"].get("shots"):
                continue
            checks = EV.compare(r["eval"], base)
            ok = all(v["ok"] for v in checks.values())
            pen, worst, detail = normalization(checks)
            saved = base_patches - int(r["mix"]["patches"])
            rec = {"round": rnd, "part": r["part"], "level": r["level"],
                   "patches": int(r["mix"]["patches"]),
                   "control_points": int(r["mix"]["control_points"]),
                   "saved_patches": int(saved), "pass": bool(ok),
                   "penalty": round(pen, 4), "worst": round(worst, 3),
                   "cost_per_patch": round(pen / max(saved, 1), 6),
                   "detail": detail, "asset": r.get("asset"),
                   "eval_path": r.get("eval_path"),
                   "bad_items": [k for k, v in checks.items() if not v["ok"]],
                   "seconds": r.get("total_seconds")}
            rows.append(rec)
            if ok and saved > 0:
                if best is None or rec["cost_per_patch"] < best["cost_per_patch"]:
                    best = rec
            else:
                if not ok:
                    blocked.add((r["part"], r["level"]))
        (SEARCH_DIR / f"{a.tag}_trajectory.json").write_text(
            json.dumps({"start": state, "rounds": rows,
                        "seconds": round(time.time() - t_start, 1)},
                       indent=1, ensure_ascii=False), encoding="utf-8")
        if best is None:
            print("[search] 本轮没有候选满足接受条件，停止")
            break
        state[best["part"]] = best["level"]
        print(f"[search] 接受 {best['part']} -> {best['level']}："
              f"{best['patches']} 片（省 {best['saved_patches']}），"
              f"代价 {best['penalty']}，每片代价 {best['cost_per_patch']}", flush=True)
        cfg = {"name": f"{a.tag}_accepted", "levels": dict(state)}
        MX.write_config(cfg)
        MX.build_mix(cfg, verbose=False)

    out = {"start": state, "rounds": rows, "seconds": round(time.time() - t_start, 1),
           "blocked": sorted((str(p), str(l)) for p, l in blocked)}
    p = SEARCH_DIR / f"{a.tag}_trajectory.json"
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
