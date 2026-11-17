#!/usr/bin/env python
"""M2.47-C：减点曲线的并排表、判定、曲线图、对比图与线框。

    .venv/Scripts/python.exe -X utf8 scripts/m2_47_rd_report.py \
        --parts 衣服-上身 头发-摇摆束 衣服-裙摆 脸皮 头发-主发块 头部-后脑皮肤 身体皮肤 配饰-丝带

读 `tmp/rd47/zero/<零件>/rd.json` 与 `tmp/rd47/shared/<零件>/rd.json`（m2_42_rd.py 的输出），
不再烘焙；只写 `tmp/rd47/<零件>/rd.png`、`cmp.png`、`wire.png` 与汇总
`tmp/rd47/table.md|json`。

判定（两种口径，阈值同 M2.42 的 `TH_*`，不改）：
(i) 基准 = 旧模式 1.0 档；
(ii) 「新模式比旧 1.0 更好」的档另列（四项全部不差于旧 1.0）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import m2_42_rd as RD  # noqa: E402
import m2_41_wireframe as W  # noqa: E402
import m2_5_eval as E  # noqa: E402
from sru import golden  # noqa: E402

ROOT = REPO / "tmp" / "rd47"
TH_IOU_MEAN = RD.TH_MEAN_IOU_DROP
TH_IOU_WORST = RD.TH_WORST_IOU_DROP
TH_DEPTH_P95 = RD.TH_DEPTH_P95_GROWTH
TH_COLOR = RD.TH_COLOR_1PX_GROWTH


def load(part, mode):
    p = ROOT / mode / part / "rd.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def rows_ok(d):
    return [r for r in (d or {}).get("rows", []) if not r.get("error") and r.get("agg")]


def base_row(d):
    rows = rows_ok(d)
    for r in rows:
        if abs(float(r["ratio"]) - 1.0) < 1e-9 and r.get("route") == "existing":
            return r
    return rows[0] if rows else None


def judge(base, row):
    """相对基准的四项判定；返回 (ok, 每项差值, 卡住的项)。"""
    if row is None or base is None:
        return False, {}, ["无数据"]
    di = base["agg"]["iou_mean"] - row["agg"]["iou_mean"]
    dw = base["agg"]["iou_worst"] - row["agg"]["iou_worst"]
    dd = row["agg"]["depth_p95_mean"] / max(base["agg"]["depth_p95_mean"], 1e-9) - 1.0
    dc = row["agg"]["color_mae_1px_mean"] - base["agg"]["color_mae_1px_mean"]
    worse = []
    if di > TH_IOU_MEAN + 1e-12:
        worse.append("平均IoU")
    if dw > TH_IOU_WORST + 1e-12:
        worse.append("最差IoU")
    if dd > TH_DEPTH_P95 + 1e-12:
        worse.append("深度95")
    if dc > TH_COLOR + 1e-12:
        worse.append("颜色")
    return (not worse), {"iou_mean": di, "iou_worst": dw, "depth_p95": dd, "color": dc}, worse


def better_than(base, row):
    if row is None or base is None:
        return False
    return (row["agg"]["iou_mean"] >= base["agg"]["iou_mean"] - 1e-12
            and row["agg"]["iou_worst"] >= base["agg"]["iou_worst"] - 1e-12
            and row["agg"]["depth_p95_mean"] <= base["agg"]["depth_p95_mean"] + 1e-12
            and row["agg"]["color_mae_1px_mean"] <= base["agg"]["color_mae_1px_mean"] + 1e-12)


def plot(part, zrows, srows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    specs = [("iou_mean", "IoU（平均 7 视角）"), ("depth_p95_mean", "深度误差 95 分位（mm）"),
             ("color_mae_1px_mean", "颜色误差（1 像素口径）")]
    for ax, (k, label) in zip(axes, specs):
        for rows, name, style, col in ((zrows, "旧模式 (zero)", "o-", "#1f4e9c"),
                                       (srows, "新模式 (shared)", "s--", "#a34a1f")):
            if not rows:
                continue
            x = [r["patches"] for r in rows]
            y = [r["agg"][k] for r in rows]
            ax.plot(x, y, style, color=col, label=name)
            for r in rows:
                ax.annotate(f"{r['ratio']:g}", (r["patches"], r["agg"][k]),
                            textcoords="offset points", xytext=(0, 6), fontsize=6,
                            ha="center", color=col)
        ax.set_xlabel("面片数")
        ax.set_title(label)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle(f"{part}：面片数 — 画面误差（旧模式 vs 新模式）")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def render_asset(part, path, cam, part_dir, view):
    from sru.asset.format import read_sru
    a = read_sru(path)
    q = Path(path).parent / "edge_disp.npz"
    if q.exists():
        z = np.load(q)
        a._disp_edge = {k: np.asarray(z[k]) for k in z.files}
    return a


def shots(part, cols, cam, part_dir, out, rows_by_label):
    """cols = [(image, title, detail)]，第一格是原模型。"""
    W.compose_strip(cols, out, f"{part} 带贴图（左：原模型）", W.load_font(16)[1])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", required=True)
    ap.add_argument("--model", type=Path, default=RD.DEFAULT_MODEL)
    ap.add_argument("--images", action="store_true", default=True)
    ap.add_argument("--no-images", dest="images", action="store_false")
    a = ap.parse_args(argv)
    model = RD.load_model(a.model)
    RD.MODEL_G = model
    all_units = list(RD.build_unit_set(model).units)
    RD.CATS, _ = E.category_table()
    summary = {"thresholds": {"iou_mean": TH_IOU_MEAN, "iou_worst": TH_IOU_WORST,
                              "depth_p95_rel": TH_DEPTH_P95, "color": TH_COLOR},
               "parts": {}}
    for part in a.parts:
        dz, ds = load(part, "zero"), load(part, "shared")
        zr, sr = rows_ok(dz), rows_ok(ds)
        if not zr and not sr:
            print(part, "没有数据"); continue
        bz = base_row(dz)
        pdir = ROOT / part
        pdir.mkdir(parents=True, exist_ok=True)
        rec = {"zero_base": bz and {"ratio": bz["ratio"], "patches": bz["patches"],
                                    "agg": bz["agg"]},
               "rows": [], "lowest_ok_shared": None, "lowest_ok_zero": None,
               "saved_shared": 0, "saved_zero": 0, "better_tiers": [], "blocked": {}}
        # 旧模式的最低可用档（基准 = 旧 1.0）：取所有通过档里比例最小的一档
        zok = []
        for r in zr:
            ok, diffs, worse = judge(bz, r)
            if ok:
                zok.append({"ratio": r["ratio"], "patches": r["patches"],
                            "label": r.get("label")})
        if zok:
            rec["lowest_ok_zero"] = min(zok, key=lambda x: float(x["ratio"]))
        sok = []
        for r in sr:
            ok, diffs, worse = judge(bz, r)
            rec["rows"].append({
                "ratio": r["ratio"], "patches": r["patches"],
                "points": r.get("control_points"),
                "iou_mean": r["agg"]["iou_mean"], "iou_worst": r["agg"]["iou_worst"],
                "depth_p50": r["agg"].get("depth_p50_mean"),
                "depth_p95": r["agg"]["depth_p95_mean"],
                "color": r["agg"]["color_mae_1px_mean"],
                "ok": bool(ok), "worse": worse, "diffs": diffs,
                "better_than_old_1p0": bool(better_than(bz, r)),
                "reused_from": r.get("reused_from"), "route": r.get("route")})
            if ok:
                sok.append({"ratio": r["ratio"], "patches": r["patches"]})
            if better_than(bz, r):
                rec["better_tiers"].append(r["ratio"])
            if not ok and worse:
                for w in worse:
                    rec["blocked"].setdefault(w, []).append(r["ratio"])
        if sok:
            rec["lowest_ok_shared"] = min(sok, key=lambda x: float(x["ratio"]))
        rec["rows_z"] = [{"ratio": r["ratio"], "patches": r["patches"],
                          "iou_mean": r["agg"]["iou_mean"],
                          "iou_worst": r["agg"]["iou_worst"],
                          "depth_p50": r["agg"].get("depth_p50_mean"),
                          "depth_p95": r["agg"]["depth_p95_mean"],
                          "color": r["agg"]["color_mae_1px_mean"]} for r in zr]
        if rec["lowest_ok_shared"] and bz:
            rec["saved_shared"] = max(0, int(bz["patches"] - rec["lowest_ok_shared"]["patches"]))
        if rec["lowest_ok_zero"] and bz:
            rec["saved_zero"] = max(0, int(bz["patches"] - rec["lowest_ok_zero"]["patches"]))
        summary["parts"][part] = rec
        if a.images:
            plot(part, zr, sr, pdir / "rd.png")
        print(f"{part}: 旧最低 {rec['lowest_ok_zero']} / 新最低 {rec['lowest_ok_shared']} "
              f"省 {rec['saved_shared']} 片；卡住 {rec['blocked']}", flush=True)
    (ROOT / "table.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False),
                                     encoding="utf-8")
    # markdown
    lines = ["# M2.47 C：减点曲线（旧模式 zero vs 新模式 shared）", ""]
    lines.append(f"阈值：平均 IoU ≤ −{TH_IOU_MEAN}、最差 IoU ≤ −{TH_IOU_WORST}、"
                 f"深度 p95 ≤ +{TH_DEPTH_P95*100:.0f}%、颜色 ≤ +{TH_COLOR}")
    lines.append("")
    lines.append("| 零件 | 旧模式最低可用档 | 省片 | 新模式最低可用档 | 省片 | 新模式优于旧1.0的档 | 卡住项 |")
    lines.append("|---|---|---:|---|---:|---|---|")
    tot_s = tot_z = 0
    for part, rec in summary["parts"].items():
        lz = rec["lowest_ok_zero"] or {}
        ls = rec["lowest_ok_shared"] or {}
        tot_s += rec["saved_shared"]
        tot_z += rec["saved_zero"]
        lines.append(f"| {part} | {lz.get('ratio', '—')}（{lz.get('patches', '—')} 片）"
                     f"| {rec['saved_zero']} | {ls.get('ratio', '—')}（{ls.get('patches', '—')} 片）"
                     f"| {rec['saved_shared']} | {rec['better_tiers']} | "
                     f"{', '.join(f'{k}@{v}' for k, v in rec['blocked'].items())} |")
    lines.append(f"| 合计 | | {tot_z} | | **{tot_s}** | | |")
    (ROOT / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", ROOT / "table.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
