"""M2.50：把 tmp/rd50/<mode>/<part>/<ratio>/metrics.json 汇总成并排表。

    python tmp/m250_table.py [--root tmp/rd50] [--md]

输出（单零件口径）：颜色误差（1 像素 / 原口径，7 视角平均）、孤立色点、烘焙耗时、
面片数。base 与 displaced 并排。
"""
import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PARTS = ["衣服-裙摆", "配饰-丝带", "头部-后脑皮肤", "头发-摇摆束", "脸皮", "身体皮肤"]
RATIOS = ["1.0", "0.8", "0.7", "0.6", "0.5"]


def load(root, mode, part, ratio):
    p = REPO / root / mode / part / ratio / "metrics.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    if d.get("error"):
        return None
    # 目录是 base 结果的拷贝，未重烘的档必须按 color_sample 过滤掉
    got = d.get("color_sample")
    if mode == "displaced" and got != "displaced":
        return None
    if mode == "base" and got not in (None, "base"):
        return None
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="tmp/rd50")
    ap.add_argument("--json", default="tmp/m250_parts.json")
    a = ap.parse_args()
    out = {}
    for part in PARTS:
        out[part] = {}
        for r in RATIOS:
            row = {}
            for mode in ("base", "displaced"):
                d = load(a.root, mode, part, r)
                if d is None:
                    continue
                ag = d["agg"]
                row[mode] = {
                    "patches": int(d["patches"]),
                    "control_points": int(d["control_points"]),
                    "color_1px": round(float(ag["color_mae_1px_mean"]), 3),
                    "color": round(float(ag["color_mae_mean"]), 3),
                    "dots": round(float(ag["color_dots_mean"]), 1),
                    "bake_s": round(float(d["timing_s"]["bake_s"]), 1),
                    "total_s": round(float(d["timing_s"]["total"]), 1),
                }
            if row:
                out[part][r] = row
    Path(REPO / a.json).write_text(json.dumps(out, indent=1, ensure_ascii=False),
                                   encoding="utf-8")
    hdr = ("| 零件 | 档 | 片数 | base 1px | disp 1px | base 原 | disp 原 | "
           "base 点 | disp 点 | base 烘焙s | disp 烘焙s |")
    print(hdr)
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for part in PARTS:
        for r in RATIOS:
            row = out[part].get(r)
            if not row:
                continue
            b = row.get("base")
            d = row.get("displaced")

            def f(k, fmt="{:.3f}"):
                v = (b if k.startswith("b") else d)
                return fmt.format(v[k[1:]]) if v else "—"
            print(f"| {part} | {r} | {f('bpatches','{:.0f}')} | {f('bcolor_1px')} | "
                  f"{f('dcolor_1px')} | {f('bcolor')} | {f('dcolor')} | "
                  f"{f('bdots','{:.0f}')} | {f('ddots','{:.0f}')} | "
                  f"{f('bbake_s','{:.0f}')} | {f('dbake_s','{:.0f}')} |")
    print("wrote", a.json)


if __name__ == "__main__":
    main()
