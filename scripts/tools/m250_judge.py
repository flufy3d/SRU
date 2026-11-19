"""M2.50：按 m2_48_eval.compare 判一遍，同时按「+2 或 +2% 取大者」再判一遍孤立色点。

    python tmp/m250_judge.py <cand.json> <base.json>
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, r"D:\Projects\SRU")
sys.path.insert(0, r"D:\Projects\SRU\scripts")
import m2_48_eval as E48  # noqa: E402


def main():
    cand = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    base = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    items = E48.compare(cand, base)
    bad1 = {k: v for k, v in items.items() if not v["ok"]}
    # 第二种判法：孤立色点允许 max(+2, +2%)
    bad2 = {}
    for k, v in items.items():
        if k.rsplit(".", 1)[-1] != "color_dots":
            if not v["ok"]:
                bad2[k] = v
            continue
        lim = max(2.0, 0.02 * abs(float(v["base"])))
        if float(v["cand"]) > float(v["base"]) + lim:
            v = dict(v, ok=False, lim=lim)
            bad2[k] = v
    print(f"判定 A（原口径 +2 固定）：{len(items)-len(bad1)}/{len(items)} 通过")
    for k, v in bad1.items():
        print("  越线", k, json.dumps(v, ensure_ascii=False))
    print(f"判定 B（+2 或 +2% 取大者）：{len(items)-len(bad2)}/{len(items)} 通过")
    for k, v in bad2.items():
        if k not in bad1 or k.rsplit(".", 1)[-1] == "color_dots":
            print("  越线", k, json.dumps(v, ensure_ascii=False))
    # 孤立色点逐镜头表
    print("\n孤立色点（cand / base / 差）：")
    for k, v in items.items():
        if k.rsplit(".", 1)[-1] == "color_dots":
            print(f"  {k:34s} {int(v['cand']):5d} / {int(v['base']):5d} "
                  f"{int(v['delta']):+5d}")
    print("\n关键项：")
    for preset in ("upper", "face", "full", "face_closeup", "mouth_closeup"):
        c = cand["shots"].get(preset); b = base["shots"].get(preset)
        if not c or not b:
            continue
        print(f"  {preset:14s} color1px {c['color_mae_1px']:.2f} / {b['color_mae_1px']:.2f}"
              f"   color {c['color_mae']:.2f} / {b['color_mae']:.2f}"
              f"   dots {c['color_dots']} / {b['color_dots']}"
              f"   IoU {c['iou']:.4f} / {b['iou']:.4f}")
    co = cand.get("orbit") or {}; bo = base.get("orbit") or {}
    print(f"  orbit mean color1px {co.get('color_mae_1px_mean'):.3f} / "
          f"{bo.get('color_mae_1px_mean'):.3f}  worst "
          f"{co.get('color_mae_1px_worst'):.3f} / {bo.get('color_mae_1px_worst'):.3f}")
    print(f"  orbit mean dots {co.get('color_dots_mean'):.1f} / {bo.get('color_dots_mean'):.1f}")
    for frame in ("bust", "full"):
        cf = co.get(f"frame_{frame}") or {}; bf = bo.get(f"frame_{frame}") or {}
        for k in ("color_mae_1px_mean", "color_mae_mean", "color_dots_mean"):
            print(f"  orbit_{frame}.{k}: {cf.get(k):.3f} / {bf.get(k):.3f}")
    print("面片", cand.get("patches"), "控制点", cand.get("control_points"),
          "字节", cand.get("size_bytes"))


if __name__ == "__main__":
    main()
