"""M1.9：一帧周期的拆分与降周期方案的实测。

用法：
    .venv/Scripts/python.exe scripts/m1_9_cycles.py --asset tmp/m1_9_mingyue_8194.sru
    .venv/Scripts/python.exe scripts/m1_9_cycles.py --presets upper --top 20

输出：tmp/m1_9_cycles.json + 控制台的拆分表。
周期模型（M1.8）：顶点 1 + 四边形 12 + 缝合四边形 12 + 写入 2（平面法线时写入 1）。
所有统计用整数、按片用 np.bincount / np.add.at 聚合。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import m1_7c_reference as ref3  # noqa: E402
from sru import fill  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402

OUT = ROOT / "tmp" / "m1_9_cycles.json"


def patch_table(case, g_px=4.0, hiz=False, order=None, chord_px=None,
                cull_backface=False, double_sided=None, flip=None):
    prep = fill.prepare(case.ctrl_q, case.index, case.basis, case.cam_q,
                        fill.density_from_g(int(g_px * 16),
                                            int(chord_px * 16) if chord_px else 0),
                        order=order, cull_backface=cull_backface,
                        double_sided=double_sided, flip=flip)
    st = fill.stitch_prepared(prep)
    writes = fill._fill_quads(prep, "exact_interp", 0, "interp")
    frame = fill.render_prepared(prep, rule="exact_interp",
                                 hiz_block=8 if hiz else 0)
    W, H = prep.width, prep.height
    P = int(np.asarray(prep.accepted).size)
    qp = np.asarray(prep.qpatch, dtype=np.int64)
    wp = np.asarray(prep.vpatch, dtype=np.int64)
    wr = np.concatenate(writes["patch"]) if writes["patch"] else np.zeros(0, np.int64)
    pix = np.concatenate(writes["pixel"]) if writes["pixel"] else np.zeros(0, np.int64)
    wid = frame.patch_id
    cov = wid != -1
    nv = np.bincount(wp, minlength=P)
    nq = np.bincount(qp, minlength=P)
    nw = np.bincount(wr, minlength=P)
    nfin = np.bincount(wid[cov], minlength=P)
    # 该片写过的不重复像素数（覆盖过的像素）
    key = wr * (W * H) + pix
    uniq = np.unique(key)
    ncov = np.bincount(uniq // (W * H), minlength=P)
    cyc = nv + 12 * nq + 2 * nw
    ncu = int(getattr(prep, "cull_backface_count", 0))
    cyc_total = int(cyc.sum()) + 4 * ncu    # 背面剔除：每片 4 拍判定成本（假设）
    return dict(prep=prep, frame=frame, writes=writes, nv=nv, nq=nq, nw=nw, cyc_total=cyc_total,
                nfin=nfin, ncov=ncov, cyc=cyc, P=P, stitch=st,
                qseam=np.asarray(prep.qseam, dtype=bool), ncull=ncu,
                vnz=np.asarray(prep.vnz, dtype=np.int64),
                vsub=np.asarray(prep.vsub, dtype=np.int64),
                qsub=np.asarray(prep.qsub, dtype=np.int64))


def decompose_writes(t, case):
    """把写入拆成：胜出的写入 / 同片重复 / 跨片重复。

    「胜出的写入」按「该像素最终深度 + 最小发射序号」重新判定（与 _resolve 的裁决一致）；
    其余写入按它是否与最终胜者同一片分成「同片重复」与「跨片重复」。
    """
    pix = np.concatenate(t["writes"]["pixel"]) if t["writes"]["pixel"] else np.zeros(0, np.int64)
    wp = np.concatenate(t["writes"]["patch"]) if t["writes"]["patch"] else np.zeros(0, np.int64)
    dep = np.concatenate(t["writes"]["depth"]) if t["writes"]["depth"] else np.zeros(0, np.int64)
    wid = t["frame"].patch_id
    cov = wid != -1
    win = np.zeros(pix.size, dtype=bool)
    order = np.lexsort((np.arange(pix.size), dep, pix))
    ps = pix[order]
    first = np.concatenate(([True], ps[1:] != ps[:-1]))
    win[order[first]] = True
    winner_patch = wid.reshape(-1)[pix]
    same = (~win) & (wp == winner_patch)
    cross = (~win) & (wp != winner_patch)
    return dict(winners=int(win.sum()), losers_same=int(same.sum()),
                losers_cross=int(cross.sum()),
                writes=int(pix.size), covered=int(cov.sum()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", default="tmp/m1_9_mingyue_8194.sru")
    ap.add_argument("--presets", nargs="*", default=["upper", "face", "full"])
    ap.add_argument("--g", type=float, default=4.0)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--cull-backface", action="store_true",
                    help="单面片做片级保守背面剔除（每片 4 拍判定成本）")
    ap.add_argument("--json", type=Path, default=OUT)
    args = ap.parse_args(argv)
    asset = read_sru(ROOT / args.asset if not Path(args.asset).is_absolute() else args.asset)
    mats = [str(m.get("name", i)) if isinstance(m, dict) else str(m)
            for i, m in enumerate(asset.materials)]
    pm = np.asarray(asset.patch_material, dtype=np.int64).ravel()
    payload = {"asset": str(args.asset), "g_px": args.g, "presets": {}}
    for preset in args.presets:
        case = ref3.mingyue_cases([preset], asset_path=args.asset)[0]
        t = patch_table(case, args.g, cull_backface=args.cull_backface,
                        double_sided=np.asarray(asset.patch_double_sided),
                        flip=np.asarray(asset.patch_flip))
        cyc = int(t["cyc_total"])
        dec = decompose_writes(t, case)
        nfin = t["nfin"]
        nq = t["nq"]
        dead = nfin == 0
        print("\n=== %s（%d 片）===" % (preset, t["P"]), flush=True)
        print("  顶点 %d 四边形 %d（缝合 %d）写入 %d 周期 %d（%.2f 条单元）"
              % (t["nv"].sum(), nq.sum(), int(t["qseam"].sum()),
                 t["nw"].sum(), cyc, cyc / 2.5e6), flush=True)
        print("  写入拆分：胜出 %d / 同片重复 %d / 跨片重复 %d → %.2f 次/覆盖像素"
              % (dec["winners"], dec["losers_same"], dec["losers_cross"],
                 dec["writes"] / max(dec["covered"], 1)), flush=True)
        share = cyc / max(int(t["nv"].sum() + 12 * nq.sum() + 2 * t["nw"].sum()), 1)
        print("  完全看不见的片（最终 0 像素）：%d 片（%.1f%%），周期 %d（%.1f%%）"
              % (int(dead.sum()), 100.0 * dead.mean(),
                 int(t["cyc"][dead].sum()), 100.0 * t["cyc"][dead].sum() / max(int(t["cyc"].sum()), 1)),
              flush=True)
        for thr in (1, 2, 4, 8, 16, 64):
            m = nfin <= thr
            print("    最终 ≤%3d 像素：%5d 片 周期占比 %5.1f%%（四边形 %d）"
                  % (thr, int(m.sum()), 100.0 * t["cyc"][m].sum() / max(int(t["cyc"].sum()), 1),
                     int(nq[m].sum())), flush=True)
        # 背向：该片所有顶点的法线 nz <= 0
        back = np.zeros(t["P"], dtype=bool)
        np.logical_and.at(back, t["prep"].vpatch, t["vnz"] <= 0)
        anyfront = np.zeros(t["P"], dtype=bool)
        np.logical_or.at(anyfront, t["prep"].vpatch, t["vnz"] > 0)
        allback = back & ~anyfront
        print("  整片背向（所有顶点 nz≤0）：%d 片，周期 %d（%.1f%%）"
              % (int(allback.sum()), int(t["cyc"][allback].sum()),
                 100.0 * t["cyc"][allback].sum() / max(int(t["cyc"].sum()), 1)), flush=True)
        # 四边形状分布与每片四边形数
        print("  每片四边形数：中位 %d，p90 %d，max %d；最终≤4 像素的片平均四边形 %.1f"
              % (int(np.median(nq)), int(np.percentile(nq, 90)), int(nq.max()),
                 float(nq[nfin <= 4].mean()) if bool((nfin <= 4).any()) else 0.0), flush=True)
        idx = np.argsort(-t["cyc"])[: args.top]
        print("  最费周期的 %d 片：" % args.top)
        print("    片号  材质              四边形 覆盖像素 写入 最终 周期")
        for n in idx:
            print("    %5d  %-16s %5d %7d %5d %4d %7d"
                  % (n, mats[pm[n]][:16] if n < pm.size else "?",
                     nq[n], t["ncov"][n], t["nw"][n], nfin[n], t["cyc"][n]), flush=True)
        payload["presets"][preset] = dict(
            patches=int(t["P"]), vertices=int(t["nv"].sum()),
            quads=int(nq.sum()), seam=int(t["qseam"].sum()),
            writes=int(t["nw"].sum()), cycles=cyc, units=cyc / 2.5e6,
            culled=int(t["ncull"]),
            decompose=dec, dead=int(dead.sum()),
            dead_cycles=int(t["cyc"][dead].sum()),
            allback=int(allback.sum()), allback_cycles=int(t["cyc"][allback].sum()),
            small={str(thr): int((nfin <= thr).sum()) for thr in (1, 2, 4, 8, 16, 64)},
            small_cycles={str(thr): int(t["cyc"][nfin <= thr].sum())
                          for thr in (1, 2, 4, 8, 16, 64)},
            top=[dict(patch=int(n), material=mats[pm[n]] if n < pm.size else "?",
                      quads=int(nq[n]), cover=int(t["ncov"][n]), writes=int(t["nw"][n]),
                      final=int(nfin[n]), cycles=int(t["cyc"][n])) for n in idx])
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                             encoding="utf-8")
    print("\n数字：", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
