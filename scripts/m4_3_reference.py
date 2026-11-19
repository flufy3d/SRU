#!/usr/bin/env python
"""M4.3 离线参考：同一套面片几何（含位移）在光源空间的高密度超采样。

参考不是查看器（three.js 没有深度阴影），也不是 M4.2 的单层深度图：这里用
`dsm.build_light_samples` 在**裁出来的一块光源视锥**上按 `subsample` 倍超采样
（face / hair 是 8×8 = 64 子样本/生产纹素，upper / hand 是 4×4 = 16，
因为整幅画面的纹素范围太大、时间不够），每个子样本保留最多 8 层，再用
`nodes` 个节点存下来（不做 N=2/3/4 那种压缩；默认 16 个节点，远多于生产）。

输出 `tmp/m43/ref_<tag>.npz`（z / tau）与 `tmp/m43/ref_<tag>.json`（裁剪参数、
统计），供 `scripts/m4_3_final.py` 查询。

  .venv/Scripts/python.exe scripts/m4_3_reference.py --tag face
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import m4_2_shadow as M  # noqa: E402
from sru import dsm, shadow as SH  # noqa: E402

OUT = REPO / "tmp" / "m43"

CAMS = dict(M.CAMS)
CAMS.update({
    "eye": (0.0, 1.50, 0.50, 0.07, 1.49, 0.06, 12.0),
    "chest": (0.42, 1.18, 1.05, 0.0, 1.02, 0.02, 26.0),
})

# tag -> (tx0, ty0, 生产纹素数, subsample)。窗口按相机覆盖的光源纹素包围盒
# 外扩 24–32 纹素得到（见结果文档第 3 节）。
CROPS = {
    "face": (252, 248, 256, 8),
    "hair": (296, 232, 192, 8),
    "eye": (316, 312, 128, 8),
    "upper": (96, 240, 704, 4),
    "hand": (320, 280, 448, 4),
    "chest": (240, 300, 384, 4),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M4.3 高密度离线参考")
    ap.add_argument("--tag", default="face", choices=tuple(CROPS))
    ap.add_argument("--asset", type=Path, default=M.ASSET)
    ap.add_argument("--nodes", type=int, default=16)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--sub", type=int, default=None)
    ap.add_argument("--crop", type=int, nargs=4, default=None,
                    metavar=("TX0", "TY0", "N", "SUB"))
    ap.add_argument("--lightyaw", type=float, default=0.0)
    ap.add_argument("--lightpitch", type=float, default=0.0)
    args = ap.parse_args(argv)
    tx0, ty0, n, sub = args.crop or CROPS[args.tag]
    if args.sub:
        sub = int(args.sub)
    sc = M.Scene(args.asset)
    size = (800, 600)
    cam = M.make_camera(CAMS[args.tag], size)
    frame, camq = sc.camera_pass(cam)
    fr = SH.fit_light_camera(sc.ctrl, M.key_dir(args.lightyaw, args.lightpitch), 1024)
    crop = dsm.crop_frustum(fr, tx0, ty0, n)
    pa = dsm.patch_shadow_alpha(sc.asset)
    t0 = time.time()
    samples = dsm.build_light_samples(
        sc.asset, sc.ctrl, crop, disp_map=sc.dm, subsample=sub,
        layers=args.layers, g_px=16, patch_alpha=pa)
    t1 = time.time()
    ref = dsm.compress(samples, args.nodes)
    t2 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"ref_{args.tag}.npz", z=ref.z, tau=ref.tau)
    meta = {
        "tag": args.tag, "camera": list(CAMS[args.tag]),
        "lightyaw": args.lightyaw, "lightpitch": args.lightpitch,
        "crop": {"tx0": int(tx0), "ty0": int(ty0), "texels": int(n),
                 "subsample": int(sub), "texel_mm": crop.texel_q12 * 1000.0 / 4096.0,
                 "samples_per_texel": int(sub) ** 2},
        "nodes": int(args.nodes), "layers": int(args.layers),
        "samples": samples.stats, "ref_stats": ref.stats,
        "seconds_build": round(t1 - t0, 2), "seconds_compress": round(t2 - t1, 2),
    }
    (OUT / f"ref_{args.tag}.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    vis, hit = dsm.query(frame, camq, ref, dsm.DSMParams(nodes=args.nodes))
    np.save(OUT / f"ref_vis_{args.tag}.npy", np.asarray(vis))
    np.save(OUT / f"ref_hit_{args.tag}.npy", np.asarray(hit))
    print(json.dumps({k: meta[k] for k in ("tag", "crop", "seconds_build",
                                           "seconds_compress")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
