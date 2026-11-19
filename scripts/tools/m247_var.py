"""M2.47-A：手部变体实验（只烘 body_skin，快）。

变体：
  base   当前代码（M2.46 状态）
  sign   只加「命中面必须与本片法线同向」
  opp    只加「位移 ≤ 0.5 × 到另一层的距离」
  both   两条一起
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from sru.asset import bake as B  # noqa: E402
from sru.asset.compile import compile_asset, load_fitted_units  # noqa: E402
import m2_5_eval as E  # noqa: E402
import m247_hand as H  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402

HAND_UNIT_NAME = "body_skin_Body_p3"


def contour_stats(cover, ref_mask, x0=120):
    size = cover.shape[1]
    bottom = np.full(size, -1)
    for x in range(size):
        ys = np.nonzero(cover[:, x])[0]
        if ys.size:
            bottom[x] = ys.max()
    b = bottom[x0:].astype(np.float64)
    ok = b >= 0
    bb = b[ok]
    # 只统计「手」的下缘：y > 0.55*H 的部分
    sel = bb > 0.55 * cover.shape[0]
    bb = bb[sel]
    d1 = np.diff(bb)
    notches = int(((d1[:-1] < 0) & (d1[1:] > 0)).sum()) if bb.size > 2 else 0
    return {"bottom_p50": float(np.median(bb)) if bb.size else -1,
            "bottom_min": float(bb.min()) if bb.size else -1,
            "bottom_max": float(bb.max()) if bb.size else -1,
            "notches": notches,
            "jumps3": int((np.abs(d1) >= 3).sum()) if bb.size > 1 else 0,
            "outside": int((cover & ~ref_mask).sum()),
            "missing": int((ref_mask & ~cover).sum()),
            "cover": int(cover.sum())}


def main(variant: str):
    t0 = time.time()
    if variant == "base":
        B.DISP_OPP_CAP_RATIO = 0.5
        shared_sign = False
        cap = 0.0
    elif variant == "sign":
        shared_sign = True
        cap = 0.0
    elif variant == "opp":
        shared_sign = False
        cap = B.DISP_OPP_CAP_RATIO
    elif variant.startswith("opp"):
        shared_sign = False
        cap = float(variant[3:].replace("p", ".")) / 100.0
    else:
        shared_sign = True
        cap = B.DISP_OPP_CAP_RATIO

    # 用 monkeypatch 打开/关闭两条开关（共享边模式参数在 bake_asset 里传）
    src = B.bake_asset
    import inspect
    # 直接把常量切片：改 bake_asset 的调用参数不现实，这里改常量再包一层
    real_bp = B.bake_patch

    def bp(*args, **kw):
        kw["same_face_hits"] = shared_sign
        kw["opp_cap_ratio"] = cap
        return real_bp(*args, **kw)
    B.bake_patch = bp
    try:
        a = compile_asset(5000, fit=True, out=REPO / "tmp" / f"m247_asset_{variant}.sru",
                          rig=False, bake=True, bake_units=[HAND_UNIT_NAME],
                          disp_edge="shared")
    finally:
        B.bake_patch = real_bp
    print(variant, "compiled", round(time.time() - t0, 1), "s", flush=True)
    units = load_fitted_units(5000)
    cam, hb = H.hand_camera(units)
    model = load_model(H.DEFAULT_MODEL)
    punits = list(build_unit_set(model).units)
    cats, _ = E.category_table()
    ref_mask, *_ = E.rasterize_ref(punits, cam, cats)
    dm, cm, am = E.dense_maps(a)
    fr = H.render(a, cam, dm, cm, am)
    cover = np.asarray(fr.depth) != -1
    img = H.color_of(a, fr, cm)
    st = contour_stats(cover, ref_mask)
    st["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(st), flush=True)
    Image.fromarray(img).save(REPO / "tmp" / f"m247_var_{variant}.png")
    return st


if __name__ == "__main__":
    variants = sys.argv[1:] or ["base"]
    res_path = REPO / "tmp" / "m247_var.json"
    res = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}
    for v in variants:
        res[v] = main(v)
    res_path.write_text(json.dumps(res, indent=1), encoding="utf-8")
