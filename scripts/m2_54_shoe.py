#!/usr/bin/env python
"""M2.54 A1/C1：单个或多个连通分量的四向特写（原模型 | 若干资产）。

复用 `m2_54_audit.py` 的单分量取景与切片渲染：每个分量 4 个水平方向（0/90/180/270°）
+ 俯视，上排是只画该分量原三角网格的参考图，下面每排一个资产（带贴图 + 笼线框）。

    python scripts/m2_54_shoe.py --unit lower_body_Body_p1 --comp 1 2 \
        --ref tmp/m247_shared.sru \
        --asset zero=tmp/m247_zero.sru shared=tmp/m247_shared.sru \
        --out tmp/m254_shoe.png --size 320 --backend cuda

不写零件名/分量号：单元与分量编号都由命令行给。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sru import golden, xp  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402

import m2_5_eval as E  # noqa: E402
import m2_41_wireframe as W  # noqa: E402
import m2_42_rd as RD  # noqa: E402
import m2_52_comp as C  # noqa: E402
import m2_54_audit as A  # noqa: E402

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"


def render_comp(asset_path, unit, comp, views, cats, model, half_ref: Path,
                want_wire=True):
    """返回 [(up_ref, lo_asset), ...]，一个视角一组。"""
    asset = read_sru(asset_path)
    cage_dir = Path((asset.metadata or {}).get("cage_dir")
                    or (REPO / "tmp" / "cage_grid" / "5000"))
    if not cage_dir.is_absolute():
        cage_dir = REPO / cage_dir
    pu, pc, quads = A.cage_patch_table(asset, cage_dir)
    pids = [i for i, (u, c) in enumerate(zip(pu, pc))
            if u == unit.safe_name and int(c) == int(comp.index)]
    if not pids:
        raise SystemExit(f"{asset_path}: 没有 {unit.safe_name}#{comp.index} 的面片")
    sub, qloc, _used = A.subset_asset(asset, pids, quads)
    dm, cm, _am = E.dense_maps(sub)
    view_obj = C.UnitView(unit, comp)
    uvtex = E._unit_uv_and_tex([view_obj], model)
    out = []
    for view in views:
        cam = RD.view_camera(view)
        ref_mask, _rd, ref_rgb = RD.ref_for_view(
            half_ref / RD.part_key(C.make_key(unit.safe_name, comp.index)),
            view, [view_obj], model, cats, uvtex, cam)
        fr = RD.render_subset(sub, cam, disp=True, maps=(dm, cm, _am))
        rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
        rgb = np.asarray(rgb, np.uint8)
        keep = np.asarray(keep, bool) & (np.asarray(fr.depth) != -1)
        up = np.asarray(ref_rgb, np.uint8).copy()
        up[~ref_mask] = (245, 245, 248)
        lo = rgb.copy()
        lo[~keep] = (245, 245, 248)
        if want_wire:
            lo, _n, _t = W.overlay_cage(lo, sub, cam, np.asarray(fr.patch_id, np.int64),
                                        qloc, np.asarray(fr.depth, np.int64))
        out.append((up, lo))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.54 分量特写（原模型 | 资产…）")
    ap.add_argument("--unit", required=True)
    ap.add_argument("--comp", nargs="+", type=int, required=True)
    ap.add_argument("--ref", type=Path, default=REPO / "tmp" / "m247_shared.sru")
    ap.add_argument("--asset", nargs="*", default=None,
                    help="标签=路径；省略时用 --ref")
    ap.add_argument("--out", type=Path, default=REPO / "tmp" / "m254_shoe.png")
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--backend", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    a = ap.parse_args(argv)
    if a.backend == "cuda":
        xp.set_backend("cuda")
    assets = []
    for spec in (a.asset or [f"ref={a.ref}"]):
        label, _, path = spec.rpartition("=")
        assets.append((label or Path(path).stem, Path(path)))
    model = load_model(a.model)
    units = {u.safe_name: u for u in build_unit_set(model).units}
    unit = units[a.unit]
    cats, _ = E.category_table()
    half = REPO / "tmp" / "m254_audit" / "_ref" / f"s{int(a.size)}"
    size = int(a.size)
    for ci in a.comp:
        comp = next(c for c in unit.components if int(c.index) == int(ci))
        views = A.comp_views(comp.positions, size=size)
        rows = []
        labels = ["原模型"]
        ref_only = None
        for label, path in assets:
            panels = render_comp(path, unit, comp, views, cats, model, half)
            if ref_only is None:
                ref_only = [p[0] for p in panels]
            rows.append([p[1] for p in panels])
            labels.append(label)
        rows = [ref_only] + rows
        pad, head, cap = 6, 26, 18
        w = len(views) * size + (len(views) - 1) * pad + 2 * pad
        h = head + len(rows) * (size + cap) + pad * 2
        img = Image.new("RGB", (w, h), (30, 30, 34))
        d = ImageDraw.Draw(img)
        font = W.load_font(15)[0]
        d.text((pad, 5), f"{unit.safe_name}#{ci}  {len(comp.positions)} 顶点 / "
                         f"{len(comp.triangles)} 三角  （上：原模型，下：资产）",
               font=font, fill=(235, 235, 240))
        for r, (lab, panels) in enumerate(zip(labels, rows)):
            y = head + pad + r * (size + cap)
            d.text((pad, y - cap + 2), lab, font=font, fill=(210, 210, 220))
            for i, p in enumerate(panels):
                img.paste(Image.fromarray(p), (pad + i * (size + pad), y))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        out = a.out if len(a.comp) == 1 else a.out.with_name(
            f"{a.out.stem}_{unit.safe_name}_{ci}{a.out.suffix}")
        img.save(out)
        print(f"[shoe] {out}  ({img.width}×{img.height})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
