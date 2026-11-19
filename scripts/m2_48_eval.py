#!/usr/bin/env python
"""M2.48 整套口径的画面评估：三个验收镜头 + 一圈环绕视角。

对一个 .sru 资产量：
  - 三个验收镜头（`scripts/m2_5_eval.py --asset` 的同一套口径，800×600）：
    轮廓重合度（IoU）、类别一致率、深度中位 / 95 分位、颜色误差（1 像素口径 / 原口径）；
  - 环绕视角（512×512）：水平 8 个方向 + 俯 20° 的 4 个方向，**胸像与全身两种取景**，
    共 24 个视角，同样的指标，取平均与最差（IoU/类别取最小，误差取最大）。
    相机由验收镜头的 eye/target 绕 Y 轴旋转得到（距离、fov 与验收镜头相同）；
  - 可选：表情转移通过数（`scripts/m2_6_rig.py`）与变形后不裂（`scripts/m2_47_deform.py`，
    胸像镜头）。

参考 = 原三角网格在同一相机下的光栅（`m2_5_eval.rasterize_ref`），按视角缓存在
`tmp/m248_eval/ref/<视角>.npz`，所以同一组视角只算一次。

    python scripts/m2_48_eval.py --asset tmp/m248_final.sru --tag final
    python scripts/m2_48_eval.py --asset tmp/m247_zero.sru --tag zero --baseline tmp/m247_zero.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from sru import golden, quantize  # noqa: E402
from sru.asset.format import read_sru  # noqa: E402
from sru.asset.parts import build_unit_set, load_model  # noqa: E402
from sru.raster import Camera, look_at  # noqa: E402

import m2_5_eval as E  # noqa: E402

DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"
REF_DIR = REPO / "tmp" / "m248_eval" / "ref"

SHOT_SIZE = {"upper": (800, 600), "face": (800, 600), "full": (800, 600),
             "face_closeup": (420, 420), "mouth_closeup": (480, 480)}
ORBIT_SIZE = 512
# M2.49：孤立色点。每像素的颜色差先按 1 像素错位口径取 (3x3) 邻域最小，
# 超过 COLOR_DOT_THRESHOLD 且 3x3 窗口里多数像素不超阈 -> 孤立色点。
COLOR_DOT_THRESHOLD = 40.0
COLOR_DOT_MAX_BAD_NEIGHBORS = 4      # 3x3 窗口（含自己）里超过阈值的像素上限
CLOSEUP_SHOTS = ("face_closeup", "mouth_closeup")
ORBIT_AZIMUTHS = (0, 45, 90, 135, 180, 225, 270, 315)
ORBIT_TOP_AZIMUTHS = (0, 90, 180, 270)
ORBIT_TOP_ELEV = 20.0
ORBIT_FRAMES = ("bust", "full")          # 取景：胸像 / 全身
ORBIT_FRAME_PRESET = {"bust": "upper", "full": "full"}

# 验收门槛（相对旧模式基线 tmp/m247_zero.sru）
TOL_IOU = 0.0005
TOL_CAT = 0.0005
TOL_REL = 0.02
TOL_HOLE = 0.0005                        # 0.05%
METRICS = ("iou", "category_agreement", "depth_median_mm", "depth_p95_mm",
           "color_mae_1px", "color_mae", "color_dots")


def direction_vector(azimuth_deg, elevation_deg):
    """从目标指向相机的单位方向（方位 0 = +z，仰角为正时在目标上方）。"""
    a = math.radians(float(azimuth_deg))
    e = math.radians(float(elevation_deg))
    ce = math.cos(e)
    return np.array([ce * math.sin(a), math.sin(e), ce * math.cos(a)], np.float64)


def orbit_camera(preset, azimuth_deg, elevation_deg, size=ORBIT_SIZE):
    eye, target, fov = E.PRESETS[preset]
    eye = np.asarray(eye, np.float64)
    target = np.asarray(target, np.float64)
    dist = float(np.linalg.norm(eye - target))
    e = target + direction_vector(azimuth_deg, elevation_deg) * dist
    return Camera(width=int(size), height=int(size), fov_y_deg=float(fov),
                  view=look_at(tuple(e), tuple(target)))


def view_list(shots=("upper", "face", "full"), orbit=True):
    """[(视角名, 类别, 相机)]：类别是 shot / orbit。"""
    out = []
    for preset in shots:
        if preset in CLOSEUP_SHOTS:
            continue                    # 近景相机需要模型单元，在 Harness 里加
        w, h = SHOT_SIZE[preset]
        out.append((f"shot_{preset}", "shot",
                    E.make_camera(preset, w, h), preset))
    if orbit:
        for frame in ORBIT_FRAMES:
            preset = ORBIT_FRAME_PRESET[frame]
            for az in ORBIT_AZIMUTHS:
                out.append((f"{frame}_h{int(az):03d}", "orbit",
                            orbit_camera(preset, az, 0.0), frame))
            for az in ORBIT_TOP_AZIMUTHS:
                out.append((f"{frame}_t20_{int(az):03d}", "orbit",
                            orbit_camera(preset, az, ORBIT_TOP_ELEV), frame))
    return out


def closeup_camera(name, units, model):
    """近景相机：脸部与 `scripts/m2_48_cmp.py` 的 face 相同；嘴部沿用
    `scripts/tools/exprcmp.py` 的机位（fov 4°、cy 1.45、480×480）。"""
    from sru.raster import Camera, look_at
    if name == "face_closeup":
        import m2_46_cmp as C46
        w, h = SHOT_SIZE[name]
        return C46.cameras(units, model, w)["face"]
    if name == "mouth_closeup":
        w, h = SHOT_SIZE[name]
        return Camera(width=w, height=h, fov_y_deg=4.0,
                      view=look_at((0.0, 1.45, 1.45), (0.0, 1.45, 0.0)))
    raise KeyError(name)


# --------------------------------------------------------------------------- #
# 参考图与单视角度量
# --------------------------------------------------------------------------- #

def color_shift_map(rgb, ref_rgb, ref_mask, radius=1):
    """每个像素在参考图 (2r+1)² 邻域里的最小三通道平均差（1 像素错位口径）。"""
    g = np.asarray(rgb, dtype=np.float64)
    r = np.asarray(ref_rgb, dtype=np.float64)
    h, w = r.shape[:2]
    best = np.full((h, w), np.inf)
    R = int(radius)
    rp = np.pad(r, ((R, R), (R, R), (0, 0)), mode="edge")
    mp = np.pad(np.asarray(ref_mask, dtype=bool), ((R, R), (R, R)), constant_values=False)
    for dy in range(2 * R + 1):
        for dx in range(2 * R + 1):
            d = np.abs(g - rp[dy:dy + h, dx:dx + w]).mean(axis=-1)
            d[~mp[dy:dy + h, dx:dx + w]] = np.inf
            best = np.minimum(best, d)
    return best


def isolated_color_dots(rgb, ref_rgb, mask, ref_mask, cat, cats,
                        threshold=COLOR_DOT_THRESHOLD,
                        max_bad=COLOR_DOT_MAX_BAD_NEIGHBORS):
    """孤立色点：1 像素错位口径的颜色差 > threshold，且 3×3 窗口里多数像素不超阈。

    返回 (总数, {类别名: 数量})。`mask` 是「两边都有覆盖且类别一致」的像素（与
    `color_mae_1px` 同一个集合），所以轮廓/遮挡差 1 像素的地方不会算进来。
    阈值与邻域判据见模块顶部的 COLOR_DOT_*。
    """
    mask = np.asarray(mask, dtype=bool)
    best = color_shift_map(rgb, ref_rgb, ref_mask, radius=1)
    bad = mask & np.isfinite(best) & (best > float(threshold))
    h, w = mask.shape
    cnt = np.zeros((h, w), np.int32)
    p = np.pad(bad.astype(np.int32), 1)
    for dy in range(3):
        for dx in range(3):
            cnt += p[dy:dy + h, dx:dx + w]
    iso = bad & (cnt <= int(max_bad))
    by_cat = {}
    if iso.any():
        c = np.asarray(cat)[iso]
        for ci, n in zip(*np.unique(c, return_counts=True)):
            by_cat[cats[int(ci)] if int(ci) >= 0 else "其它"] = int(n)
    return int(iso.sum()), by_cat


class Harness:
    """原模型参考图（按视角缓存）+ 资产渲染度量。"""

    def __init__(self, model_path: Path = DEFAULT_MODEL, ref_dir: Path = REF_DIR,
                 shots=("upper", "face", "full"), orbit=True):
        self.views = view_list(shots, orbit)
        self.ref_dir = Path(ref_dir)
        self._model = load_model(model_path)
        self.units = list(build_unit_set(self._model).units)
        self.cats, _ = E.category_table()
        self._uvtex = None
        for preset in shots:
            if preset in CLOSEUP_SHOTS:
                cam = closeup_camera(preset, self.units, self._model)
                self.views.append((f"shot_{preset}", "shot", cam, preset))

    @property
    def uvtex(self):
        if self._uvtex is None:
            self._uvtex = E._unit_uv_and_tex(self.units, self._model)
        return self._uvtex

    def ref(self, name, cam, force=False):
        p = self.ref_dir / f"{name}.npz"
        if p.exists() and not force:
            d = np.load(p)
            return (np.asarray(d["mask"], bool), np.asarray(d["cat"], np.int32),
                    np.asarray(d["depth"], np.float64), np.asarray(d["rgb"], np.uint8))
        mask, cat, depth, rgb = E.rasterize_ref(self.units, cam, self.cats, self.uvtex)
        p.parent.mkdir(parents=True, exist_ok=True)
        # 原子写：多个评估进程并行时可能同时算同一个视角，靠 os.replace 保证
        # 读到的永远是完整文件。
        tmp = p.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(tmp, mask=mask, cat=cat, depth=depth.astype(np.float32), rgb=rgb)
        os.replace(tmp, p)
        return mask, cat, depth, rgb

    def prepare_refs(self, names=None, force=False, verbose=True):
        for name, kind, cam, _frame in self.views:
            if names is not None and name not in names:
                continue
            t0 = time.time()
            self.ref(name, cam, force=force)
            if verbose:
                print(f"[ref] {name:16s} {time.time()-t0:.1f}s", flush=True)

    def measure(self, asset, cam, ref, want_image=False, maps=None):
        rmask, rcat, rdepth, rrgb = ref
        dm, cm, am = maps if maps is not None else E.dense_maps(asset)
        t0 = time.time()
        frame = golden.render_stencil(
            np.asarray(asset.control_points, dtype=np.int64),
            asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
            asset.stencil_weights,
            quantize.quantize_camera(cam, rate=1.0),
            stencil_frac_bits=int(asset.stencil_frac_bits),
            double_sided=np.asarray(asset.patch_double_sided),
            flip=np.asarray(asset.patch_flip), visibility="microquad",
            disp_map=dm, disp_step_q16=np.asarray(asset.bake_disp_step_q16, np.int64),
            alpha_map=am, alpha_threshold=128, normal_after_disp="keep",
            disp_edge=asset.disp_edge)
        gmask = np.asarray(frame.depth) != -1
        gdepth = np.asarray(frame.depth, dtype=np.float64) / 65536.0
        gcat = E.golden_cat(frame, asset, self.cats)
        m = E.metrics(gmask, gcat, gdepth, rmask, rcat, rdepth, self.cats)
        rgb, keep = golden.deferred_color(frame, color_map=cm, alpha_map=None,
                                          ambient=255, diffuse=0)
        rgb = np.asarray(rgb, np.uint8)
        bothc = np.asarray(keep, bool) & rmask & (gcat == rcat)
        m["color_mae"] = (float(np.abs(rgb[bothc].astype(np.float64)
                                      - rrgb[bothc].astype(np.float64)).mean())
                          if bothc.any() else 0.0)
        m["color_mae_1px"] = E.color_mae_shift(rgb, rrgb, bothc, rmask, radius=1)
        dots, dots_cat = isolated_color_dots(rgb, rrgb, bothc, rmask, gcat, self.cats)
        m["color_dots"] = dots
        m["color_dots_by_cat"] = dots_cat
        m["covered_pixels"] = int(gmask.sum())
        m["render_s"] = round(time.time() - t0, 2)
        out = {k: m[k] for k in METRICS}
        out["color_dots_by_cat"] = dots_cat
        if want_image:
            out["_rgb"] = rgb
            out["_mask"] = gmask
        return out

    def eval_asset(self, asset_path, verbose=True, tags=None):
        asset = read_sru(asset_path)
        res = {"asset": str(asset_path), "control_points": int(asset.num_control_points),
               "patches": int(asset.num_patches),
               "size_bytes": int(Path(asset_path).stat().st_size),
               "shots": {}, "orbit": {}, "orbit_views": {}, "seconds": {}}
        t_all = time.time()
        maps = E.dense_maps(asset)
        for name, kind, cam, frame in self.views:
            if tags is not None and name not in tags:
                continue
            t0 = time.time()
            ref = self.ref(name, cam)
            m = self.measure(asset, cam, ref, maps=maps)
            res["seconds"][name] = round(time.time() - t0, 2)
            if kind == "shot":
                preset = frame
                res["shots"][preset] = m
            else:
                res["orbit_views"][name] = {**m, "frame": frame}
            if verbose:
                print(f"[{Path(asset_path).stem}] {name:16s} IoU {m['iou']:.4f} "
                      f"cat {m['category_agreement']:.4f} depth "
                      f"{m['depth_median_mm']:.3f}/{m['depth_p95_mm']:.2f} "
                      f"color {m['color_mae_1px']:.2f}/{m['color_mae']:.2f} "
                      f"{res['seconds'][name]:.1f}s", flush=True)
        if res["orbit_views"]:
            res["orbit"] = aggregate_orbit(res["orbit_views"])
        res["seconds"]["total"] = round(time.time() - t_all, 1)
        return res


def aggregate_orbit(views):
    out = {}
    for k in METRICS:
        vals = [float(v[k]) for v in views.values()]
        out[k + "_mean"] = float(np.mean(vals))
        out[k + "_worst"] = (float(min(vals)) if k in ("iou", "category_agreement")
                             else float(max(vals)))
    for frame in ORBIT_FRAMES:
        sub = {n: v for n, v in views.items() if v.get("frame") == frame}
        if not sub:
            continue
        out[f"frame_{frame}"] = {}
        for k in METRICS:
            vals = [float(v[k]) for v in sub.values()]
            out[f"frame_{frame}"][k + "_mean"] = float(np.mean(vals))
            out[f"frame_{frame}"][k + "_worst"] = (
                float(min(vals)) if k in ("iou", "category_agreement") else float(max(vals)))
    # 孤立色点按类别汇总（所有环绕视角相加），便于看是哪个零件在冒点
    by_cat = {}
    for v in views.values():
        for c, n in (v.get("color_dots_by_cat") or {}).items():
            by_cat[c] = by_cat.get(c, 0) + int(n)
    if by_cat:
        out["color_dots_by_cat"] = by_cat
    return out


# --------------------------------------------------------------------------- #
# 门槛判定
# --------------------------------------------------------------------------- #

def _rel(a, b):
    return (float(a) - float(b)) / max(abs(float(b)), 1e-9)


def compare(cand: dict, base: dict, tol_iou=TOL_IOU, tol_cat=TOL_CAT, tol_rel=TOL_REL):
    """逐项判定：IoU/类别不低于基线（允许 tol），误差不高于基线（允许 tol_rel）。"""
    items = {}

    def add(name, c, b):
        if c is None or b is None:
            return
        metric = name.rsplit(".", 1)[-1]      # 项目名是 "<镜头/汇总>.<指标>"
        if metric == "color_dots":
            # 孤立色点：验收镜头（含近景）允许 +2 个；环绕汇总按 +2% 判定。
            lim = 2.0 if name.startswith("shot_") else max(2.0, 0.02 * abs(float(b)))
            items[name] = {"cand": float(c), "base": float(b),
                           "delta": float(c) - float(b), "rel": _rel(c, b),
                           "ok": bool(float(c) <= float(b) + lim)}
            return
        if metric in ("iou", "category_agreement"):
            tol = tol_iou if metric == "iou" else tol_cat
            delta = float(c) - float(b)
            items[name] = {"cand": float(c), "base": float(b), "delta": delta,
                           "ok": bool(delta >= -tol)}
        else:
            rel = _rel(c, b)
            items[name] = {"cand": float(c), "base": float(b), "rel": rel,
                           "ok": bool(rel <= tol_rel)}

    for preset, m in cand.get("shots", {}).items():
        bm = (base.get("shots") or {}).get(preset)
        if not bm:
            continue
        for k in METRICS:
            add(f"shot_{preset}.{k}", m.get(k), bm.get(k))
    co = cand.get("orbit") or {}
    bo = base.get("orbit") or {}
    for k in METRICS:
        add(f"orbit_mean.{k}", co.get(k + "_mean"), bo.get(k + "_mean"))
        add(f"orbit_worst.{k}", co.get(k + "_worst"), bo.get(k + "_worst"))
    for frame in ORBIT_FRAMES:
        cf = co.get(f"frame_{frame}") or {}
        bf = bo.get(f"frame_{frame}") or {}
        for k in METRICS:
            add(f"orbit_{frame}_mean.{k}", cf.get(k + "_mean"), bf.get(k + "_mean"))
            add(f"orbit_{frame}_worst.{k}", cf.get(k + "_worst"), bf.get(k + "_worst"))
    return items


def compare_checks(extra: dict, base_extra: dict):
    """表情通过数与破洞率的判定。"""
    items = {}
    if "rig_passed" in extra:
        items["rig_passed"] = {"cand": int(extra["rig_passed"]),
                               "base": int(base_extra.get("rig_passed", 40)),
                               "ok": bool(int(extra["rig_passed"]) >=
                                          int(base_extra.get("rig_passed", 40)))}
    if "hole_rate" in extra:
        hr = float(extra["hole_rate"])
        items["hole_rate"] = {"cand": hr, "base": float(base_extra.get("hole_rate", 0.0)),
                              "ok": bool(hr <= TOL_HOLE)}
    return items


def summary_row(res: dict) -> dict:
    out = {"asset": res.get("asset"), "control_points": res.get("control_points"),
           "patches": res.get("patches"), "size_bytes": res.get("size_bytes")}
    for preset, m in (res.get("shots") or {}).items():
        for k in METRICS:
            out[f"{preset}.{k}"] = m.get(k)
    o = res.get("orbit") or {}
    for k in METRICS:
        out[f"orbit_mean.{k}"] = o.get(k + "_mean")
        out[f"orbit_worst.{k}"] = o.get(k + "_worst")
    out.update({k: v for k, v in (res.get("extra") or {}).items()})
    return out


# --------------------------------------------------------------------------- #
# 可选：表情转移 / 变形后不裂
# --------------------------------------------------------------------------- #

def run_rig_check(cage_dir: Path, fit_dir: Path | None, budget=5000,
                  model_path: Path = DEFAULT_MODEL, verbose=True) -> dict:
    import m2_6_rig as R
    from sru.asset.vrm import load_vrm
    model = load_vrm(model_path)
    st = R.evaluate_budget(model, budget, all_direct=True, skin_direct=True,
                           verbose=verbose, cage_dir=Path(cage_dir),
                           fit_dir=(Path(fit_dir) if fit_dir else None))
    return {"rig_passed": int(len(st["passed"])),
            "rig_total": int(len(st["passed"]) + len(st["failed"])),
            "rig_failed": list(st["failed"]),
            "rig_control_points": int(st["control_points"]),
            "rig_face_control_points": int(st["face_control_points"])}


def run_deform_check(asset_path: Path, tag: str, shots=("upper",),
                     out_dir: Path = REPO / "tmp") -> dict:
    out = Path(out_dir) / f"m248_deform_{tag}.json"
    cmd = [sys.executable, "-X", "utf8", str(REPO / "scripts" / "m2_47_deform.py"),
           "--asset", str(asset_path), "--tag", tag, "--shots", *shots,
           "--out", str(out)]
    subprocess.run(cmd, check=True)
    d = json.loads(out.read_text(encoding="utf-8"))
    worst_hole = 0.0
    worst_seam = 0
    for shot, frames in d.get("shots", {}).items():
        for name, r in frames.items():
            worst_hole = max(worst_hole, float(r["new"]["internal_hole_rate"]))
            worst_seam = max(worst_seam, int(r["seam"].get("cross_patch_xy_dev_nonzero", 0)))
    return {"hole_rate": worst_hole, "seam_inconsistent": worst_seam,
            "deform_json": str(out)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="M2.48 整套口径评估")
    ap.add_argument("--asset", type=Path, required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--shots", nargs="+",
                    default=["upper", "face", "full", "face_closeup", "mouth_closeup"])
    ap.add_argument("--no-orbit", action="store_true")
    ap.add_argument("--views", nargs="+", default=None,
                    help="只评这些视角（视角名，见 view_list；默认全部）")
    ap.add_argument("--prepare-refs", action="store_true",
                    help="只算/刷新参考图，不评估资产")
    ap.add_argument("--force-refs", action="store_true")
    ap.add_argument("--rig-cage-dir", type=Path, default=None)
    ap.add_argument("--rig-fit-dir", type=Path, default=None)
    ap.add_argument("--rig", action="store_true", help="跑表情转移验收（较慢）")
    ap.add_argument("--deform", action="store_true", help="跑变形后不裂（胸像，较慢）")
    ap.add_argument("--baseline", type=Path, default=None, help="基线 json（判定用）")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    h = Harness(a.model, shots=tuple(a.shots), orbit=not a.no_orbit)
    if a.prepare_refs:
        h.prepare_refs(force=a.force_refs, verbose=not a.quiet)
        return 0
    res = h.eval_asset(a.asset, verbose=not a.quiet,
                       tags=(set(a.views) if a.views else None))
    extra = {}
    if a.rig:
        if a.rig_cage_dir is None:
            raise SystemExit("--rig 需要 --rig-cage-dir")
        extra.update(run_rig_check(a.rig_cage_dir, a.rig_fit_dir))
    if a.deform:
        extra.update(run_deform_check(a.asset, a.tag or a.asset.stem))
    if extra:
        res["extra"] = extra
    out = a.out or (REPO / "tmp" / "m248_eval" / f"{a.tag or a.asset.stem}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")
    if a.baseline is not None:
        base = json.loads(Path(a.baseline).read_text(encoding="utf-8"))
        items = compare(res, base)
        items.update(compare_checks(extra, base.get("extra") or {}))
        bad = {k: v for k, v in items.items() if not v["ok"]}
        print(f"判定：{len(items) - len(bad)}/{len(items)} 项通过")
        for k, v in bad.items():
            print(f"  越线 {k}: {json.dumps(v, ensure_ascii=False)}")
        res["_checks"] = items
        out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
