#!/usr/bin/env python
"""M4.3 Deep Shadow Maps：出图、误差、扫描线、光向/运动稳定性。

参考由 `scripts/m4_3_reference.py` 生成（face/hair 8×8 子样本/纹素，
upper/hand 4×4）。本脚本的生产 DSM 用 1024² 纹素、4×4 子样本、每子样本最多
4 层；节点数 N 可切换（2/3/4/8）。

  .venv/Scripts/python.exe scripts/m4_3_final.py build --tag face
  .venv/Scripts/python.exe scripts/m4_3_final.py compare --tags face --nodes 2,3,4,8
  .venv/Scripts/python.exe scripts/m4_3_final.py figures --tags face,upper,hair,hand
  .venv/Scripts/python.exe scripts/m4_3_final.py profile --tag face
  .venv/Scripts/python.exe scripts/m4_3_final.py sweep
  .venv/Scripts/python.exe scripts/m4_3_final.py motion

输出：tmp/m43/*.json / *.npy / *.png；docs/images/m4_3_*.png（单张 ≤2400 宽）。
查看器 capture 由 `scripts/m3_3_shot_server.py` 接收（见结果文档的命令）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import m4_2_shadow as M  # noqa: E402
import m4_2_final as F  # noqa: E402
from sru import dsm, golden, shade  # noqa: E402
from sru import shadow as SH  # noqa: E402

OUT = REPO / "tmp" / "m43"
IMAGES = REPO / "docs" / "images"
CAP42 = REPO / "tmp" / "m42" / "final"
CAP43 = OUT / "cap"

CAMS = dict(M.CAMS)
CAMS.update({
    # 睫毛 / 眼部特写：相机贴近右眼，看睫毛和刘海尖投在眼白/脸上的影子
    "eye": (0.0, 1.50, 0.50, 0.07, 1.49, 0.06, 12.0),
    # 发梢落在胸口和手臂上：从右前方看发梢与袖子
    "chest": (0.42, 1.18, 1.05, 0.0, 1.02, 0.02, 26.0),
})
VIEWER = {
    "face": CAP42 / "m42f_face_0000.png",
    "upper": CAP42 / "m42f_upper_0000.png",
    "hair": CAP42 / "m42f_hair_0000.png",
    "hand": CAP42 / "m42f_hand_0000.png",
    "eye": CAP43 / "m43_eye_0000.png",
    "chest": CAP43 / "m43_chest_0000.png",
}
KEY_VIEWER = {
    "face": CAP42 / "m42f_key_face_0000.png",
    "upper": CAP42 / "m42f_key_upper_0000.png",
    "hair": CAP43 / "m43_key_hair_0000.png",
    "hand": CAP43 / "m43_key_hand_0000.png",
    "eye": CAP43 / "m43_key_eye_0000.png",
    "chest": CAP43 / "m43_key_chest_0000.png",
}


# --------------------------------------------------------------------------- #
# 场景 / 缓存
# --------------------------------------------------------------------------- #


class M43:
    def __init__(self, asset=M.ASSET):
        self.sc = M.Scene(asset)
        self._frames = {}
        self._samples = {}

    def frame(self, tag, ctrl=None, frame_id=None):
        key = (tag, frame_id)
        if key not in self._frames:
            cam = M.make_camera(CAMS[tag], (800, 600))
            frame, camq = self.sc.camera_pass(cam, ctrl=ctrl)
            self._frames[key] = (frame, camq)
        return self._frames[key]

    def mats(self, frame):
        d = golden.unpack_gbuffer(np.asarray(frame.gbuffer))
        pid = np.asarray(d["patch_id"], np.int64)
        pm = np.asarray(self.sc.asset.patch_material, np.int64)
        return pm[np.clip(pid, 0, len(pm) - 1)], pid

    def samples(self, tag, yaw=0.0, pitch=0.0, ctrl=None, frame_id=None,
                rebuild=False):
        sid = "static" if frame_id is None else f"f{int(frame_id)}"
        key = (tag, float(yaw), float(pitch), sid)
        if key in self._samples and not rebuild:
            return self._samples[key]
        path = OUT / f"samples_{tag}_y{int(yaw):03d}_p{int(pitch):+03d}_{sid}.npz"
        meta_path = path.with_suffix(".json")
        if path.exists() and not rebuild:
            d = np.load(path)
            stats = json.loads(meta_path.read_text(encoding="utf-8")) \
                if meta_path.exists() else {}
            s = dsm.LightSamples(z=d["z"], alpha=d["a"],
                                 frustum=None, stats=stats)
        else:
            fr = SH.fit_light_camera(self.sc.ctrl if ctrl is None else ctrl,
                                     M.key_dir(yaw, pitch), 1024)
            pa = dsm.patch_shadow_alpha(self.sc.asset)
            t0 = time.time()
            s = dsm.build_light_samples(
                self.sc.asset, self.sc.ctrl if ctrl is None else ctrl, fr,
                disp_map=self.sc.dm, subsample=4, layers=4, g_px=16,
                patch_alpha=pa)
            s.stats["seconds_build"] = round(time.time() - t0, 2)
            OUT.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, z=s.z, a=s.alpha)
            meta_path.write_text(json.dumps(s.stats, indent=2,
                                            ensure_ascii=False), encoding="utf-8")
        s.frustum = SH.fit_light_camera(self.sc.ctrl if ctrl is None else ctrl,
                                        M.key_dir(yaw, pitch), 1024)
        self._samples[key] = s
        return s

    def dsm(self, tag, nodes=4, **kw):
        s = self.samples(tag, **kw)
        return dsm.compress(s, nodes)

    def single(self, tag, yaw=0.0, pitch=0.0, ctrl=None, frame_id=None):
        frame, camq = self.frame(tag, ctrl=ctrl, frame_id=frame_id)
        fr = SH.fit_light_camera(self.sc.ctrl if ctrl is None else ctrl,
                                 M.key_dir(yaw, pitch), 1024)
        light = SH.render_light_depth(self.sc.asset,
                                      self.sc.ctrl if ctrl is None else ctrl, fr,
                                      disp_map=self.sc.dm, g_px=16)
        vis = np.asarray(SH.query(frame, camq, light, SH.ShadowParams())[0])
        return vis, light

    def ref(self, tag):
        p = OUT / f"ref_vis_{tag}.npy"
        h = OUT / f"ref_hit_{tag}.npy"
        if not p.exists():
            return None, None
        return np.load(p), np.load(h)

    def receiver_masks(self, tag):
        frame, camq = self.frame(tag)
        mat, pid = self.mats(frame)
        cov = np.asarray(frame.depth) != -1
        ndl = M.ndl_q8(frame, 0.0, 0.0)
        lit = cov & (ndl > 26)
        out = {"all": lit}
        for cls in ("skin", "hair", "eye", "cloth"):
            m = np.zeros(pid.shape, bool)
            for i, row in enumerate(self.sc.asset.materials):
                if str(row.get("shade_class", "")) == cls:
                    m |= mat == i
            out[cls] = lit & m
        return out, cov, ndl


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #


def err_stats(v, ref, mask):
    if mask.sum() == 0:
        return {"px": 0}
    e = np.abs(np.asarray(v, np.float64) - np.asarray(ref, np.float64))[mask] / 256.0
    return {"px": int(mask.sum()), "mae": float(e.mean()),
            "p95": float(np.percentile(e, 95)), "max": float(e.max()),
            "mean_vis": float(np.asarray(v, np.float64)[mask].mean() / 256.0),
            "mean_ref": float(np.asarray(ref, np.float64)[mask].mean() / 256.0)}


def edge_widths(v, region):
    """0.5 穿越处的 10%–90% 过渡带宽度（屏幕像素）。

    只在「±6 px 内既有 >0.875 又有 <0.125」的穿越点上量，避开大片半影内部；
    单层的硬边应给出 0–1 px，深度阴影给出 2–5 px。
    """
    v = np.asarray(v, np.float64) / 256.0
    widths = []
    h, w = v.shape
    for y in range(h):
        if not region[y].any():
            continue
        for x in range(1, w):
            if not (region[y, x - 1] and region[y, x]):
                continue
            if (v[y, x - 1] - 0.5) * (v[y, x] - 0.5) > 0:
                continue
            seg = v[y, max(0, x - 6):min(w, x + 6)]
            if not (seg.max() > 0.875 and seg.min() < 0.125):
                continue
            lo = x - 1
            while lo > 0 and 0.1 < v[y, lo - 1] < 0.9:
                lo -= 1
            hi = x
            while hi < w - 1 and 0.1 < v[y, hi + 1] < 0.9:
                hi += 1
            widths.append(hi - lo + 1)
    return widths


def teeth(ours, truth, region):
    """M4.2 收尾 A 的齿宽/齿深：异或连通域的内切厚度与平均宽度。"""
    from scipy.ndimage import distance_transform_edt, label
    m = (ours != truth) & region
    lab, n = label(m, structure=np.ones((3, 3)))
    widths, depths = [], []
    for i in range(1, n + 1):
        c = lab == i
        area = int(c.sum())
        if area < 4:
            continue
        dep = 2.0 * float(distance_transform_edt(c).max())
        widths.append(area / dep)
        depths.append(dep)
    return (int(n), float(np.median(widths)) if widths else 0.0,
            float(np.percentile(depths, 90)) if depths else 0.0)


def panel(images, labels, path: Path, meta: str, width=2400):
    ims = [Image.fromarray(np.asarray(im, np.uint8)) for im in images]
    total = sum(im.width for im in ims)
    scale = min(1.0, width / float(total))
    ims = [im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
           for im in ims]
    h = ims[0].height
    pad = 22
    canvas = Image.new("RGB", (sum(im.width for im in ims), h + pad), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    x = 0
    for im, lab in zip(ims, labels):
        canvas.paste(im, (x, pad))
        draw.text((x + 4, 5), lab, fill=(20, 20, 20))
        x += im.width
    draw.text((4, h + 6), meta, fill=(20, 20, 20))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, optimize=True, compress_level=9)
    return path


def viewer(path: Path):
    return np.asarray(Image.open(path).convert("RGB")) if path.exists() else None


# --------------------------------------------------------------------------- #
# 子命令
# --------------------------------------------------------------------------- #


def cmd_build(m: M43, args) -> int:
    s = m.samples(args.tag, rebuild=True)
    print(json.dumps(s.stats, indent=1, ensure_ascii=False))
    return 0


def cmd_compare(m: M43, args) -> int:
    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    node_list = [int(x) for x in args.nodes.split(",") if x.strip()]
    out = {}
    for tag in tags:
        frame, camq = m.frame(tag)
        masks, cov, ndl = m.receiver_masks(tag)
        v1, light = m.single(tag)
        ref, hit = m.ref(tag)
        row = {"tag": tag, "camera": list(CAMS[tag]),
               "light_samples": int(light.stats.get("samples", 0)),
               "texel_mm": light.frustum.texel_q12 * 1000.0 / 4096.0,
               "nodes": {}, "single": {}}
        if ref is not None:
            valid = hit & cov & (ndl > 26)
            row["single"] = err_stats(v1, ref, valid & masks["all"])
            for name in ("skin", "hair", "eye", "cloth"):
                row["single"][name] = err_stats(v1, ref, valid & masks[name])
        for n in node_list:
            d = m.dsm(tag, n)
            t0 = time.time()
            v, vhit = dsm.query(frame, camq, d)
            v = np.asarray(v)
            det = {"query_s": round(time.time() - t0, 2),
                   "storage_bits": int(d.bits),
                   "bytes_per_texel": int(d.bytes_per_texel),
                   "stats": {k: d.stats.get(k) for k in
                             ("samples", "writes", "light_texels_covered",
                              "seconds_build", "compressed_nonempty")}}
            if ref is not None:
                valid = hit & cov & (ndl > 26)
                det["all"] = err_stats(v, ref, valid & masks["all"])
                for name in ("skin", "hair", "eye", "cloth"):
                    det[name] = err_stats(v, ref, valid & masks[name])
                det["edge_px"] = (float(np.median(edge_widths(v, valid)))
                                  if valid.any() else 0.0)
                det["single_edge_px"] = (float(np.median(
                    edge_widths(v1, valid))) if valid.any() else 0.0)
                det["teeth"] = {
                    "single": teeth(v1 < 128, ref < 128, valid & masks["skin"]),
                    "dsm": teeth(v < 128, ref < 128, valid & masks["skin"]),
                }
            det["single_diff_mask_px"] = int(((v1 < 128) != (v < 128))[cov].sum())
            row["nodes"][str(n)] = det
            np.save(OUT / f"vis_{tag}_n{n}.npy", v)
            print(tag, n, json.dumps({k: det.get(k) for k in
                                      ("query_s", "all", "skin", "edge_px",
                                       "single_edge_px")}, ensure_ascii=False),
                  flush=True)
        np.save(OUT / f"vis_{tag}_single.npy", v1)
        out[tag] = row
    path = OUT / "compare.json"
    old = {}
    if path.exists():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            old = {}
    for tag, row in out.items():
        if tag in old:
            old[tag]["single"] = row.get("single", old[tag].get("single"))
            old[tag]["nodes"].update(row.get("nodes", {}))
            for k in ("camera", "light_samples", "texel_mm"):
                if k in row:
                    old[tag][k] = row[k]
        else:
            old[tag] = row
    path.write_text(json.dumps(old, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


def key_only(lights):
    return F.key_only(lights)


def render_pair(m: M43, tag, vis, key=False):
    frame, camq = m.frame(tag)
    lights = shade.viewer_lights(camq.view)
    if key:
        lights = key_only(lights)
    common = dict(unlit_eyes=False, outline=False)
    base = shade.shade(frame, m.sc.cm, m.sc.table, m.sc.asset.patch_material,
                       lights, camq, **common)
    yes = shade.shade(frame, m.sc.cm, m.sc.table, m.sc.asset.patch_material,
                      lights, camq, shadow=vis, **common)
    return base, yes


def cmd_figures(m: M43, args) -> int:
    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    sizes = {}
    for tag in tags:
        frame, camq = m.frame(tag)
        v1 = np.load(OUT / f"vis_{tag}_single.npy")
        vd = np.load(OUT / f"vis_{tag}_n{args.nodes}.npy")
        ref, hit = m.ref(tag)
        for key in (False, True):
            b0, single = render_pair(m, tag, v1, key=key)
            _, deep = render_pair(m, tag, vd, key=key)
            lab = "key only" if key else "3 lights"
            imgs = [single, deep]
            labels = [f"M4.2 single ({lab})", f"M4.3 DSM N={args.nodes} ({lab})"]
            if ref is not None:
                _, ref_img = render_pair(m, tag, ref, key=key)
                imgs.append(ref_img)
                labels.append("reference (high-density)")
            vp = KEY_VIEWER.get(tag) if key else VIEWER.get(tag)
            v = viewer(vp) if vp is not None else None
            if v is not None:
                imgs.append(v)
                labels.append("viewer (hard shadow)")
            name = f"m4_3_{tag}{'_keyonly' if key else ''}.png"
            path = IMAGES / name
            panel(imgs, labels, path,
                  f"camera {tag}  res 1024²  4×4 subsamples  N={args.nodes}  "
                  f"hair shadow alpha 0.85", width=1600)
            sizes[name] = path.stat().st_size
            print(name, sizes[name], flush=True)
        if tag == "face":
            box = (170, 20, 630, 330)
            for key in (False, True):
                _, s_img = render_pair(m, tag, v1, key=key)
                _, d_img = render_pair(m, tag, vd, key=key)
                crops = [s_img[box[1]:box[3], box[0]:box[2]],
                         d_img[box[1]:box[3], box[0]:box[2]]]
                labels = ["M4.2 single", f"M4.3 DSM N={args.nodes}"]
                if ref is not None:
                    _, r_img = render_pair(m, tag, ref, key=key)
                    crops.append(r_img[box[1]:box[3], box[0]:box[2]])
                    labels.append("reference")
                crops = [np.asarray(Image.fromarray(np.asarray(c, np.uint8)).resize(
                    (int(c.shape[1] * 1.2), int(c.shape[0] * 1.2)), Image.LANCZOS))
                    for c in crops]
                name = f"m4_3_bangs{'_keyonly' if key else ''}.png"
                panel(crops, labels, IMAGES / name,
                      f"face camera crop {box}  (1.2×)  N={args.nodes}", width=1600)
                sizes[name] = (IMAGES / name).stat().st_size
                print(name, sizes[name], flush=True)
    (OUT / "figures.json").write_text(json.dumps(sizes, indent=1), encoding="utf-8")
    return 0


def cmd_profile(m: M43, args) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tag = args.tag
    frame, camq = m.frame(tag)
    masks, cov, ndl = m.receiver_masks(tag)
    v1 = np.load(OUT / f"vis_{tag}_single.npy")
    vd = np.load(OUT / f"vis_{tag}_n{args.nodes}.npy")
    ref, hit = m.ref(tag)
    valid = cov & (ndl > 26)
    if ref is not None:
        valid &= hit
    # 取皮肤上「单层是 0 / 参考是中间值」最多的一行
    cand = masks["skin"] & valid & (v1 < 64) & (ref > 48) & (ref < 224)
    rows = cand.sum(1)
    y = int(np.argmax(rows))
    xs = np.nonzero(valid[y] & masks["skin"][y])[0]
    lo, hi = int(xs.min()), int(xs.max())
    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=150)
    ax.plot(np.arange(lo, hi), v1[y, lo:hi] / 256.0, label="M4.2 single", lw=1.6)
    ax.plot(np.arange(lo, hi), vd[y, lo:hi] / 256.0, label=f"M4.3 DSM N={args.nodes}",
            lw=1.6)
    if ref is not None:
        ax.plot(np.arange(lo, hi), ref[y, lo:hi] / 256.0, label="reference",
                lw=1.6, ls="--")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlim(lo, hi)
    ax.set_xlabel("screen x (px)")
    ax.set_ylabel("visibility (0..1)")
    ax.set_title(f"{tag} row y={y}: hair shadow profile on skin")
    ax.legend(loc="lower right", fontsize=7)
    ax.grid(True, alpha=0.3)
    path = IMAGES / "m4_3_profile.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(path, path.stat().st_size, "row", y)
    return 0


def cmd_sweep(m: M43, args) -> int:
    tag = args.tag
    frame, camq = m.frame(tag)
    masks, cov, ndl0 = m.receiver_masks(tag)
    rows = []
    for yaw in (0, 90, 180, 270):
        v1, light = m.single(tag, yaw=yaw)
        d = m.dsm(tag, args.nodes, yaw=yaw)
        vd = np.asarray(dsm.query(frame, camq, d)[0])
        ndl = M.ndl_q8(frame, yaw, 0.0)
        valid = cov & (ndl > 26)
        row = {"yaw": yaw, "texel_mm": light.frustum.texel_q12 * 1000.0 / 4096.0,
               "samples": int(light.stats.get("samples", 0)),
               "single_shadow_frac": float((v1[valid] < 128).mean()),
               "dsm_shadow_frac": float((vd[valid] < 128).mean()),
               "single_diff_px": int(((v1 < 128) != (vd < 128))[valid].sum())}
        diff = ((v1 < 128) != (vd < 128)) & valid
        if diff.any():
            from scipy.ndimage import label
            lab, n = label(diff, structure=np.ones((3, 3)))
            sizes = np.bincount(lab.ravel())[1:]
            row["diff_components"] = int(n)
            row["diff_max_component_px"] = int(sizes.max()) if sizes.size else 0
            row["diff_component_frac_of_frame"] = float(
                (sizes.max() if sizes.size else 0) / valid.sum())
        else:
            row["diff_components"] = 0
            row["diff_max_component_px"] = 0
        rows.append(row)
        np.save(OUT / f"vis_{tag}_y{yaw}_n{args.nodes}.npy", vd)
        np.save(OUT / f"vis_{tag}_y{yaw}_single.npy", v1)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    (OUT / "sweep.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False),
                                    encoding="utf-8")
    # 联系表：4 个光向的 DSM 可见性
    tiles, labels = [], []
    for row in rows:
        yaw = row["yaw"]
        tiles.append(np.repeat(SH.to_u8(
            np.load(OUT / f"vis_{tag}_y{yaw}_n{args.nodes}.npy"))[..., None], 3, 2))
        labels.append(f"yaw {yaw}° DSM")
    panel(tiles, labels, IMAGES / "m4_3_sweep.png",
          f"{tag} camera  key yaw 0/90/180/270°  DSM N={args.nodes}", width=1920)
    print(IMAGES / "m4_3_sweep.png")
    return 0


def cmd_motion(m: M43, args) -> int:
    import m3_3_render_clip as RC
    from sru import clips, control_update as C, motion as MOT, spring as SP

    tag = args.tag
    size = (800, 600)
    motion, fps, meta = clips.clip_argument("body_twist")
    if meta.get("body") is not None:
        meta["body"] = np.asarray(meta["body"], dtype=np.float64)
    data = C.ControlUpdateData.from_asset(m.sc.asset)
    pose = MOT.PoseRig.from_asset(m.sc.asset)
    rig = SP.SpringRig(pose, m.sc.asset.spring_data, m.sc.asset.bone_nodes)
    base = M.make_camera(CAMS[tag], size)
    rows, prev = [], None
    prev_s = None
    for fr_i, ctrl, _s, _c, cam in RC.control_frames(
            m.sc.asset, data, pose, rig, motion, fps, meta=meta, size=size,
            base_cam=base, picks=(0, 6, 12, 18)):
        frame, camq = m.sc.camera_pass(cam, ctrl=ctrl)
        m._frames[(tag, fr_i)] = (frame, camq)
        v1, light = m.single(tag, ctrl=ctrl, frame_id=fr_i)
        s = m.samples(tag, ctrl=ctrl, frame_id=fr_i)
        d = dsm.compress(s, args.nodes)
        vd = np.asarray(dsm.query(frame, camq, d)[0])
        cov = np.asarray(frame.depth) != -1
        ndl = M.ndl_q8(frame, 0.0, 0.0)
        valid = cov & (ndl > 26)
        row = {"frame": int(fr_i), "texel_mm": light.frustum.texel_q12 * 1000.0 / 4096.0,
               "samples": int(light.stats.get("samples", 0)),
               "single_shadow_frac": float((v1[valid] < 128).mean()),
               "dsm_shadow_frac": float((vd[valid] < 128).mean())}
        if prev is not None:
            row["dsm_flip_frac_vs_prev"] = float(
                ((prev < 128) != (vd < 128))[valid].sum() / max(valid.sum(), 1))
            row["dsm_mean_abs_change"] = float(
                np.abs(prev.astype(float) - vd.astype(float))[valid].mean() / 256.0)
            row["single_flip_frac_vs_prev"] = float(
                ((prev_s < 128) != (v1 < 128))[valid].sum() / max(valid.sum(), 1))
            row["single_mean_abs_change"] = float(
                np.abs(prev_s.astype(float) - v1.astype(float))[valid].mean() / 256.0)
        prev = vd
        prev_s = v1
        rows.append(row)
        print(json.dumps(row), flush=True)
    (OUT / "motion.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


def cmd_plots(m: M43, args) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = json.loads((OUT / "compare.json").read_text(encoding="utf-8"))
    face = d.get("face") or next(iter(d.values()))
    nodes = sorted(int(k) for k in face["nodes"])
    all_mae = [face["nodes"][str(n)]["all"]["mae"] for n in nodes]
    skin_mae = [face["nodes"][str(n)]["skin"]["mae"] for n in nodes]
    all_p95 = [face["nodes"][str(n)]["all"]["p95"] for n in nodes]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), dpi=150)
    ax[0].plot(nodes, all_mae, "o-", label="all receivers (MAE)")
    ax[0].plot(nodes, skin_mae, "s-", label="skin (MAE)")
    ax[0].plot(nodes, all_p95, "^--", label="all (p95)")
    ax[0].axhline(face["single"]["mae"], color="gray", ls=":",
                  label="M4.2 single (MAE)")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xticks(nodes)
    ax[0].set_xticklabels([str(n) for n in nodes])
    ax[0].set_xlabel("nodes per texel N")
    ax[0].set_ylabel("visibility error (0..1)")
    ax[0].set_title("face camera vs high-density reference")
    ax[0].legend(fontsize=7)
    ax[0].grid(True, alpha=0.3)
    texels = 1024 * 1024
    mb = [texels * 3 * n / 1e6 for n in nodes]
    bw = [v * 60 for v in mb]
    ax[1].plot(nodes, mb, "o-", label="dense storage (MB)")
    ax[1].plot(nodes, bw, "s-", label="dense DDR read (MB/s @60)")
    ax[1].plot(nodes, [v * 0.251 for v in bw], "^--",
               label="covered-only read (25.1%)")
    ax[1].axhline(360, color="red", ls=":", label="plan budget 360 MB/s")
    ax[1].set_xscale("log", base=2)
    ax[1].set_xticks(nodes)
    ax[1].set_xticklabels([str(n) for n in nodes])
    ax[1].set_xlabel("nodes per texel N")
    ax[1].set_title("storage / DDR bandwidth (1024²)")
    ax[1].legend(fontsize=7)
    ax[1].grid(True, alpha=0.3)
    fig.tight_layout()
    path = IMAGES / "m4_3_nodes.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(path, path.stat().st_size)

    # 每个机位单层 vs N=4 的 MAE（按接收材质）
    tags = list(d)
    labels, single, deep = [], [], []
    for tag in tags:
        row = d[tag]
        if not isinstance(row.get("single"), dict):
            continue
        for key in ("all", "skin", "cloth"):
            if key == "all":
                s = row["single"]
                dd = row["nodes"].get("4", row["nodes"].get(str(args.nodes)))
                dk = dd["all"]
            else:
                s = row["single"].get(key)
                dd = row["nodes"].get("4", row["nodes"].get(str(args.nodes)))
                dk = dd.get(key)
            if s and dk and s.get("px", 0) > 2000:
                labels.append(f"{tag}/{key}")
                single.append(s["mae"])
                deep.append(dk["mae"])
    if labels:
        x = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(9, 3.4), dpi=150)
        ax.bar(x - 0.2, single, 0.4, label="M4.2 single")
        ax.bar(x + 0.2, deep, 0.4, label="M4.3 DSM N=4")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
        ax.set_ylabel("MAE vs reference (0..1)")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        path = IMAGES / "m4_3_mae.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(path, path.stat().st_size)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M4.3 DSM")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build"); p.add_argument("--tag", default="face")
    p = sub.add_parser("compare")
    p.add_argument("--tags", default="face,upper,hair,hand")
    p.add_argument("--nodes", default="2,3,4,8")
    p = sub.add_parser("figures")
    p.add_argument("--tags", default="face,upper,hair,hand")
    p.add_argument("--nodes", type=int, default=4)
    p = sub.add_parser("profile"); p.add_argument("--tag", default="face")
    p.add_argument("--nodes", type=int, default=4)
    p = sub.add_parser("sweep"); p.add_argument("--tag", default="upper")
    p.add_argument("--nodes", type=int, default=4)
    p = sub.add_parser("motion"); p.add_argument("--tag", default="upper")
    p.add_argument("--nodes", type=int, default=4)
    p = sub.add_parser("plots"); p.add_argument("--nodes", type=int, default=4)
    args = ap.parse_args(argv)
    m = M43()
    return {"build": cmd_build, "compare": cmd_compare, "figures": cmd_figures,
            "profile": cmd_profile, "sweep": cmd_sweep, "motion": cmd_motion,
            "plots": cmd_plots}[args.cmd](m, args)


if __name__ == "__main__":
    raise SystemExit(main())
