#!/usr/bin/env python
"""片段回放上板验收（M6.2）：C 程序 `sru_clip` 在板上跑整段片段，抽帧与金模型逐位比较。

流程（`all` 子命令一次做完）：

1. `shot`：从金模型导出一个机位的整数参数（`sru.core.quantize.quantize_camera` 的相机寄存器与
   视图矩阵、`shade.viewer_lights` 的灯光、开关、G-buffer 基址、深度桶数）写成 JSON，交给 C。
2. `board/host/build/sru_clip.exe` 在板上回放片段：浮点段（金模型，计划书已定事项第 58 条）→
   整数段 → 根面片表 → 渲染，双缓冲；把每帧的量化输入写进 `inputs.bin`，抽中的帧读回成
   `frame_NNNN.bin`，抽中帧的根面片表写成 `patches_NNNN.bin`（`--dump-patches`）。
3. `expect`：用 `inputs.bin` 里**同一份量化输入**，走 Python 整数金模型（`control_update.update`
   → `golden.apply_stencils` → `fill.prepare`（提交顺序 `depth_bucket_order`，带缝合、属主复制、
   位移、颜色）→ `stitch_prepared` → `render_prepared` → `shade.shade`，不含阴影）离线渲染期望帧
   `expect_NNNN.bin`；同时用 Python 算根面片表，与 C 的 `patches_NNNN.bin` 逐字节比较。
4. `compare`：读回帧与期望帧逐字节比较，不一致时写差异图。

用法：

    python -m tools.board_clip all --clip look_around --out tmp/m6clip/look_around
    python -m tools.board_clip shot --camera upper --out tmp/m6clip/shot_upper.json
    python -m tools.board_clip expect tmp/m6clip/look_around --frames 0,15,30
    python -m tools.board_clip compare tmp/m6clip/look_around

返回码：0 全部逐位一致；4 有不一致；2 用法；3 运行错误。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

ASSET = REPO / "tmp" / "m41_shade.sru"
CLIP_EXE = REPO / "board" / "host" / "build" / "sru_clip.exe"
CLIP_DIR = REPO / "sru" / "data" / "clips"
WIDTH, HEIGHT = 800, 600
G_Q4 = 64
BUCKETS = 64
BG = 235
GBUF_BASE = 0x0004000


# --------------------------------------------------------------------------- 机位

def shot(camera: str) -> dict:
    """一个机位的整数参数（与 tools/rtl/cases_frame_e2e 的胸像 / 脸部 / 全身用例同一套来源）。"""
    from sru.core import golden, quantize
    from sru.shading import shade
    from tools import evaluate_bake as E

    cam_q = quantize.quantize_camera(E.make_camera(camera, WIDTH, HEIGHT), rate=1.0)
    view = np.asarray(cam_q.view, dtype=np.int64)
    lights = shade.viewer_lights(cam_q.view)
    focal = int(cam_q.focal)
    inv2f = int(round((1 << 16) / (2.0 * max(focal, 1))))
    if inv2f > 256:
        raise ValueError(f"inv2f = {inv2f} 超过 256")
    s = {}
    for i in range(3):
        for k, a in enumerate("xyz"):
            s[f"l{i}{a}"] = int(lights.dirs_q14[i][k])
        for c in range(3):
            s[f"w_{i}_{c}"] = int(lights.weights_q12[i][c])
    for k, a in enumerate(("hx", "hy", "hz")):
        s[a] = int(lights.hemi_dir_q14[k])
    for c, n in enumerate("rgb"):
        s[f"sky_{n}"] = int(lights.hemi_sky_q12[c])
        s[f"gnd_{n}"] = int(lights.hemi_ground_q12[c])
    s.update(inv2f=inv2f, width=WIDTH, height=HEIGHT, bg=BG, unlit_eyes=0)
    from sru.board import rt

    sw = rt.SW_HIZ | rt.SW_STITCH | rt.SW_DISP | rt.SW_OWNER | rt.SW_COLOR
    from sru.asset.bake import PRESETS

    eye, target, fov = PRESETS[camera]
    return {
        "camera_name": camera,
        "eye": [float(v) for v in eye],
        "target": [float(v) for v in target],
        "fov_y_deg": float(fov),
        "camera": {"focal": focal, "near16": int(cam_q.near) * 16,
                   "near16_ctrl": int(cam_q.near) * 16, "width": WIDTH, "height": HEIGHT,
                   "g_q4": G_Q4, "bspline": 0},
        "view": [int(v) for v in view.reshape(-1)],
        "view_frac_bits": int(golden.VIEW_FRAC_BITS),
        "shade": s,
        "switches": int(sw),
        "gbuf_base": GBUF_BASE,
        "buckets": BUCKETS,
        "source": "tools/board_clip.py shot（quantize_camera + shade.viewer_lights）",
    }


def check_shot_against_package(sh: dict, pkg: Path) -> list[str]:
    """若有静态整帧运行包（3.10 节），核对相机寄存器与着色配置相同。"""
    from tools.board_rt import frame_inputs, read_ops, scfg_from_regs

    if not (pkg / "ops.bin").is_file():
        return [f"（没有运行包 {pkg.as_posix()}，跳过与静态整帧的核对）"]
    regs, _ = frame_inputs(read_ops(pkg / "ops.bin"))
    cam = sh["camera"]
    pairs = {"CAM_FOCAL": "focal", "CAM_NEAR16": "near16", "CAM_NEAR16_CTRL": "near16_ctrl",
             "CAM_WIDTH": "width", "CAM_HEIGHT": "height", "CFG_G_Q4": "g_q4"}
    for reg, key in pairs.items():
        if int(regs[reg]) != int(cam[key]):
            raise ValueError(f"机位 {reg} = {cam[key]}，运行包是 {regs[reg]}")
    if scfg_from_regs(regs) != sh["shade"]:
        raise ValueError("机位的着色配置与运行包不同")
    if int(regs["CFG_SWITCH"]) != sh["switches"]:
        raise ValueError(f"开关 {sh['switches']:#x}，运行包 {int(regs['CFG_SWITCH']):#x}")
    return [f"机位与运行包 {pkg.name} 的相机寄存器、着色配置、开关相同"]


# --------------------------------------------------------------------------- 输入与金模型

def read_inputs(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`inputs.bin` → (weights (N,E), rot (N,B,3,3), trans (N,B,3))，都是 int64。"""
    raw = np.fromfile(path, dtype="<u4")
    if raw.size < 4 or raw[0] != 0x31504E49:
        raise ValueError(f"{path} 不是 sru_clip 的 inputs.bin")
    n, ne, nb = int(raw[1]), int(raw[2]), int(raw[3])
    per = ne + nb * 12
    body = raw[4:]
    if body.size != n * per:
        raise ValueError(f"{path}：{body.size} 个字，应为 {n} × {per}")
    body = body.reshape(n, per)
    w = body[:, :ne].astype(np.int64)
    rt_ = body[:, ne:].view("<i4").astype(np.int64)
    rot = rt_[:, :nb * 9].reshape(n, nb, 3, 3)
    trans = rt_[:, nb * 9:].reshape(n, nb, 3)
    return w, rot, trans


class Golden:
    """Python 金模型（整数段 + 填充 + 着色）；资产与贴图展开只做一次。"""

    def __init__(self, asset_path: Path, sh: dict) -> None:
        from sru.asset.format import read_sru
        from sru.asset.textures import dense_disp, dense_maps, render_kwargs
        from sru.core import golden, quantize, xp
        from sru.rig import control_update as C
        from sru.shading import shade
        from tools import evaluate_bake as E

        xp.set_backend("cpu")
        self.asset = read_sru(asset_path)
        a = self.asset
        self.data = C.ControlUpdateData.from_asset(a)
        self.ti, self.tw, _ = golden.build_stencil_terms(
            a.patch_neighbors, a.patch_row_template, a.patch_row_local, a.stencil_weights)
        self.cam_q = quantize.quantize_camera(E.make_camera(sh["camera_name"], WIDTH, HEIGHT),
                                              rate=1.0)
        if [int(v) for v in np.asarray(self.cam_q.view).reshape(-1)] != sh["view"]:
            raise ValueError("机位文件的视图矩阵与金模型重算的不同")
        dm = dense_disp(a)
        self.kw = render_kwargs(a, disp_map=dm)
        self.kw["color_map"] = dense_maps(a)[1]
        self.cm = self.kw["color_map"]
        self.table = shade.table_from_asset(a)
        pm = np.asarray(a.patch_material, dtype=np.int64)
        self.pmat_full = pm[np.minimum(np.arange(16384), pm.size - 1)]
        self.lights = shade.viewer_lights(self.cam_q.view)
        self._cam0, self._lights0 = self.cam_q, self.lights
        P = int(a.num_patches)
        self.index = np.arange(P * 16, dtype=np.int64).reshape(P, 4, 4)

    def set_camera(self, cam: dict | None) -> None:
        """换成 `sru_live` 存下的整数相机（`camera_NNNN.json`：视图矩阵与视图空间灯光方向）。

        鼠标视角（计划书已定事项第 68 条）下，浮点相机 → 整数这一步以 C 为准，这里直接用
        C 算出的整数；焦距、近平面、灯光颜色不随视角变，沿用机位文件。cam = None 时回到机位文件的相机。
        """
        from sru.core import golden
        from sru.shading import shade

        if cam is None:
            self.cam_q, self.lights = self._cam0, self._lights0
            return
        c0 = self._cam0
        view = np.asarray(cam["view"], dtype=np.int64).reshape(4, 4)
        self.cam_q = golden.CameraI(width=c0.width, height=c0.height, view=view,
                                    focal=c0.focal, near=c0.near, rate=c0.rate)
        sh = cam["shade"]
        dirs = np.array([[sh[f"l{i}{a}"] for a in "xyz"] for i in range(3)], dtype=np.int64)
        hemi = np.array([sh["hx"], sh["hy"], sh["hz"]], dtype=np.int64)
        l0 = self._lights0
        self.lights = shade.Lights(dirs_q14=dirs, weights_q12=l0.weights_q12, hemi_dir_q14=hemi,
                                   hemi_sky_q12=l0.hemi_sky_q12, hemi_ground_q12=l0.hemi_ground_q12)

    def cage(self, w, rot, trans) -> np.ndarray:
        from sru.rig import control_update as C

        return np.asarray(C.update(self.data, list(w), rot, trans), dtype=np.int64)

    def ctrl(self, cage) -> np.ndarray:
        from sru.core import golden

        return np.asarray(golden.apply_stencils(cage, self.ti, self.tw,
                                                frac_bits=int(self.asset.stencil_frac_bits)),
                          dtype=np.int64).reshape(-1, 3)

    def patches(self, ctrl) -> bytes:
        """Python 的根面片表（与 C 的 sru_cage_patches 比较）。"""
        from sru.board import patchrec
        from sru.core import golden, stitch_stream

        cv = golden.view_transform(ctrl, np.asarray(self.cam_q.view))
        order = np.asarray(golden.depth_bucket_order(ctrl, self.index, self.cam_q),
                           dtype=np.int64)
        tab = stitch_stream.edge_table(cv[self.index])
        e, cnt, fl = tab["edge_id"], tab["edge_count"], tab["edge_flip"]
        flips = np.sum(fl[order].astype(np.int64) << np.arange(4, dtype=np.int64), axis=1)
        return patchrec.pack(order, e[order], flips, np.minimum(cnt[e[order]], 7),
                             cv[self.index[order]].reshape(-1, 4, 4, 3))

    def frame(self, ctrl) -> bytes:
        """期望帧（与 tools/rtl/cases_frame_e2e 的 fb 流同一条路径，只换控制点）。"""
        from sru.core import fill, framebuf, golden
        from sru.shading import shade

        order = np.asarray(golden.depth_bucket_order(ctrl, self.index, self.cam_q),
                           dtype=np.int64)
        prep = fill.prepare(ctrl, self.index, "bezier", self.cam_q, fill.density_from_g(G_Q4),
                            order=order, **self.kw)
        fill.stitch_prepared(prep)
        fr = fill.render_prepared(prep, "exact_interp", "interp")
        rgb = np.asarray(shade.shade(fr, self.cm, self.table, self.pmat_full, self.lights,
                                     self.cam_q, unlit_eyes=False, outline=False, background=BG,
                                     shadow=None), dtype=np.uint8)
        return framebuf.pack_frame(rgb)


def expect(run: Path, frames: list[int], sh: dict, asset_path: Path = ASSET) -> list[str]:
    """按 inputs.bin 离线渲染抽中帧的期望帧；有 C 的根面片表时逐字节比较。

    有 `camera_NNNN.json`（`sru_live` 鼠标视角下存的那一帧的整数相机）时用它。"""
    w, rot, trans = read_inputs(run / "inputs.bin")
    g = Golden(asset_path, sh)
    lines = []
    for k in frames:
        cfile = run / f"camera_{k:04d}.json"
        g.set_camera(json.loads(cfile.read_text(encoding="utf-8")) if cfile.is_file() else None)
        if k >= w.shape[0]:
            raise ValueError(f"帧 {k} 超出片段（{w.shape[0]} 帧）")
        t0 = time.perf_counter()
        cage = g.cage(w[k], rot[k], trans[k])
        ctrl = g.ctrl(cage)
        note = ""
        pfile = run / f"patches_{k:04d}.bin"
        if pfile.is_file():
            same = g.patches(ctrl) == pfile.read_bytes()
            note = "；根面片表与 C " + ("逐字节相同" if same else "**不同**")
            if not same:
                raise ValueError(f"帧 {k}：C 的根面片表与 Python 金模型不同")
        (run / f"expect_{k:04d}.bin").write_bytes(g.frame(ctrl))
        lines.append(f"EXPECT frame {k}: {time.perf_counter() - t0:.1f} s{note}")
        print(lines[-1], flush=True)
    return lines


def compare(run: Path) -> tuple[int, int]:
    """frame_NNNN.bin 与 expect_NNNN.bin 逐字节比较；返回 (一致, 不一致)。"""
    good = bad = 0
    for exp in sorted(run.glob("expect_*.bin")):
        k = exp.stem.split("_")[1]
        got = run / f"frame_{k}.bin"
        if not got.is_file():
            print(f"CLIP_FRAME {k}: MISSING（板上没有读回这一帧）", flush=True)
            bad += 1
            continue
        a, b = got.read_bytes(), exp.read_bytes()
        if a == b:
            good += 1
            print(f"CLIP_FRAME {k}: MATCH", flush=True)
            continue
        bad += 1
        pa = np.frombuffer(a, np.uint8).reshape(HEIGHT, WIDTH, 4)
        pb = np.frombuffer(b, np.uint8).reshape(HEIGHT, WIDTH, 4)
        diff = np.any(pa != pb, axis=-1)
        print(f"CLIP_FRAME {k}: MISMATCH {int(diff.sum())} 像素", flush=True)
        try:
            from PIL import Image

            img = pa[..., [2, 1, 0]].copy() // 4
            img[diff] = (255, 0, 0)
            Image.fromarray(img).save(run / f"diff_{k}.png")
        except Exception:                 # pragma: no cover - 只是辅助图
            pass
    return good, bad


def save_pngs(run: Path) -> None:
    try:
        from PIL import Image
    except Exception:                     # pragma: no cover
        return
    for f in sorted(run.glob("frame_*.bin")):
        px = np.frombuffer(f.read_bytes(), np.uint8).reshape(HEIGHT, WIDTH, 4)
        Image.fromarray(px[..., [2, 1, 0]].copy()).save(f.with_suffix(".png"))


# --------------------------------------------------------------------------- 主程序

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("shot")
    a.add_argument("--camera", default="upper")
    a.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("expect")
    a.add_argument("run", type=Path)
    a.add_argument("--frames", required=True)
    a = sub.add_parser("compare")
    a.add_argument("run", type=Path)
    a = sub.add_parser("all")
    a.add_argument("--clip", required=True)
    a.add_argument("--camera", default="upper")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--every", type=int, default=15)
    a.add_argument("--frames", type=int, default=-1, help="只跑前 N 帧（默认整段）")
    a.add_argument("--exe", type=Path, default=CLIP_EXE)
    a.add_argument("--threads", type=int, default=0)
    a.add_argument("--no-board", action="store_true", help="只跑主机动画、比根面片表")
    args = ap.parse_args(argv)

    try:
        if args.cmd == "shot":
            sh = shot(args.camera)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(sh, ensure_ascii=False, indent=1), encoding="utf-8")
            for line in check_shot_against_package(
                    sh, REPO / "tmp" / "board_run" / f"core_mingyue_{args.camera}_l2"):
                print(line)
            return 0
        if args.cmd == "expect":
            sh = json.loads((args.run / "shot.json").read_text(encoding="utf-8"))
            expect(args.run, [int(x) for x in args.frames.split(",")], sh)
            return 0
        if args.cmd == "compare":
            good, bad = compare(args.run)
            print(f"CLIP_RESULT {'MATCH' if bad == 0 else 'MISMATCH'} good={good} bad={bad}")
            return 0 if bad == 0 else 4

        # all
        out = args.out
        out.mkdir(parents=True, exist_ok=True)
        for old in list(out.glob("frame_*.bin")) + list(out.glob("expect_*.bin")) + \
                list(out.glob("patches_*.bin")):
            old.unlink()
        sh = shot(args.camera)
        (out / "shot.json").write_text(json.dumps(sh, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
        for line in check_shot_against_package(
                sh, REPO / "tmp" / "board_run" / f"core_mingyue_{args.camera}_l2"):
            print("CLIP_CHECK", line, flush=True)
        clip_path = CLIP_DIR / f"{args.clip}.motion.json"
        from sru.rig import clips

        n_clip = int(clips.clip_argument(args.clip)[0].shape[0])
        n = n_clip if args.frames < 0 else min(args.frames, n_clip)
        picks = list(range(0, n, args.every))
        cmd = [str(args.exe), "--asset", str(ASSET), "--clip", str(clip_path),
               "--shot", str(out / "shot.json"), "--out", str(out),
               "--save", ",".join(str(k) for k in picks), "--dump-patches",
               "--frames", str(n), "--threads", str(args.threads)]
        if args.no_board:
            cmd.append("--no-board")
        print("CLIP_RUN " + " ".join(cmd), flush=True)
        proc = subprocess.run(cmd, cwd=REPO, text=True, capture_output=True, encoding="utf-8",
                              errors="replace", timeout=600)
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        if proc.returncode != 0:
            return 3
        expect(out, picks, sh)
        if args.no_board:
            print(f"CLIP_RESULT PATCHES_MATCH frames={len(picks)}（--no-board，只比根面片表）")
            return 0
        save_pngs(out)
        good, bad = compare(out)
        print(f"CLIP_RESULT {'MATCH' if bad == 0 else 'MISMATCH'} good={good} bad={bad}",
              flush=True)
        return 0 if bad == 0 else 4
    except (ValueError, FileNotFoundError) as exc:
        print(f"CLIP_ERROR {exc}", file=sys.stderr, flush=True)
        return 3


if __name__ == "__main__":
    sys.exit(main())
