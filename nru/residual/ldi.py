"""Per-frame residual LDI generation (residual-v1, K=4).

Uses D's ``nru.runtime_mesh.Rasterizer`` and A's camera/head rig.  Head layers
are posed around A's head bone pivot; chest layers stay at rest.  The output
keys match C's ``BaseFamilyShaderDataset`` / ``BaseFamilyDataset``:
``depth/alpha/normal/uv/part/feature`` with ``(T,K,...)``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

from nru.runtime_mesh import Rasterizer

from .canonical import HEAD_PIVOT, load_camera, transform_pose
from .schema import LDI_K, ResidualAsset

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CAMERA = ROOT / "data/base_family/h3/pilot_05_heldout/camera.json"
B8_ROOT = ROOT / "data/b8/mingyue/clips"
ASSET_ROOT = ROOT / "data/teacher_whale/asset_mingyue_hybrid"


@dataclass
class ClipPose:
    clip_id: str
    control7: np.ndarray  # (T,7)
    camera: dict
    source: str
    control_mask: np.ndarray | None = None


def _camera_for(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_clip_pose(clip_id: str) -> ClipPose:
    # v4/v5: A's Vita control maps/camera are the primary source.
    a_ctrl = ROOT / "runs/base_family/control_maps_vita" / clip_id / "control.npz"
    a_cam = ROOT / "data/base_family/h3_vita" / clip_id / "camera.json"
    if a_ctrl.is_file() and a_cam.is_file():
        data = np.load(a_ctrl, allow_pickle=False)
        control = np.asarray(data["control7"], dtype=np.float32)
        mask = np.asarray(data["control_mask"], dtype=np.uint8) if "control_mask" in data else np.ones_like(control, np.uint8)
        return ClipPose(clip_id, control, _camera_for(a_cam), f"runs/base_family/control_maps_vita/{clip_id}", mask)
    # legacy A-v2 dataset only as a fallback
    b8 = B8_ROOT / clip_id
    if (b8 / "control.npz").is_file():
        data = np.load(b8 / "control.npz", allow_pickle=False)
        control = np.asarray(data["control7"], dtype=np.float32)
        mask = np.asarray(data["control_mask"], dtype=np.uint8) if "control_mask" in data else np.ones_like(control, np.uint8)
        camera = _camera_for(b8 / "camera.json")
        return ClipPose(clip_id, control, camera, "data/b8/mingyue", mask)
    a_ctrl = ROOT / "runs/base_family/control_maps" / clip_id / "control.npz"
    a_cam = ROOT / "data/base_family/h3" / clip_id / "camera.json"
    if a_ctrl.is_file() and a_cam.is_file():
        data = np.load(a_ctrl, allow_pickle=False)
        control = np.asarray(data["control7"], dtype=np.float32)
        mask = np.asarray(data["control_mask"], dtype=np.uint8) if "control_mask" in data else np.ones_like(control, np.uint8)
        return ClipPose(clip_id, control, _camera_for(a_cam), "runs/base_family/control_maps", mask)
    # legacy fallback: fixed A camera + motion head dims
    asset = ASSET_ROOT / clip_id
    if (asset / "params.npz").is_file():
        motion = np.load(asset / "params.npz", allow_pickle=False)["motion"]
        control = np.zeros((len(motion), 7), np.float32)
        control[:, :3] = motion[:, :3]
        return ClipPose(clip_id, control, _camera_for(DEFAULT_CAMERA), "legacy params")
    pilot = ROOT / "data/teacher/b2free/pilot" / clip_id / f"{clip_id}_0.mp4"
    if pilot.is_file():
        # pilot_08: A's labels/control maps are not available yet; neutral pose
        import imageio.v2 as iio

        reader = iio.get_reader(str(pilot))
        try:
            count = reader.count_frames()
        finally:
            reader.close()
        return ClipPose(clip_id, np.zeros((count, 7), np.float32), _camera_for(DEFAULT_CAMERA), "neutral (A control maps pending)")
    raise FileNotFoundError(f"no pose source for {clip_id}")


def _rasterizer(camera: dict, resolution: int) -> Rasterizer:
    native = float(camera.get("resolution", [512, 512])[0])
    s = resolution / native
    return Rasterizer(
        resolution,
        fx=float(camera["fx"]) * s,
        fy=float(camera["fy"]) * s,
        cx=float(camera["cx"]) * s,
        cy=float(camera["cy"]) * s,
        near=float(camera.get("near", 0.1)),
        far=float(camera.get("far", 10.0)),
        aa=1,
        device="cpu",
        validate=False,
    )


def _sample_atlas(atlas: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = atlas.shape[:2]
    x = np.clip(u, 0, 1) * (w - 1)
    y = np.clip(v, 0, 1) * (h - 1)
    data = atlas.astype(np.float32) / 255.0
    if data.ndim == 2:
        return ndi.map_coordinates(data, [y, x], order=1, mode="nearest")
    return np.stack(
        [ndi.map_coordinates(data[..., c], [y, x], order=1, mode="nearest") for c in range(data.shape[-1])],
        axis=-1,
    )


def _rasterize_layer(
    layer,
    *,
    camera: dict,
    R_wc: np.ndarray,
    C_world: np.ndarray,
    yaw_deg: float,
    roll_deg: float,
    resolution: int,
) -> dict[str, np.ndarray]:
    posed = transform_pose(
        layer.verts, yaw_deg=yaw_deg, roll_deg=roll_deg, anchor=layer.anchor
    )
    vc = (R_wc @ (posed - C_world).T).T.astype(np.float32)
    r = _rasterizer(camera, resolution)
    out = r(
        torch.from_numpy(vc),
        torch.from_numpy(np.asarray(layer.faces, np.int64)),
        torch.from_numpy(np.asarray(layer.uv, np.float32)),
        torch.from_numpy(np.asarray(layer.face_part, np.uint8)),
        None,
        aa=1,
    )
    def squeeze(value):
        arr = value[0].numpy() if value.ndim == 4 else value.numpy()
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        return arr
    depth = squeeze(out["depth"]).astype(np.float32)
    alpha = squeeze(out["alpha"]).astype(np.float32)
    depth = np.where(alpha > 0.02, np.maximum(0.0, depth + layer.depth_offset), np.inf).astype(np.float32)
    normal = squeeze(out["normal"]).astype(np.float32)
    uv = np.clip(squeeze(out["uv"]).astype(np.float32), 0.0, 1.0)
    part = np.clip(squeeze(out["part"]).astype(np.uint8), 0, 31)
    rgb = _sample_atlas(np.moveaxis(layer.feature_map, 0, -1), uv[0], uv[1])
    feature = np.concatenate([rgb, alpha[..., None]], axis=-1).astype(np.float32)
    return {"depth": depth, "alpha": alpha, "normal": normal, "uv": uv, "part": part, "feature": feature}


def render_residual_ldi(
    asset: ResidualAsset,
    pose: np.ndarray,
    camera: dict,
    *,
    resolution: int = 512,
    K: int = LDI_K,
    base_depth: np.ndarray | None = None,
    base_alpha: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Render ``(T,K,...)`` residual LDI arrays for a ``(T,7)`` control sequence."""
    pose = np.asarray(pose, dtype=np.float32)
    if pose.ndim == 1:
        pose = pose[None]
    _, R, C = load_camera()
    # camera may be from data/b8; use its own R/t when present
    if "R_wc" in camera and "t_wc" in camera:
        R = np.asarray(camera["R_wc"], np.float64)
        C = -R.T @ np.asarray(camera["t_wc"], np.float64)
    T = len(pose)
    H = W = int(resolution)
    depth = np.zeros((T, K, 1, H, W), np.float16)
    alpha = np.zeros((T, K, 1, H, W), np.float16)
    normal = np.zeros((T, K, 3, H, W), np.float16)
    uv = np.zeros((T, K, 2, H, W), np.float16)
    part = np.zeros((T, K, 1, H, W), np.uint8)
    feature = np.zeros((T, K, 4, H, W), np.float16)
    for t in range(T):
        yaw = -30.0 * float(pose[t, 0])
        roll = -20.0 * float(pose[t, 2])
        samples = []
        for layer in asset.layers:
            buf = _rasterize_layer(
                layer, camera=camera, R_wc=R, C_world=C,
                yaw_deg=yaw, roll_deg=roll, resolution=resolution,
            )
            if base_depth is not None and base_alpha is not None:
                bd = np.asarray(base_depth[t]).reshape(resolution, resolution)
                ba = np.asarray(base_alpha[t]).reshape(resolution, resolution) > 0.5
                behind = ba & (buf["depth"] > bd + 0.006)
                buf["alpha"] = np.where(behind, 0.0, buf["alpha"]).astype(np.float32)
                buf["feature"][..., 3] = buf["alpha"]
            samples.append(buf)
        depths = np.stack([s["depth"] for s in samples], 0)
        alphas = np.stack([s["alpha"] for s in samples], 0)
        order = np.argsort(np.where(alphas > 0.02, depths, np.inf), axis=0)
        for k in range(K):
            if k >= order.shape[0]:
                continue
            idx = order[k]
            a = np.take_along_axis(alphas, idx[None], 0)[0]
            valid = a > 0.02
            dep = np.take_along_axis(depths, idx[None], 0)[0]
            nrm = np.take_along_axis(np.stack([s["normal"] for s in samples], 0), idx[None, None], 0)[0]
            uvv = np.take_along_axis(np.stack([s["uv"] for s in samples], 0), idx[None, None], 0)[0]
            prt = np.take_along_axis(np.stack([s["part"] for s in samples], 0), idx[None], 0)[0]
            fea = np.zeros((resolution, resolution, 4), np.float32)
            for li, sample in enumerate(samples):
                pick = idx == li
                if pick.any():
                    fea[pick] = sample["feature"][pick]
            alpha[t, k, 0][valid] = a[valid]
            depth[t, k, 0][valid] = dep[valid]
            normal[t, k][:, valid] = nrm[:, valid]
            uv[t, k][:, valid] = uvv[:, valid]
            part[t, k, 0][valid] = prt[valid]
            feature[t, k][:, valid] = np.moveaxis(fea, -1, 0)[:, valid]
    return {
        "depth": depth, "alpha": alpha, "normal": normal, "uv": uv,
        "part": part, "feature": feature,
    }


def save_per_frame(
    asset: ResidualAsset,
    clip_id: str,
    *,
    out_root: Path,
    resolution: int = 512,
    K: int = LDI_K,
    max_frames: int | None = None,
) -> dict:
    clip = load_clip_pose(clip_id)
    pose = clip.control7 if max_frames is None else clip.control7[:max_frames]
    mask = clip.control_mask[: len(pose)] if clip.control_mask is not None else np.ones_like(pose, np.uint8)
    pose = pose * mask
    bd = ba = None
    ctrl_path = ROOT / "runs/base_family/control_maps_vita" / clip_id / "control.npz"
    if not ctrl_path.is_file():
        ctrl_path = B8_ROOT / clip_id / "control.npz"
    if not ctrl_path.is_file():
        ctrl_path = ROOT / "runs/base_family/control_maps" / clip_id / "control.npz"
    if ctrl_path.is_file():
        ctrl = np.load(ctrl_path, allow_pickle=False)
        bd = np.asarray(ctrl["depth"][: len(pose)], np.float32)
        ba = np.asarray(ctrl["alpha"][: len(pose)], np.float32)
    arrays = render_residual_ldi(
        asset, pose, clip.camera, resolution=resolution, K=K,
        base_depth=bd, base_alpha=ba,
    )
    out_dir = out_root / clip_id
    out_dir.mkdir(parents=True, exist_ok=True)
    def _sha(path: Path) -> str | None:
        if not path.is_file():
            return None
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    meta = {
        "version": "residual-ldi-v1",
        "clip_id": clip_id,
        "frames": int(len(pose)),
        "K": int(K),
        "resolution": [int(resolution), int(resolution)],
        "pose_source": clip.source,
        "control_mask_applied": True,
        "control_mask_fraction": float(mask.mean()) if mask.size else 1.0,
        "camera": clip.camera,
        "layer_ids": [layer.layer_id for layer in asset.layers],
        "layer_order": [layer.layer_id for layer in asset.layers],
        "schema": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in arrays.items()},
        "source_hashes": {
            "residual_asset": _sha(ROOT / "data/residual/mingyue/residual.npz"),
            "control_npz": _sha(ctrl_path) if ctrl_path.is_file() else None,
            "camera_json": _sha(Path(clip.camera.get("camera_file", ""))) if clip.camera.get("camera_file") else None,
        },
        "arrays": {k: list(v.shape) for k, v in arrays.items()},
        "note": "head yaw=-30*control7[0], roll=-20*control7[2], pitch=0 pending A rest-transform fix",
    }
    np.savez(
        out_dir / "residual.npz", **arrays,
        control7=pose.astype(np.float32),
        meta_json=np.asarray(json.dumps(meta, ensure_ascii=False)),
    )
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta
