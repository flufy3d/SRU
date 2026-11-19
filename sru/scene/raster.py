"""软件金模型 v0：控制点 -> 定点量化 -> 整数前向差分切分 -> 投影 -> z-buffer -> 着色。

这是框架的种子实现，不是最终金模型。当前哪些环节是位精确的、哪些还是浮点：

- 位精确：控制点量化之后的切分（sru.core.patch.dice）。
- 浮点占位（计划书 M1 要换成定点）：视图变换、透视除法、法线与着色。
- 未实现：位移贴图、材质、阴影、半透明。

相机约定：视图空间右手系，相机看向 -Z，像素 y 向下。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core import patch
from .scenes import PatchScene

CTRL_FRAC_BITS = 12  # 视图空间控制点的小数位
MAX_K = 6  # 单片每个方向最多 2^6 步；更大的片需要先拆分（M1 任务）


@dataclass
class Camera:
    width: int = 800
    height: int = 600
    fov_y_deg: float = 30.0
    view: np.ndarray = field(default_factory=lambda: np.eye(4))  # 世界 -> 视图
    near: float = 0.05

    @property
    def focal(self) -> float:
        return 0.5 * self.height / np.tan(np.radians(self.fov_y_deg) / 2)


def look_at(eye, target, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    eye, target, up = (np.asarray(x, dtype=np.float64) for x in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


@dataclass
class Frame:
    color: np.ndarray  # (H, W, 3) uint8
    depth: np.ndarray  # (H, W) float，未覆盖处为 inf
    stats: dict

    @property
    def covered(self) -> np.ndarray:
        return np.isfinite(self.depth)


def choose_k(view_ctrl: np.ndarray, cam: Camera, rate: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """由控制点凸包保守地选每片两个方向的切分幂次。

    屏幕速度 |d(x/z)/du| <= f * |X'| * (1 + |x/z|) / z，其中 |X'| 以相邻控制点最大间距为上界，
    z 取凸包最近处。rate 是每像素的采样数（每个方向）。返回 (ku, kv, visible)。
    """
    z = -view_ctrl[..., 2]  # (N, 4, 4)，正值在相机前方
    zmin = z.min(axis=(1, 2))
    visible = zmin > cam.near
    zsafe = np.where(visible, zmin, 1.0)
    f = cam.focal
    sx = np.abs(view_ctrl[..., 0]).max(axis=(1, 2)) / zsafe
    sy = np.abs(view_ctrl[..., 1]).max(axis=(1, 2)) / zsafe
    # 凸包完全在屏幕外则剔除
    visible &= (view_ctrl[..., 0] / z.clip(1e-9) * f).min(axis=(1, 2)) < cam.width / 2
    visible &= (view_ctrl[..., 0] / z.clip(1e-9) * f).max(axis=(1, 2)) > -cam.width / 2
    visible &= (view_ctrl[..., 1] / z.clip(1e-9) * f).min(axis=(1, 2)) < cam.height / 2
    visible &= (view_ctrl[..., 1] / z.clip(1e-9) * f).max(axis=(1, 2)) > -cam.height / 2
    du, dv = patch.max_ctrl_step(view_ctrl)
    slope = f * (1.0 + np.hypot(sx, sy)) / zsafe
    ku = np.ceil(np.log2(np.maximum(du * slope * rate, 1.0))).astype(int)
    kv = np.ceil(np.log2(np.maximum(dv * slope * rate, 1.0))).astype(int)
    return ku, kv, visible


def render(
    scene: PatchScene,
    cam: Camera,
    rate: float = 2.0,
    light_dir=(0.3, 0.5, 1.0),
    albedo=(0.82, 0.80, 0.78),
) -> Frame:
    """渲染一帧。rate 是每个方向每像素的采样数；过采样倍数约为 rate^2。"""
    h, w = cam.height, cam.width
    ctrl_h = np.concatenate([scene.ctrl, np.ones((len(scene.ctrl), 1))], axis=1)
    view_tbl = (ctrl_h @ cam.view.T)[:, :3]
    q_tbl = np.round(view_tbl * (1 << CTRL_FRAC_BITS)).astype(np.int64)  # 定点控制点
    view_ctrl = scene.patch_ctrl(q_tbl.astype(np.float64) / (1 << CTRL_FRAC_BITS))
    q_ctrl = scene.patch_ctrl(q_tbl)

    ku, kv, visible = choose_k(view_ctrl, cam, rate)
    clamped = int(((ku > MAX_K) | (kv > MAX_K))[visible].sum())
    ku, kv = np.minimum(ku, MAX_K), np.minimum(kv, MAX_K)

    light = np.asarray(light_dir, dtype=np.float64)
    light /= np.linalg.norm(light)
    base = np.asarray(albedo, dtype=np.float64)

    pix_all, z_all, rgb_all = [], [], []
    max_bits = 0
    ctrl_max = int(np.abs(q_tbl).max())
    for a, b in sorted({(int(x), int(y)) for x, y in zip(ku[visible], kv[visible])}):
        sel = visible & (ku == a) & (kv == b)
        pts_i = patch.dice(q_ctrl[sel], a, b, basis=scene.basis)  # 精确整数
        max_bits = max(max_bits, patch.required_bits(ctrl_max, a, b))
        # ---- 以下为浮点占位（M1：定点倒数、定点法线）----
        pts = pts_i.astype(np.float64) / (patch.fd_scale(a, b) * (1 << CTRL_FRAC_BITS))
        tu = np.diff(pts, axis=2, append=2 * pts[:, :, -1:] - pts[:, :, -2:-1])
        tv = np.diff(pts, axis=1, append=2 * pts[:, -1:] - pts[:, -2:-1])
        nrm = np.cross(tu, tv)
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True).clip(1e-12)
        nrm *= np.sign(nrm[..., 2:3]) + (nrm[..., 2:3] == 0)  # 双面：朝向相机
        z = -pts[..., 2]
        ok = z > cam.near
        px = np.floor(w / 2 + cam.focal * pts[..., 0] / z.clip(1e-9)).astype(np.int64)
        py = np.floor(h / 2 - cam.focal * pts[..., 1] / z.clip(1e-9)).astype(np.int64)
        ok &= (px >= 0) & (px < w) & (py >= 0) & (py < h)
        shade = 0.25 + 0.75 * np.clip(nrm @ light, 0.0, 1.0)
        pix_all.append((py * w + px)[ok])
        z_all.append(z[ok])
        rgb_all.append((shade[..., None] * base)[ok])

    depth = np.full(h * w, np.inf)
    color = np.zeros((h * w, 3))
    n_samples = 0
    if pix_all:
        pix, z, rgb = np.concatenate(pix_all), np.concatenate(z_all), np.concatenate(rgb_all)
        n_samples = int(pix.size)
        order = np.argsort(-z, kind="stable")  # 由远到近写入，最后写入的是最近者
        depth[pix[order]] = z[order]
        color[pix[order]] = rgb[order]
    covered = int(np.isfinite(depth).sum())
    stats = {
        "patches": scene.num_patches,
        "patches_visible": int(visible.sum()),
        "patches_k_clamped": clamped,
        "samples": n_samples,
        "covered_pixels": covered,
        "samples_per_covered_pixel": round(n_samples / covered, 2) if covered else 0.0,
        "dicer_bits": max_bits,
        "k_max": int(max(ku[visible].max(), kv[visible].max())) if visible.any() else 0,
    }
    return Frame(
        color=(color.reshape(h, w, 3).clip(0, 1) * 255 + 0.5).astype(np.uint8),
        depth=depth.reshape(h, w),
        stats=stats,
    )


def hole_rate(test: Frame, reference: Frame) -> float:
    """孔洞率：参考帧（更高采样率）覆盖、而被测帧漏掉的像素占参考覆盖的比例。"""
    ref = reference.covered
    return float((ref & ~test.covered).sum() / max(int(ref.sum()), 1))
