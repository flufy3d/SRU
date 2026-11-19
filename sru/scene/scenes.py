"""测试场景。数据结构与硬件一致：控制点表 + 每片 16 个控制点索引。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class PatchScene:
    """ctrl: (V, 3) 浮点控制点；index: (N, 4, 4) 整数，index[n, a, b] 沿 u 为 a、沿 v 为 b。"""

    ctrl: np.ndarray
    index: np.ndarray
    basis: str = "bspline"
    double_sided: np.ndarray = field(default=None)
    flip: np.ndarray = field(default=None)

    def __post_init__(self):
        N = int(self.index.shape[0])
        if self.double_sided is None:
            self.double_sided = np.ones(N, dtype=bool)
        else:
            self.double_sided = np.asarray(self.double_sided).astype(bool).reshape(N)
        if self.flip is None:
            self.flip = np.zeros(N, dtype=bool)
        else:
            self.flip = np.asarray(self.flip).astype(bool).reshape(N)

    @property
    def num_patches(self) -> int:
        return int(self.index.shape[0])

    def patch_ctrl(self, ctrl: np.ndarray | None = None) -> np.ndarray:
        """取出每片的 4x4 控制点，(N, 4, 4, C)。可传入变换后的控制点表。"""
        table = self.ctrl if ctrl is None else ctrl
        return table[self.index]


def torus(nu: int = 48, nv: int = 24, major: float = 1.0, minor: float = 0.4) -> PatchScene:
    """周期控制网格的圆环。全部是规则面片，没有奇异点，适合做切分器的冒烟测试。"""
    a = np.arange(nu) * (2 * np.pi / nu)
    b = np.arange(nv) * (2 * np.pi / nv)
    aa, bb = np.meshgrid(a, b, indexing="ij")
    r = major + minor * np.cos(bb)
    ctrl = np.stack([r * np.cos(aa), minor * np.sin(bb), r * np.sin(aa)], axis=-1).reshape(-1, 3)

    k = np.arange(4)
    i = (np.arange(nu)[:, None, None, None] + k[None, None, :, None]) % nu
    j = (np.arange(nv)[None, :, None, None] + k[None, None, None, :]) % nv
    index = (i * nv + j).reshape(-1, 4, 4)
    return PatchScene(ctrl=ctrl, index=index)


def _load_teapot_raw() -> tuple[np.ndarray, np.ndarray]:
    path = Path(__file__).resolve().parents[1] / "data" / "teapot.data"
    verts: dict[int, tuple[float, float, float]] = {}
    patches: list[list[int]] = []
    for line in path.read_text(encoding="ascii", errors="replace").splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[0].isdigit():
            try:
                x, y, z = (float(parts[1]), float(parts[2]), float(parts[3]))
            except ValueError:
                continue
            verts[int(parts[0])] = (x, y, z)
        elif len(parts) == 17 and parts[0].isdigit() and all(p.lstrip("-").isdigit() for p in parts[1:]):
            patches.append([int(p) for p in parts[1:]])
    if not verts or not patches:
        raise RuntimeError("茶壶数据解析失败")
    n = max(verts)
    ctrl = np.zeros((n, 3), dtype=np.float64)
    for idx, (x, y, z) in verts.items():
        ctrl[idx - 1] = (x, y, z)
    patch_arr = (np.asarray(patches, dtype=np.int64) - 1).reshape(-1, 4, 4)
    return ctrl, patch_arr


def teapot() -> PatchScene:
    ctrl, index = _load_teapot_raw()
    # 原始数据是 z 轴朝上（高度沿 z）；转为 y 轴朝上（x 右、y 上、z 深度），
    # 壶嘴/壶把在左右、壶盖朝上。再居中并缩放，使默认相机下完整入画。
    ctrl = np.column_stack([ctrl[:, 0], ctrl[:, 2], -ctrl[:, 1]])
    ctrl = (ctrl - ctrl.mean(axis=0)) * 0.4
    return PatchScene(ctrl=ctrl, index=index, basis="bezier")


SCENES = {"torus": torus, "teapot": teapot}
