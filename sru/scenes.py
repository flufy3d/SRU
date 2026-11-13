"""测试场景。数据结构与硬件一致：控制点表 + 每片 16 个控制点索引。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PatchScene:
    """ctrl: (V, 3) 浮点控制点；index: (N, 4, 4) 整数，index[n, a, b] 沿 u 为 a、沿 v 为 b。"""

    ctrl: np.ndarray
    index: np.ndarray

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


SCENES = {"torus": torus}
