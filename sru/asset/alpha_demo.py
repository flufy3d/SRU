"""M4.4 的合成测试资产：带 MASK / BLEND 材质的小平面（不读外部模型）。

溟月（CC BY-NC-SA 4.0）的 8 张贴图 alpha 全是 255、10 个材质全是 OPAQUE，
所以 M4.4 在她身上没有验收对象（见 `docs/results/m4_4_alpha.md` 第 1 节）。
这里用一个程序生成的 6×2 面片平面做数值验证与图：

- 左三列是 MASK（`alpha_cutoff=0.5`）：圆孔、4 纹素的镂空格、全不透明各一片；
- 右三列是 BLEND：均匀 alpha=0.5、横向 alpha 渐变、64/192 的镂空格。

贴图是 64×64 的参数域 RGB565 + 8 位 alpha，与资产 BAKE 块的存法一致；
控制笼、模板面片和 `SruAsset` 都由生产代码（`sru.asset.stencil`）生成，不是
另写一套渲染路径。这个资产只用于测试与结果图，不写进仓库的 assets/。
"""

from __future__ import annotations

import numpy as np

from ..shading import shade
from .format import SruAsset
from .stencil import build_stencils

NX, NY = 6, 2
MASK_COLS = 3
CELL = 0.2
TEX = 64

_MTOON = {
    "base_color_factor": [1, 1, 1],
    "shade_color_factor": [0.64, 0.64, 0.64],
    "shade_is_base_texture": True,
    "shading_shift": 0.0,
    "shading_toony": 0.9,
    "rim_color": [0, 0, 0],
    "rim_fresnel_power": 5.0,
    "rim_lift": 0.0,
    "rim_lighting_mix": 1.0,
    "outline_width_mode": "none",
    "outline_width": 0.0,
    "outline_color": [0, 0, 0],
    "outline_lighting_mix": 1.0,
    "emissive_factor": [0, 0, 0],
    "emissive_strength": 1.0,
    "uv_animation": {"scroll_x": 0, "scroll_y": 0, "rotation": 0},
}


def _mat_row(mode: str, cutoff: float = 0.5, name: str = "alpha") -> dict:
    mt = dict(_MTOON)
    mt["alpha_mode"] = mode
    mt["alpha_cutoff"] = float(cutoff)
    row = {"category": name, "shade_class": "cloth", "name": name, "mtoon": mt}
    row["runtime"] = shade.runtime_params(row)
    return row


def _rgb565(r, g, b):
    return ((int(r) >> 3) << 11) | ((int(g) >> 2) << 5) | (int(b) >> 3)


def build_demo_asset(tex: int = TEX,
                     with_receiver: bool = True) -> tuple[SruAsset, np.ndarray, np.ndarray]:
    """返回 (asset, color_map (P,tex,tex) RGB565, alpha_map (P,tex,tex) 0..255)。

    `with_receiver=True` 时在 z=-0.45 再加一块 8×3 面片的灰板，用来接住前层
    MASK/BLEND 部件投出的影子（深度阴影）。
    """
    n = int(tex)
    P = NX * NY
    xs = (np.arange(NX + 1) - NX / 2) * CELL
    ys = (np.arange(NY + 1) - NY / 2) * CELL
    V = np.array([[x, y, 0.0] for y in ys for x in xs], dtype=np.float64)
    Q = np.array([[j * (NX + 1) + i, j * (NX + 1) + i + 1,
                   (j + 1) * (NX + 1) + i + 1, (j + 1) * (NX + 1) + i]
                  for j in range(NY) for i in range(NX)], dtype=np.int64)
    RX, RY = 8, 3
    if with_receiver:
        rxs = (np.arange(RX + 1) - RX / 2) * CELL * 1.25
        rys = ((np.arange(RY + 1) - RY / 2) * CELL * 1.25) - 0.15
        nv = V.shape[0]
        V = np.concatenate([V, np.array([[x, y, -0.70] for y in rys for x in rxs],
                                        dtype=np.float64)], axis=0)
        Q = np.concatenate([Q, np.array(
            [[nv + j * (RX + 1) + i, nv + j * (RX + 1) + i + 1,
              nv + (j + 1) * (RX + 1) + i + 1, nv + (j + 1) * (RX + 1) + i]
             for j in range(RY) for i in range(RX)], dtype=np.int64)], axis=0)
    st = build_stencils(V, Q)
    ctrl = np.rint(V * 4096.0).astype(np.int64)
    patches = st.num_patches
    n_recv = patches - P

    patch_material = np.array(
        [0 if (p % NX) < MASK_COLS else 1 for p in range(P)]
        + [2] * n_recv, dtype=np.int32)
    materials = [_mat_row("MASK", 0.5, "demo_mask"),
                 _mat_row("BLEND", 0.5, "demo_blend"),
                 _mat_row("OPAQUE", 0.5, "demo_receiver")]
    asset = SruAsset(
        control_points=ctrl,
        patch_indices=np.zeros((0, 4, 4), dtype=np.int64),
        patch_basis=np.zeros(patches, dtype=np.int8),
        patch_material=patch_material,
        patch_double_sided=np.zeros(patches, dtype=np.uint8),
        patch_flip=np.zeros(patches, dtype=np.uint8),
        patch_texture_slot=np.full(patches, -1, dtype=np.int32),
        patch_max_displacement=np.zeros(patches, dtype=np.int32),
        materials=materials,
        metadata={"source": "sru.asset.alpha_demo (synthetic)", "license": "none"},
        stencil_mode=True,
        patch_neighbors=st.patch_neighbors,
        patch_row_template=st.patch_row_template,
        patch_row_local=st.patch_row_local,
        stencil_weights=st.row_template_weights,
        stencil_frac_bits=14,
    )

    u = (np.arange(n, dtype=np.float64) + 0.5) / n
    uu, vv = np.meshgrid(u, u)          # [v, u]
    cmap = np.zeros((patches, n, n), dtype=np.int64)
    amap = np.full((patches, n, n), 255, dtype=np.int64)
    for p in range(P):
        col = p % NX
        # 底色：每个面片一个色相，便于确认覆盖区域
        # 底色：每列一个饱和色，便于看 alpha 图案
        base = np.array([[64, 112, 210], [60, 175, 110], [196, 84, 64],
                         [198, 60, 172], [80, 96, 216], [54, 168, 186]])[col]
        # 纵向轻微渐变（不用棋盘，避免和 alpha 图案混在一起）
        shade_f = 0.85 + 0.15 * uu
        rgb = np.zeros((n, n, 3), dtype=np.int64)
        for k in range(3):
            rgb[..., k] = np.clip(np.rint(base[k] * shade_f), 0, 255)
        cmap[p] = (((rgb[..., 0] >> 3) << 11) + ((rgb[..., 1] >> 2) << 5)
                   + (rgb[..., 2] >> 3))
        if col == 0:
            # MASK：实心圆孔，边缘是 0..255 的 2 纹素过渡
            r = np.hypot(uu - 0.5, vv - 0.5)
            amap[p] = np.clip(np.rint((0.36 - r) * 255.0 / 0.03), 0, 255)
        elif col == 1:
            # MASK：4 纹素的镂空格（检验 alpha 是逐片段采样而不是逐顶点）
            cell = ((np.arange(n)[None, :] // 4 + np.arange(n)[:, None] // 4) & 1)
            amap[p] = np.where(cell, 255, 0)
        elif col == 2:
            amap[p] = 255
        elif col == 3:
            # BLEND：均匀 0.5
            amap[p] = 128
        elif col == 4:
            # BLEND：横向 0..255 渐变
            amap[p] = np.clip(np.rint(uu * 255.0), 0, 255)
        else:
            # BLEND：64/192 的镂空格
            cell = ((np.arange(n)[None, :] // 8 + np.arange(n)[:, None] // 8) & 1)
            amap[p] = np.where(cell, 192, 64)
    if n_recv:
        # 灰板：单一底色，接影用
        gray = _rgb565(150, 150, 155)
        cmap[P:] = gray
        amap[P:] = 255
    return asset, cmap, amap
