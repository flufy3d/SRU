"""SRU 资产格式 v0.2.1 读写（M2.2 起，M2.4 增加模板面片，M2.6 增加绑定/表情数据）。

v0.2.0 在 v0.1.0 的基础上增加：
  - PATCH chunk mode=1：每片存「邻域笼顶点索引 + 16 个行模板编号 + 行局部索引」，
    不再存 16 个独立 Bézier 控制点；
  - STENCIL chunk：行模板表（Q14 整数权重）。
旧 mode=0（16 索引 B 样条/Bézier 面片）继续支持，茶壶/圆环往返不变。

v0.2.1（M2.6）：
  - SKIN JSON 增加 bone_inverse_bind_matrices、bone_nodes、humanoid 映射；
  - EXPR JSON 增加 expr_frac_bits（默认 Q16），增量支持紧凑数组形式
    {"cps": [...], "dx": [...], "dy": [...], "dz": [...]}；
    旧 per-entry 形式 {"cp":..,"dx":..} 继续读取。

v0.2.3（M2.4e）：
  - 新增 TRIM chunk：每片面片的 8 位 N×N 裁剪距离场（只存需要裁剪的片，
    其余由 all_keep 标记），格式 `<BBfII>` + tau + 标记 + 数据。

v0.3.0（M2.5）：
  - 新增 BAKE chunk：每片的位移（8 位）+ 颜色（RGB565）+ alpha（8 位），
    每片独立的分辨率等级（1/2/4/8/16/32/64）；位移每片一个 Q16 步长。

v0.4.1（M2.46）：
  - 新增可选 DISP_EDGE chunk（M2.44 的「公共边共用位移」表）：每片四条边的边号 /
    方向 / 钉 0 标志、角点顶点号，边列样本 + 长度 + 步长，顶点样本 + 步长。
    0.4.0 的资产没有这个块，读出来是 None，渲染走旧模式（边界位移恒 0）。
    读取端接受 0.2.x / 0.3.x / 0.4.x。

v0.5.0（M2.58）：烘焙等级表拆成两张。
  - 0.4.1 及以前每片只有一张 `level_log2[P]`，位移 / 颜色 / alpha 三张图共用；
    M2.55 实测这张表必须取 `max(L_color, L_disp)`，颜色要 32 的片把位移也按 32 存，
    是文件字节的唯一瓶颈。
  - 0.5.0 的 BAKE chunk（ver=4）在等级表位置写两张：`color_level_log2[P]`（颜色与
    alpha 用）与 `disp_level_log2[P]`（位移用）；两张表的位宽、取值、`L = 2^v`
    与 0.4.1 完全相同（u8，0..6）。
  - **写出时两张表逐片相同就退回 0.4.1 布局**（文件头 0x00040001 + BAKE ver=2/3，
    单张表），默认等级规则（`view`）因此与 0.4.1 逐字节相同。读取端两种都接受，
    读到单张表时两张表取同一个值。
  - 硬件侧每片两个 3 比特等级字段（颜色 / 位移各一，值 0..5 对应 1..32）；文件里
    仍是 u8，只是有效位 3 位。
"""

from __future__ import annotations

import json
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

MAGIC = b"SRU\x00"
# 0.5.0：BAKE chunk 的等级表拆成两张（颜色/alpha 一张、位移一张，见文件头注释）。
# 两张表逐片相同时仍按 0.4.1 写出（单张表），所以默认规则下的输出逐字节不变。
FORMAT_VERSION = 0x00050000
FORMAT_VERSION_LEGACY = 0x00040001
# 0.5.1（M4.1）：MATERIAL 块带 MToon 参数与运行时定点参数，PATCH 的 material
# 号仍指材质表。块的布局没有变，旧读取器照常读；版本号只用来标记语义。
FORMAT_VERSION_MATERIAL = 0x00050001
# 0.5.2（M4.4）：runtime 里多 `alpha_mode` / `alpha_cutoff_q8`，BAKE 的 alpha
# 对 MASK/BLEND 存贴图 alpha（OPAQUE 仍是常数 255）。旧读取器忽略新键；
# 0.5.1 及以前的资产缺这两个键时按 OPAQUE 处理，画面逐位不变。
FORMAT_VERSION_ALPHA = 0x00050002
# 读取端接受的 major 版本：0.2 / 0.3 / 0.4 / 0.5
READABLE_VERSIONS = (0x200, 0x300, 0x400, 0x500)

CTRL_FRAC_BITS_DEFAULT = 12
SKIN_WEIGHT_FRAC_DEFAULT = 12
# 表情增量用 Q16：1 ulp = 1/65536 m ≈ 0.0153 mm，int16 范围 ±0.5 m。
# Q12（0.244 mm）太粗，眨眼/眉毛这类 0.1–1 mm 的增量会被量化掉。
EXPR_FRAC_BITS_DEFAULT = 16

# chunk types
CHUNK_CTRL = 1
CHUNK_PATCH = 2
CHUNK_TEXTURE = 3
CHUNK_SKIN = 4
CHUNK_EXPR = 5
CHUNK_MATERIAL = 6
CHUNK_SPRING = 7
CHUNK_META = 8
CHUNK_STENCIL = 9
CHUNK_TRIM = 10
CHUNK_BAKE = 11
CHUNK_DISP_EDGE = 12


class SruFormatError(Exception):
    pass


@dataclass
class SruAsset:
    ctrl_frac_bits: int = CTRL_FRAC_BITS_DEFAULT
    ctrl_coord_bits: int = 16
    skin_weight_frac: int = SKIN_WEIGHT_FRAC_DEFAULT
    control_points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.int64))
    patch_indices: np.ndarray = field(default_factory=lambda: np.zeros((0, 4, 4), dtype=np.int64))
    patch_basis: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int8))  # 0 bspline, 1 bezier
    patch_material: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    patch_double_sided: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))
    patch_flip: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))
    patch_texture_slot: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    patch_max_displacement: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    # skinning
    bone_names: List[str] = field(default_factory=list)
    bone_parents: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    bone_rest_matrices: np.ndarray = field(default_factory=lambda: np.zeros((0, 4, 4), dtype=np.float64))
    bone_inverse_bind_matrices: np.ndarray = field(default_factory=lambda: np.zeros((0, 4, 4), dtype=np.float64))
    bone_nodes: List[int] = field(default_factory=list)
    humanoid: Dict[str, int] = field(default_factory=dict)
    cp_bone_indices: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), dtype=np.int32))
    cp_bone_weights: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), dtype=np.int32))
    # expressions
    expression_names: List[str] = field(default_factory=list)
    expression_increments: List[dict] = field(default_factory=list)
    expr_frac_bits: int = EXPR_FRAC_BITS_DEFAULT
    # materials
    materials: List[dict] = field(default_factory=list)
    # spring/host
    spring_data: Optional[dict] = None
    # metadata
    metadata: dict = field(default_factory=dict)
    # textures raw chunk (optional)
    texture_chunk: Optional[bytes] = None
    # M2.4 stencil patches
    stencil_mode: bool = False
    patch_neighbors: List[np.ndarray] = field(default_factory=list)
    patch_row_template: np.ndarray = field(default_factory=lambda: np.zeros((0, 16), dtype=np.int64))
    patch_row_local: List[List[np.ndarray]] = field(default_factory=list)
    stencil_weights: List[np.ndarray] = field(default_factory=list)
    stencil_frac_bits: int = 14
    # M2.4b：行模板的规范角色 slot 序列（与 stencil_weights 一一对应）。
    # 有它时 PATCH 用 mode=2，不再逐片存行局部索引。
    stencil_slots: List[np.ndarray] = field(default_factory=list)
    # M2.4e：每片面片的裁剪距离场（8 位，N×N，单位 mm，q=128 为 trim=0）。
    # trim_all_keep[p]=1 时该片不存数据。0 表示资产没有裁剪块。
    trim_N: int = 0
    trim_range_mm: float = 0.0
    trim_tau_mm: float = 0.0
    trim_all_keep: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))
    trim_data: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0), dtype=np.uint8))
    # M2.5：位移/颜色/alpha 烘焙贴图（每片独立等级）。
    # M2.58（0.5.0）：等级表拆成两张。`bake_level_log2` 是**颜色与 alpha** 用的那张
    # （0.4.1 及以前唯一的一张），`bake_disp_level_log2` 是**位移**用的那张；
    # None 表示「与颜色表相同」（旧资产、默认 view 规则）。
    bake_level_log2: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))
    bake_disp_level_log2: Optional[np.ndarray] = None
    bake_disp_step_q16: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    bake_disp: List[np.ndarray] = field(default_factory=list)
    bake_color: List[np.ndarray] = field(default_factory=list)
    bake_alpha: List[np.ndarray] = field(default_factory=list)
    bake_flags: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))
    # 0 = RGB565 直存；1 = 4x4 块、4 色 + 2 位索引（BC1 式，解码只要移位/加）
    bake_color_mode: int = 0
    # M2.46：可选的共享边位移块（0.4.1）。None = 0.4.0 资产，渲染走旧模式。
    # 键与 `dispedge.pack_disp_edge` 一致：patch_edge_id / patch_edge_flip /
    # patch_edge_pinned / patch_degenerate / patch_corner_vid / edge_cols /
    # edge_len / edge_step_q16 / vert_disp / vert_step_q16。
    disp_edge: Optional[dict] = None

    @property
    def has_disp_edge(self) -> bool:
        return self.disp_edge is not None

    @property
    def num_control_points(self) -> int:
        return int(self.control_points.shape[0])

    def level_log2_tables(self):
        """(颜色/alpha 等级 log2, 位移等级 log2)，各 (P,) int64。

        0.5.0 起两张表分开；`bake_disp_level_log2` 为 None（旧资产 / 默认规则）时
        两张表取同一个值。两张表都为空时返回两个空数组。
        """
        lc = np.asarray(self.bake_level_log2 if self.bake_level_log2 is not None
                        else np.zeros(0, np.uint8), np.int64).reshape(-1)
        ld = self.bake_disp_level_log2
        if ld is None:
            return lc, lc
        ld = np.asarray(ld, np.int64).reshape(-1)
        if lc.size and ld.size != lc.size:
            raise SruFormatError(
                f"位移等级表长度 {ld.size} != 颜色等级表 {lc.size}")
        return lc, ld

    def has_split_levels(self) -> bool:
        """两张等级表是否逐片不同（即 0.5.0 的写出布局）。"""
        if not self.bake_disp:
            return False
        lc, ld = self.level_log2_tables()
        return bool(lc.size and not np.array_equal(lc, ld))

    @property
    def num_patches(self) -> int:
        if self.stencil_mode:
            return int(self.patch_row_template.shape[0])
        return int(self.patch_indices.shape[0])


def _validate(asset: SruAsset) -> None:
    cp = np.asarray(asset.control_points)
    if cp.ndim != 2 or cp.shape[1] != 3:
        raise SruFormatError("control_points 必须是 (V,3)")
    P = int(asset.num_patches)
    if asset.stencil_mode:
        if asset.patch_row_template.shape != (P, 16):
            raise SruFormatError("patch_row_template 必须是 (P,16)")
        if len(asset.patch_neighbors) != P or len(asset.patch_row_local) != P:
            raise SruFormatError("patch_neighbors / patch_row_local 长度必须是 P")
        if np.asarray(asset.patch_row_template).size:
            tmax = int(np.max(asset.patch_row_template))
            if tmax >= len(asset.stencil_weights):
                raise SruFormatError("行模板编号越界")
        one = 1 << int(asset.stencil_frac_bits)
        for w in asset.stencil_weights:
            if int(np.sum(w)) != one:
                raise SruFormatError("行模板权重和必须等于 2^frac_bits")
    elif np.asarray(asset.patch_indices).shape != (P, 4, 4):
        raise SruFormatError("patch_indices 必须是 (P,4,4)")
    basis_ok = True if asset.stencil_mode else None
    for name, arr in (
        ("patch_basis", asset.patch_basis) if not asset.stencil_mode else ("patch_basis", np.zeros(P, dtype=np.int8)),
        ("patch_material", asset.patch_material),
        ("patch_double_sided", asset.patch_double_sided),
        ("patch_flip", asset.patch_flip),
        ("patch_texture_slot", asset.patch_texture_slot),
        ("patch_max_displacement", asset.patch_max_displacement),
    ):
        a = np.asarray(arr)
        if a.shape != (P,):
            raise SruFormatError(f"{name} 形状 {a.shape} != ({P},)")
    # range check int16
    if cp.size and (cp.min() < -32768 or cp.max() > 32767):
        raise SruFormatError("控制点超出 int16 范围")
    if np.asarray(asset.patch_indices).size:
        pi = np.asarray(asset.patch_indices)
        if pi.min() < 0 or pi.max() > 65535:
            raise SruFormatError("控制点索引超出 uint16 范围")
    # 蒙皮权重：每行和恰为 1<<skin_weight_frac（全零行允许，表示无蒙皮）
    cbw = np.asarray(asset.cp_bone_weights, dtype=np.int64)
    if cbw.size:
        if cbw.shape != (cp.shape[0], 4):
            raise SruFormatError("cp_bone_weights 必须是 (V,4)")
        if cbw.min() < 0:
            raise SruFormatError("cp_bone_weights 不能为负")
        one = 1 << int(asset.skin_weight_frac)
        sums = cbw.sum(axis=1)
        bad = (sums != 0) & (sums != one)
        if bad.any():
            raise SruFormatError("cp_bone_weights 每行和必须为 0 或 2^skin_weight_frac")
        cbi = np.asarray(asset.cp_bone_indices, dtype=np.int64)
        if cbi.size and cbi.shape != (cp.shape[0], 4):
            raise SruFormatError("cp_bone_indices 必须是 (V,4)")
        if cbi.size and asset.bone_names and cbi.max() >= len(asset.bone_names):
            raise SruFormatError("cp_bone_indices 超出骨骼表范围")
    # 表情增量：Q(expr_frac_bits) int16 范围
    bits = int(asset.expr_frac_bits)
    if not (0 < bits <= 20):
        raise SruFormatError("expr_frac_bits 超出范围")
    lim = (1 << 15) - 1
    for entry in asset.expression_increments:
        if "cps" in entry:
            n = len(entry.get("cps", []))
            if any(len(entry.get(k, [])) != n for k in ("dx", "dy", "dz")):
                raise SruFormatError("表情增量的 cps/dx/dy/dz 长度不一致")
        entries = [entry]
        if isinstance(entry.get("increments"), list):
            entries = list(entry["increments"])
        for item in entries:
            for key in ("dx", "dy", "dz"):
                vals = np.asarray(item.get(key, []), dtype=np.int64).reshape(-1)
                if vals.size and (vals.min() < -(lim + 1) or vals.max() > lim):
                    raise SruFormatError(f"表情增量 {key} 超出 int16 范围")
    # M2.58：两张烘焙等级表形状自洽（0.5.0 起；旧资产两张相同）
    if asset.bake_disp:
        lc, ld = asset.level_log2_tables()
        if lc.size != P or ld.size != P:
            raise SruFormatError(f"烘焙等级表长度 {lc.size}/{ld.size} != 面片数 {P}")
    # 可选共享边块：形状自洽（M2.46）
    de = asset.disp_edge
    if de is not None:
        peid = np.asarray(de["patch_edge_id"])
        if peid.shape != (P, 4):
            raise SruFormatError(f"patch_edge_id 必须是 ({P},4)")
        for name, want in (("patch_edge_flip", (P, 4)), ("patch_edge_pinned", (P, 4)),
                           ("patch_corner_vid", (P, 4)), ("patch_degenerate", (P,))):
            if name in de and np.asarray(de[name]).shape != want:
                raise SruFormatError(f"{name} 形状必须是 {want}")
        E = int(np.asarray(de["edge_len"]).reshape(-1).size)
        if np.asarray(de["edge_step_q16"]).reshape(-1).size != E:
            raise SruFormatError("edge_step_q16 长度必须等于边数")
        cols = np.asarray(de["edge_cols"])
        if cols.ndim != 2 or cols.shape[0] != E:
            raise SruFormatError("edge_cols 必须是 (E,Lmax)")
        lens = np.asarray(de["edge_len"]).reshape(-1).astype(np.int64)
        if lens.size and (lens.min() < 1 or lens.max() > cols.shape[1]):
            raise SruFormatError("edge_len 必须落在 1..Lmax")
        vd = np.asarray(de["vert_disp"]).reshape(-1)
        if np.asarray(de["vert_step_q16"]).reshape(-1).size != vd.size:
            raise SruFormatError("vert_step_q16 长度必须等于顶点样本数")


def write_sru(path, asset: SruAsset, version: int | None = None) -> None:
    _validate(asset)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cp = np.asarray(asset.control_points, dtype=np.int64)
    # M2.58：两张等级表逐片相同时退回 0.4.1 布局（含文件头版本），
    # 默认规则（view）的输出因此与 0.4.1 逐字节相同。
    split_levels = asset.has_split_levels()
    if version is None:
        version = FORMAT_VERSION if split_levels else FORMAT_VERSION_LEGACY
    elif version not in (FORMAT_VERSION, FORMAT_VERSION_MATERIAL,
                         FORMAT_VERSION_ALPHA, FORMAT_VERSION_LEGACY):
        raise SruFormatError(f"未知写出格式版本 {version:#x}")
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", version))
        f.write(struct.pack("<BBB", int(asset.ctrl_frac_bits), int(asset.ctrl_coord_bits), int(asset.skin_weight_frac)))
        f.write(b"\x00")  # reserved
        f.write(struct.pack("<II", int(cp.shape[0]), int(asset.num_patches)))

        # CTRL chunk
        payload = cp.astype(np.int16).reshape(-1).tobytes()
        _write_chunk(f, CHUNK_CTRL, payload)

        # PATCH chunk
        P = int(asset.num_patches)
        mat_arr = np.asarray(asset.patch_material, dtype=np.int64).reshape(P).astype(np.uint16)
        ds_arr = np.asarray(asset.patch_double_sided, dtype=np.uint8).reshape(P)
        flip_arr = np.asarray(asset.patch_flip, dtype=np.uint8).reshape(P)
        slot_arr = np.asarray(asset.patch_texture_slot, dtype=np.int64).reshape(P).astype(np.int16)
        disp_arr = np.asarray(asset.patch_max_displacement, dtype=np.int64).reshape(P).astype(np.int16)

        if asset.stencil_mode and len(asset.stencil_slots) == len(asset.stencil_weights)                 and len(asset.stencil_slots) > 0:
            # mode=2：每片只存邻域索引 + 16 个行模板号；行局部索引由模板里的
            # 规范角色 slot 序列推出（不逐片存）。
            neigh = [np.asarray(x, dtype=np.int64).reshape(-1) for x in asset.patch_neighbors]
            neigh_off = np.zeros(P + 1, dtype=np.uint64)
            for i, a in enumerate(neigh):
                neigh_off[i + 1] = neigh_off[i] + a.size
            neigh_flat = np.concatenate(neigh).astype(np.uint16) if neigh else np.zeros(0, dtype=np.uint16)
            rids = np.asarray(asset.patch_row_template, dtype=np.int64).reshape(P, 16).astype(np.uint16)
            parts = [struct.pack("<IB", P, 2)]
            parts.append(neigh_off.astype("<u4").tobytes())
            parts.append(neigh_flat.tobytes())
            parts.append(rids.tobytes())
            parts.append(mat_arr.tobytes())
            parts.append(ds_arr.tobytes())
            parts.append(flip_arr.tobytes())
            parts.append(slot_arr.tobytes())
            parts.append(disp_arr.tobytes())
            _write_chunk(f, CHUNK_PATCH, b"".join(parts))
            st_parts = [struct.pack("<IB", len(asset.stencil_weights), int(asset.stencil_frac_bits))]
            for w, sl in zip(asset.stencil_weights, asset.stencil_slots):
                a = np.asarray(w, dtype=np.int64).reshape(-1)
                b = np.asarray(sl, dtype=np.int64).reshape(-1)
                if a.size != b.size:
                    raise SruFormatError("stencil 权重与 slot 数量不一致")
                st_parts.append(struct.pack("<H", int(a.size)))
                st_parts.append(a.astype(np.int16).tobytes())
                st_parts.append(b.astype(np.uint8).tobytes())
            _write_chunk(f, CHUNK_STENCIL, b"".join(st_parts))
        elif asset.stencil_mode:
            neigh = [np.asarray(x, dtype=np.int64).reshape(-1) for x in asset.patch_neighbors]
            neigh_off = np.zeros(P + 1, dtype=np.uint64)
            for i, a in enumerate(neigh):
                neigh_off[i + 1] = neigh_off[i] + a.size
            neigh_flat = np.concatenate(neigh).astype(np.uint16) if neigh else np.zeros(0, dtype=np.uint16)
            rids = np.asarray(asset.patch_row_template, dtype=np.int64).reshape(P, 16).astype(np.uint16)
            local = [[np.asarray(x, dtype=np.int64).reshape(-1) for x in rows]
                     for rows in asset.patch_row_local]
            local_off = np.zeros(P * 16 + 1, dtype=np.uint64)
            k = 0
            for rows in local:
                for a in rows:
                    local_off[k + 1] = local_off[k] + a.size
                    k += 1
            local_flat = (np.concatenate([a for rows in local for a in rows]).astype(np.uint8)
                          if k and local_off[-1] else np.zeros(0, dtype=np.uint8))
            parts = [struct.pack("<IB", P, 1)]
            parts.append(neigh_off.astype("<u4").tobytes())
            parts.append(neigh_flat.tobytes())
            parts.append(rids.tobytes())
            parts.append(local_off.astype("<u4").tobytes())
            parts.append(local_flat.tobytes())
            parts.append(mat_arr.tobytes())
            parts.append(ds_arr.tobytes())
            parts.append(flip_arr.tobytes())
            parts.append(slot_arr.tobytes())
            parts.append(disp_arr.tobytes())
            _write_chunk(f, CHUNK_PATCH, b"".join(parts))
            # STENCIL chunk
            st_parts = [struct.pack("<IB", len(asset.stencil_weights), int(asset.stencil_frac_bits))]
            for w in asset.stencil_weights:
                a = np.asarray(w, dtype=np.int64).reshape(-1)
                st_parts.append(struct.pack("<H", int(a.size)))
                st_parts.append(a.astype(np.int16).tobytes())
            _write_chunk(f, CHUNK_STENCIL, b"".join(st_parts))
        else:
            idx_arr = np.asarray(asset.patch_indices, dtype=np.int64).reshape(P, 16).astype(np.uint16)
            basis_arr = np.asarray(asset.patch_basis, dtype=np.uint8).reshape(P)
            parts = [struct.pack("<IB", P, 0)]
            parts.append(idx_arr.tobytes())
            parts.append(basis_arr.tobytes())
            parts.append(mat_arr.tobytes())
            parts.append(ds_arr.tobytes())
            parts.append(flip_arr.tobytes())
            parts.append(slot_arr.tobytes())
            parts.append(disp_arr.tobytes())
            _write_chunk(f, CHUNK_PATCH, b"".join(parts))

        # SKIN chunk (JSON)
        skin_obj = {
            "bone_names": list(asset.bone_names),
            "bone_parents": [int(x) for x in np.asarray(asset.bone_parents).reshape(-1).tolist()],
            "bone_rest_matrices": np.asarray(asset.bone_rest_matrices, dtype=np.float64).reshape(-1, 16).tolist() if np.asarray(asset.bone_rest_matrices).size else [],
            "bone_inverse_bind_matrices": np.asarray(asset.bone_inverse_bind_matrices, dtype=np.float64).reshape(-1, 16).tolist() if np.asarray(asset.bone_inverse_bind_matrices).size else [],
            "bone_nodes": [int(x) for x in list(asset.bone_nodes)],
            "humanoid": {str(k): int(v) for k, v in dict(asset.humanoid).items()},
            "cp_bone_indices": np.asarray(asset.cp_bone_indices, dtype=np.int64).tolist() if np.asarray(asset.cp_bone_indices).size else [],
            "cp_bone_weights": np.asarray(asset.cp_bone_weights, dtype=np.int64).tolist() if np.asarray(asset.cp_bone_weights).size else [],
            "skin_weight_frac": int(asset.skin_weight_frac),
        }
        _write_chunk(f, CHUNK_SKIN, json.dumps(skin_obj, ensure_ascii=False).encode("utf-8"))

        # EXPR chunk (JSON)
        expr_obj = {
            "expression_names": list(asset.expression_names),
            "increments": asset.expression_increments,
            "expr_frac_bits": int(asset.expr_frac_bits),
        }
        _write_chunk(f, CHUNK_EXPR, json.dumps(expr_obj, ensure_ascii=False).encode("utf-8"))

        # MATERIAL chunk (JSON)
        _write_chunk(f, CHUNK_MATERIAL, json.dumps(list(asset.materials), ensure_ascii=False).encode("utf-8"))

        # SPRING chunk (JSON)
        spring_obj = asset.spring_data if asset.spring_data is not None else {}
        _write_chunk(f, CHUNK_SPRING, json.dumps(spring_obj, ensure_ascii=False).encode("utf-8"))

        # META chunk (JSON)
        _write_chunk(f, CHUNK_META, json.dumps(dict(asset.metadata), ensure_ascii=False).encode("utf-8"))

        # TEXTURE chunk (optional raw)
        if asset.texture_chunk is not None:
            _write_chunk(f, CHUNK_TEXTURE, bytes(asset.texture_chunk))

        # TRIM chunk (M2.4e)：只存需要裁剪的片
        if int(asset.trim_N) > 0 and np.asarray(asset.trim_data).size:
            N = int(asset.trim_N)
            P = int(asset.num_patches)
            keep = np.asarray(asset.trim_all_keep, dtype=np.uint8).reshape(P)
            data = np.asarray(asset.trim_data, dtype=np.uint8).reshape(P, N, N)
            need = keep == 0
            payload = [struct.pack("<BBfII", N, 0, float(asset.trim_range_mm), P,
                                   int(need.sum())),
                       struct.pack("<f", float(asset.trim_tau_mm)),
                       keep.tobytes(),
                       data[need].tobytes()]
            _write_chunk(f, CHUNK_TRIM, b"".join(payload))

        # BAKE chunk (M2.5)：每片位移 + 颜色 + alpha，独立等级
        if asset.bake_disp:
            P = int(asset.num_patches)
            lc, ld = asset.level_log2_tables()
            if lc.size != P or ld.size != P:
                raise SruFormatError("BAKE 等级表长度必须等于面片数")
            if len(asset.bake_disp) != P or len(asset.bake_color) != P or len(asset.bake_alpha) != P:
                raise SruFormatError("BAKE 数组长度必须等于面片数")
            step = np.asarray(asset.bake_disp_step_q16, dtype=np.int64).reshape(P)
            flags = (np.asarray(asset.bake_flags, dtype=np.int64).reshape(P)
                     if np.asarray(asset.bake_flags).size else np.zeros(P, dtype=np.int64))
            cmode = int(getattr(asset, "bake_color_mode", 0))
            # ver=4（0.5.0）：颜色表 + 位移表；ver=2/3（0.4.1）：单张表。
            ver = 4 if split_levels else (3 if cmode else 2)
            lv = lc.astype(np.uint8).tobytes()
            if ver == 4:
                lv += ld.astype(np.uint8).tobytes()
            parts = [struct.pack("<BBBB", ver, 8, 2 if cmode else 1, 8),
                     struct.pack("<I", P),
                     lv, step.astype("<i4").tobytes(),
                     flags.astype(np.uint8).tobytes()]
            for p in range(P):
                Lc = int(1 << int(lc[p]))
                Ld = int(1 << int(ld[p]))
                d = np.asarray(asset.bake_disp[p], dtype=np.uint8).reshape(Ld, Ld)
                c = np.asarray(asset.bake_color[p], dtype=np.uint16).reshape(Lc, Lc)
                a = np.asarray(asset.bake_alpha[p], dtype=np.uint8).reshape(Lc, Lc)
                fl = int(flags[p])
                parts.append(d.reshape(-1)[:1].tobytes() if (fl & 1) else d.tobytes())
                if fl & 2:
                    parts.append(c.reshape(-1)[:1].astype("<u2").tobytes())
                elif cmode:
                    parts.append(_bc1_encode(c))
                else:
                    parts.append(c.astype("<u2").tobytes())
                if not (fl & 4):
                    parts.append(a.tobytes())
            _write_chunk(f, CHUNK_BAKE, b"".join(parts))

        # DISP_EDGE chunk（M2.46，可选）：公共边共用位移的整数表
        if asset.disp_edge is not None:
            de = asset.disp_edge
            P = int(asset.num_patches)
            peid = np.asarray(de["patch_edge_id"], dtype=np.int64).reshape(P, 4)
            pflip = np.asarray(de["patch_edge_flip"], dtype=np.uint8).reshape(P, 4)
            ppin = np.asarray(de["patch_edge_pinned"], dtype=np.uint8).reshape(P, 4)
            pdeg = (np.asarray(de.get("patch_degenerate",
                                      np.zeros(P, dtype=bool)), dtype=np.uint8).reshape(P)
                    if "patch_degenerate" in de else np.zeros(P, dtype=np.uint8))
            pcorner = np.asarray(de["patch_corner_vid"], dtype=np.int64).reshape(P, 4)
            lens = np.asarray(de["edge_len"], dtype=np.int64).reshape(-1)
            estep = np.asarray(de["edge_step_q16"], dtype=np.int64).reshape(-1)
            cols = np.asarray(de["edge_cols"], dtype=np.uint8)
            vdisp = np.asarray(de["vert_disp"], dtype=np.uint8).reshape(-1)
            vstep = np.asarray(de["vert_step_q16"], dtype=np.int64).reshape(-1)
            E = int(lens.size)
            Lmax = int(cols.shape[1]) if cols.ndim == 2 else 0
            if cols.size and (cols.ndim != 2 or cols.shape[0] != E):
                raise SruFormatError("edge_cols 形状与边数不一致")
            if vdisp.size != vstep.size:
                raise SruFormatError("顶点样本与步长长度不一致")
            parts = [struct.pack("<IIIII", P, E, Lmax, int(vdisp.size), 0),
                     peid.astype("<i4").tobytes(),
                     pflip.tobytes(), ppin.tobytes(), pdeg.tobytes(),
                     pcorner.astype("<i4").tobytes(),
                     lens.astype("<u2").tobytes(),
                     estep.astype("<i4").tobytes(),
                     (cols.reshape(-1) if cols.size else np.zeros(0, np.uint8)).tobytes(),
                     vstep.astype("<i4").tobytes(),
                     vdisp.tobytes()]
            _write_chunk(f, CHUNK_DISP_EDGE, b"".join(parts))


def _bc1_encode(c):
    """(L,L) uint16 RGB565 -> BC1 式块字节（每 4x4 块两个 565 端点 + 2 位索引）。"""
    c = np.asarray(c, dtype=np.int64)
    L = c.shape[0]
    r = ((c >> 11) & 31) << 3
    g = ((c >> 5) & 63) << 2
    b = (c & 31) << 3
    rgb = np.stack([r, g, b], -1)
    pad = np.zeros(((L + 3) // 4 * 4, (L + 3) // 4 * 4, 3), dtype=np.int64)
    pad[:L, :L] = rgb
    nb = (L + 3) // 4
    out = bytearray()
    for by in range(nb):
        for bx in range(nb):
            blk = pad[by * 4:by * 4 + 4, bx * 4:bx * 4 + 4].reshape(-1, 3)
            lo = blk.min(0)
            hi = blk.max(0)
            if np.all(hi == lo):
                lo = hi
            lv = np.stack([lo, hi,
                           (2 * lo + hi + 1.5) // 3,
                           (lo + 2 * hi + 1.5) // 3]).astype(np.int64)
            d = ((blk[:, None, :] - lv[None, :, :]) ** 2).sum(-1)
            idx = d.argmin(1)
            c0 = (int(lo[0] >> 3) << 11) | (int(lo[1] >> 2) << 5) | int(lo[2] >> 3)
            c1 = (int(hi[0] >> 3) << 11) | (int(hi[1] >> 2) << 5) | int(hi[2] >> 3)
            bits = 0
            for k, v in enumerate(idx):
                bits |= int(v) << (2 * k)
            out += struct.pack("<HHI", c0, c1, bits)
    return bytes(out)


def _bc1_decode(raw, L):
    """BC1 块字节 -> (L,L) uint16 RGB565（整数、向量化解码）。"""
    B = (L + 3) // 4
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 8).astype(np.int64)
    c0 = arr[:, 0] | (arr[:, 1] << 8)
    c1 = arr[:, 2] | (arr[:, 3] << 8)
    bits = arr[:, 4] | (arr[:, 5] << 8) | (arr[:, 6] << 16) | (arr[:, 7] << 24)

    def _rgb(c):
        return np.stack([((c >> 11) & 31) << 3, ((c >> 5) & 63) << 2, (c & 31) << 3], -1)

    a = _rgb(c0)
    b = _rgb(c1)
    lv = np.stack([a, b, (2 * a + b + 1) // 3, (a + 2 * b + 1) // 3], axis=1)  # (nb,4,3)
    nb = lv.shape[0]
    shifts = (2 * np.arange(16))[None, :]
    idx = (bits[:, None] >> shifts) & 3                                       # (nb,16)
    col = lv[np.arange(nb)[:, None], idx]                                     # (nb,16,3)
    col = col.reshape(nb, 4, 4, 3)
    side = B
    grid = col.reshape(side, side, 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(side * 4, side * 4, 3)
    r = grid[..., 0] >> 3
    g = grid[..., 1] >> 2
    bb = grid[..., 2] >> 3
    out = (r << 11) | (g << 5) | bb
    return out[:L, :L].reshape(-1).astype(np.uint16)


def _write_chunk(f, ctype, payload):
    f.write(struct.pack("<II", ctype, len(payload)))
    f.write(payload)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    f.write(struct.pack("<I", crc))


def read_sru(path) -> SruAsset:
    path = Path(path)
    data = path.read_bytes()
    if len(data) < 20:
        raise SruFormatError("文件过短")
    if data[:4] != MAGIC:
        raise SruFormatError(f"魔数不符: {data[:4]!r}")
    version = struct.unpack("<I", data[4:8])[0]
    # 0.3.0 起仍读 0.2.x 的旧文件（PATCH mode=0/1/2、STENCIL、TRIM 布局未变）。
    # 0.4.1 只加了可选的 DISP_EDGE 块，0.4.0 照常读。
    # 0.5.0 只改了 BAKE 块的等级表（ver=4 两张表），0.2–0.4 照常读。
    if version != FORMAT_VERSION and version != FORMAT_VERSION_LEGACY \
            and (version >> 8) not in READABLE_VERSIONS:
        raise SruFormatError(f"格式版本不符: {version:#x} != {FORMAT_VERSION:#x}")
    # 同 major.minor 的补丁版本可以互读（0.2.1 的 mode=1 文件仍能读）。
    ctrl_frac_bits, ctrl_coord_bits, skin_weight_frac, reserved = struct.unpack("<BBBB", data[8:12])
    num_ctrl, num_patches = struct.unpack("<II", data[12:20])
    off = 20

    # chunk storage
    chunks = {}
    texture_raw = None
    while off < len(data):
        if off + 8 > len(data):
            raise SruFormatError("chunk 头越界")
        ctype, length = struct.unpack("<II", data[off:off + 8])
        off += 8
        if off + length + 4 > len(data):
            raise SruFormatError("chunk 数据越界")
        payload = data[off:off + length]
        off += length
        crc = struct.unpack("<I", data[off:off + 4])[0]
        off += 4
        if (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
            raise SruFormatError(f"chunk {ctype} CRC 校验失败")
        if ctype == CHUNK_CTRL:
            chunks[CHUNK_CTRL] = payload
        elif ctype == CHUNK_PATCH:
            chunks[CHUNK_PATCH] = payload
        elif ctype == CHUNK_SKIN:
            chunks[CHUNK_SKIN] = payload
        elif ctype == CHUNK_EXPR:
            chunks[CHUNK_EXPR] = payload
        elif ctype == CHUNK_MATERIAL:
            chunks[CHUNK_MATERIAL] = payload
        elif ctype == CHUNK_SPRING:
            chunks[CHUNK_SPRING] = payload
        elif ctype == CHUNK_META:
            chunks[CHUNK_META] = payload
        elif ctype == CHUNK_STENCIL:
            chunks[CHUNK_STENCIL] = payload
        elif ctype == CHUNK_TRIM:
            chunks[CHUNK_TRIM] = payload
        elif ctype == CHUNK_BAKE:
            chunks[CHUNK_BAKE] = payload
        elif ctype == CHUNK_DISP_EDGE:
            chunks[CHUNK_DISP_EDGE] = payload
        elif ctype == CHUNK_TEXTURE:
            texture_raw = payload
        else:
            # unknown chunk: skip (forward compat)
            pass

    # parse CTRL
    if CHUNK_CTRL not in chunks:
        raise SruFormatError("缺少 CTRL chunk")
    ctrl_payload = chunks[CHUNK_CTRL]
    if len(ctrl_payload) != num_ctrl * 3 * 2:
        # maybe allow? strict
        pass
    cp_arr = np.frombuffer(ctrl_payload, dtype=np.int16).astype(np.int64)
    if cp_arr.size < num_ctrl * 3:
        raise SruFormatError("CTRL chunk 数据不足")
    cp_arr = cp_arr[:num_ctrl * 3].reshape(num_ctrl, 3)

    # parse PATCH
    if CHUNK_PATCH not in chunks:
        raise SruFormatError("缺少 PATCH chunk")
    p = chunks[CHUNK_PATCH]
    if len(p) < 5:
        raise SruFormatError("PATCH chunk 过短")
    P = struct.unpack("<I", p[:4])[0]
    mode = p[4]
    if P != num_patches:
        num_patches = P
    o = 5
    def read_arr(dtype, count):
        nonlocal o
        itemsize = np.dtype(dtype).itemsize
        n = count * itemsize
        if o + n > len(p):
            raise SruFormatError("PATCH chunk 数据不足")
        arr = np.frombuffer(p[o:o + n], dtype=dtype).copy()
        o += n
        return arr

    stencil_mode = mode in (0, 1, 2) and mode != 0
    patch_neighbors = []
    patch_row_template = np.zeros((0, 16), dtype=np.int64)
    patch_row_local = []
    stencil_weights = []
    stencil_frac_bits = 14
    idx_flat = np.zeros((0, 4, 4), dtype=np.int64)
    basis_arr = np.zeros(0, dtype=np.int8)
    if mode == 0:
        idx_flat = read_arr(np.uint16, num_patches * 16).astype(np.int64).reshape(num_patches, 4, 4)
        basis_arr = read_arr(np.uint8, num_patches).astype(np.int8).reshape(num_patches)
    elif mode == 2:
        n_off = read_arr(np.uint32, num_patches + 1).astype(np.int64)
        n_flat = read_arr(np.uint16, int(n_off[-1]) if n_off.size else 0).astype(np.int64)
        patch_neighbors = [n_flat[n_off[i]:n_off[i + 1]] for i in range(num_patches)]
        patch_row_template = read_arr(np.uint16, num_patches * 16).astype(np.int64).reshape(num_patches, 16)
        patch_row_local = None   # 由 STENCIL 的 slot 序列表展开
    elif mode == 1:
        n_off = read_arr(np.uint32, num_patches + 1).astype(np.int64)
        n_flat = read_arr(np.uint16, int(n_off[-1]) if n_off.size else 0).astype(np.int64)
        patch_neighbors = [n_flat[n_off[i]:n_off[i + 1]] for i in range(num_patches)]
        patch_row_template = read_arr(np.uint16, num_patches * 16).astype(np.int64).reshape(num_patches, 16)
        l_off = read_arr(np.uint32, num_patches * 16 + 1).astype(np.int64)
        l_flat = read_arr(np.uint8, int(l_off[-1]) if l_off.size else 0).astype(np.int64)
        patch_row_local = []
        for i in range(num_patches):
            rows = []
            for k in range(16):
                j = i * 16 + k
                rows.append(l_flat[l_off[j]:l_off[j + 1]])
            patch_row_local.append(rows)
    else:
        raise SruFormatError(f"未知 PATCH mode {mode}")
    mat_arr = read_arr(np.uint16, num_patches).astype(np.int32).reshape(num_patches)
    ds_arr = read_arr(np.uint8, num_patches).astype(np.uint8).reshape(num_patches)
    flip_arr = read_arr(np.uint8, num_patches).astype(np.uint8).reshape(num_patches)
    slot_arr = read_arr(np.int16, num_patches).astype(np.int32).reshape(num_patches)
    disp_arr = read_arr(np.int16, num_patches).astype(np.int32).reshape(num_patches)

    stencil_slots = []
    if stencil_mode:
        if CHUNK_STENCIL not in chunks:
            raise SruFormatError("缺少 STENCIL chunk")
        q = chunks[CHUNK_STENCIL]
        if len(q) < 5:
            raise SruFormatError("STENCIL chunk 过短")
        n_tmpl = struct.unpack("<I", q[:4])[0]
        stencil_frac_bits = int(q[4])
        oo = 5
        for _ in range(n_tmpl):
            if oo + 2 > len(q):
                raise SruFormatError("STENCIL 数据不足")
            n_terms = struct.unpack("<H", q[oo:oo + 2])[0]; oo += 2
            nb = n_terms * 2
            if oo + nb > len(q):
                raise SruFormatError("STENCIL 数据不足")
            stencil_weights.append(np.frombuffer(q[oo:oo + nb], dtype=np.int16).astype(np.int64))
            oo += nb
            if mode == 2:
                if oo + n_terms > len(q):
                    raise SruFormatError("STENCIL slot 数据不足")
                stencil_slots.append(np.frombuffer(q[oo:oo + n_terms], dtype=np.uint8).astype(np.int64))
                oo += n_terms
    if mode == 2:
        if not stencil_slots:
            raise SruFormatError("mode=2 缺少 STENCIL slot 序列")
        patch_row_local = []
        for i in range(num_patches):
            rows = [stencil_slots[int(patch_row_template[i, k])] for k in range(16)]
            patch_row_local.append(rows)

    # SKIN
    bone_names = []
    bone_parents = np.zeros(0, dtype=np.int32)
    bone_rest = np.zeros((0, 4, 4), dtype=np.float64)
    bone_ibm = np.zeros((0, 4, 4), dtype=np.float64)
    bone_nodes: List[int] = []
    humanoid: Dict[str, int] = {}
    cp_bone_idx = np.zeros((num_ctrl, 4), dtype=np.int32)
    cp_bone_w = np.zeros((num_ctrl, 4), dtype=np.int32)
    swf = int(skin_weight_frac)
    if CHUNK_SKIN in chunks:
        try:
            skin_obj = json.loads(chunks[CHUNK_SKIN].decode("utf-8"))
        except Exception as e:
            raise SruFormatError(f"SKIN JSON 解析失败: {e}")
        bone_names = list(skin_obj.get("bone_names", []))
        bp = skin_obj.get("bone_parents", [])
        bone_parents = np.asarray(bp, dtype=np.int32).reshape(-1)
        brm = skin_obj.get("bone_rest_matrices", [])
        if brm:
            bone_rest = np.asarray(brm, dtype=np.float64).reshape(-1, 4, 4)
        bibm = skin_obj.get("bone_inverse_bind_matrices", [])
        if bibm:
            bone_ibm = np.asarray(bibm, dtype=np.float64).reshape(-1, 4, 4)
        bone_nodes = [int(x) for x in skin_obj.get("bone_nodes", [])]
        humanoid = {str(k): int(v) for k, v in (skin_obj.get("humanoid", {}) or {}).items()}
        cbi = skin_obj.get("cp_bone_indices", [])
        if cbi:
            cp_bone_idx = np.asarray(cbi, dtype=np.int32).reshape(num_ctrl, 4)
        cbw = skin_obj.get("cp_bone_weights", [])
        if cbw:
            cp_bone_w = np.asarray(cbw, dtype=np.int32).reshape(num_ctrl, 4)
        swf = int(skin_obj.get("skin_weight_frac", swf))

    # EXPR
    expression_names = []
    expression_increments = []
    expr_frac_bits = EXPR_FRAC_BITS_DEFAULT
    if CHUNK_EXPR in chunks:
        try:
            expr_obj = json.loads(chunks[CHUNK_EXPR].decode("utf-8"))
        except Exception as e:
            raise SruFormatError(f"EXPR JSON 解析失败: {e}")
        expression_names = list(expr_obj.get("expression_names", []))
        expression_increments = list(expr_obj.get("increments", []))
        expr_frac_bits = int(expr_obj.get("expr_frac_bits", 12))

    # MATERIAL
    materials = []
    if CHUNK_MATERIAL in chunks:
        try:
            materials = json.loads(chunks[CHUNK_MATERIAL].decode("utf-8"))
        except Exception as e:
            raise SruFormatError(f"MATERIAL JSON 解析失败: {e}")
        if not isinstance(materials, list):
            materials = []

    # SPRING
    spring_data = None
    if CHUNK_SPRING in chunks:
        try:
            spring_data = json.loads(chunks[CHUNK_SPRING].decode("utf-8"))
        except Exception as e:
            raise SruFormatError(f"SPRING JSON 解析失败: {e}")
        if spring_data == {}:
            spring_data = None

    # META
    metadata = {}
    if CHUNK_META in chunks:
        try:
            metadata = json.loads(chunks[CHUNK_META].decode("utf-8"))
        except Exception as e:
            raise SruFormatError(f"META JSON 解析失败: {e}")
        if not isinstance(metadata, dict):
            metadata = {}

    # TRIM（M2.4e）
    trim_N = 0
    trim_range = 0.0
    trim_tau = 0.0
    trim_keep = np.zeros(0, dtype=np.uint8)
    trim_data = np.zeros((0, 0, 0), dtype=np.uint8)
    if CHUNK_TRIM in chunks:
        t = chunks[CHUNK_TRIM]
        if len(t) < 22:
            raise SruFormatError("TRIM chunk 过短")
        N, _reserved, rng, P, nneed = struct.unpack("<BBfII", t[:14])
        tau = struct.unpack("<f", t[14:18])[0]
        trim_N = int(N)
        trim_range = float(rng)
        trim_tau = float(tau)
        if N <= 0 or N > 128:
            raise SruFormatError("TRIM N 非法")
        need_bytes = int(nneed) * N * N
        if len(t) < 18 + P + need_bytes:
            raise SruFormatError("TRIM chunk 数据不足")
        trim_keep = np.frombuffer(t[18:18 + P], dtype=np.uint8).copy()
        raw = np.frombuffer(t[18 + P:18 + P + need_bytes], dtype=np.uint8)
        trim_data = np.zeros((P, N, N), dtype=np.uint8)
        need = trim_keep == 0
        if int(need.sum()) != int(nneed):
            raise SruFormatError("TRIM 片数与标记不一致")
        trim_data[need] = raw.reshape(-1, N, N)

    # BAKE（M2.5；0.5.0 的 ver=4 有两张等级表）
    bake_lv = np.zeros(0, dtype=np.uint8)
    bake_disp_lv = np.zeros(0, dtype=np.uint8)
    bake_step = np.zeros(0, dtype=np.int32)
    bake_disp, bake_color, bake_alpha = [], [], []
    bake_flags = np.zeros(0, dtype=np.uint8)
    bake_color_mode = 0
    if CHUNK_BAKE in chunks:
        b = chunks[CHUNK_BAKE]
        if len(b) < 12:
            raise SruFormatError("BAKE chunk 过短")
        ver, dbits, cfmt, abits = struct.unpack("<BBBB", b[:4])
        Pb = struct.unpack("<I", b[4:8])[0]
        if ver not in (1, 2, 3, 4) or dbits != 8 or cfmt not in (1, 2) or abits != 8:
            raise SruFormatError(f"未知 BAKE 版本/格式 {ver}/{dbits}/{cfmt}/{abits}")
        oo = 8
        n_lv = 2 if ver >= 4 else 1
        need = n_lv * Pb + 4 * Pb + (Pb if ver >= 2 else 0)
        if oo + need > len(b):
            raise SruFormatError("BAKE 头数据不足")
        bake_lv = np.frombuffer(b[oo:oo + Pb], dtype=np.uint8).copy(); oo += Pb
        if ver >= 4:
            bake_disp_lv = np.frombuffer(b[oo:oo + Pb], dtype=np.uint8).copy(); oo += Pb
        else:
            # 0.4.1 及以前只有一张表：颜色 / alpha / 位移共用。
            bake_disp_lv = bake_lv.copy()
        bake_step = np.frombuffer(b[oo:oo + 4 * Pb], dtype="<i4").copy(); oo += 4 * Pb
        if ver >= 2:
            bake_flags = np.frombuffer(b[oo:oo + Pb], dtype=np.uint8).copy(); oo += Pb
        for p in range(Pb):
            Lc = int(1 << int(bake_lv[p]))
            Ld = int(1 << int(bake_disp_lv[p]))
            f = int(bake_flags[p]) if ver >= 2 else 0
            nd = 1 if (f & 1) else Ld * Ld
            nc = 1 if (f & 2) else (((Lc + 3) // 4) ** 2 * 8 if cfmt == 2 else Lc * Lc)
            na = 0 if (f & 4) else Lc * Lc
            nc_bytes = nc if (cfmt == 2 and not (f & 2)) else nc * 2
            if oo + nd + nc_bytes + na > len(b):
                raise SruFormatError("BAKE 数据不足")
            d = np.frombuffer(b[oo:oo + nd], dtype=np.uint8).copy(); oo += nd
            if cfmt == 2 and not (f & 2):
                raw = np.frombuffer(b[oo:oo + nc], dtype=np.uint8).copy(); oo += nc
                c = _bc1_decode(raw, Lc)
            else:
                c = np.frombuffer(b[oo:oo + nc * 2], dtype="<u2").copy(); oo += nc * 2
            a = (np.frombuffer(b[oo:oo + na], dtype=np.uint8).copy()
                 if na else np.full(Lc * Lc, 255, np.uint8)); oo += na
            bake_disp.append((np.full(Ld * Ld, d[0], np.uint8) if (f & 1) else d).reshape(Ld, Ld))
            if ver == 3 or (ver == 4 and cfmt == 2):
                bake_color_mode = 1
            bake_color.append((np.full(Lc * Lc, c[0], np.uint16) if (f & 2) else c).reshape(Lc, Lc))
            bake_alpha.append(a.reshape(Lc, Lc))

    # DISP_EDGE（M2.46，可选）
    disp_edge = None
    if CHUNK_DISP_EDGE in chunks:
        e = chunks[CHUNK_DISP_EDGE]
        if len(e) < 20:
            raise SruFormatError("DISP_EDGE chunk 过短")
        Pd, Ed, Lmax, Vd, _flags = struct.unpack("<IIIII", e[:20])
        need = (Pd * 4 * 4 + Pd * 4 + Pd * 4 + Pd + Pd * 4 * 4   # id/flip/pin/deg/corner
                + Ed * 2 + Ed * 4 + Ed * Lmax + Vd * 4 + Vd)
        if len(e) < 20 + need:
            raise SruFormatError("DISP_EDGE 数据不足")

        def _take(dtype, count, off):
            n = int(count) * np.dtype(dtype).itemsize
            arr = np.frombuffer(e[off:off + n], dtype=dtype).copy()
            return arr, off + n

        oo = 20
        peid, oo = _take("<i4", Pd * 4, oo)
        pflip, oo = _take(np.uint8, Pd * 4, oo)
        ppin, oo = _take(np.uint8, Pd * 4, oo)
        pdeg, oo = _take(np.uint8, Pd, oo)
        pcorner, oo = _take("<i4", Pd * 4, oo)
        elen, oo = _take("<u2", Ed, oo)
        estep, oo = _take("<i4", Ed, oo)
        ecols, oo = _take(np.uint8, Ed * Lmax, oo)
        vstep, oo = _take("<i4", Vd, oo)
        vdisp, oo = _take(np.uint8, Vd, oo)
        disp_edge = {
            "patch_edge_id": peid.reshape(Pd, 4).astype(np.int32),
            "patch_edge_flip": pflip.reshape(Pd, 4).astype(bool),
            "patch_edge_pinned": ppin.reshape(Pd, 4).astype(bool),
            "patch_degenerate": pdeg.reshape(Pd).astype(bool),
            "patch_corner_vid": pcorner.reshape(Pd, 4).astype(np.int32),
            "edge_cols": ecols.reshape(Ed, Lmax),
            "edge_len": elen.astype(np.int32),
            "edge_step_q16": estep.astype(np.int32),
            "vert_disp": vdisp.astype(np.uint8),
            "vert_step_q16": vstep.astype(np.int32),
        }

    asset = SruAsset(
        ctrl_frac_bits=int(ctrl_frac_bits),
        ctrl_coord_bits=int(ctrl_coord_bits),
        skin_weight_frac=int(swf),
        control_points=cp_arr,
        patch_indices=idx_flat,
        patch_basis=basis_arr,
        patch_material=mat_arr,
        patch_double_sided=ds_arr,
        patch_flip=flip_arr,
        patch_texture_slot=slot_arr,
        patch_max_displacement=disp_arr,
        bone_names=bone_names,
        bone_parents=bone_parents,
        bone_rest_matrices=bone_rest,
        bone_inverse_bind_matrices=bone_ibm,
        bone_nodes=bone_nodes,
        humanoid=humanoid,
        cp_bone_indices=cp_bone_idx,
        cp_bone_weights=cp_bone_w,
        expression_names=expression_names,
        expression_increments=expression_increments,
        expr_frac_bits=expr_frac_bits,
        materials=materials,
        spring_data=spring_data,
        metadata=metadata,
        texture_chunk=texture_raw,
        stencil_mode=stencil_mode,
        stencil_slots=stencil_slots,
        patch_neighbors=patch_neighbors,
        patch_row_template=patch_row_template,
        patch_row_local=patch_row_local,
        stencil_weights=stencil_weights,
        stencil_frac_bits=stencil_frac_bits,
        trim_N=trim_N,
        trim_range_mm=trim_range,
        trim_tau_mm=trim_tau,
        trim_all_keep=trim_keep,
        trim_data=trim_data,
        bake_level_log2=bake_lv,
        bake_disp_level_log2=bake_disp_lv,
        bake_disp_step_q16=bake_step,
        bake_disp=bake_disp,
        bake_color=bake_color,
        bake_alpha=bake_alpha,
        bake_flags=bake_flags,
        bake_color_mode=bake_color_mode,
        disp_edge=disp_edge,
    )
    return asset


def scene_to_asset(scene, name: str = "scene") -> SruAsset:
    from sru.core import quantize

    ctrl_q, index, basis = quantize.quantize_scene(scene)
    ctrl_q = np.asarray(ctrl_q, dtype=np.int64)
    index = np.asarray(index, dtype=np.int64)
    N = int(index.shape[0])
    basis_code = 0 if basis == "bspline" else 1
    asset = SruAsset(
        ctrl_frac_bits=int(quantize.CTRL_FRAC_BITS),
        control_points=ctrl_q,
        patch_indices=index.reshape(N, 4, 4).astype(np.int64),
        patch_basis=np.full(N, basis_code, dtype=np.int8),
        patch_material=np.zeros(N, dtype=np.int32),
        patch_double_sided=np.zeros(N, dtype=np.uint8),
        patch_flip=np.zeros(N, dtype=np.uint8),
        patch_texture_slot=np.full(N, -1, dtype=np.int32),
        patch_max_displacement=np.zeros(N, dtype=np.int32),
        metadata={"source": name, "license": "CC BY-NC-SA 4.0", "note": "generated by sru.asset.pack"},
    )
    return asset


def asset_to_scene(asset: SruAsset):
    from sru.scene.scenes import PatchScene

    basis_codes = np.asarray(asset.patch_basis).reshape(-1)
    if basis_codes.size == 0:
        basis_str = "bspline"
    else:
        if np.all(basis_codes == 0):
            basis_str = "bspline"
        elif np.all(basis_codes == 1):
            basis_str = "bezier"
        else:
            raise SruFormatError("asset 中混合了不同基类型，无法转为单一 PatchScene")
    ctrl_float = np.asarray(asset.control_points, dtype=np.float64) / float(1 << int(asset.ctrl_frac_bits))
    index = np.asarray(asset.patch_indices, dtype=np.int64).reshape(-1, 4, 4).copy()
    return PatchScene(ctrl=ctrl_float, index=index, basis=basis_str)
