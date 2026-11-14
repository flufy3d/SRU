"""SRU 资产格式 v0.1.0 读写（M2.2）。"""

from __future__ import annotations

import json
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

MAGIC = b"SRU\x00"
FORMAT_VERSION = 0x00010000

CTRL_FRAC_BITS_DEFAULT = 12
SKIN_WEIGHT_FRAC_DEFAULT = 12

# chunk types
CHUNK_CTRL = 1
CHUNK_PATCH = 2
CHUNK_TEXTURE = 3
CHUNK_SKIN = 4
CHUNK_EXPR = 5
CHUNK_MATERIAL = 6
CHUNK_SPRING = 7
CHUNK_META = 8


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
    cp_bone_indices: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), dtype=np.int32))
    cp_bone_weights: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), dtype=np.int32))
    # expressions
    expression_names: List[str] = field(default_factory=list)
    expression_increments: List[dict] = field(default_factory=list)
    # materials
    materials: List[dict] = field(default_factory=list)
    # spring/host
    spring_data: Optional[dict] = None
    # metadata
    metadata: dict = field(default_factory=dict)
    # textures raw chunk (optional)
    texture_chunk: Optional[bytes] = None

    @property
    def num_control_points(self) -> int:
        return int(self.control_points.shape[0])

    @property
    def num_patches(self) -> int:
        return int(self.patch_indices.shape[0])


def _validate(asset: SruAsset) -> None:
    cp = np.asarray(asset.control_points)
    if cp.ndim != 2 or cp.shape[1] != 3:
        raise SruFormatError("control_points 必须是 (V,3)")
    P = int(np.asarray(asset.patch_indices).shape[0])
    if np.asarray(asset.patch_indices).shape != (P, 4, 4):
        raise SruFormatError("patch_indices 必须是 (P,4,4)")
    for name, arr in (
        ("patch_basis", asset.patch_basis),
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


def write_sru(path, asset: SruAsset) -> None:
    _validate(asset)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cp = np.asarray(asset.control_points, dtype=np.int64)
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", FORMAT_VERSION))
        f.write(struct.pack("<BBB", int(asset.ctrl_frac_bits), int(asset.ctrl_coord_bits), int(asset.skin_weight_frac)))
        f.write(b"\x00")  # reserved
        f.write(struct.pack("<II", int(cp.shape[0]), int(np.asarray(asset.patch_indices).shape[0])))

        # CTRL chunk
        payload = cp.astype(np.int16).reshape(-1).tobytes()
        _write_chunk(f, CHUNK_CTRL, payload)

        # PATCH chunk
        P = int(np.asarray(asset.patch_indices).shape[0])
        idx_arr = np.asarray(asset.patch_indices, dtype=np.int64).reshape(P, 16).astype(np.uint16)
        basis_arr = np.asarray(asset.patch_basis, dtype=np.uint8).reshape(P)
        mat_arr = np.asarray(asset.patch_material, dtype=np.int64).reshape(P).astype(np.uint16)
        ds_arr = np.asarray(asset.patch_double_sided, dtype=np.uint8).reshape(P)
        flip_arr = np.asarray(asset.patch_flip, dtype=np.uint8).reshape(P)
        slot_arr = np.asarray(asset.patch_texture_slot, dtype=np.int64).reshape(P).astype(np.int16)
        disp_arr = np.asarray(asset.patch_max_displacement, dtype=np.int64).reshape(P).astype(np.int16)
        parts = [struct.pack("<I", P)]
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
            "cp_bone_indices": np.asarray(asset.cp_bone_indices, dtype=np.int64).tolist() if np.asarray(asset.cp_bone_indices).size else [],
            "cp_bone_weights": np.asarray(asset.cp_bone_weights, dtype=np.int64).tolist() if np.asarray(asset.cp_bone_weights).size else [],
            "skin_weight_frac": int(asset.skin_weight_frac),
        }
        _write_chunk(f, CHUNK_SKIN, json.dumps(skin_obj, ensure_ascii=False).encode("utf-8"))

        # EXPR chunk (JSON)
        expr_obj = {
            "expression_names": list(asset.expression_names),
            "increments": asset.expression_increments,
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
    if version != FORMAT_VERSION:
        raise SruFormatError(f"格式版本不符: {version:#x} != {FORMAT_VERSION:#x}")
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
    # read count
    if len(p) < 4:
        raise SruFormatError("PATCH chunk 过短")
    P = struct.unpack("<I", p[:4])[0]
    if P != num_patches:
        # trust chunk
        num_patches = P
    o = 4
    def read_arr(dtype, count):
        nonlocal o
        itemsize = np.dtype(dtype).itemsize
        n = count * itemsize
        if o + n > len(p):
            raise SruFormatError("PATCH chunk 数据不足")
        arr = np.frombuffer(p[o:o + n], dtype=dtype).copy()
        o += n
        return arr

    idx_flat = read_arr(np.uint16, num_patches * 16).astype(np.int64).reshape(num_patches, 4, 4)
    basis_arr = read_arr(np.uint8, num_patches).astype(np.int8).reshape(num_patches)
    mat_arr = read_arr(np.uint16, num_patches).astype(np.int32).reshape(num_patches)
    ds_arr = read_arr(np.uint8, num_patches).astype(np.uint8).reshape(num_patches)
    flip_arr = read_arr(np.uint8, num_patches).astype(np.uint8).reshape(num_patches)
    slot_arr = read_arr(np.int16, num_patches).astype(np.int32).reshape(num_patches)
    disp_arr = read_arr(np.int16, num_patches).astype(np.int32).reshape(num_patches)

    # SKIN
    bone_names = []
    bone_parents = np.zeros(0, dtype=np.int32)
    bone_rest = np.zeros((0, 4, 4), dtype=np.float64)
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
    if CHUNK_EXPR in chunks:
        try:
            expr_obj = json.loads(chunks[CHUNK_EXPR].decode("utf-8"))
        except Exception as e:
            raise SruFormatError(f"EXPR JSON 解析失败: {e}")
        expression_names = list(expr_obj.get("expression_names", []))
        expression_increments = list(expr_obj.get("increments", []))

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
        cp_bone_indices=cp_bone_idx,
        cp_bone_weights=cp_bone_w,
        expression_names=expression_names,
        expression_increments=expression_increments,
        materials=materials,
        spring_data=spring_data,
        metadata=metadata,
        texture_chunk=texture_raw,
    )
    return asset


def scene_to_asset(scene, name: str = "scene") -> SruAsset:
    from sru import quantize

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
    from sru.scenes import PatchScene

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
