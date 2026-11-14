"""VRM 1.0 / glTF 2.0 读取与清点（M2.1）。

仅依赖 numpy 与 Pillow。自行解析 glb 容器与 accessor/bufferView。
"""

from __future__ import annotations

import io
import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# glb 容器
# ---------------------------------------------------------------------------

def load_glb(path) -> Tuple[dict, bytes]:
    """读取 glb，返回 (gltf_json, bin_bytes)。"""
    data = Path(path).read_bytes()
    if len(data) < 12:
        raise ValueError("glb 文件过短")
    magic, version, length = struct.unpack("<III", data[:12])
    if magic != 0x46546C67:
        raise ValueError(f"不是 glb：magic={magic:#x}")
    if version != 2:
        raise ValueError(f"仅支持 glTF 2.0，版本={version}")
    if length != len(data):
        raise ValueError(f"glb 长度字段 {length} 与实际 {len(data)} 不符")
    off = 12
    json_bytes = None
    bin_bytes = b""
    while off < len(data):
        if off + 8 > len(data):
            raise ValueError("glb chunk 头越界")
        chunk_len, chunk_type = struct.unpack("<II", data[off:off + 8])
        off += 8
        if off + chunk_len > len(data):
            raise ValueError("glb chunk 数据越界")
        chunk = data[off:off + chunk_len]
        off += chunk_len
        if chunk_type == 0x4E4F534A:  # JSON
            json_bytes = chunk
        elif chunk_type == 0x004E4942:  # BIN
            bin_bytes = chunk
        # 其他 chunk 忽略（前向兼容）
    if json_bytes is None:
        raise ValueError("glb 缺少 JSON chunk")
    text = json_bytes.split(b"\x00")[0].decode("utf-8")
    gltf = json.loads(text)
    return gltf, bin_bytes


# ---------------------------------------------------------------------------
# accessor 解码
# ---------------------------------------------------------------------------

_NUM_COMPONENTS = {
    "SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4,
    "MAT2": 4, "MAT3": 9, "MAT4": 16,
}

_DTYPE_MAP = {
    5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16,
    5125: np.uint32, 5126: np.float32,
}

_BITS = {5120: 8, 5121: 8, 5122: 16, 5123: 16, 5125: 32, 5126: 32}


def _decode_accessor_raw(gltf, bin_data, acc_index) -> np.ndarray:
    """解码单个 accessor（含 sparse）为 numpy 数组，已处理 normalized。"""
    acc = gltf["accessors"][acc_index]
    comp_type = int(acc["componentType"])
    type_str = acc["type"]
    count = int(acc["count"])
    ncomp = _NUM_COMPONENTS[type_str]
    comp_dtype = _DTYPE_MAP[comp_type]
    item_bytes = comp_dtype().itemsize * ncomp

    # 基础数组
    if "bufferView" in acc:
        bv = gltf["bufferViews"][acc["bufferView"]]
        bv_offset = int(bv.get("byteOffset", 0))
        acc_offset = int(acc.get("byteOffset", 0))
        byte_stride = bv.get("byteStride", None)
        # 取 buffer
        buf_idx = bv.get("buffer", 0)
        # 本实现只支持单 buffer（glb）
        base = bv_offset + acc_offset
        if byte_stride is None or int(byte_stride) == item_bytes:
            arr = np.frombuffer(bin_data, dtype=comp_dtype, offset=base,
                                count=count * ncomp).reshape(count, ncomp).copy()
        else:
            stride = int(byte_stride)
            arr = np.zeros((count, ncomp), dtype=comp_dtype)
            for i in range(count):
                o = base + i * stride
                arr[i] = np.frombuffer(bin_data, dtype=comp_dtype, offset=o, count=ncomp)
    else:
        # 无 bufferView：全零（ accessor 无数据）
        arr = np.zeros((count, ncomp), dtype=comp_dtype)

    # sparse
    sparse = acc.get("sparse")
    if sparse is not None:
        # indices
        idx_acc = int(sparse["indices"]["bufferView"]) if "bufferView" in sparse["indices"] else None
        # sparse.indices is an accessor-like object
        idx_accessor_desc = sparse["indices"]
        # build a temporary accessor entry by injecting into gltf? Instead decode via helper using a synthetic
        # We'll decode by creating a minimal gltf copy? Simpler: handle directly.
        # indices accessor has bufferView, byteOffset, componentType, count
        i_acc = dict(idx_accessor_desc)
        # ensure type
        i_acc.setdefault("type", "SCALAR")
        i_acc.setdefault("count", sparse["count"])
        # temporarily append to gltf accessors to reuse? We'll write inline.
        # Decode indices using _decode_accessor_raw-like by pushing to list
        gltf.setdefault("_tmp_accessors", [])
        idx_pos = len(gltf["accessors"])
        gltf["accessors"].append(i_acc)
        idx_arr = _decode_accessor_raw(gltf, bin_data, idx_pos)
        # remove tmp
        gltf["accessors"].pop()
        # values
        v_acc = dict(sparse["values"])
        v_acc.setdefault("type", type_str)
        v_acc.setdefault("count", sparse["count"])
        v_pos = len(gltf["accessors"])
        gltf["accessors"].append(v_acc)
        val_arr = _decode_accessor_raw(gltf, bin_data, v_pos)
        gltf["accessors"].pop()

        # base zeros already in arr; apply
        idx_flat = idx_arr.reshape(-1).astype(np.int64)
        # ensure arr dtype can hold values
        if np.issubdtype(val_arr.dtype, np.floating) and not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        arr[idx_flat] = val_arr.reshape(sparse["count"], ncomp)[:idx_flat.shape[0]]

    # normalized conversion
    normalized = bool(acc.get("normalized", False))
    if normalized and comp_type != 5126:
        bits = _BITS[comp_type]
        if comp_type in (5120, 5122):  # signed
            denom = float((1 << (bits - 1)) - 1)
            arr = arr.astype(np.float64) / denom
        else:
            denom = float((1 << bits) - 1)
            arr = arr.astype(np.float64) / denom
    elif comp_type == 5126:
        arr = arr.astype(np.float64)
    else:
        # keep integer dtype for non-normalized ints
        pass

    if arr.ndim == 1:
        arr = arr.reshape(count, ncomp)
    return arr


def decode_accessor(gltf, bin_data, acc_index) -> np.ndarray:
    return _decode_accessor_raw(gltf, bin_data, acc_index)


# ---------------------------------------------------------------------------
# 数学辅助
# ---------------------------------------------------------------------------

def _quat_to_matrix(q) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n == 0:
        return np.eye(4, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0],
        [0, 0, 0, 1],
    ], dtype=np.float64)
    return R


def _node_local_matrix(node) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4, order="F").copy()
    t = node.get("translation", [0, 0, 0])
    r = node.get("rotation", [0, 0, 0, 1])
    s = node.get("scale", [1, 1, 1])
    T = np.eye(4, dtype=np.float64)
    T[0, 3], T[1, 3], T[2, 3] = float(t[0]), float(t[1]), float(t[2])
    R = _quat_to_matrix(r)
    S = np.eye(4, dtype=np.float64)
    S[0, 0], S[1, 1], S[2, 2] = float(s[0]), float(s[1]), float(s[2])
    return T @ R @ S


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------

@dataclass
class ImageInfo:
    index: int
    name: str
    mime_type: str
    width: int
    height: int
    buffer_view: Optional[int]
    has_alpha: bool
    alpha_nontrivial_ratio: float


@dataclass
class TextureInfo:
    index: int
    source_image: Optional[int]
    sampler: Optional[int]


@dataclass
class MToonParams:
    # 存原始 dict 的副本，便于扩展
    raw: dict = field(default_factory=dict)


@dataclass
class MaterialInfo:
    index: int
    name: str
    alpha_mode: str
    alpha_cutoff: Optional[float]
    double_sided: bool
    base_color_factor: List[float]
    base_color_texture: Optional[int]
    shade_color_factor: List[float]
    shade_texture: Optional[int]
    mtoon: dict = field(default_factory=dict)
    # 其他贴图索引
    textures: dict = field(default_factory=dict)


@dataclass
class MorphTarget:
    name: str
    position: Optional[np.ndarray] = None  # (V,3) float64 增量
    normal: Optional[np.ndarray] = None


@dataclass
class MeshPrimitive:
    positions: np.ndarray
    normals: Optional[np.ndarray]
    uvs: Optional[np.ndarray]
    indices: np.ndarray
    joints: Optional[np.ndarray]
    weights: Optional[np.ndarray]
    material: Optional[int]
    morph_targets: List[MorphTarget] = field(default_factory=list)

    @property
    def vertex_count(self) -> int:
        return int(self.positions.shape[0])

    @property
    def triangle_count(self) -> int:
        if self.indices is None:
            return self.vertex_count // 3
        return int(self.indices.shape[0]) // 3

    @property
    def affected_bone_count(self) -> int:
        if self.joints is None or self.weights is None:
            return 0
        # 唯一的关节索引，权重 > 0
        w = self.weights
        j = self.joints
        mask = w > 0
        idx = j[mask]
        if idx.size == 0:
            return 0
        return int(len(np.unique(idx)))


@dataclass
class MeshInfo:
    index: int
    name: str
    primitives: List[MeshPrimitive] = field(default_factory=list)


@dataclass
class SkinInfo:
    name: str
    joints: List[int]  # node indices
    inverse_bind_matrices: np.ndarray  # (J,4,4)


@dataclass
class NodeInfo:
    index: int
    name: str
    children: List[int] = field(default_factory=list)
    mesh: Optional[int] = None
    skin: Optional[int] = None
    local_matrix: np.ndarray = field(default_factory=lambda: np.eye(4))
    world_matrix: np.ndarray = field(default_factory=lambda: np.eye(4))


@dataclass
class ExpressionBind:
    node: int
    index: int
    weight: float


@dataclass
class ExpressionInfo:
    name: str
    is_binary: bool = False
    morph_target_binds: List[dict] = field(default_factory=list)
    material_color_binds: List[dict] = field(default_factory=list)
    texture_transform_binds: List[dict] = field(default_factory=list)
    override_blink: bool = False
    override_look_at: bool = False
    override_mouth: bool = False
    raw: dict = field(default_factory=dict)


@dataclass
class SpringJointInfo:
    node: int
    stiffness: float
    gravity_power: float
    gravity_dir: List[float]
    drag_force: float
    hit_radius: float


@dataclass
class SpringInfo:
    name: str
    joints: List[SpringJointInfo] = field(default_factory=list)
    collider_groups: List[int] = field(default_factory=list)


@dataclass
class ColliderInfo:
    node: int
    shape_type: str  # sphere / capsule
    offset: List[float]
    radius: float
    tail: Optional[List[float]] = None


@dataclass
class ColliderGroupInfo:
    name: str
    colliders: List[int]  # collider indices


@dataclass
class VRMModel:
    path: str
    gltf: dict
    bin_data: bytes
    asset: dict
    nodes: List[NodeInfo]
    meshes: List[MeshInfo]
    materials: List[MaterialInfo]
    textures: List[TextureInfo]
    images: List[ImageInfo]
    skins: List[SkinInfo]
    humanoid: dict  # bone name -> node index
    expressions_preset: Dict[str, ExpressionInfo]
    expressions_custom: Dict[str, ExpressionInfo]
    look_at: dict
    first_person: dict
    meta: dict
    spring_bone: dict  # raw
    springs: List[SpringInfo]
    colliders: List[ColliderInfo]
    collider_groups: List[ColliderGroupInfo]

    # 便捷
    def node_name(self, idx) -> str:
        if idx is None:
            return ""
        if 0 <= idx < len(self.nodes):
            return self.nodes[idx].name
        return f"node{idx}"

    def mesh_node_index(self, mesh_idx) -> Optional[int]:
        for n in self.nodes:
            if n.mesh == mesh_idx:
                return n.index
        return None


# ---------------------------------------------------------------------------
# 解析主流程
# ---------------------------------------------------------------------------

def load_vrm(path) -> VRMModel:
    gltf, bin_data = load_glb(path)
    # images
    images = _parse_images(gltf, bin_data)
    textures = _parse_textures(gltf)
    materials = _parse_materials(gltf, textures, images)
    nodes = _parse_nodes(gltf)
    _compute_world_matrices(gltf, nodes)
    skins = _parse_skins(gltf, bin_data)
    meshes = _parse_meshes(gltf, bin_data)
    vrm_ext = gltf.get("extensions", {}).get("VRMC_vrm", {})
    humanoid = _parse_humanoid(vrm_ext, nodes)
    expressions_preset, expressions_custom = _parse_expressions(vrm_ext)
    look_at = vrm_ext.get("lookAt", {}) or {}
    first_person = vrm_ext.get("firstPerson", {}) or {}
    meta = vrm_ext.get("meta", {}) or {}
    sb_ext = gltf.get("extensions", {}).get("VRMC_springBone", {})
    springs, colliders, collider_groups = _parse_spring_bone(sb_ext)
    return VRMModel(
        path=str(path),
        gltf=gltf,
        bin_data=bin_data,
        asset=gltf.get("asset", {}),
        nodes=nodes,
        meshes=meshes,
        materials=materials,
        textures=textures,
        images=images,
        skins=skins,
        humanoid=humanoid,
        expressions_preset=expressions_preset,
        expressions_custom=expressions_custom,
        look_at=look_at,
        first_person=first_person,
        meta=meta,
        spring_bone=sb_ext,
        springs=springs,
        colliders=colliders,
        collider_groups=collider_groups,
    )


def _parse_images(gltf, bin_data) -> List[ImageInfo]:
    out = []
    for i, im in enumerate(gltf.get("images", [])):
        mime = im.get("mimeType", "")
        bv_idx = im.get("bufferView")
        w = h = 0
        ratio = 0.0
        has_alpha = False
        if bv_idx is not None:
            bv = gltf["bufferViews"][bv_idx]
            off = int(bv.get("byteOffset", 0))
            ln = int(bv["byteLength"])
            raw = bin_data[off:off + ln]
            try:
                pil = Image.open(io.BytesIO(raw))
                pil.load()
                w, h = pil.size
                if "A" in pil.getbands() or pil.mode in ("RGBA", "LA", "P"):
                    # decode alpha
                    rgba = pil.convert("RGBA")
                    arr = np.asarray(rgba)
                    alpha = arr[:, :, 3].astype(np.int64)
                    total = alpha.size
                    nontrivial = int((alpha < 255).sum())
                    ratio = nontrivial / total if total else 0.0
                    has_alpha = ratio > 1e-4
                else:
                    has_alpha = False
                    ratio = 0.0
            except Exception:
                pass
        out.append(ImageInfo(
            index=i,
            name=im.get("name", f"image_{i}"),
            mime_type=mime,
            width=int(w),
            height=int(h),
            buffer_view=bv_idx,
            has_alpha=bool(has_alpha),
            alpha_nontrivial_ratio=float(ratio),
        ))
    return out


def _parse_textures(gltf) -> List[TextureInfo]:
    out = []
    for i, t in enumerate(gltf.get("textures", [])):
        out.append(TextureInfo(
            index=i,
            source_image=t.get("source"),
            sampler=t.get("sampler"),
        ))
    return out


def _texture_image_index(model_textures, tex_idx, images) -> Optional[int]:
    if tex_idx is None:
        return None
    if tex_idx < 0 or tex_idx >= len(model_textures):
        return None
    return model_textures[tex_idx].source_image


def _parse_materials(gltf, textures, images) -> List[MaterialInfo]:
    out = []
    for i, m in enumerate(gltf.get("materials", [])):
        pbr = m.get("pbrMetallicRoughness", {}) or {}
        bcf = pbr.get("baseColorFactor", [1, 1, 1, 1])
        bct = pbr.get("baseColorTexture", {})
        bct_idx = bct.get("index") if isinstance(bct, dict) else None
        mtoon = (m.get("extensions", {}) or {}).get("VRMC_materials_mtoon", {}) or {}
        # shade color
        scf = mtoon.get("shadeColorFactor", [0.5, 0.5, 0.5])
        sct = mtoon.get("shadeMultiplyTexture", {})
        sct_idx = sct.get("index") if isinstance(sct, dict) else None
        # texture indices map
        texmap = {}
        # collect all *Texture fields
        for key, val in m.items():
            if isinstance(val, dict) and "index" in val and key.lower().endswith("texture"):
                texmap[key] = val.get("index")
        for key, val in mtoon.items():
            if isinstance(val, dict) and "index" in val:
                texmap["mtoon." + key] = val.get("index")
        # base/shade already
        out.append(MaterialInfo(
            index=i,
            name=m.get("name", f"material_{i}"),
            alpha_mode=m.get("alphaMode", "OPAQUE"),
            alpha_cutoff=m.get("alphaCutoff"),
            double_sided=bool(m.get("doubleSided", False)),
            base_color_factor=[float(x) for x in bcf],
            base_color_texture=bct_idx,
            shade_color_factor=[float(x) for x in scf],
            shade_texture=sct_idx,
            mtoon=mtoon,
            textures=texmap,
        ))
    return out


def _parse_nodes(gltf) -> List[NodeInfo]:
    out = []
    for i, n in enumerate(gltf.get("nodes", [])):
        ni = NodeInfo(
            index=i,
            name=n.get("name", f"node_{i}"),
            children=list(n.get("children", [])),
            mesh=n.get("mesh"),
            skin=n.get("skin"),
            local_matrix=_node_local_matrix(n),
        )
        out.append(ni)
    return out


def _compute_world_matrices(gltf, nodes) -> None:
    # build children map already in nodes; roots from scenes
    scenes = gltf.get("scenes", [])
    scene_idx = gltf.get("scene", 0)
    roots = []
    if scenes and 0 <= scene_idx < len(scenes):
        roots = scenes[scene_idx].get("nodes", [])
    # DFS
    visited = set()

    def dfs(idx, parent_world):
        if idx in visited:
            return
        visited.add(idx)
        if 0 <= idx < len(nodes):
            node = nodes[idx]
            node.world_matrix = parent_world @ node.local_matrix
            for c in node.children:
                dfs(c, node.world_matrix)

    for r in roots:
        dfs(r, np.eye(4, dtype=np.float64))
    # any unvisited
    for i in range(len(nodes)):
        if i not in visited:
            dfs(i, np.eye(4, dtype=np.float64))


def _parse_skins(gltf, bin_data) -> List[SkinInfo]:
    out = []
    for sk in gltf.get("skins", []):
        joints = list(sk.get("joints", []))
        ibm_acc = sk.get("inverseBindMatrices")
        if ibm_acc is not None:
            arr = decode_accessor(gltf, bin_data, ibm_acc)  # (J,16)，glTF MAT4 列主序
            if arr.ndim == 2:
                # accessor 里的 16 个数按列主序存放；转成行主序矩阵
                arr = arr.reshape(len(joints), 4, 4).transpose(0, 2, 1)
        else:
            arr = np.tile(np.eye(4)[None, ...], (len(joints), 1, 1))
        out.append(SkinInfo(
            name=sk.get("name", "skin"),
            joints=joints,
            inverse_bind_matrices=np.asarray(arr, dtype=np.float64).reshape(len(joints), 4, 4),
        ))
    return out


def _parse_meshes(gltf, bin_data) -> List[MeshInfo]:
    out = []
    for mi, mm in enumerate(gltf.get("meshes", [])):
        mesh = MeshInfo(index=mi, name=mm.get("name", f"mesh_{mi}"))
        target_names = []
        extras = mm.get("extras", {}) or {}
        tn = extras.get("targetNames")
        if isinstance(tn, list):
            target_names = tn
        for prim in mm.get("primitives", []):
            positions = None
            normals = None
            uvs = None
            indices = None
            joints = None
            weights = None
            attrs = prim.get("attributes", {}) or {}
            if "POSITION" in attrs:
                positions = decode_accessor(gltf, bin_data, attrs["POSITION"]).astype(np.float64)
                if positions.ndim == 1:
                    positions = positions.reshape(-1, 3)
            if "NORMAL" in attrs:
                normals = decode_accessor(gltf, bin_data, attrs["NORMAL"]).astype(np.float64).reshape(-1, 3)
            if "TEXCOORD_0" in attrs:
                uvs = decode_accessor(gltf, bin_data, attrs["TEXCOORD_0"]).astype(np.float64).reshape(-1, 2)
            if "JOINTS_0" in attrs:
                joints = decode_accessor(gltf, bin_data, attrs["JOINTS_0"])
                if joints.ndim == 1:
                    # scalar? unlikely
                    joints = joints.reshape(-1, 1)
                joints = joints.astype(np.int64).reshape(-1, 4) if joints.shape[-1] != 4 else joints.astype(np.int64)
                # if shape (V,4) ok
                if joints.ndim == 2 and joints.shape[1] != 4:
                    # pad/truncate? assume 4
                    pass
            if "WEIGHTS_0" in attrs:
                weights = decode_accessor(gltf, bin_data, attrs["WEIGHTS_0"]).astype(np.float64)
                if weights.ndim == 1:
                    weights = weights.reshape(-1, 1)
                # ensure (V,4)
                if weights.shape[1] != 4:
                    # pad
                    pad = np.zeros((weights.shape[0], 4 - weights.shape[1]), dtype=np.float64)
                    weights = np.concatenate([weights, pad], axis=1)
            if "indices" in prim:
                indices = decode_accessor(gltf, bin_data, prim["indices"])
                indices = indices.reshape(-1).astype(np.int64)
            else:
                if positions is not None:
                    indices = np.arange(positions.shape[0], dtype=np.int64)

            # morph targets
            morphs = []
            tnames = target_names
            targets = prim.get("targets", []) or []
            for ti, tgt in enumerate(targets):
                name = tnames[ti] if ti < len(tnames) else f"target_{ti}"
                pos_delta = None
                nrm_delta = None
                if "POSITION" in tgt:
                    pos_delta = decode_accessor(gltf, bin_data, tgt["POSITION"]).astype(np.float64)
                    if pos_delta.ndim == 1:
                        pos_delta = pos_delta.reshape(-1, 3)
                if "NORMAL" in tgt:
                    nrm_delta = decode_accessor(gltf, bin_data, tgt["NORMAL"]).astype(np.float64).reshape(-1, 3)
                morphs.append(MorphTarget(name=name, position=pos_delta, normal=nrm_delta))

            prim_obj = MeshPrimitive(
                positions=positions if positions is not None else np.zeros((0, 3)),
                normals=normals,
                uvs=uvs,
                indices=indices if indices is not None else np.zeros(0, dtype=np.int64),
                joints=joints,
                weights=weights,
                material=prim.get("material"),
                morph_targets=morphs,
            )
            mesh.primitives.append(prim_obj)
        out.append(mesh)
    return out


def _parse_humanoid(vrm_ext, nodes) -> dict:
    hb = (vrm_ext.get("humanoid", {}) or {}).get("humanBones", {}) or {}
    out = {}
    for bone_name, info in hb.items():
        if isinstance(info, dict):
            out[bone_name] = info.get("node")
    return out


def _parse_expressions(vrm_ext) -> Tuple[Dict[str, ExpressionInfo], Dict[str, ExpressionInfo]]:
    exp = (vrm_ext.get("expressions", {}) or {})
    preset_raw = exp.get("preset", {}) or {}
    custom_raw = exp.get("custom", {}) or {}

    def conv(d) -> ExpressionInfo:
        e = ExpressionInfo(name=d.get("name", "") if isinstance(d, dict) else "")
        if not isinstance(d, dict):
            return e
        # name may be in key not value; caller sets name separately
        e.is_binary = bool(d.get("isBinary", False))
        e.morph_target_binds = list(d.get("morphTargetBinds", []) or [])
        e.material_color_binds = list(d.get("materialColorBinds", []) or [])
        e.texture_transform_binds = list(d.get("textureTransformBinds", []) or [])
        e.override_blink = bool(d.get("overrideBlink", False))
        e.override_look_at = bool(d.get("overrideLookAt", False))
        e.override_mouth = bool(d.get("overrideMouth", False))
        e.raw = d
        return e

    preset = {}
    for k, v in preset_raw.items():
        e = conv(v if isinstance(v, dict) else {})
        e.name = k
        # if v has name field override
        if isinstance(v, dict) and v.get("name"):
            e.name = v["name"]
        preset[k] = e
    custom = {}
    for k, v in custom_raw.items():
        e = conv(v if isinstance(v, dict) else {})
        e.name = k
        if isinstance(v, dict) and v.get("name"):
            e.name = v["name"]
        custom[k] = e
    return preset, custom


def _parse_spring_bone(sb_ext) -> Tuple[List[SpringInfo], List[ColliderInfo], List[ColliderGroupInfo]]:
    springs_out = []
    for sp in sb_ext.get("springs", []) or []:
        joints = []
        for j in sp.get("joints", []) or []:
            joints.append(SpringJointInfo(
                node=int(j.get("node")),
                stiffness=float(j.get("stiffness", 0)),
                gravity_power=float(j.get("gravityPower", 0)),
                gravity_dir=list(j.get("gravityDir", [0, -1, 0])),
                drag_force=float(j.get("dragForce", 0)),
                hit_radius=float(j.get("hitRadius", 0)),
            ))
        springs_out.append(SpringInfo(
            name=sp.get("name", "spring"),
            joints=joints,
            collider_groups=list(sp.get("colliderGroups", []) or []),
        ))
    colliders_out = []
    for c in sb_ext.get("colliders", []) or []:
        shape = c.get("shape", {}) or {}
        if "sphere" in shape:
            s = shape["sphere"]
            colliders_out.append(ColliderInfo(
                node=int(c.get("node")),
                shape_type="sphere",
                offset=list(s.get("offset", [0, 0, 0])),
                radius=float(s.get("radius", 0)),
                tail=None,
            ))
        elif "capsule" in shape:
            cap = shape["capsule"]
            colliders_out.append(ColliderInfo(
                node=int(c.get("node")),
                shape_type="capsule",
                offset=list(cap.get("offset", [0, 0, 0])),
                radius=float(cap.get("radius", 0)),
                tail=list(cap.get("tail", [0, 0, 0])),
            ))
        else:
            colliders_out.append(ColliderInfo(
                node=int(c.get("node")),
                shape_type="unknown",
                offset=[0, 0, 0],
                radius=0.0,
            ))
    groups_out = []
    for g in sb_ext.get("colliderGroups", []) or []:
        groups_out.append(ColliderGroupInfo(
            name=g.get("name", "group"),
            colliders=list(g.get("colliders", []) or []),
        ))
    return springs_out, colliders_out, groups_out
