"""Pure-PyTorch mesh rasterizer for the NRU base geometry buffers.

The rasterizer is the single implementation used by A1 training (on-the-fly
control maps), base-adapter fitting (differentiable silhouette / projected
landmarks) and the runtime benchmark.  It is deliberately self-contained: no
nvdiffrast, no pytorch3d, no CUDA extensions.

Frozen interface (M1-D, contract ``base-family-v1`` §4)::

    raster = Rasterizer(resolution=512)
    out = raster(
        vertices_camera,   # (N,3) camera space, +X right, +Y up, +Z forward
        faces,             # (F,3) int
        uvs,               # (N,2) or (F,3,2)
        part_ids,          # (F,) uint8/int
        vertex_normals=None,  # (N,3) or (F,3,3), camera space
    )
    out["depth"]       # (1,H,W) float32, metres, 0 = background
    out["normal"]      # (3,H,W) float32, view space, +Z toward viewer
    out["uv"]          # (2,H,W) float32, 0 = background
    out["part"]        # (1,H,W) uint8
    out["alpha"]       # (1,H,W) float32 antialiased coverage
    out["visibility"]  # (1,H,W) uint8

Conventions
-----------
* Camera space is right-handed: ``+X`` right, ``+Y`` up, ``+Z`` forward.  A
  point projects to ``u = fx*x/z + cx``, ``v = cy - fy*y/z`` (origin top-left,
  pixel centres at ``i+0.5, j+0.5``).
* Normals are view-space with ``+Z`` toward the viewer, i.e. a visible
  front-facing surface has ``normal.z > 0``.
* ``depth`` is the front-most camera-space forward ``z`` in metres; background
  is 0.  ``part`` is constant per face (not interpolated) and 0 on background.
* ``alpha`` is antialiased coverage.  By default it is a 2x2 supersampled box
  average (``aa=2``); ``aa=1`` gives a hard 0/1 mask.
* ``visibility`` is the hard mask ``alpha >= 0.5``.

Depth/attribute sampling
------------------------
Triangles are expanded into their screen-space bounding boxes (chunked), tested
with edge functions at pixel centres, and z-buffered with a packed
``(depth, triangle)`` integer key.  The winning triangle is decoded per pixel
and all attributes are re-interpolated with perspective-correct barycentrics,
so gradients (where used) flow to the winning triangle's vertices only.

Options
-------
``aa``           supersampling factor (1 = hard, 2 = 4 samples, 3 = 9 samples)
``near``/``far`` clip planes in camera-space z (metres)
``flip_backface_normals``  make every visible triangle's normal face the viewer
``cull_backfaces``         drop triangles whose mean shading normal points away
``clip_near``    Sutherland-Hodgman near clip (disable only for verified meshes)
``filter_samples``  compact covered samples before the attribute math
``validate``     shape/NaN/part-range checks (adds a few device syncs)
``tri_chunk``    triangle chunk size for :meth:`Rasterizer.soft_silhouette`

Batching is supported by looping over the leading dimension: pass
``vertices_camera`` as ``(B,N,3)`` (and optionally ``uvs`` as ``(B,N,2)`` or
``(B,F,3,2)``, ``part_ids`` as ``(B,F)``, ``vertex_normals`` as ``(B,...)``);
every returned tensor then has a leading batch axis.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

__all__ = [
    "Rasterizer",
    "CameraIntrinsics",
    "compute_vertex_normals",
    "face_normals",
    "world_to_camera",
    "camera_to_world",
]

_SENTINEL = torch.iinfo(torch.int64).max // 4
_DEPTH_SCALE = 1_000_000  # 1 um key quantisation; output depth is re-interpolated


# ---------------------------------------------------------------------------
# Camera helpers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole intrinsics in pixels + clip planes, spec ``base-family-v1`` §3.2."""

    fx: float
    fy: float
    cx: float
    cy: float
    near: float = 0.05
    far: float = 100.0

    @classmethod
    def from_lens(
        cls,
        resolution: int | Sequence[int],
        lens_mm: float = 50.0,
        sensor_width_mm: float = 14.0,
        shift_x: float = 0.0,
        shift_y: float = 0.0,
        near: float = 0.05,
        far: float = 100.0,
    ) -> "CameraIntrinsics":
        height, width = _as_hw(resolution)
        f = float(lens_mm) / float(sensor_width_mm) * width
        return cls(
            fx=f,
            fy=f,
            cx=width * (0.5 + float(shift_x)),
            cy=height * (0.5 - float(shift_y)),
            near=float(near),
            far=float(far),
        )

    @classmethod
    def from_mapping(cls, camera: Mapping[str, Any], resolution: int | None = None) -> "CameraIntrinsics":
        """Build from a camera.json-style mapping (``fx/fy/cx/cy``)."""
        if "fx" in camera and "fy" in camera:
            fx, fy = float(camera["fx"]), float(camera["fy"])
            cx, cy = float(camera["cx"]), float(camera["cy"])
            near = float(camera.get("near", camera.get("clip_start", 0.05)))
            far = float(camera.get("far", camera.get("clip_end", 100.0)))
            return cls(fx=fx, fy=fy, cx=cx, cy=cy, near=near, far=far)
        if "lens_mm" in camera and "sensor_width_mm" in camera:
            res = resolution if resolution is not None else camera.get("resolution", 512)
            return cls.from_lens(
                res,
                lens_mm=float(camera["lens_mm"]),
                sensor_width_mm=float(camera["sensor_width_mm"]),
                shift_x=float(camera.get("shift_x", 0.0)),
                shift_y=float(camera.get("shift_y", 0.0)),
                near=float(camera.get("near", camera.get("clip_start", 0.05))),
                far=float(camera.get("far", camera.get("clip_end", 100.0))),
            )
        raise ValueError("camera mapping needs fx/fy/cx/cy or lens_mm/sensor_width_mm")

    def scaled(self, factor: float) -> "CameraIntrinsics":
        return CameraIntrinsics(
            fx=self.fx * factor, fy=self.fy * factor,
            cx=self.cx * factor, cy=self.cy * factor,
            near=self.near, far=self.far,
        )

    def to_dict(self) -> dict[str, float]:
        return {"fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy,
                "near": self.near, "far": self.far}


def _as_hw(resolution: int | Sequence[int]) -> tuple[int, int]:
    if isinstance(resolution, (int,)) or hasattr(resolution, "__index__"):
        value = int(resolution)
        return value, value
    values = tuple(int(v) for v in resolution)
    if len(values) != 2:
        raise ValueError(f"resolution must be int or (H,W), got {resolution!r}")
    return values[0], values[1]


def world_to_camera(vertices_world: torch.Tensor, rotation_wc: torch.Tensor,
                    camera_center: torch.Tensor) -> torch.Tensor:
    """``p_cam = R_wc (p_world - C)`` for ``(..., N, 3)`` tensors."""
    c = camera_center.to(device=vertices_world.device, dtype=vertices_world.dtype)
    r = rotation_wc.to(device=vertices_world.device, dtype=vertices_world.dtype)
    return torch.einsum("ij,...nj->...ni", r, vertices_world - c)


def camera_to_world(vertices_camera: torch.Tensor, rotation_wc: torch.Tensor,
                    camera_center: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`world_to_camera`."""
    r = rotation_wc.to(device=vertices_camera.device, dtype=vertices_camera.dtype)
    c = camera_center.to(device=vertices_camera.device, dtype=vertices_camera.dtype)
    return torch.einsum("ji,...nj->...ni", r, vertices_camera) + c


# ---------------------------------------------------------------------------
# Normals
# ---------------------------------------------------------------------------
def face_normals(vertices: torch.Tensor, faces: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """Geometric normals ``(F,3)`` (right-handed, CCW)."""
    tri = vertices[faces]
    n = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1)
    if normalize:
        n = n / torch.clamp(n.norm(dim=-1, keepdim=True), min=1e-20)
    return n


def compute_vertex_normals(vertices: torch.Tensor, faces: torch.Tensor,
                           eps: float = 1e-20) -> torch.Tensor:
    """Smooth vertex normals, angle-weighted (matches Blender's shading normals).

    Corners with a degenerate angle contribute nothing; isolated vertices stay
    zero.  The result is unit length where a vertex has at least one valid
    adjacent triangle.
    """
    tri = vertices[faces]
    e0 = tri[:, 1] - tri[:, 0]
    e1 = tri[:, 2] - tri[:, 0]
    e2 = tri[:, 2] - tri[:, 1]
    fn = torch.cross(e0, e1, dim=-1)
    fn = fn / torch.clamp(fn.norm(dim=-1, keepdim=True), min=eps)

    def _angle(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        cos = (a * b).sum(-1) / torch.clamp(a.norm(dim=-1) * b.norm(dim=-1), min=eps)
        return torch.acos(cos.clamp(-1.0, 1.0))

    w0 = _angle(e0, e1)          # at vertex 0
    w1 = _angle(-e0, e2)         # at vertex 1
    w2 = _angle(-e1, -e2)        # at vertex 2
    acc = torch.zeros_like(vertices)
    for corner, weight in ((0, w0), (1, w1), (2, w2)):
        acc.index_add_(0, faces[:, corner], fn * weight[:, None])
    return acc / torch.clamp(acc.norm(dim=-1, keepdim=True), min=eps)


# ---------------------------------------------------------------------------
# Axis-aligned helpers
# ---------------------------------------------------------------------------
def _as_int_faces(faces: Any, device: torch.device) -> torch.Tensor:
    if isinstance(faces, torch.Tensor):
        return faces.to(device=device, dtype=torch.long)
    return torch.as_tensor(faces, device=device, dtype=torch.long)


def _per_corner_uv(uvs: Any, faces: torch.Tensor, num_vertices: int,
                   device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    uv = uvs if isinstance(uvs, torch.Tensor) else torch.as_tensor(uvs, device=device, dtype=dtype)
    uv = uv.to(device=device, dtype=dtype)
    if uv.dim() == 2:
        if uv.shape[0] != num_vertices:
            raise ValueError(f"uvs has {uv.shape[0]} rows, expected {num_vertices} vertices")
        return uv[faces]
    if uv.dim() == 3:
        if uv.shape[0] != faces.shape[0] or uv.shape[1] != 3 or uv.shape[2] != 2:
            raise ValueError(f"per-face uvs must be (F,3,2), got {tuple(uv.shape)}")
        return uv
    raise ValueError(f"uvs must be (N,2) or (F,3,2), got {tuple(uv.shape)}")


def _per_corner_normals(normals: Any, faces: torch.Tensor, num_vertices: int,
                        vertices: torch.Tensor, device: torch.device,
                        dtype: torch.dtype) -> torch.Tensor:
    if normals is None:
        # Geometry normals live in the position frame (+Z forward); the output
        # normal frame is view space with +Z toward the viewer (contract §4).
        n = compute_vertex_normals(vertices, faces)[faces]
        n = n * torch.tensor([1.0, 1.0, -1.0], device=device, dtype=dtype)
        return n
    n = normals if isinstance(normals, torch.Tensor) else torch.as_tensor(normals, device=device, dtype=dtype)
    n = n.to(device=device, dtype=dtype)
    if n.dim() == 2:
        if n.shape[0] != num_vertices:
            raise ValueError(f"vertex_normals has {n.shape[0]} rows, expected {num_vertices}")
        return n[faces]
    if n.dim() == 3:
        if n.shape[0] != faces.shape[0] or n.shape[1] != 3 or n.shape[2] != 3:
            raise ValueError(f"per-face normals must be (F,3,3), got {tuple(n.shape)}")
        return n
    raise ValueError(f"vertex_normals must be (N,3) or (F,3,3), got {tuple(n.shape)}")


def _clip_near(p: torch.Tensor, n: torch.Tensor, uv: torch.Tensor, part: torch.Tensor,
               near: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sutherland-Hodgman against ``z >= near``; returns new per-corner tensors."""
    z = p[..., 2]
    crossing = (z < near).any(dim=1) & (z >= near).any(dim=1)
    if not bool(crossing.any()):
        keep = (z >= near).all(dim=1)
        return p[keep], n[keep], uv[keep], part[keep]

    keep = (z >= near).all(dim=1)
    pieces: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = [
        (p[keep], n[keep], uv[keep], part[keep])
    ]
    for idx in torch.nonzero(crossing, as_tuple=False).flatten().tolist():
        poly = [(p[idx, j], n[idx, j], uv[idx, j]) for j in range(3)]
        out: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for j in range(3):
            a = poly[j]
            b = poly[(j + 1) % 3]
            za, zb = float(a[0][2]), float(b[0][2])
            ina, inb = za >= near, zb >= near
            if ina:
                out.append(a)
            if ina != inb:
                t = (near - za) / (zb - za)
                out.append(tuple(a[k] + t * (b[k] - a[k]) for k in range(3)))  # type: ignore[arg-type]
        if len(out) < 3:
            continue
        for j in range(1, len(out) - 1):
            tri_p = torch.stack([out[0][0], out[j][0], out[j + 1][0]])
            tri_n = torch.stack([out[0][1], out[j][1], out[j + 1][1]])
            tri_uv = torch.stack([out[0][2], out[j][2], out[j + 1][2]])
            pieces.append((tri_p[None], tri_n[None], tri_uv[None], part[idx][None]))
    if len(pieces) == 1:
        return pieces[0]
    return tuple(torch.cat([piece[k] for piece in pieces], dim=0) for k in range(4))  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Rasterizer
# ---------------------------------------------------------------------------
class Rasterizer:
    """Z-buffered, perspective-correct mesh rasterizer (pure PyTorch)."""

    def __init__(
        self,
        resolution: int | Sequence[int] = 512,
        *,
        fx: float | None = None,
        fy: float | None = None,
        cx: float | None = None,
        cy: float | None = None,
        lens_mm: float = 50.0,
        sensor_width_mm: float = 14.0,
        shift_x: float = 0.0,
        shift_y: float = 0.0,
        near: float = 0.05,
        far: float = 100.0,
        aa: int = 2,
        flip_backface_normals: bool = True,
        cull_backfaces: bool = False,
        clip_near: bool = True,
        filter_samples: bool = False,
        validate: bool = True,
        tri_chunk: int = 65536,
        max_part_id: int = 255,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        self.height, self.width = _as_hw(resolution)
        self.resolution = self.width if self.height == self.width else (self.height, self.width)
        cam = CameraIntrinsics.from_lens(
            (self.height, self.width), lens_mm, sensor_width_mm, shift_x, shift_y, near, far
        )
        self.camera = CameraIntrinsics(
            fx=float(fx if fx is not None else cam.fx),
            fy=float(fy if fy is not None else cam.fy),
            cx=float(cx if cx is not None else cam.cx),
            cy=float(cy if cy is not None else cam.cy),
            near=float(near),
            far=float(far),
        )
        self.aa = int(aa)
        if self.aa < 1:
            raise ValueError("aa must be >= 1")
        self.flip_backface_normals = bool(flip_backface_normals)
        self.cull_backfaces = bool(cull_backfaces)
        self.clip_near = bool(clip_near)
        self.filter_samples = bool(filter_samples)
        self.validate = bool(validate)
        self.tri_chunk = int(tri_chunk)
        self.max_part_id = int(max_part_id)
        self.device = torch.device(device) if device is not None else None
        self.dtype = dtype or torch.float32

    # -- introspection ---------------------------------------------------
    def __repr__(self) -> str:
        c = self.camera
        return (f"Rasterizer({self.height}x{self.width}, fx={c.fx:.2f}, fy={c.fy:.2f}, "
                f"cx={c.cx:.2f}, cy={c.cy:.2f}, near={c.near}, far={c.far}, aa={self.aa})")

    def describe(self) -> dict[str, Any]:
        return {
            "resolution": [self.height, self.width],
            "camera": self.camera.to_dict(),
            "aa": self.aa,
            "flip_backface_normals": self.flip_backface_normals,
            "cull_backfaces": self.cull_backfaces,
            "clip_near": self.clip_near,
            "tri_chunk": self.tri_chunk,
            "implementation": "pure_torch_zbuffer",
        }

    @classmethod
    def from_camera_json(cls, path: str | Path, resolution: int | Sequence[int] | None = None,
                         **kwargs: Any) -> "Rasterizer":
        """Load intrinsics from camera.json, rescaling if a LOD is requested."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "camera" in data and isinstance(data["camera"], Mapping):
            data = data["camera"]
        native = data.get("resolution")
        if isinstance(native, Sequence) and len(native) == 2:
            nat_h, nat_w = int(native[0]), int(native[1])
        elif native is not None:
            nat_h = nat_w = int(native)
        else:
            nat_h = nat_w = None
        cam = CameraIntrinsics.from_mapping(data, resolution)
        if resolution is not None:
            height, width = _as_hw(resolution)
            if nat_h is not None and (height, width) != (nat_h, nat_w):
                sx, sy = width / max(nat_w, 1), height / max(nat_h, 1)
                cam = CameraIntrinsics(cam.fx * sx, cam.fy * sy, cam.cx * sx, cam.cy * sy,
                                       cam.near, cam.far)
        elif nat_h is not None:
            height, width = nat_h, nat_w
        else:
            height, width = _as_hw((int(round(cam.cy * 2)), int(round(cam.cx * 2))))
        return cls((height, width), fx=cam.fx, fy=cam.fy, cx=cam.cx, cy=cam.cy,
                   near=cam.near, far=cam.far, **kwargs)

    # -- public API ------------------------------------------------------
    def forward(
        self,
        vertices_camera: Any,
        faces: Any,
        uvs: Any,
        part_ids: Any,
        vertex_normals: Any = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Rasterize one mesh, or a batch when ``vertices_camera`` is ``(B,N,3)``."""
        vertices = vertices_camera if isinstance(vertices_camera, torch.Tensor) else torch.as_tensor(vertices_camera)
        if vertices.dim() == 3:
            return self._forward_batch(vertices, faces, uvs, part_ids, vertex_normals, **kwargs)
        if vertices.dim() != 2 or vertices.shape[1] != 3:
            raise ValueError(f"vertices_camera must be (N,3), got {tuple(vertices.shape)}")
        return self._forward_single(vertices, faces, uvs, part_ids, vertex_normals, **kwargs)

    __call__ = forward

    def _forward_batch(self, vertices: torch.Tensor, faces: Any, uvs: Any, part_ids: Any,
                       vertex_normals: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        batch, num_vertices = vertices.shape[0], vertices.shape[1]
        n_faces = int(faces.shape[-2]) if isinstance(faces, torch.Tensor) else len(faces)
        faces_b = faces if isinstance(faces, torch.Tensor) and faces.dim() == 3 else None
        # A (B,H,W)-shaped attribute is ambiguous with a per-face (F,3,C)
        # tensor; resolve (B,N,2) by the vertex count, (B,F,3,2) by rank.
        uvs_b = None
        if isinstance(uvs, torch.Tensor):
            if uvs.dim() == 4:
                uvs_b = uvs
            elif uvs.dim() == 3 and uvs.shape[0] == batch and uvs.shape[1] == num_vertices:
                uvs_b = uvs
        part_b = part_ids if isinstance(part_ids, torch.Tensor) and part_ids.dim() == 2 else None
        nrm_b = None
        if isinstance(vertex_normals, torch.Tensor):
            if vertex_normals.dim() == 4:
                nrm_b = vertex_normals
            elif vertex_normals.dim() == 3 and vertex_normals.shape[0] == batch \
                    and vertex_normals.shape[1] == num_vertices:
                nrm_b = vertex_normals
        outs = []
        for i in range(batch):
            outs.append(self._forward_single(
                vertices[i],
                faces_b[i] if faces_b is not None else faces,
                uvs_b[i] if uvs_b is not None else uvs,
                part_b[i] if part_b is not None else part_ids,
                nrm_b[i] if nrm_b is not None else vertex_normals,
                **kwargs,
            ))
        return {key: torch.stack([out[key] for out in outs], dim=0) for key in outs[0]}

    def _forward_single(self, vertices: torch.Tensor, faces: Any, uvs: Any, part_ids: Any,
                        vertex_normals: Any, *, aa: int | None = None,
                        near: float | None = None, far: float | None = None,
                        flip_backface_normals: bool | None = None,
                        cull_backfaces: bool | None = None,
                        clip_near: bool | None = None) -> dict[str, torch.Tensor]:
        device = vertices.device
        dtype = self.dtype if vertices.dtype != torch.float64 else torch.float64
        vertices = vertices.to(dtype=dtype)
        faces_t = _as_int_faces(faces, device)
        num_vertices = vertices.shape[0]
        aa = int(self.aa if aa is None else aa)
        near = float(self.camera.near if near is None else near)
        far = float(self.camera.far if far is None else far)
        flip = self.flip_backface_normals if flip_backface_normals is None else bool(flip_backface_normals)
        cull = self.cull_backfaces if cull_backfaces is None else bool(cull_backfaces)
        do_clip = self.clip_near if clip_near is None else bool(clip_near)
        height, width = self.height, self.width
        out_h, out_w = height * aa, width * aa

        if self.validate:
            if faces_t.dim() != 2 or faces_t.shape[1] != 3:
                raise ValueError(f"faces must be (F,3), got {tuple(faces_t.shape)}")
            if faces_t.numel() and (faces_t.min() < 0 or faces_t.max() >= num_vertices):
                raise ValueError("faces index out of range")
            if not torch.isfinite(vertices).all():
                raise ValueError("vertices_camera contains NaN/Inf")
            part_t = part_ids if isinstance(part_ids, torch.Tensor) else torch.as_tensor(part_ids, device=device)
            if part_t.numel() and (part_t.min() < 0 or part_t.max() > self.max_part_id):
                raise ValueError(f"part_ids must be in 0..{self.max_part_id}")
        else:
            part_t = part_ids if isinstance(part_ids, torch.Tensor) else torch.as_tensor(part_ids, device=device)
        part_t = part_t.to(device=device, dtype=torch.long).reshape(-1)
        n_faces = faces_t.shape[0]
        if part_t.numel() != n_faces:
            raise ValueError(f"part_ids has {part_t.numel()} values, expected {n_faces} faces")

        empty = self._empty_outputs(device, dtype)
        if num_vertices == 0 or n_faces == 0:
            return empty

        uv_corner = _per_corner_uv(uvs, faces_t, num_vertices, device, dtype)
        n_corner = _per_corner_normals(vertex_normals, faces_t, num_vertices, vertices, device, dtype)

        p = vertices[faces_t]                       # (F,3,3)
        n = n_corner                               # (F,3,3)
        if cull:
            # Culling uses the supplied/computed shading normals (outward
            # convention): a front-facing triangle has mean n.z > 0.  Disabled
            # by default because cards and mirrored meshes are two-sided.
            front = n.mean(dim=1)[:, 2] > 0
            p, n, uv_corner, part_t = p[front], n[front], uv_corner[front], part_t[front]
            if p.shape[0] == 0:
                return empty


        if do_clip:
            p, n, uv_corner, part_t = _clip_near(p, n, uv_corner, part_t, near)
        # clip_near=False is opt-in for trusted runtime assets whose rest and
        # blendshape vertices have been verified to stay in front of the camera.
        n_faces = p.shape[0]
        if n_faces == 0:
            return empty
        # treat each triangle as its own 3 corners from here on
        uv_corner = uv_corner.reshape(-1, 3, 2)
        z = p[..., 2]
        if flip:
            # Two-sided shading: make every triangle's interpolated normal face
            # the viewer.  This also repairs globally inverted mesh winding
            # (e.g. a baked negative-determinant object transform).
            back = n.mean(dim=1)[:, 2] < 0
            n = torch.where(back[:, None, None], -n, n)

        fx, fy, cx, cy = self.camera.fx, self.camera.fy, self.camera.cx, self.camera.cy
        iz = 1.0 / z                                  # (F,3)
        sx = (fx * p[..., 0] * iz + cx) * aa
        sy = (cy - fy * p[..., 1] * iz) * aa
        screen = torch.stack([sx, sy], dim=-1)        # (F,3,2) in supersampled px
        area = (screen[:, 1, 0] - screen[:, 0, 0]) * (screen[:, 2, 1] - screen[:, 0, 1]) \
             - (screen[:, 1, 1] - screen[:, 0, 1]) * (screen[:, 2, 0] - screen[:, 0, 0])
        area_safe = torch.where(area.abs() > 1e-9, area, torch.ones_like(area))

        # per-triangle screen bboxes; degenerate/off-screen triangles get 0 pixels
        min_xy = screen.min(dim=1).values
        max_xy = screen.max(dim=1).values
        x0 = torch.floor(min_xy[:, 0]).clamp(0, out_w).to(torch.long)
        x1 = torch.ceil(max_xy[:, 0]).clamp(0, out_w).to(torch.long)
        y0 = torch.floor(min_xy[:, 1]).clamp(0, out_h).to(torch.long)
        y1 = torch.ceil(max_xy[:, 1]).clamp(0, out_h).to(torch.long)
        degenerate = area.abs() <= 1e-9
        bw = torch.where(degenerate, torch.zeros_like(x0), (x1 - x0).clamp(min=0))
        bh = torch.where(degenerate, torch.zeros_like(y0), (y1 - y0).clamp(min=0))
        counts = bw * bh
        keybuf = torch.full((out_h * out_w,), _SENTINEL, dtype=torch.int64, device=device)

        sign = torch.sign(area).to(dtype)
        one_minus = 1.0 - 1e-7
        inv_area = 1.0 / area_safe
        # Expand the per-triangle bboxes into a flat sample list.  A cumulative
        # count + searchsorted is used instead of torch.repeat_interleave:
        # repeat_interleave with a per-triangle counts tensor is pathologically
        # slow on CUDA/Windows (~90 ms for 35k triangles here).
        cum = torch.cumsum(counts, 0)
        total = int(cum[-1].item()) if cum.numel() else 0
        sample_chunk = 1_000_000
        for s0 in range(0, total, sample_chunk):
            s1 = min(s0 + sample_chunk, total)
            q = torch.arange(s0, s1, device=device)
            ids = torch.searchsorted(cum, q, right=True).clamp(max=n_faces - 1)
            prev = torch.where(ids > 0, cum[(ids - 1).clamp(min=0)], torch.zeros_like(q))
            local = q - prev
            w = bw[ids]
            iy = y0[ids] + torch.div(local, w, rounding_mode="floor")
            ix = x0[ids] + torch.remainder(local, w)
            px = ix.to(dtype) + 0.5
            py = iy.to(dtype) + 0.5
            sg = screen[ids]        # (S,3,2)
            a = sg[:, 0]
            b = sg[:, 1]
            cc = sg[:, 2]
            e0 = (cc[:, 0] - b[:, 0]) * (py - b[:, 1]) - (cc[:, 1] - b[:, 1]) * (px - b[:, 0])
            e1 = (a[:, 0] - cc[:, 0]) * (py - cc[:, 1]) - (a[:, 1] - cc[:, 1]) * (px - cc[:, 0])
            e2 = (b[:, 0] - a[:, 0]) * (py - a[:, 1]) - (b[:, 1] - a[:, 1]) * (px - a[:, 0])
            s = sign[ids]
            inside = (e0 * s >= 0) & (e1 * s >= 0) & (e2 * s >= 0)
            if self.filter_samples:
                # Compact to covered samples: ~4x fewer floats downstream, at
                # the price of one nonzero/index pass.  Faster on 35k-triangle
                # meshes (measured), and required for a small memory footprint
                # when supersampling.
                ids = ids[inside]
                if ids.numel() == 0:
                    continue
                b0 = (e0[inside] / area_safe[ids]) * one_minus
                b1 = (e1[inside] / area_safe[ids]) * one_minus
                b2 = (e2[inside] / area_safe[ids]) * one_minus
                izp = b0 * iz[ids, 0] + b1 * iz[ids, 1] + b2 * iz[ids, 2]
                depth = 1.0 / torch.clamp(izp, min=1e-20)
                zq = torch.round(depth.clamp(max=1e6) * _DEPTH_SCALE).to(torch.int64)
                key = zq * n_faces + ids
                pix = (iy[inside] * out_w + ix[inside]).to(torch.int64)
                keybuf.scatter_reduce_(0, pix, key, reduce="amin", include_self=True)
                continue
            # No boolean-mask filtering: out-of-triangle samples are written to
            # pixel 0 with the sentinel key, which cannot win the z-test.  This
            # avoids a device sync and several index kernels per chunk.
            inv = inv_area[ids] * one_minus
            izg = iz[ids]           # (S,3)
            b0 = e0 * inv
            b1 = e1 * inv
            b2 = e2 * inv
            izp = b0 * izg[:, 0] + b1 * izg[:, 1] + b2 * izg[:, 2]
            depth = 1.0 / torch.clamp(izp, min=1e-20)
            zq = torch.round(depth.clamp(max=1e6) * _DEPTH_SCALE).to(torch.int64)
            key = zq * n_faces + ids
            pix = (iy * out_w + ix).to(torch.int64)
            pix = torch.where(inside, pix, torch.zeros_like(pix))
            key = torch.where(inside, key, torch.full_like(key, _SENTINEL))
            keybuf.scatter_reduce_(0, pix, key, reduce="amin", include_self=True)

        if aa > 1:
            k = keybuf.view(height, aa, width, aa)
            win, arg = torch.min(k.permute(0, 2, 1, 3).reshape(height, width, aa * aa), dim=-1)
            alpha = (k != _SENTINEL).to(dtype).mean(dim=(1, 3))
            dy = torch.div(arg, aa, rounding_mode="floor")
            dx = torch.remainder(arg, aa)
        else:
            win = keybuf.view(height, width)
            alpha = (win != _SENTINEL).to(dtype)
            dy = torch.zeros_like(win, dtype=torch.long)
            dx = torch.zeros_like(win, dtype=torch.long)
        hit = win != _SENTINEL
        tri = torch.where(hit, torch.remainder(win, n_faces), torch.zeros_like(win))
        iy = torch.arange(height, device=device, dtype=torch.long)[:, None] * aa + dy
        ix = torch.arange(width, device=device, dtype=torch.long)[None, :] * aa + dx
        qx = ix.to(dtype) + 0.5
        qy = iy.to(dtype) + 0.5

        # recompute perspective-correct barycentrics at the winning samples
        a = screen[tri, 0]
        b = screen[tri, 1]
        cc = screen[tri, 2]
        e0 = (cc[..., 0] - b[..., 0]) * (qy - b[..., 1]) - (cc[..., 1] - b[..., 1]) * (qx - b[..., 0])
        e1 = (a[..., 0] - cc[..., 0]) * (qy - cc[..., 1]) - (a[..., 1] - cc[..., 1]) * (qx - cc[..., 0])
        e2 = (b[..., 0] - a[..., 0]) * (qy - a[..., 1]) - (b[..., 1] - a[..., 1]) * (qx - a[..., 0])
        ar = area[tri]
        bary = torch.stack([e0 / ar, e1 / ar, e2 / ar], dim=-1)
        iz3 = iz[tri]                                  # (H,W,3)
        izp = (bary * iz3).sum(-1)
        depth = 1.0 / torch.clamp(izp, min=1e-20)
        weights = bary * iz3

        def _interp(attr: torch.Tensor) -> torch.Tensor:
            gathered = attr[tri]                       # (H,W,3,C)
            return (weights[..., None] * gathered).sum(-2) / torch.clamp(izp, min=1e-20)[..., None]

        normal = _interp(n)
        normal = normal / torch.clamp(normal.norm(dim=-1, keepdim=True), min=1e-20)
        uv = _interp(uv_corner)
        part = part_t[tri]

        inside_far = depth <= far
        hit = hit & inside_far
        depth = torch.where(hit, depth, torch.zeros_like(depth))
        normal = torch.where(hit[..., None], normal, torch.zeros_like(normal))
        uv = torch.where(hit[..., None], uv, torch.zeros_like(uv))
        part = torch.where(hit, part, torch.zeros_like(part))
        alpha = torch.where(hit, alpha, torch.zeros_like(alpha))
        visibility = (alpha >= 0.5).to(torch.uint8)

        return {
            "depth": depth.reshape(1, height, width),
            "normal": normal.permute(2, 0, 1).reshape(3, height, width),
            "uv": uv.permute(2, 0, 1).reshape(2, height, width),
            "part": part.reshape(1, height, width).to(torch.uint8),
            "alpha": alpha.reshape(1, height, width),
            "visibility": visibility.reshape(1, height, width),
        }

    def _empty_outputs(self, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        h, w = self.height, self.width
        return {
            "depth": torch.zeros((1, h, w), device=device, dtype=dtype),
            "normal": torch.zeros((3, h, w), device=device, dtype=dtype),
            "uv": torch.zeros((2, h, w), device=device, dtype=dtype),
            "part": torch.zeros((1, h, w), device=device, dtype=torch.uint8),
            "alpha": torch.zeros((1, h, w), device=device, dtype=dtype),
            "visibility": torch.zeros((1, h, w), device=device, dtype=torch.uint8),
        }

    # -- differentiable helpers for adapter fitting ----------------------
    def project_points(self, vertices_camera: torch.Tensor) -> torch.Tensor:
        """Differentiable ``(...,N,2)`` pixel coordinates ``(u,v)``."""
        v = vertices_camera
        z = v[..., 2:3].clamp(min=1e-6)
        u = self.camera.fx * v[..., 0:1] / z + self.camera.cx
        w = self.camera.cy - self.camera.fy * v[..., 1:2] / z
        return torch.cat([u, w], dim=-1)

    def project_landmarks(self, vertices_camera: torch.Tensor,
                          landmark_index: torch.Tensor | Sequence[int] | None = None) -> torch.Tensor:
        """Projected landmarks ``(...,K,2)`` and depth; fully differentiable.

        ``landmark_index`` selects vertices; ``None`` projects every vertex.
        Returns only the 2-D coordinates (use ``vertices_camera[..., idx, 2]``
        for depth).
        """
        v = vertices_camera
        if landmark_index is not None:
            idx = landmark_index if isinstance(landmark_index, torch.Tensor) else torch.as_tensor(landmark_index)
            v = v[..., idx.to(device=v.device).long(), :]
        return self.project_points(v)

    def soft_silhouette(self, vertices_camera: torch.Tensor, faces: torch.Tensor,
                        *, sigma_px: float = 0.5, resolution: int | Sequence[int] | None = None,
                        tri_chunk: int | None = None) -> torch.Tensor:
        """Differentiable soft coverage ``(1,h,w)`` in ``[0,1]`` (no z-buffer).

        Every triangle contributes ``sigmoid(signed_edge_distance / sigma_px)``
        at each sample and the pixel takes the union ``1 - prod(1 - cov)`` over
        triangles (a plain max under-saturates on dense meshes at low
        resolution).  This ignores occlusion, which is the right model for
        silhouette fitting (the union of projected triangles) and keeps
        gradients alive at the outline.  At 512 the default ``sigma_px=0.5``
        matches the z-buffered alpha at IoU 0.991 / MAE 0.007.  For a hard,
        z-buffered mask use :meth:`forward`.
        """
        device = vertices_camera.device
        dtype = vertices_camera.dtype if vertices_camera.dtype in (torch.float32, torch.float64) else torch.float32
        v = vertices_camera.to(dtype=dtype)
        f = _as_int_faces(faces, device)
        if resolution is None:
            height, width = self.height, self.width
        else:
            height, width = _as_hw(resolution)
        if v.shape[0] == 0 or f.shape[0] == 0:
            return torch.zeros((1, height, width), device=device, dtype=dtype)
        p = v[f]
        z = p[..., 2].clamp(min=1e-6)
        u = self.camera.fx * p[..., 0] / z + self.camera.cx
        w = self.camera.cy - self.camera.fy * p[..., 1] / z
        if (height, width) != (self.height, self.width):
            u = u * (width / self.width)
            w = w * (height / self.height)
        screen = torch.stack([u, w], dim=-1)
        area = (screen[:, 1, 0] - screen[:, 0, 0]) * (screen[:, 2, 1] - screen[:, 0, 1]) \
             - (screen[:, 1, 1] - screen[:, 0, 1]) * (screen[:, 2, 0] - screen[:, 0, 0])
        valid = area.abs() > 1e-9
        screen = screen[valid]
        if screen.shape[0] == 0:
            return torch.zeros((1, height, width), device=device, dtype=dtype)
        # orient every triangle so edge distances are positive inside
        flip = area[valid] < 0
        if bool(flip.any()):
            screen = torch.where(flip[:, None, None], screen[:, [0, 2, 1]], screen)
        edge_v = torch.stack([screen[:, 1] - screen[:, 0], screen[:, 2] - screen[:, 1],
                              screen[:, 0] - screen[:, 2]], dim=1)   # (F,3,2)
        edge_len = torch.clamp(edge_v.norm(dim=-1), min=1e-12)
        margin = 3.0 * float(sigma_px)
        x0 = torch.floor(screen[..., 0].min(1).values - margin).clamp(0, width).long()
        x1 = torch.ceil(screen[..., 0].max(1).values + margin).clamp(0, width).long()
        y0 = torch.floor(screen[..., 1].min(1).values - margin).clamp(0, height).long()
        y1 = torch.ceil(screen[..., 1].max(1).values + margin).clamp(0, height).long()
        bw = (x1 - x0).clamp(min=0)
        bh = (y1 - y0).clamp(min=0)
        counts = bw * bh
        out = torch.zeros((height * width,), device=device, dtype=dtype)
        chunk = max(1, int(tri_chunk or self.tri_chunk))
        for start in range(0, screen.shape[0], chunk):
            stop = min(start + chunk, screen.shape[0])
            c = counts[start:stop]
            if int(c.sum().item()) == 0:
                continue
            ids = torch.repeat_interleave(torch.arange(start, stop, device=device), c)
            offsets = torch.cumsum(c, 0) - c
            local = torch.arange(ids.shape[0], device=device) - offsets[ids - start]
            iw = bw[ids]
            ix = x0[ids] + torch.remainder(local, iw)
            iy = y0[ids] + torch.div(local, iw, rounding_mode="floor")
            px = ix.to(dtype) + 0.5
            py = iy.to(dtype) + 0.5
            a = screen[ids, 0]
            b = screen[ids, 1]
            cc = screen[ids, 2]
            d0 = ((cc[:, 0] - b[:, 0]) * (py - b[:, 1]) - (cc[:, 1] - b[:, 1]) * (px - b[:, 0])) / edge_len[ids, 0]
            d1 = ((a[:, 0] - cc[:, 0]) * (py - cc[:, 1]) - (a[:, 1] - cc[:, 1]) * (px - cc[:, 0])) / edge_len[ids, 1]
            d2 = ((b[:, 0] - a[:, 0]) * (py - a[:, 1]) - (b[:, 1] - a[:, 1]) * (px - a[:, 0])) / edge_len[ids, 2]
            signed = torch.minimum(torch.minimum(d0, d1), d2)
            cov = torch.sigmoid(signed / float(sigma_px))
            # union of overlapping triangles: 1 - prod(1 - cov).  A plain max
            # saturates below 1 on dense meshes at low resolution because every
            # pixel is close to some triangle edge.
            pix = (iy * width + ix).to(torch.int64)
            out.scatter_add_(0, pix, torch.log1p(-cov.clamp(max=1.0 - 1e-7)))
        return (1.0 - torch.exp(out)).view(1, height, width)

    # -- geometry-buffer persistence -------------------------------------
    @staticmethod
    def to_disk(out: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Cast to the contract's on-disk dtypes (float16 / uint8)."""
        return {
            "depth": out["depth"].to(torch.float16),
            "normal": out["normal"].to(torch.float16),
            "uv": out["uv"].to(torch.float16),
            "part": out["part"].to(torch.uint8),
            "alpha": out["alpha"].to(torch.float16),
            "visibility": out["visibility"].to(torch.uint8),
        }


def _self_test() -> None:  # pragma: no cover - manual smoke
    import time
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    verts = torch.rand(4, 3, device=dev) * 0.2 + torch.tensor([0.0, 0.0, 2.0], device=dev)
    faces = torch.tensor([[0, 1, 2], [0, 2, 3], [0, 1, 3], [1, 2, 3]], device=dev)
    uv = torch.rand(4, 2, device=dev)
    part = torch.tensor([1, 2, 3, 4], device=dev)
    r = Rasterizer(64, device=dev)
    out = r(verts, faces, uv, part)
    print({k: tuple(v.shape) for k, v in out.items()})
    print("coverage", float(out["alpha"].mean()))
    if dev == "cuda":
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            r(verts, faces, uv, part)
        torch.cuda.synchronize()
        print(f"tris=4 64px: {(time.perf_counter() - t0) / 20 * 1e3:.2f} ms")


if __name__ == "__main__":  # pragma: no cover
    _self_test()
