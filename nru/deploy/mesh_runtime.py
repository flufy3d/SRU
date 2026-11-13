"""Torch runtime for a baked character mesh + the NRU mesh rasterizer.

This is the ``desktop_torch`` reference backend from the contract (§11):

    mesh asset (verts/faces/uv/part/normals + 7D blendshape deltas)
      -> skin/blendshape (already baked per character, rest world)
      -> world -> camera
      -> Rasterizer                      (native PyTorch, not exported)
      -> geometry buffers                (depth/normal/uv/part/alpha/visibility)
      -> neural shader ONNX              (C's model, optional here)

The rasterizer is deliberately *not* part of the ONNX graph.  The deployment
split is ``native rasterizer + ONNX shader``; :class:`MeshRuntime` owns the
native half and exposes :meth:`MeshRuntime.attach_shader` /
:meth:`MeshRuntime.shade` for C's shader wrapper (``nru/shader/onnx.py``).

Typical use::

    rt = MeshRuntime("data/base_family/head_real/base/mesh.npz",
                     "data/base_family/head_real/metadata/camera.json",
                     resolution=512, device="cuda")
    out = rt.render(weights=[0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5])
    image = rt.shade(out)            # only if a shader was attached

Asset keys are tolerant: ``vertices|verts``, ``faces|triangles``,
``uvs|uv``, ``part_ids|part|parts``, ``normals|vertex_normals`` and
``normals_world`` (rest-world normals converted to the view frame).  Blendshape
deltas are ``(K,N,3)``; control order is the 7D contract order
(yaw, pitch, roll, blink_l, blink_r, mouth_open, smile) unless ``delta_names``
is present.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from ..runtime_mesh import Rasterizer, world_to_camera

__all__ = ["MeshRuntime", "load_mesh_asset"]

_VERT_KEYS = ("vertices", "verts", "positions")
_FACE_KEYS = ("faces", "triangles", "tris")
_UV_KEYS = ("uvs", "uv", "uv_map")
_PART_KEYS = ("part_ids", "part_id", "part", "parts")
_NORMAL_KEYS = ("normals", "vertex_normals", "normal")


def _first(data: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in data:
            return data[key]
    return None


def load_mesh_asset(path: str | Path) -> dict[str, np.ndarray]:
    """Load an ``mesh.npz`` with tolerant key aliases."""
    data = dict(np.load(Path(path), allow_pickle=False))
    vertices = _first(data, _VERT_KEYS)
    faces = _first(data, _FACE_KEYS)
    if vertices is None or faces is None:
        raise KeyError(f"{path}: mesh needs vertices and faces, got {sorted(data)}")
    uvs = _first(data, _UV_KEYS)
    parts = _first(data, _PART_KEYS)
    normals = _first(data, _NORMAL_KEYS)
    n_faces = len(faces)
    out = {
        "vertices": np.asarray(vertices, dtype=np.float32).reshape(-1, 3),
        "faces": np.asarray(faces, dtype=np.int64).reshape(-1, 3),
        "uvs": (np.asarray(uvs, dtype=np.float32).reshape(-1, 2) if uvs is not None
                else np.zeros((len(vertices), 2), dtype=np.float32)),
        "part_ids": (np.asarray(parts).reshape(-1).astype(np.uint8) if parts is not None
                     else np.zeros(n_faces, dtype=np.uint8)),
        "normals": (np.asarray(normals, dtype=np.float32).reshape(-1, 3) if normals is not None
                    else None),
    }
    if "normals_world" in data:
        out["normals_world"] = np.asarray(data["normals_world"], dtype=np.float32).reshape(-1, 3)
    if out["part_ids"].size != n_faces:
        raise ValueError(f"{path}: part_ids has {out['part_ids'].size} values for {n_faces} faces")
    return out


class MeshRuntime:
    """Baked mesh + camera + :class:`Rasterizer` (torch backend)."""

    def __init__(
        self,
        mesh: str | Path | Mapping[str, Any],
        camera: str | Path | Mapping[str, Any] | None = None,
        *,
        resolution: int = 512,
        device: str | torch.device = "cuda",
        aa: int = 1,
        dtype: torch.dtype = torch.float32,
        blendshapes: str | Path | Mapping[str, Any] | None = None,
        cull_backfaces: bool = False,
        clip_near: bool | None = None,
        validate: bool = False,
    ) -> None:
        if isinstance(mesh, (str, Path)):
            self.mesh_path = str(mesh)
            arrays = load_mesh_asset(mesh)
        else:
            self.mesh_path = None
            arrays = dict(mesh)
        self.device = torch.device(device if not (device == "cuda" and not torch.cuda.is_available()) else "cpu")
        self.dtype = dtype
        if isinstance(resolution, Sequence) and not isinstance(resolution, str):
            req = (int(resolution[0]), int(resolution[1]))
        else:
            req = (int(resolution), int(resolution))
        self._requested_hw = req
        self.resolution = req[1] if req[0] == req[1] else req

        self.vertices_rest = torch.as_tensor(arrays["vertices"], device=self.device, dtype=dtype)
        self.faces = torch.as_tensor(np.asarray(arrays["faces"], dtype=np.int64), device=self.device)
        self.uvs = torch.as_tensor(np.asarray(arrays["uvs"], dtype=np.float32), device=self.device, dtype=dtype)
        self.part_ids = torch.as_tensor(np.asarray(arrays["part_ids"]).astype(np.uint8), device=self.device)
        normals = arrays.get("normals")
        self.normals = (torch.as_tensor(normals, device=self.device, dtype=dtype)
                        if normals is not None else None)
        normals_world = arrays.get("normals_world")
        self.normals_world = (torch.as_tensor(normals_world, device=self.device, dtype=dtype)
                              if normals_world is not None else None)
        self.num_vertices = int(self.vertices_rest.shape[0])
        self.num_faces = int(self.faces.shape[0])

        self.deltas: torch.Tensor | None = None
        self.delta_names: list[str] = []
        if blendshapes is not None:
            self._load_blendshapes(blendshapes)

        self._load_camera(camera)
        # Per-corner static attributes are built once: the runtime applies a
        # rigid camera transform and (optionally) 7D blendshapes; UVs, parts
        # and rest normals do not change per frame.
        self.uv_corner = (self.uvs[self.faces] if self.uvs.dim() == 2 else self.uvs)
        self.normal_corner = None
        n_view = self._view_normals()
        if n_view is not None:
            if n_view.dim() == 2:
                self.normal_corner = n_view[self.faces]
            else:
                self.normal_corner = n_view
        if clip_near is None:
            clip_near = not self._near_safe()
        self.rasterizer = Rasterizer(
            self.resolution, fx=self.camera["fx"], fy=self.camera["fy"],
            cx=self.camera["cx"], cy=self.camera["cy"],
            near=self.camera["near"], far=self.camera["far"],
            aa=aa, cull_backfaces=cull_backfaces, clip_near=bool(clip_near),
            validate=validate, device=self.device,
        )
        self.shader: Any = None

    # -- asset -----------------------------------------------------------
    def _load_blendshapes(self, blendshapes: str | Path | Mapping[str, Any]) -> None:
        data = dict(np.load(blendshapes)) if isinstance(blendshapes, (str, Path)) else dict(blendshapes)
        deltas = _first(data, ("deltas", "offsets", "blendshapes", "expression_offsets", "control7"))
        if deltas is None:
            raise KeyError(f"blendshapes needs deltas, got {sorted(data)}")
        arr = np.asarray(deltas, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[1:] != (self.num_vertices, 3):
            raise ValueError(f"blendshape deltas must be (K,N,3), got {arr.shape}")
        self.deltas = torch.as_tensor(arr, device=self.device, dtype=self.dtype)
        names = data.get("names", data.get("delta_names"))
        self.delta_names = [str(v) for v in names] if names is not None else [f"delta_{i}" for i in range(arr.shape[0])]

    def _load_camera(self, camera: str | Path | Mapping[str, Any] | None) -> None:
        req_h, req_w = self._requested_hw
        if camera is None:
            f = 50.0 / 14.0 * req_w
            cam = {"fx": f, "fy": f, "cx": 0.5 * req_w, "cy": 0.5 * req_h,
                   "near": 0.05, "far": 100.0}
            rotation, center = None, None
        else:
            data = json.loads(Path(camera).read_text(encoding="utf-8")) if isinstance(camera, (str, Path)) else dict(camera)
            if "camera" in data and isinstance(data["camera"], Mapping):
                data = data["camera"]
            native = data.get("resolution", [req_h, req_w])
            if isinstance(native, Sequence) and len(native) == 2:
                nat_h, nat_w = int(native[0]), int(native[1])
            else:
                nat_h = nat_w = int(native)
            if "fx" not in data and "lens_mm" in data:
                f = float(data["lens_mm"]) / float(data["sensor_width_mm"]) * nat_w
                data = {**data, "fx": f, "fy": f,
                        "cx": nat_w * (0.5 + float(data.get("shift_x", 0.0))),
                        "cy": nat_h * (0.5 - float(data.get("shift_y", 0.0)))}
            sx = req_w / max(nat_w, 1)
            sy = req_h / max(nat_h, 1)
            cam = {"fx": float(data["fx"]) * sx, "fy": float(data["fy"]) * sy,
                   "cx": float(data["cx"]) * sx, "cy": float(data["cy"]) * sy,
                   "near": float(data.get("near", data.get("clip_start", 0.05))),
                   "far": float(data.get("far", data.get("clip_end", 100.0)))}
            rotation = data.get("R_wc")
            if rotation is not None:
                rotation = np.asarray(rotation, dtype=np.float32)[:3, :3]
            center = data.get("C_world")
            if center is None and "t_wc" in data:
                t = np.asarray(data["t_wc"], dtype=np.float32).reshape(3)
                center = (-np.asarray(rotation).T @ t) if rotation is not None else None
            center = np.asarray(center, dtype=np.float32).reshape(3) if center is not None else None
        self.camera = cam
        self.R_wc = rotation
        self.C_world = center
        self.height, self.width = req_h, req_w
        self.resolution = req_w if req_h == req_w else (req_h, req_w)

    # -- pose / render ---------------------------------------------------
    def pose_world(self, weights: Sequence[float] | np.ndarray | torch.Tensor | None = None,
                   vertices_world: torch.Tensor | np.ndarray | None = None) -> torch.Tensor:
        if vertices_world is not None:
            return torch.as_tensor(vertices_world, device=self.device, dtype=self.dtype)
        v = self.vertices_rest
        if weights is not None:
            if self.deltas is None:
                raise ValueError("blendshape weights were given but the asset has no blendshapes.npz")
            w = torch.as_tensor(weights, device=self.device, dtype=self.dtype).reshape(-1)
            if w.numel() != self.deltas.shape[0]:
                raise ValueError(f"expected {self.deltas.shape[0]} blendshape weights, got {w.numel()}")
            v = v + torch.einsum("k,knc->nc", w, self.deltas)
        return v

    def to_camera(self, vertices_world: torch.Tensor) -> torch.Tensor:
        if self.R_wc is None or self.C_world is None:
            return vertices_world
        r = torch.as_tensor(self.R_wc, device=vertices_world.device, dtype=vertices_world.dtype)
        c = torch.as_tensor(self.C_world, device=vertices_world.device, dtype=vertices_world.dtype)
        return world_to_camera(vertices_world, r, c)

    def normals_for_raster(self) -> torch.Tensor | None:
        """Per-corner view-space normals (+Z toward the viewer) or ``None``."""
        return self.normal_corner

    def _view_normals(self) -> torch.Tensor | None:
        if self.normals is not None:
            return self.normals
        if self.normals_world is None:
            return None
        if self.R_wc is None:
            n_pos = self.normals_world
        else:
            r = torch.as_tensor(self.R_wc, device=self.device, dtype=self.dtype)
            n_pos = torch.einsum("ij,nj->ni", r, self.normals_world)
        # position frame (+Z forward) -> view frame (+Z toward the viewer)
        return n_pos * torch.tensor([1.0, 1.0, -1.0], device=self.device, dtype=self.dtype)

    def _near_safe(self) -> bool:
        """True when every rest/blendshape vertex stays comfortably in front."""
        vc = self.to_camera(self.vertices_rest)
        margin = float(vc[:, 2].min()) - self.camera["near"]
        if margin <= 0.02:
            return False
        if self.deltas is not None:
            max_delta = float(self.deltas.norm(dim=-1).max())
            return margin > 2.0 * max_delta + 0.01
        return True

    def render(self, weights: Sequence[float] | np.ndarray | torch.Tensor | None = None,
               *, vertices_world: torch.Tensor | np.ndarray | None = None,
               vertices_camera: torch.Tensor | None = None,
               normals: torch.Tensor | None = None,
               recompute_normals: bool = False,
               aa: int | None = None) -> dict[str, torch.Tensor]:
        """Rasterize one frame; returns the six geometry buffers on device.

        ``normals`` overrides the asset's rest normals (per-vertex ``(N,3)`` or
        per-face ``(F,3,3)``, view space).  ``recompute_normals=True`` ignores
        the stored normals and lets the rasterizer derive angle-weighted ones
        from the current vertices (use this for large non-rigid deformation).
        """
        vw = self.pose_world(weights, vertices_world)
        vc = vertices_camera if vertices_camera is not None else self.to_camera(vw)
        n = None if recompute_normals else (normals if normals is not None else self.normal_corner)
        return self.rasterizer(vc, self.faces, self.uv_corner, self.part_ids, n, aa=aa)

    def buffers_numpy(self, out: Mapping[str, torch.Tensor]) -> dict[str, np.ndarray]:
        """CPU NumPy copy in the contract's on-disk dtypes."""
        disk = Rasterizer.to_disk(out)
        return {key: value.detach().cpu().numpy() for key, value in disk.items()}

    def save_buffers(self, path: str | Path, out: Mapping[str, torch.Tensor]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.buffers_numpy(out))

    # -- shader ----------------------------------------------------------
    def attach_shader(self, fn: Any) -> Any:
        """Attach a callable ``fn(buffers, **kwargs) -> dict`` as the shader.

        The shader is C's model; this runtime deliberately does not guess its
        input signature.  ``buffers`` is a dict of CPU NumPy arrays in the
        contract's on-disk dtypes (depth/normal/uv/part/alpha/visibility);
        residual layers and style/motion are passed as keyword arguments by the
        caller.  See ``nru/shader/onnx.py`` for C's ONNX wrapper.
        """
        if not callable(fn):
            raise TypeError("attach_shader expects a callable")
        self.shader = fn
        return fn

    def shade(self, buffers: Mapping[str, torch.Tensor] | Mapping[str, np.ndarray],
              **kwargs: Any) -> Any:
        """Run the attached shader on the rasterizer buffers."""
        if self.shader is None:
            raise RuntimeError(
                "no shader attached: this is the native rasterizer half only. "
                "Call attach_shader(fn) with C's shader/ONNX wrapper (see "
                "docs/results/b8_runtime.md §5)."
            )
        if all(isinstance(v, torch.Tensor) for v in buffers.values()):
            buffers = self.buffers_numpy(buffers)  # type: ignore[arg-type]
        return self.shader(buffers, **kwargs)

    # -- introspection ---------------------------------------------------
    def describe(self) -> dict[str, Any]:
        return {
            "mesh": self.mesh_path,
            "vertices": self.num_vertices,
            "faces": self.num_faces,
            "resolution": [self.height, self.width],
            "device": str(self.device),
            "rasterizer": self.rasterizer.describe(),
            "blendshapes": 0 if self.deltas is None else int(self.deltas.shape[0]),
            "static_normals": self.normal_corner is not None,
        }

    def benchmark(self, frames: int = 120, warmup: int = 15,
                  weights: Sequence[float] | None = None) -> dict[str, Any]:
        """Median/p95 wall latency over ``frames`` (CUDA events when available)."""
        is_cuda = self.device.type == "cuda"
        vw = self.pose_world(weights)
        vc = self.to_camera(vw)
        for _ in range(int(warmup)):
            self.render(vertices_camera=vc)
        if is_cuda:
            torch.cuda.synchronize()
            times = []
            for _ in range(int(frames)):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                self.render(vertices_camera=vc)
                end.record()
                torch.cuda.synchronize()
                times.append(float(start.elapsed_time(end)))
            wall_start = time.perf_counter()
            for _ in range(int(frames)):
                self.render(vertices_camera=vc)
            torch.cuda.synchronize()
            wall = 1000.0 * (time.perf_counter() - wall_start) / max(int(frames), 1)
        else:
            times = []
            wall_start = time.perf_counter()
            for _ in range(int(frames)):
                t0 = time.perf_counter()
                self.render(vertices_camera=vc)
                times.append(1000.0 * (time.perf_counter() - t0))
            wall = 1000.0 * (time.perf_counter() - wall_start) / max(int(frames), 1)
        arr = np.asarray(times, dtype=np.float64)
        return {
            "resolution": list(self.rasterizer.describe()["resolution"]),
            "device": str(self.device),
            "frames": int(frames),
            "warmup": int(warmup),
            "median_ms": float(np.median(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            "min_ms": float(arr.min()),
            "gpu_median_ms": float(np.median(arr)),
            "gpu_p95_ms": float(np.percentile(arr, 95)),
            "gpu_min_ms": float(arr.min()),
            "wall_median_ms": float(wall),
            "fps": float(1000.0 / max(wall, 1e-9)),
            "vertices": self.num_vertices,
            "faces": self.num_faces,
        }
