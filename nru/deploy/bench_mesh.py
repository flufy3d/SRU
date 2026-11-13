"""Benchmark the native mesh rasterizer at 256 / 512 (batch 1, RTX 5080 target).

The rasterizer is the native half of the runtime; the neural shader is a
separate ONNX graph (C's model).  This CLI measures:

* ``raster``   : ``Rasterizer.forward`` with camera-space vertices prepared
                 outside the timed loop (the number the M1-D gate refers to);
* ``full``    : pose (7D blendshape) + world->camera + rasterize, i.e. the
                 per-frame native cost of :class:`nru.deploy.mesh_runtime.MeshRuntime`.

CLI::

    python -m nru.deploy.bench_mesh --mesh runs/local/grey_mesh.npz \
        --camera runs/local/grey_camera.json --resolutions 256,512 --aa 2

    # synthetic ~12k-triangle mesh (no asset required)
    python -m nru.deploy.bench_mesh --synthetic --resolutions 256,512

Windows/CUDA note: the first seconds of a run may be at a low SM clock after
idle.  Use ``--warmup-seconds 1.5`` (default) before measuring.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .mesh_runtime import MeshRuntime

__all__ = ["synthetic_mesh", "benchmark_resolution", "run_benchmark", "format_table", "main"]


def synthetic_mesh(num_faces: int = 20000, seed: int = 7) -> dict[str, np.ndarray]:
    """A head-sized closed-ish blob with valid UVs/parts (benchmark fallback)."""
    # UV sphere -> ellipsoid, 12k verts / ~24k tris, then trim faces.
    n_lat, n_lon = 78, 78
    lat = np.linspace(0.05, np.pi - 0.05, n_lat, dtype=np.float32)
    lon = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False, dtype=np.float32)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    x = np.sin(la) * np.cos(lo)
    y = np.sin(la) * np.sin(lo)
    z = np.cos(la)
    verts = np.stack([0.11 * x, 0.13 * y, 0.16 * z + 2.0], axis=-1).reshape(-1, 3)
    uvs = np.stack([(lo / (2 * np.pi)).reshape(-1), (la / np.pi).reshape(-1)], axis=-1)
    faces = []
    for i in range(n_lat - 1):
        for j in range(n_lon):
            a = i * n_lon + j
            b = i * n_lon + (j + 1) % n_lon
            c = (i + 1) * n_lon + j
            d = (i + 1) * n_lon + (j + 1) % n_lon
            faces.append([a, c, b])
            faces.append([b, c, d])
    faces = np.asarray(faces, dtype=np.int64)
    if len(faces) > num_faces:
        faces = faces[:num_faces]
    used = np.unique(faces)
    remap = -np.ones(len(verts), dtype=np.int64)
    remap[used] = np.arange(len(used))
    verts, uvs, faces = verts[used], uvs[used], remap[faces]
    # per-face part ids: 1 body, 2 face-ish (upper cap)
    zc = verts[faces][:, :, 2].mean(1)
    parts = np.where(zc > 2.10, 2, 1).astype(np.uint8)
    return {"vertices": verts.astype(np.float32), "faces": faces.astype(np.int64),
            "uvs": uvs.astype(np.float32), "part_ids": parts, "normals": None}


def _burn_gpu(seconds: float = 3.0) -> None:
    """Sustain load briefly so a laptop GPU reaches its boost clock.

    Without this, per-frame event timing on an idle RTX 5080 Laptop can run at
    ~200 MHz and report 5-10x the steady-state latency.  ``--burn-seconds 0``
    disables it.
    """
    if seconds <= 0 or not torch.cuda.is_available():
        return
    a = torch.randn(8192, 8192, device="cuda")
    start = time.perf_counter()
    try:
        while time.perf_counter() - start < float(seconds):
            a = a @ a * 1e-6
        torch.cuda.synchronize()
    finally:
        del a
        torch.cuda.empty_cache()


def _bench_raster(rt: MeshRuntime, faces: torch.Tensor, uvs: torch.Tensor,
                  part_ids: torch.Tensor, normals: torch.Tensor | None,
                  vc: torch.Tensor, frames: int, warmup: int,
                  warmup_seconds: float, mode: str = "sustained") -> dict[str, float]:
    r = rt.rasterizer
    is_cuda = vc.device.type == "cuda"
    start = time.perf_counter()
    count = 0
    while count < warmup or time.perf_counter() - start < warmup_seconds:
        r(vc, faces, uvs, part_ids, normals)
        count += 1
    if is_cuda:
        torch.cuda.synchronize()
        samples = []
        if mode == "sustained":
            markers = []
            for _ in range(frames):
                a = torch.cuda.Event(enable_timing=True)
                b = torch.cuda.Event(enable_timing=True)
                a.record()
                r(vc, faces, uvs, part_ids, normals)
                b.record()
                markers.append((a, b))
            torch.cuda.synchronize()
            samples = [float(a.elapsed_time(b)) for a, b in markers]
            wall = float(sum(samples)) / max(frames, 1)
        else:
            for _ in range(frames):
                torch.cuda.synchronize()
                a = torch.cuda.Event(enable_timing=True)
                b = torch.cuda.Event(enable_timing=True)
                a.record()
                r(vc, faces, uvs, part_ids, normals)
                b.record()
                torch.cuda.synchronize()
                samples.append(float(a.elapsed_time(b)))
            wall_start = time.perf_counter()
            for _ in range(frames):
                r(vc, faces, uvs, part_ids, normals)
            torch.cuda.synchronize()
            wall = 1000.0 * (time.perf_counter() - wall_start) / max(frames, 1)
    else:
        samples = []
        wall_start = time.perf_counter()
        for _ in range(frames):
            t0 = time.perf_counter()
            r(vc, faces, uvs, part_ids, normals)
            samples.append(1000.0 * (time.perf_counter() - t0))
        wall = 1000.0 * (time.perf_counter() - wall_start) / max(frames, 1)
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "frames": int(frames),
        "warmup_iterations": int(count),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(arr.mean()),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "wall_median_ms": float(wall),
        "fps": float(1000.0 / max(wall, 1e-9)),
    }


def _bench_full(rt: MeshRuntime, weights: Sequence[float] | None, frames: int,
                warmup: int, warmup_seconds: float, mode: str = "sustained") -> dict[str, float]:
    is_cuda = rt.device.type == "cuda"
    start = time.perf_counter()
    count = 0
    while count < warmup or time.perf_counter() - start < warmup_seconds:
        rt.render(weights)
        count += 1
    if is_cuda:
        torch.cuda.synchronize()
        samples = []
        if mode == "sustained":
            markers = []
            for _ in range(frames):
                a = torch.cuda.Event(enable_timing=True)
                b = torch.cuda.Event(enable_timing=True)
                a.record()
                rt.render(weights)
                b.record()
                markers.append((a, b))
            torch.cuda.synchronize()
            samples = [float(a.elapsed_time(b)) for a, b in markers]
            wall = float(sum(samples)) / max(frames, 1)
        else:
            for _ in range(frames):
                torch.cuda.synchronize()
                a = torch.cuda.Event(enable_timing=True)
                b = torch.cuda.Event(enable_timing=True)
                a.record()
                rt.render(weights)
                b.record()
                torch.cuda.synchronize()
                samples.append(float(a.elapsed_time(b)))
            wall_start = time.perf_counter()
            for _ in range(frames):
                rt.render(weights)
            torch.cuda.synchronize()
            wall = 1000.0 * (time.perf_counter() - wall_start) / max(frames, 1)
    else:
        samples = []
        wall_start = time.perf_counter()
        for _ in range(frames):
            t0 = time.perf_counter()
            rt.render(weights)
            samples.append(1000.0 * (time.perf_counter() - t0))
        wall = 1000.0 * (time.perf_counter() - wall_start) / max(frames, 1)
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "frames": int(frames),
        "warmup_iterations": int(count),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(arr.mean()),
        "min_ms": float(arr.min()),
        "wall_median_ms": float(wall),
        "fps": float(1000.0 / max(wall, 1e-9)),
    }


def benchmark_resolution(mesh: dict[str, np.ndarray] | str | Path,
                         camera: dict[str, Any] | str | Path | None,
                         resolution: int, *,
                         frames: int = 120, warmup: int = 10,
                         warmup_seconds: float = 1.5,
                         aa: int = 2, device: str = "cuda",
                         weights: Sequence[float] | None = None,
                         blendshapes: str | Path | Mapping[str, Any] | None = None,
                         include_full: bool = True,
                         burn_seconds: float = 3.0,
                         cull_backfaces: bool = False,
                         mode: str = "sustained") -> dict[str, Any]:
    _burn_gpu(burn_seconds)
    t0 = time.perf_counter()
    rt = MeshRuntime(mesh, camera, resolution=resolution, device=device, aa=aa,
                     validate=False, blendshapes=blendshapes,
                     cull_backfaces=cull_backfaces)
    load_s = time.perf_counter() - t0
    vw = rt.pose_world(weights)
    vc = rt.to_camera(vw)
    raster = _bench_raster(rt, rt.faces, rt.uv_corner, rt.part_ids, rt.normal_corner, vc,
                           frames, warmup, warmup_seconds, mode=mode)
    full = _bench_full(rt, weights, frames, warmup, warmup_seconds, mode=mode) if include_full else None
    return {
        "resolution": resolution if resolution == rt.height == rt.width else [rt.height, rt.width],
        "aa": int(aa),
        "cull_backfaces": bool(cull_backfaces),
        "mode": mode,
        "device": str(rt.device),
        "torch": torch.__version__,
        "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() and rt.device.type == "cuda" else None),
        "vertices": rt.num_vertices,
        "faces": rt.num_faces,
        "load_s": round(load_s, 4),
        "rasterizer": raster,
        "full_frame": full,
    }


def run_benchmark(mesh: dict[str, np.ndarray] | str | Path,
                  camera: dict[str, Any] | str | Path | None,
                  resolutions: Sequence[int] = (256, 512), *,
                  frames: int = 120, warmup: int = 10,
                  warmup_seconds: float = 1.5, aa: int = 2,
                  device: str = "cuda",
                  weights: Sequence[float] | None = None,
                  blendshapes: str | Path | Mapping[str, Any] | None = None,
                  include_full: bool = True,
                  burn_seconds: float = 3.0,
                  cull_backfaces: bool = False,
                  mode: str = "sustained") -> dict[str, Any]:
    rows = []
    for res in resolutions:
        rows.append(benchmark_resolution(
            mesh, camera, int(res), frames=frames, warmup=warmup,
            warmup_seconds=warmup_seconds, aa=aa, device=device,
            weights=weights, blendshapes=blendshapes, include_full=include_full,
            burn_seconds=burn_seconds, cull_backfaces=cull_backfaces, mode=mode,
        ))
    return {
        "kind": "mesh_runtime_bench",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "resolutions": [int(v) for v in resolutions],
        "frames": int(frames),
        "aa": int(aa),
        "results": rows,
    }


def format_table(report: dict[str, Any]) -> str:
    header = f"{'res':>5} {'aa':>3} {'tris':>7} {'raster med':>11} {'raster p95':>11} {'full med':>10} {'fps':>7}"
    lines = [header, "-" * len(header)]
    for row in report["results"]:
        r = row["rasterizer"]
        f = row.get("full_frame") or {}
        lines.append(
            f"{row['resolution']!s:>5} {row['aa']:>3} {row['faces']:>7} "
            f"{r['median_ms']:>11.2f} {r['p95_ms']:>11.2f} "
            f"{f.get('median_ms', float('nan')):>10.2f} {r['fps']:>7.1f}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark the NRU mesh rasterizer")
    ap.add_argument("--mesh", type=Path, default=None, help="mesh.npz (verts/faces/uv/part/normals)")
    ap.add_argument("--camera", type=Path, default=None, help="camera.json (fx/fy/cx/cy or lens/sensor)")
    ap.add_argument("--blendshapes", type=Path, default=None, help="optional blendshapes.npz (K,N,3)")
    ap.add_argument("--synthetic", action="store_true", help="use a generated head-sized mesh")
    ap.add_argument("--resolutions", type=str, default="256,512")
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--warmup-seconds", type=float, default=1.5)
    ap.add_argument("--burn-seconds", type=float, default=3.0,
                    help="sustained GPU load before measuring (laptop clock ramp; 0 disables)")
    ap.add_argument("--aa", type=int, default=2)
    ap.add_argument("--cull", action="store_true", help="backface culling (closed meshes, outward normals)")
    ap.add_argument("--mode", choices=["sustained", "burst"], default="sustained",
                    help="sustained = queued frames, one sync (steady-state); burst = sync each frame")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--weights", type=str, default=None,
                    help="comma-separated 7D blendshape weights for the full-frame path")
    ap.add_argument("--no-full", action="store_true", help="skip pose+transform+raster")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.mesh is None or args.synthetic:
        mesh: dict[str, np.ndarray] | Path = synthetic_mesh(seed=args.seed)
        camera = args.camera
    else:
        mesh = args.mesh
        camera = args.camera
    weights = ([float(v) for v in args.weights.split(",")] if args.weights else None)
    resolutions = [int(v) for v in args.resolutions.split(",") if v.strip()]
    report = run_benchmark(
        mesh, camera, resolutions, frames=args.frames, warmup=args.warmup,
        warmup_seconds=args.warmup_seconds, aa=args.aa, device=args.device,
        weights=weights, blendshapes=args.blendshapes, include_full=not args.no_full,
        burn_seconds=args.burn_seconds, cull_backfaces=args.cull, mode=args.mode,
    )
    print(format_table(report))
    print()
    print(json.dumps(report, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
