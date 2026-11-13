# M1 Brief D — Mesh rasterizer + runtime benchmark

## Mission

Build the PyTorch mesh rasterizer used by training, base-adapter fitting and the
desktop runtime benchmark. It must match Blender control maps closely enough to
train the shader on rasterizer outputs.

Read first:
- `docs/spec/base_family_v1.md` (geometry buffers, runtime, parity)
- `docs/results/b8_m0_review.md`
- `blender/nru_regions.py` (projection convention)
- `blender/render_orbit.py` / `render_frame.py` (Blender reference)

## Writable scope

Only:
- `nru/runtime_mesh.py` (new)
- `nru/deploy/mesh_runtime.py` (new)
- `nru/deploy/export_shader_onnx.py` (new, may be deferred)
- `nru/deploy/bench_mesh.py` (new)
- `scripts/benchmark_runtime.py`
- `tests/test_runtime_mesh.py`
- `docs/results/b8_runtime.md`
- `runs/runtime/**`

Do not modify training, model, base/residual generators, existing deploy files
except adding new modules. Public `nru/deploy/__init__.py` changes go through the
main agent.

## Task D1 — rasterizer

Interface (freeze for A/C):

```python
Rasterizer(resolution=512)
forward(
    vertices_camera,   # (N,3) camera space, +Z forward
    faces,             # (F,3) int
    uvs,               # (N,2) or (F,3,2)
    part_ids,          # (F,) uint8
    vertex_normals=None,
) -> {
    "depth": (1,H,W),
    "normal": (3,H,W),  # view space, +Z toward viewer
    "uv": (2,H,W),
    "part": (1,H,W),    # uint8
    "alpha": (1,H,W),
    "visibility": (1,H,W),
}
```

Implementation:
- pure PyTorch, no nvdiffrast/pytorch3d;
- z-buffer, per-triangle bounding box, barycentric interpolation;
- antialiased alpha (at least 1 sample; optional 2x2);
- per-face part ID, smooth vertex normals where available;
- batch support if cheap; batch=1 is the acceptance target;
- forward-only is acceptable for runtime; provide a differentiable silhouette
  path or projected-landmark path for A's adapter fitting if feasible.

## Task D2 — parity with Blender

Render a few frames with Blender (use existing `blender/render_orbit.py` or a
small tmp probe) and compare:
- silhouette IoU >= 0.99;
- depth abs error < 1e-3 m (on overlapping pixels);
- normal angle error < 1 deg;
- UV error < 0.5 px;
- part ID mismatch < 0.5% of covered pixels.

Use the grey model first; later repeat with `head_anime` from A.

## Task D3 — benchmark / ONNX

- 256/512, batch 1, RTX 5080: forward time median/p95, rasterizer vs shader
  split if shader is available.
- Target: 512 rasterizer <=10 ms; report actual.
- Prepare `nru/deploy/bench_mesh.py` and `scripts/benchmark_runtime.py`.
- ONNX export of the shader is C's model; D may provide the wrapper/exporter
  once C's model exists. Do not export the rasterizer itself; document the
  native rasterizer + ONNX shader split.

## Tests / docs

- `tests/test_runtime_mesh.py`: shapes/dtypes/ranges, empty mesh, z-buffer
  correctness on a cube, part/uv interpolation, benchmark smoke.
- `docs/results/b8_runtime.md`: parity table, benchmark table, failure cases,
  exact commands.

## Report

Report files changed, parity metrics, benchmark numbers, and the frozen
`Rasterizer` interface. If parity fails, report where (silhouette/depth/normal/
UV/part) and the likely cause; do not tune the shader to hide rasterizer errors.
