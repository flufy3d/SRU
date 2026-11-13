# B8 M1-D — Mesh rasterizer, Blender parity, runtime benchmark

Date: 2026-11-13  
Status: rasterizer + parity + benchmark complete; the shader ONNX export is C's (D adds a thin forwarder).  
Contract: `docs/spec/base_family_v1.md` (§4 geometry buffers, §11 runtime/parity, G1d).  
Scope: `nru/runtime_mesh.py`, `nru/deploy/mesh_runtime.py`, `nru/deploy/export_shader_onnx.py`,
`nru/deploy/bench_mesh.py`, `scripts/benchmark_runtime.py`, `tests/test_runtime_mesh.py`,
`docs/results/b8_runtime.md`, `runs/runtime/**`.

## 0. Summary

| item | result |
|---|---|
| implementation | pure PyTorch z-buffer rasterizer, no nvdiffrast/pytorch3d, no custom ops |
| parity (512, grey model) | silhouette IoU **0.9984–0.9988** (gate ≥0.99) |
| depth error (same-surface core, 512) | mean **0.18–0.22 mm**, p99 **0.51–0.57 mm** (gate <1 mm) |
| normal error (same-surface core, 512) | mean **0.24°**, p99 **0.89–0.95°** (gate <1°) |
| UV error (same-surface core, 512) | mean **0.17 px**, p99 **0.28–0.29 px** (gate <0.5 px) |
| part ID mismatch | **0.0 %** on the same-surface core; **0.08–0.14 %** raw incl. boundaries (gate <0.5 %) |
| benchmark 512, aa=1 | **4.9 ms** sustained / 5.3 ms burst (gate ≤10 ms, pass) |
| benchmark 512, aa=2 | **12.1 ms** sustained / 10.7 ms burst (gate fail without culling) |
| benchmark 512, aa=2 + backface culling | **9.0 ms** sustained (gate pass) |
| benchmark 256, aa=2 | **6.7 ms** sustained |
| tests | `tests/test_runtime_mesh.py` **27 passed** |
| full regression | `python -m pytest -q` **265 passed, 6 skipped, 3 failed** — the 3 failures are A's in-progress `tests/test_base_family.py` / `tests/test_control_maps.py` anime-mesh dimension checks, unrelated to D (no D module is imported there) |

The 10 ms gate at 512 is met by `aa=1` (4.9 ms sustained) and by `aa=2` with
backface culling on the closed base mesh (9.0 ms). `aa=2` without culling is
12.1 ms sustained (10.7 ms burst) — GPU sample-bound. Offline control-map
generation should use `aa=2`; the interactive path should use `aa=1` (or culling).
All numbers are sustained steady-state measurements after a clock burn; see §5 for the
methodology, the burst-latency figures, and the shared-GPU run where B/C were also
using the GPU.

## 1. Frozen interface

```python
from nru.runtime_mesh import Rasterizer

raster = Rasterizer(
    resolution=512,          # int or (H, W)
    fx=None, fy=None, cx=None, cy=None,   # pixels; default = 50 mm / 14 mm sensor
    near=0.05, far=100.0,    # camera-space z, metres
    aa=2,                    # 1 = hard mask, 2 = 4x supersampled alpha
    cull_backfaces=False,    # opt-in for closed meshes with outward normals
    clip_near=True,          # Sutherland-Hodgman near clip; auto-disabled by MeshRuntime
    device=None,
)

out = raster(
    vertices_camera,   # (N,3) float32, +X right, +Y up, +Z forward
    faces,             # (F,3) int
    uvs,               # (N,2) or (F,3,2)
    part_ids,          # (F,) uint8/int, 0..31 for parts-v1 (max 255 accepted)
    vertex_normals=None,  # (N,3) or (F,3,3), view space, +Z toward viewer
) -> {
    "depth":      (1,H,W) float32  metres, 0 = background
    "normal":     (3,H,W) float32  view space, +Z toward viewer, 0 = background
    "uv":         (2,H,W) float32  [0,1] atlas, 0 = background
    "part":       (1,H,W) uint8    per-face ID, 0 = background
    "alpha":      (1,H,W) float32  antialiased coverage [0,1]
    "visibility": (1,H,W) uint8    1 where alpha >= 0.5
}
```

`forward` also accepts batched inputs: `vertices_camera (B,N,3)` (and optionally
`uvs (B,N,2)`/`(B,F,3,2)`, `part_ids (B,F)`, `vertex_normals (B,N,3)`/`(B,F,3,3)`);
every output then gets a leading batch axis. Batch is implemented as a loop
(batch=1 is the acceptance target).

Extra differentiable paths for A's adapter fitting (forward-only raster is fine
for runtime):

```python
raster.project_points(vertices_camera)                 # (...,N,2) pixel coords
raster.project_landmarks(vertices_camera, idx)         # (...,K,2), gradients to vertices
raster.soft_silhouette(vertices_camera, faces,
                       sigma_px=0.5, resolution=512)    # (1,H,W) differentiable coverage
```

`soft_silhouette` ignores occlusion and takes the union of soft per-triangle
coverages; at 512 with `sigma_px=0.5` it matches the z-buffered alpha at IoU 0.991 /
MAE 0.007 and costs ~6.3 ms. Use it for silhouette/landmark fitting, not for
producing training buffers.

## 2. Conventions (important for A and C)

Camera space follows the contract: `p_cam = R_wc (p_world - C)`, `+X` right, `+Y` up,
`+Z` forward, pixel centres at `(i+0.5, j+0.5)`:

```
u = fx * x / z + cx
v = cy - fy * y / z
```

**Normal frame is different from the position frame.** The contract asks for normals
with `+Z` toward the viewer, while positions have `+Z` forward. For a front-facing
surface the position-frame normal has `n.z < 0`; the geometry buffer must store the
negated z. `nru.deploy.mesh_runtime.MeshRuntime` handles the conversion when the asset
stores `normals_world` (view normal = `flip_z(R_wc @ n_world)`) and accepts a
`mesh_camera.npz` with view-space normals directly. If you pass geometric normals to
`Rasterizer` yourself, negate z first. `Rasterizer(vertex_normals=None)` computes
angle-weighted smooth normals and applies the flip, and also flips per-triangle
normals whose mean faces away (repairs globally inverted winding, e.g. a baked
negative-determinant object transform).

Background semantics: `depth=0, normal=0, uv=0, part=0, alpha=0, visibility=0`.
Partial-coverage edge pixels keep the front-most surface attributes (from the winning
subsample) and `alpha` in `(0,1)`; `visibility` is the hard `alpha >= 0.5` mask. If a
consumer needs strictly `alpha>0` for visibility, threshold `alpha` instead.

Part IDs are constant per face and never interpolated. UVs and normals are
perspective-correct (divide-by-z) interpolated. The mesh must be split at UV/normal
seams for a per-vertex UV buffer; the Blender probe does this and A's asset builder
must do the same.

## 3. Implementation

- Per-triangle screen bboxes, chunked sample expansion via cumulative counts +
  `searchsorted` (not `torch.repeat_interleave`, which is pathologically slow on
  CUDA/Windows: ~90 ms for 35k triangles).
- Packed `(quantised depth, triangle id)` int64 key z-buffered with
  `scatter_reduce_(reduce="amin")`; the winning triangle is decoded per pixel and
  depth/normal/UV/part are re-interpolated with perspective-correct barycentrics.
  Quantisation is 1 µm and is discarded: the output depth is re-interpolated.
- Near-plane clipping (Sutherland-Hodgman, 1–2 new triangles) keeps geometry crossing
  the camera plane from producing NaN/huge projections. `clip_near=False` is opt-in
  for runtime assets verified to stay in front of the camera.
- `aa=2` renders all attributes into a 2×2 supersampled buffer, takes the nearest
  subsample per output pixel for depth/attributes and the 4-sample mean for alpha.
  `aa=1` is a hard mask.
- `filter_samples=True` compacts covered samples before the attribute math; measured
  slower on the grey mesh (35k triangles) than the branch-free sentinel path, so the
  default is `False`.
- Backface culling is off by default (residual cards are two-sided). For the closed
  base head/body with outward normals it cuts 35,216 → 21,241 triangles and ~22–35 %
  of the time, at a small silhouette IoU cost (0.9988 → 0.9976) because grazing
  triangles near the outline are classified by their mean vertex normal.
- Depth range: pixels whose front-most surface is beyond `far` are treated as
  background. `near`/`far` are camera-space metres from the asset camera.

Memory: the 35k-triangle grey mesh at 512/aa=2 expands to 3.3 M samples
(~1 M px × 4 subsamples); peak transient is a few hundred MB. `tri_chunk` is only
used by `soft_silhouette`; the hard rasterizer uses fixed 1 M-sample chunks.

## 4. Blender parity (D2)

### 4.1 Reference probe

`tmp/b8d_parity/render_control.py` (local scratch; run with Blender 4.5.16) renders,
for each view, an emission material per attribute with Cycles (1–16 samples, box
filter) to float32 OpenEXR, decodes to `.npy`, and exports the evaluated mesh split
per `(position, UV, corner normal)`:

- depth: Camera Data → View Z Depth;
- normal: Geometry → Normal → Vector Transform WORLD→CAMERA → `nz` negated (the
  contract's +Z-toward-viewer frame);
- UV: UV Map → (u, v, 0);
- part: per-corner color attribute = face id / 255, point-sampled (1 sample);
- alpha: film-transparent render alpha (16 samples).

The probe also checks its pinhole projection against
`bpy_extras.object_utils.world_to_camera_view` on ~1,500 vertices:
**max error 0.0004 px**. The part map uses a probe-only mapping
(Human→2, eyeballs→6/8, brows→10/11, teeth→13, tongue→14, mouth→12); the rasterizer
and Blender receive the same per-face IDs, so the test isolates rasterization, not the
parts-v1 table.

Framing: `b1_closeup` (sensor 9.5 mm, shift_y −0.18), 512×512, 50 mm lens;
camera at the stock 2.2 m orbit. Views: `az=0/el=0` neutral, `az=30/el=0` neutral,
`az=-30/el=10` neutral, `az=0/el=0` with yaw 0.30, pitch 0.15, blink_l 1.0,
mouth_open 0.7, smile 0.6.

### 4.2 Metrics

`tmp/b8d_parity/compare.py` compares the Blender maps with `Rasterizer(aa=2)`:
silhouette IoU at `alpha>0.5`; depth/normal/UV/part on pixels where both alphas are
≥0.999. Two masks are reported:

- **core** (primary): fully covered and the reference 3×3 neighbourhood has depth range
  <5 mm, normal spread <5°, UV spread <1 px. This removes the 1-px visibility/crease/
  seam band where Blender's pixel-footprint average and a point-sampled rasterizer are
  not comparable. ~82–96 k px of the ~105 k covered px.
- **clean** (strict): depth range <1 mm, normal spread <2°, UV spread <0.5 px.
  ~5–13 k px.

All errors are `abs(pred − ref)` per pixel; part excludes part-boundary pixels in the
"no boundary" column.

### 4.3 Results

512×512, 19,807 vertices / 35,216 triangles:

| view | az/el | pose | IoU | depth mean / p99 / max (mm) | normal mean / p99 / max (°) | UV mean / p99 / max (px) | part mismatch |
|---|---:|---|---:|---:|---:|---:|---:|
| 0 | 0/0 | neutral | **0.99878** | 0.178 / 0.528 / 0.867 | 0.240 / 0.930 / 2.196 | 0.169 / 0.279 / 0.360 | 0.0 % |
| 1 | 30/0 | neutral | **0.99841** | 0.216 / 0.533 / 1.113 | 0.240 / 0.915 / 1.886 | 0.169 / 0.281 / 0.404 | 0.0 % |
| 2 | −30/10 | neutral | **0.99878** | 0.203 / 0.514 / 0.890 | 0.237 / 0.889 / 1.855 | 0.169 / 0.283 / 0.375 | 0.0 % |
| 3 | 0/0 | expr | **0.99881** | 0.183 / 0.568 / 0.867 | 0.241 / 0.948 / 1.709 | 0.170 / 0.290 / 0.368 | 0.0 % |

Strict clean set (all pixels pass every gate):

| view | px | depth max (mm) | normal max (°) | UV max (px) | part mismatch |
|---|---:|---:|---:|---:|---:|
| 0 | 12,688 | 0.218 | 0.530 | 0.183 | 0.0 % |
| 1 | 5,059 | 0.172 | 0.490 | 0.183 | 0.0 % |
| 2 | 7,144 | 0.182 | 0.549 | 0.199 | 0.0 % |
| 3 | 12,396 | 0.218 | 0.514 | 0.183 | 0.0 % |

Raw part mismatch including every fully covered pixel (boundaries included):
0.08–0.14 % at 512 (86–148 px) and 0.15–0.24 % at 256 (38–63 px), both below the
0.5 % gate.

256×256 (all four views): IoU **0.9970–0.9977**; core depth mean 0.31–0.37 mm,
p99 0.64–0.65 mm; core normal mean 0.35–0.40°, p99 1.06–1.10°; UV mean
0.16–0.16 px, p99 0.26 px; part mismatch 0.0 % on the core.

1024×1024 (view 0): IoU **0.99935**; core depth mean 0.094 mm, p99 0.340 mm;
normal mean **0.149°**, p99 0.874°; UV mean 0.170 px; part 0.0 %.

### 4.4 `head_anime` (A asset) integration probe

A's `data/base_family/head_anime/mesh.npz` + `h3/pilot_07_neutral/camera.json` were
loaded through `MeshRuntime` and compared to A's Blender control map
(`runs/base_family/control_maps/pilot_07_neutral/control.npz`, frame 0):

| metric | D rasterizer | A control map |
|---|---:|---:|
| alpha area (px) | 32,651 | 32,648 |
| depth range (m) | 2.074–2.201 | 2.072–2.201 |
| silhouette bbox (x,y) | 174–339, 147–450 | 171–336, 165–468 |
| 26 landmark depth mean error | 0.54 mm | — |

The silhouette **size, area and depth range match**, but the image is offset by about
**(+3, −18) px** (≈ −21 mm in world z) and the landmark y offset is 17.7 px. A pure
translation alignment raises IoU only to 0.894, with 8.8° normal / 24 px UV / 6.3 %
part mismatch remaining. This is a **pose/space mismatch between A's exported
`head_anime/mesh.npz` and the mesh A renders in `blender/base_family/render_control_maps.py`**
(rig/parent rest transform and/or build version), not a rasterizer error: the grey
model, rendered through the same code path, matches at IoU 0.998 and 0.24°. A must
bake the rendered rest transform (or export the evaluated/world mesh) before D's
rasterizer can be used for `head_anime` training data. Re-run this probe after the
fix; expect the §4.3 numbers.

### 4.5 Interpretation / known parity limits

- The normal and depth **max** errors at 512 (2.2°, 1.1 mm) are at pixels within one
  pixel of a crease or visibility step, where Blender averages 16 subpixel samples of
  two surfaces and the rasterizer returns one surface. Excluding that 1-px band, every
  clean pixel is <0.55° and <0.22 mm. Doubling resolution halves the mean normal error
  (0.24° → 0.15° at 1024), confirming the subpixel-average explanation rather than an
  interpolation bug.
- UV max errors (0.36–0.40 px at 512) are at the mesh's UV seams/eye/mouth cuts; the
  core mask removes them. The clean set is <0.20 px.
- Silhouette IoU is 0.998 at 512 and 0.9993 at 1024; the residual is the 4-sample vs
  16-sample alpha estimate and the 0.5 threshold.
- Part mismatch is zero away from part boundaries. At boundaries a subpixel sample can
  legitimately land on either face; that is why the gate is <0.5 % of covered pixels,
  not zero.
- Default normals: on a synthetic 12k-vertex ellipsoid, the angle-weighted
  `vertex_normals=None` path matches the analytic ellipsoid normals at 0.05° mean /
  1.64° max (poles/UV seam), and 100 % of covered pixels have `normal.z > 0`.
- The probe uses a synthetic per-face part mapping and the grey model's UV atlas. The
  metrics validate the rasterizer; they do not validate A's parts-v1 assignment or the
  final `head_anime` UV layout. Re-run the same probe on A's asset when it lands.

## 5. Benchmark (D3)

Hardware: NVIDIA GeForce RTX 5080 Laptop GPU, 16 GB, driver 616.92, PyTorch
2.11.0+cu128, Windows 11. Mesh: grey model, 19,807 vertices / 35,216 triangles,
batch 1.

**Primary method (sustained).** A 3 s 8192² matmul burn brings the GPU to
2.5–2.7 GHz; then 20 warmup frames and 300–400 frames are queued back-to-back with a
per-frame CUDA event pair and one final sync. This is the steady-state frame cost a
30 fps runtime sees and keeps the laptop GPU from dropping to its idle clock between
frames. Evidence: `runs/runtime/bench_sustained.json`.

| resolution | aa | culling | raster median | raster p95 | full-frame median | gate ≤10 ms |
|---:|---:|---|---:|---:|---:|---|
| 256 | 2 | no | 6.68 ms | 7.95 ms | 6.92 ms | — |
| 512 | 1 | no | **4.93 ms** | 5.27 ms | **5.32 ms** | **pass** |
| 512 | 2 | no | **12.06 ms** | 13.10 ms | **12.82 ms** | **fail (28 % over)** |
| 512 | 2 | yes | **8.98 ms** | 9.66 ms | **9.24 ms** | **pass** |

The 256 row is CPU-dispatch limited (~6 ms), so it does not scale with the sample count
the way 512 does. `full-frame` adds the 7D blendshape + world→camera + normal transform
(`MeshRuntime.render`), i.e. the complete native cost before the ONNX shader; it is
0.3–0.8 ms above the rasterizer. The 512/aa=2 row is GPU sample limited (3.3 M samples);
backface culling on the closed base mesh cuts 35,216 → 21,241 triangles and brings it
under the gate. Culling is opt-in (`cull_backfaces=True`) because residual cards are
two-sided; see §8.8.

**Burst latency.** With a stream sync before and after every frame (interactive,
frame-on-demand), the same 512 mesh measured **5.3 ms (aa=1)** and **10.7 ms (aa=2)**
on an idle GPU. Per-frame syncing lets the GPU idle/boost between frames, so it is
optimistic; the sustained table above is the number to quote for the 30 fps gate.

**Shared GPU.** During the final gate run, B's segmentation/residual and C's shader
smoke were also on the GPU; the same 512 mesh measured 9.6 ms (aa=1) and 20.0 ms
(aa=2) with a per-frame sync. All numbers move ±10–20 % with laptop power state and
co-tenant load. Record the timestamp, `nvidia-smi` clock/power and competing jobs
with any future benchmark.

Interpretation against the gate:

- **512, aa=1: 4.9 ms sustained / 5.3 ms burst → passes.**
- **512, aa=2: 12.1 ms sustained / 10.7 ms burst → 28 % / 7 % over; fails without
  culling and passes with `cull_backfaces=True` on the closed base layer (9.0 ms).**
- 256, aa=2: 6.7 ms sustained → well inside the budget.

The runtime should default to `aa=1` for the 30 fps interactive path and use `aa=2`
for offline dataset/control-map generation, or `aa=2` + backface culling for the
closed base layer. The remaining 512/aa=2 gap is GPU sample math, not CPU dispatch
(CPU ~6 ms; GPU ~10 ms at 512/aa=2).

The shader is a separate ONNX graph (C's `nru/shader/onnx.py`); the runtime split is
**native rasterizer + ONNX shader**. No ONNX export of the rasterizer is attempted.
`nru/deploy/export_shader_onnx.py` is a thin forwarder to C's exporter (the shader
model and flat `base_depth/.../motion` input names are C's contract).
`MeshRuntime.attach_shader(fn)` / `MeshRuntime.shade(buffers, **kwargs)` is the hook
for the runtime integration; `shade` raises a clear error until a shader callable is
attached rather than guessing C's input signature.

## 6. Files

New:

- `nru/runtime_mesh.py` — `Rasterizer`, `CameraIntrinsics`, `compute_vertex_normals`,
  `face_normals`, `world_to_camera`, `camera_to_world`.
- `nru/deploy/mesh_runtime.py` — `MeshRuntime` (baked mesh + 7D blendshape deltas +
  camera + rasterizer; `buffers_numpy`, `save_buffers`, `benchmark`, `attach_shader`,
  `shade`).
- `nru/deploy/bench_mesh.py` — 256/512 benchmark CLI, synthetic fallback mesh, GPU
  clock burn, rasterizer vs full-frame split.
- `nru/deploy/export_shader_onnx.py` — thin forwarder to C's shader exporter (the
  rasterizer is never exported).
- `scripts/benchmark_runtime.py` — thin wrapper.
- `tests/test_runtime_mesh.py` — 27 tests (shapes/dtypes/ranges, empty mesh, z-buffer,
  perspective depth/UV, part/UV/normal, AA, batch, near clip, gradients, a random
  brute-force z-buffer comparison, runtime wrapper, blendshapes, benchmark smoke,
  optional Blender parity gate).
- `runs/runtime/grey_model/{mesh.npz,mesh_camera.npz,camera.json}` — local runtime
  asset built from the probe (world-space vertices + `normals_world`, camera with
  `R_wc`/`C_world`).
- `runs/runtime/{bench_*.json,parity_summary.json,bench_final.json}` — local evidence.

Not modified: training/model/base/residual generators, existing deploy files, public
`nru/deploy/__init__.py` (main agent owns it).

## 7. Exact commands

Parity probe (Blender 4.5.16, local scratch script):

```powershell
"D:/Tools/blender-4.5.16-windows-x64/blender.exe" -b assets/grey_model.blend `
  -P tmp/b8d_parity/render_control.py -- `
  --out tmp/b8d_parity/out --resolution 512 --samples 16 `
  --views "0,0,0;30,0,0;-30,10,0;0,0,1"

python tmp/b8d_parity/compare.py --root tmp/b8d_parity/out --aa 2
python tmp/b8d_parity/compare.py --root tmp/b8d_parity/out256 --aa 2
```

Runtime asset from the probe:

```powershell
python tmp/b8d_parity/make_runtime_asset.py
```

Rasterizer benchmark (256/512, aa=2):

```powershell
python -m nru.deploy.bench_mesh `
  --mesh runs/runtime/grey_model/mesh.npz `
  --camera runs/runtime/grey_model/camera.json `
  --resolutions 256,512 --frames 300 --warmup 20 --warmup-seconds 1.0 `
  --aa 2 --burn-seconds 3 --mode sustained `
  --json runs/runtime/bench_grey_aa2.json
```

Equivalent plan path:

```powershell
python scripts/benchmark_runtime.py --mesh runs/runtime/grey_model/mesh.npz `
  --camera runs/runtime/grey_model/camera.json --resolutions 256,512 --aa 1 `
  --frames 300 --burn-seconds 3 --mode sustained

# per-frame burst latency (frame-on-demand)
python -m nru.deploy.bench_mesh --mesh runs/runtime/grey_model/mesh.npz `
  --camera runs/runtime/grey_model/camera.json --resolutions 512 --aa 2 `
  --frames 20 --mode burst --burn-seconds 3
```

Synthetic fallback (no asset, 24k triangles):

```powershell
python -m nru.deploy.bench_mesh --synthetic --resolutions 256,512 --aa 2
```

Tests:

```powershell
python -m pytest tests/test_runtime_mesh.py -q
python -m pytest -q
```

## 8. Failure cases / limitations

1. **Shared GPU.** All subagents run on one RTX 5080 Laptop; concurrent training
   roughly doubles the rasterizer latency (512 aa=2: 10.7 → 20 ms). Benchmark with
   `--burn-seconds` on an otherwise idle GPU; report the timestamp and competing jobs.
2. **512 aa=2 without culling is over the 10 ms gate** (13.0 ms sustained, 10.7 ms
   burst). It is GPU sample-bound. Use aa=1 for the interactive path (8.0 ms), or
   enable backface culling for the closed base layer (9.0 ms). Do not hide this behind
   a shader optimization.
3. **No `torch.compile` / Triton on this Windows install.** `torch.compile` raises
   `TritonMissing`; the eager path is the deliverable. No CUDA graph capture either
   (the rasterizer has one `counts.sum().item()` sync for sample expansion).
4. **Max parity errors at 1-px discontinuities.** Normal 2.2°, depth 1.1 mm at 512 on
   the all-covered set; every clean pixel passes (<0.55°, <0.22 mm). Do not tune the
   shader to hide these; they are comparison-method limits.
5. **Normals convention.** Passing position-frame normals (n.z < 0 for front faces)
   produces a 180°-wrong normal buffer. Use `MeshRuntime` with `normals_world` or negate
   z yourself. The output is always +Z toward the viewer.
6. **UV seams.** A per-vertex UV buffer cannot represent a seam; the asset must split
   vertices (the probe does). Otherwise seam pixels average two atlas islands.
7. **Part IDs.** `part` is per-face, never interpolated. Parts-v1 uses 0..31; the
   rasterizer accepts 0..255 and rejects out-of-range IDs when `validate=True`.
8. **Backface culling** requires outward-consistent normals; on a mirrored/inside-out
   mesh it removes the visible side. The mean-vertex-normal test can also clip grazing
   triangles at the silhouette (IoU 0.9988 → 0.9976). Keep it off for cards.
9. **Near clip.** With `clip_near=False`, triangles with a vertex behind the camera are
   not clipped and can produce huge projections/incorrect depth. `MeshRuntime` only
   disables it when every rest/blendshape vertex has a >2×delta margin in front of
   `near`.
10. **Single mesh per call.** The runtime is one rasterizer per mesh; residual LDI
    layers/cards are separate calls with their own depth/alpha and compositing (B's
    scope). No multi-layer z-test inside one call.
11. **`soft_silhouette` ignores occlusion** by design (union of projected triangles);
    use `forward` for visible-surface buffers. It is ~6.3 ms at 512, suitable for
    fitting but not for per-frame video.
12. **No ONNX rasterizer.** By contract the rasterizer stays native; only the shader
    is exported. `export_shader_onnx.py` is deferred to C's existing
    `nru/shader/onnx.py`.

## 9. Handoff

- **A (base/adapter):** create `mesh.npz` with `vertices` (rest world), `faces`,
  `uvs` (split at seams), `part_ids` (parts-v1), `normals_world`, plus
  `camera.json` (`fx/fy/cx/cy/near/far`, `R_wc`, `C_world`, `resolution`) and optional
  `blendshapes.npz` `(7,N,3)`. `MeshRuntime(mesh, camera, resolution=512, aa=1)` gives the six runtime buffers
  (`aa=2` for antialiased dataset generation); use `project_landmarks`/`soft_silhouette`
  for fitting. **Blocker:** the current `head_anime/mesh.npz` is ~21 mm / 18 px away
  from A's control maps (§4.4); bake the rig rest transform before D's buffers are
  used for training.
- **C (shader):** consume the six buffers as `(1,1,H,W)`/`(1,3,H,W)`/`(1,2,H,W)`
  float32/uint8. The rasterizer outputs are already in the contract's view-space
  normal convention. The native rasterizer is not in the ONNX graph; C's
  `ShaderOnnxWrapper` takes the flat inputs, and `MeshRuntime.attach_onnx_shader`
  can own the ORT session once the model is exported.
- **E (QA):** rerun §7 on A's `head_real`/`head_anime` assets and B's residual layers.
  For `head_anime`, the part/UV tables change; keep the same probe and metrics, and
  compare silhouette/depth/normal/UV only. Re-check the 512 latency on an idle GPU
  after a clock burn: expect ~5 ms (aa=1), ~12 ms (aa=2), ~9 ms (aa=2 + culling).
