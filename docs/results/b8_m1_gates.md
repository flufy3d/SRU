# B8 M1 Gate Matrix

Date: 2026-11-13  
Contract: `docs/spec/base_family_v1.md`  
Status: active; subagents A/B/C/D running.

Every gate must report: exact command, raw metrics, contact sheet path, failure
cases. The main agent re-runs the command and recomputes metrics from saved
arrays; a subagent summary alone is not accepted.

## G1 — Base Family geometry

| item | threshold | evidence |
|---|---|---|
| `head_anime` side profile | **visual pass required**: no human nose/chin, no flat eye decal at 60–90°, anime-scale eye opening, readable cheek/jaw/chin/mouth; heuristic metrics alone do not pass | front/30/60/90 renders + H3 side-by-side |
| head/face silhouette IoU vs H3 | >= 0.95 | `nru/evaluate_geometry.py` |
| 2D landmark RMSE @512 | <= 5 px | landmark arrays |
| part mask IoU (base) | >= 0.85 | part maps |
| 7D blend directions | blink L/R, jaw open, smile correct | 7D sweep contact sheet |
| topology | no visible eyelid tearing/self-intersection | renders + mesh check |

Fail action: revise `head_anime` (smooth/corrective, procedural, or verified CC0
template); do not start shader training.

## G1a — Per-character adapter

| item | threshold | evidence |
|---|---|---|
| neutral landmark RMSE | <= 5 px @512 | neutral frame |
| side silhouette IoU | >= 0.90 | 3/4 + side frames |
| eye/mouth scale vs B1 | within 10% | measurement table |
| identity/expression offsets | finite, no exploded vertices | mesh stats |
| 7D labels | monotonic/consistent; blink audit reported | label curves + F1 |

Fail action: add free-form residual or improve branch selection; do not bake a
bad adapter.

## G1r — Residual layers

| item | threshold | evidence |
|---|---|---|
| hair/ear-fin/headband mask IoU | >= 0.80 | automatic part masks |
| face occlusion false positive | < 5% | turn frames |
| layer inversion @ ±30° | 0 (or <1% pixels) | LDI depth/alpha |
| anchors | all vertices weighted; no unweighted layer | anchor report |
| seam/double-face | none visible in 20 turn frames | contact sheet |

Fail action: fix layer depth/alpha/order or anchors; do not train shader on
broken geometry.

## G1s — Fully automatic segmentation

| item | threshold | evidence |
|---|---|---|
| adjacent-frame pose-warped IoU | >= 0.90 | per-clip metric |
| left-right symmetry | >= 0.85 | mirror IoU |
| edge alignment | qualitative + boundary score | contact sheet |
| coverage agreement with selfie/face/head boxes | >= 0.90 | per-part table |
| re-projection consistency | >= 0.85 | turn clip |
| manual mask dependency | zero | grep/audit |

Fail action: replace the automatic model (anime segmentation / SAM automatic
masks); never fall back to human masks.

## G1d — Rasterizer parity

| item | threshold | evidence |
|---|---|---|
| silhouette IoU vs Blender | >= 0.99 | parity frames |
| depth MAE | < 1e-3 m | overlapping pixels |
| normal angle error | < 1 deg | overlapping pixels |
| UV error | < 0.5 px | overlapping pixels |
| part mismatch | < 0.5% covered pixels | part maps |
| 512 forward time | <= 10 ms target | benchmark table |

Fail action: fix rasterizer; do not tune shader to hide rasterizer errors.

## G1c — Shader skeleton

| item | threshold | evidence |
|---|---|---|
| params | backbone <=2M, adapter <=0.5M | model summary |
| MACs @512 | <=1.0 GMAC/frame | measured/estimated |
| I/O | contract shapes/dtypes/ranges | tests |
| smoke loss | decreases over 100–500 steps | loss curve |
| gradients | finite; geometry frozen | tests |
| op constraints | no attention/BatchNorm; ONNX-friendly | graph audit |

Fail action: simplify architecture or report actual budget; do not silently
exceed.

## G1i — Integration (M1 exit)

| item | threshold | evidence |
|---|---|---|
| base + residual + shader | runs on 10 heldout frames | contact sheet |
| neutral consistency | std <= 0.02 | 7D controls |
| cross-talk | <= 0.1 normalized | 7D response matrix |
| flicker | 0.6–1.2x target | temporal metrics |
| no double face / hair smear | visual pass on 20 turn frames | contact sheet |
| runtime | rasterizer + shader measured separately | benchmark |

Fail action: document the failing component and return to the corresponding
gate; do not proceed to M2.

## Evidence layout

```text
runs/b8_m1/
  geometry/        # base family renders, silhouettes, landmarks
  adapter/         # neutral/side, 7D sweeps
  residual/        # layers, anchors, occlusion
  segmentation/    # masks, stability, symmetry
  rasterizer/      # parity, benchmark
  shader/          # smoke curves, params/MACs
  integration/     # heldout contact sheets, metrics
```

Each `metrics.json` must include the command, git commit/working tree state,
input hashes, and raw per-frame values where applicable.
