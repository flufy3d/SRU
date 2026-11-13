# Phase B v2 — Base Family + Per-character Adapter + Conditional Shader

Version: `1.0.0-draft`  
Date: 2026-11-13  
Status: M0 contract draft; freeze after M0 gate.  
Supersedes: earlier `morphable-base-first` draft. The decisions below are locked
by the project owner on 2026-11-13.

## 0. Locked decisions

| Item | Decision |
|---|---|
| Shared base | **Base Family**: `head_real` (MPFB realistic) + `head_anime` (generic anime), shared body/rig/control/shader |
| Per-character asset | includes **identity adapter + 7D expression offsets**, not only hair/clothes |
| Phase-1 control | **7D**: `head_yaw, head_pitch, head_roll, eye_blink_l, eye_blink_r, mouth_open, mouth_smile` |
| H3 data | 4 new clips: `turn_pitch`, `heldout`, `expr`, `neutral`; `heldout` is clip-level validation |
| Part masks | **fully automatic**; no human part-mask annotation |
| Background | character layer first; static image / legacy 2D scene allowed |
| Acceptance | as proposed in M0 review: geometry IoU/landmark, side-face appearance, 7D control, 512 desktop 30fps |

The goal is a general base that supports both realistic humans and stylized
anime characters. `head_anime` is a **shared branch**, not a per-character mesh.
Per-character identity is a small adapter fitted algorithmically and baked into
the character mesh at asset-build time.

## 1. Scope

In scope (phase 1):
- Head-and-shoulders bust.
- 7D control, fixed camera first, then small camera parallax (M5 optional).
- Base Family geometry/control/part/depth/normal/UV compilation.
- Per-character residual: hair, ear fins, headband, clothes, accessories.
- Conditional neural shader with shared backbone and per-character appearance
  adapter/neural texture.
- Desktop GPU 512 real-time target (30fps order); ONNX shader export.

Out of scope (phase 1):
- 360° / back-view ground truth.
- 3DGS as a runtime representation.
- Full 52-ARKit validation (the interface stays, but only 7D is accepted).
- Full aquarium background reconstruction.
- Real-time iGPU 512 30fps guarantee.

## 2. Base Family

### 2.1 Branches

```text
Base Family v1
  shared:
    body / neck / shoulders
    rig (MPFB default + optional hair bones)
    bone naming, rest transforms, skinning convention
    part ID table, UV convention, control semantics
    shader backbone, neural-texture prior
  branches:
    head_real  : MPFB realistic head, 52 ARKit shape keys
    head_anime : generic anime head, 7D-compatible blink/mouth/smile
```

`head_anime` v1 is a **separate generic anime head mesh**, not a pure MPFB
morph preset. The M0 feasibility probe (`tmp/m0_anime_morph/views/`) applied a
strong region-based anime morph to the MPFB head; it produced lip/nose creases,
eyelid artifacts and still read as a human skull. The MPFB morph preset is kept
only as an initialization/diagnostic.

**Template/fallback:** `head_anime_vita` — a closed anime head built from the
verified **CC0** `Vita.vrm` (Face + Body skull, 5,988 verts / 10,014 tris), with
MPFB-compatible weights and 7D blendshapes (`blink_l`, `blink_r`, `jaw_open`,
`smile`). Source/license/hash are recorded in the asset metadata and
`docs/results/b8_vita_cc0.md`. The procedural A v2 head remains a fallback.

**Current identity candidate:** a **per-character H3 head mesh** for Mingyue.
Vita's topology cannot represent Mingyue's eye aperture/lower face (identity
fit: 6.59 px RMSE / 0.833 silhouette IoU, visual distortion). The shared
Base Family still provides body/bust, MPFB rig, 7D control, expression-adapter
framework, shader and runtime; the per-character head is the identity shape
basis. Plan/evidence: `docs/results/b8_h3_head_plan.md`. The body/rig/control/
shader contract does not change.

### 2.2 Branch selection

Branch selection is automatic:

1. Style prior from the reference image (realistic vs anime) if a classifier is
   available.
2. Otherwise, fit both branches to the neutral/reference frame and the first
   N H3 frames; choose the branch with the better combined
   silhouette-IoU + landmark-RMSE score.
3. The selected `head_id` is stored in the character asset and never changes
   silently at runtime.

### 2.3 What is per-character vs shared

| Component | Shared | Per-character |
|---|---|---|
| Head topology / rig / UV / part IDs | yes (per branch) | no |
| 52 ARKit or 7D blendshape semantics | yes (per branch) | no |
| Identity shape basis | yes (per branch) | coefficients + optional residual |
| 7D expression offsets | no | yes (small) |
| Hair / ear fins / headband / clothes | no | yes (residual layers) |
| Shader backbone | yes | no |
| Appearance adapter / style code / neural texture | no | yes |
| Runtime mesh | no | baked from branch + adapter |

### 2.4 Bake step

At character-asset build time:

```text
branch mesh
  + identity coefficients c_id
  + optional free-form residual r_id
  + 7D expression offsets e_7
  -> baked character mesh + baked 7D blendshapes
```

Runtime never evaluates the identity basis; it only applies skinning and up to
7 blendshape weights. This keeps the runtime independent of the base-family
complexity.

## 3. Coordinates, camera, and 7D control

### 3.1 World

- Right-handed; `+X` = character's left (viewer's right in a frontal image),
  `+Y` = behind the character (character faces `-Y`), `+Z` = up. Units: metres.
- Rest pose: 7D control zero, neutral expression, rig rest pose.

### 3.2 Camera

`p_cam = R_wc (p_world - C)`, camera `+X` right, `+Y` up, `+Z` forward.
Image `u` right, `v` down, origin top-left; pixel centres at `(i+0.5, j+0.5)`.

```text
u = fx * x / z + cx
v = cy - fy * y / z
fx = fy = lens_mm / sensor_width_mm * W
cx = W * (0.5 + shift_x)
cy = H * (0.5 - shift_y)
```

Store `R_wc`, `t_wc`, `fx/fy/cx/cy`, `near/far`, resolution, lens/sensor/shift,
and the raw Blender `world_to_camera` for audit.

Normals in geometry buffers are **view-space, +Z toward the viewer**; visible
front-facing surfaces satisfy `normal.z > 0`.

### 3.3 7D control

| # | name | range | scale / note |
|---:|---|---|---|
| 0 | `head_yaw` | -1..1 | x30 deg; + = character turns to its right (viewer left) |
| 1 | `head_pitch` | -1..1 | x20 deg; + = look up |
| 2 | `head_roll` | -1..1 | x20 deg; + = head top tilts to character's right |
| 3 | `eye_blink_l` | 0..1 | character's left eye (viewer right) |
| 4 | `eye_blink_r` | 0..1 | character's right eye (viewer left) |
| 5 | `mouth_open` | 0..1 | jaw open |
| 6 | `mouth_smile` | 0..1 | smile |

The legacy 18D Motion State remains the external input/interchange format.
`control7` is the phase-1 supervised subset. The base may support all 18D, but
only 7D is validated.

Sign convention follows `docs/results/p1_blender.md` and is tested by rendering
`+/-yaw`, `+/-pitch`, `+/-roll` and checking nose/ear/background displacement.
H3 camera dimensions stay 0; a per-clip `camera_fit` (scale/translation) and an
optional per-frame `head_offset_xyz` nuisance are stored in metadata.

### 3.4 Blink labels

Per-eye blink is the least reliable H3 label. The pipeline must:

1. Train/fit blink events with an explicit per-eye event head or thresholded
   regression.
2. Run a 30–50 frame human audit of blink events (`blink_l`, `blink_r`,
   both/neither) and report per-eye F1 at the calibrated threshold.
3. If per-eye blink is not reliable, report the failure and keep the 7D
   interface with a documented synchronized-blink fallback for training.
   Do not silently claim per-eye accuracy.

## 4. Geometry buffers

| name | shape | disk dtype | range | definition |
|---|---|---|---|---|
| `depth` | `(1,H,W)` | float16 | metres, 0 = background | camera-space forward `z` of the front-most base surface |
| `normal` | `(3,H,W)` | float16 | unit, 0 = background | view-space normal, `+Z` toward viewer |
| `uv` | `(2,H,W)` | float16 | [0,1], 0 = background | per-part UV atlas; seam triangles split |
| `part` | `(1,H,W)` | uint8 | 0..31 | visible part ID, constant per face |
| `alpha` | `(1,H,W)` | float16 | [0,1] | base coverage (antialiased) |
| `visibility` | `(1,H,W)` | uint8 | 0/1 | front-most visible surface flag |
| `landmark` | `(K,3)` | float16 | x,y in [0,1], z in metres; confidence | **K=26 for `base-family-v1`** (`anime26` named landmarks, A's v2 maps); MediaPipe-478 retarget is a later upgrade. Mapping stored in asset. |

Rules:
- Resolution: training 512; LOD 256/128. Runtime 512/256.
- No per-frame min-max normalization. Depth in metres; shader normalizes with
  fixed near/far if needed.
- Background: `depth=0, normal=0, uv=0, part=0, alpha=0, visibility=0`.
- `part` is per-face, not interpolated. `normal` uses smooth vertex normals
  where applicable; flat normals for cards.
- On-disk per clip: `control.npz` with `(T,...)` arrays and `meta.json`.
- A1 training uses an on-the-fly PyTorch rasterizer; Blender control maps are
  used for H3, orbit validation and parity checks. This avoids a 50GB+ control
  cache and closes the train/runtime gap.

## 5. Part IDs (`parts-v1`)

| ID | name | owner |
|---:|---|---|
| 0 | `background` | scene |
| 1 | `body_skin` | base |
| 2 | `face_skin` | base |
| 3 | `scalp` | base |
| 4/5 | `ear_base_L/R` | base |
| 6/8 | `eye_white_L/R` | base |
| 7/9 | `eye_iris_L/R` | base |
| 10/11 | `brow_L/R` | base |
| 12 | `mouth_inner` | base |
| 13 | `teeth` | base |
| 14 | `tongue` | base |
| 15 | `hair_back` | residual |
| 16 | `hair_front` | residual |
| 17/18 | `hair_side_L/R` | residual |
| 19/20 | `hair_tail_L/R` | residual |
| 21/22 | `ear_fin_L/R` | residual |
| 23 | `headband` | residual |
| 24 | `headband_trim` | residual |
| 25 | `clothes` | residual |
| 26 | `clothes_trim` | residual |
| 27 | `accessory` | residual |
| 28–31 | reserved | — |

`parts-v1.json` is the single source of truth for IDs, names and debug colours.
Part embedding table: `32 x 16`.

## 6. Per-character asset

```text
character_asset/
  manifest.json
  base/
    head_id                 # real | anime
    mesh.npz                # baked character mesh: verts/faces/uv/part/weights
    blendshapes.npz         # 7D (or 52) baked deltas
    rig.json
    base_adapter.npz
  residual/
    residual.npz            # layers/cards/shells/anchors
    alpha_atlas/
  neural/
    shader.onnx
    style_code.npy
    adapter.npz
    neural_texture.npz
  metadata/
    camera.json
    parts.json
    lod.json
    supported_controls.json
```

`base_adapter.npz`:

| field | shape | note |
|---|---|---|
| `identity_coeff` | `(K,)` | coefficients in the branch identity basis |
| `identity_residual` | `(N,3)` float16 | optional free-form residual, rest world |
| `expression_offsets` | `(7,N,3)` float16 | per-character 7D expression corrections |
| `eye_scale_L/R` | `(3,)` | eyeball scale |
| `eye_offset_L/R` | `(3,)` | eyeball offset |
| `fit_meta` | JSON | silhouette IoU, landmark RMSE, frames, branch score, hashes |

`supported_controls.json` declares the validated 7D set. Runtime clamps or
ignores unsupported legacy 18D dims.

## 7. Residual format (`residual-v1`)

Phase 1 uses **cards + shells**, not 3DGS runtime.

| limit | value |
|---|---:|
| max layers | 8 |
| max cards per layer | 64 |
| max vertices per layer | 20k |
| LDI depth layers K | 4 |
| 3DGS reserved (not phase 1) | 8192 |

Each layer stores:

| field | definition |
|---|---|
| `layer_id` | e.g. `L00_hair_back` |
| `part_id` | 15–27 |
| `render_order` | back-to-front |
| `depth_offset` | metres; bias for cards/shells |
| `thickness` | shell thickness / card curvature |
| `mesh` | rest-world verts `(N,3)`, faces `(F,3)`, UV `(N,2)`, bone weights |
| `alpha_map` | 8-bit alpha atlas, 256/512 |
| `feature_map` | optional `C x H x W` float16 |
| `anchor` | rigid bone or skinned weights |
| `blend_mode` | `alpha_over` / `opaque` |

Anchors: hair/ear fins/headband to `head`; clothes to chest/spine; optional hair
bones for secondary motion. Compositing is depth-ordered: base first, residual
layers back-to-front with depth test + alpha over. No 2D “paint face then hair
then face” ordering.

### 7.1 Production candidate: Canonical LDI (CLDA)

Hand-authored cards/shells remain supported as diagnostic/fallback, but the
production per-character residual candidate is a **Canonical Layered Depth
Avatar**:

- Build one canonical asset in neutral Vita head/chest space from the H3 frames,
  A's camera/7D control, and B's automatic part masks.
- Four canonical layers: `hair_back`, `body_clothes` (neck/chest skin + clothes),
  `hair_front` (bangs + side locks), `accessories` (ear fins/headband/bow).
- Each layer stores canonical `rgba`, `depth`, `normal`, `part`, `alpha`,
  `confidence`; depth is a fused layer depth field (base depth + multi-view
  plane sweep), not per-card offsets.
- Runtime warps the canonical layers by the 7D head pose, projects with the
  shared camera, and renders front-to-back into the existing K=4 LDI
  (`depth/alpha/normal/uv/part/feature`). D's rasterizer and C's shader are
  unchanged.
- No manual part masks. v5 cards are initialization/diagnostic only; do not
  train M2 on them.

Plan/evidence: `docs/results/b8_clda_plan.md`.

## 8. Automatic part segmentation (no manual masks)

This is a hard requirement. The pipeline must not depend on human part masks.

### 8.1 Outputs

Per frame:
- `part_masks`: `(32,H,W)` float16 soft masks (or uint8 0/255 for storage);
- `part_confidence`: `(32,)` or `(32,H,W)` optional;
- `segmentation_source`: model/version string;
- `segmentation_meta`: thresholds, model hashes.

### 8.2 Pipeline

1. Background / body skin / face skin / hair / clothes:
   - primary: MediaPipe selfie multiclass (already validated on H3);
   - secondary: automatic anime segmentation model (e.g. isnet-anime ONNX) if
     the primary is unstable;
   - agreement/consensus between models is recorded, not manually corrected.
2. Ear fins / headband / accessories:
   - automatic colour/geometry/symmetry/temporal prior:
     - white/blue/cyan colour clusters in Lab/HSV;
     - connected components near the head sides / skull top;
     - left-right mirror consistency;
     - temporal consistency under head pose;
   - optional generic promptable segmentation (SAM automatic mask generation)
     with prompts derived from the above regions; no human clicks.
3. Post-process:
   - temporal smoothing with pose-aware warping;
   - boundary refinement against image edges;
   - confidence maps; low-confidence regions are marked, not hand-filled.

### 8.3 Automatic QA (no manual ground truth)

Because no human masks exist, evaluate:
- temporal mask IoU under pose warping (adjacent frames);
- left-right symmetry consistency;
- boundary alignment with image gradients/colour edges;
- coverage agreement with selfie-multiclass hair/face/clothes;
- re-projection consistency across the turn clip: the same 3D part should
  project into the observed mask at different head poses;
- visual contact sheets for QA only (human looks, does not annotate).

If ear-fin/headband automatic segmentation fails the gate, report it and replace
the automatic model; do not fall back to manual masks.

## 9. Dataset and sample schema

### 9.1 H3 clips

| clip | role | status |
|---|---|---|
| `clip_000000` face | train | existing |
| `clip_000001` turn | train | existing |
| `pilot_04_turn_pitch` | train | generated, QA pass |
| `pilot_05_heldout` | **val (clip-level)** | generated, QA pass |
| `pilot_06_expr` | train | generated, QA pass |
| `pilot_07_neutral` | train | generated, QA pass |

`stitched_turn_face` is diagnostic only, not an independent clip.

A1 split: 570 train / 30 val clips; combo_test 40 / mocap_test 5 test.

### 9.2 Sample

```text
frame_id, clip_id, split
image          float32[3,H,W]  sRGB [0,1]
mask           float32[1,H,W]  [0,1]
motion         float32[18]     legacy Motion State
velocity       float32[18]
control7       float32[7]      [yaw,pitch,roll,blink_l,blink_r,mouth_open,smile]
control_mask   uint8[7]
camera         {R_wc,t_wc,fx,fy,cx,cy,near,far,resolution}
base           {head_id,depth,normal,uv,part,alpha,visibility,landmark}
residual       {layers:[{depth,alpha,normal,uv,part,feature}], valid}
part_masks     float16[32,H,W] automatic segmentation
part_confidence float16[32]    optional
style_code     float32[128]
regions        float32[5,4]
meta           {label_source,label_confidence,camera_fit,base_adapter_id,residual_id,segmentation_source}
```

### 9.3 Splits

- Must split by clip, never by frame.
- `split.json` lists clip IDs + hashes; training refuses if a val clip appears in
  train.
- H3: 5 train clips / 1 val clip (`pilot_05_heldout`).
- Labels: `label_source` is `a1_exact`, `h3_proxy_fit` or `h3_manual_audit`.
  Do not mix MediaPipe/W2 per dimension; one proxy fitter produces the vector.
- Neutral calibration per character: `neutral_frame`, `neutral_offset`.

## 10. Model I/O

```text
forward(
  base_buffers,       # depth, normal, uv, part, alpha, visibility, landmark
  residual_buffers,   # K=4 LDI layers
  style_code,         # [B,128]
  motion,             # [B,18] (phase 1 uses control7)
  camera
) -> {
  rgb:        [B,3,H,W]    # character layer, straight alpha, sRGB
  alpha:      [B,1,H,W]
  part_alpha: [B,32,H,W]   # training/debug; runtime optional at 1/4
  layer_rgb:  [B,K,3,H,W]  # optional
  layer_alpha:[B,K,1,H,W]  # optional
}
```

- Style code: per-character embedding (128-d), baked into the asset. Phase 2 may
  add a reference-image encoder; phase 1 uses learned embeddings.
- Architecture constraints: backbone <=2M params; adapter <=0.5M; total <=2.5M;
  <=1.0 GMAC/frame at 512; only 1x1/3x3 conv, FiLM, bilinear sample, part
  embedding; no attention/BatchNorm; fixed resolution ONNX export.
- Geometry/base/adapter frozen; train appearance only. If the adapter underfits,
  unfreeze the last decoder block and document it.
- Losses: masked MSE/L1, part-weighted, VGG perceptual, temporal consistency,
  alpha/part BCE. No GAN in phase 1.
- Training: A1 on-the-fly rasterizer + geometry/style augmentation; H3
  per-character adapter/texture; clip-level validation.

## 11. Runtime and ONNX

- Runtime asset as in §6; LOD L0 512 / 8 layers / 32 ch, L1 256 / 4 layers / 24
  ch, L2 128 / 2 layers / 16 ch.
- Backends: `desktop_torch` reference, `desktop_onnx` shader + native
  rasterizer, `igpu_onnx` L1, FPGA later.
- ONNX exports shader + simple compositor only; rasterizer is native. Opset 17,
  zero custom ops, fixed spatial resolution per export.
- Parity: image max <1e-4, alpha <2e-4; rasterizer vs Blender silhouette IoU
  >=0.99, depth <1e-3 m, normal <1 deg, UV <0.5 px.
- Manifest stores SHA256 for base/residual/shader/adapter/texture; runtime
  rejects mismatches.

## 12. Versioning and tests

Versions: `base-family-v1`, `parts-v1`, `residual-v1`, `sample-v1`, `asset-v1`,
`shader-v1`. Every JSON has `version`; readers reject major mismatches.

Required tests:
- projection parity: Blender `world_to_camera_view` vs pinhole <0.1 px;
- 7D sign test: +/-yaw/pitch/roll/blink L/R/mouth/smile;
- geometry buffer shape/dtype/range/background;
- part ID consistency with `parts-v1.json`;
- automatic segmentation: no manual-mask file is read; temporal/symmetry metrics;
- residual schema/anchors/LDI K=4/layer order;
- sample split: no clip leakage;
- model I/O, backward, part embedding, FiLM;
- asset save/load parity/hash;
- rasterizer vs Blender parity;
- ONNX export/parity;
- existing 202 passed / 1 skipped regression.

## 13. M0/M1 gates

### M0

- Baseline reproduction: A2+ combo/mocap, hybrid full 32-frame held-out, pytest,
  B7 ONNX bench.
- Base Family feasibility: build `head_anime` strong morph preset; render
  front/3/4/side; compare to Mingyue H3; check eyelid/UV/topology artifacts.
- Control-map/rasterizer benchmark: 256/512 time and storage; choose on-the-fly
  rasterizer budget.
- Contract freeze and directory skeleton (no implementation before gate).

### M1

| gate | criterion |
|---|---|
| G1 geometry | head/face silhouette IoU >=0.95, landmark RMSE <=5 px @512, part IoU >=0.85 |
| G1a adapter | anime branch side profile no human nose/chin; neutral landmark RMSE <=5 px; eye/mouth scale within 10% |
| G1r residual | hair/ear-fin/headband mask IoU >=0.80, face occlusion FP <5%, no layer inversion at +/-30 deg |
| G1s segmentation | automatic part masks stable under pose warp; symmetry/edge metrics pass; no manual mask dependency |
| G1d rasterizer | Blender parity thresholds in §11 |

If G1/G1a fails, stop and revise the head branch; do not train the shader on
misaligned geometry.

## 14. Directory boundaries

| Agent | Writable |
|---|---|
| A (Base Family) | `nru/base/**`, `blender/base_family/**`, `scripts/build_base_asset.py`, `scripts/fit_base_adapter.py`, `scripts/render_control_maps.py`, `tests/test_base_*`, `docs/results/b8_base.md`, `data/base_family/**`, `runs/base_family/**` |
| B (Residual + auto segmentation) | `nru/residual/**`, `nru/segmentation/**`, `scripts/build_residual.py`, `scripts/segment_parts.py`, `tests/test_residual*`, `tests/test_segmentation*`, `docs/results/b8_residual.md`, `data/residual/**`, `runs/residual/**` |
| C (Shader) | `nru/shader/**`, `nru/models/neural_shader.py`, `configs/neural_shader_*.yaml`, `nru/train_shader.py`, `scripts/train_shader.py`, `tests/test_neural_shader*`, `docs/results/b8_shader.md`, `runs/neural_shader/**` |
| D (Runtime) | `nru/runtime_mesh.py`, `nru/deploy/mesh_runtime.py`, `nru/deploy/export_shader_onnx.py`, `nru/deploy/bench_mesh.py`, `scripts/benchmark_runtime.py`, `tests/test_runtime_mesh*`, `docs/results/b8_runtime.md`, `runs/runtime/**` |
| E (main/QA) | `docs/spec/**`, `nru/data/base_family_dataset.py`, `nru/evaluate_geometry.py`, `nru/evaluate_shader.py`, `scripts/evaluate_*.py`, `docs/results/b8_*.md`, public `__init__.py` |

Read-only for all subagents: `nru/models/student.py`, `nru/train.py`,
`nru/data/dataset.py`, `nru/motion.py`, `blender/nru_blender.py`,
`blender/nru_regions.py`, `assets/grey_model.blend`, existing tests and
`runs/a2p_512_final/**`, `runs/b5_asset_mingyue_hybrid_full/**`.

Public files are changed only by the main agent. Cross-directory edits require a
written request and main-agent approval.
