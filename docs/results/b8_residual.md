# B8 M1-B — Automatic segmentation + residual v3/v4/v5 + CLDA phase 1 (Vita)

Status: **segmentation strict G1s: FAIL. v5 cards: human visual FAIL.
CLDA phase 1c: numeric gates pass but human visual FAIL; root cause is the
generic Vita head identity mismatch. Phase-2 identity-head swap hook is
ready but blocked until A's `head_anime_mingyue`/identity deformation lands.
No phase-2 previews generated. M2 and shader training stay stopped.**

No human part mask was created, read, or used as a fallback.  Ear fins,
headband, accessories and side locks are deliberately absent in v3.

Contract: `docs/spec/base_family_v1.md`, `docs/results/b8_m1_gates.md`.
M2 fail evidence: `docs/results/b8_m2_pilot_fail.md`.

## 1. Strict G1s (not loosened)

| clip | adj. fg IoU | ear sym. | coverage | frontal reproj. | G1s |
|---|---:|---:|---:|---:|---|
| `clip_000000` | 0.952 | 0.699 | 0.998 | 0.479 | **FAIL** |
| `clip_000001` | 0.896 | 0.632 | 0.997 | 0.459 | **FAIL** |
| `pilot_04_turn_pitch` | 0.873 | 0.702 | 0.999 | 0.434 | **FAIL** |
| `pilot_05_heldout` | 0.949 | 0.721 | 0.999 | 0.435 | **FAIL** |
| `pilot_06_expr` | 0.953 | 0.754 | 1.000 | 0.471 | **FAIL** |
| `pilot_07_neutral` | 0.967 | 0.836 | 1.000 | 0.555 | **FAIL** |
| `pilot_08_heldout_turn` | 0.927 | 0.595 | 0.999 | 0.423 | **FAIL** |

Contract thresholds: adjacent >=0.90, symmetry >=0.85, coverage >=0.90,
frontal re-projection >=0.85.  Adjacent fails on `clip_000001`/`pilot_04`;
all fail symmetry and re-projection.  `pilot_08_heldout_turn` is val only.

Next automatic model: SAM automatic masks with box prompts around the
headband/ear-fin zones, or a SegFormer/UNet part model trained on this
pipeline's pseudo-labels; plus a 3D pose-warped re-projection metric using A's
control maps.  No manual fallback.

## 2. Minimal smooth residual v3/v4

Built in A's canonical space with read-only `head_anime`/`head_real` meshes and
D's `nru.runtime_mesh.Rasterizer`.  Three layers only:

| order | layer | part | anchor | contents |
|---:|---|---:|---|---|
| 0 | `L00_hair_back` | 15 | head | continuous smooth scalp cap + smooth back curtain |
| 1 | `L01_clothes` | 25 | chest | smooth torso/shoulder shell with curved neckline |
| 7 | `L07_hair_front` | 16 | head | one curved fringe shell with wavy lower edge |

`hair_side` is omitted because the procedural ribbons still read as straight
bars at 3/4/side; ear fins/headband/accessories are absent by scope.

v4 now uses the CC0 **Vita** mesh/rig and the Vita camera/control maps:
`data/base_family/head_anime_vita/`, `data/base_family/h3_vita/`,
`runs/base_family/control_maps_vita/`.  The cap is offset from the actual Vita
skull surface plus a closed top dome; clothes are a wider shoulder/chest shell.
Multi-view textures are baked from B1 front + H3 3/4/side views
(`pilot_04_turn_pitch`, `pilot_08_heldout_turn`) with normal/view top-2 blending
and part-mask agreement (`nru/residual/multiview.py`).

What changed from the broken v2:
- scalp cap is a **continuous ellipsoid shell** with a smooth hairline curve,
  Laplacian-smoothed; no rectangular image-space cap;
- bangs are a single curved fringe shell with a wavy bottom, not a broad
  rectangular block;
- clothes are a **smooth cylindrical torso shell** with a curved top/neckline
  and solid alpha; no rectangular image patch and no skin gaps from the
  head_real shoulder mesh;
- 3 layers total (<=4), no ear/headband/accessory blobs.

### Texture atlases (not flat fills)

Every layer now carries an **actual B1 texture** in `feature_map` (3 channels)
and alpha in `alpha_map`; `alpha_atlas/<layer>_color.png` shows real hair
strands/blouse ruffles, not a flat fill:

- `L00_hair_back`: B1 hair crop, planar B1 projection UVs; median hair fill
  outside the mask; actual strands/highlights.
- `L01_clothes`: B1 blouse crop with the observed ruffles/bow; background
  filled blouse-white.
- `L07_hair_front`: B1 bangs crop; actual strand texture.

The texture is currently **front-view B1 only**; 3/4/side vertices reuse the
same planar projection (side/back can stretch).  Multi-view B1+H3 blending is
the next step, not claimed.  `visual_gate_v3` fails a layer whose colour
standard deviation is <3 (flat fill); all three layers pass.

### UV clamp fix (per-frame LDI)

`nru.residual.ldi._rasterize_layer` clamps rasterized `uv` to **[0,1]** and
`part` to **0..31** before sampling/feature assignment.  Background stays 0.
This removes the -0.0124 UV regression at triangle boundaries/seams.  The
per-frame LDI was regenerated for the five pilot clips after the fix.

### Visual gate

`nru/residual/v3.py:visual_gate_v3` renders front/30/60 and fails on:
hair-cap rectangularity/floating components, flat/blocky bangs, rectangular
clothes, face-feature occlusion.  Result:
`data/residual/mingyue/previews/visual_gate_v3.json`:

```text
visual_pass: true
reasons: []
```

Structural numeric checks: face-feature occlusion 0.0; layer inversion 0.0;
clothes bbox fill below the rectangular threshold; hair cap cap+curtain
components accepted.

Human visual assessment (still required):
- **front/3/4/side**: hair cap and clothes read as coherent smooth shapes;
  no blocky alpha, no rectangular torso, no floating hair;
- the result is a **minimal bob + simple white garment**, not the H3 long-hair
  design: side locks, ear fins, headband and accessories are absent;
- bangs remain a smooth wedge/fringe rather than strand-level hair;
- clothes are a simple bib-like blouse with a navy band, not the H3 ruffled
  blouse/corset.

Therefore **v3 structural visual gate passes**, but this is not a full G1r
character asset and must not be treated as production hair/clothes.

Previews:
- `previews/front.png`, `three_quarter_L.png`, `three_quarter_R.png`,
  `side_L.png`, `side_R.png`;
- `previews/layer_stack.png`, `layer_order.png`, `anchors.png`;
- `previews/compare_h3_front.png`, `compare_h3_three_quarter.png`,
  `compare_h3_side.png` (v3 vs H3 frame vs automatic part mask);
- `previews/visual_gate_v3.json`.

## 3. Per-frame residual LDI

API: `nru.residual.render_residual_ldi(asset, pose, camera, resolution=512, K=4, base_depth=..., base_alpha=...)`.
`save_per_frame(...)` writes the exact shader-dataset schema.

Each `data/residual/mingyue/per_frame/<clip>/residual.npz`:

| key | shape | dtype |
|---|---|---|
| `depth` | `(T,4,1,512,512)` | float16 |
| `alpha` | `(T,4,1,512,512)` | float16 |
| `normal` | `(T,4,3,512,512)` | float16 |
| `uv` | `(T,4,2,512,512)` | float16 |
| `part` | `(T,4,1,512,512)` | uint8 |
| `feature` | `(T,4,4,512,512)` | float16 |
| `control7` | `(T,7)` | float32 |

K=4 front-to-back; with three residual layers the fourth slot is all zeros
(depth/alpha/normal/uv/part/feature).  Background is all zeros.  `uv` is
clamped to [0,1] on covered pixels; `part` is 0..31.
`meta.json` records layer IDs/order, camera, pose source, schema and hashes.

Example `pilot_05_heldout`: **2,990,552,302 bytes ≈ 2.99 GB uncompressed**; v4 Vita LDI, `feature` carries multi-view RGB+alpha.
No resolution/channel change.  `np.savez_compressed` is supported but much
slower; the main agent can compress/hardlink offline.

Ready: `pilot_04_turn_pitch`, `pilot_05_heldout`, `pilot_06_expr`,
`pilot_07_neutral`, `pilot_08_heldout_turn` (regenerated with v4 Vita + multi-view textures).
Pending: `clip_000000`, `clip_000001` (no data/b8 camera/control; legacy
fallback not generated).

Hardlink/copy into `data/b8/mingyue/clips/<clip>/residual.npz`; see
`data/residual/mingyue/per_frame/README.md`.

## 4. Reproduce

```bash
.venv/Scripts/python.exe scripts/segment_parts.py --all --force
.venv/Scripts/python.exe scripts/build_residual.py --force-reference
.venv/Scripts/python.exe scripts/build_residual.py --per-frame \
  --per-frame-clips pilot_04_turn_pitch pilot_05_heldout pilot_06_expr \
  pilot_07_neutral pilot_08_heldout_turn
.venv/Scripts/python.exe -m pytest -q tests/test_segmentation.py tests/test_residual.py
```

## 5. Tests

- `tests/test_segmentation.py`: 7 tests.
- `tests/test_residual.py`: 10 tests, including v3 layer count/order, per-frame
  LDI schema/ranges/order/face occlusion, `visual_gate_v3`, and a synthetic
  multi-view bake smoke test.
- Our tests: **17 passed**.
- Full repo: **305 passed, 6 skipped, 0 failed**.

## 6. Remaining failures / next actions

1. Strict G1s still fails (symmetry/reprojection; adjacent on 2 clips).
2. v3 is a minimal smooth bob/bib; side locks, ear fins, headband and
   accessories remain absent.  Add them only after a smooth 3D design is
   validated.
3. Legacy `clip_000000/1` per-frame LDI pending camera/control source.
4. Do **not** train the shader on v3 until a joint base+residual visual review
   accepts it; M2 remains stopped.
5. If a smooth per-character hair cap is not achievable, add a shared generic
   smooth scalp/hair shell to the base and keep only bangs/side locks/ears/
   headband in residual (fallback proposed in M2 fail report).

## 7. v4 multi-view texture result

`nru/residual/multiview.py` is used for the v4 bake:

- B1 front + H3 `pilot_04_turn_pitch` 3/4 + `pilot_08_heldout_turn` side views;
- UV-space rasterization, world-position reconstruction, surface-normal/view
  weighting, top-2 blend, automatic part-mask agreement;
- multi-view RGB atlas in each layer's existing UV layout.

Bake report (current asset):

| layer | valid atlas | B1 usage | 3/4 usage | side usage | colour std |
|---|---:|---:|---:|---:|---:|
| `L00_hair_back` | 0.078 | 1.77 | 2.26 | 1.18 | 26.8 |
| `L01_clothes` | 0.448 | 2.07 | 1.51 | 0.58 | 39.6 |
| `L07_hair_front` | 0.944 | 0.85 | 0.90 | 0.76 | 27.7 |

`visual_gate_v3` and `visual_gate_v4(vita_ready=True)` both pass structurally
(no flat colour, no rectangular torso, no missing shoulder width, no
face-feature occlusion).  Honest human assessment remains partial:

- hair cap/bangs now carry actual multi-view strands, but the side silhouette
  is still an oversized swept cap and the fringe reads as a wedge;
- clothes carry real blouse/bow/ruffle texture, but the shoulder shell still
  reads bib-like at the neckline and has dark/hair bleed at the sides;
- side locks/ear fins/headband/accessories remain absent.

Do not train the shader until a joint base+residual human review accepts v4.

When A's Vita control maps are used, per-frame LDI is regenerated from
`runs/base_family/control_maps_vita/` and `data/base_family/h3_vita/` cameras;
`uv` is clamped to [0,1], `part` to 0..31, and `feature` carries the
multi-view textured RGB+alpha.


## 8. CLDA phase 1 (v6 prototype)

The v5 card asset is kept intact as diagnostic/initialization.  The residual
representation is now a **Canonical Layered Depth Avatar** under
`data/residual/mingyue_vita/canonical/`.

### P0 pose fix

`nru/residual/ldi.py::load_clip_pose` now prefers
`runs/base_family/control_maps_vita/<clip>/control.npz` +
`data/base_family/h3_vita/<clip>/camera.json`; `data/b8/mingyue` is legacy
fallback only.  `control_mask` is applied and recorded.  All 5 v5 LDI metas
report `pose_source=runs/base_family/control_maps_vita/...`, Vita camera
hashes, and `control_mask_applied=true`.

### Canonical asset

- Asset: `data/residual/mingyue_vita/canonical/canonical_phase1.npz`
  (SHA256 `940465fe19f7…`), 4 layers at 512:
  `hair_back`, `body_clothes`, `hair_front`, `accessories`.
- Fields: `rgba`, `depth` (metres), `normal`, `part`, `alpha`,
  `confidence`, `visibility`.
- Canonical space: Vita `head_anime_vita`, A `h3_vita` camera,
  `pilot_05_heldout:0`.
- Depth: base depth + smooth per-part prior (`hair_back +0.040`,
  `body_clothes -0.030/-0.015`, `hair_front` bangs `-0.040` / side locks
  `+0.020`, `accessories -0.050`).
- `body_clothes` includes neck/chest skin (parts 1,2) and automatic
  light-fabric collar detection, so the tan neck rectangle is replaced by a
  continuous data-derived high collar.
- Runtime prototype `nru/residual/clda_landmark.py` warps the canonical
  layers with A's 26 landmarks and composites over the Vita base; previews
  are under `canonical/previews_phase1/`.

### Honest phase-1 result

| view | gate | residual black | base black | neck/chest | holes |
|---|---|---:|---:|---:|---:|
| front (`pilot_05:0`) | **pass** | 0 | 10 | 0.9996 | 17 |
| 3/4 (`pilot_04:13`) | **fail** | 0 | 288 | 0.951 | 14 |
| side (`pilot_08:33`) | **fail** | 0 | 228 | 0.974 | 16 |

The 3/4/side failures are **Vita base brow/mouth material**, not CLDA alpha
(`residual_black_face_pixels=0`; `visible_face_leak=0`).  The previews show no
tan neck rectangle, no transparent holes above the 2% gate, visible ear
fins/headband/bow, and continuous clothes; but the face is flat and the
brow/mouth material reads black.  We do not paint identity into the residual.

Limitations, stated rather than hidden:

- **single-frame canonical seed** (`pilot_05:0`); the multi-view 3-D pose
  inverse produced smeared alpha (diagnostic `canonical.npz`), and landmark
  multi-view fusion still smeared (`canonical_landmark.npz`);
- runtime warp currently uses A's 26 landmarks affine, not raw 7D-only;
- no plane-sweep depth refinement;
- true side views are unavailable: H3 max |yaw| is about 24° (`pilot_04`)
  and 20° (`pilot_08`); ±60° validation is blocked on missing H3 side frames.

**Exact missing inputs for the next phase:** a textured/shaded Vita face
material (or C's shader) for the base brow/mouth black, and H3 views at
|yaw|≈60° plus stable 3-D/pose depth calibration for true side and multi-view
fusion.  No 5-clip LDI is generated in phase 1; v5 LDI remains diagnostic.


## 9. CLDA phase 1b — view bank + true 7-D warp

A's clay preview landed at `runs/base_family/head_anime_vita/clay/`.  Its
exact-pose PNGs use a **B1-closeup camera**, not the `h3_vita` camera; direct
compositing left a displaced clay head.  Phase 1b therefore uses A's
`Clay_Neutral_Matte` colour on `h3_vita` base geometry (a clean, featureless
base) and records the camera mismatch as a missing input.

### View bank

`data/residual/mingyue_vita/canonical/phase1b/`

- 3 per-view canonical layer stacks, no fused map:
  - `front` `pilot_05_heldout:0`, yaw 0°
  - `three_quarter` `pilot_04_turn_pitch:13`, yaw -23.9°
  - `side` `pilot_08_heldout_turn:33`, yaw -20.0°
- Each stack has 4 layers, 512, `rgba`, `depth`, `normal`, `part`, `alpha`,
  `confidence`, `visibility`; automatic masks only.
- Runtime selects the **nearest view stack** and warps it with the true 7-D
  control (yaw/pitch/roll + translation) to the target camera/pose.  Top-2
  alpha blending was tested and produced visible ghosting at side-hair and
  headband occlusions, so nearest-view selection is used in phase 1b.
- Previews: `phase1b/previews_phase1b/{front,three_quarter,side}.png`.
- Manifest: `phase1b/manifest.json`; summary:
  `previews_phase1b/visual_gate_phase1b_summary.json`.

### Honest phase-1b gate

| view | gate | residual black | base black | neck/chest | visible face leak |
|---|---|---:|---:|---:|---:|
| front | **fail** | 0 | 0 | 0.993 | 0.0233 |
| 3/4 | **fail** | 0 | 0 | 0.900 | 0.0214 |
| side | **pass** | 0 | 0 | 0.899 | 0.0159 |

Front/3-4 fail only the `visible_face_leak` threshold (2%) by a small margin.
The clay base patch at the side/cheek is **base material**, not residual alpha.
Residual black is 0 and base black is 0 on all three.  No tan neck/chest
rectangle; neck/chest is covered by `body_clothes`; no transparent holes above
the 2% threshold.

Human visual: **FAIL**.  The clay base patch at the side/cheek and the lack of
a true side/negative-yaw view remain visible.  The side preview is only ~20°,
not a real 60° side.

### Exact missing inputs

1. **A clay base render at the h3_vita camera/pose**, or a calibrated clay
   camera; the current clay pose PNGs are B1-closeup and cannot be composited
   without a separate camera calibration.
2. **H3 views at |yaw|≈60°** and negative-yaw views, for true side and ±20/±30
   validation.
3. A stable cross-view depth/occlusion calibration if top-2 blending is to be
   re-enabled (nearest-view selection avoids the current ghosting).

No 5-clip LDI was generated. v5 LDI remains diagnostic. No shader training;
no A/C/D/public files modified.


## 10. CLDA phase 1c — clay_h3 + mirrored view bank

A's `clay_h3` landed at `runs/base_family/head_anime_vita/clay_h3/`.  Its
camera set is `h3_vita`; the gate separately verifies `fx/fy/cx/cy` match the
h3_vita camera (`base_camera_hash_match=true`).  The B1-closeup clay PNGs are
not used.

### Representation

- `phase1c/stacks/` contains the phase-1b front/3-4/side stacks plus
  horizontal mirror stacks (`*_mirror`) for negative yaw.
- Mirroring is an approximation; it flips RGBA/depth/part/normal-x and
  negates yaw/roll.  No true negative-yaw H3 data exists.
- Runtime uses nearest-view selection, not top-2 alpha blending (top-2
  ghosting remains disabled).
- Previews: `phase1c/previews_phase1c/`
  - `front.png` (yaw 0)
  - `three_quarter.png` (yaw +20)
  - `side.png` (yaw +30)
  - `yaw_+20/-20/+30/-30.png`
  - `three_quarter_actual.png`, `side_actual.png`
  - `visual_gate_phase1c_summary.json`

### Numeric gates

All five yaws and the two actual pilot poses pass the numeric gate:

| check | value |
|---|---|
| residual black face | 0 |
| base black face | 0 |
| visible face leak | 0.0 |
| base camera hash match | true |
| neck/chest coverage | 0.80–0.99 |
| transparent holes | below 2% |
| identity coverage | 0.051–0.079 |

### Human visual: **FAIL**

The numeric gate is not sufficient.  At +20/+30 and the actual 3/4 pose,
the clay_h3 head/ear silhouette and the view-bank warp are not pixel-aligned:
white clay shards appear at the cheek/ear and dark hair fragments at the
mouth/cheek.  The face remains a flat clay oval.  Front yaw 0 is cleaner, but
the synthetic ±20/±30 and actual 3/4 still fail human review.

This is an **occlusion/alignment failure**, not missing masks:
- the residual alpha cut around the face removes side hair, exposing the
  clay base underneath;
- the clay_h3 image silhouette and the residual warp disagree by several
  pixels at the ear/cheek;
- mirrored stacks approximate negative yaw, and there is still no true
  |yaw|≈60° H3 view.

Exact next blockers: pixel-aligned clay_h3 silhouette with the view-bank warp
(shared head/ear calibration), true negative-yaw and side H3 views, and a
non-flat face material or C shader.  No 5-clip LDI was generated; v5 LDI
remains diagnostic.  No shader training; no A/C/D/public files modified.


## 11. Phase 2 hook — identity-fitted head (blocked)

Phase-1c alpha/shard patching stopped.  The remaining failure is the generic
Vita head identity mismatch, not an alpha bug.

`nru/residual/identity.py` is the swap hook:

- accepts `NRU_IDENTITY_HEAD_MESH` or a direct
  `data/base_family/head_anime_mingyue/mesh.npz`;
- accepts `NRU_IDENTITY_HEAD_DEFORM` or an identity deformation NPZ with
  `delta`/`verts`; applies it to the unchanged Vita topology and caches the
  result under `runs/residual/identity/`;
- resolves optional identity control maps via
  `NRU_IDENTITY_CONTROL_ROOT` / `runs/base_family/control_maps_identity`;
- never modifies `head_anime_vita` or A/C/D/public files.

`nru/residual/clda_phase2.py` is the preview hook.  It reuses the phase-1c
view bank, mirrors, true 7D warp and nearest-view selection, but swaps only
the base mesh and applies clay material to the identity geometry.  It does
**not** reuse the Vita `clay_h3` images.

Current status: **blocked**.  Checked paths are recorded in
`data/residual/mingyue_vita/canonical/phase2/plan.json`; no phase-2 previews
were generated.  When the identity head lands, run:

```bash
.venv/Scripts/python.exe -c "from nru.residual.clda_phase2 import render_previews; render_previews()"
```

Then review `canonical/phase2/previews_phase2/{front,three_quarter,side}` and
±20/±30.  No 5-clip LDI, no shader training.
