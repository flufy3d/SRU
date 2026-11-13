# M1 Brief A — Base Family / head_anime / control maps

## Mission

Build the shared Base Family geometry compiler for phase B v2:

- `head_real`: existing MPFB realistic head.
- `head_anime`: a **dedicated shared anime head mesh** (not a pure MPFB morph
  preset), with 7D-compatible blendshapes and a neck attachment to the shared
  MPFB body/rig.
- Export both branches in a common format; render validation views; fit the H3
  camera and 7D proxy labels; render control maps.

Read first:
- `docs/spec/base_family_v1.md` (contract; highest priority)
- `docs/results/b8_m0_review.md` (M0 finding: naive MPFB morph failed)
- `docs/results/p1_blender.md` (signs/camera)
- `assets/grey_scene_meta.json`, `blender/nru_blender.py`, `blender/nru_regions.py`
- `tmp/m0_anime_morph/views/` (negative probe evidence)

## Writable scope

Only:
- `blender/base_family/**` (new)
- `nru/base/**` (new)
- `scripts/build_base_family.py`
- `scripts/fit_base_adapter.py`
- `scripts/render_control_maps.py`
- `tests/test_base_family.py`, `tests/test_control_maps.py`
- `docs/results/b8_base.md`
- `data/base_family/**`, `runs/base_family/**`

Do not modify: `nru/models/**`, `nru/train.py`, `nru/data/**`, existing
`blender/nru_blender.py` / `nru_regions.py`, `assets/grey_model.blend`,
existing tests. If a public change is needed, report it to the main agent.

## Task A1 — head_anime

Goal: a shared anime head that can carry Mingyue (and future anime characters)
without per-character modeling.

Try in this order, keep the best:

1. **Smooth MPFB-derived anime head**
   - Strong but smooth deformation of the MPFB head: enlarge/round skull,
     shorten jaw/chin, flatten nose, reduce mouth projection, enlarge eye
     openings, scale/replace eyeballs, add cheek volume.
   - Use Laplacian/Corrective Smooth after deformation to remove creases.
   - Keep the MPFB neck ring for attachment; hide the seam under hair/collar.
   - Keep separate left/right blink, jaw open and smile controls.
2. **Procedural anime head**
   - If (1) cannot reach the silhouette, build a simple shared anime head from
     a subdivided sphere/face shell with eye sockets, eyelids, small nose and
     mouth. It must be riggable and have 7D controls.
3. **CC0 template**
   - Only if license is verified and recorded; do not download unclear-license
     assets. Record source/URL/license/hash in `docs/results/b8_base.md`.

Minimum 7D blendshapes on `head_anime`:
- `blink_l`, `blink_r`, `jaw_open`, `smile`.
Head yaw/pitch/roll come from the head/neck bones, not blendshapes.

Validation renders (512, `b1_closeup`, neutral + 7D extremes):
- front / 30° / 60° / 90°;
- blink L, blink R, jaw open, smile;
- overlay/side-by-side with H3 `pilot_04_turn_pitch` f25/f49 and
  `pilot_05_heldout` f0/f33.

Gate G1a:
- side profile must not read as a human nose/chin;
- eye opening can carry anime-scale eyes;
- no obvious self-intersection/eyelid tearing;
- 7D blendshapes move in the correct direction.

## Task A2 — Base Family export

Common format per branch:

```text
data/base_family/<head_id>/
  mesh.npz          # rest verts (N,3), faces (F,3), uvs (N,2), part_id (F,), weights
  blendshapes.npz   # 7D deltas (dN,3), names
  rig.json          # bone hierarchy, rest transforms, bind matrices
  parts.json        # parts-v1 mapping used by this mesh
  meta.json         # version, source, license, hash, bbox, verts/faces
```

`head_real` can reuse the existing grey model mesh/rig. `head_anime` must use
the same bone names for head/neck/jaw/eyes (or provide an explicit retarget
map). Record SHA256 for every file.

## Task A3 — H3 camera + 7D proxy labels

- Fit per-clip camera `scale/translation` at the neutral frame; store
  `camera.json`.
- Fit 7D labels for 496 H3 frames (5 train + 1 heldout) using the proxy:
  - initialize with MediaPipe/W2 if available, but do **not** mix per-dim
    labels;
  - optimize head pose + 7D expression against 2D landmarks/silhouette/part
    masks; temporal smoothness + neutral calibration;
  - audit 30–50 blink frames from `pilot_06_expr`; report per-eye F1.
- If silhouette fitting needs a rasterizer, coordinate with agent D; start
  with landmark-only fitting and add silhouette when D's rasterizer is ready.

## Task A4 — control maps

Render for H3 496 frames:
- depth, normal, uv, part, alpha, visibility, landmark;
- 512; `control.npz` per clip + `meta.json`.

Also render a small A1 subset/orbit validation set. Measure 256/512 render time
and storage; report the on-the-fly rasterizer budget.

## Tests / docs

- `tests/test_base_family.py`: mesh/blendshape/rig/part schema, 7D names,
  deterministic export, hash, no NaNs.
- `tests/test_control_maps.py`: shapes/dtypes/ranges/background, camera parity.
- `docs/results/b8_base.md`: method, source/license if external, renders,
  metrics, failure cases, reproduce commands.

## Report

When done or blocked, report:
- files changed;
- gate results (G1a, camera/label metrics);
- exact commands;
- failure cases;
- what the main agent must integrate.
