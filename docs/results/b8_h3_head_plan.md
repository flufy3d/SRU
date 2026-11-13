# B8 per-character H3 head mesh plan

Decision date: 2026-11-13  
Status: **critical path** after the Vita identity fit failed.  
Related: `docs/spec/base_family_v1.md` (§2.1/§7.1), `docs/results/b8_clda_plan.md`.

## Why

CLDA phase 1c numeric gates passed but human visual failed with white clay
shards and dark hair fragments. Root cause: the shared Vita head is a generic
anime head; its face/hairline/ear silhouette does not match Mingyue. The H3
residual layers cannot align, and alpha patching only moves the shard.

A's Vita identity fit is not gate-passing:

| metric | baseline | fit | target |
|---|---:|---:|---:|
| landmark RMSE | 10.11 px | 6.59 px | <=5 px |
| silhouette IoU | 0.833 | 0.833 | >=0.95 |

Visual: flattened forehead, pointed chin, stretched neck. Vita topology cannot
represent Mingyue's eye aperture/lower face. The prototype is kept as evidence
(`data/base_family/head_anime_vita/identity/mingyue.npz`,
`prototype_not_gate_passing`).

## Architecture adjustment

- Shared Base Family: body/bust, MPFB rig, 7D control, expression adapter
  framework, conditional shader, runtime.
- Per-character: **head identity mesh** (Mingyue H3) + hair/clothes/accessory
  residual + identity texture.
- `head_anime_vita` remains a template/fallback, not the final Mingyue head.
- This is the contract's "identity shape basis" made explicit; it is not a
  per-frame 2D patch.

## H1 — neutral head mesh (prototype)

Inputs: H3 neutral + yaw frames, A's `control_maps_vita` cameras/control7, B's
automatic face/head/ear/neck masks, B1 reference.

Preferred method: multi-view space carving / visual hull.

1. Voxel grid around the head at ~1–2 mm; carve with face/head/ear masks across
   views; exclude hair/clothes.
2. Marching cubes; smooth; close back/top with the Vita skull or a smooth cap.
3. Fit to the 26 H3 landmarks; check face bbox, eye spacing, nose/mouth, chin,
   ear positions.
4. Decimate/retopo (~10–20k verts), UV unwrap, bake multi-view RGBA texture from
   B1/H3 front/3/4/side (automatic projection; no manual masks).
5. Parts: skin, ears, neck, scalp; eyes/mouth can be texture/part regions for
   H1. Clean neck ring for the Vita bust/shared rig.
6. Render clay + textured front/3/4/side at 512 with the h3_vita camera;
   compare to H3.

H1 acceptance:

- 26-landmark RMSE <=5 px (ideally <=3 px);
- face/head silhouette IoU >=0.95 (exclude hair);
- visual: head shape/face/hairline/ear matches H3; no flattened forehead,
  pointed chin, or stretched neck.

Output: `data/base_family/head_anime_mingyue_h1/` (mesh/UV/parts/meta/renders),
marked prototype.

If visual hull is too coarse: try a template + per-vertex displacement fit
(not Vita RBF) or a small implicit SDF/NeRF reconstruction; report the limit.

## H2 — rig, 7D expressions, residual

- Skin H1 to the shared MPFB head/neck/eye/jaw rig.
- 7D: transfer/adapt blink L/R, jaw_open, smile from H3/Vita; a per-character
  expression adapter (small MLP or blendshapes) is allowed. Validate direction,
  neutral, and side profile.
- B rebuilds the CLDA view bank/residual on H1; H3 hair/clothes silhouettes
  should align.
- C shader unchanged; identity texture can be a per-character input.

## Acceptance / gates

- H1 geometry: landmark RMSE <=5 px, silhouette IoU >=0.95.
- H2 7D: blink L/R, jaw_open, smile directions and neutral; no cross-talk.
- CLDA: no white shards/dark fragments, no tan neck/chest, no holes; true
  3/4/side visual pass.
- Then M2 pilot; side-face vs 2D baseline.

## Risks / fallbacks

- Monocular anime head reconstruction is underconstrained at the back/top;
  close with the Vita skull and note it.
- Visual hull may be coarse around eyes/mouth; texture/shader carries detail.
- 7D expressions on a reconstructed mesh are hard; fallback is a per-character
  expression adapter or texture warp, not a shared Vita face.
- If H1 fails, fallback is offline 3DGS/NeRF reconstruction distilled to
  mesh/LDI (1–2 weeks), not another Vita identity warp.

## Timeline

- H1 neutral mesh + texture + renders: 2–3 days.
- H2 rig/7D + B residual preview: +2–3 days.
- If H1/H2 pass, M2 pilot: +2–3 days.
