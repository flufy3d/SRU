# B8 Canonical Layered Depth Avatar (CLDA) plan

Decision date: 2026-11-13  
Status: **production candidate for per-character residual**; v5 hand-placed cards stay diagnostic/initialization.  
Contract: `docs/spec/base_family_v1.md` (§7 residual-v1, K=4 LDI).

## Why switch

v3/v4/v5 hand-authored cards/shells improved identity parts but kept producing seams:
black card polygons over the eye/cheek, a flat tan neck/chest rectangle, hard
clothes necklines, and white alpha holes. Each fix moved the seam rather than
removing the representation error.

The residual is observable in H3 from multiple views. The elegant representation
is therefore a **canonical layered depth asset fused from those views**, not
per-part geometry authored by hand.

## Representation

Four canonical layers in neutral head/chest space (Vita camera, frame 0):

| slot | name | parts | anchor |
|---:|---|---|---|
| 0 | `hair_back` | 15,19,20 | head |
| 1 | `body_clothes` | 1,2,25,26 | chest |
| 2 | `hair_front` | 16,17,18 | head |
| 3 | `accessories` | 21,22,23,24,27 | head |

Each layer stores at 512 (or 1024) canonical resolution:

- `rgba` (actual B1/H3 pixels, no flat fills)
- `depth` (metres in canonical space)
- `normal`
- `part`
- `alpha` (automatic segmentation, feathered)
- `confidence` / `visibility`

Layer order is fixed front-to-back at runtime; depth resolves per-pixel occlusion.

## Pipeline

1. Inputs: A's `control_maps_vita` camera/7D, B's automatic segmentation masks,
   H3 frames, base depth/alpha.
2. Unproject each part pixel with A's camera. Head layers use the head pivot;
   `body_clothes` uses the chest anchor.
3. Depth:
   - initialize from base head depth + a smooth per-layer prior
     (hair_back behind, hair_front in front, clothes at chest);
   - refine with a small multi-view plane sweep along the camera ray, scoring
     color/alpha consistency across front/3/4/side views;
   - smooth the canonical depth field. This is a **layer depth field**, not
     per-card offsets.
4. Fuse samples into canonical layer maps: weighted median color, median depth,
   soft alpha union, part ID, confidence; fill holes from nearest views.
5. `body_clothes` includes neck/chest skin + blouse, so the neckline is
   data-derived and there is no flat tan rectangle.
6. `hair_front` alpha/depth comes from segmentation; side hair is behind/around
   the face, not a black polygon over the eye/cheek.
7. Bake under `data/residual/mingyue_vita/canonical/`; keep v5 intact as
   diagnostic. Manifest: hashes, layer order, depth ranges, part IDs, camera.
8. Runtime prototype: warp canonical layers by yaw/pitch/roll, project with
   A's camera, render front-to-back with alpha; output the existing LDI schema
   `(T,4,...)` and `feature` from RGBA. Use D's rasterizer; no 3DGS runtime.
9. Phase 1: `pilot_05_heldout` + `pilot_04_turn_pitch`, front/3/4/side preview.
   Only after visual pass generate all 5 clips.

## Acceptance (human visual)

- No black card/alpha patches on eye/cheek/mouth.
- No tan neck/chest rectangle; neck/chest skin continuous into clothes.
- No white/transparent holes; no hard rectangular neckline.
- Hair/headband/ear fins/clothes coherent at front/3/4/side.
- Side hair does not cover the face; depth order consistent.
- LDI schema K=4, UV [0,1], part IDs, Vita pose source.
- Then G1r / G1a joint review, then M2.

## Risks / fallbacks

- Monocular depth ambiguity: plane sweep may be noisy on thin hair; smooth and
  use alpha confidence.
- Limited ±30° views: back hair filled from B1/back layers; acceptable for the
  fixed-camera milestone.
- Runtime warp stretching at extreme yaw: per-pixel depth + shader correction;
  if needed, add a small view-dependent residual feature.
- If CLDA cannot pass, fallback is offline 3DGS/NeRF reconstruction distilled
  to mesh/LDI (1–2 weeks), not more hand-authored cards.

## Team

- B: canonical LDI builder + renderer + previews + full 5-clip LDI after pass.
- A: optional Vita upper-body bust to make neck/chest continuous (parallel).
- C: shader unchanged; config already has Vita root.
- D: rasterizer unchanged; layered rendering support if needed.
- Main: review, build `data/b8/mingyue_vita`, run M2 only after visual pass.

## Timeline

- Phase 1 one-clip canonical preview: 1–2 days.
- Full 5-clip canonical asset + LDI: +1–2 days.
- Joint visual review; if pass, M2 pilot: +2–3 days.
