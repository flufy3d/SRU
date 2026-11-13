# M1 Brief B — Automatic part segmentation + per-character residual

## Mission

Build the fully automatic part segmentation pipeline and the first Mingyue
residual asset (hair / ear fins / headband / clothes) for Base Family v2.

Read first:
- `docs/spec/base_family_v1.md` (parts-v1, residual-v1, automatic segmentation)
- `docs/results/b8_m0_review.md`
- `data/teacher_whale/asset_mingyue_hybrid/` (frames/masks/regions/params)
- `data/teacher/b1/final/mingyue_b1_final.png`
- `data/teacher/b2free/pilot/pilot_04_turn_pitch`, `pilot_05_heldout`,
  `pilot_06_expr`, `pilot_07_neutral`

## Writable scope

Only:
- `nru/segmentation/**` (new)
- `nru/residual/**` (new)
- `scripts/segment_parts.py`
- `scripts/build_residual.py`
- `tests/test_segmentation.py`, `tests/test_residual.py`
- `docs/results/b8_residual.md`
- `data/residual/**`, `runs/residual/**`

Do not modify base rendering, models, runtime, existing training/data code.
No manual part masks — this is a hard requirement. Human review is QA only.

## Task B1 — automatic part masks

For all 496 H3 frames (5 train + 1 heldout) produce `part_masks` for the
parts-v1 table, with at least:
- background, face_skin, body_skin, hair_back/front/side, ear_fin_L/R,
  headband/trim, clothes/trim, accessory.

Suggested automatic pipeline:
1. Foreground: existing soft mask; background = 1 - foreground.
2. Face skin: skin-colour cluster + `regions.npz` face/head boxes + temporal
   consistency.
3. Hair: dark navy colour cluster + spatial prior (above/around face) +
   connected components.
4. Ear fins: white/cyan/blue clusters near the head sides; left-right symmetry;
   connected components; temporal consistency.
5. Headband: white/cream ruffle above the forehead + ring-like spatial prior;
   separate trim/bow by colour/position.
6. Clothes: white/navy regions below the head; neckline/ruffle by position.
7. Optional: if a permissively licensed anime segmentation ONNX model is
   available, use it as a second opinion; record model/licence/hash. Do not
   require network at inference if possible.
8. Post-process: pose-aware temporal smoothing, edge refinement, confidence.

Outputs per clip:
```text
data/residual/<character>/segmentation/<clip_id>/
  part_masks.npy     # (T,32,H,W) uint8 or float16
  confidence.npy     # (T,32) or (T,32,H,W)
  meta.json          # model/version/thresholds/hashes
```

Automatic QA (no manual ground truth):
- adjacent-frame mask IoU under head-pose warping;
- left-right symmetry consistency;
- boundary alignment with image gradients/colour edges;
- coverage agreement with foreground/face box/head box;
- re-projection consistency across the turn clip;
- contact sheets for visual QA only.

## Task B2 — residual asset v1

Build a minimal but functional residual for Mingyue:
- `hair_back` shell (scalp offset, hairline from automatic mask);
- `hair_front` bangs (cards);
- `hair_side_L/R` long side locks (cards);
- `ear_fin_L/R` curved shells (symmetry + thickness);
- `headband` band + ruffle/bow cards;
- `clothes` coarse shoulder/chest shell + neckline/ruffle;
- anchors: head for hair/ear/headband; chest/spine for clothes.

Do not aim for final hair quality; aim for correct **layer order, depth, alpha,
anchors, and occlusion at ±30°**. Use cards/shells only; no 3DGS runtime.

Outputs:
```text
data/residual/<character>/
  residual.npz       # layers/cards/shells/anchors per residual-v1
  alpha_atlas/       # per-layer alpha maps
  previews/          # layer order / anchors / front-3/4-side renders
  manifest.json
```

Gate G1r/G1s:
- hair/ear-fin/headband coverage IoU vs automatic masks >= 0.80;
- face occlusion false positive < 5% on turn frames;
- no layer inversion at ±30°;
- automatic segmentation temporal stability and symmetry pass;
- no manual mask file is read anywhere.

## Tests / docs

- `tests/test_segmentation.py`: mask shapes/dtypes/range, deterministic run,
  no manual-mask dependency, temporal/symmetry metric smoke.
- `tests/test_residual.py`: residual schema, layer order, anchors, alpha,
  LDI K=4, load/save.
- `docs/results/b8_residual.md`: pipeline, metrics, contact sheets, failure
  cases, reproduce commands.

## Report

Report files changed, gate metrics, exact commands, failure cases, and what the
main agent must integrate. If automatic ear-fin/headband segmentation fails,
say so explicitly and propose a stronger automatic model; do not fall back to
manual masks.
