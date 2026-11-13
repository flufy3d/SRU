# B8 M2 Plan — Conditional shader on Base Family v2

Date: 2026-11-13  
Status: blocked on B's per-frame residual LDI; config/check/smoke harness ready.  
Contract: `docs/spec/base_family_v1.md`  
Data: `data/b8/mingyue` (train 3 clips/372 frames, val 1 clip/124 frames; pilot_08 pending B)

## 1. Goal

Train C's conditional shader on real base + residual geometry buffers and
evaluate whether the 3D pipeline beats the current 2D student on the held-out
side-face clips, with correct hair/ear/headband occlusion and 7D control.

This is **appearance training only**: base geometry, identity adapter and
residual geometry are frozen; the shared shader backbone + per-character
adapter/texture learn appearance.

## 2. Prerequisites (M1 exit)

| item | status |
|---|---|
| A head_anime v2 + camera/control maps | done; visual G1a still provisional |
| B per-frame residual LDI (`(T,4,...)`, 512) | **blocked**; B rebuilding |
| C shader + real-data config/check | done |
| D rasterizer + parity | done |
| `data/b8/mingyue` 4 clips | done; residual missing |
| pilot_08 + legacy clips | A labels done; B segmentation/LDI pending |
| style code | fixed random 128-d placeholder; learn/bake later |

Do not start the 500-step run until `--check-data` exits 0 and the 2-step smoke
has finite gradients.

## 3. Vita path (current candidate)

A's `head_anime_vita` (CC0, 5,988 verts / 10,014 tris) is the current candidate.
Once A re-fits H3 camera/7D labels and renders Vita control maps:

```bash
.venv/Scripts/python.exe scripts/build_b8_dataset.py \
  --control-root runs/base_family/control_maps_vita \
  --h3-labels data/base_family/h3_vita \
  --residual-root data/residual/mingyue_vita \
  --out-root data/b8/mingyue_vita \
  --clips pilot_04_turn_pitch pilot_05_heldout pilot_06_expr \
          pilot_07_neutral pilot_08_heldout_turn \
  --val-clips pilot_05_heldout pilot_08_heldout_turn --force
```

Then run the same check/smoke/pilot commands with a Vita config
(`configs/neural_shader_mingyue_vita.yaml`) once B's v4 LDI exists. Do not
reuse A-v2 control maps or v3 residual for the Vita pilot.

## 4. Commands

```bash
# one-command orchestration
.venv/Scripts/python.exe scripts/run_m2_pilot.py --smoke-only
.venv/Scripts/python.exe scripts/run_m2_pilot.py --train --max-steps 500

# or step by step
.venv/Scripts/python.exe scripts/build_b8_dataset.py --force
.venv/Scripts/python.exe -m nru.train_shader --config configs/neural_shader_mingyue.yaml --check-data
.venv/Scripts/python.exe -m nru.train_shader --config configs/neural_shader_mingyue.yaml \
  --max-steps 2 --run-dir runs/neural_shader/mingyue_smoke
.venv/Scripts/python.exe -m nru.train_shader --config configs/neural_shader_mingyue.yaml \
  --max-steps 500 --run-dir runs/neural_shader/mingyue_pilot
```

## 5. Baselines

1. **2D student**: `runs/b5_asset_mingyue_hybrid_full/best.pth` on the same val
   clips (`pilot_05_heldout`, `pilot_08_heldout_turn`) with 18D motion. This is
   an out-of-domain baseline (the 2D model was trained on clip_000000/1), but it
   is the current deliverable to beat.

   Measured on 248 val frames (`runs/b8_m2/2d_baseline_val`):
   PSNR **18.85**, SSIM **0.560**, face PSNR **16.42**, face SSIM **0.442**,
   mask IoU **0.903**, eye MAE 0.177, mouth MAE 0.165. Front frames look close
   to target; the side-face comparison is the real differentiator.

   `pilot_08_heldout_turn` only (`runs/b8_m2/2d_baseline_val/pilot08_metrics.json`):
   all PSNR **17.58**, side PSNR **17.16** (21 frames, |yaw|>=0.5), face PSNR
   **17.05**, SSIM 0.608, char PSNR 14.74, flicker 0.441. The side panels show
   a blurred/double face and hair smear (`panel_pilot_08_heldout_turn_f025.png`,
   `..._f033.png`), even though PSNR is only ~0.5 dB lower than front. M2 must
   beat this visually, not just by PSNR: target side PSNR >= 18.66 (+1.5 dB),
   SSIM >= 0.64, no double face/hair smear.
2. **3DGS / offline teacher**: optional quality ceiling, not runtime. Do not
   block M2 on it.

## 6. Metrics

Use `nru/evaluate_shader.py` (all/front/side, face crop, part IoU, flicker) plus
`nru/evaluate_geometry.py` (silhouette/landmark/part, neutral, cross-talk).

| category | metric | target |
|---|---|---|
| appearance | side bucket PSNR vs 2D | >= +1.5 dB |
| appearance | side bucket SSIM vs 2D | >= +0.03 |
| appearance | face PSNR | report; no regression vs 2D |
| layering | hair/ear/headband part IoU | >= 0.80 |
| layering | face occlusion FP | < 5% |
| layering | double face / hair smear | visual pass on 20 turn frames |
| control | 7D direction | 7/7 correct |
| control | cross-talk | <= 0.1 normalized |
| control | neutral std | <= 0.02 |
| temporal | flicker ratio | 0.6–1.2x target |
| runtime | rasterizer + shader 512 | >= 30 fps desktop |

## 7. Ablations

| ablation | purpose |
|---|---|
| style code zeros vs random vs learned | is per-character conditioning active? |
| freeze adapter only vs unfreeze decoder2 | capacity vs overfit on 496 frames |
| context channels 48 vs 40 | MAC margin vs detail |
| neural texture 64 vs 128 | high-frequency hair/eye detail |
| with/without VGG perceptual | sharpness vs over-smoothing |
| residual LDI on/off | does hair/ear geometry actually help? |

## 8. Failure conditions

- `--check-data` still fails after B's LDI: fix the schema, do not train.
- 2-step smoke has non-finite gradients: fix data/normalization.
- Side-face PSNR not better than 2D after 500 steps: inspect base/residual
  alignment; do not add GAN/epochs blindly.
- Hair covers the face or double face persists: return to G1r, not shader.
- Head_anime still reads as a mannequin in the joint visual review: replace with
  a verified CC0 anime head template before claiming appearance quality.

## 9. Deliverables

- `runs/neural_shader/mingyue_pilot/{best.pth,metrics.csv,eval/}`
- side-by-side target | 2D | new | part/depth overlays on pilot_05/pilot_08
- `docs/results/b8_m2_report.md` with metrics, contact sheets, failure cases,
  exact commands, and a clear pass/fail on the side-face criterion.
