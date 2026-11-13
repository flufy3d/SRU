# B8 M2 pilot — FAIL (diagnostic)

Date: 2026-11-13  
Run: `runs/neural_shader/mingyue_pilot`  
Data: `data/b8/mingyue` (train 3 clips/372 frames, val 2 clips/248 frames)  
Checkpoint: `best.pth` (step 500, val best 0.4647)

## 1. Result

Training itself is stable:

- train loss 0.622 → 0.469; val best **0.4647**; `smoke_ok=True`.
- 60-step smoke: 0.687 → 0.563.
- No NaN/Inf; 0.163M params; 0.970 GMAC @512.

But the rendered output is not usable. On 14 held-out frames
(`scripts/export_shader_predictions.py`):

| metric | value |
|---|---:|
| PSNR | **13.49 dB** |
| SSIM | **0.448** |
| char PSNR | **10.76 dB** |
| face PSNR | **13.26 dB** |
| face SSIM | **0.432** |
| mask IoU | **0.765** |
| flicker ratio | **0.134** (over-smoothed) |

Visual: `runs/neural_shader/mingyue_pilot/previews/val_pilot_05_heldout_f000020.png`

Panels are target | composite | alpha | error. The prediction is a dark,
blurry blob; the face is distorted; alpha is blocky and does not match the
smooth target silhouette.

## 2. Root causes (ordered)

1. **Residual LDI is not usable.** B's per-frame LDI is schema-correct but
   visually broken: hair is a blocky cap/bangs, clothes are a rectangular
   shell, headband/ear fins are blobs, side layers are misaligned at 3/4/side.
   The shader is trained on this geometry; it cannot produce a coherent
   character.
2. **Base head is still a mannequin.** A's `head_anime` v2 is parity-correct
   and has curved eyes, but the cranium/face/neck are still stylized-mannequin,
   not H3-level. The shader has to invent most of the face from a blank base.
3. **Data scale/shape.** 372 train frames, 512, 0.163M shader; 500 steps is
   short. But the structural errors (blocky alpha, distorted face) are not
   explained by underfitting alone; the geometry inputs are wrong.
4. **Flicker ratio 0.134** means the prediction moves far less than the target;
   the shader is averaging/blurring, consistent with bad geometry/underfit.

## 3. Decision

- **Stop M2 training.** Do not add steps/GAN/perceptual weights to compensate
  for broken geometry.
- Return to **G1r** (residual visual) and **G1a** (head visual). M2 can resume
  only after a joint visual review of base + residual passes.
- Keep this run as a diagnostic; it is not a deliverable.

## 4. Required next steps

1. **B minimal smooth residual**:
   - continuous smooth hair cap fitted to A's scalp, cut by a smooth hairline;
   - curved bangs cards, not a rectangular block;
   - smooth clothes shell cut to the shoulder/neckline, not a rectangular torso;
   - defer ear fins/headband/accessories until the hair/clothes base is coherent;
   - preview on A's production `head_anime`, front/3/4/side;
   - add a visual gate that fails on blocky alpha/misalignment.
2. **A head visual**: one more focused pass on cranium/jaw/cheek/nose/eyelids,
   or switch to a verified CC0 anime head template.
3. **Optional generic base hair cap**: if B cannot produce a smooth per-character
   hair cap, add a shared smooth scalp/hair shell to the base (generic, not
   character-specific) and keep only bangs/side locks/ears/headband in residual.
4. **Re-run M2** only after G1a/G1r visual pass; then 500 steps + side-face
   comparison vs 2D baseline (`runs/b5_asset_mingyue_hybrid_full`).

## 5. Reproduce

```bash
# 500-step pilot
.venv/Scripts/python.exe -m nru.train_shader --config configs/neural_shader_mingyue.yaml \
  --max-steps 500 --run-dir runs/neural_shader/mingyue_pilot

# export 14 held-out panels + metrics
PYTHONPATH=. .venv/Scripts/python.exe scripts/export_shader_predictions.py \
  --checkpoint runs/neural_shader/mingyue_pilot/best.pth \
  --out runs/neural_shader/mingyue_pilot/previews \
  --frames 0 20 40 60 80 100 120
```
