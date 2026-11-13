# M1 Brief C — Conditional neural shader

## Mission

Build the conditional neural shader skeleton and training path for Base Family
v2: base buffers + residual LDI + style code + motion -> RGB / alpha /
part_alpha.

Read first:
- `docs/spec/base_family_v1.md` (model I/O, runtime constraints, losses)
- `docs/results/b8_m0_review.md`
- `docs/spec/model-v0.md` (legacy constraints, only for comparison)

## Writable scope

Only:
- `nru/shader/**` (new)
- `nru/models/neural_shader.py` (new)
- `configs/neural_shader_*.yaml`
- `nru/train_shader.py`
- `scripts/train_shader.py`
- `tests/test_neural_shader.py`
- `docs/results/b8_shader.md`
- `runs/neural_shader/**`

Do not modify `nru/models/student.py`, `nru/train.py`, `nru/data/**`, Blender,
residual generator, runtime. Public file changes go through the main agent.

## Task C1 — model skeleton

Implement per contract:

```text
forward(base_buffers, residual_buffers, style_code, motion, camera)
  -> {rgb, alpha, part_alpha, optional layer_rgb/layer_alpha}
```

Requirements:
- base buffers: depth/normal/uv/part/alpha/visibility/landmark; residual LDI
  K=4 (depth/alpha/normal/uv/part/feature); style 128; motion 18 (phase 1 7D).
- part embedding 32x16; FiLM from style/motion; 1x1/3x3 convs only; no
  attention/BatchNorm; fixed 512/256; ONNX-friendly.
- backbone <=2M params; adapter <=0.5M; total <=2.5M; <=1.0 GMAC/frame at 512.
- straight alpha, sRGB; part_alpha 32 channels (training full res, runtime
  optional 1/4).
- geometry/base/adapter frozen; appearance only.

## Task C2 — losses / smoke training

- masked MSE/L1, part-weighted (face/eye/mouth/hair), VGG perceptual (torchvision
  weights available), temporal consistency, alpha/part BCE.
- No GAN in phase 1.
- Use synthetic/dummy buffers first; 100–500 step smoke must decrease loss and
  produce finite gradients.
- Add a config `configs/neural_shader_smoke.yaml`.
- When agent D's rasterizer and agent A's buffers are available, switch to real
  buffers with a small smoke run; do not start a long training run until M1 gate.

## Tests / docs

- `tests/test_neural_shader.py`: I/O shapes, dtype/range, part_alpha, gradient
  flow, style-conditioned output changes, ONNX export smoke (if feasible),
  no BatchNorm/attention.
- `docs/results/b8_shader.md`: architecture, params/MACs, smoke curves, failure
  cases, exact commands.

## Report

Report files changed, param/MAC counts, smoke loss, test results, and what the
main agent must integrate. If the model cannot meet the MAC/param budget, report
the actual numbers and the bottleneck instead of silently exceeding it.
