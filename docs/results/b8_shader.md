# B8 M1-C — Conditional neural shader (Base Family v2)

Date: 2026-11-13  
Status: skeleton + synthetic smoke complete; real-buffer integration pending M1 A/B/D.  
Contract: `docs/spec/base_family_v1.md` (model I/O §10, budgets §10, gates G1c).

## 1. Summary

| item | result | gate |
|---|---:|---|
| total params | **250,200** | <= 2.5M |
| shared backbone params | **179,208** | <= 2.0M |
| appearance adapter params | **70,992** | <= 0.5M |
| analytical MACs @512 | **0.970 GMAC/frame** | <= 1.0 |
| measured conv+matmul @512 | **0.914 GMAC/frame** | <= 1.0 |
| part_alpha @1/4 @512 | 0.848 GMAC/frame | runtime option |
| forward latency @512 (batch 1) | 7.5–21.9 ms (shared RTX 5080 Laptop, FP32; not a gate) | not a gate |
| 300-step smoke | loss **0.1367 -> 0.0216** (min 0.0199), finite grads | G1c smoke |
| tests | `tests/test_neural_shader.py` **24 passed** | G1c I/O/ops/ONNX |
| ONNX | opset 17, zero custom ops, onnxruntime parity <1e-4 | ONNX-friendly |

No GAN, no attention, no BatchNorm. Outputs are the character layer only:
straight alpha and sRGB `[0,1]`. Geometry/base buffers and agent A's identity
adapter are **not modified**; only the shared shader and the per-character
appearance adapter are trained.

## 2. Architecture

```text
base buffers (depth 1, normal 3, uv 2, part id 1, alpha 1, visibility 1,
              landmark 478x3)
  part id -> Embedding(32,16) ------------------------------+
  depth/far, normal, uv, alpha, visibility, part_emb(16)    |
        -> 1x1 16ch stem -> 1x1 16ch detail                  |
                                                             |
  1/8 avg-pool -> 1x1 16->48 -> 3x3 48 -> FiLM -> 3x3 48     |
                 -> FiLM -> 1x1 48->16 -> bilinear x8 -------+
                                                             |
residual LDI K=4 (depth/alpha/normal/uv/part/feature)        |
  per layer: 1x1 27->8 at 1/4 -> back-to-front alpha-over     |
  -> 1x1 8->16 -> bilinear x4 -------------------------------+
                                                             v
  concat(detail 16, context 16, part_emb 16) -> 1x1 48->16 -> FiLM
  + residual(16) -> 1x1 16->16 -> FiLM -> 1x1 16->16 -> FiLM
  -> appearance adapter (style FiLM + neural texture 16x64x64)
  -> 1x1 -> RGB 3 + alpha 1 (sigmoid)
  -> 1x1 -> part_alpha 32 (sigmoid; full res training, 1/4 runtime option)
```

Conditioning:

```text
style 128 -> MLP 64 -> 64 ┐
motion 18 -> MLP 64 -> 64 ├-> tanh sum -> cond 64 -> FiLM (5 blocks)
landmark 478*3 -> MLP   ┘
style 128 -> adapter latent 32 -> FiLM (decoder) + neural texture lookup by uv
```

Key choices and why:

* **Full-res path is 1x1 only.** A single full-res 3x3 conv with 48 channels
  costs ~85 MMAC; the local mixing is therefore done at 1/8 resolution and
  upsampled. This is the main reason the model fits under 1.0 GMAC.
* **Optional base RGB.** `model.base_rgb: true` prepends the per-character
  textured base RGB (`control.npz['rgb']`, 3 channels) to the stem input
  (24 -> 27 channels). This is the HiTem3D path: the shader refines the 4096 UV
  texture instead of reconstructing identity from geometry. `false` keeps the
  original 24-channel stem, state-dict keys and 15-input ONNX schema unchanged.
* **Residual LDI is projected at 1/4 resolution.** Per layer a shared 1x1 conv
  maps `[alpha, depth/far, normal, uv, part_emb, feature]` to 8 channels;
  layers are composited back-to-front with `weight = alpha * transmittance`.
  The composite is upsampled once. Order is explicit, not a 2D paint order.
* **Part embedding is one 32x16 table** used by the base path, every residual
  layer and the fusion concat. It has 512 parameters.
* **FiLM is generated from style + motion + landmarks**; the appearance
  adapter additionally uses only the 128-d style code. Style therefore changes
  the output even before training (`tests/test_neural_shader.py`).
* **Straight alpha:** `rgb` is not premultiplied; `alpha` is separate. Losses
  are computed in sRGB `[0,1]`.
* **Fixed resolution:** `strict_resolution: true` raises if the input spatial
  size differs from the configured 512 (or 256 LOD); ONNX graphs are exported
  per LOD with a fixed batch and resolution.

## 3. Parameters and MACs (actual)

Default config = `configs/neural_shader_512.yaml` / `ShaderModelConfig()`.
Measured with:

```bash
.venv/Scripts/python.exe -c "from nru.shader.model import NeuralShader, ShaderModelConfig; m=NeuralShader(ShaderModelConfig()); print(m.count_parameters(detail=True)); print(m.estimate_macs((512,512), detail=True))"
```

| group | params |
|---|---:|
| total | 250,200 |
| backbone | 179,208 |
| adapter | 70,992 |
| — part embedding | 512 |
| — conditioning (style/motion/landmark MLPs) | 113,792 |
| — base stem/detail | 672 |
| — context branch | 43,168 |
| — residual LDI projection | 368 |
| — decoder/fuse | 1,328 |
| — output heads | 648 |
| — FiLM projections | 18,720 |
| — adapter neural texture (16x64x64) | 65,536 |

| MAC block @512 | MMAC |
|---|---:|
| base stem (24->16, 1x1) | 100.66 |
| base detail (16->16, 1x1) | 67.11 |
| context (1/8, two 3x3 48ch + 1x1s + upsample) | 197.13 |
| residual LDI (K=4 @1/4 + upsample) | 34.60 |
| fuse (48->16, 1x1) | 201.33 |
| decoder (two 16->16, 1x1) | 134.22 |
| heads (RGBA + 32 part @512) | 150.99 |
| adapter (texture fetch + 16->16) | 83.89 |
| conditioning (per frame) | 0.15 |
| **total (analytical)** | **970.08** |
| measured `FlopCounterMode` conv+matmul | **913.97** |

The analytical number is conservative: it charges 4 MACs per bilinear output
channel for texture/upsample reads and 1 MAC per input channel for pooling.
`torch.utils.flop_counter` counts conv/matmul only (0.914 GMAC); the gap is
interpolation/pooling. `part_alpha_scale=0.25` lowers the estimate to
0.848 GMAC because the 32-channel head runs at 1/4 resolution.

With `model.base_rgb: true` (HiTem3D, 26 landmarks) the stem input grows from
24 to 27 channels: total **163,464** params, backbone **92,472**, adapter
**70,992**, analytical MACs **0.9826 GMAC** @512 (0.8609 at 1/4 part_alpha).
Still under the 1.0 GMAC budget.

Latency on the shared RTX 5080 Laptop (torch 2.11.0+cu128, FP32, batch 1,
random buffers, no rasterizer; other M1 agents were using the GPU during the
day, so these are indicative only):

| path | value |
|---|---:|
| shader forward @512 | 7.46 ms (isolated) – 21.9 ms (shared) |
| forward + backward @512 | 136.2 ms (isolated) – 446.1 ms (shared) |
| peak training memory @512 batch 1 | 599–970 MB |

The backward cost is dominated by `grid_sample` (neural texture) and the
bilinear upsampling; it is a training-only number and not the runtime target.
`runs/neural_shader/budget.json` records the latest measurement plus the
onnxruntime parity numbers.

## 4. Losses

Implemented in `nru/shader/losses.py`:

```text
L = 1.0  * masked MSE(rgb, target_rgb)
  + 0.5  * masked L1
  + 0.2  * alpha BCE(alpha, coverage)
  + 0.2  * part BCE(part_alpha, 32 soft part masks)
  + 0.01 * VGG16 perceptual (relu1_2/relu2_2/relu3_3 @128)
  + 0.01 * temporal smooth-L1(rgb_t, rgb_t+1) + alpha term
```

* **Masked MSE/L1**: weights are `coverage * part_weight(target part id)`.
  Part weights: body 1.0, face 2.0, eye 3.0, mouth 3.0, hair 1.5,
  accessory 1.2. Normalisation is per weighted pixel and per RGB channel.
* **VGG perceptual**: torchvision VGG16 ImageNet weights (cached locally),
  frozen, only used as a training loss; not exported and not counted in shader
  params/MACs. The input is the character over black (`rgb*alpha`).
* **Temporal consistency**: smooth-L1 between predictions for frame `t` and
  `t+1`, weighted by `alpha_t * alpha_t+1`; both RGB and alpha.
* **Alpha/part BCE**: alpha against soft coverage; part BCE normalises per
  sample by the number of active part classes so the 31 mostly-empty classes
  do not dominate.
* **No GAN** in phase 1.

Failure behaviour: if the VGG weights cannot be downloaded/loaded, training
prints a warning and disables only the perceptual term (documented failure
case; the cached run below did load ImageNet weights).

## 5. Smoke training (synthetic buffers)

Command:

```bash
.venv/Scripts/python.exe -m nru.train_shader --config configs/neural_shader_smoke.yaml
```

Config: 256x256, batch 8, 128 train frames / 32 val frames, 300 steps,
AdamW lr 2e-3 cosine, warmup 20, grad clip 1.0, full `part_alpha` (32 ch),
VGG + temporal on. Device: RTX 5080 Laptop. Runtime: 951.8 s (3.17 s/step;
the CPU procedural data generator dominates; no workers in this smoke).
`metrics.json` records the command, git commit/dirty flag, device, raw history
and parameter/MAC summaries for the gate audit.

Loss curve (`runs/neural_shader/neural_shader_smoke/metrics.csv`, plot:
`runs/neural_shader/neural_shader_smoke/loss_curve.png`):

| step | total | MSE | alpha BCE | part BCE | VGG | temporal |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.2323 | 0.00746 | 0.3414 | 0.3662 | 6.640 | 0.00095 |
| 50 | 0.0727 | 0.00273 | 0.0505 | 0.1261 | 2.625 | 0.00138 |
| 100 | 0.0358 | 0.00095 | 0.0287 | 0.0585 | 1.190 | 0.00084 |
| 200 | 0.0227 | 0.00045 | 0.0240 | 0.0431 | 0.574 | 0.00067 |
| 300 | 0.0199 | 0.00033 | 0.0235 | 0.0404 | 0.368 | 0.00066 |

First-window (5 logged rows) mean **0.13671** -> last-window mean **0.02155**;
minimum **0.01994**; 0 non-finite gradients. Validation (different dummy seed):
0.0530 @100, 0.0474 @200, 0.0480 @300; best `best.pth` at step 200. The
train/val gap is expected because the synthetic style/control palette is
re-sampled for validation; this is a **skeleton smoke**, not appearance
quality evidence.

A 20-step 512-shape run was also executed to validate the production shape:

```bash
.venv/Scripts/python.exe -m nru.train_shader --config configs/neural_shader_512.yaml \
  --max-steps 20 --run-dir runs/neural_shader/neural_shader_512_20step
```

Result: 20 steps, loss 0.2805 -> 0.1942, 0 non-finite gradients, 50.4 s,
`runs/neural_shader/neural_shader_512_20step/metrics.json`. Do **not** start a
long 512 run before the M1 gate.

## 5.1 M2 mingyue readiness (data only, no long run)

Config: `configs/neural_shader_mingyue.yaml` (`data.kind: base_family`,
`root: data/b8/mingyue`, `split: train`, `val_split: val`, 512, batch 2,
`num_workers: 0`, 500-step pilot cap, `part_alpha_scale: 1.0`,
`landmark_dim: 26`, `freeze_prefix` commented).

Data check (no training):

```bash
.venv/Scripts/python.exe -m nru.train_shader \
  --config configs/neural_shader_mingyue.yaml --check-data
```

Current result (2026-11-13, exit code **0**; B's per-frame LDI has landed):

```text
train: frames=372 clips=3
  train/pilot_04_turn_pitch   frames=124 masks=124 residual=yes part_masks=yes base_rgb=MISSING
  train/pilot_06_expr         frames=124 masks=124 residual=yes part_masks=yes base_rgb=MISSING
  train/pilot_07_neutral      frames=124 masks=124 residual=yes part_masks=yes base_rgb=MISSING
val:   frames=248 clips=2
  val/pilot_05_heldout        frames=124 masks=124 residual=yes part_masks=yes base_rgb=MISSING
  val/pilot_08_heldout_turn   frames=124 masks=124 residual=yes part_masks=yes base_rgb=MISSING
base: depth(1,512,512) normal(3,512,512) uv(2,512,512) part(1,512,512)
      alpha(1,512,512) visibility(1,512,512) landmark(26,3)
      rgb(3,512,512) zeros (geometry-only fallback)
target: rgb(3,512,512) alpha(1,512,512) part_masks(32,512,512)
        part_masks_range=(0,1) part_max=27
residual: depth(4,1,512,512) alpha(4,1,512,512) normal(4,3,512,512)
          uv(4,2,512,512) part(4,1,512,512) feature(4,4,512,512)
style_code: (128,) norm=5.52 all_zero=False
clip-level split: no train/val overlap
WARNING: base RGB absent; geometry-only fallback is used (model.base_rgb=false)
DATA CHECK: PASS
```

The check lists every missing `residual.npz` and exits 2 without a traceback;
training is refused while required data is absent. The archived output is
`runs/neural_shader/mingyue_data_check.log`. A temporary dataset copy without
residual is covered by `test_check_data_missing_residual_exit_code`, so the
exit-2 path stays tested even when the real data is complete.

`BaseFamilyShaderDataset` now:
- memory-maps `part_masks.npy` per clip and normalises uint8 0/255 to `[0,1]`;
- reads residual frames directly from the uncompressed npz member by zip seek
  (`_ResidualFrameReader`), instead of loading B's ~3 GB/clip `residual.npz`
  into RAM. Real smoke time dropped from ~310 s to ~17 s.

With the 26-landmark config the model is smaller than the 478-landmark default:
total **163,416** params (backbone 92,424 / adapter 70,992), analytical MACs
**0.970 GMAC** @512 (0.848 at 1/4 part_alpha). A single forward on the real
base/part buffers returns `rgb(1,3,512,512)`, `alpha(1,1,512,512)`,
`part_alpha(1,32,512,512)`; this validates the M2 I/O path, not appearance
quality.

Schema mismatches found and handled:

| mismatch | current handling |
|---|---|
| `landmark` is **26×3**, not 478×3 from `base_family_v1.md` section 4 | mingyue config uses `model.landmark_dim: 26`; check prints a contract warning |
| `style_code.npy` was all zeros, now populated (norm 5.52) | check warns only when all-zero; current data is usable |
| `part_masks.npy` is uint8 0/255, `(T,32,512,512)`, ~1 GB/clip | wrapper normalises to `[0,1]` and mmaps the file |
| residual `npz` is ~3 GB/clip, uncompressed | lazy per-frame zip seek; no full-clip load |
| B's static `data/residual/mingyue/residual.npz` asset (`ldi_rgba` 4×256×256×4, `ldi_depth` 4×256×256) | not consumed; the per-clip per-frame `depth/alpha/normal/uv/part/feature` files are the training input |
| clip ids are prefixed `train/...` / `val/...` in `BaseFamilyDataset` | harmless; split policy still comes from `split.json` / clip path |

A real-data pytest smoke now runs 2 steps on the real dataset
(`test_mingyue_real_data_smoke`) and skips only if a residual file is missing
or is being rewritten/invalid zip:

```bash
.venv/Scripts/python.exe -m pytest tests/test_neural_shader.py -q -rs
# 24 passed (real smoke included)
```

### Vita variant (config only)

`configs/neural_shader_mingyue_vita.yaml` is a copy of the mingyue config with
`run_name: neural_shader_mingyue_vita`, `data.root: data/b8/mingyue_vita` and
`data.style_code: data/b8/mingyue_vita/style_code.npy`; model/loss/train
settings are unchanged (512, batch 2, 500 steps, `landmark_dim: 26`). Vita uses
the Base Family v2 base + B's v4 residual. The dataset does not exist yet, so
the check exits 2 with:

```text
MISSING dataset root: data\b8\mingyue_vita
Action: A/B must produce the Base Family v2 base buffers, per-frame residual LDI
and part masks under this root before --check-data or training can pass.
DATA CHECK: FAILED
```

No Vita dataset was created and no training was started.

### HiTem3D variant (config only)

`configs/neural_shader_mingyue_hitem3d.yaml` is the Vita config with
`model.base_rgb: true` and the HiTem3D root/style paths. It feeds the real
per-character 4096-UV base RGB into the shader stem so the shader refines the
identity texture instead of reconstructing it from geometry.

A/B must provide, in every clip's `control.npz`:

```text
rgb: (T,3,512,512) uint8 (0..255) or float16 (0..1)
     same T / 512 resolution / frame order as depth/normal/uv/part/alpha
```

The loader normalises uint8 to `[0,1]`, clamps float values, and falls back to
zeros with `has_base_rgb=False` when `model.base_rgb` is false. With
`model.base_rgb: true`, `--check-data` and training fail clearly if `rgb` is
missing/invalid.

Current check (dataset root absent; expected exit 2):

```text
MISSING dataset root: data\b8\mingyue_hitem3d
Action: A/B must produce the Base Family v2 base buffers, per-frame residual LDI
and part masks under this root before --check-data or training can pass.
DATA CHECK: FAILED
```

A probe against the existing `data/b8/mingyue` (which has no `rgb`) with
`base_rgb: true` reports per-clip `base_rgb=MISSING` and exits 2 with:

```text
model.base_rgb=true but control.npz['rgb'] is missing/invalid; expected (T,3,512,512) uint8/float16
```

No HiTem3D dataset was created and no training was started.

## 6. ONNX

Command:

```bash
.venv/Scripts/python.exe -m nru.shader.onnx \
  --config configs/neural_shader_512.yaml \
  --output runs/neural_shader/shader_512.onnx --check
```

Result: 1.72 MB ONNX file, opset 17, legacy TorchScript exporter
(`dynamo=False`), onnxruntime `CPUExecutionProvider` parity on
`rgb/alpha/part_alpha` max abs < 1e-4. The graph has no custom ops,
no attention, no BatchNorm. Inputs (15) are the flat shader-v1 tensors:
`base_depth`, `base_normal`, `base_uv`, `base_part` (int64), `base_alpha`,
`base_visibility`, `landmark`, `residual_depth`, `residual_alpha`,
`residual_normal`, `residual_uv`, `residual_part` (int64),
`residual_feature`, `style_code`, `motion`. Export is per LOD/fixed batch;
the runtime must re-export for 256 or another batch size. With
`model.base_rgb: true`, one additional final input `base_rgb` `(B,3,H,W)` is
appended; the no-RGB graph keeps exactly the 15 inputs above.

Tests: `test_onnx_export_and_parity` exports a 32x32 tiny model and checks
numerical parity; it also exports the `part_alpha_scale=0.25` LOD variant.
The legacy exporter emits a deprecation warning in torch 2.11; pin the export
path until the runtime moves to `torch.export`/opset 17 dynamo export.

## 7. Tests and commands

```bash
# Shader contract tests (24 passed, including the real 2-step smoke)
.venv/Scripts/python.exe -m pytest tests/test_neural_shader.py -q -rs

# M2 mingyue data validation (no training)
.venv/Scripts/python.exe -m nru.train_shader \
  --config configs/neural_shader_mingyue.yaml --check-data

# Whole repository at the time of writing (2026-11-13)
.venv/Scripts/python.exe -m pytest -q -rs
# 313 passed, 7 skipped
# skips: missing checkpoint/mediapipe/midteacher data + identity-fitted head skip
```

Coverage in `tests/test_neural_shader.py`:

* I/O shapes/ranges; 32-channel part alpha; optional full-res
  `layer_rgb/layer_alpha` (K=4).
* Fixed-resolution rejection; motion shape; `control7_to_motion` padding.
* No BatchNorm/attention; every `Conv2d` is 1x1 or 3x3, groups=1.
* Budget: backbone <=2M, adapter <=0.5M, total <=2.5M, MACs <=1.0 GMAC;
  part embedding is exactly 32x16 and K=4.
* Style/motion/part/residual inputs change the output.
* Base RGB: uint8/float normalization, absent fallback when
  `model.base_rgb=false`, required-input error when true, RGB model forward,
  ONNX export/parity with the 16th `base_rgb` input, HiTem3D config load and
  missing-root `--check-data` exit 2.
* Finite gradients; key modules (`base_stem`, `decoder1`, `part_head`,
  `adapter.texture`, style MLP) receive non-zero gradients.
* Masked MSE/L1/BCE behaviour, temporal term zero for identical outputs,
  VGG random-weight smoke, ONNX export + onnxruntime parity.
* `BaseFamilyShaderDataset` wrapper: target part argmax, 7D->18D padding,
  same-clip temporal pairing.
* `--check-data` exit codes: a temporary dataset copy without `residual.npz`
  exits 2 with the missing-file list; the complete real dataset exits 0
  (asserted through `main()` and a subprocess CLI call).
* Real mingyue smoke (`test_mingyue_real_data_smoke`): runs 2 steps with finite
  gradients when the residual files are stable; skips only on a concurrent
  rewrite / invalid transient zip.
* 30-step end-to-end training on dummy buffers: loss decreases and no
  non-finite gradients.

## 8. Integration notes for the main agent

```python
from nru.models.neural_shader import NeuralShader, ShaderModelConfig
# or: from nru.shader import NeuralShader, ShaderModelConfig
```

1. **Real buffers**: `nru/shader/data.py::BaseFamilyShaderDataset` wraps the
   main-agent `BaseFamilyDataset` (`control.npz` base buffers, `residual.npz`
   K=4 LDI, automatic `part_masks`) and requires `data.kind: base_family`,
   `data.root`, `data.split` / `data.val_split`, and `data.style_code` (npy
   per-character style). It memory-maps `part_masks.npy` and refuses training
   until every clip has `residual.npz`; use `--check-data` first. The current
   M2 config is `configs/neural_shader_mingyue.yaml`.
   `NpzShaderDataset` is the flat per-frame fallback. It expects keys listed in
   its docstring (`base_depth`, `residual_alpha`, `target_rgb`,
   `target_part_masks`, `style_code`, `motion`, ...), pairs `frame_index` with
   the next frame in the same `clip_id`, and pads a 7D control to 18D. If
   buffers arrive as the sample-v1 list `residual.layers`,
   `stack_residual_layers(layers)` converts it to the batched
   `(B,K,C,H,W)` tensors the model takes. The schema is deliberately tolerant
   until A/B freeze the writer; do not treat it as final.
2. **Checkpoint**: `best.pth` / `last.pth` contain `model_config`, `model`,
   `optimizer`, `global_step`, `val_loss`, `config`. `NeuralShader` can be
   rebuilt with `ShaderModelConfig.from_config(payload["model_config"])`.
3. **Per-character fitting**: `train.freeze_prefix: "adapter."` trains only
   the appearance adapter/neural texture (optimizer only receives trainable
   params); a list such as `["adapter.", "decoder2."]` also unfreezes the last
   decoder block for the documented underfit case. The default trains the
   whole shader. The style code is an input, not a parameter, so the asset's
   `style_code.npy` must match at bake/run time.
4. **Runtime part_alpha**: set `model.part_alpha_scale: 0.25` for a 1/4
   resolution part head. Training should keep 1.0. The runtime output shape
   then is `[B,32,H/4,W/4]`; RGB/alpha stay full res.
5. **Camera**: the argument is accepted for API parity but the shader uses
   fixed `near`/`far` from config for depth normalization (contract allows
   fixed near/far). Camera tensors must not be added to the ONNX graph until
   the parallax milestone.
6. **Agent A/B/D dependencies**: 512 base buffers, K=4 residual LDI
   (`depth/alpha/normal/uv/part/feature`), automatic 32-channel part masks,
   per-character style code, and agent D's rasterizer output. Switching from
   dummy to real buffers is a new config (`configs/neural_shader_mingyue.yaml`)
   plus `--check-data` and a 1-2 step smoke, not a code change.

## 9. Failure cases and known limits

* **Synthetic smoke is not appearance evidence.** The target is procedural
  and low-frequency; the 0.020 loss only proves the model/loss/gradient path
  works. Do not quote it as PSNR/SSIM or compare to A2+.
* **MAC margin is thin but passes.** Analytical 0.970 GMAC includes
  conservative bilinear/pooling charges; measured conv+matmul is 0.914 GMAC.
  If the gate uses a counter that also charges every elementwise op, the
  number will differ; report both and keep the 1/8 context branch if more
  margin is needed (context 48 -> 40 saves ~60 MMAC).
* **Backward is slow** (136–446 ms/step at 512 batch 1 depending on GPU
  contention) because of `grid_sample` backward and upsampling; forward is
  7.5–21.9 ms. Do not use these numbers as a runtime benchmark; the runtime
  only runs the forward/ONNX graph.
* **Determinism off by default.** CUDA `grid_sample` backward uses atomics;
  `torch.use_deterministic_algorithms(True)` will raise for it. The shader
  training config therefore defaults to `determinism: false`.
* **VGG weights network dependency.** If ImageNet weights are not cached and
  download fails, the perceptual term is disabled with a warning. The
  reported smoke used cached `vgg16-397923af.pth`.
* **Part alpha is not normalised.** 32 independent sigmoids can overlap; the
  loss uses per-class BCE and the runtime should argmax or normalise before
  compositing. `part_alpha` at 1/4 is an output option, not an input to the
  loss.
* **Fixed resolution/batch in ONNX.** Exporting at 512 does not produce a
  256 or dynamic-batch graph; re-export per LOD.
* **Iteration cost.** The synthetic generator is Python/PyTorch CPU code; the
  300-step smoke took 951.8 s with `num_workers: 0`. Real training must use
  agent A/B's cached buffers or DataLoader workers; the model itself is not
  the bottleneck (7.5–21.9 ms forward on a shared GPU).
* **One style code per dataset.** `BaseFamilyShaderDataset` applies a single
  `data.style_code` to every frame, which matches per-character training; a
  mixed-character dataset needs a per-clip style lookup (not implemented).
  The current `data/b8/mingyue/style_code.npy` is populated (norm 5.52);
  `--check-data` still warns if a future code is all zeros.
* **Landmark schema mismatch.** A's v2 `control.npz` provides 26 named
  landmarks, not the 478 MediaPipe-compatible points in `base_family_v1.md`
  section 4. The mingyue config sets `model.landmark_dim: 26`; reconcile the
  contract before freezing the M2 asset/ONNX.
* **Residual format.** B's per-clip per-frame `residual.npz` files are now
  present (`depth/alpha/normal/uv/part/feature`, `(T,4,C,512,512)`) and are
  read lazily by zip seek. B's separate static asset
  `data/residual/mingyue/residual.npz` (`ldi_rgba` 4×256×256×4,
  `ldi_depth` 4×256×256) is not the shader training input.
* **Part-mask storage is large.** `part_masks.npy` is uint8 0/255,
  `(T,32,512,512)` (~1 GB per 124-frame clip). The loader mmaps it and
  normalises per frame; do not use `BaseFamilyDataset(load_part_masks=True)`
  in shader training, which would hold ~1 GB per clip in RAM.
* **Residual files are large.** Each per-clip `residual.npz` is ~3 GB
  uncompressed; the loader seeks per frame instead of loading the clip. If B
  starts writing compressed npz entries, the reader rejects them with a clear
  schema error; per-frame LDI should stay `ZIP_STORED`.
* **Real-buffer resolution must match.** `BaseFamilyShaderDataset` resizes the
  RGB frames via `ClipDataset` but does not resample `control.npz` /
  `residual.npz`; the base/residual buffers must already be at the model
  resolution (512 for the production config).
* **`freeze_prefix` is a simple prefix filter**, not a per-module freeze API;
  `"adapter."` is the intended per-character mode. It does not change the
  exported graph.
* **Legacy ONNX exporter warning** in torch 2.11. The exported graph is
  validated with onnxruntime; a future move to `dynamo=True` needs a new
  parity run.
* **Landmark MLP is 113k params** of the 179k backbone. It is cheap per frame
  and keeps the 478-point interface; if the runtime drops landmarks, the
  model config must change and the checkpoint is no longer compatible.

## 10. Files changed

New:

```text
nru/shader/__init__.py
nru/shader/blocks.py
nru/shader/model.py
nru/shader/data.py
nru/shader/losses.py
nru/shader/onnx.py
nru/models/neural_shader.py
nru/train_shader.py
scripts/train_shader.py
tests/test_neural_shader.py
configs/neural_shader_smoke.yaml
configs/neural_shader_512.yaml
configs/neural_shader_mingyue.yaml
configs/neural_shader_mingyue_vita.yaml
configs/neural_shader_mingyue_hitem3d.yaml
docs/results/b8_shader.md
runs/neural_shader/neural_shader_smoke/{metrics.csv,metrics.json,best.pth,last.pth,loss_curve.png}
runs/neural_shader/neural_shader_512_20step/{metrics.csv,metrics.json,best.pth,last.pth}
runs/neural_shader/shader_512.onnx
runs/neural_shader/budget.json
runs/neural_shader/mingyue_data_check.log
runs/neural_shader/hitem3d_data_check.log
runs/neural_shader/hitem3d_missing_rgb_probe.log
```

No changes to `nru/models/student.py`, `nru/train.py`, `nru/data/**`,
Blender/residual/runtime code, or public `__init__.py` files.
