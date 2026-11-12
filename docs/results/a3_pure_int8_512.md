# A3 pure INT8 — group/tile decoder and QAT (512 final)

Date: 2026-11-12  
Branch/worktree: `pure-int8-qat` (detached from `d013fc6`, tool worktree).  
Base checkpoint: `runs/a2p_512_final/best.pth` (read-only, not modified).  
Calibration data: `data/pool512/train` only. Validation: a deterministic 5 %
clip hold-out carved from `train` (30 clips / 3,600 frames); `combo_test` and
`mocap_test` were not used for calibration, scale selection or early stopping.

## 1. Conclusion

The pure-INT8 result is **not within the 1.0 dB gate**. The best held-out
pure-INT8 point in this branch is the QAT checkpoint exported with the
group/tile block decoder,
`runs/a2p_512_pure_int8_qat_nodec/int8_block8`:

| split | frames | float full | pure INT8 full | Δ full | float face | pure INT8 face | Δ face | bitwise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| held-out val | 16 | 42.6691 | 38.3656 | **-4.3036** | 43.4792 | 35.7387 | **-7.7405** | 0 |
| `combo_test` | 2 | 42.9332 | 38.7013 | **-4.2319** | 42.2621 | 35.3519 | **-6.9102** | 0 |
| `combo_test` | 120 | 40.3816 | 38.1131 | **-2.2685** | 36.3638 | 33.4194 | **-2.9444** | 0 |
| `combo_test` | 120 | 40.3816 | 38.1131 | **-2.2685** | 36.3638 | 33.4194 | **-2.9444** | 0 |

The PTQ block decoder (no QAT)
`runs/a2p_512_pure_int8_block8` is -4.8427 on the same val frames; the 200-step
pure-INT8 no-decoder QAT buys another **0.54 dB**. The previously accepted
mixed-precision QAT (INT8 weights + INT16 activations/tables) remains the
only ≤1 dB artifact; this branch does not relabel it as pure INT8. The
all-INT8 PTQ baseline on the same held-out val split is **-5.93 dB**, so the
block decoder + QAT buys **1.63 dB** there; on the historical 120-frame combo
Pareto the QAT artifact is **-2.27 dB** (float 40.3816 -> 38.1131), i.e.
1.27 dB over the 1 dB budget and 1.49 dB below the 39.60 dB gate.

## 2. Reproduced pure-INT8 baseline

`runs/a2p_512_pure_int8_repro` uses the historical `F_full` recipe
(`--act-per-channel char scene feat film --table-per-channel char scene
--dyn-table-dynamic`, p99.99, 128 train frames):

- `combo_test` 120 frames: float 40.3816, INT8 37.0143, **Δ 3.3673 dB**
  (the historical Pareto was -3.41 dB; the small difference is the current
  random-percentile sampler).
- Held-out val 16 frames: float 42.6691, INT8 36.5471, **Δ 6.1221 dB**.
- `bitwise.max_abs_diff == 0` on 2 frames / 41 tensors.

The val split is much harder than combo for this checkpoint; it is used only
for relative comparisons, never for the acceptance numbers.

## 3. New pure-INT8 decoder format

The decoder is the dominant quantizer. A static per-channel scale is a poor
fit because the face/edge pixels and the background differ by an order of
magnitude. The new format keeps every stored activation INT8 but uses one
scale per **(channel group, 8×8 spatial tile)**:

- 8 groups for the 24/48-channel hidden activations, 4/3 groups (one per
  channel) for the final char/scene output.
- A stored quarter-octave scale table `base[g] * 2**(-e/4)`, `e=0..31`.
  `base[g]` is the calibration group max / 127; the table covers 2^7.75.
- `q = clamp(round(x / table[g,e]), -127, 127)`.  No INT16 activation,
  table, weight or coordinate is used.
- A 1×1 conv is `int8 × int8 -> int32` per input group. The 8 group
  accumulators are combined with `s_in[g] * s_w[o]` (INT64/fixed-point in
  hardware; float64 in the NumPy/torch reference), then requantized to the
  output group/tile INT8 grid. The group-combine cost is 1,592 extra
  multiply-adds per pixel (20 % over the 7,729 decoder MAC/pixel).
- SiLU and sigmoid use 8-bit LUT banks indexed by `(group, exponent, q+127)`:
  `(8, 32, 256)` for SiLU, `(C_out, 32, 256)` for sigmoid. Banks are built
  from the same table, so the integer program is self-contained.
- All integer intermediates are `int32` MAC accumulators; only the group
  combine and the existing dyn add use INT64/float64, as documented in
  `docs/spec/a3-quantization.md`.

The NumPy reference and torch simulation are selected automatically when the
npz contains `decoder_block_json`; `evaluate_int` forces a bounded batch size.

## 4. Error localisation (held-out val, 16 frames)

Component drops, measured by inserting the exact grid into the float model
(`tmp/pure_int8/sim_block.py`; a component drop is not additive):

| component | Δ full (dB) | Δ face (dB) |
|---|---:|---:|
| FrameNet per-tensor (reference) | -5.38 | — |
| FrameNet per-channel | -4.12 | 4.67 |
| FrameNet per-channel **asymmetric** | -3.09 | 4.67 |
| decoder per-channel static | -5.52 | 7.12 |
| decoder 8×8 tile, **8 groups** (exact) | -0.85 | 1.90 |
| decoder 8×8 tile, 8 groups, quarter-octave table | **-1.02** | 2.13 |
| decoder per-channel base + one per-tile gain | -2.43 | 3.59 |
| warp heads per-channel alone | -0.54 | 3.22 |
| full block PTQ | **-4.84** | 8.61 |

The block decoder is no longer the bottleneck: its own drop is ~1 dB. The
remaining ~4.8 dB is the FrameNet per-frame 256-wide MLP (z / warp / dyn
heads), the integer FiLM, and the feature-table/dyn path. These are per-frame
vectors, so spatial tiles do not help, and per-channel INT8 is already close
to the uniform-quantizer limit for a Gaussian activation. The accepted
mixed-precision artifact escaped this by widening exactly these tensors to
INT16; that is not a pure-INT8 option.

## 5. QAT

`nru.qat` now supports a held-out `--val-fraction` carved from `train` and
per-channel FrameNet scales (`--act-per-channel all`). The selected pure-INT8
run is a `no_decoder` QAT (FrameNet + tables + dyn basis; FiLM/decoder frozen)
with distillation to the float teacher, 200 steps, batch 8, lr 5e-5 cosine,
96 calibration frames and a 64-frame held-out val check. It reached
**33.1735 dB fake-quant val PSNR** at step 200 (step 100: 33.1570). The
frozen checkpoint was exported with the group/tile block decoder:

```bash
python -c "from nru.qat import export_qat_checkpoint; \
export_qat_checkpoint('runs/a2p_512_pure_int8_qat_nodec/qat_model.pth', \
'runs/a2p_512_pure_int8_qat_nodec/int8_block8', decoder_block=True)"
```

The QAT decoder weight scales are re-derived raw for the block path (the
per-channel folded QAT scales are not used for those layers). The exported
artifact is pure INT8 and self-contained; `evaluate_int` + `Int8GroupReference`
+ `QuantizedGroupTorchModel` reproduce it with bitwise 0.

A longer 600-step run with 4 dataloader workers stalled after step 100; the
200-step run with `--num-workers 0` completed and is the recorded result.


## 6. Hardware cost (`runs/a2p_512_pure_int8_block8/int8.json`)

| item | value |
|---|---:|
| decoder MAC/pixel | 9,321 (7,729 base + 1,592 group combine) |
| MAC/frame @512 | 2,457,945,088 |
| GMAC/s @60 fps | 147.48 |
| DSP estimate (250 MHz, 2 MAC/DSP/cycle, 70 %) | 422 (base 350) |
| ALM (first order) | 1,055 |
| weights | 353,872 B |
| feature tables (INT8) | 7,864,320 B |
| dyn basis (INT8) | 14,155,776 B |
| LUT banks (8-bit) | 450,560 B (319,488 B block banks + frame/FiLM LUTs) |
| total parameter bytes | 22,831,980 B (21.8 MiB) |

No INT16 table or activation is present; `int8.json` records
`decoder_block`, the per-activation group count, the 32-exponent table and the
LUT-bank bytes.

## 7. Bitwise evidence

- `runs/a2p_512_pure_int8_qat_nodec/int8_block8/eval_combo_120/metrics_int8.json`:
  120 frames, 41 tensors, `max_abs_diff == 0`, Δ 2.2685 dB.
- `runs/a2p_512_pure_int8_block8/eval_combo_2/metrics_int8.json`: 2 frames,
  41 collected tensors, `max_abs_diff == 0`.
- Small-model test `tests/test_int_dyn.py::test_decoder_block_bitwise`: 3
  frames, every intermediate and final image, `max_abs_diff == 0`.
- `tests/test_int_dyn.py::test_frame_per_channel_bitwise`: vector FrameNet
  input scale / per-channel SiLU LUTs, `max_abs_diff == 0`.

## 8. Artifacts

```text
runs/a2p_512_pure_int8_repro/       # reproduced pure-INT8 baseline (symmetric)
runs/a2p_512_pure_int8_pcall/       # per-channel FrameNet/decoder PTQ
runs/a2p_512_pure_int8_block8/      # PTQ group/tile decoder
runs/a2p_512_pure_int8_qat_nodec/   # BEST: no-decoder QAT + block export
  qat_model.pth / qat_best.pth
  int8_block8/                      # pure INT8, bitwise 0
    eval_combo_2/metrics_int8.json
tmp/pure_int8/                      # diagnostics, sim logs, component ablations
```

No file in `D:/Projects/NRU` (main worktree) was modified. The float
checkpoint and `data/pool512` were read-only references.

## 9. Why the gate is not met

1. **FrameNet is a per-frame 36→256→256 MLP.** After the two SiLU layers the
   vectors are per-frame, so per-channel is the finest spatial grouping
   available. Uniform INT8 with a calibrated per-channel grid has ~0.5–0.8 %
   RMS error; the downstream FiLM/warp/dyn heads amplify it. The earlier
   component study already showed 2.19 dB for FrameNet alone; per-channel
   only recovers part of it.
2. **The accepted mixed artifact used INT16 exactly there** (feature tables,
   z/warp, FiLM, decoder). Reaching ≤1 dB on this model without those INT16
   tensors would require either a different architecture or a much stronger
   QAT that changes the FrameNet output distribution; the 200-step
   no-decoder run did not achieve that.
3. **The block decoder is working**. It is bit-exact, pure INT8, and reduces
   the decoder-only drop from 5.52 dB to 1.02 dB. The remaining error is not
   the decoder and cannot be fixed by adding more decoder scales.
4. **Per-group/tile scales are the practical pure-INT8 frontier** for this
   checkpoint. A per-channel per-tile variant is numerically better but
   cannot be folded into a standard INT8 MAC; group accumulators are the
   hardware-realizable form. The 8-group, 8×8, 32-exponent table is the best
   Pareto measured here.

The honest deliverable is therefore: a working pure-INT8 block decoder and
QAT/export infrastructure, bit-exact evidence, and a best pure-INT8 Pareto
of **-2.27 dB on the 120-frame combo subset** (38.1131 vs 40.3816), still
1.27 dB short of the 39.60 dB gate; the held-out val drop is -4.30 dB. This
is not a claim that the 1.0 dB gate is met. The mixed-precision artifact
remains the only accepted ≤1 dB result and is not presented as pure INT8.
