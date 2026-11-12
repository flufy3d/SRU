# A3 — shared-exponent INT8 program (`bfp`) for the 512 final student

Date: 2026-11-12  
Branch/worktree: `pure-int8-qat` (continues `docs/results/a3_pure_int8_512.md`).  
Base checkpoint: `runs/a2p_512_final/best.pth` (read-only, also the QAT teacher).  
Code: `nru/bfp.py` (exporter + NumPy integer reference), `nru/bfp_torch.py`
(independent PyTorch integer simulation), `nru/bfp_qat.py` (distillation QAT),
`tests/test_bfp.py`, `nru/evaluate_int.py` (auto-selects the bfp classes).

## 1. Conclusion

Both gates are met with every **per-pixel** multiply INT8 × INT8 and every
stored table INT8. Full-split acceptance, same protocol and float baseline as
`docs/results/a3_qat_512.md` (`nru.evaluate_int`, 8-frame bitwise check):

| artifact | per-frame path | split | frames | float | int8 | Δ full | Δ face | int8 IoU | bitwise |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`runs/a2p_512_bfp_qat_f16_C/int8_best`** (QAT) | 16 bit | `combo_test` | 1,200 | 40.5810 | 40.3095 | **0.2715** | 0.3148 | 0.997920 | 0 |
| | | `mocap_test` | 600 | 48.4626 | 47.8794 | **0.5832** | 0.4840 | 0.999917 | 0 |
| `runs/a2p_512_bfp_ptq_f16` (PTQ, no training) | 16 bit | `combo_test` | 1,200 | 40.5810 | 40.2363 | 0.3447 | 0.3508 | 0.997887 | 0 |
| | | `mocap_test` | 600 | 48.4626 | 47.6576 | 0.8050 | 0.6454 | 0.999865 | 0 |
| `runs/a2p_512_bfp_qat_f8_C/int8_best` (QAT) | 8 bit | `combo_test` | 1,200 | 40.5810 | 39.9284 | 0.6526 | 1.0739 | 0.997731 | 0 |
| | | `mocap_test` | 600 | 48.4626 | 47.0211 | **1.4415** | 1.7611 | 0.999664 | 0 |
| `runs/a2p_512_bfp_ptq_f8` (PTQ) | 8 bit | `combo_test` | 1,200 | 40.5810 | 39.8873 | 0.6937 | 1.1583 | 0.997692 | 0 |
| | | `mocap_test` | 600 | 48.4626 | 46.8346 | **1.6280** | 2.0124 | 0.999625 | 0 |

For reference, on the same splits: the previous pure-INT8 best
(`a2p_512_pure_int8_qat_nodec/int8_block8`) is -2.27 dB on a 120-frame combo
subset with no mocap number; the accepted mixed-precision artifact (INT16
activations and tables everywhere) is -0.2855 / -0.6574.

What is and is not INT8 in the accepted row:

* **INT8**: every weight a multiplier sees (FrameNet, FiLM generator, the
  three decoder layers as applied per pixel); both feature tables and the
  dyn basis; every operand of every per-pixel multiply (99.26 % of the
  frame's multiply-accumulates); the per-frame dyn blend (0.70 %).
* **8-bit mantissa + shared exponent, not a plain INT8 tensor**: the per-pixel
  activations. Each channel group of a pixel carries one 4-bit power-of-two
  exponent (9.33 bits per activation). §3 explains why this costs shifts, not
  multipliers.
* **16 bit**: FrameNet activations and the conv0 master weights, i.e. the
  once-per-frame path — 353,536 MACs per frame, 707,072 of 2,015,808,000
  (0.035 %) when counted as two INT8 limbs. This is the one place the result
  is *not* single-byte INT8, and the `frame_bits=8` rows show what it buys.

So this is not the textbook "one INT8 per activation, static scale" program of
`docs/spec/a3-quantization.md`, and it is not presented as such. It is a
program whose multipliers, tables and per-pixel operands are 8 bit, at
346 DSP (nominal estimate, vs 350 for the per-tensor INT8 baseline, 422 for
block8 and 700 INT16-equivalent for the accepted mixed artifact).

## 2. Where the 3.4 dB went (measured)

Float model with one quantizer inserted at a time, 32 frames of the 5 % train
hold-out (`tmp/pure_int8v2/exp1_components.py`; "noise" is the PSNR of the
quantized output against the *float* output, so it is independent of the
model error; a 1 dB drop needs roughly ≥ 46 dB on combo and ≥ 54 dB on
mocap):

| quantizer | noise (dB) | note |
|---|---:|---|
| warp nodes per-tensor INT8 **+ upsampled warp re-rounded to INT8** (as exported) | 46.95 | the largest single item |
| warp nodes per-tensor INT8, upsampled in fixed point | 51.49 | |
| warp nodes per-node affine INT8, upsampled in fixed point | 57.96 | best single-byte form |
| warp nodes 12 bit / 16 bit | 75.35 / 93.44 | |
| FiLM gain INT8 | 49.99 | |
| FiLM gamma/beta INT8 | 52.09 | |
| decoder, static per-channel INT8 (6 tensors) | 44.35 | |
| decoder, 8×8-tile / 8-group block FP (previous design) | 56.81 | |
| FrameNet input INT8 | 58.94 | face 49.92 |
| FrameNet hidden INT8 (pre + post) | 57.25 | |
| `char.feat_sum` INT8 | 55.97 | |
| sampled feature rounded to the table grid | 61.12 | |
| decoder weights INT8 rows | 61.27 | |
| feature tables INT8 | 64.59 | |
| 8-bit output | 59.48 | unavoidable |

Three findings changed the design:

1. **The character warp spans ±98 px** (`exp0_ranges.py`: per-tensor |max|
   97.7 px, per-node span mean 82 px). One INT8 code is 0.77 px per tensor or
   0.32 px per node, and the reference rounded the *upsampled* field back to
   that grid at every pixel, turning a smooth displacement into a staircase.
   This is arithmetic, not training: an 8-bit code cannot resolve a ±98 px
   motion any finer, and the hold-out noise only clears 63 dB at 10 bits
   (0.19 px) and 75 dB at 12 bits (0.05 px).
2. **Most of the remaining loss was rounding that no multiplier needs**: FiLM
   gain/beta as INT8 tensors, pre-activations rounded to INT8 before the LUT,
   the sampled feature rounded twice more before conv0.
3. **The block decoder was already near the floor** (56.8 dB, not the
   bottleneck) once measured against the float output on representative
   frames. The 16 "held-out val" frames of the previous report are
   `linspace` over 30×120 frames: eight are frame 0 of a clip — the exact
   neutral pose (motion = 0) eight times — and eight are frame 119. They
   score 42.7 dB float against 36.8 dB for 32 frames spread over the clips,
   which is why their dB drops look larger than the combo ones.

## 3. The integer program

All arithmetic after the float→integer input conversion is integer (int64
containers; the reference asserts every MAC accumulator fits INT32).

| stage | program |
|---|---|
| input | per-channel, `frame_bits` wide |
| FrameNet | INT8 rows × activations → INT32; accumulator scaled to Q12 → 65,536-entry SiLU LUT; activations Q12 INT16 (`frame_bits=16`) or per-channel unsigned 8 bit (`frame_bits=8`) |
| warp | `frame_bits=16`: head accumulator → Q16 node offset directly; `8`: per-node affine UINT8 code → Q16. **Upsampled in Q16** (no staircase) |
| tables | INT8 per channel; bilinear with 8-bit fractions, accumulator kept (INT8 × 9 bit × 9 bit < 2²⁶) |
| dyn | INT8 coefficients × INT8 basis → INT32 → per-frame INT8 table with a per-frame/channel scale (as before); sample × Q16 taper, aligned add in the accumulator domain |
| conv0 input | the sample accumulator in Q8 of the table LSB → **INT8 mantissa, one right-shift exponent per group of 3 channels and pixel** (one rounding instead of four) |
| FiLM | generator INT8 rows → gain Q12 / beta; **folded into conv0 once per frame**: `W' = Wm·gain` re-quantized to INT8 rows (exact per-row normalisation), `b' = b + Wm·beta` INT32. No per-pixel FiLM multiply |
| conv0 / conv2 / conv4 | per exponent group an INT8 × INT8 accumulator; groups combined by **left shifts**; INT32 |
| conv2 / conv4 weights | INT8 mantissa + one static 2-bit exponent per (output channel, 3 inputs), added to the same group shift |
| SiLU / sigmoid | accumulator × M >> S → Q10 → 16,384-entry LUT (identity above 8, zero below −8); the pre-activation is never stored |
| hidden activation | LUT output + 285 (so it is ≥ 0) → **UINT8 mantissa, one exponent per group of 3 channels and pixel** |
| output | 8-bit RGB / alpha, integer composition (unchanged) |

Why shared exponents cost nothing in DSP: a layer is
`acc[o] = Σ_g (Σ_{c∈g} Wq[o,c]·q[c]) << (j_g + k_og)`. The inner sums are the
same INT8 × INT8 MACs as before; the outer sum is a shift-add. block8 needed
1,592 wide multiplies per pixel for the same job because its scales were
quarter-octave reals and its combine ran in float64; here every scale is a
power of two and the reference is integer-only. The exponent is chosen per
pixel from the group maximum (a priority encoder), so there is no spatial
tile, no tile buffer and no tile-ordered rendering.

`frame_bits` is the only switch that changes operand widths, and only on the
per-frame path. An INT8 × INT16 product is exactly two INT8 × INT8 products
(`x = 256·hi + lo`), so `frame_bits=16` runs on the same multipliers in two
passes.

## 4. Cost (`int8.json`)

| | bfp (this) | block8 | mixed INT16 (accepted) | per-tensor INT8 |
|---|---:|---:|---:|---:|
| MAC / pixel | 7,633 | 9,321 | 7,729 (INT8×INT16) | 7,729 |
| GMAC/s, 512²@60 | 120.95 | 147.48 | 122.44 | 122.44 |
| DSP estimate (250 MHz, 2 MAC/DSP, 70 %) | **346** | 422 | 350 nominal / 700 INT16-equiv. | 350 |
| feature tables | 7,864,320 B | 7,864,320 B | 15,728,640 B | 7,864,320 B |
| LUTs | 180,224 B | 450,560 B | 524,288 B | 2,048 B |
| total parameters | 22,556,908 B | 22,831,980 B | 30,770,028 B | ≈22.4 MB |
| combo / mocap Δ (dB) | 0.27 / 0.58 | 2.27 (120 f) / — | 0.29 / 0.66 | 3.41 (120 f) / — |

Per pixel the program also has 2,416 shift-combines (no multiplier), 199
requantize multiplies (`acc·M >> S`, one per activation — present in every
INT8 pipeline and not counted as MACs by the per-tensor inventory either) and
199 LUT lookups. Per frame: FrameNet 345,088 MACs (×2 limbs), FiLM fold 8,448,
dyn blend 14,155,776 (INT8 × INT8).

## 5. QAT

`nru.bfp_qat` trains the float parameters through the same quantizers the
exporter applies, with every scale and block exponent frozen from the float
model and stored in the checkpoint. The loss is a pure float-teacher
distillation, `MSE(qat_image, float_image)`; batches are motion vectors (no
images), half of them convex mixes of two train vectors.

Accepted run: scope decoder + FiLM + feature tables + FrameNet weights, 1,500
steps, batch 8, Adam 1e-4 (tables ×10), cosine to 5 %, 64 hold-out frames
every 100 steps. Hold-out noise 55.01 → 55.78 dB at step 1,400 (selected);
the exported integers reproduce the fake forward to 64–65 dB with 97–98 % of
output pixels identical.

Two observations:

* The hold-out curve moves ±0.3 dB between adjacent checkpoints even at the
  final learning rate: single weights crossing an INT8 rounding boundary are
  visible at this noise level. The selected checkpoint is the hold-out
  minimum; `int8_last` (55.18 dB) is kept for comparison.
* The static weight-block exponents are a PTQ-only gain of the same size as a
  decoder-only QAT (54.43 → 55.00 dB hold-out; mocap 0.947 → 0.805 dB) and
  were added after the first QAT runs showed that oscillation.

## 6. `frame_bits=8`: every FrameNet activation a single byte

With `frame_bits=8` every FrameNet tensor is one byte: per-channel INT8
input, per-channel UINT8 hidden activations, INT8 `z`, and a per-node affine
UINT8 warp code (the best single-byte form of §2, converted to Q16 and
upsampled in fixed point). The conv0 master weights are INT8 too, so the
folded rows are rounded twice. The per-pixel path is unchanged.

| | combo Δ | mocap Δ | hold-out noise |
|---|---:|---:|---:|
| PTQ | 0.6937 | 1.6280 | 51.22 dB |
| QAT (same recipe, hold-out best at step 1,300) | 0.6526 | 1.4415 | 51.80 dB |

**Combo passes with every activation a single byte; mocap does not**, and QAT
moves it by 0.19 dB only. Two single-byte codes are too coarse by themselves
and no training changes them:

* the warp code — 0.32 px per node on average; 57.96 dB hold-out noise alone;
* the input — 18 motion values and 18 velocities at 8 bits are 58.94 dB alone
  (face 49.92 dB): the pose itself is quantized to 1/127 of each parameter's
  range, which moves the head in ≈ 0.8 px steps.

Mocap needs ≈ 54.3 dB in total and the 8-bit output already spends 59.5 dB of
that. So the per-frame path needs more than 8 bits per value for the mocap
gate; that is a property of this model (a ±98 px warp that needs about
12 bits, §2), not of the quantizer. Carrying each such value as two
INT8 codes (coarse + residual) is `frame_bits=16` by another name.

## 7. Bitwise evidence and tests

* Every full-split run above: 8 frames × 50 tensors, `max_abs_diff == 0`
  between `BfpReference` (NumPy, group accumulators + shift combine,
  threshold loop) and `BfpTorchModel` (PyTorch, pre-shifted mantissas through
  one exact float64 product, `bucketize`), with `check_overflow=True`
  (every MAC accumulator < 2³¹).
* The INT32 accumulator contract is also a worst-case bound, not only an
  observation: the exporter refuses an artifact whose accumulator could
  exceed INT32 with every code and weight at its extreme (FrameNet, FiLM
  generator, conv0, conv2, conv4).
* `tests/test_bfp.py` (12 tests): bitwise equality for both `frame_bits`
  with and without the dyn layer; 8-bit operand ranges; the exponent rule
  picks the smallest shift that fits; integer vs float and fake vs integer
  fidelity; a QAT checkpoint exports on its frozen scales and stays bit-exact.
* `pytest -q`: **120 passed, 6 skipped** (108 before this work).
* No mantissa saturates on val / combo / mocap sample frames
  (`tmp/pure_int8v2/diag_range.py`); hidden activations reach 52.5 of the
  63.5 the exponent range covers.

## 8. Deviations from `docs/spec/a3-quantization.md`

| spec | bfp | hardware consequence |
|---|---|---|
| activations symmetric INT8, per-tensor scale | INT8 mantissa + one power-of-two exponent per channel group and pixel; post-SiLU unsigned | +4 bit side information per 3 activations; shift-add combine |
| SiLU / sigmoid: 256-entry LUT on an INT8 input | 16,384-entry LUT on the Q10 accumulator | 32 kB + 16 kB ROM for the decoders, 128 kB for FrameNet, instead of 256 B each |
| FiLM: INT8 gamma/beta, per-pixel multiply | folded into conv0 once per frame | −96 MAC/pixel; 96 weight rows re-normalised per frame (integer divide) |
| sampled feature → INT8 | sample accumulator → mantissa directly | none |
| warp INT8 → Q12 | Q16 node offsets, upsampled in Q16 | 16-bit node values in the 16 upsample multiplies per pixel |
| weights per output channel | conv2/conv4: + 2-bit exponent per (output, 3 inputs) | 1,648 two-bit constants (412 B) |
| FrameNet activations INT8 | `frame_bits=16`: 16 bit | 0.035 % of the MACs, as two INT8 limbs |

## 9. Reproduction

```bash
# PTQ export (calibration: train clips minus the 5 % hold-out; motion vectors
# for FrameNet ranges, 64 rendered frames for the feature-sum range)
python -m nru.bfp --checkpoint runs/a2p_512_final/best.pth \
  --out runs/a2p_512_bfp_ptq_f16 --data-root data/pool512 --frame-bits 16

# QAT (exports int8_best / int8_last on the frozen scales)
python -m nru.bfp_qat --checkpoint runs/a2p_512_final/best.pth \
  --out runs/a2p_512_bfp_qat_f16_C --data-root data/pool512 --frame-bits 16 \
  --steps 1500 --lr 1e-4 --batch-size 8 --val-frames 64 --val-every 100 \
  --scope decoder tables frame --lr-mult tables=10 --mix 0.5

# acceptance (same command as scripts/a3_512_export.sh)
python -m nru.evaluate_int --int8 runs/a2p_512_bfp_qat_f16_C/int8_best \
  --float-checkpoint runs/a2p_512_final/best.pth --split combo_test \
  --data-root data/pool512 --resolution 512 --max-samples 1200 \
  --ssim-samples 128 --compare-frames 8 --num-grids 0 --batch-size 4
```

`data/` and `runs/` of the main worktree were read-only references; nothing
under `D:/Projects/NRU` was modified.

## 10. Caveats

1. **Not textbook INT8.** See §1 and §8. If the rule is "one byte per
   activation, static scale, everywhere", the answer is still no: that form
   cannot represent the warp (finding 1) and the per-tensor program stays at
   -3.4 dB.
2. **Test splits were looked at during development**: 60-frame combo/mocap
   subsets as feasibility probes for the simulated designs, and one full PTQ
   run of an earlier revision (0.3965 / 0.9467, before the weight-block
   exponents; log in `tmp/pure_int8v2/logs/accept_ptq_f16.log`). No scale,
   group size, exponent range or checkpoint was chosen
   on them — designs were ranked by hold-out noise and the QAT checkpoint by
   the hold-out minimum — but the decision to keep looking for margin after
   0.9467 was informed by a test number.
3. **`combo_test` was the A2 model-selection split** (already noted in
   `a3_qat_512.md`); `mocap_test` is the stronger evidence.
4. **Hidden activations above 63.5 saturate** (the exponent range that keeps
   the worst-case accumulator inside INT32). Observed maximum 52.5.
5. The exponent group sizes (3 channels) were not tuned further; per-channel
   exponents measure +0.66 dB hold-out noise at PTQ (`g_in=24, g_hid=48`) and
   are a config change, at 12 bits per activation.
6. The DSP figure uses the repository's first-order formula; the shifters,
   priority encoders and LUT ROMs are ALM/M20K cost and are not in it. C1
   synthesis is the place to price them.
