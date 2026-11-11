# A2' true-512 tight-framing pool: pilot (40 clips)

Date: 2026-11-11. Status: tooling built, 40-clip pilot rendered and audited. The full 645-clip render has NOT been started.

All numbers below were measured in this run; raw values are in `docs/results/a2p_pilot512/measurements.json`, `docs/results/a2p_alignment512.json` and the three `a2p_pool512_pilot_audit_<split>.md` reports.

## 1. Camera override `tight512`

Opt-in, render-time only (no new .blend). Camera position, 50 mm lens, target and orbit geometry are untouched; only the camera data block changes:

| | stock | `tight512` |
|---|---|---|
| sensor_width | 14.0 mm | **10.9 mm** |
| shift_x / shift_y | 0 / 0 | **0 / -0.142** |
| zoom | 1.0 | 1.2844 |

This is exactly a crop window of the stock picture: x 0.1107..0.8893, y 0.2213..0.9998 (x right, y down). Verified: the regions projected with the stock camera, mapped through that window, equal the regions projected with the override to within 4.3e-7 (normalized units).

`reset_camera` / `apply_camera` only write location and rotation, so the override survives the per-frame calls (confirmed by the 15/15 pixel-identical re-renders in section 5).

Framing results (head = skull top to chin, body-mesh projection):

- Neutral: head box x 0.331..0.669, y 0.211..0.661, **head height 45.0 % of the frame** (stock: 35.0 %).
- Worst case over 1458 extreme combinations (head_yaw/pitch/roll, cam_orbit_x/y, cam_distance each in {-1,0,+1}, mouth_open in {0,1}):

| edge | min margin | px at 512 | combination (yaw, pitch, roll, orbit_x, orbit_y, dist, mouth) |
|---|---:|---:|---|
| top | 15.1 % | 77 | 0, -1, 0, 0, -1, -1, 0 |
| bottom | 19.3 % | 99 | 0, -1, 0, 0, +1, -1, 1 |
| left | 17.6 % | 90 | +1, -1, +1, -1, -1, -1, 0 |
| right | 17.6 % | 90 | -1, -1, -1, +1, -1, -1, 0 |

  Largest head height over those combinations: 59.6 % of the frame.
- Observed over the 4800 pilot frames: margins left 29.1 %, top 17.8 %, right 30.5 %, bottom 25.0 %; head height 37.8 %..53.2 %.
- Shoulders, upper chest and the background pillars remain visible (see `docs/results/a2p_pilot512/full_*.png`).

## 2. Regions (`regions.npz`, opt-in `--regions`)

float32 (T,4) arrays `head`, `face`, `eye_l`, `eye_r`, `mouth`; rows are `[x0, y0, x1, y1]` in normalized image coordinates (x right, y down, origin top-left), not clipped. Computed per frame from the evaluated (posed + shape-keyed, after the MASK modifier) meshes right after `apply_motion(motion[i])`, with a vectorised copy of `world_to_camera_view` (max difference to the bpy_extras function 1.2e-7). Vertex sets are built once per process (`blender/nru_regions.py`):

| region | definition | vertices |
|---|---|---:|
| head | body verts whose skin weight on the `head` bone + all descendants is >= 0.5 of the total | 4069 |
| face | head verts displaced >= 1 mm by any of the 15 ARKit keys Motion State v0 drives (forehead/brows to chin) | 2494 |
| mouth | MakeHuman `lips` vertex group + verts displaced >= 0.5 x key max by mouthSmileLeft/Right, mouthFunnel, mouthPucker (jawOpen deliberately not thresholded: its maximum is the chin) | 584 |
| eye_l | eyeball mesh half at +X (character's left; viewer's right) + eyelid verts displaced >= 0.5 x key max by eyeBlinkLeft within 4 mm of the eyeball x/z extent | - |
| eye_r | same for -X and eyeBlinkRight | - |

Deviation from the suggested definition: the raw MPFB `eyeBlink*` keys also move part of the nose bridge and cheek (a pure displacement threshold gave eye boxes that overlapped across the nose), so the eye box is anchored on the eyeball mesh instead. The eye box is therefore a ~32 px square around the eye at 512 and does not shrink when the eye closes.

Overlays checked by eye: `tmp/a2p/regions_overlay/` (neutral, extremes, blink, open mouth, pilot and sweep frames). Boxes sit where expected, `eye_l` is on the viewer's right.

## 3. Pixel sizes at neutral (width x height, px)

| region | (a) stock framing @256 | (b) stock upscaled to 512 | (c) tight512 true 512 | (c)/(a) |
|---|---:|---:|---:|---:|
| head | 67.3 x 89.7 | 134.5 x 179.4 | 172.8 x 230.5 | 2.57x |
| face | 53.9 x 66.7 | 107.8 x 133.3 | 138.4 x 171.2 | 2.57x |
| eye_l | 12.6 x 11.9 | 25.2 x 23.9 | 32.4 x 30.7 | 2.57x |
| eye_r | 12.6 x 11.9 | 25.2 x 23.9 | 32.4 x 30.7 | 2.57x |
| mouth | 34.8 x 15.7 | 69.5 x 31.4 | 89.3 x 40.4 | 2.57x |

(a) is a projection-only pass with the stock camera (no re-render); (b) is (a) x 2 and contains no more information than (a). The linear gain in real pixels is 2 x 1.2844 = 2.57 (6.6x in area).

## 4. Visual comparison

`docs/results/a2p_pilot512/cmp_*.png`: left = the 256 pool frame, same scene window, bicubic-upscaled; right = true-512 crop; same displayed size (face x3, eye x8, mouth x5). `full_*.png` = whole frames side by side.

| image | frame |
|---|---|
| `cmp_mouth_open_train_clip_000018_000119.png` | mouth_open 0.89, half blink |
| `cmp_smile_train_clip_000017_000060.png` | smile 0.80 + frown 0.61 |
| `cmp_blink_combo_test_combo_000011_000080.png` | blink_l 0.85, smile 0.69 |
| `cmp_brow_raise_train_clip_000012_000119.png` | brow_raise 0.65, head_yaw -0.81 |
| `cmp_mocap_mocap_test_mocap_000002_000057.png` | mocap, mouth_open 0.52 |

Verdict from looking at them: the difference is large and unambiguous, not marginal. In the upscaled 256 crops the iris is a red smudge with no visible eye white or lid line, the eyebrow has a soft halo, and the teeth are a blurred white band. In the true-512 crops the sclera/iris boundary, the upper-lid crease, the closed-lid line, the eyebrow outline and individual teeth are resolved. Lip contours are cleaner but lips are low-contrast on this grey model, so the gain there is the smallest of the three.

Sharpness measured on the 512 crop's native pixel grid (Laplacian variance, 256-upscaled -> true 512): face 10.9-18.4 -> 70.6-128.8; eye 21.4-37.6 -> 154.7-256.1; mouth 5.2-15.3 -> 22.1-135.3 (5 frames, per-frame values in `measurements.json`).

## 5. Pilot render, audit, alignment

Pilot = train `clip_000000..19`, combo_test first 15, mocap_test all 5 (40 clips, 4800 frames) in `data/pool512`, 512x512, 16 TAA samples, masks, regions, fast blend + fast render script.

- **Samples 16 vs 32** (9 poses, against a 128-sample reference, face box): 8 samples 49.1 dB, 16 samples 51.7 dB, 32 samples 55.6 dB PSNR; max abs difference 16 vs 11 grey levels. No visible difference on face edges at 3x zoom (`tmp/a2p/samples/cmp_8_16_32_128.png`), so 16 is used.
- **Audit** (`scripts/audit_dataset.py --regions --expect-resolution 512 --expect-scene-version grey-v0+tight512 --require-plan`): train 20 clips, combo_test 15, mocap_test 5: **0 errors / 0 warnings** each. Includes the regions checks (shape, dtype, finite, x0<x1, y0<y1, range, centres inside head box, head inside the picture, meta sha).
- **params equality**: `params.npz` of all 40 pilot clips is array-identical (motion, velocity, frame, time) to `data/pool/<split>/<clip>/params.npz`: 40/40; `params_sha256` is the same value.
- **0-frame alignment** (`docs/results/a2p_alignment512.json`): frames 0/1/17/60/119 of train/clip_000013, combo_test/combo_000009, mocap_test/mocap_000002 re-rendered individually from `motion[i]` in fresh Blender processes: **15/15 frames and 15/15 masks decoded-pixel identical**. The json also records the fraction of pixels that differ from the neighbouring frames i-1 / i+1.
- **Stock path regression**: `generate_pool.py --dry-run` prints byte-identical command lines before/after the change (645 plans); a stock 256 render of train/clip_000005 frames 58-60 with the modified code is pixel-identical to `data/pool` and its meta.json has the v0 key set and `scene_version` `grey-v0`.
- `data/sweep512` neutral frame is pixel-identical to pool512 frame 0.

## 6. Timing and size

| | measured |
|---|---|
| single worker | 0.204 s/frame in-loop (beauty 0.114 + mask 0.079 + apply/regions ~0.01); 25.6 s/clip incl. Blender start = 2.3 clips/min |
| 3 workers | 19 train clips in 235 s = **4.85 clips/min** |
| 6 workers | 20 clips (15 combo + 5 mocap) in 207 s = **5.8 clips/min** |
| disk | 1184 MB for 40 clips = 29.6 MB/clip (256 pool: 8.7 MB/clip) |

ETA for the remaining 605 clips (580 train + 25 combo): about 125 min with 3 workers, about 104 min with 6; about 18 GB more disk (19 GB total; 896 GB free on D:). The 3- and 6-worker runs used different clip sets and the GPU is shared, so treat the 3-vs-6 gap as approximate.

## 7. Commands

```bash
# subset
.venv/Scripts/python.exe scripts/generate_pool512.py --splits train --limit-per-split 20 --workers 3 --resume
.venv/Scripts/python.exe scripts/generate_pool512.py --clip-list my_clips.txt --workers 3 --resume   # one clip_id per line
# full pool, resumable (skips complete clips, requires regions.npz + 512 meta)
.venv/Scripts/python.exe scripts/generate_pool512.py --workers 6 --resume
# audit
.venv/Scripts/python.exe scripts/audit_dataset.py --root data/pool512/train --plans-root data/plans --require-plan --regions --expect-resolution 512 --expect-scene-version grey-v0+tight512 --report docs/results/a2p_pool512_audit_train.md
# alignment + params equality
.venv/Scripts/python.exe scripts/a2p_alignment512.py --clips train/clip_000013 combo_test/combo_000009 mocap_test/mocap_000002
# static sweep ground truth
blender -b assets/grey_model_fast.blend -P blender/render_sweep.py -- --out-dir data/sweep512 --resolution 512 --samples 16 --framing tight512 --mask --regions
# measurements + comparison images
.venv/Scripts/python.exe scripts/a2p_pilot512_report.py
```

`generate_pool512.py` only presets defaults for `generate_pool.py` (pool root `data/pool512`, logs `data/logs/pool512`, fast blend, fast render script, 512, 16 samples, `--framing tight512`, `--regions`) and refuses `data/pool` as pool root.

## 8. Static sweep `data/sweep512`

27 frames: neutral, each of the 18 dims alone at +1, the 8 signed dims alone at -1; velocity 0. `frames/`, `masks/`, `motion.npy` (27x18 float32), `labels.json`, `regions.npz`, `meta.json`, `README.md`. Not a data-format-v0 clip.

## 9. Known issues / caveats

- **Pre-existing scene artifact**: at an extreme combination (cam_distance -1, cam_orbit -1/-1, head_yaw +1, head_pitch -1, head_roll +1) a black blob (apparently the mouth-interior mesh) pokes through the skin behind the jaw, below the ear: `tmp/a2p/regions_overlay/ext_000004.png`. It comes from the scene geometry, so the 256 pool has it too in the same poses. Not fixed (the .blend files are off limits) and its frequency in the real clips was not measured.
- meta.json of 512 clips has extra keys (`camera_override`, `render_samples`, `regions`) and `scene_version` `grey-v0+tight512`. Readers that require `scene_version == "grey-v0"` or a fixed key set would need to accept this; `nru/data/dataset.py` was not checked or edited.
- Masks stay 1-sample hard-edged, as in v0.
- No manifest was written for `data/pool512`, and nothing was frozen.
- PNGs come from the fast path (Blender-encoded, metadata not stripped); comparisons use decoded pixels.
