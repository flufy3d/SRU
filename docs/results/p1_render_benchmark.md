# P1 render benchmark

- Source log: `tmp\blender\testclip_final.log`
- Frames measured: 120 @ 256x256, 24 fps, EEVEE Next, color management Standard
- Full frame: 8 TAA samples, shadows on, PNG RGB 8-bit, stamp metadata disabled
- Mask: 1 TAA sample, shadows off, character-only RGBA render converted to 8-bit gray
- Subdivision modifiers on eyes/eyebrows/teeth/tongue removed in `assets/grey_model.blend`

| Metric | mean | median | min | p90 | max |
|---|---:|---:|---:|---:|---:|
| Full frame (all) | 0.3007 s | 0.2868 s | 0.1325 s | 0.4075 s | 1.5527 s |
| Mask (all) | 0.2183 s | 0.2148 s | 0.1036 s | 0.3173 s | 0.3696 s |
| Full + mask (all, incl. apply) | 0.5418 s | 0.5241 s | 0.2642 s | 0.7544 s | 1.7532 s |
| Full frame (steady, trimmed) | 0.2820 s | 0.2838 s | 0.1325 s | 0.3895 s | 0.4376 s |
| Mask (steady, trimmed) | 0.2126 s | 0.2082 s | 0.1036 s | 0.2864 s | 0.3385 s |
| Full + mask (steady, trimmed, incl. apply) | 0.5186 s | 0.5157 s | 0.2642 s | 0.7190 s | 0.7844 s |

## 600 clips x 120 frames

- Full + mask only, steady mean: 35612 s = 9.89 h
- Full + mask only, steady median: 35424 s = 9.84 h
- Full + mask only, all-frame mean: 37368 s = 10.38 h
- Including the ~0.02 s/frame apply step: steady 10.37 h, all-frame 10.84 h

## Single-frame render-only (no PNG I/O)

30 neutral base-camera frames at 256x256; `bpy.ops.render.render(write_still=False)`; this isolates the renderer from disk writes for comparison with the main-agent reference.

| Path | mean | median | min | max |
|---|---:|---:|---:|---:|
| Full 8 spp, shadows 2/6 | 0.1959 s | 0.1870 s | 0.1453 s | 0.2529 s |
| Full 8 spp, shadows 1/4 | 0.1771 s | 0.1790 s | 0.1239 s | 0.2248 s |
| Full 4 spp, shadows 2/6 | 0.1696 s | 0.1649 s | 0.1108 s | 0.2222 s |
| Mask 1 spp, shadows off | 0.1193 s | 0.1152 s | 0.0730 s | 0.1724 s |

## Notes

- `full` in the clip table includes Blender's PNG write; `mask` includes the RGBA PNG write, the alpha read-back, and the 8-bit gray PNG write. Both are end-to-end numbers.
- The mask's end-to-end 0.218 s/frame contains roughly 0.10 s of PNG write/read/convert overhead; the render-only mask median is 0.115 s. A compositor/Workbench direct-gray output or an object-index single pass could remove that overhead.
- The clip table includes camera orbit, head turns and expression changes; per-frame cost varies with pose and system load.
- The full-frame cold first render (shader compilation) is 1.55 s and is excluded from the steady trimmed mean but included in the all-frame mean.
- The 600x120 extrapolation counts full + mask only; the per-frame `apply` step is about 0.02 s and is excluded (add roughly 0.4 h if included).
- Main-agent reference (their run): 0.096 s full + 0.071 s mask = 0.167 s/frame -> 3.34 h for 600x120. This run measured 0.495 s/frame end-to-end and 0.302 s/frame render-only; the render-only gap is machine load/GPU driver, and the end-to-end figure additionally includes PNG I/O.
- PNG stamp metadata is disabled, so byte-identical pixels produce byte-identical PNGs (see p1_reproducibility.json).

