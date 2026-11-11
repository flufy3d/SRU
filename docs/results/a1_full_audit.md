# A1 dataset audit

- Generated: 2026-11-11T05:34:24Z
- Root: `data\pool`
- Clips scanned: 645
- Plans indexed: 645
- Errors: 0
- Warnings: 0
- Manifests: `data\manifests\pool_v0.json`

## Summary by split

| split | clips | frames | errors | warnings |
|---|---:|---:|---:|---:|
| combo_test | 40 | 4800 | 0 | 0 |
| mocap_test | 5 | 600 | 0 | 0 |
| train | 600 | 72000 | 0 | 0 |

## Checks

- meta.json vs params.npz (fps, num_frames, resolution), meta.split vs directory
- motion range, first-frame neutrality, velocity formula and velocity[0] = 0
- frame array 0..T-1, time = frame / fps
- frames/masks counts and continuous six-digit filenames
- PNG dimensions vs meta resolution; RGB/grayscale mode
- params.motion vs plan seed / mocap npz
- first frames of same split/resolution must hash identically
- manifest SHA256 values (when supplied)

## Manifest verification

| manifest | result | clips | frames |
|---|---|---:|---:|
| `data\manifests\pool_v0.json` | PASS | 645 | 77400 |

## Errors

No errors.
