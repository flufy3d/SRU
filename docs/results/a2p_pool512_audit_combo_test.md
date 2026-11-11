# A1 dataset audit

- Generated: 2026-11-11T12:46:59Z
- Root: `data\pool512\combo_test`
- Clips scanned: 40
- Plans indexed: 645
- Errors: 0
- Warnings: 0
- Manifests: (none)

## Summary by split

| split | clips | frames | errors | warnings |
|---|---:|---:|---:|---:|
| combo_test | 40 | 4800 | 0 | 0 |

## Checks

- meta.json vs params.npz (fps, num_frames, resolution), meta.split vs directory
- motion range, first-frame neutrality, velocity formula and velocity[0] = 0
- frame array 0..T-1, time = frame / fps
- frames/masks counts and continuous six-digit filenames
- PNG dimensions vs meta resolution; RGB/grayscale mode
- params.motion vs plan seed / mocap npz
- first frames of same split/resolution must hash identically
- manifest SHA256 values (when supplied)

## Opt-in checks

- regions.npz: keys/dtype/shape (T,4), finite, x0<x1 & y0<y1, range, centres inside head box, meta.regions.sha256; head box inside the picture (warning)
- every clip resolution == 512
- every clip scene_version == `grey-v0+tight512`

## Errors

No errors.
