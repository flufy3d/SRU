# A1 dataset audit

- Generated: 2026-11-11T03:11:51Z
- Root: `data\pool\mocap_test\mocap_000000`
- Clips scanned: 1
- Plans indexed: 645
- Errors: 0
- Warnings: 0
- Manifests: (none)

## Summary by split

| split | clips | frames | errors | warnings |
|---|---:|---:|---:|---:|
| mocap_test | 1 | 120 | 0 | 0 |

## Checks

- meta.json vs params.npz (fps, num_frames, resolution), meta.split vs directory
- motion range, first-frame neutrality, velocity formula and velocity[0] = 0
- frame array 0..T-1, time = frame / fps
- frames/masks counts and continuous six-digit filenames
- PNG dimensions vs meta resolution; RGB/grayscale mode
- params.motion vs plan seed / mocap npz
- first frames of same split/resolution must hash identically
- manifest SHA256 values (when supplied)

## Errors

No errors.
