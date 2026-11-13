# B8 handoff / rollback note (2026-11-13)

Status: B8 work is preserved in git branch `backup/b8-full-2026-11-13`.
`main` is rolled back to the A-stage best (`b563216`, true-512 A2+ / phase A
close-out). This branch is for future restart, not production.

## What is preserved

- Base Family contract: `docs/spec/base_family_v1.md`
- B8 code: `nru/base/`, `nru/shader/`, `nru/residual/`, `nru/segmentation/`,
  `nru/runtime_mesh.py`, `nru/evaluate_*`, `scripts/build_*`, `scripts/run_m2_pilot.py`,
  `tests/test_*b8*`/base-family tests.
- Reports: `docs/results/b8_*.md` (progress, M0/M1/M2, base, residual, runtime,
  shader, RunningHub, CLDA/H1 plans, handoff).
- Paid/generated assets: `D:\Projects\NRU_assets\2026-11-13_b8_runninghub`
  (outside git; see its README/MANIFEST).

## What works

- H3 data/QA, Base Family control maps/labels, parity, rasterizer, shader
  skeleton/ONNX parity, automatic segmentation, LDI pipeline.
- HiTem3D image-to-3D produced a coherent textured full-body Mingyue
  (front/3/4/side/back); head/shoulders crop integrated with UV/parts/rig and
  partial 7D.
- 2D baseline on new val clips: PSNR 18.85 / SSIM 0.560 / face 16.42 /
  mask IoU 0.903 (248 frames); pilot_08 side PSNR 17.16.

## What failed / why

- Vita generic head could not fit Mingyue identity (RMSE 6.59 px / IoU 0.833).
- H1 visual hull/2.5D shell failed (no true side/back; open shell; H2 not
  feasible).
- CLDA hand cards/view bank produced shards/tan gaps from base identity
  mismatch; too much patching.
- HiTem3D base is promising but has: pale texture, asymmetric eyes (no
  separable eye UV island), partial blink (texture eyes stay open), and the
  current control buffers mixed HiTem3D RGB with Vita geometry (IoU 0.29–0.33).
- M2 pilot failed (PSNR 13.49, SSIM 0.448, char 10.76, face 13.26, mask IoU
  0.765, flicker 0.134) on the old A-v2 base.

## Next-time recommendation

1. Do not train M2 on mixed/misaligned base buffers.
2. Re-render the full base buffer set from the chosen per-character mesh
   (depth/normal/uv/part/alpha/visibility/landmark/rgb) before LDI/shader.
3. Feed base RGB to the shader (`model.base_rgb: true`) so it refines the
   textured base instead of reconstructing identity.
4. Fix eyes with a shader/texture eye overlay (symmetric patches + blink L/R)
   or regenerate an asset with explicit eye separation; do not mirror an
   unknown UV island blindly.
5. Keep the per-character full-body GLB and 4096 textures; they are the most
   valuable generated assets.
6. Consider a clean per-character base mesh with separate eyes/hair/clothes
   before restarting the shader pipeline.

## Restore

- Code/docs: `git switch backup/b8-full-2026-11-13`.
- Assets: copy from `D:\Projects\NRU_assets\2026-11-13_b8_runninghub`.
- Main rollback target: `b563216` (A2+ phase A close-out).
