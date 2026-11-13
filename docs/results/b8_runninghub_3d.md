# B8 RunningHub image-to-3D probe

Date: 2026-11-13  
Status: **best Mingyue 3D geometry so far**; untextured; A integrating as
per-character base candidate.

## Service

- RunningHub AI App: `1966439784782737409` ("Image to 3D Modeling_Model")
- Workflow/post: `1966417591575228417` (Hunyuan3D 2.1 image-to-model)
- API: `/task/openapi/ai-app/run` with one `LoadImage` node; poll
  `/openapi/v2/query`; download `glb` results.
- Cost measured: **10.03 points per run**, ~38–64 s.
- Input: B1 3D CG image (`data/teacher/b1/final/mingyue_b1_final.png`), plus
  head/face crops. 1:1, background removed by the workflow.

## Outputs

| input | result | size | hash |
|---|---|---:|---|
| B1 full | `tmp/rh_3d/result_0.glb` | 14.1 MB | `b7adbef4…` |
| B1 full | `tmp/rh_3d/result_1.glb` | 27.4 MB | `3d77efb7…` |
| B1 head crop | `tmp/rh_3d/head/result_0.glb` | 13.2 MB | `9a143ad3…` |
| B1 head crop | `tmp/rh_3d/head/result_1.glb` | 25.5 MB | `b69ae5d8…` |
| B1 face crop | `tmp/rh_3d/face/result_0.glb` | 10.7 MB | `060afbf2…` |

Geometry stats:

- B1 full `result_0`: **379k verts / 793k faces**; coherent bust with long hair,
  headband, ear fins, blouse/bow.
- Head crop `result_0`: **353k verts / 742k faces**; better head/face focus,
  smaller bust; preferred for head/shoulders.
- High-res `result_1`: ~1.5M verts / 760k faces, voxel-striped; not preferred.
- Face-only crop: blob/helmet; reject.

Clay renders: `tmp/rh_3d/views0/`, `tmp/rh_3d/head/views0/`,
`tmp/rh_3d/face/views0/` (yaw 0/45/90/180).

## Quality

Good:

- 3D geometry reads as Mingyue: long blue hair, maid headband, bow, ear fins,
  blouse/ruffles; coherent front/3/4/side/back silhouette.
- No shards/tan gaps from the earlier base-mismatch approach.
- Single-image inference; no H3 side/back requirement.

Limits:

- **Untextured**: no UVs, no images, one material; geometry only.
- Face is smooth/closed-eye; neutral open eyes/mouth need geometry or texture.
- Hair/clothes merged into one mesh; needs decimation/retopo, UV, parts, rig.
- 7D expressions are not present; need eyeball/eyelid/jaw shape keys or a
  per-character expression adapter.
- RunningHub/Hunyuan3D output terms/provenance must be recorded; internal
  prototype use.

## Decision

Use the generated geometry as the **per-character Mingyue 3D base candidate**
(`head_anime_mingyue_rh3d`), not the shared Vita head. The shared body/bust/rig/
7D-control/shader/runtime contract remains. H1/CLDA stay diagnostic.

## HiTem3D multi-image (textured, current best)

A second RunningHub app is much better for a character:

- App: `2032307627018948609` ("HiTem3D Portrait V2.1 Multi-Image to 3D")
- Workflow: `2032024113782464513`
- Inputs: Gemini-generated turnaround (front/back/left/right, white background):
  - `tmp/rh_3d/turnaround/front.png`
  - `tmp/rh_3d/views/back/v1_0.png`
  - `tmp/rh_3d/views/left/v1_0.png`
  - `tmp/rh_3d/views/right/v1_0.png`
- Settings: `requestType=both`, `resolution=1536pro`, `face=2000000`
- Output: `tmp/rh_3d/hitem3d/model.glb` (60.3 MB,
  SHA256 `f86e4c523135c56dfc77b7db8c0325439f88adc692ad1e738d199196dd915921`)
- Cost/time: **989.23 points**, ~21 min.
- Geometry: **1,032,851 verts / 1,996,708 faces**, UVMap, PBR material,
  two 4096×4096 textures (diffuse + PBR/AO).
- Renders: `tmp/rh_3d/hitem3d/views_std/std_yaw_000/045/090/180/270.png`
  (Standard view transform; texture reads navy/blue/white but slightly pale).

Quality:

- Full-body Mingyue with long blue hair, maid headband/bow, ear fins,
  blouse/apron, skirt, socks/shoes, whale tail.
- Front/3/4/side/back are coherent and textured; face has eyes/mouth.
- This is the first asset that matches the character's identity and has a
  usable back/side.
- Limits: texture slightly pale/soft; single static mesh; no rig/7D; 2M faces
  needs decimation; face expressions not authored.
- Cost is high; no more generation runs unless needed.

## Next

1. A: integrate HiTem3D `model.glb` as `head_anime_mingyue_hitem3d`:
   scale/align, decimate, preserve UV/4096 texture, rig to shared MPFB
   head/chest, add 7D shape keys/adapter, render front/3/4/side/±30.
2. B: rebuild minimal residual/LDI on this base after A.
3. C: shader unchanged; identity texture is per-character.
4. Main: review; if pass, M2 pilot.
