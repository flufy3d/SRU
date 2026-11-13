# Vita VRM — verified CC0 anime head candidate

Date: 2026-11-13  
Status: **exported as `data/base_family/head_anime_vita`** (candidate `head_anime`;
procedural A v2 remains fallback). A is re-fitting H3 camera/7D labels/control
maps to `h3_vita`/`control_maps_vita`.  
Source: `tmp/vrm-samples/vroid/beta/Vita.vrm` (repo `madjin/vrm-samples`)  
Local copy: `tmp/Vita.vrm` / `tmp/Vita.glb`

## License / hash

| field | value |
|---|---|
| file | `tmp/Vita.vrm` |
| size | 14,359,044 bytes |
| SHA256 | `f2bf78f28a24e2f75f5ca0b6c3b646654c394e4b03592dfaa0d0633ef0972b4d` |
| format | glTF 2.0 / VRM 0.x |
| generator | UniGLTF-1.24 / VRoidStudio-0.8.1 |
| VRM meta | `title=Vita`, `licenseName=CC0`, `allowedUserName=Everyone`, `violentUssageName=Allow`, `sexualUssageName=Allow`, `commercialUssageName=Allow` |

The CC0 metadata is embedded in the VRM extension and was read directly from
the GLB JSON chunk, not inferred from a download page.

## Geometry

| mesh | verts | tris | note |
|---|---:|---:|---|
| `Face` | 2,339 | 3,150 | face/eyes/mouth surface |
| `Body` | 6,648 | 11,008 | body incl. head/neck skin |
| `Hair001` | 9,694 | 11,972 | hair + cat ears; hide for a bare head |

The model faces **+Y** (camera on +Y sees the face). Renders:
`tmp/vita_face_000.png`, `tmp/vita_face_030.png`, `tmp/vita_face_060.png`.
It is a generic anime head, much closer to H3-level proportions than A's
procedural mannequin.

## Export (A v3 / `head_anime_vita`)

`data/base_family/head_anime_vita/`:

- 5,988 verts / 10,014 tris; closed head from Face + Body skull + procedural
  neck; bbox z=1.360–1.664; MPFB-compatible weights.
- 7D mapping: `blink_l=Fcl_EYE_Close_L`, `blink_r=Fcl_EYE_Close_R`,
  `jaw_open=Fcl_MTH_A`, `smile=Fcl_MTH_Up`; head pose is bone-driven.
- aggregate hash `a437f4e0aa2fd8fd6096b99bd248df327efa93f4201d742c7061596f8bedc628`.
- Renders: `runs/base_family/head_anime_vita/views/vita_b1_*.png`,
  `runs/base_family/comparison/h3_vs_head_anime_vita.png`.
- Tests: `tests/test_base_family.py` + `tests/test_control_maps.py` 16 passed.

Known limits: Face/Body shells overlap, not welded (crown seam under hair);
jaw_open is mouth-only (no Vita jaw bone); long neck tube needs B's collar/hair;
no textures in the asset (preview neutralizes heterochromia/markings); current
H3 control maps are still A v2 until A re-fits them to Vita.

## Intended use

- Use `head_anime_vita` as the candidate `head_anime`, keeping A v2 as fallback.
- Do not use the Vita hair/cat ears/outfit as Mingyue residual; those remain
  per-character residual layers.
- Record the CC0 attribution/hash in the exported `head_anime` metadata.
