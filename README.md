# SRU — Surface Rendering Unit

**English** | [中文](README.zh-CN.md)

**A home-made GPU on an FPGA that draws curved surfaces instead of triangles.**
Its primitive is the **bicubic patch with a displacement map**. Patches are diced into sub-pixel samples by
forward differencing, which needs only adders. Coverage comes from exact micro-quad filling with stitched seams.
It renders a live, face-tracked anime character at 800×600 on a second-hand Microsoft Catapult v3 card
(Arria 10 GX 1150, about ¥300 / $40). No GPU is involved anywhere in the loop.

![Frames read back from the FPGA: full body, bust, face](docs/images/hero.png)

> **Status (2026-11-28): all milestones M0–M6 are done.** A real iPad running Live Link Face drives the board
> directly. Every image on this page that is labelled as FPGA output was DMA'd back from the card.

## Why it's interesting

| | |
|---|---|
| **No triangles** | The character is 16 128 bicubic patches plus displacement. Silhouettes stay smooth curves at any distance, and the dicer is built from adders only. |
| **Bit-exact, end to end** | Every hardware stage first exists as an integer golden model in `sru/`. RTL simulation *and* the physical board must match it bit for bit. On the board, 75/75 live-iPad frames, 24/24 free-camera frames and 31/31 frames sampled from a 30-minute run had **0 differing pixels**. |
| **Real-time** | 2 render pipes @ 150 MHz: **40.8 fps** bust, **35.6 fps** full body. Over a 30-minute run it showed 73 302 frames with none dropped, and the median latency from capture packet to screen was 53 ms. The host-side C runtime takes ~4 ms per frame, and display goes through GDI with 0 % GPU use. |
| **Cheap, salvaged hardware** | A decommissioned Microsoft FPGA 1768 accelerator. Bring-up notes, pinouts and the PCIe/DDR4 shell live in the [MS-FPGA1768 Hardware Lab](https://github.com/flufy3d/MS-FPGA1768-Hardware-Lab). |
| **Fixed function by design** | There are no vertex shaders, no programmable shading and no general triangle path. The shading circuits are per material (integer MToon), and loading a different asset makes the same bitstream render something else (teapot ↔ character switch in ~0.4 ms). |

| Live iPad face capture → FPGA (board frames) | FPGA frame vs. golden model |
|---|---|
| <img src="docs/images/live_ipad.gif" width="360" alt="Board output driven by iPad face capture" /> | <img src="docs/images/bitexact.png" width="480" alt="Board frame and golden model are bit-identical" /> |

## How it works

![Pipeline: offline asset compiler → host C runtime → fixed-function FPGA pipeline](docs/images/pipeline.svg)

1. **Offline (Python).** The VRM model gets a quad control cage. Bicubic patches are fitted to it, then
   displacement, colour and alpha are baked, along with skin weights and 41 expression deltas.
   The result is one `.sru` asset (15 MB).
2. **Host (C).** Each frame, the latest face-capture packet becomes an 18-D Motion State. The host then runs spring
   bones, integer skinning of the cage and the view transform, and DMAs the patch table to the card. This takes about 4 ms.
3. **FPGA.** The card does patch setup, forward-difference dicing, displacement and perspective, micro-quad coverage with
   seam stitching, z-buffer / Hi-Z, a G-buffer, and per-material shading. The 800×600 frame lands in DDR4 and is read back over PCIe Gen3 x8.

## Board numbers (2026-11-28, bitstream `581e6af`)

| | |
|---|---|
| Static frames, full asset (16 128 patches, no shadows) | bust 40.8 · full body 35.6 · face 21.1 fps |
| Clip playback (host animation + board, double-buffered) | 40.2–40.8 fps, sampled frames bit-exact |
| End-to-end live (face capture → board → window), 30 min | 40.7 fps, max frame interval 26.2 ms, median latency 53 ms |
| Utah teapot | 112.8 fps |
| Resources (shell + 2 render pipes) | 58 % ALM, 92 % RAM blocks, 150 MHz core clock |
| Test suite | 953 tests: 876 passed, 77 skipped (CUDA / RTL-sim / Blender), 161 s |

## What's not done

- The face close-up runs at 21.1 fps, below the 30 fps target. The original 60 fps goal was lowered to 30 during RTL optimisation.
- There are no shadows on the board. Alpha coverage and outlines exist in the golden model only, not in RTL.
- Bitstream `581e6af` still has two tiny timing violations (PCIe −0.106 ns, EMIF hold −0.008 ns). No board test has failed because of them.
- The render core does not fit the partial-reconfiguration region, so the design is flat. Swapping cores means a JTAG reload and a warm reboot.
- Power is a Quartus estimate only (~20.9 W for the FPGA). The host tools are Windows-only, and the driver is test-signed.

## Try it

**Golden model only (no FPGA needed):**

```bash
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
.venv/Scripts/python.exe -m pytest                                    # 953 tests, ~3 min
.venv/Scripts/python.exe -X utf8 -m sru.cli.render --scene teapot --out tmp/teapot.png
.venv/Scripts/python.exe -X utf8 -m sru.cli.render --asset tmp/mingyue_5000.sru --preset upper --out tmp/upper.png
```

The character asset (`mingyue_5000.sru`) is in the [latest release](https://github.com/flufy3d/SRU/releases/latest).
You can also rebuild it from the VRM by following [docs/setup.md](docs/setup.md).

**On the board:** the [latest release](https://github.com/flufy3d/SRU/releases/latest) bundles the bitstream, the
host tools, the PCIe driver and the assets, with step-by-step instructions in its notes. The full bring-up checklist is in
[docs/board.md](docs/board.md) §3.10, and live mode is described in §3.13 / §3.15.

Once the bitstream is loaded and the driver is installed (`sru_host.exe probe` shows `SHELL_ID 0x53525501`), start live rendering:

```powershell
sru_host.exe sru core-reset off
# Real iPad: point Live Link Face at this machine, UDP port 11111
sru_live.exe --asset m41_shade.sru --shot shot_upper.json --out tmp/live --bind 0.0.0.0 --port 11111 --protocol auto
# No iPad: listen on the default local iFacialMocap port 49983 and run the fake sender in a second window
sru_live.exe --asset m41_shade.sru --shot shot_upper.json --out tmp/live
.venv/Scripts/python.exe -m tools.fake_ipad --seconds 600      # 60 packets/s: blink, open mouth, smile, turn head
```

- In the window, left-drag orbits, right-drag pans, the wheel zooms, and R resets to the bust shot.
- A frame is saved to `--out` every 60 s (change with `--save-every`); `--seconds N` exits after N seconds.
- The character stays neutral until packets arrive, so either side can start first.
- Running from source: build the host tools with `powershell board/host/build.ps1 -Lib` (output in `board/host/build/`),
  keep the asset at `tmp/m41_shade.sru` (see [docs/setup.md](docs/setup.md)), and use the shot file from the release or
  the one `python -m tools.board_live run --out <dir>` exports to `<dir>/shot.json`.

## Repository layout

```text
sru/         integer golden model + asset compiler + rig (Python, numpy)
rtl/         SystemVerilog: dicer, fill, stitch, Hi-Z, G-buffer, shading, PCIe/DDR4 shell
board/       Quartus board project (board/shell) and host tools / C runtime (board/host)
tools/       repeatable build & acceptance tools (RTL sim, board runs, evaluations)
tests/       pytest suite; RTL simulation tests run when SRU_RTL_SIM=all
vrm-viewer/  three.js + three-vrm reference renderer (the "ground truth" picture)
docs/        status docs per subsystem, specs, master plan (in Chinese)
```

The documentation is written in Chinese. Start with [docs/overview.md](docs/overview.md), then
[golden-model](docs/golden-model.md), [rtl](docs/rtl.md) and [board](docs/board.md). The primitive itself is specified in
[docs/spec/primitive-fd-bicubic-v0.md](docs/spec/primitive-fd-bicubic-v0.md).

## License

- **Code** (Python, SystemVerilog, C, scripts) is licensed under [GPL-3.0](LICENSE). Files copied from the
  [Hardware Lab](https://github.com/flufy3d/MS-FPGA1768-Hardware-Lab) say so in their headers.
- **The character** is DeepSeek-chan「溟月」, licensed CC BY-NC-SA 4.0. Original design by 上善无形, maid design by ZipZipPipe,
  3D model by ニケ ([flufy3d/deepseek-chan-vrm](https://github.com/flufy3d/deepseek-chan-vrm)). The renders in
  `docs/images/` and the compiled `.sru` assets in the releases are derivatives and stay under **CC BY-NC-SA 4.0**.
  The model file itself is not in this repository.
