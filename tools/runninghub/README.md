# RunningHub consumer-key tools (B1 / B2)

These scripts use the **consumer** RunningHub key (the one in
`configs/runninghub.local.json`, gitignored). They do **not** call the
enterprise-only standard-model API (`/openapi/v2/{endpoint}`), which returns
error `1014` for a `NORMAL` key.

## Files

| File | Purpose |
|---|---|
| `b1_gemini.py` | Generate Mingyue B1 key visuals with Gemini 3.1 Flash (AI App `2027290461697740801`) |
| `h3_video.py` | Run MiniMax H3 Ref2VA via a custom ComfyUI workflow (`/task/openapi/create`) |
| `h3_ref2va_api.json` | API-format H3 Ref2VA workflow template used by `h3_video.py` |
| `b2_drivers.py` | Render the four B2 1 s drivers (head turn / expression / camera / orbit) |
| `b2_test_drivers.py` | Render the 2 s, 5 s skin-proxy and camera-proxy test drivers |
| `b2_h3_batch.py` | Serial H3 batch with retry, budget guard and `chargedPoint` ledger |
| `b2_qa.py` | B2 contact sheets + grey-leak / background / identity / motion / flicker QA |

## Setup

```bash
cd D:/Projects/NRU
# .venv already has httpx from requirements.txt
.venv/Scripts/python.exe -m pip install -r requirements.txt   # if needed
```

The key is read from `configs/runninghub.local.json` or `RUNNINGHUB_API_KEY`.
Do not commit the key.

## B1: Gemini 3.1 Flash key visual

```bash
.venv/Scripts/python.exe tools/runninghub/b1_gemini.py --variants 2
```

References (must exist locally):
- `data/teacher/refs/mingyue_face.png` — exact face from `大肥鱼.png`
- `data/teacher/refs/mingyue_full.png` — exact full body from the Live2D render

Output: `data/teacher/b1/gemini_runs/v*_*.png`, plus a ledger line in
`runs/teacher/app_runs.jsonl`.

## B2: H3 Ref2VA teacher video

```bash
.venv/Scripts/python.exe tools/runninghub/h3_video.py \
  --image data/teacher/b1/final/mingyue_b1_final.png \
  --ref-video data/teacher/b2/drivers/clip_000000_b1_closeup_1s.mp4 \
  --out-dir data/teacher/b2/runs/clip_000000 \
  --name clip_000000
```

- Input image: B1 3D CG final (512×512 or larger).
- Reference video: **1 second, 24fps, 512×512** grey motion clip. Do not pass the full 5 s clip; H3 copies the grey frames.
- Output: 5 s (124 frames), 512×512, 24fps mp4, with native audio.
- Cost measured 2026-11-12: **8~12 points** per 5 s clip (4 steps, 512×512, default 24G instance).
- The `workflowId` anchor is only for billing/access; the `workflow` JSON is what runs. It must be a real positive id.

## Grey driver render

```bash
"D:/Tools/blender-4.5.16-windows-x64/blender.exe" -b assets/grey_model_fast.blend \
  -P scripts/render_clip_fast.py -- \
  --plan-json data/plans/train/clip_000000.json \
  --out-dir tmp/driver_b1 --resolution 512 --framing b1_closeup --start 0 --end 120

# Encode frames -> mp4 with imageio-ffmpeg
FFMPEG=$(.venv/Scripts/python.exe -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())")
"$FFMPEG" -y -framerate 24 -i tmp/driver_b1/frames/%06d.png \
  -frames:v 24 -c:v libx264 -pix_fmt yuv420p -crf 18 \
  data/teacher/b2/drivers/clip_000000_b1_closeup_1s.mp4
```

Use the whole 5 s clip for the student/training data; use the **1 s** subset only
as the H3 motion reference.

## Model names (validated 2026-11-12)

| Node | Name |
|---|---|
| UNET | `minimax_h3_ref2va_pruned_int8_convrot.safetensors` |
| LoRA | `minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors` |
| CLIP (`type=minimax`) | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` |
| Video VAE | `minimax_h3_video_vae_fp16.safetensors` |
| Audio VAE | `minimax_h3_audio_vae_fp32.safetensors` |

See `docs/results/b2_h3_recipe.md` for the full experiment log and failure
mode.
