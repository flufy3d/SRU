"""Run a MiniMax H3 Ref2VA custom ComfyUI workflow on RunningHub.

Consumer-key path: POST /task/openapi/create with a full `workflow` JSON.
The `workflowId` is only a billing/access anchor; the API ignores it when
`workflow` is supplied, but it must be a real positive id.

Key lesson (2026-11-12): do NOT feed the full 5 s grey driver video as
`ref_videos`; H3 copies the grey frames. Feed a 1 s (24 frame) motion reference
and generate 5 s (length=124). See docs/results/b2_h3_recipe.md.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "runninghub.local.json"
WORKFLOW_TEMPLATE = Path(__file__).with_name("h3_ref2va_api.json")

DEFAULT_IMAGE = ROOT / "data" / "teacher" / "b1" / "final" / "mingyue_b1_final.png"
DEFAULT_OUT_DIR = ROOT / "data" / "teacher" / "b2" / "h3_runs"

# RunningHub public model names (validated 2026-11-12).
UNET = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
LORA = "minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
CLIP = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"

DEFAULT_PROMPT = """<Picture 1> is the exact 3D CG close-up of Mingyue. Use its face, deep navy-blue hair, cyan-blue eyes, white maid headdress, whale-fin ears, white high-collar blouse, navy corset, blue gem ribbon, white ruffled sleeves and the deep-sea observation lounge background exactly as shown. Keep the 3D CG materials, lighting and rendering style from <Picture 1>.

<Video 1> is ONLY a motion and timing reference. Follow its head pose, head turn angle, blink timing, mouth shape, breathing, shoulder motion and camera motion exactly, frame by frame. Keep the same close-up framing, head size, shoulder line and composition as <Video 1>. Do not add extra head movement or change the timing.

CRITICAL: never render the grey mannequin, its grey skin, its room, its walls, or its background. <Video 1> is not a source of appearance. Every pixel of every frame must be the 3D CG Mingyue from <Picture 1> in the deep-sea observation lounge from <Picture 1>. Replace the grey person completely with Mingyue.

Output: 1:1 square, 512x512, 5 seconds, 24fps, 3D CG anime style, clean materials, no text, no watermark, no extra characters."""


def load_key() -> tuple[str, str]:
    import os

    raw = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8")) if DEFAULT_CONFIG.exists() else {}
    key = os.environ.get("RUNNINGHUB_API_KEY") or raw.get("api_key")
    if not key:
        raise SystemExit(
            "RunningHub API key not found. Put it in configs/runninghub.local.json "
            "or set RUNNINGHUB_API_KEY."
        )
    base_url = str(raw.get("base_url") or "https://www.runninghub.ai/openapi/v2")
    host = base_url.rsplit("/openapi/", 1)[0]
    return key, host


def upload(host: str, key: str, path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    mime = "video/mp4" if path.suffix.lower() == ".mp4" else "image/png"
    with path.open("rb") as fh:
        r = httpx.post(
            host + "/task/openapi/upload",
            data={"apiKey": key, "fileType": "input"},
            files={"file": (path.name, fh, mime)},
            timeout=300,
        )
    body = r.json()
    if body.get("code") != 0:
        raise RuntimeError(f"upload failed: {body}")
    return body["data"]["fileName"]


def points(host: str, key: str) -> float:
    r = httpx.post(host + "/uc/openapi/accountStatus", json={"apikey": key}, timeout=30)
    return float((r.json().get("data") or {}).get("remainPoint") or 0)


def build_workflow(
    image_name: str,
    video_name: str,
    *,
    prompt: str,
    width: int,
    height: int,
    length: int,
    steps: int,
    ref_image_size: str,
    seed: int,
) -> dict:
    wf = json.loads(WORKFLOW_TEMPLATE.read_text(encoding="utf-8"))
    wf["1"]["inputs"]["unet_name"] = UNET
    wf["5"]["inputs"]["lora_name"] = LORA
    wf["10"]["inputs"]["clip_name"] = CLIP
    wf["22"]["inputs"]["vae_name"] = VIDEO_VAE
    wf["23"]["inputs"]["vae_name"] = AUDIO_VAE

    wf["11"]["inputs"]["image"] = image_name
    for node in ("24", "25"):
        wf.pop(node, None)
    wf["12"]["inputs"].pop("ref_images.ref_image_1", None)
    wf["12"]["inputs"].pop("ref_images.ref_image_2", None)

    wf["30"] = {"class_type": "LoadVideo", "inputs": {"file": video_name}, "_meta": {"title": "Load driving video"}}
    wf["31"] = {
        "class_type": "GetVideoComponents",
        "inputs": {"video": ["30", 0]},
        "_meta": {"title": "Frames / audio / fps"},
    }
    wf["12"]["inputs"]["ref_videos.ref_video_0"] = ["31", 0]

    wf["12"]["inputs"]["prompt"] = prompt
    wf["12"]["inputs"]["width"] = width
    wf["12"]["inputs"]["height"] = height
    wf["12"]["inputs"]["length"] = length
    wf["12"]["inputs"]["ref_image_size"] = ref_image_size

    wf.pop("26", None)
    wf.pop("28", None)
    wf["8"]["inputs"]["model"] = ["5", 0]
    wf["15"]["inputs"]["model"] = ["8", 0]
    wf["15"]["inputs"]["steps"] = steps
    wf["16"]["inputs"]["model"] = ["8", 0]
    wf["17"]["inputs"]["latent_image"] = ["12", 1]
    wf["20"]["inputs"]["images"] = ["18", 0]
    wf["20"]["inputs"]["audio"] = ["19", 0]
    wf["21"]["inputs"]["video"] = ["20", 0]
    wf["13"]["inputs"]["noise_seed"] = seed
    return wf


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MiniMax H3 Ref2VA on RunningHub (consumer key).")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE, help="identity still (B1 final)")
    parser.add_argument("--ref-video", type=Path, required=True, help="1 s 24 fps grey motion reference (mp4)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--name", default="h3")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--length", type=int, default=124, help="frame count at 24 fps; 124 = ~5 s")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--ref-image-size", choices=["match", "max"], default="max")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workflow-id", default="2027286197722161154")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    key, host = load_key()
    before = points(host, key)
    print(f"points before: {before:.2f}")
    print(f"image: {args.image}")
    print(f"ref video: {args.ref_video}")

    if args.dry_run:
        wf = build_workflow("PLACEHOLDER_IMAGE", "PLACEHOLDER_VIDEO", prompt=args.prompt,
                            width=args.width, height=args.height, length=args.length,
                            steps=args.steps, ref_image_size=args.ref_image_size, seed=args.seed)
        print(f"workflow nodes: {len(wf)}; dry-run: no upload, no submit.")
        return

    image_name = upload(host, key, args.image)
    video_name = upload(host, key, args.ref_video)
    print("uploaded:", image_name, video_name)

    wf = build_workflow(image_name, video_name, prompt=args.prompt, width=args.width,
                        height=args.height, length=args.length, steps=args.steps,
                        ref_image_size=args.ref_image_size, seed=args.seed)
    payload = {
        "apiKey": key,
        "workflowId": args.workflow_id,
        "workflow": json.dumps(wf, ensure_ascii=False),
        "instanceType": "default",
        "usePersonalQueue": False,
    }
    body = httpx.post(host + "/task/openapi/create", json=payload, timeout=180).json()
    print("submit:", json.dumps(body, ensure_ascii=False)[:1200])
    if body.get("code") != 0:
        return
    task_id = body["data"]["taskId"]

    last = None
    start = time.time()
    while time.time() - start < 1800:
        time.sleep(5)
        raw = httpx.post(
            host + "/openapi/v2/query",
            headers={"Authorization": f"Bearer {key}"},
            json={"taskId": task_id},
            timeout=60,
        ).json()
        status = raw.get("status")
        if status != last:
            print(f"status {status}  elapsed {time.time()-start:.0f}s")
            last = status
        if status == "SUCCESS":
            args.out_dir.mkdir(parents=True, exist_ok=True)
            usage = raw.get("usage") or {}
            after = points(host, key)
            for i, item in enumerate(raw.get("results") or []):
                url = item.get("url") or item.get("outputUrl")
                if not url:
                    continue
                path = args.out_dir / f"{args.name}_{i}.mp4"
                path.write_bytes(httpx.get(url, timeout=600).content)
                print("saved", path)
            (args.out_dir / f"{args.name}_task.json").write_text(
                json.dumps({"task_id": task_id, "prompt": args.prompt, "raw": raw},
                           ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"points {before:.2f} -> {after:.2f} (charged {usage.get('chargedPoint')})")
            return
        if status in {"FAILED", "CANCEL"}:
            print(json.dumps(raw, ensure_ascii=False, indent=2)[:5000])
            return
    print("timeout; task", task_id)


if __name__ == "__main__":
    main()
