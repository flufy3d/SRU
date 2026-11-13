"""Free-form MiniMax H3 performance pilot (no grey driver video).

New B2-free route: H3 only gets one character reference image plus a textual
performance script.  No `ref_videos` is connected, so H3 cannot copy grey
frames; the head turn / expression coverage has to come from the prompt.

The workflow is the same Ref2VA graph as `h3_video.py`, reduced to a single
`ref_images.ref_image_0`, with nodes 24/25 (extra reference images) and the
optional low-VRAM wrapper removed.  Model / LoRA / CLIP / VAE names match the
validated B2 recipe.

Usage (one 10 s pilot):
    .venv/Scripts/python.exe tools/runninghub/h3_freeform.py \
        --name pilot_01 --length 248

Fallback 5 s segments (chain last frame -> next reference):
    .venv/Scripts/python.exe tools/runninghub/h3_freeform.py \
        --name part_a --length 124 --script face
    .venv/Scripts/python.exe tools/runninghub/h3_freeform.py \
        --name part_b --length 124 --script turn \
        --image-from-last-frame data/teacher/b2free/pilot/part_a/part_a_0.mp4

`--qa-only <mp4>` re-runs local QA without any API call.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from h3_video import (  # noqa: E402
    AUDIO_VAE,
    CLIP,
    LORA,
    UNET,
    VIDEO_VAE,
    load_key,
    points,
    upload,
)

WORKFLOW_TEMPLATE = Path(__file__).with_name("h3_ref2va_api.json")
DEFAULT_IMAGE = ROOT / "data" / "teacher" / "b1" / "final" / "mingyue_b1_final.png"
OUT_ROOT = ROOT / "data" / "teacher" / "b2free" / "pilot"
LEDGER = ROOT / "data" / "teacher" / "b2free" / "ledger.jsonl"
MP_HELPER = ROOT / "tmp" / "b2free" / "mp_face_labels.py"
MP_PYTHON = ROOT / "tmp" / "labels_env" / "Scripts" / "python.exe"
MP_MODEL = ROOT / "runs" / "labels_baseline" / "model" / "face_landmarker.task"

PREFIX = (
    "同一角色溟月，同一 3D CG 风格、同一服装/头饰/鲸鳍耳、同一深海观测室背景。"
    "固定相机，三脚架完全锁定：不移动、不推近、不拉远、不变焦、不摇摄、不切换镜头、不剪辑；"
    "人物在画面中的大小和构图从头到尾保持不变。"
)
SUFFIX = (
    "动作自然连续，身份稳定，无文字/水印/多余人物。"
    "保持 <Picture 1> 的近景构图与头肩比例；512×512，24fps。"
)

SCRIPTS = {
    "full": (
        PREFIX
        + "表演：眨眼、微笑、张嘴、O 型嘴、U 型嘴、挑眉、皱眉、向左转头约 30 度、"
        "向右转头约 30 度、抬头/低头、回到中立。" + SUFFIX
    ),
    "face": (
        PREFIX
        + "表演：眨眼两次、微笑、张嘴、O 型嘴、U 型嘴、抿嘴、挑眉、皱眉、回到中立。"
        "头部基本正对镜头，只允许轻微自然摆动。" + SUFFIX
    ),
    "turn": (
        PREFIX
        + "表演：从正脸开始，向左转头约 30 度并停留一瞬，回到正脸；"
        "再向右转头约 30 度并停留一瞬，回到正脸；最后回到中立。"
        "转头时脸部轮廓和侧脸可见，脖子自然转动，肩膀基本不动。" + SUFFIX
    ),
    "pitch": (
        PREFIX
        + "表演：抬头约 20 度，低头约 20 度，向左轻侧头，向右轻侧头，回到中立；"
        "配合眨眼和轻微微笑。" + SUFFIX
    ),
}


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------
def build_workflow(
    image_name: str,
    *,
    prompt: str,
    width: int,
    height: int,
    length: int,
    steps: int,
    ref_image_size: str,
    seed: int,
    low_vram: bool,
    name: str,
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

    inp = wf["12"]["inputs"]
    for key in ("ref_images.ref_image_1", "ref_images.ref_image_2", "ref_videos.ref_video_0"):
        inp.pop(key, None)
    inp["prompt"] = prompt
    inp["width"] = width
    inp["height"] = height
    inp["length"] = length
    inp["ref_image_size"] = ref_image_size

    if low_vram:
        wf["26"] = {
            "class_type": "MiniMaxLowVRAMAttention",
            "inputs": {"head_chunks": 4, "model": ["8", 0]},
            "_meta": {"title": "MiniMax H3 Low VRAM Attention"},
        }
        wf["28"] = {
            "class_type": "MiniMaxChunkFeedForward",
            "inputs": {"chunks": 2, "seq_threshold": 4096, "model": ["26", 0]},
            "_meta": {"title": "MiniMax H3 Chunk FeedForward"},
        }
        wf["15"]["inputs"]["model"] = ["28", 0]
        wf["16"]["inputs"]["model"] = ["28", 0]
    else:
        wf.pop("26", None)
        wf.pop("28", None)
        wf["8"]["inputs"]["model"] = ["5", 0]
        wf["15"]["inputs"]["model"] = ["8", 0]
        wf["16"]["inputs"]["model"] = ["8", 0]

    wf["17"]["inputs"]["latent_image"] = ["12", 1]
    wf["15"]["inputs"]["steps"] = steps
    wf["13"]["inputs"]["noise_seed"] = seed
    wf["20"]["inputs"]["fps"] = 24
    wf["21"]["inputs"]["filename_prefix"] = f"b2free/{name}"
    return wf


def workflow_audit(wf: dict) -> dict:
    inp = wf["12"]["inputs"]
    return {
        "nodes": len(wf),
        "ref_images": sorted(k for k in inp if k.startswith("ref_images.")),
        "ref_videos": sorted(k for k in inp if k.startswith("ref_videos.")),
        "length": inp["length"],
        "size": [inp["width"], inp["height"]],
        "has_low_vram": "26" in wf and "28" in wf,
        "model_chain": {k: wf[k]["inputs"].get("model") for k in ("8", "15", "16") if k in wf},
    }


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
def extract_last_frame(video: Path, out_png: Path) -> Path:
    import imageio.v2 as iio
    from PIL import Image

    reader = iio.get_reader(str(video))
    try:
        n = reader.count_frames()
        frame = reader.get_data(n - 1)
    finally:
        reader.close()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(out_png)
    return out_png


def append_ledger(record: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def generate(args, prompt: str) -> int:
    out_dir: Path = args.out_dir or (OUT_ROOT / args.name)
    out_dir.mkdir(parents=True, exist_ok=True)

    image = args.image
    if args.image_from_last_frame:
        image = extract_last_frame(args.image_from_last_frame, out_dir / "ref_from_last.png")
        print(f"reference image: last frame of {args.image_from_last_frame} -> {image}")

    key, host = load_key()
    before = points(host, key)
    print(f"points before: {before:.2f}")
    print(f"image: {image}")
    print(f"length: {args.length} ({args.length / 24:.2f} s @ 24fps), size {args.width}x{args.height}")

    if args.dry_run:
        wf = build_workflow(
            "PLACEHOLDER_IMAGE",
            prompt=prompt,
            width=args.width,
            height=args.height,
            length=args.length,
            steps=args.steps,
            ref_image_size=args.ref_image_size,
            seed=args.seed,
            low_vram=args.low_vram,
            name=args.name,
        )
        (out_dir / "workflow.json").write_text(
            json.dumps(wf, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("workflow audit:", json.dumps(workflow_audit(wf), ensure_ascii=False))
        print("dry-run: no upload, no submit.")
        return 0

    image_name = upload(host, key, image)
    print("uploaded:", image_name)
    wf = build_workflow(
        image_name,
        prompt=prompt,
        width=args.width,
        height=args.height,
        length=args.length,
        steps=args.steps,
        ref_image_size=args.ref_image_size,
        seed=args.seed,
        low_vram=args.low_vram,
        name=args.name,
    )
    (out_dir / "workflow.json").write_text(
        json.dumps(wf, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("workflow audit:", json.dumps(workflow_audit(wf), ensure_ascii=False))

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
        return 2
    task_id = body["data"]["taskId"]

    start = time.time()
    last = None
    while time.time() - start < args.timeout:
        time.sleep(5)
        raw = httpx.post(
            host + "/openapi/v2/query",
            headers={"Authorization": f"Bearer {key}"},
            json={"taskId": task_id},
            timeout=60,
        ).json()
        status = raw.get("status")
        if status != last:
            print(f"status {status}  elapsed {time.time() - start:.0f}s")
            last = status

        if status == "SUCCESS":
            after = points(host, key)
            usage = raw.get("usage") or {}
            charged = float(usage.get("chargedPoint") or 0.0)
            if charged <= 0:
                charged = max(0.0, before - after)
            saved = []
            for i, item in enumerate(raw.get("results") or []):
                url = item.get("url") or item.get("outputUrl")
                if not url:
                    continue
                suffix = Path(url.split("?")[0]).suffix or ".mp4"
                path = out_dir / f"{args.name}_{i}{suffix}"
                path.write_bytes(httpx.get(url, timeout=900).content)
                saved.append(path)
                print("saved", path)
            record = {
                "name": args.name,
                "task_id": task_id,
                "script": args.script,
                "prompt": prompt,
                "image": str(image),
                "image_upload_name": image_name,
                "width": args.width,
                "height": args.height,
                "length": args.length,
                "fps": 24,
                "duration_s": round(args.length / 24.0, 3),
                "steps": args.steps,
                "seed": args.seed,
                "ref_image_size": args.ref_image_size,
                "low_vram": args.low_vram,
                "points_before": before,
                "points_after": after,
                "charged_point": charged,
                "point_delta": round(before - after, 4),
                "status": status,
                "saved": [str(p) for p in saved],
                "created_at": datetime.now(timezone.utc).isoformat(),
                "workflow_audit": workflow_audit(wf),
                "usage": usage,
                "raw": raw,
            }
            (out_dir / "task.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            append_ledger({k: record[k] for k in (
                "name", "task_id", "script", "length", "duration_s", "charged_point",
                "points_before", "points_after", "status", "created_at")})
            print(f"points {before:.2f} -> {after:.2f} (chargedPoint {charged:.2f})")
            if charged > args.max_charge:
                print(f"BUDGET ALERT: charged {charged:.2f} > max {args.max_charge:.2f}; stop.")
                return 3
            if not args.no_qa and saved:
                try:
                    run_qa(saved[0], out_dir, image, args.name)
                except Exception as exc:  # noqa: BLE001
                    print(f"QA failed after a successful generation: {exc!r}")
            return 0

        if status in {"FAILED", "CANCEL"}:
            after = points(host, key)
            charged = float((raw.get("usage") or {}).get("chargedPoint") or 0.0)
            record = {
                "name": args.name,
                "task_id": task_id,
                "script": args.script,
                "prompt": prompt,
                "image": str(image),
                "length": args.length,
                "status": status,
                "points_before": before,
                "points_after": after,
                "charged_point": charged,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "raw": raw,
            }
            (out_dir / "task.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            append_ledger({k: record[k] for k in (
                "name", "task_id", "script", "length", "charged_point",
                "points_before", "points_after", "status", "created_at")})
            print(json.dumps(raw, ensure_ascii=False, indent=2)[:5000])
            print(f"points {before:.2f} -> {after:.2f} (chargedPoint {charged:.2f})")
            if charged > args.unexpected_charge:
                print(f"UNEXPECTED CHARGE ALERT: {charged:.2f} > {args.unexpected_charge:.2f}; stop.")
            return 2

    print("timeout; task", task_id)
    return 4


# ---------------------------------------------------------------------------
# Local QA
# ---------------------------------------------------------------------------
def _scaled_box(box: tuple[int, int, int, int], size: tuple[int, int]) -> tuple[int, int, int, int]:
    if size == (512, 512):
        return box
    sx, sy = size[0] / 512.0, size[1] / 512.0
    x0, x1, y0, y1 = box
    return (
        int(round(x0 * sx)),
        int(round(x1 * sx)),
        int(round(y0 * sy)),
        int(round(y1 * sy)),
    )


def run_qa(video: Path, out_dir: Path, ref_image: Path, name: str) -> int:
    import imageio.v2 as iio
    import numpy as np
    from PIL import Image, ImageDraw
    from skimage.color import rgb2gray, rgb2hsv
    from skimage.filters import laplace
    from skimage.metrics import structural_similarity
    from skimage.registration import phase_cross_correlation

    FACE_BOX = (170, 342, 150, 325)
    HAIR_BOX = (140, 372, 55, 180)
    EYE_BOX = (185, 335, 238, 300)
    MOUTH_BOX = (215, 300, 296, 328)
    BG_STRIPS = [
        (slice(0, 64), slice(64, 448)),
        (slice(64, 448), slice(0, 64)),
        (slice(64, 448), slice(448, 512)),
    ]

    def crop(img, box):
        x0, x1, y0, y1 = box
        return img[y0:y1, x0:x1]

    def norm_hist(img, box, bins=(12, 8, 8)):
        hsv = rgb2hsv(crop(img, box).astype(np.float32) / 255.0)
        hist, _ = np.histogramdd(
            [hsv[..., 0].ravel(), hsv[..., 1].ravel(), hsv[..., 2].ravel()],
            bins=bins, range=[(0, 1), (0, 1), (0, 1)],
        )
        hist = hist.ravel().astype(np.float64)
        return hist / max(hist.sum(), 1e-9)

    def hist_corr(a, b):
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b) / denom) if denom > 0 else float("nan")

    def bg_ssim(a, b):
        vals, weights = [], []
        for rs, cs in BG_STRIPS:
            x, y = a[rs, cs], b[rs, cs]
            try:
                vals.append(float(structural_similarity(x, y, channel_axis=2, data_range=255)))
            except Exception:
                vals.append(float("nan"))
            weights.append(x.shape[0] * x.shape[1])
        return float(np.average(vals, weights=weights))

    def phase_shift(ref, mov):
        a = rgb2gray(ref[0:64, 64:448].astype(np.float32) / 255.0)
        b = rgb2gray(mov[0:64, 64:448].astype(np.float32) / 255.0)
        try:
            shift, _, _ = phase_cross_correlation(a, b, upsample_factor=10, normalization=None)
            return float(shift[1]), float(shift[0])
        except Exception:
            return float("nan"), float("nan")

    reader = iio.get_reader(str(video))
    meta = reader.get_meta_data()
    fps = float(meta.get("fps") or 24.0)
    n = int(reader.count_frames())
    first = reader.get_data(0)
    h, w = first.shape[:2]
    size = (w, h)
    face_box = _scaled_box(FACE_BOX, size)
    hair_box = _scaled_box(HAIR_BOX, size)
    eye_box = _scaled_box(EYE_BOX, size)
    mouth_box = _scaled_box(MOUTH_BOX, size)

    ref = np.asarray(Image.open(ref_image).convert("RGB").resize((w, h), Image.LANCZOS))
    ref_face_hist = norm_hist(ref, face_box)
    ref_hair_hist = norm_hist(ref, hair_box)
    first_face_hist = norm_hist(first, face_box)
    first_hair_hist = norm_hist(first, hair_box)

    idx = np.linspace(0, n - 1, 16).round().astype(int)
    tile = 256
    sheet = Image.new("RGB", (4 * tile, 4 * tile), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    for k, i in enumerate(idx):
        im = Image.fromarray(reader.get_data(int(i))).resize((tile, tile), Image.LANCZOS)
        x, y = (k % 4) * tile, (k // 4) * tile
        sheet.paste(im, (x, y))
        draw.rectangle([x, y, x + 92, y + 16], fill=(0, 0, 0))
        draw.text((x + 3, y + 2), f"f{int(i)} {i / fps:.1f}s", fill=(255, 255, 0))
    sheet_path = out_dir / "contact_sheet.png"
    sheet.save(sheet_path)

    base = first
    face_hist_corr, hair_hist_corr = [], []
    face_hist_corr0, hair_hist_corr0 = [], []
    face_sat, near_grey = [], []
    eye_blue, mouth_dark = [], []
    bg_ssim_v, bg_dx, bg_dy = [], [], []
    gray = rgb2gray(first.astype(np.float32) / 255.0)
    prev_gray = None
    mad, flick = [], []
    for i in range(n):
        img = reader.get_data(i)
        hsv = rgb2hsv(crop(img, face_box).astype(np.float32) / 255.0)
        s, v = hsv[..., 1], hsv[..., 2]
        near_grey.append(float(np.mean((s < 0.05) & (v > 0.25))))
        face_sat.append(float(s.mean()))
        face_hist_corr.append(hist_corr(norm_hist(img, face_box), ref_face_hist))
        hair_hist_corr.append(hist_corr(norm_hist(img, hair_box), ref_hair_hist))
        face_hist_corr0.append(hist_corr(norm_hist(img, face_box), first_face_hist))
        hair_hist_corr0.append(hist_corr(norm_hist(img, hair_box), first_hair_hist))
        he = rgb2hsv(crop(img, eye_box).astype(np.float32) / 255.0)
        eye_blue.append(float(np.mean((he[..., 0] > 0.45) & (he[..., 0] < 0.75) &
                                       (he[..., 1] > 0.35) & (he[..., 2] > 0.12))))
        hm = rgb2hsv(crop(img, mouth_box).astype(np.float32) / 255.0)
        mouth_dark.append(float(np.mean(hm[..., 2] < 0.22)))
        bg_ssim_v.append(bg_ssim(base, img))
        dx, dy = phase_shift(base, img)
        bg_dx.append(dx)
        bg_dy.append(dy)
        g = rgb2gray(img.astype(np.float32) / 255.0)
        if prev_gray is not None:
            d = np.abs(g - prev_gray)
            mad.append(float(d.mean()))
            flick.append(float(np.mean(np.abs(laplace(d)))))
        prev_gray = g
    reader.close()

    near = np.asarray(near_grey)
    ranges = []
    start = None
    for i, flag in enumerate(near > 0.25):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            ranges.append([start, i - 1])
            start = None
    if start is not None:
        ranges.append([start, n - 1])

    def stats(values):
        a = np.asarray(values, dtype=np.float64)
        a = a[np.isfinite(a)]
        if not len(a):
            return {"mean": None, "min": None, "max": None}
        return {"mean": float(a.mean()), "min": float(a.min()), "max": float(a.max())}

    summary: dict = {
        "video": str(video),
        "name": name,
        "num_frames": n,
        "fps": fps,
        "size": [w, h],
        "duration_s": round(n / fps, 3),
        "identity": {
            "face_hist_corr_b1": stats(face_hist_corr),
            "hair_hist_corr_b1": stats(hair_hist_corr),
            "face_hist_corr_frame0": stats(face_hist_corr0),
            "hair_hist_corr_frame0": stats(hair_hist_corr0),
            "face_hist_corr_per_second": [
                float(np.nanmean(face_hist_corr[s:s + int(round(fps))]))
                for s in range(0, n, int(round(fps)))
            ],
        },
        "background": {
            "ssim_vs_frame0": stats(bg_ssim_v),
            "max_abs_dx_px": float(np.nanmax(np.abs(bg_dx))) if np.isfinite(bg_dx).any() else None,
            "max_abs_dy_px": float(np.nanmax(np.abs(bg_dy))) if np.isfinite(bg_dy).any() else None,
        },
        "flicker": {
            "mad_mean": float(np.mean(mad)) if mad else None,
            "mad_max": float(np.max(mad)) if mad else None,
            "laplacian_mean": float(np.mean(flick)) if flick else None,
            "laplacian_max": float(np.max(flick)) if flick else None,
            "laplacian_max_frame": int(np.argmax(flick) + 1) if flick else None,
        },
        "grey": {
            "face_near_grey_mean": float(near.mean()),
            "face_near_grey_max": float(near.max()),
            "face_near_grey_max_frame": int(np.argmax(near)),
            "near_grey_frames": int(np.sum(near > 0.25)),
            "near_grey_ranges": ranges,
            "face_sat_mean": float(np.mean(face_sat)),
            "face_sat_min": float(np.min(face_sat)),
        },
        "expression_curves": {
            "eye_blue": stats(eye_blue),
            "mouth_dark": stats(mouth_dark),
        },
        "curves": {
            "face_hist_corr": [round(float(x), 4) for x in face_hist_corr],
            "hair_hist_corr": [round(float(x), 4) for x in hair_hist_corr],
            "near_grey": [round(float(x), 4) for x in near_grey],
            "bg_ssim": [round(float(x), 4) for x in bg_ssim_v],
            "bg_dx": [round(float(x), 3) for x in bg_dx],
            "bg_dy": [round(float(x), 3) for x in bg_dy],
            "mad": [round(float(x), 5) for x in mad],
            "flicker": [round(float(x), 6) for x in flick],
        },
    }

    # Optional MediaPipe head-pose / blendshape labels (W1 env, QA only).
    labels_path = out_dir / "face_labels.json"
    if MP_HELPER.is_file() and MP_PYTHON.is_file() and MP_MODEL.is_file():
        try:
            proc = subprocess.run(
                [str(MP_PYTHON), str(MP_HELPER), "--input", str(video),
                 "--out", str(labels_path), "--model", str(MP_MODEL)],
                capture_output=True, text=True, timeout=900,
            )
            if proc.returncode == 0 and labels_path.is_file():
                labels = json.loads(labels_path.read_text(encoding="utf-8"))
                summary["mediapipe"] = {
                    k: labels.get(k) for k in
                    ("num_frames", "detected", "detection_rate", "yaw", "blendshapes")
                }
            else:
                summary["mediapipe"] = {"error": (proc.stderr or "")[-1500:]}
        except Exception as exc:  # noqa: BLE001
            summary["mediapipe"] = {"error": repr(exc)}
    else:
        summary["mediapipe"] = {"skipped": "labels env / helper / model not found"}

    qa_path = out_dir / "qa.json"
    qa_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"QA frames={n} fps={fps:g} size={w}x{h} duration={n / fps:.2f}s")
    print(f"  identity face_hist {summary['identity']['face_hist_corr_b1']}")
    print(f"  background ssim {summary['background']['ssim_vs_frame0']} "
          f"max_shift=({summary['background']['max_abs_dx_px']}, {summary['background']['max_abs_dy_px']})")
    print(f"  flicker {summary['flicker']}")
    print(f"  grey max={summary['grey']['face_near_grey_max']:.4f} "
          f"frames>{0.25}={summary['grey']['near_grey_frames']}")
    mp = summary.get("mediapipe") or {}
    if mp.get("yaw"):
        print(f"  mediapipe yaw {mp['yaw']}  detection={mp['detection_rate']:.3f}")
    elif "error" in mp:
        print("  mediapipe error:", mp["error"][-300:])
    print("wrote", contact_sheet := sheet_path, qa_path)
    return 0


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Free-form H3 performance pilot (no ref video).")
    ap.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    ap.add_argument("--image-from-last-frame", type=Path, default=None,
                    help="use the last frame of this mp4 as the identity reference")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="default: data/teacher/b2free/pilot/<name>")
    ap.add_argument("--name", default="pilot_01")
    ap.add_argument("--script", choices=sorted(SCRIPTS), default="full")
    ap.add_argument("--prompt", default=None, help="override the whole performance prompt")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--length", type=int, default=248, help="frames @24fps; 248 ≈ 10.3 s")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--ref-image-size", choices=["match", "max"], default="max")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--low-vram", action="store_true")
    ap.add_argument("--workflow-id", default="2027286197722161154")
    ap.add_argument("--timeout", type=int, default=2700)
    ap.add_argument("--max-charge", type=float, default=50.0)
    ap.add_argument("--unexpected-charge", type=float, default=20.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-qa", action="store_true")
    ap.add_argument("--qa-only", type=Path, default=None, help="run local QA on an existing mp4")
    args = ap.parse_args()

    if args.qa_only:
        out_dir = args.out_dir or (OUT_ROOT / args.name)
        out_dir.mkdir(parents=True, exist_ok=True)
        return run_qa(args.qa_only, out_dir, args.image, args.name)

    prompt = args.prompt or SCRIPTS[args.script]
    return generate(args, prompt)


if __name__ == "__main__":
    raise SystemExit(main())
