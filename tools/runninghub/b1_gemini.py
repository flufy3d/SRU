"""Generate B1 Mingyue key visuals with Gemini 3.1 Flash on RunningHub.

Consumer AI App path (not the enterprise-only standard-model API).
Uses the exact Live2D reference crops:
  data/teacher/refs/mingyue_face.png
  data/teacher/refs/mingyue_full.png
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "runninghub.local.json"
APP_ID = "2027290461697740801"  # 最新全能图片编辑模型v2图生图gemini-3.1-flash
FACE = ROOT / "data" / "teacher" / "refs" / "mingyue_face.png"
FULL = ROOT / "data" / "teacher" / "refs" / "mingyue_full.png"
OUT = ROOT / "data" / "teacher" / "b1" / "gemini_runs"

PROMPT = """图1是溟月的精确脸部特写；图2是她的精确全身设定。
必须严格保留图1的同一张脸、同一双青蓝色眼睛、同一款白色女仆头饰、同一对鲸鱼鳍耳；严格保留图2的白色高领衬衫、海军蓝束腰、蓝宝石领结、白色围裙上的蓝色鲸鱼刺绣、深蓝百褶裙、白色荷叶边、白色过膝袜、蓝色鞋和蓝色鲸鱼尾巴。不要换脸，不要改变发型、头饰、耳鳍、服装和配色，不要重新设计。

风格：高品质 3D CG / CGI 卡通风格，现代游戏角色的三渲二与立体渲染，体积感强，柔和次表面散射，精细发丝与布料质感，电影级景深与轮廓光；保留二次元角色的面部比例，但皮肤、头发、布料和金属呈现真实 3D 体积与光泽；不要 2D 平涂，不要塑料感。

场景：深夜深海观测休息室。身后是弧形玻璃舷窗，深蓝海水、远处鲸影、柔和焦散光斑；左侧黄铜台灯提供暖色轮廓光；深蓝/青色主调，金色点缀；背景大结构简洁，低频细节；无文字、无水印、无多余人物。

构图：1:1 方形，半身/近景；人物居中，肩线在底部，不要露手。"""


def load_key() -> tuple[str, str]:
    import os

    raw = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8")) if DEFAULT_CONFIG.exists() else {}
    key = os.environ.get("RUNNINGHUB_API_KEY") or raw.get("api_key")
    if not key:
        raise SystemExit("RunningHub key not found in configs/runninghub.local.json or RUNNINGHUB_API_KEY")
    base_url = str(raw.get("base_url") or "https://www.runninghub.ai/openapi/v2")
    return key, base_url.rsplit("/openapi/", 1)[0]


def upload(host: str, key: str, path: Path) -> str:
    with path.open("rb") as fh:
        r = httpx.post(
            host + "/task/openapi/upload",
            data={"apiKey": key, "fileType": "input"},
            files={"file": (path.name, fh, "image/png")},
            timeout=180,
        )
    body = r.json()
    if body.get("code") != 0:
        raise RuntimeError(body)
    return body["data"]["fileName"]


def points(host: str, key: str) -> float:
    r = httpx.post(host + "/uc/openapi/accountStatus", json={"apikey": key}, timeout=30)
    return float((r.json().get("data") or {}).get("remainPoint") or 0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate B1 Mingyue 3D CG key visuals (Gemini 3.1 Flash).")
    parser.add_argument("--face", type=Path, default=FACE)
    parser.add_argument("--full", type=Path, default=FULL)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--variants", type=int, default=2)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    key, host = load_key()
    before = points(host, key)
    print(f"points before: {before:.2f}")
    print(f"face: {args.face}")
    print(f"full: {args.full}")

    if args.dry_run:
        print("dry-run: no upload, no submit.")
        return

    face_name = upload(host, key, args.face)
    full_name = upload(host, key, args.full)
    print("uploaded:", face_name, full_name)

    for i in range(1, args.variants + 1):
        nodes = httpx.get(host + "/api/webapp/apiCallDemo",
                          params={"apiKey": key, "webappId": APP_ID}, timeout=60).json()["data"]["nodeInfoList"]
        values = {
            ("40", "image"): face_name,
            ("132", "image"): full_name,
            ("58", "text"): args.prompt,
            ("129", "aspectRatio"): "1:1",
            ("129", "resolution"): "2k",
        }
        for node in nodes:
            k = (str(node.get("nodeId")), str(node.get("fieldName")))
            if k in values:
                node["fieldValue"] = values[k]

        body = None
        for attempt in range(2):
            body = httpx.post(host + "/task/openapi/ai-app/run",
                              json={"apiKey": key, "webappId": int(APP_ID), "nodeInfoList": nodes},
                              timeout=180).json()
            if body.get("code") == 0 or "Storage request deadline" not in str(body):
                break
            print(f"[v{i}] storage retry {attempt+1}")
            time.sleep(3)
        print(f"[v{i}] submit {json.dumps(body, ensure_ascii=False)[:240]}")
        if body.get("code") != 0:
            continue
        task_id = body["data"]["taskId"]

        last = None
        start = time.time()
        while time.time() - start < 1200:
            time.sleep(5)
            raw = httpx.post(host + "/openapi/v2/query",
                             headers={"Authorization": f"Bearer {key}"},
                             json={"taskId": task_id}, timeout=60).json()
            status = raw.get("status")
            if status != last:
                print(f"[v{i}] status {status}")
                last = status
            if status == "SUCCESS":
                args.out_dir.mkdir(parents=True, exist_ok=True)
                usage = raw.get("usage") or {}
                for j, item in enumerate(raw.get("results") or []):
                    url = item.get("url") or item.get("outputUrl")
                    if url:
                        path = args.out_dir / f"v{i}_{j}.png"
                        path.write_bytes(httpx.get(url, timeout=300).content)
                        print(f"[v{i}] saved {path}")
                after = points(host, key)
                ledger = ROOT / "runs" / "teacher" / "app_runs.jsonl"
                ledger.parent.mkdir(parents=True, exist_ok=True)
                with ledger.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({
                        "app": "gemini-3.1-flash-image-edit", "purpose": "B1 3D CG",
                        "task_id": task_id, "prompt": args.prompt,
                        "points_before": before, "points_after": after,
                        "chargedPoint": usage.get("chargedPoint"), "raw": raw,
                    }, ensure_ascii=False) + "\n")
                print(f"[v{i}] points {before:.2f} -> {after:.2f} (charged {usage.get('chargedPoint')})")
                break
            if status in {"FAILED", "CANCEL"}:
                print(json.dumps(raw, ensure_ascii=False)[:2000])
                break


if __name__ == "__main__":
    main()
