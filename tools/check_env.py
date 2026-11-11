"""Check the locked NRU environment (P1/P2)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "tools" / "env.lock.json"


def check_blender() -> dict:
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    exe = Path(lock["blender"]["path"])
    result = {"path": str(exe), "exists": exe.exists(), "version": None, "ok": False}
    if not exe.exists():
        return result
    proc = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=60)
    first = (proc.stdout or proc.stderr).splitlines()
    result["version"] = first[0].strip() if first else ""
    result["ok"] = lock["blender"]["version"].split()[0] in (result["version"] or "")
    return result


def check_mpfb() -> dict:
    root = Path(r"D:\Tools\blender-4.5.16-windows-x64\portable\extensions")
    extension = root / "user_default" / "mpfb"
    base = root / ".user" / "user_default" / "mpfb"
    assets = base / "data" / "packs"
    required = ["makehuman_system_assets", "faceunits01", "visemes01", "visemes02"]
    result = {
        "extension_dir": str(extension),
        "user_data_dir": str(base),
        "extension_exists": (extension / "blender_manifest.toml").exists(),
        "asset_packs": {name: (assets / f"{name}.json").exists() for name in required},
    }
    result["ok"] = result["extension_exists"] and all(result["asset_packs"].values())
    return result


def check_torch() -> dict:
    result = {"python": sys.version, "torch": None, "cuda": None, "gpu": None, "ok": False}
    try:
        import torch

        result["torch"] = torch.__version__
        result["cuda"] = torch.version.cuda
        result["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            result["gpu"] = torch.cuda.get_device_name(0)
            result["capability"] = ".".join(str(x) for x in torch.cuda.get_device_capability(0))
        result["ok"] = bool(result["cuda_available"])
    except Exception as exc:  # noqa: BLE001
        result["error"] = repr(exc)
    return result


def main() -> int:
    report = {
        "blender": check_blender(),
        "mpfb": check_mpfb(),
        "torch": check_torch(),
    }
    report["ok"] = all(report[k]["ok"] for k in ("blender", "mpfb", "torch"))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    out = ROOT / "docs" / "results" / "env_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
