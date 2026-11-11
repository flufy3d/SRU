"""Manual determinism benchmark (not collected by pytest).

Run the same 256x256 training config twice for 200 steps and compare the final
loss plus the model state_dict SHA256::

    python tests/determinism_bench.py --resolution 256 --steps 200
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nru.train import load_config, run_training


def state_sha(checkpoint: Path) -> str:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload["model"]
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/overfit20.yaml"))
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--out", type=Path, default=Path("tmp/train/determinism"))
    args = parser.parse_args()

    base = load_config(args.config)
    base["data"]["resolution"] = args.resolution
    base["model"]["resolution"] = args.resolution
    base["data"]["num_workers"] = 0
    base["train"]["max_steps"] = args.steps
    base["train"]["min_steps"] = 0
    base["train"]["target_psnr"] = None
    base["train"]["warmup_steps"] = 50
    base["train"]["log_every"] = 1000
    base["train"]["save_every_steps"] = args.steps
    base["eval"]["every_steps"] = args.steps
    base["eval"]["num_workers"] = 0
    base["eval"]["val_max_samples"] = 4
    base["eval"]["val_ssim_max_samples"] = 1
    base["eval"]["max_samples"] = 4
    base["eval"]["ssim_max_samples"] = 1
    base["eval"]["num_grids"] = 0

    results = []
    for name in ("a", "b"):
        run_dir = args.out / name
        if run_dir.exists():
            shutil.rmtree(run_dir)
        metrics = run_training(
            base,
            run_dir=run_dir,
            max_steps=args.steps,
            device=args.device,
            num_workers=0,
            progress=False,
        )
        results.append(
            {
                "run": name,
                "final_step_loss": metrics["training"]["final_step_loss"],
                "final_step_mse": metrics["training"]["final_step_mse"],
                "psnr": metrics["psnr"],
                "sha256": state_sha(run_dir / "last.pth"),
            }
        )
    identical = (
        results[0]["final_step_loss"] == results[1]["final_step_loss"]
        and results[0]["sha256"] == results[1]["sha256"]
    )
    report = {"resolution": args.resolution, "steps": args.steps, "runs": results, "identical": identical}
    print(json.dumps(report, indent=2))
    return 0 if identical else 1


if __name__ == "__main__":
    raise SystemExit(main())
