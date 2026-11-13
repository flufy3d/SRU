import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from nru.data.base_family_dataset import BaseFamilyDataset


def _write_clip(root: Path, name: str = "clip_000000", *, with_control=True, with_residual=True):
    clip = root / "clips" / name
    (clip / "frames").mkdir(parents=True)
    (clip / "masks").mkdir()
    for i in range(2):
        Image.fromarray(np.full((4, 4, 3), i * 10, dtype=np.uint8)).save(
            clip / "frames" / f"{i:06d}.png"
        )
        Image.fromarray(np.full((4, 4), 255 if i == 0 else 0, dtype=np.uint8)).save(
            clip / "masks" / f"{i:06d}.png"
        )
    motion = np.zeros((2, 18), dtype=np.float32)
    motion[1, 0] = 0.5
    np.savez(
        clip / "params.npz",
        motion=motion,
        velocity=np.zeros_like(motion),
        frame=np.arange(2, dtype=np.int32),
    )
    meta = {"clip_id": f"train/{name}", "split": "train", "fps": 24, "num_frames": 2}
    (clip / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    if with_control:
        T, H, W = 2, 4, 4
        control = {
            "depth": np.ones((T, 1, H, W), dtype=np.float16),
            "normal": np.zeros((T, 3, H, W), dtype=np.float16),
            "uv": np.zeros((T, 2, H, W), dtype=np.float16),
            "part": np.ones((T, 1, H, W), dtype=np.uint8),
            "alpha": np.ones((T, 1, H, W), dtype=np.float16),
            "visibility": np.ones((T, 1, H, W), dtype=np.uint8),
            "landmark": np.zeros((T, 4, 3), dtype=np.float16),
            "control7": np.zeros((T, 7), dtype=np.float32),
            "control_mask": np.ones((T, 7), dtype=np.uint8),
            "camera_json": np.array(
                json.dumps({"fx": 100.0, "fy": 100.0, "cx": 2.0, "cy": 2.0})
            ),
        }
        np.savez(clip / "control.npz", **control)

    if with_residual:
        T, K, H, W = 2, 4, 4, 4
        np.savez(
            clip / "residual.npz",
            depth=np.ones((T, K, 1, H, W), dtype=np.float16),
            alpha=np.ones((T, K, 1, H, W), dtype=np.float16),
            normal=np.zeros((T, K, 3, H, W), dtype=np.float16),
            uv=np.zeros((T, K, 2, H, W), dtype=np.float16),
            part=np.ones((T, K, 1, H, W), dtype=np.uint8),
            feature=np.zeros((T, K, 8, H, W), dtype=np.float16),
        )

    np.save(clip / "part_masks.npy", np.zeros((2, 32, 4, 4), dtype=np.uint8))
    return clip


def test_base_family_dataset_sample(tmp_path: Path):
    _write_clip(tmp_path)
    ds = BaseFamilyDataset(tmp_path, split="train", resolution=4, load_part_masks=True)
    assert len(ds) == 2
    assert ds.has_control and ds.has_residual and ds.has_part_masks

    sample = ds[1]
    assert sample["control7"].shape == (7,)
    assert sample["control_mask"].shape == (7,)
    assert sample["base"]["depth"].shape == (1, 4, 4)
    assert sample["base"]["normal"].shape == (3, 4, 4)
    assert sample["residual"]["depth"].shape == (4, 1, 4, 4)
    assert sample["residual"]["feature"].shape == (4, 8, 4, 4)
    assert sample["part_masks"].shape == (32, 4, 4)
    assert sample["camera"]["fx"] == 100.0
    assert sample["image"].shape == (3, 4, 4)
    assert sample["mask"].shape == (1, 4, 4)
    assert isinstance(sample["control7"], torch.Tensor)
    assert ds.summary()["has_control"] is True


def test_base_family_dataset_missing_sidecars(tmp_path: Path):
    _write_clip(tmp_path, with_control=False, with_residual=False)
    ds = BaseFamilyDataset(tmp_path, split="train", resolution=4)
    assert not ds.has_control
    assert not ds.has_residual
    sample = ds[0]
    assert sample["base"] == {}
    assert sample["residual"] == {}
    assert sample["has_control"] is False
    assert sample["has_residual"] is False
    assert sample["control7"].shape == (7,)
    assert sample["control_mask"].sum() == 0


def test_base_family_dataset_split_filter(tmp_path: Path):
    _write_clip(tmp_path, "clip_000000")
    train = BaseFamilyDataset(tmp_path, split="train", resolution=4)
    assert len(train) == 2
    val = BaseFamilyDataset(tmp_path, split="val", resolution=4)
    assert len(val) == 0
