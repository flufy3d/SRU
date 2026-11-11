"""Dataset contract tests (data-format-v0.md + synthetic fallback)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from nru.data import ClipDataset, FrameDataset, SyntheticDataset, build_dataloader, discover_clips
from nru.motion import velocity_from_motion


def _write_clip(
    root: Path,
    split: str,
    name: str,
    *,
    num_frames: int = 4,
    resolution: int = 32,
    with_mask: bool = True,
) -> Path:
    clip_dir = root / split / name
    (clip_dir / "frames").mkdir(parents=True)
    if with_mask:
        (clip_dir / "masks").mkdir(parents=True)
    meta = {
        "clip_id": f"{split}/{name}",
        "split": split,
        "source": "procedural",
        "fps": 24,
        "num_frames": num_frames,
        "resolution": [resolution, resolution],
        "seed": 123,
        "motion_version": "0.1.0",
        "scene_version": "grey-v0",
    }
    (clip_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    motion = np.zeros((num_frames, 18), dtype=np.float32)
    motion[:, 0] = np.linspace(-0.4, 0.4, num_frames, dtype=np.float32)
    motion[:, 9] = np.linspace(0.0, 0.8, num_frames, dtype=np.float32)
    velocity = velocity_from_motion(motion)
    np.savez(
        clip_dir / "params.npz",
        motion=motion,
        velocity=velocity,
        frame=np.arange(num_frames, dtype=np.int32),
        time=np.arange(num_frames, dtype=np.float32) / 24.0,
    )
    for index in range(num_frames):
        image = np.zeros((resolution, resolution, 3), dtype=np.uint8)
        image[..., 0] = 40 + index * 20
        image[..., 1] = 80
        image[..., 2] = np.arange(resolution, dtype=np.uint8)[None, :]
        Image.fromarray(image, mode="RGB").save(clip_dir / "frames" / f"{index:06d}.png")
        if with_mask:
            mask = np.zeros((resolution, resolution), dtype=np.uint8)
            mask[resolution // 4 : resolution // 2, resolution // 4 : resolution // 2] = 255
            Image.fromarray(mask, mode="L").save(clip_dir / "masks" / f"{index:06d}.png")
    return clip_dir


def test_clip_dataset_contract(tmp_path):
    root = tmp_path / "pool"
    _write_clip(root, "train", "clip_000000", num_frames=4)
    _write_clip(root, "train", "clip_000001", num_frames=3)
    _write_clip(root, "val", "clip_000000", num_frames=2)

    ds = ClipDataset(root, split="train", resolution=16, load_mask=True)
    assert len(ds) == 7
    assert ds.summary()["clips"] == 2
    assert ds.has_masks
    sample = ds[0]
    assert sample["image"].shape == (3, 16, 16)
    assert sample["image"].dtype == torch.float32
    assert sample["mask"].shape == (1, 16, 16)
    assert sample["motion"].shape == (18,)
    assert sample["velocity"].shape == (18,)
    assert isinstance(sample["clip_id"], str)
    assert sample["frame"] == 0
    assert sample["index"] == 0
    assert sample["has_mask"] is True
    assert float(sample["image"].min()) >= 0.0
    assert float(sample["image"].max()) <= 1.0
    # frame order is sorted
    frames = [ds[i]["frame"] for i in range(len(ds))]
    assert frames == [0, 1, 2, 3, 0, 1, 2]

    # split filter
    val = ClipDataset(root, split="val", resolution=16)
    assert len(val) == 2
    assert val.clip_ids == ["val/clip_000000"]

    # deterministic repeated reads
    a = ds[3]
    b = ds[3]
    assert torch.equal(a["image"], b["image"])
    assert torch.equal(a["motion"], b["motion"])


def test_clip_dataset_missing_mask_and_load_mask_false(tmp_path):
    root = tmp_path / "pool"
    _write_clip(root, "train", "clip_000000", num_frames=2, with_mask=False)
    ds = ClipDataset(root, split="train", resolution=16)
    assert not ds.has_masks
    sample = ds[0]
    assert sample["has_mask"] is False
    assert torch.all(sample["mask"] == 1.0)

    ds2 = ClipDataset(root, split="train", resolution=16, load_mask=False)
    assert not ds2.has_masks


def test_frame_dataset_selects_fixed_frames(tmp_path):
    root = tmp_path / "pool"
    _write_clip(root, "train", "clip_000000", num_frames=10)
    base = ClipDataset(root, split="train", resolution=16)
    ds = FrameDataset(base=base, num_frames=4)
    assert len(ds) == 4
    assert ds.indices == [0, 3, 6, 9]
    explicit = FrameDataset(base=base, frames=[1, 5, 9])
    assert [explicit[i]["frame"] for i in range(3)] == [1, 5, 9]
    mapped = FrameDataset(base=base, frames=[("train/clip_000000", 2), ("train/clip_000000", 7)])
    assert [mapped[i]["frame"] for i in range(2)] == [2, 7]


def test_synthetic_dataset_is_deterministic():
    a = SyntheticDataset(split="overfit", resolution=32, num_clips=1, num_frames=20, seed=7)
    b = SyntheticDataset(split="overfit", resolution=32, num_clips=1, num_frames=20, seed=7)
    assert len(a) == 20
    for index in (0, 5, 19):
        sa, sb = a[index], b[index]
        assert torch.equal(sa["image"], sb["image"])
        assert torch.equal(sa["mask"], sb["mask"])
        assert torch.equal(sa["motion"], sb["motion"])
        assert torch.equal(sa["velocity"], sb["velocity"])
        assert sa["image"].shape == (3, 32, 32)
        assert sa["mask"].shape == (1, 32, 32)
        assert sa["has_mask"] is True
        assert float(sa["image"].min()) >= 0.0
        assert float(sa["image"].max()) <= 1.0
    # frames are not identical
    assert not torch.equal(a[0]["image"], a[19]["image"])

    c = SyntheticDataset(split="overfit", resolution=32, num_clips=1, num_frames=20, seed=8)
    assert not torch.equal(a[0]["image"], c[0]["image"])


def test_dataloader_seeded_shuffle_is_reproducible(tmp_path):
    root = tmp_path / "pool"
    _write_clip(root, "train", "clip_000000", num_frames=5)
    _write_clip(root, "train", "clip_000001", num_frames=5)
    ds = ClipDataset(root, split="train", resolution=16)

    def order(seed: int) -> list[int]:
        loader = build_dataloader(ds, batch_size=3, shuffle=True, num_workers=0, seed=seed)
        out: list[int] = []
        for batch in loader:
            out.extend(int(v) for v in batch["index"])
        return out

    assert order(123) == order(123)
    assert order(123) != order(124)


def test_discover_clips_sorted(tmp_path):
    root = tmp_path / "pool"
    _write_clip(root, "train", "clip_000002", num_frames=1)
    _write_clip(root, "train", "clip_000000", num_frames=1)
    entries = discover_clips(root, split="train")
    assert [e.clip_id for e in entries] == ["train/clip_000000", "train/clip_000002"]
