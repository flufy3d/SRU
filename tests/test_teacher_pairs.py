"""Tests for the H3 teacher-pair clip builder (``nru.data.teacher_pairs``)."""

from __future__ import annotations

import json
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pytest

from nru.data import ClipDataset
from nru.data.teacher_pairs import (
    TeacherPairError,
    build_teacher_clip,
    load_driver_params,
    params_from_plan,
)
from nru.motion import velocity_from_motion
from nru.sampling import ClipPlan, generate_motion


def _write_video(path: Path, num_frames: int, size: int = 32, fps: int = 24) -> Path:
    frames = []
    for index in range(num_frames):
        frame = np.zeros((size, size, 3), dtype=np.uint8)
        frame[..., 0] = (index * 7) % 256
        frame[..., 1] = np.arange(size, dtype=np.uint8)[None, :]
        frame[..., 2] = np.arange(size, dtype=np.uint8)[:, None]
        frames.append(frame)
    iio.imwrite(str(path), frames, plugin="FFMPEG", fps=fps, codec="libx264")
    return path


def _write_params(path: Path, num_frames: int, offset: float = 0.0) -> dict[str, np.ndarray]:
    motion = np.zeros((num_frames, 18), dtype=np.float32)
    motion[:, 0] = np.linspace(-0.4, 0.4, num_frames, dtype=np.float32)
    motion[:, 9] = np.linspace(0.0, 0.8, num_frames, dtype=np.float32) + offset
    motion[:, 15] = np.linspace(0.0, 0.3, num_frames, dtype=np.float32)
    velocity = velocity_from_motion(motion)
    frame = np.arange(num_frames, dtype=np.int32)
    time = np.arange(num_frames, dtype=np.float32) / 24.0
    np.savez(path, motion=motion, velocity=velocity, frame=frame, time=time)
    return {"motion": motion, "velocity": velocity, "frame": frame, "time": time}


@pytest.fixture()
def pair(tmp_path: Path) -> dict[str, Path]:
    driver_frames, teacher_frames = 30, 40
    driver_video = _write_video(tmp_path / "driver.mp4", driver_frames)
    teacher_video = _write_video(tmp_path / "teacher.mp4", teacher_frames)
    params = tmp_path / "params.npz"
    _write_params(params, driver_frames)
    return {
        "driver_video": driver_video,
        "teacher_video": teacher_video,
        "params": params,
        "root": tmp_path / "clips",
        "clip_dir": tmp_path / "clips" / "clip_000000",
    }


def _build(pair: dict[str, Path], **kwargs) -> dict:
    options = {
        "driver_params": pair["params"],
        "driver_video": pair["driver_video"],
        "frames": "first24",
        "resize": 16,
        "fps": 24,
    }
    options.update(kwargs)
    return build_teacher_clip(pair["teacher_video"], pair["clip_dir"], **options)


def test_first24_builds_clip_dataset_compatible_clip(pair):
    summary = _build(pair)

    assert summary["num_frames"] == 24
    assert summary["range"] == [0, 24]
    assert summary["resolution"] == [16, 16]
    assert summary["teacher_frames_total"] == 40
    assert summary["driver_frames_total"] == 30

    clip_dir = pair["clip_dir"]
    frame_files = sorted((clip_dir / "frames").glob("*.png"))
    assert [p.name for p in frame_files] == [f"{i:06d}.png" for i in range(24)]

    source = load_driver_params(pair["params"])
    with np.load(clip_dir / "params.npz") as data:
        assert data["motion"].shape == (24, 18)
        assert data["velocity"].shape == (24, 18)
        assert np.array_equal(data["frame"], np.arange(24, dtype=np.int32))
        assert np.allclose(data["time"], np.arange(24) / 24.0)
        assert np.array_equal(data["motion"], source["motion"][:24])
        assert np.array_equal(data["velocity"], source["velocity"][:24])

    meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["clip_id"] == "train/clip_000000"
    assert meta["split"] == "train"
    assert meta["source"] == "teacher"
    assert meta["teacher"].endswith("teacher.mp4")
    assert meta["fps"] == 24.0
    assert meta["num_frames"] == 24
    assert meta["resolution"] == [16, 16]
    assert meta["driver"]["motion_start"] == 0
    assert meta["driver"]["motion_end"] == 24
    assert meta["driver"]["motion_total"] == 30
    assert meta["driver"]["params_regenerated"] is False

    dataset = ClipDataset(pair["root"], split="train", resolution=16, load_mask=True)
    assert len(dataset) == 24
    assert dataset.clip_ids == ["train/clip_000000"]
    sample = dataset[7]
    assert sample["image"].shape == (3, 16, 16)
    assert sample["has_mask"] is False
    assert sample["frame"] == 7
    assert np.allclose(sample["motion"].numpy(), source["motion"][7])


def test_all_with_equal_lengths(pair):
    _write_params(pair["params"], 24)
    _write_video(pair["teacher_video"], 24)
    summary = _build(pair, frames="all")
    assert summary["num_frames"] == 24
    assert summary["range"] == [0, 24]


def test_all_rejects_length_mismatch(pair):
    with pytest.raises(TeacherPairError, match=r"driver has 30 frames, teacher has 40"):
        _build(pair, frames="all")
    assert not pair["clip_dir"].exists()


def test_first24_rejects_short_teacher_video(pair):
    _write_video(pair["teacher_video"], 20)
    with pytest.raises(TeacherPairError, match="teacher video length 20"):
        _build(pair)


def test_first24_rejects_short_driver_params(pair):
    _write_params(pair["params"], 20)
    with pytest.raises(TeacherPairError, match="driver params length 20"):
        _build(pair)


def test_explicit_start_end_with_all(pair):
    _write_params(pair["params"], 50)
    with np.load(pair["params"]) as data:
        source_motion = data["motion"].copy()
    _write_video(pair["teacher_video"], 50)

    summary = _build(pair, frames="all", start=4, end=28)
    assert summary["range"] == [4, 28]
    assert summary["num_frames"] == 24
    with np.load(pair["clip_dir"] / "params.npz") as data:
        assert np.array_equal(data["motion"], source_motion[4:28])
        assert np.array_equal(data["frame"], np.arange(24, dtype=np.int32))
    meta = json.loads((pair["clip_dir"] / "meta.json").read_text(encoding="utf-8"))
    assert meta["driver"]["motion_start"] == 4
    assert meta["driver"]["motion_end"] == 28


def test_driver_params_regenerated_from_plan(tmp_path: Path):
    plan = ClipPlan(
        clip_id="train/clip_000000",
        seed=123,
        split="train",
        active_dims=[0, 9, 15],
        amplitudes=[0.8, 0.6, 0.4],
        num_frames=40,
        fps=24,
    )
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(plan.to_json(), encoding="utf-8")
    teacher_video = _write_video(tmp_path / "teacher.mp4", 40)
    clip_dir = tmp_path / "clips" / "clip_000000"

    summary = build_teacher_clip(
        teacher_video,
        clip_dir,
        driver_plan=plan_path,
        frames="first24",
        resize=16,
    )
    assert summary["num_frames"] == 24
    expected = generate_motion(plan)[:24]
    with np.load(clip_dir / "params.npz") as data:
        assert np.array_equal(data["motion"], expected)
    meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["driver"]["params_regenerated"] is True
    assert meta["driver"]["plan"].endswith("plan.json")


def test_missing_driver_signal_is_an_error(pair):
    with pytest.raises(TeacherPairError, match="driver signal is required"):
        _build(pair, driver_params=None, driver_video=None)


def test_missing_teacher_file_is_an_error(tmp_path: Path):
    params = tmp_path / "params.npz"
    _write_params(params, 24)
    with pytest.raises(FileNotFoundError, match="teacher video"):
        build_teacher_clip(tmp_path / "missing.mp4", tmp_path / "clip", driver_params=params)


def test_overwrite_guard(pair):
    _build(pair)
    with pytest.raises(TeacherPairError, match="already contains"):
        _build(pair)
    summary = _build(pair, overwrite=True)
    assert summary["num_frames"] == 24
    assert len(list((pair["clip_dir"] / "frames").glob("*.png"))) == 24


def test_params_from_plan_matches_plan_fps(tmp_path: Path):
    plan = ClipPlan(
        clip_id="train/clip_000000",
        seed=7,
        split="train",
        active_dims=[1],
        amplitudes=[0.5],
        num_frames=12,
        fps=24,
    )
    path = tmp_path / "plan.json"
    path.write_text(plan.to_json(), encoding="utf-8")
    data = params_from_plan(path)
    assert data["motion"].shape == (12, 18)
    assert np.array_equal(data["motion"], generate_motion(plan))
    with pytest.raises(TeacherPairError, match="fps"):
        params_from_plan(path, fps=30)
