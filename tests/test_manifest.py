from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nru.data.manifest import (
    build_manifest,
    load_manifest,
    save_manifest,
    sha256_file,
    verify_manifest,
)
from nru.motion import NUM_DIMS, velocity_from_motion


def make_clip(
    root: Path,
    rel: str,
    *,
    clip_id: str | None = None,
    num_frames: int = 3,
    resolution: tuple[int, int] = (4, 4),
    split: str | None = None,
    source: str = "procedural",
    fps: int = 24,
) -> Path:
    clip_dir = root / rel
    (clip_dir / "frames").mkdir(parents=True, exist_ok=True)
    (clip_dir / "masks").mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, 0.6, num_frames, dtype=np.float32)
    motion = np.zeros((num_frames, NUM_DIMS), dtype=np.float32)
    motion[:, 0] = t
    velocity = velocity_from_motion(motion, fps)
    np.savez(
        clip_dir / "params.npz",
        motion=motion,
        velocity=velocity,
        frame=np.arange(num_frames, dtype=np.int32),
        time=np.arange(num_frames, dtype=np.float32) / float(fps),
    )
    for i in range(num_frames):
        frame = np.full((resolution[1], resolution[0], 3), (i * 17) % 256, dtype=np.uint8)
        frame[0, 0] = (i, (i + 1) % 256, (i + 2) % 256)
        Image.fromarray(frame, mode="RGB").save(clip_dir / "frames" / f"{i:06d}.png")
        mask = np.where(np.arange(resolution[1])[:, None] >= i, 255, 0).astype(np.uint8)
        mask = np.repeat(mask, resolution[0], axis=1)
        Image.fromarray(mask, mode="L").save(clip_dir / "masks" / f"{i:06d}.png")

    meta = {
        "clip_id": clip_id or rel,
        "split": split or rel.split("/")[0],
        "source": source,
        "fps": fps,
        "num_frames": num_frames,
        "resolution": list(resolution),
        "seed": 1,
        "motion_version": "0.1.0",
        "scene_version": "grey-v0",
        "blender_version": "4.5.16",
        "params_sha256": sha256_file(clip_dir / "params.npz"),
    }
    (clip_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return clip_dir


@pytest.fixture()
def pool(tmp_path: Path) -> Path:
    root = tmp_path / "pool"
    make_clip(root, "train/clip_a", clip_id="train/clip_a", num_frames=3)
    make_clip(root, "combo_test/clip_b", clip_id="combo_test/clip_b", num_frames=3, source="combo")
    return root


def test_build_save_load_verify(pool: Path, tmp_path: Path) -> None:
    manifest = build_manifest(pool, "pool_test")
    assert manifest["name"] == "pool_test"
    assert manifest["version"] == "0.1.0"
    assert manifest["total_clips"] == 2
    assert manifest["total_frames"] == 6
    assert manifest["fps"] == 24
    assert manifest["num_frames"] == 3
    assert manifest["resolution"] == [4, 4]
    assert [c["clip_id"] for c in manifest["clips"]] == ["combo_test/clip_b", "train/clip_a"]
    for clip in manifest["clips"]:
        assert len(clip["sha256"]) == 64
        assert len(clip["meta_sha256"]) == 64
        assert len(clip["params_sha256"]) == 64
        assert len(clip["frames_sha256"]) == 64
        assert len(clip["mask_sha256"]) == 64
        assert clip["frames"] == clip["num_frames"]
        assert clip["masks"] == clip["num_frames"]
    assert verify_manifest(manifest, pool) == []

    out = tmp_path / "manifests" / "pool_test.json"
    save_manifest(manifest, out)
    loaded = load_manifest(out)
    assert loaded == manifest
    assert verify_manifest(loaded, pool) == []


def test_frame_byte_tamper_detected(pool: Path) -> None:
    manifest = build_manifest(pool, "pool_test")
    target = pool / "train" / "clip_a" / "frames" / "000001.png"
    data = bytearray(target.read_bytes())
    data[-1] ^= 0xFF
    target.write_bytes(data)
    errors = verify_manifest(manifest, pool)
    assert errors
    assert any("frames SHA256 mismatch" in error for error in errors)


def test_params_byte_tamper_detected(pool: Path) -> None:
    manifest = build_manifest(pool, "pool_test")
    target = pool / "train" / "clip_a" / "params.npz"
    with target.open("ab") as fh:
        fh.write(b"\x00")
    errors = verify_manifest(manifest, pool)
    assert any("params.npz SHA256 mismatch" in error for error in errors)


def test_meta_byte_tamper_detected(pool: Path) -> None:
    manifest = build_manifest(pool, "pool_test")
    target = pool / "train" / "clip_a" / "meta.json"
    with target.open("ab") as fh:
        fh.write(b" ")
    errors = verify_manifest(manifest, pool)
    assert any("meta.json SHA256 mismatch" in error for error in errors)


def test_missing_and_extra_frames_detected(pool: Path) -> None:
    manifest = build_manifest(pool, "pool_test")
    (pool / "train" / "clip_a" / "frames" / "000001.png").unlink()
    errors = verify_manifest(manifest, pool)
    assert any("frame files mismatch" in error for error in errors)

    (pool / "train" / "clip_a" / "frames" / "000001.png").write_bytes(
        (pool / "train" / "clip_a" / "frames" / "000000.png").read_bytes()
    )
    (pool / "train" / "clip_a" / "frames" / "000003.png").write_bytes(
        (pool / "train" / "clip_a" / "frames" / "000000.png").read_bytes()
    )
    errors = verify_manifest(manifest, pool)
    assert any("frame files mismatch" in error for error in errors)


def test_totals_mismatch_detected(pool: Path) -> None:
    manifest = build_manifest(pool, "pool_test")
    manifest["total_frames"] += 1
    errors = verify_manifest(manifest, pool)
    assert any("total_frames mismatch" in error for error in errors)

    manifest = build_manifest(pool, "pool_test")
    manifest["total_clips"] = 99
    errors = verify_manifest(manifest, pool)
    assert any("total_clips mismatch" in error for error in errors)


def test_audit_cli_exit_codes(tmp_path: Path) -> None:
    root = tmp_path / "pool"
    make_clip(root, "train/clip_a", clip_id="train/clip_a", num_frames=3)
    script = REPO_ROOT / "scripts" / "audit_dataset.py"
    report = tmp_path / "audit.md"
    cmd = [sys.executable, str(script), "--root", str(root), "--report", str(report)]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "0 errors" in proc.stdout
    assert report.is_file()

    params = root / "train" / "clip_a" / "params.npz"
    with np.load(params, allow_pickle=False) as npz:
        arrays = {key: npz[key] for key in npz.files}
    arrays["frame"] = arrays["frame"].copy()
    arrays["frame"][0] = 1
    np.savez(params, **arrays)
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    assert proc.returncode == 1
    assert "frame_array" in proc.stdout


def test_streaming_hash_matches_hashlib(tmp_path: Path) -> None:
    path = tmp_path / "large.bin"
    payload = bytes(range(256)) * 12000  # ~3 MB
    path.write_bytes(payload)
    assert sha256_file(path, chunk_size=7777) == hashlib.sha256(payload).hexdigest()


def test_freeze_cli_and_one_byte_tamper(tmp_path: Path) -> None:
    combo_root = tmp_path / "combo"
    make_clip(combo_root, "clip_000000", clip_id="combo_test/clip_000000", num_frames=3, source="combo")
    make_clip(combo_root, "clip_000001", clip_id="combo_test/clip_000001", num_frames=3, source="combo")
    out_dir = tmp_path / "manifests"
    script = REPO_ROOT / "scripts" / "freeze_testset.py"

    freeze_cmd = [
        sys.executable,
        str(script),
        "--combo-root",
        str(combo_root),
        "--out-dir",
        str(out_dir),
        "--skip-mocap",
        "--expected-combo",
        "2",
        "--frozen-by",
        "pytest",
    ]
    proc = subprocess.run(freeze_cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    manifest_path = out_dir / "combo_test_v0.json"
    manifest = load_manifest(manifest_path)
    assert manifest["frozen_by"] == "pytest"
    assert manifest["frozen_at"]
    assert manifest["total_clips"] == 2
    assert manifest["total_frames"] == 6
    assert all(len(clip["sha256"]) == 64 for clip in manifest["clips"])

    verify_cmd = [
        sys.executable,
        str(script),
        "--verify",
        "--out-dir",
        str(out_dir),
        "--skip-mocap",
    ]
    assert subprocess.run(verify_cmd, cwd=REPO_ROOT, capture_output=True, text=True).returncode == 0

    target = combo_root / "clip_000000" / "frames" / "000001.png"
    data = bytearray(target.read_bytes())
    data[len(data) // 2] ^= 0x01
    target.write_bytes(data)
    proc = subprocess.run(verify_cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    assert proc.returncode != 0
    assert "SHA256 mismatch" in proc.stdout
