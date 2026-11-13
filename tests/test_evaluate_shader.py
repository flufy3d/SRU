import numpy as np

from nru.evaluate_shader import (
    face_psnr,
    image_metrics,
    side_face_bucket,
    summarize_sequence,
)


def _frames(value=0.5, t=3, h=16, w=16):
    return np.full((t, 3, h, w), value, dtype=np.float32)


def test_image_metrics_perfect():
    frames = _frames()
    mask = np.ones((3, 1, 16, 16), dtype=np.float32)
    out = image_metrics(frames, frames, mask=mask, pred_alpha=mask)
    assert out["frames"] == 3
    assert out["psnr"] > 60
    assert abs(out["ssim"] - 1.0) < 1e-6
    assert abs(out["mask_iou"] - 1.0) < 1e-6
    assert out["char_psnr"] > 60


def test_image_metrics_mismatch():
    p = _frames(0.0)
    t = _frames(1.0)
    out = image_metrics(p, t)
    assert out["psnr"] < 10
    assert out["ssim"] < 1.0


def test_face_psnr_perfect():
    p = _frames()
    regions = np.tile(np.array([[0.25, 0.25, 0.75, 0.75, 0.0]] * 5), (3, 1, 1))
    out = face_psnr(p, p, regions)
    assert out["face_frames"] == 3
    assert out["face_psnr"] > 60
    assert abs(out["face_ssim"] - 1.0) < 1e-6


def test_side_face_bucket():
    c = np.array([[0.0, 0, 0], [0.6, 0, 0], [-0.7, 0, 0], [0.49, 0, 0]])
    mask = side_face_bucket(c, threshold=0.5)
    assert mask.tolist() == [False, True, True, False]


def test_summarize_sequence_buckets_and_parts():
    p = _frames()
    t = _frames()
    mask = np.ones((3, 1, 16, 16), dtype=np.float32)
    control = np.array([[0.0, 0, 0], [0.8, 0, 0], [0.9, 0, 0]])
    part = np.ones((3, 16, 16), dtype=np.uint8)
    out = summarize_sequence(
        p,
        t,
        mask=mask,
        pred_alpha=mask,
        control7=control,
        part_pred=part,
        part_target=part,
    )
    assert out["side_frames"] == 2
    assert out["front_frames"] == 1
    assert out["all"]["psnr"] > 60
    assert out["side"]["frames"] == 2
    assert out["front"]["frames"] == 1
    assert out["part_iou_mean"] == 1.0
    assert "flicker" in out
