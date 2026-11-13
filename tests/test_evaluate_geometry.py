import numpy as np

from nru.evaluate_geometry import (
    cross_talk_matrix,
    depth_edge_mae,
    flicker_ratio,
    landmark_rmse,
    layer_inversion_rate,
    neutral_consistency,
    part_iou,
    silhouette_iou,
    summary_from_arrays,
)


def test_silhouette_iou_perfect_and_partial():
    mask = np.array([[0, 1], [1, 1]], dtype=np.float32)
    assert silhouette_iou(mask, mask) == 1.0
    pred = np.array([[0, 1], [0, 1]], dtype=np.float32)
    # intersection 2, union 3
    assert abs(silhouette_iou(pred, mask) - 2.0 / 3.0) < 1e-6


def test_silhouette_iou_valid_mask():
    mask = np.ones((2, 2), dtype=np.float32)
    pred = np.zeros((2, 2), dtype=np.float32)
    valid = np.array([[1, 0], [0, 0]], dtype=np.float32)
    # only the top-left pixel is evaluated; pred=0, target=1 -> union 1
    assert silhouette_iou(pred, mask, valid=valid) == 0.0


def test_landmark_rmse_known_distance():
    pred = np.array([[0.0, 0.0], [1.0, 1.0]])
    target = np.array([[3.0, 4.0], [1.0, 1.0]])
    # errors 5 and 0 -> rmse sqrt(25/2)
    expected = np.sqrt(25.0 / 2.0)
    assert abs(landmark_rmse(pred, target) - expected) < 1e-6
    assert abs(landmark_rmse(pred, target, scale=2.0) - expected * 2.0) < 1e-6


def test_landmark_rmse_valid_mask():
    pred = np.array([[0.0, 0.0], [10.0, 10.0]])
    target = np.zeros((2, 2))
    assert landmark_rmse(pred, target, valid=[True, False]) == 0.0


def test_part_iou_mean_and_per_part():
    pred = np.array([0, 1, 1, 2])
    target = np.array([0, 1, 2, 2])
    mean, per = part_iou(pred, target)
    assert abs(mean - 0.5) < 1e-6
    assert abs(per[1] - 0.5) < 1e-6
    assert abs(per[2] - 0.5) < 1e-6


def test_depth_edge_mae():
    target = np.array([[1.0, 1.0, 3.0, 3.0]], dtype=np.float32)
    pred = np.array([[1.0, 1.0, 3.1, 3.1]], dtype=np.float32)
    all_mae, edge_mae = depth_edge_mae(pred, target, edge_threshold=0.5, band=0)
    assert abs(all_mae - 0.05) < 1e-6
    assert abs(edge_mae - 0.1) < 1e-6


def test_layer_inversion_rate():
    depth = np.array([[[1.0]], [[2.0]], [[3.0]]])
    alpha = np.ones_like(depth)
    assert layer_inversion_rate(depth, alpha) == 0.0
    depth_bad = np.array([[[1.0]], [[3.0]], [[2.0]]])
    assert abs(layer_inversion_rate(depth_bad, alpha) - 1.0 / 3.0) < 1e-6


def test_neutral_consistency():
    controls = np.array([[0.0, 0.0], [0.0, 0.02], [1.0, 0.0]])
    out = neutral_consistency(controls, neutral_mask=[True, True, False])
    assert out["count"] == 2.0
    assert out["std_d0"] == 0.0
    assert abs(out["std_d1"] - 0.01) < 1e-9


def test_flicker_ratio():
    pred = np.array([[[0.0]], [[1.0]], [[2.0]]])
    target = np.array([[[0.0]], [[2.0]], [[4.0]]])
    out = flicker_ratio(pred, target)
    assert abs(out["pred_mad"] - 1.0) < 1e-9
    assert abs(out["target_mad"] - 2.0) < 1e-9
    assert abs(out["ratio"] - 0.5) < 1e-9


def test_cross_talk_matrix():
    responses = np.array([[1.0, 0.1], [0.2, 1.0]])
    out = cross_talk_matrix(responses, dim_names=["yaw", "blink"], metric_names=["yaw", "blink"])
    assert out["max"] == 0.2
    assert out["per_dim"]["yaw"] == 0.1
    assert out["per_dim"]["blink"] == 0.2
    assert out["diagonal"] == [1.0, 1.0]


def test_summary_wrapper():
    mask = np.ones((2, 2), dtype=np.float32)
    out = summary_from_arrays(pred_alpha=mask, target_mask=mask)
    assert out["silhouette_iou"] == 1.0
