"""H3 7D proxy labels + per-clip camera fit for the Base Family.

The heavy lifting (MediaPipe Face Landmarker) is optional: the module imports
it lazily so the main training environment can load saved labels without the
dependency.  Camera fitting, projection and pose refinement are pure numpy.

Pipeline per clip
-----------------
1. MediaPipe Face Landmarker (478 landmarks, 52 ARKit blendshape scores, 4x4
   face transform) on every frame.
2. Neutral calibration from the first 3 detected frames: head pose and
   blendshape scores are zeroed at neutral.
3. Weak-perspective camera fit at the neutral frame from stable face
   landmarks (forehead/chin/nose/eye corners/face sides) against the
   ``head_anime`` rest geometry.
4. Per-frame head pose refinement (yaw/pitch/roll + 3D offset) with a
   Gauss-Newton fit to the same 2D landmarks.
5. 7D control vector with a light temporal smoothing; labels never mix
   sources per dimension.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .anime_head import (EYE_CENTER_X, EYE_CENTER_Z, EYE_OPEN_A, MOUTH_Z,
                         build_anime_head, _face_y_at)
from .export import CONTROL7_NAMES, sha256_file

H3_VERSION = "h3-proxy-v1"
DEFAULT_MODEL = "runs/labels_baseline/model/face_landmarker.task"

# Stable landmarks used for pose/camera (MediaPipe face-mesh indices).
# Character faces -Y; +X is the character's left (viewer right).
LANDMARK_MAP = {
    "forehead": 10,
    "chin": 152,
    "nose_tip": 1,
    "eye_r_outer": 33,   # character's right (-X), viewer left
    "eye_r_inner": 133,
    "eye_l_inner": 362,
    "eye_l_outer": 263,  # character's left (+X), viewer right
    "mouth_r": 61,       # character's right corner
    "mouth_l": 291,
    "face_r": 234,       # viewer left contour
    "face_l": 454,
}
POSE_LANDMARKS = ("forehead", "chin", "nose_tip", "eye_r_outer", "eye_r_inner",
                  "eye_l_inner", "eye_l_outer", "face_r", "face_l")
# Vita's chin is much shorter than Mingyue's; including it biases the weak
# perspective fit.  The Vita set uses mouth corners instead.
POSE_LANDMARKS_VITA = ("forehead", "nose_tip", "eye_r_outer", "eye_r_inner",
                       "eye_l_inner", "eye_l_outer", "face_r", "face_l",
                       "mouth_r", "mouth_l")

HEAD_PIVOT = np.array([0.0, -0.040, 1.450], dtype=np.float64)
HEAD_YAW_SCALE = 30.0
HEAD_PITCH_SCALE = 20.0
HEAD_ROLL_SCALE = 20.0


# ---------------------------------------------------------------------------
# Head model points
# ---------------------------------------------------------------------------
def _head_points() -> dict[str, np.ndarray]:
    """Fixed canonical 3D landmark proxies for camera/pose fitting.

    These are deliberately decoupled from the current ``head_anime`` sculpt so
    the H3 camera labels stay stable when the base mesh is iterated.  Only x,z
    are used by the weak-perspective camera fit; y is a nominal face depth.
    """
    ex, ez, a = 0.047, 1.530, 0.0225
    return {
        "forehead": np.array([0.0, -0.124, 1.600]),
        "chin": np.array([0.0, -0.122, 1.446]),
        "nose_tip": np.array([0.0, -0.130, 1.506]),
        "eye_l_outer": np.array([ex + a, -0.118, ez]),
        "eye_l_inner": np.array([ex - a, -0.118, ez]),
        "eye_r_inner": np.array([-ex + a, -0.118, ez]),
        "eye_r_outer": np.array([-ex - a, -0.118, ez]),
        "mouth_l": np.array([0.017, -0.126, 1.467]),
        "mouth_r": np.array([-0.017, -0.126, 1.467]),
        "face_l": np.array([0.093, -0.075, 1.530]),
        "face_r": np.array([-0.093, -0.075, 1.530]),
    }


def _vita_points() -> dict[str, np.ndarray]:
    """Canonical Vita head landmark proxies (head_anime_vita proportions)."""
    return {
        "forehead": np.array([0.0, -0.104, 1.600]),
        "chin": np.array([0.0, -0.090, 1.442]),
        "nose_tip": np.array([0.0, -0.113, 1.480]),
        "eye_l_outer": np.array([0.065, -0.085, 1.528]),
        "eye_l_inner": np.array([0.018, -0.085, 1.528]),
        "eye_r_inner": np.array([-0.018, -0.085, 1.528]),
        "eye_r_outer": np.array([-0.065, -0.085, 1.528]),
        "mouth_l": np.array([0.026, -0.099, 1.477]),
        "mouth_r": np.array([-0.026, -0.099, 1.477]),
        "face_l": np.array([0.094, -0.060, 1.528]),
        "face_r": np.array([-0.094, -0.060, 1.528]),
    }


def head_points(head_id: str = "head_anime") -> dict[str, np.ndarray]:
    return _vita_points() if head_id == "head_anime_vita" else _head_points()


# ---------------------------------------------------------------------------
# Projection / camera
# ---------------------------------------------------------------------------
def camera_from_fit(scale_px_per_m: float, cx: float, cy: float,
                    resolution: int = 512, distance: float = 2.2,
                    center_z: float = 1.55,
                    scale_y_px_per_m: float | None = None) -> dict:
    """Build a pinhole camera dict from a weak-perspective neutral fit.

    World +X right, +Y behind, +Z up.  The camera sits in front (-Y), so
    R_wc maps world X->camera X, world Z->camera Y, world Y->camera Z.
    """
    r = np.array([[1.0, 0.0, 0.0],
                  [0.0, 0.0, 1.0],
                  [0.0, 1.0, 0.0]], dtype=np.float64)
    c = np.array([0.0, -distance, center_z], dtype=np.float64)
    t = -r @ c
    fx = scale_px_per_m * distance
    fy = (scale_y_px_per_m if scale_y_px_per_m is not None else scale_px_per_m) * distance
    lens = 50.0
    sensor = lens * resolution / fx if fx > 0 else 36.0
    return {
        "version": "camera-v1",
        "model": "weak_perspective_neutral_fit",
        "R_wc": r.tolist(),
        "t_wc": t.tolist(),
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
        "near": 0.1,
        "far": 10.0,
        "resolution": [int(resolution), int(resolution)],
        "lens_mm": lens,
        "sensor_width_mm": float(sensor),
        "shift_x": float(cx / resolution - 0.5),
        "shift_y": float(0.5 - cy / resolution),
        "distance_m": float(distance),
        "center_z_m": float(center_z),
        "scale_px_per_m": float(scale_px_per_m),
    }


def project_points(points_world: np.ndarray, camera: dict) -> np.ndarray:
    r = np.asarray(camera["R_wc"], dtype=np.float64)
    t = np.asarray(camera["t_wc"], dtype=np.float64)
    p = np.asarray(points_world, dtype=np.float64)
    pc = p @ r.T + t
    z = pc[:, 2]
    u = camera["fx"] * pc[:, 0] / z + camera["cx"]
    v = camera["cy"] - camera["fy"] * pc[:, 1] / z
    return np.stack([u, v], axis=1)


def _similarity_fit(points3: np.ndarray, points2: np.ndarray,
                    center_z: float = 1.55) -> tuple[float, float, float, float, float]:
    """Fit u = cx + sx*x, v = cy - sz*(z-center_z) in normalized coords.

    Separate horizontal/vertical scales absorb the shared base's proportions
    without pretending the base is Mingyue.
    """
    x = points3[:, 0]
    y = points3[:, 2] - center_z
    u = points2[:, 0]
    v = points2[:, 1]
    def _slope(a, b):
        den = np.sum((b - b.mean()) ** 2)
        return float(np.sum((a - a.mean()) * (b - b.mean())) / max(den, 1e-12))
    sx = _slope(u, x)
    sz = _slope(v, -y)
    cx = float(u.mean() - sx * x.mean())
    cy = float(v.mean() + sz * y.mean())
    pred_u = cx + sx * x
    pred_v = cy - sz * y
    rmse = float(np.sqrt(np.mean(np.concatenate([pred_u - u, pred_v - v]) ** 2)))
    return sx, sz, cx, cy, rmse


def _similarity_fit_single(points3: np.ndarray, points2: np.ndarray,
                          center_z: float = 1.55) -> tuple[float, float, float, float]:
    """Single-scale weak-perspective fit used by the Blender camera path.

    Blender's square sensor has fx=fy; a single scale keeps control-map and
    rasterizer cameras identical.
    """
    x = points3[:, 0]
    y = points3[:, 2] - center_z
    u = points2[:, 0]
    v = points2[:, 1]
    num = np.sum((u - u.mean()) * (x - x.mean())) + np.sum((v - v.mean()) * (-(y - y.mean())))
    den = np.sum((x - x.mean()) ** 2) + np.sum((y - y.mean()) ** 2)
    s = float(num / max(den, 1e-12))
    cx = float(u.mean() - s * x.mean())
    cy = float(v.mean() + s * y.mean())
    rmse = float(np.sqrt(np.mean(np.concatenate([cx + s * x - u, cy - s * y - v]) ** 2)))
    return s, cx, cy, rmse


# ---------------------------------------------------------------------------
# MediaPipe extraction (optional dependency)
# ---------------------------------------------------------------------------
def _mediapipe_video(video: Path, model_path: Path, max_frames: int | None = None):
    import cv2  # type: ignore
    import mediapipe as mp  # type: ignore
    from mediapipe.tasks.python import vision  # type: ignore
    from mediapipe.tasks.python.core.base_options import BaseOptions  # type: ignore
    from nru.motion import ARKIT_52  # local import to keep module light

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if max_frames and len(frames) >= max_frames:
            break
    cap.release()

    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)
    image_options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=False,
    )
    image_landmarker = vision.FaceLandmarker.create_from_options(image_options)
    t = len(frames)
    landmarks = np.full((t, 478, 3), np.nan, dtype=np.float32)
    arkit = np.zeros((t, len(ARKIT_52)), dtype=np.float32)
    matrix = np.zeros((t, 4, 4), dtype=np.float32)
    detected = np.zeros(t, dtype=bool)
    flipped = np.zeros(t, dtype=bool)

    def store(i, result, is_flipped):
        lm = result.face_landmarks[0]
        xs = np.array([p.x for p in lm], dtype=np.float64)
        if is_flipped:
            xs = 1.0 - xs
        landmarks[i, :, 0] = xs
        landmarks[i, :, 1] = [p.y for p in lm]
        landmarks[i, :, 2] = [p.z for p in lm]
        if result.face_blendshapes:
            scores = {c.category_name: float(c.score)
                      for c in result.face_blendshapes[0]}
            if is_flipped:
                swapped = {}
                for name, value in scores.items():
                    if name.endswith("Left"):
                        swapped[name[:-4] + "Right"] = value
                    elif name.endswith("Right"):
                        swapped[name[:-5] + "Left"] = value
                    else:
                        swapped[name] = value
                scores = swapped
            for j, name in enumerate(ARKIT_52):
                arkit[i, j] = float(np.clip(scores.get(name, 0.0), 0.0, 1.0))
        if not is_flipped and result.facial_transformation_matrixes:
            matrix[i] = np.asarray(result.facial_transformation_matrixes[0])

    try:
        for i, rgb in enumerate(frames):
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=np.ascontiguousarray(rgb))
            result = landmarker.detect_for_video(image, int(round(i * 1000.0 / fps)))
            if result.face_landmarks:
                store(i, result, False)
                detected[i] = True
                continue
            # Profile fallback: MediaPipe is more sensitive on horizontally
            # mirrored images.  Unflip x and swap left/right blendshapes.
            mirror = mp.Image(image_format=mp.ImageFormat.SRGB,
                              data=np.ascontiguousarray(rgb[:, ::-1]))
            result = image_landmarker.detect(mirror)
            if result.face_landmarks:
                store(i, result, True)
                detected[i] = True
                flipped[i] = True
    finally:
        landmarker.close()
        image_landmarker.close()
    return {
        "landmarks": landmarks,
        "arkit": arkit,
        "matrix": matrix,
        "detected": detected,
        "flipped": flipped,
        "fps": fps,
        "num_frames": t,
        "arkit_names": np.asarray(ARKIT_52, dtype=str),
    }


def _rotation(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """World rotation for Motion State angles (degrees in, radians here).

    +yaw = character turns to its right, +pitch = look up, +roll = head top
    tilts to the character's right.  The world axes make all three raw
    rotations opposite, so negate before composing Rz @ Rx @ Ry.
    """
    yaw, pitch, roll = -yaw, -pitch, -roll
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float64)
    ry = np.array([[cr, 0, sr], [0, 1, 0], [-sr, 0, cr]], dtype=np.float64)
    return rz @ rx @ ry


def _project_pose(points: np.ndarray, params: np.ndarray, camera: dict) -> np.ndarray:
    yaw, pitch, roll, tx, ty, tz = params
    r = _rotation(yaw, pitch, roll)
    p = (points - HEAD_PIVOT) @ r.T + HEAD_PIVOT + np.array([tx, ty, tz])
    return project_points(p, camera)


def refine_pose(points3: np.ndarray, points2_px: np.ndarray, camera: dict,
                init_deg=(0.0, 0.0, 0.0), iterations: int = 12) -> tuple[np.ndarray, float]:
    """Gauss-Newton fit of yaw/pitch/roll + translation to 2D landmarks."""
    params = np.array([np.deg2rad(init_deg[0]), np.deg2rad(init_deg[1]),
                       np.deg2rad(init_deg[2]), 0.0, 0.0, 0.0], dtype=np.float64)
    target = np.asarray(points2_px, dtype=np.float64).reshape(-1)
    lam = 1e-3
    for _ in range(iterations):
        pred = _project_pose(points3, params, camera).reshape(-1)
        res = pred - target
        jac = np.zeros((len(res), 6), dtype=np.float64)
        eps = np.array([1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4])
        for k in range(6):
            p2 = params.copy()
            p2[k] += eps[k]
            jac[:, k] = (_project_pose(points3, p2, camera).reshape(-1) - pred) / eps[k]
        # Prior: stay near the MediaPipe angles.
        prior = np.zeros(6)
        prior[:3] = params[:3] - np.deg2rad(np.asarray(init_deg))
        a = jac.T @ jac + lam * np.eye(6)
        b = -(jac.T @ res + 1e-2 * prior)
        try:
            delta = np.linalg.solve(a, b)
        except np.linalg.LinAlgError:
            break
        params += delta
        if np.linalg.norm(delta[:3]) < 1e-5 and np.linalg.norm(delta[3:]) < 1e-6:
            break
    pred = _project_pose(points3, params, camera)
    rmse = float(np.sqrt(np.mean(np.sum((pred - np.asarray(points2_px)) ** 2, axis=1))))
    return params, rmse


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------
def _smooth(x: np.ndarray, kernel=(0.25, 0.5, 0.25)) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    k = np.asarray(kernel, dtype=np.float64)
    pad = len(k) // 2
    out = np.empty_like(x)
    if x.ndim == 1:
        xp = np.pad(x, pad, mode="edge")
        out[:] = np.convolve(xp, k, mode="valid")
    else:
        for j in range(x.shape[1]):
            xp = np.pad(x[:, j], pad, mode="edge")
            out[:, j] = np.convolve(xp, k, mode="valid")
    return out


def _fill_gaps(x: np.ndarray, detected: np.ndarray) -> np.ndarray:
    """Linear interpolation across undetected frames (edge hold)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    out = x.copy()
    good = np.flatnonzero(detected)
    if len(good) == 0:
        return out
    idx = np.arange(len(x))
    for j in range(x.shape[1]):
        out[:, j] = np.interp(idx, good, x[good, j])
    return out


def build_labels(raw: dict, camera: dict, model_points: dict[str, np.ndarray],
                 neutral_frames: int = 3, pose_landmarks=None) -> dict:
    """MediaPipe raw -> calibrated 7D control + refined head pose."""
    pose_landmarks = tuple(pose_landmarks or POSE_LANDMARKS)
    detected = raw["detected"]
    arkit = raw["arkit"].astype(np.float64)
    lm = raw["landmarks"].astype(np.float64)
    names = [str(n) for n in raw["arkit_names"]]
    idx = {n: i for i, n in enumerate(names)}
    t = len(detected)
    valid = np.flatnonzero(detected)
    neutral = valid[: max(1, min(neutral_frames, len(valid)))]
    arkit = _fill_gaps(arkit, detected)
    base = np.median(arkit[neutral], axis=0)
    denom = np.maximum(1.0 - base, 0.15)
    arkit_cal = np.clip((arkit - base) / denom, 0.0, 1.0)

    # MediaPipe head angles (signs from nru.labels.mediapipe_extractor).
    yaw_mp = np.zeros(t)
    pitch_mp = np.zeros(t)
    roll_mp = np.zeros(t)
    for i in np.flatnonzero(detected):
        m = raw["matrix"][i]
        r = m[:3, :3]
        sin_yaw = float(np.clip(-r[2, 0], -1.0, 1.0))
        yaw = math.degrees(math.asin(sin_yaw))
        pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
        roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
        yaw_mp[i] = -yaw
        pitch_mp[i] = -pitch
        roll_mp[i] = roll
    base_pose = np.median(np.stack([yaw_mp, pitch_mp, roll_mp], axis=1)[neutral], axis=0)
    pose_mp = np.stack([yaw_mp, pitch_mp, roll_mp], axis=1) - base_pose
    # Undetected/flipped frames have a zero matrix; interpolate their pose.
    pose_mp = _fill_gaps(pose_mp, detected & ~raw.get("flipped", np.zeros(t, dtype=bool)))

    # Camera fit at neutral from stable 2D/3D correspondences.
    pts3 = np.stack([model_points[k] for k in pose_landmarks])
    pts2 = np.median(np.stack([lm[i, [LANDMARK_MAP[k] for k in pose_landmarks], :2]
                               for i in neutral]), axis=0)
    s_n, cx_n, cy_n, fit_rmse_n = _similarity_fit_single(pts3, pts2)
    resolution = 512
    camera = dict(camera)
    camera.update(camera_from_fit(s_n * resolution, cx_n * resolution,
                                  cy_n * resolution, resolution=resolution))
    camera["fit_rmse_px"] = float(fit_rmse_n * resolution)
    camera["fit"] = {"scale_px_per_m": s_n * resolution,
                     "cx": cx_n * resolution,
                     "cy": cy_n * resolution, "rmse_px": fit_rmse_n * resolution,
                     "neutral_frames": neutral.tolist()}
    camera["fit_points"] = list(pose_landmarks)

    # Per-frame pose refinement.
    pose_ref = np.zeros((t, 3))
    offset = np.zeros((t, 3))
    rmse_px = np.zeros(t)
    for i in np.flatnonzero(detected):
        p2 = lm[i, [LANDMARK_MAP[k] for k in pose_landmarks], :2] * resolution
        params, err = refine_pose(pts3, p2, camera,
                                  init_deg=tuple(pose_mp[i]))
        pose_ref[i] = np.rad2deg(params[:3])
        offset[i] = params[3:]
        rmse_px[i] = err
    # Fill missing frames by interpolation (large-yaw frames are undetected).
    pose_ref = _fill_gaps(pose_ref, detected)
    offset = _fill_gaps(offset, detected)
    rmse_px = _fill_gaps(rmse_px, detected)
    lm = _fill_gaps(lm.reshape(t, -1), detected).reshape(lm.shape)

    # Per-eye blink from the eye-aspect-ratio head (explicit event signal).
    # The MediaPipe blendshape classifier is weak on this stylised face
    # (max ~0.33), while EAR cleanly separates open (~0.42) from closed (~0.20).
    def _ear(upper, lower, c1, c2):
        v = np.linalg.norm(lm[:, upper, :2] - lm[:, lower, :2], axis=1)
        h = np.linalg.norm(lm[:, c1, :2] - lm[:, c2, :2], axis=1)
        return v / np.maximum(h, 1e-6)
    ear_r = _ear(159, 145, 33, 133)  # character's right (-X)
    ear_l = _ear(386, 374, 362, 263)  # character's left (+X)
    ear_r0 = float(np.median(ear_r[neutral]))
    ear_l0 = float(np.median(ear_l[neutral]))
    blink_r = np.clip((ear_r0 - ear_r) / max(0.45 * ear_r0, 1e-6), 0.0, 1.0)
    blink_l = np.clip((ear_l0 - ear_l) / max(0.45 * ear_l0, 1e-6), 0.0, 1.0)
    # Deadzone: suppress small EAR fluctuations so neutral frames are truly
    # neutral (pilot_07 frame 0 otherwise carries ~0.14 blink noise).
    blink_l = np.clip((blink_l - 0.15) / 0.85, 0.0, 1.0)
    blink_r = np.clip((blink_r - 0.15) / 0.85, 0.0, 1.0)

    # Mouth opening from the inner-lip gap normalised by face width.  The
    # MediaPipe jawOpen classifier only reaches ~0.10 on this stylised face
    # even for a clearly open mouth, so use the landmark geometry instead.
    face_w = np.linalg.norm(lm[:, 454, :2] - lm[:, 234, :2], axis=1)
    mar = np.linalg.norm(lm[:, 13, :2] - lm[:, 14, :2], axis=1) / np.maximum(face_w, 1e-6)
    mar0 = float(np.median(mar[neutral]))
    mouth_open = np.clip((mar - mar0) / max(0.080 - mar0, 0.02), 0.0, 1.0)
    mouth_open = np.clip((mouth_open - 0.03) / 0.97, 0.0, 1.0)

    # Head pose: trust the MediaPipe matrix.  The shared head_anime geometry
    # does not match Mingyue, so the model-based Gauss-Newton refinement is
    # kept as a diagnostic but is not used for labels (it overshoots yaw/pitch
    # by up to ~15 deg and cannot separate pitch from vertical translation).
    control = np.zeros((t, 7), dtype=np.float64)
    control[:, 0] = np.clip(pose_mp[:, 0] / HEAD_YAW_SCALE, -1.0, 1.0)
    control[:, 1] = np.clip(pose_mp[:, 1] / HEAD_PITCH_SCALE, -1.0, 1.0)
    control[:, 2] = np.clip(pose_mp[:, 2] / HEAD_ROLL_SCALE, -1.0, 1.0)
    control[:, 3] = blink_l
    control[:, 4] = blink_r
    control[:, 5] = mouth_open
    control[:, 6] = 0.5 * (arkit_cal[:, idx["mouthSmileLeft"]]
                           + arkit_cal[:, idx["mouthSmileRight"]])
    control = np.clip(_smooth(control), 0.0, 1.0)
    control[:, :3] = np.clip(_smooth(control[:, :3]), -1.0, 1.0)
    # Neutral head-pose deadzone (0.03 = 0.9 deg yaw / 0.6 deg pitch/roll).
    h = control[:, :3]
    control[:, :3] = np.sign(h) * np.clip((np.abs(h) - 0.03) / 0.97, 0.0, 1.0)

    # Control mask: long undetected gaps are interpolated but marked invalid.
    valid = detected & ~raw.get("flipped", np.zeros(t, dtype=bool))
    mask = valid.astype(np.uint8)
    i = 0
    while i < t:
        if valid[i]:
            i += 1
            continue
        j = i
        while j + 1 < t and not valid[j + 1]:
            j += 1
        if i > 0 and j + 1 < t and (j - i + 1) <= 4:
            mask[i:j + 1] = 1
        i = j + 1
    control_mask = np.repeat(mask[:, None], 7, axis=1).astype(np.uint8)
    return {
        "control7": control.astype(np.float32),
        "control_mask": control_mask,
        "head_deg_mediapipe": pose_mp.astype(np.float32),
        "head_deg_refined": pose_ref.astype(np.float32),
        "head_offset": offset.astype(np.float32),
        "pose_rmse_px": rmse_px.astype(np.float32),
        "arkit_raw": arkit.astype(np.float32),
        "arkit_cal": arkit_cal.astype(np.float32),
        "arkit_names": np.asarray(names, dtype=str),
        "landmarks": lm.astype(np.float32),
        "detected": detected.astype(bool),
        "ear_l": ear_l.astype(np.float32),
        "ear_r": ear_r.astype(np.float32),
        "mar": mar.astype(np.float32),
        "camera": camera,
        "fit": {"scale_px_per_m": s_n * resolution,
                "cx": cx_n * resolution, "cy": cy_n * resolution,
                "rmse_px": fit_rmse_n * resolution,
                "neutral_frames": neutral.tolist()},
    }


# ---------------------------------------------------------------------------
# Clip processing
# ---------------------------------------------------------------------------
def process_clip(video: Path, out_dir: Path, model_path: Path,
                 clips_root: Path | None = None, model_points=None,
                 head_id: str = "head_anime") -> dict:
    raw = _mediapipe_video(video, model_path)
    labels = build_labels(
        raw, {}, model_points or _head_points(),
        pose_landmarks=POSE_LANDMARKS_VITA if head_id == "head_anime_vita" else POSE_LANDMARKS)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / "labels.npz",
        control7=labels["control7"],
        control7_names=np.asarray(CONTROL7_NAMES, dtype=str),
        control_mask=labels["control_mask"],
        head_deg_mediapipe=labels["head_deg_mediapipe"],
        head_deg_refined=labels["head_deg_refined"],
        head_offset=labels["head_offset"],
        pose_rmse_px=labels["pose_rmse_px"],
        arkit_raw=labels["arkit_raw"],
        arkit_cal=labels["arkit_cal"],
        arkit_names=labels["arkit_names"],
        landmarks=labels["landmarks"],
        detected=labels["detected"],
        flipped=raw["flipped"],
        ear_l=labels["ear_l"],
        ear_r=labels["ear_r"],
        mar=labels["mar"],
        fps=np.asarray(raw["fps"], dtype=np.float32),
    )
    (out_dir / "camera.json").write_text(
        json.dumps(labels["camera"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    meta = {
        "version": H3_VERSION,
        "clip_id": video.stem.replace("_0", ""),
        "head_id": head_id,
        "split": "val" if "heldout" in video.stem else "train",
        "source_video": str(video),
        "source_sha256": sha256_file(video),
        "num_frames": int(raw["num_frames"]),
        "fps": float(raw["fps"]),
        "detected_frames": int(raw["detected"].sum()),
        "fit": labels["fit"],
        "pose_rmse_px_mean": float(np.mean(labels["pose_rmse_px"][labels["detected"]][
            labels["pose_rmse_px"][labels["detected"]] < 50.0])),
        "pose_rmse_px_p95": float(np.percentile(labels["pose_rmse_px"][labels["detected"]][
            labels["pose_rmse_px"][labels["detected"]] < 50.0], 95)),
        "pose_refinement_diverged": int((labels["pose_rmse_px"] >= 50.0).sum()),
        "label_source": "h3_proxy_fit",
        "label_mix": ("all 7D dimensions from one MediaPipe Face Landmarker pass; "
                      f"pose refined against {head_id} landmarks"),
        "control7_names": list(CONTROL7_NAMES),
        "camera_file": "camera.json",
        "labels_file": "labels.npz",
        "labels_sha256": sha256_file(out_dir / "labels.npz"),
        "notes": ("MediaPipe was initialized on H3; expressions are neutral-calibrated "
                  "and lightly smoothed. Per-eye blink is audited separately."),
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def load_labels(path: Path):
    with np.load(Path(path), allow_pickle=False) as data:
        return {k: np.array(data[k]) for k in data.files}


# ---------------------------------------------------------------------------
# Blink audit contact sheet
# ---------------------------------------------------------------------------
def blink_frames(labels: dict, threshold: float = 0.5, max_events: int = 6,
                 window: int = 3) -> list[int]:
    control = labels["control7"]
    active = (control[:, 3] > threshold) | (control[:, 4] > threshold)
    events = []
    i = 0
    while i < len(active):
        if active[i]:
            j = i
            while j + 1 < len(active) and active[j + 1]:
                j += 1
            events.append((i + j) // 2)
            i = j + 1
        else:
            i += 1
    frames = [0, 1, 2, 3]  # neutral anchors for specificity
    for peak in events[:max_events]:
        for k in range(max(0, peak - window), min(len(active), peak + window + 1)):
            if k not in frames:
                frames.append(k)
    return sorted(frames)


def make_blink_audit(video: Path, labels_path: Path, out_png: Path,
                     threshold: float = 0.5, max_events: int = 6,
                     window: int = 3) -> dict:
    """Contact sheet of detected blink events with per-eye scores."""
    import cv2  # type: ignore
    from PIL import Image, ImageDraw

    labels = load_labels(labels_path)
    frames = blink_frames(labels, threshold, max_events, window)
    cap = cv2.VideoCapture(str(video))
    images = []
    for idx in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb).resize((256, 256), Image.LANCZOS)
        draw = ImageDraw.Draw(img)
        cl = float(labels["control7"][idx, 3])
        cr = float(labels["control7"][idx, 4])
        draw.rectangle([0, 0, 255, 30], fill=(0, 0, 0))
        draw.text((4, 3), f"f{idx:03d}  L {cl:.2f}  R {cr:.2f}", fill=(255, 255, 255))
        images.append(img)
    cap.release()
    if not images:
        raise RuntimeError("no blink frames found")
    cols = 5
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 256, rows * 256), (32, 32, 32))
    for k, img in enumerate(images):
        sheet.paste(img, ((k % cols) * 256, (k // cols) * 256))
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return {"frames": frames, "num_frames": len(images), "sheet": str(out_png)}
