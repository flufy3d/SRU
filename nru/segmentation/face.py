"""Automatic face box / landmark detection (OpenCV Zoo YuNet ONNX).

YuNet is used *only* to provide a face box and three anchor points (eyes,
nose, mouth).  It is not a part segmentation model and no manual boxes are
accepted.  The model is Apache-2.0 / MIT (OpenCV Zoo); its SHA256 is recorded
in every ``meta.json``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .color import smoothstep


@dataclass
class FaceDetection:
    box: np.ndarray  # (4,) x1,y1,x2,y2 in pixels
    landmarks: np.ndarray  # (5,2) pixels: eye_l, eye_r, nose, mouth_l, mouth_r
    score: float

    @property
    def center(self) -> np.ndarray:
        return np.asarray(
            [(self.box[0] + self.box[2]) * 0.5, (self.box[1] + self.box[3]) * 0.5],
            dtype=np.float32,
        )

    @property
    def size(self) -> np.ndarray:
        return np.asarray(
            [self.box[2] - self.box[0], self.box[3] - self.box[1]], dtype=np.float32
        )

    @property
    def eye_mid(self) -> np.ndarray:
        return self.landmarks[:2].mean(axis=0)

    @property
    def eye_distance(self) -> float:
        return float(np.linalg.norm(self.landmarks[1] - self.landmarks[0]))

    @property
    def yaw_proxy(self) -> float:
        """+1 when the nose points to the viewer's right (character's left)."""
        eye = self.eye_mid
        dist = max(1e-3, self.eye_distance)
        return float((self.landmarks[2, 0] - eye[0]) / dist)

    @property
    def roll_deg(self) -> float:
        d = self.landmarks[1] - self.landmarks[0]
        return float(np.degrees(np.arctan2(d[1], d[0])))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class YuNetFaceDetector:
    """Minimal deterministic YuNet decoder (no OpenCV dependency)."""

    def __init__(self, model_path: Path, input_size: int = 640, conf: float = 0.30):
        import onnxruntime as ort

        self.model_path = Path(model_path)
        self.input_size = int(input_size)
        self.conf = float(conf)
        self.session = ort.InferenceSession(
            str(self.model_path), providers=["CPUExecutionProvider"]
        )
        self.output_names = [o.name for o in self.session.get_outputs()]

    def _letterbox(self, image: Image.Image) -> tuple[np.ndarray, float, int, int]:
        width, height = image.size
        scale = min(self.input_size / width, self.input_size / height)
        nw, nh = int(round(width * scale)), int(round(height * scale))
        canvas = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
        resized = np.asarray(image.resize((nw, nh), Image.BILINEAR))[:, :, ::-1]
        ox = (self.input_size - nw) // 2
        oy = (self.input_size - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized
        return canvas, scale, ox, oy

    def detect(self, image: Image.Image) -> tuple[FaceDetection | None, int]:
        canvas, scale, ox, oy = self._letterbox(image)
        tensor = canvas.astype(np.float32).transpose(2, 0, 1)[None]
        outputs = self.session.run(self.output_names, {"input": tensor})
        data = dict(zip(self.output_names, outputs))
        candidates: list[FaceDetection] = []
        for stride in (8, 16, 32):
            cls = data[f"cls_{stride}"][0, :, 0]
            obj = data[f"obj_{stride}"][0, :, 0]
            bbox = data[f"bbox_{stride}"][0]
            kps = data[f"kps_{stride}"][0]
            score = np.sqrt(np.clip(cls, 0.0, 1.0) * np.clip(obj, 0.0, 1.0))
            grid = self.input_size // stride
            for index in np.where(score >= self.conf)[0]:
                row, col = divmod(int(index), grid)
                cx = (col + float(bbox[index, 0])) * stride
                cy = (row + float(bbox[index, 1])) * stride
                bw = float(np.exp(bbox[index, 2])) * stride
                bh = float(np.exp(bbox[index, 3])) * stride
                box = np.asarray(
                    [
                        (cx - bw / 2 - ox) / scale,
                        (cy - bh / 2 - oy) / scale,
                        (cx + bw / 2 - ox) / scale,
                        (cy + bh / 2 - oy) / scale,
                    ],
                    dtype=np.float32,
                )
                landmarks = np.asarray(
                    [
                        [
                            ((col + float(kps[index, 2 * j])) * stride - ox)
                            / scale,
                            ((row + float(kps[index, 2 * j + 1])) * stride - oy)
                            / scale,
                        ]
                        for j in range(5)
                    ],
                    dtype=np.float32,
                )
                candidates.append(FaceDetection(box, landmarks, float(score[index])))
        if not candidates:
            return None, 0
        kept: list[FaceDetection] = []
        for candidate in sorted(candidates, key=lambda d: -d.score):
            if all(_box_iou(candidate.box, other.box) < 0.35 for other in kept):
                kept.append(candidate)
        # Prefer a sane, roughly central box with a high score.
        width, height = image.size
        best: FaceDetection | None = None
        best_value = -1.0
        for candidate in kept:
            bw = candidate.box[2] - candidate.box[0]
            bh = candidate.box[3] - candidate.box[1]
            if bw < 0.08 * width or bh < 0.08 * height:
                continue
            if bw > 0.95 * width or bh > 0.95 * height:
                continue
            cx = 0.5 * (candidate.box[0] + candidate.box[2]) / width
            cy = 0.5 * (candidate.box[1] + candidate.box[3]) / height
            central = 1.0 - 0.5 * (abs(cx - 0.5) + abs(cy - 0.45))
            value = candidate.score * float(np.clip(central, 0.0, 1.0))
            if value > best_value:
                best, best_value = candidate, value
        return best, len(kept)


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return float(inter / max(1e-6, area_a + area_b - inter))


@dataclass
class FaceTrack:
    boxes: np.ndarray  # (T,4)
    landmarks: np.ndarray  # (T,5,2)
    scores: np.ndarray  # (T,)
    detected: np.ndarray  # (T,) bool

    def __len__(self) -> int:
        return int(len(self.boxes))

    def detection(self, index: int) -> FaceDetection:
        return FaceDetection(
            self.boxes[index].copy(),
            self.landmarks[index].copy(),
            float(self.scores[index]),
        )


def _interp_missing(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Linear interpolation over time for missing rows (edge hold)."""
    out = np.asarray(values, dtype=np.float32).copy()
    if valid.all() or not valid.any():
        return out
    idx = np.where(valid)[0]
    flat = out.reshape(len(out), -1)
    for col in range(flat.shape[1]):
        flat[:, col] = np.interp(
            np.arange(len(out), dtype=np.float64),
            idx.astype(np.float64),
            flat[idx, col],
        )
    return out


def _median_filter(values: np.ndarray, window: int = 5) -> np.ndarray:
    if window <= 1 or len(values) < 3:
        return values
    pad = window // 2
    padded = np.pad(values, ((pad, pad), (0, 0)), mode="edge")
    out = np.empty_like(values)
    for i in range(len(values)):
        out[i] = np.median(padded[i : i + window], axis=0)
    return out


def track_faces(
    images: list[Image.Image],
    detector: YuNetFaceDetector,
    *,
    smooth_window: int = 5,
) -> FaceTrack:
    count = len(images)
    boxes = np.zeros((count, 4), dtype=np.float32)
    landmarks = np.zeros((count, 5, 2), dtype=np.float32)
    scores = np.zeros(count, dtype=np.float32)
    detected = np.zeros(count, dtype=bool)
    raw_scores = np.zeros(count, dtype=np.float32)
    for index, image in enumerate(images):
        detection, _ = detector.detect(image)
        if detection is None:
            continue
        boxes[index] = detection.box
        landmarks[index] = detection.landmarks
        raw_scores[index] = detection.score
        detected[index] = True
    if not detected.any():
        raise RuntimeError("YuNet found no face in the clip; automatic face prior failed")

    # Replace isolated bad boxes (e.g. a profile detection that locks onto hair)
    # using the temporal median; then fill missing frames.
    smooth_box = _median_filter(boxes, smooth_window)
    smooth_lm = _median_filter(landmarks.reshape(count, -1), smooth_window).reshape(
        count, 5, 2
    )
    for index in range(count):
        if not detected[index]:
            boxes[index] = smooth_box[index]
            landmarks[index] = smooth_lm[index]
            raw_scores[index] = 0.0
        else:
            if _box_iou(boxes[index], smooth_box[index]) < 0.15:
                boxes[index] = smooth_box[index]
                landmarks[index] = smooth_lm[index]
    # A light EMA on boxes/landmarks reduces per-frame jitter while keeping
    # genuine yaw motion.
    alpha = 0.55
    for index in range(1, count):
        boxes[index] = alpha * boxes[index] + (1 - alpha) * boxes[index - 1]
        landmarks[index] = alpha * landmarks[index] + (1 - alpha) * landmarks[index - 1]
    scores[:] = raw_scores
    return FaceTrack(boxes=boxes, landmarks=landmarks, scores=scores, detected=detected)


class FaceGeometry:
    """Per-frame face-relative coordinate system derived from a FaceTrack."""

    def __init__(self, detection: FaceDetection, width: int, height: int):
        self.detection = detection
        self.width = width
        self.height = height
        x1, y1, x2, y2 = detection.box
        self.x1, self.y1, self.x2, self.y2 = float(x1), float(y1), float(x2), float(y2)
        self.fcx = 0.5 * (self.x1 + self.x2)
        self.fcy = 0.5 * (self.y1 + self.y2)
        self.fw = max(8.0, self.x2 - self.x1)
        self.fh = max(8.0, self.y2 - self.y1)
        self.eye_mid = detection.eye_mid
        self.eye_y = float(self.eye_mid[1])
        self.eye_distance = max(4.0, detection.eye_distance)
        self.chin = self.y2
        self.yaw_proxy = detection.yaw_proxy
        self.roll_deg = detection.roll_deg

    def uv(self, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        height, width = shape
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        return (xx - self.fcx) / self.fw, (yy - self.fcy) / self.fh

    def ellipse(self, shape: tuple[int, int], ru: float = 0.60, rv: float = 0.57):
        u, v = self.uv(shape)
        return ((u / ru) ** 2 + (v / rv) ** 2) <= 1.0

    def head_box(self, shape: tuple[int, int]) -> np.ndarray:
        """A generous head box in pixels (includes hair, headband, ear roots)."""
        height, width = shape
        return np.asarray(
            [
                max(0.0, self.fcx - 1.02 * self.fw),
                max(0.0, self.y1 - 0.80 * self.fh),
                min(float(width), self.fcx + 1.02 * self.fw),
                min(float(height), self.y2 + 0.35 * self.fh),
            ],
            dtype=np.float32,
        )

    def face_box(self, shape: tuple[int, int]) -> np.ndarray:
        height, width = shape
        return np.asarray(
            [
                max(0.0, self.x1),
                max(0.0, self.y1),
                min(float(width), self.x2),
                min(float(height), self.y2),
            ],
            dtype=np.float32,
        )

    def frontal_weight(self) -> float:
        # 1 at |yaw proxy| <= 0.08, 0 at >= 0.28.
        return float(1.0 - smoothstep(0.08, 0.28, abs(self.yaw_proxy)))


def face_meta(track: FaceTrack) -> dict:
    return {
        "detector": "opencv_zoo_yunet_2023mar",
        "detected_frames": int(track.detected.sum()),
        "frames": int(len(track)),
        "detection_rate": float(track.detected.mean()) if len(track) else 0.0,
        "score_mean": float(track.scores.mean()) if len(track) else 0.0,
        "yaw_proxy_mean": float(
            np.mean(
                [
                    FaceDetection(track.boxes[i], track.landmarks[i], 0.0).yaw_proxy
                    for i in range(len(track))
                ]
            )
        )
        if len(track)
        else 0.0,
    }
