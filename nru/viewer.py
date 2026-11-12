"""Real-time viewer with 18 sliders, replay / edit modes and iPad input.

Usage:
    python -m nru.viewer --checkpoint runs/.../best.pth
    python -m nru.viewer --int8 runs/.../int8 --replay data/pool512/combo_test/combo_000012
    python -m nru.viewer --checkpoint ... --replay data/pool/combo_test/combo_000012
    python -m nru.viewer --checkpoint ... --ipad livelink
    python -m nru.viewer --checkpoint ... --headless --out tmp/viewer.png
    python -m nru.viewer --checkpoint ... --bench 300

``--int8`` uses the PyTorch integer simulation from :mod:`nru.evaluate_int`.
For older INT8 exports without a stored ``face_box``, pass ``--face-box`` or
use ``--replay`` so the face view is taken from the clip's ``regions.npz``.

Input model
-----------
* Sliders drive the model directly (no smoothing).  Only iPad face capture is
  EMA-smoothed (``--ipad-smooth``).
* Replay only writes the sliders while it is *playing*.  Touching any control
  (slider, mouse drag, wheel, preset, reset) switches to edit mode: the replay
  pauses and the edit takes effect on the very next frame.  Space resumes.
* Mouse drags are relative (``event.rel``): pressing a button never moves
  anything, only motion while the button is held does.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .motion import DIM_NAMES, DIM_RANGES, NUM_DIMS, clamp_motion
from .runtime import Int8Renderer, NeuralRenderer

SLIDER_ORDER = list(range(NUM_DIMS))
LABELS = {
    "head_yaw": "head yaw",
    "head_pitch": "head pitch",
    "head_roll": "head roll",
    "eye_blink_l": "blink L",
    "eye_blink_r": "blink R",
    "eye_gaze_x": "gaze X",
    "eye_gaze_y": "gaze Y",
    "brow_raise": "brow raise",
    "brow_furrow": "brow furrow",
    "mouth_open": "mouth open",
    "mouth_smile": "smile",
    "mouth_frown": "frown",
    "mouth_o": "mouth O",
    "mouth_u": "mouth U",
    "mouth_close": "mouth close",
    "cam_orbit_x": "camera orbit X",
    "cam_orbit_y": "camera orbit Y",
    "cam_distance": "camera distance",
}
REPLAY_FPS = 24.0
ZOOM_LEVELS = (1, 2, 3)
VIEWS = ("pred", "target", "diff")
# A dimension counts as "responding" when moving it to its extreme changes the
# face crop by at least this mean absolute difference (0..1 scale).
RESPONSE_THRESHOLD = 1e-3
DELTA_GAIN = 8.0
DIFF_GAIN = 4.0
ACTIVE_HOLD_S = 1.5


def _parse_box(text: str | None):
    if not text:
        return None
    parts = [float(v) for v in text.replace(";", ",").split(",")]
    if len(parts) != 4:
        raise SystemExit("--face-box expects x0,y0,x1,y1 (normalised 0..1)")
    return tuple(parts)


def _face_box_from_replay(path: Path) -> tuple[float, float, float, float] | None:
    """Use the replay clip's ``regions.npz`` to place the face view.

    INT8 exports did not historically store ``face_box``; the clip sidecar is
    the most reliable source when the viewer is driven by ``--replay``.
    """
    regions = path / "regions.npz" if path.is_dir() else path.parent / "regions.npz"
    if not regions.is_file():
        return None
    with np.load(regions) as data:
        if "face" not in data:
            return None
        boxes = np.asarray(data["face"], dtype=np.float32)
    if boxes.ndim != 2 or boxes.shape[1] != 4 or len(boxes) == 0:
        return None
    x0, y0, x1, y1 = (float(v) for v in boxes.mean(axis=0))
    if x1 - x0 < 0.02 or y1 - y0 < 0.02:
        return None
    return (x0, y0, x1, y1)


class Viewer:
    def __init__(self, args):
        import os

        if args.headless:
            os.environ["SDL_VIDEODRIVER"] = "dummy"
        import pygame
        import torch

        self.pg = pygame
        self.torch = torch
        pygame.init()
        self.screen = pygame.display.set_mode((args.width, args.height))
        pygame.display.set_caption("NRU — Neural Rendering Unit")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 14)
        self.font_small = pygame.font.SysFont("consolas", 12)
        self.font_big = pygame.font.SysFont("consolas", 20, bold=True)
        self.args = args
        if args.int8 is not None:
            self.renderer = Int8Renderer(args.int8, device=args.device, resolution=args.resolution)
        else:
            self.renderer = NeuralRenderer(
                args.checkpoint, device=args.device, resolution=args.resolution
            )
        self.resolution = int(self.renderer.resolution)
        self.face_box = _parse_box(args.face_box) or self.renderer.face_box
        self.target_fps = int(args.fps)

        # -- state -------------------------------------------------------
        self.motion = np.zeros(NUM_DIMS, dtype=np.float32)
        self.velocity = np.zeros(NUM_DIMS, dtype=np.float32)
        self._prev_motion = self.motion.copy()
        self.use_velocity = False
        self.dragging: int | None = None
        self.orbiting = False
        self.head_dragging = False
        self.active_dim: int | None = None
        self.active_until = 0.0
        self.zoom_index = 0
        self.view = "pred"
        self.show_help = True
        self.status = ""
        self.response: tuple[int, float, float] | None = None
        self.target_psnr: tuple[float, float] | None = None

        # -- layout ------------------------------------------------------
        side = max(256, min(args.height - 60, args.width - 600))
        self.preview_rect = pygame.Rect(20, 20, side, side)
        self.sidebar_x = self.preview_rect.right + 30
        self.slider_top = 118
        self.slider_height = 26
        self.slider_bar_x = self.sidebar_x + 150
        self.slider_bar_w = max(140, args.width - self.slider_bar_x - 170)

        # -- timing ------------------------------------------------------
        self.fps = 0.0
        self.ms_render = 0.0
        self.ms_frame = 0.0
        self._periods: list[float] = []
        self._renders: list[float] = []
        self._frames: list[float] = []

        # -- replay ------------------------------------------------------
        self.replay_motion = None
        self.replay_velocity = None
        self.replay_frames_dir: Path | None = None
        self.replay_playing = False
        self.replay_pos = 0.0
        self.replay_index = 0
        self.edited = False
        self._target_cache: dict[int, object] = {}
        if args.replay:
            self._load_replay(Path(args.replay))
            if args.int8 is not None and args.face_box is None:
                inferred = _face_box_from_replay(Path(args.replay))
                if inferred is not None:
                    self.face_box = inferred

        # -- iPad --------------------------------------------------------
        self.ipad = None
        self.ipad_face = np.zeros(15, dtype=np.float32)
        if args.ipad != "off":
            from .ipad import IFACIALMOCAP_PORT, LIVELINK_PORT, UDPFaceReceiver

            port = args.ipad_port or (LIVELINK_PORT if args.ipad == "livelink" else IFACIALMOCAP_PORT)
            protocol = "livelink" if args.ipad == "livelink" else "ifacialmocap"
            self.ipad = UDPFaceReceiver(port, protocol).start()
            self.status = f"iPad {protocol} on udp:{port}"

        self.dim_response = self._measure_dim_response()

    # -- setup -----------------------------------------------------------
    def _load_replay(self, path: Path) -> None:
        params = path / "params.npz" if path.is_dir() else path
        with np.load(params) as data:
            motion = clamp_motion(np.asarray(data["motion"], dtype=np.float32))
            velocity = np.asarray(data["velocity"], dtype=np.float32) if "velocity" in data else None
        if velocity is None or velocity.shape != motion.shape:
            velocity = np.zeros_like(motion)
            velocity[1:] = motion[1:] - motion[:-1]
        self.replay_motion = motion
        self.replay_velocity = velocity
        frames_dir = params.parent / "frames"
        if frames_dir.is_dir() and any(frames_dir.glob("*.png")):
            self.replay_frames_dir = frames_dir
        self.replay_playing = True
        self.status = f"replay {params.parent.name}: {len(motion)} frames"

    def _face_px(self) -> tuple[int, int, int, int]:
        n = self.resolution
        x0, y0, x1, y1 = self.face_box
        px0 = int(np.clip(round(x0 * n), 0, n - 2))
        py0 = int(np.clip(round(y0 * n), 0, n - 2))
        px1 = int(np.clip(round(x1 * n), px0 + 1, n))
        py1 = int(np.clip(round(y1 * n), py0 + 1, n))
        return px0, py0, px1, py1

    def _measure_dim_response(self) -> np.ndarray:
        """Face-crop MAE of every dimension at its extreme(s) vs neutral."""
        motions = [np.zeros(NUM_DIMS, dtype=np.float32)]
        owners = [-1]
        for i, name in enumerate(DIM_NAMES):
            lo, hi = DIM_RANGES[name]
            for value in (hi, lo) if lo < 0 else (hi,):
                m = np.zeros(NUM_DIMS, dtype=np.float32)
                m[i] = value
                motions.append(m)
                owners.append(i)
        response = np.zeros(NUM_DIMS, dtype=np.float32)
        x0, y0, x1, y1 = self._face_px()
        stack = np.stack(motions)
        for start in range(0, len(stack), 8):
            images = self.renderer.render_batch(stack[start : start + 8])["image"]
            if start == 0:
                neutral = images[0:1, :, y0:y1, x0:x1].clone()
            delta = (images[:, :, y0:y1, x0:x1] - neutral).abs().mean(dim=(1, 2, 3)).cpu().numpy()
            for offset, value in enumerate(delta):
                owner = owners[start + offset]
                if owner >= 0:
                    response[owner] = max(response[owner], float(value))
        return response

    # -- mode helpers ----------------------------------------------------
    def enter_edit(self) -> None:
        """Manual control: stop the replay from overwriting the sliders."""
        if self.replay_motion is not None:
            self.replay_playing = False
            self.edited = True

    def _touch(self, dim: int) -> None:
        self.active_dim = dim
        self.active_until = time.perf_counter() + ACTIVE_HOLD_S

    def _set_dim(self, dim: int, value: float) -> None:
        lo, hi = DIM_RANGES[DIM_NAMES[dim]]
        self.motion[dim] = float(np.clip(value, lo, hi))
        self._touch(dim)

    def _seek_replay(self, index: int) -> None:
        count = len(self.replay_motion)
        self.replay_index = int(index) % count
        self.replay_pos = float(self.replay_index)
        self.motion[:] = self.replay_motion[self.replay_index]
        self.edited = False

    # -- input -----------------------------------------------------------
    def _slider_rect(self, index: int):
        y = self.slider_top + index * self.slider_height
        return self.pg.Rect(self.slider_bar_x, y + 5, self.slider_bar_w, 12)

    def _slider_value_from_mouse(self, index: int, mx: int) -> float:
        rect = self._slider_rect(index)
        lo, hi = DIM_RANGES[DIM_NAMES[index]]
        u = min(max((mx - rect.x) / max(rect.width, 1), 0.0), 1.0)
        return float(lo + (hi - lo) * u)

    def handle_events(self) -> bool:
        pg = self.pg
        for event in pg.event.get():
            if event.type == pg.QUIT:
                return False
            if event.type == pg.KEYDOWN:
                if not self._handle_key(event.key):
                    return False
            elif event.type == pg.MOUSEBUTTONDOWN:
                mx, my = event.pos
                if event.button == 1:
                    for i in SLIDER_ORDER:
                        if self._slider_rect(i).inflate(16, 14).collidepoint(mx, my):
                            self.enter_edit()
                            self.dragging = i
                            self._set_dim(i, self._slider_value_from_mouse(i, mx))
                            break
                    else:
                        if self.preview_rect.collidepoint(mx, my):
                            # Left drag turns the head.  Nothing moves on press.
                            self.head_dragging = True
                elif event.button == 3 and self.preview_rect.collidepoint(mx, my):
                    # Right drag orbits the camera.  Nothing moves on press.
                    self.orbiting = True
            elif event.type == pg.MOUSEBUTTONUP:
                if event.button == 1:
                    self.dragging = None
                    self.head_dragging = False
                elif event.button == 3:
                    self.orbiting = False
            elif event.type == pg.MOUSEMOTION:
                if self.dragging is not None:
                    self._set_dim(self.dragging, self._slider_value_from_mouse(self.dragging, event.pos[0]))
                elif self.orbiting or self.head_dragging:
                    dx, dy = event.rel
                    if dx or dy:
                        self.enter_edit()
                        half_w = self.preview_rect.width / 2
                        half_h = self.preview_rect.height / 2
                        if self.orbiting:
                            self._set_dim(16, self.motion[16] - dy / half_h)
                            self._set_dim(15, self.motion[15] + dx / half_w)
                        else:
                            # +yaw turns toward the character's right (viewer's left).
                            self._set_dim(1, self.motion[1] - dy / half_h)
                            self._set_dim(0, self.motion[0] - dx / half_w)
            elif event.type == pg.MOUSEWHEEL:
                if self.preview_rect.collidepoint(pg.mouse.get_pos()):
                    self.enter_edit()
                    self._set_dim(17, self.motion[17] - event.y * 0.05)
        return True

    def _handle_key(self, key) -> bool:
        pg = self.pg
        if key in (pg.K_ESCAPE, pg.K_q):
            return False
        if key == pg.K_r:
            self.enter_edit()
            self.motion[:] = 0.0
        elif key == pg.K_s:
            self.save_screenshot()
        elif key == pg.K_SPACE:
            if self.replay_motion is not None:
                self.replay_playing = not self.replay_playing
                if self.replay_playing:
                    self.edited = False
        elif key in (pg.K_LEFT, pg.K_RIGHT):
            if self.replay_motion is not None:
                self.replay_playing = False
                self._seek_replay(self.replay_index + (1 if key == pg.K_RIGHT else -1))
        elif key == pg.K_f:
            self.zoom_index = (self.zoom_index + 1) % len(ZOOM_LEVELS)
        elif key == pg.K_c:
            self.view = "pred" if self.view == "target" else "target"
        elif key == pg.K_d:
            self.view = "pred" if self.view == "diff" else "diff"
        elif key == pg.K_v:
            self.use_velocity = not self.use_velocity
        elif key == pg.K_t:
            self.target_fps = 30 if self.target_fps == 60 else 60
        elif key == pg.K_h:
            self.show_help = not self.show_help
        elif key in (pg.K_1, pg.K_2, pg.K_3, pg.K_4, pg.K_5):
            self.apply_preset(int(key - pg.K_1))
        return True

    def apply_preset(self, index: int) -> None:
        self.enter_edit()
        self.motion[:] = 0.0
        if index == 0:  # smile
            self._set_dim(10, 1.0)
        elif index == 1:  # blink L
            self._set_dim(3, 1.0)
        elif index == 2:  # look right
            self._set_dim(5, 1.0)
        elif index == 3:  # surprise
            self._set_dim(7, 1.0)
            self._set_dim(9, 0.8)
        elif index == 4:  # camera right
            self._set_dim(15, 1.0)

    # -- update ----------------------------------------------------------
    def update_motion(self, dt: float) -> None:
        on_replay_frame = False
        if self.replay_motion is not None:
            if self.replay_playing:
                self.replay_pos = (self.replay_pos + dt * REPLAY_FPS) % len(self.replay_motion)
                self.replay_index = int(self.replay_pos)
                self.motion[:] = self.replay_motion[self.replay_index]
            on_replay_frame = not self.edited
        if self.ipad is not None:
            packet = self.ipad.latest()
            if packet is not None:
                face = np.asarray(packet.motion(camera=(0.0, 0.0, 0.0)), dtype=np.float32)[:15]
                # Face capture is noisy: this is the only smoothed input path.
                self.ipad_face += float(self.args.ipad_smooth) * (face - self.ipad_face)
                self.motion[:15] = self.ipad_face
        self.motion[:] = clamp_motion(self.motion)

        if on_replay_frame:
            # Same input the clip was rendered / evaluated with.
            self.velocity[:] = self.replay_velocity[self.replay_index]
        elif self.use_velocity and dt > 0:
            self.velocity[:] = (self.motion - self._prev_motion) / (dt * REPLAY_FPS)
        else:
            self.velocity[:] = 0.0
        self._prev_motion[:] = self.motion

    # -- rendering -------------------------------------------------------
    def _current_target(self):
        """Ground-truth frame for the replay frame on screen, if any."""
        if self.replay_frames_dir is None or self.edited:
            return None
        index = self.replay_index
        cached = self._target_cache.get(index)
        if cached is None:
            path = self.replay_frames_dir / f"{index:06d}.png"
            if not path.is_file():
                return None
            from PIL import Image

            with Image.open(path) as image:
                image = image.convert("RGB")
                if image.size != (self.resolution, self.resolution):
                    image = image.resize((self.resolution, self.resolution), Image.Resampling.BILINEAR)
                array = np.array(image, dtype=np.uint8)
            cached = self.torch.from_numpy(array).to(self.renderer.device).permute(2, 0, 1).contiguous()
            self._target_cache[index] = cached
        return cached.float() / 255.0

    def _crop_window(self) -> tuple[int, int, int]:
        """(x, y, side) of the square shown in the preview, in model pixels."""
        n = self.resolution
        zoom = ZOOM_LEVELS[self.zoom_index]
        if zoom == 1:
            return 0, 0, n
        side = max(8, int(round(n / zoom)))
        cx = 0.5 * (self.face_box[0] + self.face_box[2]) * n
        cy = 0.5 * (self.face_box[1] + self.face_box[3]) * n
        x = int(np.clip(round(cx - side / 2), 0, n - side))
        y = int(np.clip(round(cy - side / 2), 0, n - side))
        return x, y, side

    def _to_surface(self, image, size: tuple[int, int]):
        """(3,h,w) float tensor on the device -> pygame surface of ``size`` (w,h)."""
        F = self.torch.nn.functional
        up = F.interpolate(image[None], size=(size[1], size[0]), mode="bilinear", align_corners=False)[0]
        u8 = (up.clamp(0, 1) * 255.0 + 0.5).to(self.torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy()
        return self.pg.image.frombuffer(u8.tobytes(), size, "RGB")

    def render_model(self):
        """Run the network and build the preview surfaces."""
        torch = self.torch
        now = time.perf_counter()
        t0 = now
        dim = self.active_dim if (self.dragging is not None or now < self.active_until) else None
        motions = [self.motion]
        if dim is not None:
            reference = self.motion.copy()
            reference[dim] = 0.0
            motions.append(reference)
        velocity = np.stack([self.velocity] * len(motions))
        images = self.renderer.render_batch(np.stack(motions), velocity)["image"]
        pred = images[0]
        fx0, fy0, fx1, fy1 = self._face_px()

        inset = None
        self.response = None
        if dim is not None:
            delta = (pred - images[1]).abs().mean(dim=0)[fy0:fy1, fx0:fx1]
            self.response = (dim, float(delta.mean()), float(delta.max()))
            heat = (delta * DELTA_GAIN).clamp(0, 1)
            heat_rgb = torch.stack([(heat * 3).clamp(0, 1), (heat * 3 - 1).clamp(0, 1), (heat * 3 - 2).clamp(0, 1)])
            inset_h = max(96, self.preview_rect.height // 4)
            inset_w = max(32, int(inset_h * (fx1 - fx0) / max(fy1 - fy0, 1)))
            inset = self._to_surface(heat_rgb, (inset_w, inset_h))

        target = self._current_target()
        self.target_psnr = None
        if target is not None:
            err = (pred - target) ** 2
            full = float(err.mean().clamp_min(1e-12))
            face = float(err[:, fy0:fy1, fx0:fx1].mean().clamp_min(1e-12))
            self.target_psnr = (-10.0 * np.log10(full), -10.0 * np.log10(face))

        shown_view = self.view
        if shown_view != "pred" and target is None:
            shown_view = "pred"
        if shown_view == "target":
            shown = target
        elif shown_view == "diff":
            shown = ((pred - target).abs() * DIFF_GAIN).clamp(0, 1)
        else:
            shown = pred
        x, y, side = self._crop_window()
        shown = shown[:, y : y + side, x : x + side]
        surface = self._to_surface(shown, self.preview_rect.size)
        self._push(self._renders, time.perf_counter() - t0)
        return surface, inset, shown_view

    @staticmethod
    def _push(buffer: list[float], value: float, keep: int = 60) -> None:
        buffer.append(value)
        if len(buffer) > keep:
            buffer.pop(0)

    def _text(self, text: str, pos, color=(210, 210, 220), font=None, shadow: bool = False) -> None:
        font = font or self.font
        if shadow:
            self.screen.blit(font.render(text, True, (0, 0, 0)), (pos[0] + 1, pos[1] + 1))
        self.screen.blit(font.render(text, True, color), pos)

    def _mode_text(self) -> tuple[str, tuple[int, int, int]]:
        if self.replay_motion is not None:
            count = len(self.replay_motion)
            if self.replay_playing:
                return f"REPLAY > {self.replay_index:3d}/{count}", (120, 220, 140)
            if self.edited:
                return "EDIT (replay paused, Space resumes)", (255, 190, 90)
            return f"REPLAY || {self.replay_index:3d}/{count}", (230, 220, 120)
        if self.ipad is not None:
            return "IPAD (face dims from capture)", (120, 200, 255)
        return "EDIT", (255, 190, 90)

    def draw(self) -> None:
        pg = self.pg
        self.screen.fill((24, 24, 28))
        surface, inset, shown_view = self.render_model()
        rect = self.preview_rect
        self.screen.blit(surface, rect.topleft)
        pg.draw.rect(self.screen, (60, 60, 70), rect, 1)

        # -- preview overlays -------------------------------------------
        zoom = ZOOM_LEVELS[self.zoom_index]
        view_colors = {"pred": (120, 220, 140), "target": (255, 200, 90), "diff": (255, 120, 120)}
        tag = {"pred": "PRED", "target": "TARGET", "diff": f"|PRED-TARGET| x{DIFF_GAIN:.0f}"}[shown_view]
        if self.view != "pred" and shown_view == "pred":
            tag = "PRED (no target for this frame)"
        self._text(tag, (rect.x + 8, rect.y + 6), view_colors[shown_view], self.font_big, shadow=True)
        zoom_text = f"{self.resolution}x{self.resolution}" + (f"  face crop {zoom}x" if zoom > 1 else "  full frame")
        self._text(zoom_text, (rect.x + 8, rect.y + 30), (230, 230, 235), shadow=True)
        if self.target_psnr is not None:
            self._text(
                f"vs target: PSNR {self.target_psnr[0]:.2f} dB   face {self.target_psnr[1]:.2f} dB",
                (rect.x + 8, rect.y + 48),
                (230, 230, 235),
                shadow=True,
            )
        if zoom == 1:
            # Outline of the face region used for the response metric.
            fx0, fy0, fx1, fy1 = self.face_box
            box = pg.Rect(
                rect.x + int(fx0 * rect.width),
                rect.y + int(fy0 * rect.height),
                int((fx1 - fx0) * rect.width),
                int((fy1 - fy0) * rect.height),
            )
            pg.draw.rect(self.screen, (70, 90, 110), box, 1)

        if self.response is not None:
            dim, mean, peak = self.response
            name = DIM_NAMES[dim]
            ok = mean >= RESPONSE_THRESHOLD
            color = (120, 230, 140) if ok else (255, 150, 90)
            panel = pg.Surface((rect.width, 54), pg.SRCALPHA)
            panel.fill((0, 0, 0, 150))
            self.screen.blit(panel, (rect.x, rect.bottom - 54))
            self._text(
                f"{LABELS[name]} = {self.motion[dim]:+.2f}   (vs {LABELS[name]} = 0)",
                (rect.x + 10, rect.bottom - 48),
                (235, 235, 240),
            )
            self._text(
                f"face-crop MAE {mean:.4f} ({mean * 255:.2f}/255)   max {peak:.3f}",
                (rect.x + 10, rect.bottom - 26),
                color,
                self.font_big,
            )
            if inset is not None:
                ix = rect.right - inset.get_width() - 8
                iy = rect.bottom - 54 - inset.get_height() - 8
                self.screen.blit(inset, (ix, iy))
                pg.draw.rect(self.screen, (200, 200, 210), pg.Rect(ix, iy, *inset.get_size()), 1)
                self._text(f"|delta| x{DELTA_GAIN:.0f} (face)", (ix, iy - 16), (230, 230, 235), self.font_small, shadow=True)

        # -- sidebar -----------------------------------------------------
        x = self.sidebar_x
        self._text("NRU viewer", (x, 16), (235, 235, 240), self.font_big)
        self._text(
            f"{self.fps:5.1f} fps (cap {self.target_fps})   frame {self.ms_frame:5.1f} ms   model+upload {self.ms_render:5.1f} ms",
            (x, 44),
            (170, 170, 185),
        )
        self._text(
            f"{self.resolution}x{self.resolution}   {self.renderer.device}   velocity {'on' if self.use_velocity else 'off'}   {self.status}",
            (x, 62),
            (150, 150, 165),
        )
        mode, mode_color = self._mode_text()
        self._text(mode, (x, 84), mode_color, self.font_big)
        self._text("face MAE x1000", (self.slider_bar_x + self.slider_bar_w + 62, self.slider_top - 14), (120, 120, 135), self.font_small)

        for i in SLIDER_ORDER:
            name = DIM_NAMES[i]
            lo, hi = DIM_RANGES[name]
            bar = self._slider_rect(i)
            active = i == self.dragging or (self.response is not None and self.response[0] == i)
            self._text(f"{LABELS[name]:>15s}", (x, bar.y - 3), (255, 255, 255) if active else (210, 210, 220))
            pg.draw.rect(self.screen, (55, 55, 65), bar, border_radius=4)
            u = (self.motion[i] - lo) / (hi - lo) if hi > lo else 0.0
            if lo < 0 < hi:
                center = bar.x + bar.width // 2
                pg.draw.line(self.screen, (90, 90, 100), (center, bar.y), (center, bar.bottom), 1)
            knob_x = int(bar.x + u * bar.width)
            pg.draw.circle(self.screen, (255, 210, 90) if active else (90, 190, 255), (knob_x, bar.centery), 7)
            self._text(f"{self.motion[i]:+.2f}", (bar.right + 12, bar.y - 3), (180, 180, 190))
            # Static per-dimension response (extreme vs neutral, face crop).
            resp = float(self.dim_response[i])
            rx = bar.right + 62
            ok = resp >= RESPONSE_THRESHOLD
            width = int(40 * min(1.0, resp / 0.02))
            pg.draw.rect(self.screen, (45, 45, 55), pg.Rect(rx, bar.y + 2, 40, 8))
            pg.draw.rect(self.screen, (90, 200, 120) if ok else (230, 110, 80), pg.Rect(rx, bar.y + 2, max(1, width), 8))
            self._text(f"{resp * 1000:5.1f}", (rx + 46, bar.y - 2), (150, 190, 150) if ok else (230, 130, 100), self.font_small)

        if self.show_help:
            help_text = [
                "drag slider: direct, replay pauses (edit mode)",
                "right-drag preview: camera orbit   wheel: distance",
                "left-drag preview: head yaw / pitch",
                "Space play/pause replay   Left/Right step frame",
                "F face crop 1x/2x/3x   C target/pred   D diff",
                "R reset   1-5 presets   V velocity   T 30/60 fps",
                "S screenshot   H help   Q quit",
            ]
            y = self.slider_top + len(SLIDER_ORDER) * self.slider_height + 14
            for line in help_text:
                self._text(line, (x, y), (130, 130, 145))
                y += 18
        pg.display.flip()

    def save_screenshot(self) -> None:
        out = Path(self.args.out or "tmp/viewer.png")
        out.parent.mkdir(parents=True, exist_ok=True)
        self.pg.image.save(self.screen, str(out))
        self.status = f"saved {out}"

    # -- main loops ------------------------------------------------------
    def _frame(self, dt: float) -> bool:
        t0 = time.perf_counter()
        running = self.handle_events()
        self.update_motion(dt)
        self.draw()
        self._push(self._frames, time.perf_counter() - t0)
        self.ms_frame = 1000.0 * float(np.mean(self._frames))
        self.ms_render = 1000.0 * float(np.mean(self._renders))
        return running

    def bench(self, frames: int) -> dict:
        """Uncapped render loop with every slider moving; prints timings."""
        results = {}
        for label, drag in (("free", False), ("slider_drag", True)):
            self._frames.clear()
            self._renders.clear()
            start = time.perf_counter()
            for index in range(frames):
                phase = index / 30.0
                for i, name in enumerate(DIM_NAMES):
                    lo, hi = DIM_RANGES[name]
                    self.motion[i] = lo + (hi - lo) * (0.5 + 0.5 * np.sin(phase + i))
                if drag:
                    self._touch(index // 20 % NUM_DIMS)
                else:
                    self.active_until = 0.0
                self._frame(1.0 / 60.0)
            elapsed = time.perf_counter() - start
            results[label] = {
                "fps": round(frames / elapsed, 1),
                "ms_frame": round(1000.0 * float(np.mean(self._frames[5:])), 2),
                "ms_model_upload": round(1000.0 * float(np.mean(self._renders[5:])), 2),
            }
        results["resolution"] = self.resolution
        results["window"] = [self.args.width, self.args.height]
        results["headless"] = bool(self.args.headless)
        results["device"] = str(self.renderer.device)
        return results

    def run(self) -> int:
        if self.args.bench:
            print(json.dumps(self.bench(int(self.args.bench)), indent=2))
            self.pg.quit()
            return 0
        if self.args.headless:
            for _ in range(3):
                self._frame(1.0 / self.target_fps)
            self.save_screenshot()
            return 0
        running = True
        dt = 1.0 / self.target_fps
        while running:
            running = self._frame(dt)
            # Fixed-rate loop: sleep to the frame cap, measure the real period.
            dt = self.clock.tick(self.target_fps) / 1000.0
            self._push(self._periods, dt)
            self.fps = 1.0 / max(float(np.mean(self._periods)), 1e-6)
        if self.ipad is not None:
            self.ipad.stop()
        self.pg.quit()
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NRU real-time viewer")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="float student checkpoint")
    source.add_argument(
        "--int8",
        type=Path,
        help="int8 directory or int8.npz (PyTorch integer simulation)",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--width", type=int, default=1400)
    parser.add_argument("--height", type=int, default=820)
    parser.add_argument("--fps", type=int, choices=[30, 60], default=60, help="render loop rate")
    parser.add_argument("--face-box", type=str, default=None, help="x0,y0,x1,y1 normalised face region")
    parser.add_argument("--ipad", choices=["off", "livelink", "ifacialmocap"], default="off")
    parser.add_argument("--ipad-port", type=int, default=None)
    parser.add_argument("--ipad-smooth", type=float, default=0.5, help="EMA factor for iPad face dims (1 = off)")
    parser.add_argument("--replay", type=Path, default=None, help="clip directory or params.npz")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--bench", type=int, default=0, help="run N uncapped frames and print timings")
    parser.add_argument("--out", type=Path, default=None)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return Viewer(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
