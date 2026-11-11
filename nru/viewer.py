"""Real-time viewer with 18 sliders and iPad face-capture input.

Usage:
    python -m nru.viewer --checkpoint runs/.../best.pth
    python -m nru.viewer --checkpoint ... --ipad livelink
    python -m nru.viewer --checkpoint ... --replay data/.../params.npz
    python -m nru.viewer --checkpoint ... --headless --out tmp/viewer.png
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from .motion import DIM_NAMES, DIM_RANGES, NUM_DIMS, clamp_motion
from .runtime import NeuralRenderer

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


class Viewer:
    def __init__(self, args):
        import os

        if args.headless:
            os.environ["SDL_VIDEODRIVER"] = "dummy"
        import pygame

        self.pg = pygame
        pygame.init()
        self.screen = pygame.display.set_mode((args.width, args.height))
        pygame.display.set_caption("NRU — Neural Rendering Unit")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 14)
        self.font_big = pygame.font.SysFont("consolas", 20, bold=True)
        self.args = args
        self.renderer = NeuralRenderer(args.checkpoint, device=args.device, resolution=args.resolution)
        self.motion = np.zeros(NUM_DIMS, dtype=np.float32)
        self.smooth = self.motion.copy()
        self.dragging: int | None = None
        self.preview_rect = pygame.Rect(20, 20, args.height - 60, args.height - 60)
        self.sidebar_x = self.preview_rect.right + 30
        self.slider_top = 90
        self.slider_height = 26
        self.slider_bar_x = self.sidebar_x + 170
        self.slider_bar_w = max(160, args.width - self.slider_bar_x - 100)
        self.fps = 0.0
        self.frame_times: list[float] = []
        self.paused = False
        self.replay_index = 0
        self.replay_motion = None
        self.ipad = None
        self.ipad_camera = np.zeros(3, dtype=np.float32)
        self.status = ""

        if args.replay:
            data = np.load(args.replay)
            self.replay_motion = clamp_motion(np.asarray(data["motion"], dtype=np.float32))
            self.status = f"replay {args.replay.name}: {len(self.replay_motion)} frames"

        if args.ipad != "off":
            from .ipad import IFACIALMOCAP_PORT, LIVELINK_PORT, UDPFaceReceiver

            port = args.ipad_port or (LIVELINK_PORT if args.ipad == "livelink" else IFACIALMOCAP_PORT)
            protocol = "livelink" if args.ipad == "livelink" else "ifacialmocap"
            self.ipad = UDPFaceReceiver(port, protocol).start()
            self.status = f"iPad {protocol} on udp:{port}"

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
                if event.key in (pg.K_ESCAPE, pg.K_q):
                    return False
                if event.key == pg.K_r:
                    self.motion[:] = 0.0
                elif event.key == pg.K_s:
                    self.save_screenshot()
                elif event.key == pg.K_SPACE:
                    self.paused = not self.paused
                elif event.key in (pg.K_1, pg.K_2, pg.K_3, pg.K_4, pg.K_5):
                    self.apply_preset(int(event.key - pg.K_1))
            if event.type == pg.MOUSEBUTTONDOWN:
                mx, my = event.pos
                if event.button == 1:
                    for i in SLIDER_ORDER:
                        rect = self._slider_rect(i)
                        if rect.inflate(0, 12).collidepoint(mx, my):
                            self.dragging = i
                            self.motion[i] = self._slider_value_from_mouse(i, mx)
                            break
                elif event.button == 3 and self.preview_rect.collidepoint(mx, my):
                    # Right drag orbits the camera.
                    self.motion[15] = float(np.clip((mx - self.preview_rect.centerx) / (self.preview_rect.width / 2), -1, 1))
                    self.motion[16] = float(np.clip((self.preview_rect.centery - my) / (self.preview_rect.height / 2), -1, 1))
            if event.type == pg.MOUSEBUTTONUP and event.button == 1:
                self.dragging = None
            if event.type == pg.MOUSEMOTION and self.dragging is not None:
                self.motion[self.dragging] = self._slider_value_from_mouse(self.dragging, event.pos[0])
            if event.type == pg.MOUSEWHEEL:
                if self.preview_rect.collidepoint(pg.mouse.get_pos()):
                    self.motion[17] = float(np.clip(self.motion[17] + event.y * 0.05, -1, 1))
        return True

    def apply_preset(self, index: int) -> None:
        self.motion[:] = 0.0
        if index == 0:  # smile
            self.motion[10] = 1.0
        elif index == 1:  # blink L
            self.motion[3] = 1.0
        elif index == 2:  # look right
            self.motion[5] = 1.0
        elif index == 3:  # surprise
            self.motion[7] = 1.0
            self.motion[9] = 0.8
        elif index == 4:  # camera right
            self.motion[15] = 1.0

    # -- update ----------------------------------------------------------
    def update_motion(self) -> None:
        if self.replay_motion is not None and not self.paused:
            self.motion[:] = self.replay_motion[self.replay_index % len(self.replay_motion)]
            self.replay_index += 1
        if self.ipad is not None:
            packet = self.ipad.latest()
            if packet is not None:
                face = packet.motion(camera=tuple(self.ipad_camera))
                self.motion[:15] = face[:15]
        self.smooth += 0.5 * (self.motion - self.smooth)
        self.smooth[:] = clamp_motion(self.smooth)

    def draw(self) -> None:
        pg = self.pg
        self.screen.fill((24, 24, 28))
        result = self.renderer.render(self.smooth)
        image = (result["image"] * 255).astype(np.uint8)
        h, w = image.shape[:2]
        surface = pg.surfarray.make_surface(np.transpose(image, (1, 0, 2)))
        # Aspect-preserving fit.
        scale = min(self.preview_rect.width / w, self.preview_rect.height / h)
        size = (max(1, int(w * scale)), max(1, int(h * scale)))
        scaled = pg.transform.smoothscale(surface, size)
        px = self.preview_rect.centerx - size[0] // 2
        py = self.preview_rect.centery - size[1] // 2
        self.screen.blit(scaled, (px, py))
        pg.draw.rect(self.screen, (60, 60, 70), self.preview_rect, 1)

        title = self.font_big.render("NRU viewer", True, (235, 235, 240))
        self.screen.blit(title, (self.sidebar_x, 20))
        info = self.font.render(f"{self.fps:5.1f} fps   {self.renderer.device}   {self.status}", True, (160, 160, 175))
        self.screen.blit(info, (self.sidebar_x, 48))

        for i in SLIDER_ORDER:
            lo, hi = DIM_RANGES[DIM_NAMES[i]]
            rect = self._slider_rect(i)
            label = self.font.render(f"{LABELS[DIM_NAMES[i]]:>15s}", True, (210, 210, 220))
            self.screen.blit(label, (self.sidebar_x, rect.y - 3))
            pg.draw.rect(self.screen, (55, 55, 65), rect, border_radius=4)
            u = (self.smooth[i] - lo) / (hi - lo) if hi > lo else 0.0
            if lo < 0 < hi:
                center = rect.x + rect.width // 2
                pg.draw.line(self.screen, (90, 90, 100), (center, rect.y), (center, rect.bottom), 1)
                x = int(center + (u - 0.5) * rect.width)
            else:
                x = int(rect.x + u * rect.width)
            pg.draw.circle(self.screen, (90, 190, 255), (x, rect.centery), 7)
            value = self.font.render(f"{self.smooth[i]:+.2f}", True, (180, 180, 190))
            self.screen.blit(value, (rect.right + 12, rect.y - 3))

        help_text = [
            "drag sliders / right-drag preview",
            "wheel: camera distance",
            "R reset   S screenshot   1-5 presets",
            "Space pause replay   Q quit",
        ]
        y = self.slider_top + len(SLIDER_ORDER) * self.slider_height + 18
        for line in help_text:
            self.screen.blit(self.font.render(line, True, (130, 130, 145)), (self.sidebar_x, y))
            y += 20
        pg.display.flip()

    def save_screenshot(self) -> None:
        out = Path(self.args.out or "tmp/viewer.png")
        out.parent.mkdir(parents=True, exist_ok=True)
        self.pg.image.save(self.screen, str(out))
        self.status = f"saved {out}"

    def run(self) -> int:
        if self.args.headless:
            for _ in range(3):
                self.update_motion()
                self.draw()
            self.save_screenshot()
            return 0
        running = True
        while running:
            t0 = time.perf_counter()
            running = self.handle_events()
            self.update_motion()
            self.draw()
            dt = time.perf_counter() - t0
            self.frame_times.append(dt)
            if len(self.frame_times) > 30:
                self.frame_times.pop(0)
            self.fps = 1.0 / max(np.mean(self.frame_times), 1e-6)
            self.clock.tick(60)
        if self.ipad is not None:
            self.ipad.stop()
        self.pg.quit()
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NRU real-time viewer")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--width", type=int, default=1400)
    parser.add_argument("--height", type=int, default=820)
    parser.add_argument("--ipad", choices=["off", "livelink", "ifacialmocap"], default="off")
    parser.add_argument("--ipad-port", type=int, default=None)
    parser.add_argument("--replay", type=Path, default=None)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return Viewer(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
