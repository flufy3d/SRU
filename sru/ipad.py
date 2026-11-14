"""iPad face-capture receivers for SRU.

Supports:
- iFacialMocap v1/v2 text protocol, default UDP port 49983. Format documented at
  https://www.ifacialmocap.com/for-developer/ (accessed 2026-11-14):
  `name-value|...|= head#ex,ey,ez,px,py,pz|rightEye#...|leftEye#...|`,
  parameters 0–100 (divided by 100 here), angles in degrees.
- Live Link Face: this bridge accepts JSON whose field names are the CSV export
  columns (`FaceBlendShape.*`, `HeadYaw/Pitch/Roll`). Live Link Face's real-time
  UDP framing is not publicly documented, so this JSON framing is bridge-defined
  and marked "待真机校准" in docs/results/m3_3_clip_playback.md.

Both are converted to Motion State v0 (18 dims). The camera dims are supplied
by the runtime UI, not by the iPad. M3.3 adds a WebSocket broadcaster so the
viewer can be driven with `?ws=<port>`.
"""

from __future__ import annotations

import argparse
import json
import socket
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import numpy as np

from .motion import ARKIT_52, arkit_to_motion

LIVELINK_PORT = 11111
IFACIALMOCAP_PORT = 49983
IFACIALMOCAP_MAGIC = "iFacialMocap_sahuasouryya9218sauhuiayeta91555dy3719"


_ARKIT_LOWER = {name.lower(): name for name in ARKIT_52}


def _arkit_key(name: str) -> str:
    """Normalise iFacialMocap/ARKit names to the 52 canonical names."""
    name = name.strip()
    if name in ARKIT_52:
        return name
    if name.lower() in _ARKIT_LOWER:
        return _ARKIT_LOWER[name.lower()]
    if name.endswith("_L"):
        candidate = name[:-2] + "Left"
        if candidate in ARKIT_52:
            return candidate
        if candidate.lower() in _ARKIT_LOWER:
            return _ARKIT_LOWER[candidate.lower()]
    if name.endswith("_R"):
        candidate = name[:-2] + "Right"
        if candidate in ARKIT_52:
            return candidate
        if candidate.lower() in _ARKIT_LOWER:
            return _ARKIT_LOWER[candidate.lower()]
    return name


@dataclass
class FacePacket:
    arkit: dict[str, float] = field(default_factory=dict)
    head_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    timestamp: float = field(default_factory=time.time)
    source: str = "unknown"

    def motion(self, camera: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
        return arkit_to_motion(self.arkit, head_deg=self.head_deg, camera=camera)


def parse_livelink(payload: Mapping) -> FacePacket:
    arkit: dict[str, float] = {}
    head = [0.0, 0.0, 0.0]
    for key, value in payload.items():
        name = str(key)
        if name.startswith("FaceBlendShape."):
            name = name[len("FaceBlendShape."):]
        name = _arkit_key(name)
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if name in ARKIT_52:
            arkit[name] = number
        elif name in ("HeadYaw", "HeadPitch", "HeadRoll"):
            head[("HeadYaw", "HeadPitch", "HeadRoll").index(name)] = number
    timestamp = float(payload.get("Timestamp", payload.get("Time", time.time())))
    return FacePacket(arkit=arkit, head_deg=tuple(head), timestamp=timestamp, source="livelink")


def parse_ifacialmocap(text: str) -> FacePacket:
    """Parse the pipe / dash format documented by iFacialMocap."""
    arkit: dict[str, float] = {}
    head = [0.0, 0.0, 0.0]
    timestamp = time.time()
    for part in text.split("|"):
        part = part.strip()
        if not part:
            continue
        if part.startswith("="):
            body = part[1:]
            if "#" not in body:
                continue
            kind, values = body.split("#", 1)
            nums = []
            for v in values.split(","):
                try:
                    nums.append(float(v))
                except ValueError:
                    nums.append(0.0)
            if kind.strip() == "head" and len(nums) >= 3:
                # iFacialMocap sends Euler X, Y, Z. Map to our (yaw, pitch, roll).
                head = [nums[1], nums[0], nums[2]]
            continue
        if "-" not in part:
            continue
        name, value = part.rsplit("-", 1)
        try:
            number = float(value)
        except ValueError:
            continue
        name = _arkit_key(name)
        if name in ARKIT_52:
            arkit[name] = number / 100.0
    return FacePacket(arkit=arkit, head_deg=tuple(head), timestamp=timestamp, source="ifacialmocap")


def parse_packet(data: bytes, protocol: str = "auto") -> FacePacket:
    text = data.decode("utf-8", errors="replace").strip()
    if protocol == "auto":
        protocol = "livelink" if text.startswith("{") else "ifacialmocap"
    if protocol == "livelink":
        return parse_livelink(json.loads(text))
    return parse_ifacialmocap(text)


class UDPFaceReceiver:
    """Background UDP receiver that keeps the latest packet."""

    def __init__(self, port: int, protocol: str = "auto", host: str = "0.0.0.0"):
        self.port = port
        self.protocol = protocol
        self.host = host
        self._latest: FacePacket | None = None
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.packet_count = 0
        self.last_error: str | None = None

    def start(self) -> "UDPFaceReceiver":
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.port))
        sock.settimeout(0.25)
        self._sock = sock
        self._thread = threading.Thread(target=self._loop, name="sru-ipad", daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                data, _addr = self._sock.recvfrom(65535)
                packet = parse_packet(data, self.protocol)
                with self._lock:
                    self._latest = packet
                    self.packet_count += 1
            except socket.timeout:
                continue
            except Exception as exc:  # noqa: BLE001
                self.last_error = repr(exc)
        try:
            self._sock.close()
        except OSError:
            pass

    def latest(self) -> FacePacket | None:
        with self._lock:
            return self._latest

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


def _test_sender(port: int, protocol: str, seconds: float) -> None:
    """Send synthetic packets so the receiver path can be tested without an iPad."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    t0 = time.time()
    n = 0
    while time.time() - t0 < seconds:
        t = time.time() - t0
        smile = 0.5 + 0.5 * np.sin(t * 2.0)
        open_ = 0.5 + 0.5 * np.sin(t * 1.3)
        if protocol == "livelink":
            payload = {
                "Timestamp": time.time(),
                "FaceBlendShape.MouthSmileLeft": smile,
                "FaceBlendShape.MouthSmileRight": smile,
                "FaceBlendShape.JawOpen": open_,
                "HeadYaw": 10.0 * np.sin(t),
                "HeadPitch": 5.0 * np.cos(t),
                "HeadRoll": 3.0 * np.sin(t * 0.7),
            }
            data = json.dumps(payload).encode("utf-8")
        else:
            data = (
                f"mouthSmile_L-{smile*100:.1f}|mouthSmile_R-{smile*100:.1f}|"
                f"jawOpen-{open_*100:.1f}|= "  # iFacialMocap inserts a space in "= head"
                f"head#{5*np.cos(t):.2f},{10*np.sin(t):.2f},{3*np.sin(t*0.7):.2f},0,0,0|"
            ).encode("utf-8")
        sock.sendto(data, ("127.0.0.1", port))
        n += 1
        time.sleep(1 / 60)
    sock.close()
    print(f"sent {n} packets to 127.0.0.1:{port}")


# --------------------------------------------------------------------------- #
# M3.3：本地 WebSocket 桥（固定帧率广播 Motion State）
# --------------------------------------------------------------------------- #


def motion_message(motion, fps: float, frame: int, source: str = "bridge") -> str:
    """查看器入口接受的最小消息：{"motion": [18]}，附带帧号/来源便于调试。"""
    from .motion import DIM_NAMES

    return json.dumps({
        "type": "motion-state-v0",
        "version": "0.1.0",
        "fps": float(fps),
        "frame": int(frame),
        "source": source,
        "dims": list(DIM_NAMES),
        "motion": [round(float(x), 6) for x in np.asarray(motion).reshape(-1)],
    }, ensure_ascii=False)


class MotionBroadcaster:
    """最小 WebSocket 广播端；查看器用 `?ws=8765` 连接。"""

    def __init__(self, host: str = "127.0.0.1", port: int = 8765):
        from websockets.sync.server import serve

        self.host = host
        self.port = int(port)
        self.clients = set()
        self._lock = threading.Lock()
        self._server = serve(self._handler, host, self.port)
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        name="sru-ws-bridge", daemon=True)
        self.sent = 0

    def _handler(self, websocket) -> None:
        with self._lock:
            self.clients.add(websocket)
        try:
            for _ in websocket:
                pass
        except Exception:  # noqa: BLE001
            pass
        finally:
            with self._lock:
                self.clients.discard(websocket)

    def start(self) -> "MotionBroadcaster":
        self._thread.start()
        return self

    def broadcast(self, text: str) -> int:
        with self._lock:
            clients = list(self.clients)
        dead = []
        for ws in clients:
            try:
                ws.send(text)
                self.sent += 1
            except Exception:  # noqa: BLE001
                dead.append(ws)
        if dead:
            with self._lock:
                for ws in dead:
                    self.clients.discard(ws)
        return len(clients) - len(dead)

    def stop(self) -> None:
        try:
            self._server.shutdown()
        except Exception:  # noqa: BLE001
            pass


def run_bridge(args) -> int:
    """片段回放 / iPad UDP -> WebSocket 广播。"""
    from .clips import clip_argument
    from .motion import NUM_DIMS

    broadcaster = MotionBroadcaster(args.ws_host, args.ws_port).start()
    print(f"websocket ws://{args.ws_host}:{args.ws_port} (viewer: ?ws={args.ws_port})",
          flush=True)
    camera = (0.0, 0.0, 0.0) if args.camera is None else tuple(float(x) for x in args.camera)

    if args.source == "clip":
        motion, fps, meta = clip_argument(args.clip)
        frames = motion.shape[0]
        print(f"clip {args.clip}: {frames} frames @ {fps:g} fps", flush=True)
        period = 1.0 / fps
        t_end = time.time() + args.seconds if args.seconds > 0 else None
        frame = 0
        t0 = time.time()
        while True:
            now = time.time()
            if t_end is not None and now >= t_end:
                break
            motion_now = motion[frame % frames]
            # 相机三维由运行时提供，不来自片段时可以覆盖
            if args.camera is not None:
                motion_now = np.asarray(motion_now, dtype=np.float32).copy()
                motion_now[15:18] = camera
            clients = broadcaster.broadcast(motion_message(motion_now, fps, frame, "clip"))
            if args.print:
                print(f"{frame:5d} clients={clients} {np.round(motion_now[:15], 3).tolist()}",
                      flush=True)
            frame += 1
            delay = t0 + frame * period - time.time()
            if delay > 0:
                time.sleep(delay)
        print(f"broadcast {broadcaster.sent} messages, {frame} frames", flush=True)
        broadcaster.stop()
        return 0

    receiver = UDPFaceReceiver(args.udp_port, args.protocol).start()
    print(f"udp:{args.udp_port} ({args.protocol}) -> websocket", flush=True)
    fps = float(args.fps)
    period = 1.0 / fps
    t_end = time.time() + args.seconds if args.seconds > 0 else None
    frame = 0
    last_packet = None
    t0 = time.time()
    try:
        while t_end is None or time.time() < t_end:
            packet = receiver.latest()
            if packet is not None and packet is not last_packet:
                last_packet = packet
                motion_now = packet.motion(camera=camera)
                clients = broadcaster.broadcast(motion_message(motion_now, fps, frame, packet.source))
                if args.print:
                    print(f"{frame:5d} clients={clients} {np.round(motion_now[:15], 3).tolist()}",
                          flush=True)
                frame += 1
            delay = t0 + frame * period - time.time()
            if delay > 0:
                time.sleep(delay)
    except KeyboardInterrupt:
        pass
    finally:
        receiver.stop()
        broadcaster.stop()
    print(f"packets {receiver.packet_count}, broadcast {broadcaster.sent} messages", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SRU iPad face capture receiver")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--protocol", choices=["auto", "livelink", "ifacialmocap"], default="auto")
    parser.add_argument("--seconds", type=float, default=0.0,
                        help="桥运行秒数，0 = 一直运行")
    parser.add_argument("--test-sender", action="store_true", help="send synthetic packets to localhost")
    parser.add_argument("--replay", type=Path, help="replay a Live Link Face CSV")
    # M3.3 桥
    parser.add_argument("--source", choices=["clip", "udp"], default="clip")
    parser.add_argument("--clip", default="look_around",
                        help="内置片段名或 JSON 路径")
    parser.add_argument("--ws-host", default="127.0.0.1")
    parser.add_argument("--ws-port", type=int, default=8765)
    parser.add_argument("--udp-port", type=int, default=None)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--camera", type=float, nargs=3, default=None)
    parser.add_argument("--print", action="store_true", help="打印每帧参数")
    args = parser.parse_args(argv)

    if args.replay:
        from .motion import read_arkit_csv

        motions, meta = read_arkit_csv(args.replay)
        print(f"replayed {len(motions)} frames from {args.replay} ({meta['fps']} fps)")
        for i, motion in enumerate(motions[: int(args.seconds * meta["fps"])]):
            print(i, np.round(motion[:15], 3).tolist())
        return 0

    if args.test_sender:
        protocol = "livelink" if args.protocol == "auto" else args.protocol
        port = args.port or (LIVELINK_PORT if protocol == "livelink" else IFACIALMOCAP_PORT)
        _test_sender(port, protocol, args.seconds or 3.0)
        return 0

    if args.source == "udp":
        protocol = "livelink" if args.protocol == "auto" else args.protocol
        args.udp_port = args.udp_port or args.port or (
            LIVELINK_PORT if protocol == "livelink" else IFACIALMOCAP_PORT)
    if args.source == "clip" or args.ws_port >= 0:
        return run_bridge(args)

    protocol = "livelink" if args.protocol == "auto" else args.protocol
    port = args.port or (LIVELINK_PORT if protocol == "livelink" else IFACIALMOCAP_PORT)
    receiver = UDPFaceReceiver(port, protocol).start()
    print(f"listening on udp:{port} ({protocol}); Ctrl+C to stop")
    last_count = 0
    try:
        t_end = time.time() + args.seconds
        while time.time() < t_end:
            packet = receiver.latest()
            if packet is not None and receiver.packet_count != last_count:
                last_count = receiver.packet_count
                print(f"{receiver.packet_count:5d} {packet.source:14s} {np.round(packet.motion()[:15], 3).tolist()}")
            time.sleep(1 / 30)
    except KeyboardInterrupt:
        pass
    finally:
        receiver.stop()
    print(f"received {receiver.packet_count} packets; error={receiver.last_error}")
    return 0 if receiver.packet_count > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
