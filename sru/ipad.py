"""iPad face-capture receivers for SRU.

Supports:
- Unreal Live Link Face: UDP JSON, default port 11111.
- iFacialMocap: UDP text protocol, default port 49983.

Both are converted to Motion State v0 (18 dims). The camera dims are supplied
by the runtime UI, not by the iPad.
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SRU iPad face capture receiver")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--protocol", choices=["auto", "livelink", "ifacialmocap"], default="auto")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--test-sender", action="store_true", help="send synthetic packets to localhost")
    parser.add_argument("--replay", type=Path, help="replay a Live Link Face CSV")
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
        _test_sender(port, protocol, args.seconds)
        return 0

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
