"""iPad face-capture receivers for SRU.

Supports four wire formats:

- **iFacialMocap v1/v2** text protocol, default UDP port 49983. Format documented at
  https://www.ifacialmocap.com/for-developer/ (accessed 2026-11-18):
  `name-value|...|=head#ex,ey,ez,px,py,pz|rightEye#...|leftEye#...|`,
  parameters 0–100 (divided by 100 here), angles in degrees.  The v2 variant
  introduced with app 1.1.8 uses `&` instead of `-` between name and value.
- **Live Link Face native UDP (ARKit)** (Epic's iOS app, TrueDepth), default port 11111.
  Packet version 6, big-endian:
  `u8 version | i32 device_id_len | device_id | i32 subject_len | subject |
    u32 frame | f32 subframe | u32 fps_num | u32 fps_den | u8 count |
    f32 count*4` (61 floats: 52 ARKit blendshapes + head yaw/pitch/roll +
  six eye angles).  Layout transcribed from the public Unreal Engine source
  reference and the `aelzeiny/Animoji` deserializer:
  https://github.com/aelzeiny/Animoji/blob/main/livelink.py (accessed 2026-11-18),
  which cites `AppleARKitLiveLinkSource.cpp`.  No packet-order guessing.
- **Live Link Face MetaHuman realtime UDP** (Live Link Face 1.5+ / UE 5.6+,
  including non-TrueDepth devices such as iPad Air 4), default port 11111.
  Packet version 1, little-endian:
  `u16 version (=1) | u16 device_id_len | device_id | u32 frame | f32 subframe |
    u32 fps_num | u32 fps_den | u16 count (251) | u16[count] (0..65535 -> 0..1) |
    f32[6] head pose (yaw, -roll, -pitch in deg + 3 translation cm)`.
  Control-curve indices follow `EpicGames/MetaHuman-DNA-Calibration`
  `data/mh4/dna_files/Ada.dna` (accessed 2026-11-28) and were verified live
  against an iPad Air 4 on 2026-11-28.
- **Live Link Face JSON** (bridge-defined, kept for the M3.3 tests): field names
  are the CSV export columns (`FaceBlendShape.*`, `HeadYaw/Pitch/Roll`).

All are converted to Motion State v0 (18 dims). The camera dims are supplied
by the runtime UI, not by the iPad. M3.3 adds a WebSocket broadcaster so the
viewer can be driven with `?ws=<port>`.
"""

from __future__ import annotations

import argparse
import json
import socket
import struct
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

# Live Link Face packet version and the 61-curve order (52 ARKit + 9 pose
# curves).  Source: aelzeiny/Animoji `livelink.py`, which follows
# `AppleARKitLiveLinkSource.cpp` (UE 5).
LIVELINK_PACKET_VERSION = 6
LIVELINK_MH_PACKET_VERSION = 1
LIVELINK_CURVES: tuple[str, ...] = ARKIT_52 + (
    "HeadYaw", "HeadPitch", "HeadRoll",
    "LeftEyeYaw", "LeftEyePitch", "LeftEyeRoll",
    "RightEyeYaw", "RightEyePitch", "RightEyeRoll",
)

# Live Link Face 1.5+ (UE 5.6+ MetaHuman realtime animation, e.g. non-TrueDepth
# iPad Air 4) streams a little-endian v1 UDP packet with 251 uint16 RigLogic
# `CTRL_expressions.*` weights + 6 float32 head pose values (3 Euler deg + 3 cm).
# Indices match EpicGames/MetaHuman-DNA-Calibration `data/mh4/dna_files/Ada.dna`
# (verified against live iPad Air 4 packets 2026-11-28).
_MH_IDX = {
    "browDownL": 0, "browDownR": 1,
    "browRaiseInL": 4, "browRaiseInR": 5,
    "browRaiseOuterL": 6, "browRaiseOuterR": 7,
    "eyeBlinkL": 10, "eyeBlinkR": 11,
    "eyeLookUpL": 30, "eyeLookUpR": 31,
    "eyeLookDownL": 32, "eyeLookDownR": 33,
    "eyeLookLeftL": 34, "eyeLookLeftR": 35,
    "eyeLookRightL": 36, "eyeLookRightR": 37,
    "mouthCornerPullL": 77, "mouthCornerPullR": 78,
    "mouthCornerDepressL": 85, "mouthCornerDepressR": 86,
    "mouthLipsPurseUL": 91, "mouthLipsPurseUR": 92,
    "mouthLipsPurseDL": 93, "mouthLipsPurseDR": 94,
    "mouthFunnelUL": 99, "mouthFunnelUR": 100,
    "mouthFunnelDL": 101, "mouthFunnelDR": 102,
    "mouthLipsTogetherUL": 103, "mouthLipsTogetherUR": 104,
    "mouthLipsTogetherDL": 105, "mouthLipsTogetherDR": 106,
    "jawOpen": 191,
}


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
    seq: int | None = None
    sent_ms: float | None = None
    received_ms: float = field(default_factory=lambda: time.time() * 1000.0)

    def motion(self, camera: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
        return arkit_to_motion(self.arkit, head_deg=self.head_deg, camera=camera)


def _parse_meta(text: str) -> tuple[int | None, float | None]:
    """Optional bridge metadata `sru_meta-<seq>,<sent_ms>` (ignored by the app)."""
    for token in text.replace("&", "-").split("|"):
        token = token.strip().lstrip("?")
        if token.startswith("sru_meta"):
            try:
                _name, value = token.rsplit("-", 1)
                seq_text, sent_text = value.split(",")[:2]
                return int(seq_text), float(sent_text)
            except (ValueError, IndexError):
                return None, None
    return None, None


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
    seq = payload.get("Seq", payload.get("seq"))
    sent = payload.get("SentMs", payload.get("sent_ms"))
    return FacePacket(arkit=arkit, head_deg=tuple(head), timestamp=timestamp, source="livelink",
                      seq=int(seq) if seq is not None else None,
                      sent_ms=float(sent) if sent is not None else None)


def parse_livelink_udp(data: bytes) -> FacePacket:
    """Parse Epic Live Link Face's native UDP packet (version 6, big-endian).

    Raises ValueError on a truncated / unknown packet instead of returning a
    half-filled frame, so the bridge can count malformed packets.
    """
    offset = 0

    def unpack(fmt: str):
        nonlocal offset
        size = struct.calcsize(">" + fmt)
        if offset + size > len(data):
            raise ValueError("truncated Live Link packet")
        values = struct.unpack_from(">" + fmt, data, offset)
        offset += size
        return values

    (version,) = unpack("B")
    if version != LIVELINK_PACKET_VERSION:
        raise ValueError(f"unsupported Live Link packet version {version}")
    (device_len,) = unpack("i")
    if not 0 <= device_len <= 4096 or offset + device_len > len(data):
        raise ValueError("bad device id length")
    offset += device_len
    (subject_len,) = unpack("i")
    if not 0 <= subject_len <= 4096 or offset + subject_len > len(data):
        raise ValueError("bad subject length")
    offset += subject_len
    frame_number, _subframe, _fps_num, _fps_den = unpack("IfII")
    (count,) = unpack("B")
    if count not in (52, 61):
        raise ValueError(f"unexpected Live Link curve count {count}")
    if offset + count * 4 > len(data):
        raise ValueError("truncated Live Link curve array")
    values = np.frombuffer(data, dtype=">f4", count=count, offset=offset)
    curve = {name: float(values[i]) for i, name in enumerate(LIVELINK_CURVES[:count])}

    arkit = {name: curve[name] for name in ARKIT_52 if name in curve}
    head = (curve.get("HeadYaw", 0.0), curve.get("HeadPitch", 0.0), curve.get("HeadRoll", 0.0))
    return FacePacket(arkit=arkit, head_deg=head, timestamp=time.time(), source="livelink-udp",
                      seq=int(frame_number))


def parse_livelink_mh_udp(data: bytes) -> FacePacket:
    """Parse Live Link Face 1.5+ MetaHuman realtime UDP packet (v1, little-endian).

    Layout:
      u16 version (=1) | u16 device_id_len | device_id |
      u32 frame | f32 subframe | u32 fps_num | u32 fps_den |
      u16 count (251) | u16[count] (0..65535 -> 0..1) |
      f32[6] head pose (3 Euler deg + 3 translation cm; optional).
    """
    if len(data) < 4:
        raise ValueError("truncated Live Link MetaHuman packet")
    version, device_len = struct.unpack_from("<HH", data, 0)
    if version != LIVELINK_MH_PACKET_VERSION:
        raise ValueError(f"unsupported Live Link MetaHuman version {version}")
    offset = 4 + device_len
    if not 0 <= device_len <= 4096 or offset + 18 > len(data):
        raise ValueError("bad MetaHuman device id length or truncated header")
    frame_number, _subframe, _fps_num, _fps_den, count = struct.unpack_from("<IfIIH", data, offset)
    offset += 18
    if count < 192 or offset + count * 2 > len(data):
        raise ValueError(f"unexpected Live Link MetaHuman curve count {count}")
    vals = np.frombuffer(data, dtype="<u2", count=count, offset=offset).astype(np.float64) / 65535.0
    offset += count * 2

    v = lambda name: float(vals[_MH_IDX[name]])  # noqa: E731
    arkit = {
        "browDownLeft": v("browDownL"),
        "browDownRight": v("browDownR"),
        "browInnerUp": 0.5 * (v("browRaiseInL") + v("browRaiseInR")),
        "browOuterUpLeft": v("browRaiseOuterL"),
        "browOuterUpRight": v("browRaiseOuterR"),
        "eyeBlinkLeft": v("eyeBlinkL"),
        "eyeBlinkRight": v("eyeBlinkR"),
        "eyeLookUpLeft": v("eyeLookUpL"),
        "eyeLookUpRight": v("eyeLookUpR"),
        "eyeLookDownLeft": v("eyeLookDownL"),
        "eyeLookDownRight": v("eyeLookDownR"),
        "eyeLookOutLeft": v("eyeLookLeftL"),
        "eyeLookInRight": v("eyeLookLeftR"),
        "eyeLookInLeft": v("eyeLookRightL"),
        "eyeLookOutRight": v("eyeLookRightR"),
        "mouthSmileLeft": v("mouthCornerPullL"),
        "mouthSmileRight": v("mouthCornerPullR"),
        "mouthFrownLeft": v("mouthCornerDepressL"),
        "mouthFrownRight": v("mouthCornerDepressR"),
        "mouthPucker": 0.25 * (v("mouthLipsPurseUL") + v("mouthLipsPurseUR")
                               + v("mouthLipsPurseDL") + v("mouthLipsPurseDR")),
        "mouthFunnel": 0.25 * (v("mouthFunnelUL") + v("mouthFunnelUR")
                               + v("mouthFunnelDL") + v("mouthFunnelDR")),
        "mouthClose": 0.25 * (v("mouthLipsTogetherUL") + v("mouthLipsTogetherUR")
                              + v("mouthLipsTogetherDL") + v("mouthLipsTogetherDR")),
        "jawOpen": v("jawOpen"),
    }
    head = (0.0, 0.0, 0.0)
    if offset + 24 <= len(data):
        pose = struct.unpack_from("<6f", data, offset)
        # Live iPad Air 4 empirical check (2026-11-28):
        # pose[0]=yaw, pose[1]=-roll, pose[2]=-pitch (deg) -> (yaw, pitch, roll)
        head = (float(pose[0]), -float(pose[2]), -float(pose[1]))
    return FacePacket(arkit=arkit, head_deg=head, timestamp=time.time(), source="livelink-mh",
                      seq=int(frame_number))


def parse_ifacialmocap(text: str) -> FacePacket:
    """Parse the pipe / dash format documented by iFacialMocap.

    Handles both the v1/v2 `name-value` and the Facemotion3d `name&value`
    separators and strips the optional leading `?` seen in the official
    sample.  `sru_meta-<seq>,<sent_ms>` is a bridge-only extension used by the
    fake sender for latency / loss measurements; the app never sends it.
    """
    arkit: dict[str, float] = {}
    head = [0.0, 0.0, 0.0]
    timestamp = time.time()
    for part in text.split("|"):
        part = part.strip()
        if not part:
            continue
        if part.startswith("="):
            body = part[1:].strip()
            if "#" not in body:
                continue
            kind, raw = body.split("#", 1)
            nums = []
            for v in raw.replace("&", ",").split(","):
                try:
                    nums.append(float(v))
                except ValueError:
                    nums.append(0.0)
            if kind.strip() == "head" and len(nums) >= 3:
                # iFacialMocap sends Euler X, Y, Z. Map to our (yaw, pitch, roll).
                head = [nums[1], nums[0], nums[2]]
            continue
        token = part.lstrip("?")
        if "&" in token and ("-" not in token or token.index("&") < token.index("-")):
            name, value = token.rsplit("&", 1)
        elif "-" in token:
            name, value = token.rsplit("-", 1)
        else:
            continue
        try:
            number = float(value)
        except ValueError:
            continue
        name = _arkit_key(name)
        if name in ARKIT_52:
            arkit[name] = number / 100.0
    seq, sent_ms = _parse_meta(text)
    return FacePacket(arkit=arkit, head_deg=tuple(head), timestamp=timestamp,
                      source="ifacialmocap", seq=seq, sent_ms=sent_ms)


def parse_packet(data: bytes, protocol: str = "auto") -> FacePacket:
    if protocol == "auto":
        if data[:1] == bytes([LIVELINK_PACKET_VERSION]):
            protocol = "livelink"
        elif len(data) >= 4 and data[:2] == b"\x01\x00":
            protocol = "livelink-mh"
        else:
            text = data.decode("utf-8", errors="replace").strip()
            protocol = "livelink-json" if text.startswith("{") else "ifacialmocap"
    if protocol == "livelink":
        return parse_livelink_udp(data)
    if protocol == "livelink-mh":
        return parse_livelink_mh_udp(data)
    text = data.decode("utf-8", errors="replace").strip()
    if protocol == "livelink-json":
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
        self.seq_gaps = 0
        self.reordered = 0
        self._last_seq: int | None = None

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
                    if packet.seq is not None and self._last_seq is not None:
                        if packet.seq > self._last_seq + 1:
                            self.seq_gaps += int(packet.seq - self._last_seq - 1)
                        elif packet.seq <= self._last_seq:
                            self.reordered += 1
                    if packet.seq is not None and (self._last_seq is None
                                                   or packet.seq > self._last_seq):
                        self._last_seq = packet.seq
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
        if protocol == "livelink-json":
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
        elif protocol == "livelink":
            values = np.zeros(len(LIVELINK_CURVES), dtype=">f4")
            values[ARKIT_52.index("mouthSmileLeft")] = smile
            values[ARKIT_52.index("mouthSmileRight")] = smile
            values[ARKIT_52.index("jawOpen")] = open_
            values[52] = 10.0 * np.sin(t)
            values[53] = 5.0 * np.cos(t)
            values[54] = 3.0 * np.sin(t * 0.7)
            ident = b"sru-test".decode()
            hdr = struct.pack(">Bi", LIVELINK_PACKET_VERSION, len(ident)) + ident.encode()
            hdr += struct.pack(">i", 5) + b"SRU00"
            hdr += struct.pack(">IfII", n, 0.0, 60, 1)
            data = hdr + bytes([len(LIVELINK_CURVES)]) + values.tobytes()
        else:
            seq = n
            data = (
                f"mouthSmile_L-{smile*100:.1f}|mouthSmile_R-{smile*100:.1f}|"
                f"jawOpen-{open_*100:.1f}|= head#"  # iFacialMocap inserts a space in "= head"
                f"{5*np.cos(t):.2f},{10*np.sin(t):.2f},{3*np.sin(t*0.7):.2f},0,0,0|"
                f"sru_meta-{seq},{time.time()*1000.0:.1f}|"
            ).encode("utf-8")
        sock.sendto(data, ("127.0.0.1", port))
        n += 1
        time.sleep(1 / 60)
    sock.close()
    print(f"sent {n} packets to 127.0.0.1:{port}")


# --------------------------------------------------------------------------- #
# M3.3：本地 WebSocket 桥（固定帧率广播 Motion State）
# --------------------------------------------------------------------------- #


def motion_message(motion, fps: float, frame: int, source: str = "bridge",
                   seq: int | None = None, sent_ms: float | None = None) -> str:
    """查看器入口接受的最小消息：{"motion": [18]}，附带帧号/来源便于调试。"""
    from .motion import DIM_NAMES

    payload = {
        "type": "motion-state-v0",
        "version": "0.1.0",
        "fps": float(fps),
        "frame": int(frame),
        "source": source,
        "dims": list(DIM_NAMES),
        "motion": [round(float(x), 6) for x in np.asarray(motion).reshape(-1)],
    }
    if seq is not None:
        payload["seq"] = int(seq)
    if sent_ms is not None:
        payload["sent_ms"] = float(sent_ms)
    return json.dumps(payload, ensure_ascii=False)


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
    next_t = time.time()
    recorded: list[np.ndarray] = []
    try:
        while t_end is None or time.time() < t_end:
            now = time.time()
            packet = receiver.latest()
            if packet is not None and packet is not last_packet and now >= next_t:
                last_packet = packet
                motion_now = packet.motion(camera=camera)
                clients = broadcaster.broadcast(
                    motion_message(motion_now, fps, frame, packet.source,
                                   seq=packet.seq, sent_ms=packet.sent_ms))
                recorded.append(np.asarray(motion_now, dtype=np.float32).copy())
                if args.print:
                    print(f"{frame:5d} clients={clients} seq={packet.seq} "
                          f"{np.round(motion_now[:15], 3).tolist()}",
                          flush=True)
                frame += 1
                next_t += period
                if next_t < now - period:
                    next_t = now + period
            delay = next_t - time.time()
            if delay > 0:
                time.sleep(min(delay, 0.01))
    except KeyboardInterrupt:
        pass
    finally:
        receiver.stop()
        broadcaster.stop()
    if args.record and recorded:
        from .clips import write_clip
        write_clip(args.record, np.stack(recorded), fps=fps, name="ipad_record")
        print(f"recorded {len(recorded)} frames -> {args.record}", flush=True)
    print(f"packets {receiver.packet_count}, broadcast {broadcaster.sent} messages, "
          f"udp_seq_gaps {receiver.seq_gaps}, udp_reordered {receiver.reordered}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SRU iPad face capture receiver")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--protocol",
                        choices=["auto", "livelink", "livelink-mh", "livelink-json", "ifacialmocap"],
                        default="auto")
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
    parser.add_argument("--record", type=Path, default=None,
                        help="把 UDP 源收到的 Motion State 序列写成片段 JSON")
    args = parser.parse_args(argv)

    if args.replay:
        from .motion import read_arkit_csv

        motions, meta = read_arkit_csv(args.replay)
        print(f"replayed {len(motions)} frames from {args.replay} ({meta['fps']} fps)")
        for i, motion in enumerate(motions[: int(args.seconds * meta["fps"])]):
            print(i, np.round(motion[:15], 3).tolist())
        return 0

    if args.test_sender:
        protocol = "livelink-json" if args.protocol == "auto" else args.protocol
        port = args.port or (LIVELINK_PORT if protocol in ("livelink", "livelink-json")
                             else IFACIALMOCAP_PORT)
        _test_sender(port, protocol, args.seconds or 3.0)
        return 0

    if args.source == "udp":
        args.udp_port = args.udp_port or args.port or (
            IFACIALMOCAP_PORT if args.protocol == "ifacialmocap" else LIVELINK_PORT)
    if args.source == "clip" or args.ws_port >= 0:
        return run_bridge(args)

    protocol = "livelink-json" if args.protocol == "auto" else args.protocol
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
