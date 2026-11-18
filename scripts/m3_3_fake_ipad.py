#!/usr/bin/env python
"""M3.3 simulated iPad sender: blink / mouth open / smile / head turn at 60 Hz.

The packets are the real app formats, not a bridge-specific JSON:

  --protocol ifacialmocap   official text format, UDP 49983
  --protocol livelink       Live Link Face native UDP v6, UDP 11111

The optional `sru_meta-<seq>,<sent_ms>` field is appended to iFacialMocap packets
only; the app ignores unknown fields, and the bridge uses it to measure latency
and loss.  `--drop-every` / `--reorder-every` inject faults on purpose so the
receiver's gap/reorder counters can be checked.

  python scripts/m3_3_fake_ipad.py --protocol ifacialmocap --seconds 8
  python scripts/m3_3_fake_ipad.py --protocol livelink --seconds 8
"""

from __future__ import annotations

import argparse
import json
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sru.ipad import ARKIT_52, LIVELINK_CURVES, LIVELINK_PACKET_VERSION


def segment_value(name: str, t: float, total: float):
    """Four 2-second segments, looping if `total` is longer."""
    phase = t % 8.0
    blink = 0.0
    open_ = 0.0
    smile = 0.0
    yaw = pitch = roll = 0.0
    if phase < 2.0:
        # two blinks
        blink = float((np.sin(2 * np.pi * 1.2 * phase) > 0.55))
    elif phase < 4.0:
        open_ = 0.5 + 0.5 * np.sin(2 * np.pi * 1.2 * (phase - 2.0))
    elif phase < 6.0:
        smile = 0.5 + 0.5 * np.sin(2 * np.pi * 1.0 * (phase - 4.0))
    else:
        angle = 25.0 * np.sin(2 * np.pi * 0.7 * (phase - 6.0))
        yaw, pitch, roll = angle, 8.0 * np.cos(2 * np.pi * 0.5 * (phase - 6.0)), 5.0
    return blink, open_, smile, yaw, pitch, roll


def ifacialmocap_packet(t: float, seq: int, sent_ms: float) -> bytes:
    blink, open_, smile, yaw, pitch, roll = segment_value("", t, 0.0)
    parts = [
        f"eyeBlink_L-{blink * 100:.1f}",
        f"eyeBlink_R-{blink * 100:.1f}",
        f"jawOpen-{open_ * 100:.1f}",
        f"mouthSmile_L-{smile * 100:.1f}",
        f"mouthSmile_R-{smile * 100:.1f}",
        f"mouthFunnel-{open_ * 25:.1f}",
        f"browInnerUp-{smile * 40:.1f}",
        f"=head#{pitch:.3f},{yaw:.3f},{roll:.3f},0,0,0",
        f"sru_meta-{seq},{sent_ms:.1f}",
    ]
    return ("|".join(parts) + "|").encode("utf-8")


def livelink_packet(t: float, seq: int) -> bytes:
    blink, open_, smile, yaw, pitch, roll = segment_value("", t, 0.0)
    values = np.zeros(len(LIVELINK_CURVES), dtype=">f4")
    for name, value in (("eyeBlinkLeft", blink), ("eyeBlinkRight", blink),
                        ("jawOpen", open_),
                        ("mouthSmileLeft", smile), ("mouthSmileRight", smile),
                        ("browInnerUp", 0.6 * smile)):
        values[ARKIT_52.index(name)] = value
    values[52], values[53], values[54] = yaw, pitch, roll
    device = b"sru-fake-ipad"
    subject = b"SRU"
    header = struct.pack(">Bi", LIVELINK_PACKET_VERSION, len(device)) + device
    header += struct.pack(">i", len(subject)) + subject
    header += struct.pack(">IfII", seq, 0.0, 60, 1)
    return header + bytes([len(LIVELINK_CURVES)]) + values.tobytes()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M3.3 fake iPad sender")
    ap.add_argument("--protocol", choices=("ifacialmocap", "livelink"), default="ifacialmocap")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--drop-every", type=int, default=0,
                    help="drop every Nth packet (0 = none)")
    ap.add_argument("--reorder-every", type=int, default=0,
                    help="swap every Nth packet with the next one (0 = none)")
    ap.add_argument("--log", type=Path, default=None,
                    help="write {seq, sent_ms} for each sent packet")
    args = ap.parse_args(argv)
    port = args.port or (49983 if args.protocol == "ifacialmocap" else 11111)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    log = []
    t0 = time.perf_counter()
    seq = 0
    held = None
    sent = 0
    while True:
        now = time.perf_counter()
        elapsed = now - t0
        if elapsed >= args.seconds:
            break
        sent_ms = time.time() * 1000.0
        if args.protocol == "ifacialmocap":
            data = ifacialmocap_packet(elapsed, seq, sent_ms)
        else:
            data = livelink_packet(elapsed, seq)
        drop = args.drop_every > 0 and seq > 0 and seq % args.drop_every == 0
        reorder = args.reorder_every > 0 and seq > 0 and seq % args.reorder_every == 0
        if reorder:
            if held is None:
                held = data
            else:
                sock.sendto(data, (args.host, port))
                sock.sendto(held, (args.host, port))
                log.extend([{"seq": seq, "sent_ms": sent_ms},
                            {"seq": seq - 1, "sent_ms": sent_ms}])
                held = None
                sent += 2
        elif not drop:
            sock.sendto(data, (args.host, port))
            log.append({"seq": seq, "sent_ms": sent_ms})
            sent += 1
        seq += 1
        target = t0 + seq / args.fps
        delay = target - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
    if held is not None:
        sock.sendto(held, (args.host, port))
    sock.close()
    print(f"sent {sent} packets ({seq} generated) to {args.host}:{port} "
          f"protocol={args.protocol}")
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text(json.dumps({"sent": log, "generated": seq}, indent=2),
                            encoding="utf-8")
        print("wrote", args.log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
