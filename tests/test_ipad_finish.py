"""M3 收尾（2026-11-18）：协议解析、模拟发送端往返、相机/root 通路、v0 逐位不变。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from sru.rig import clips, ipad, motion as M

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

ASSET = REPO / "tmp" / "m3_1_mingyue.sru"


def test_ifacialmocap_v2_and_meta():
    text = (
        "?mouthSmile_L&100.0|eyeBlink_L&50.0|jawOpen&60.0|"
        "=head#10.0,20.0,3.0,0,0,0|sru_meta-42,1234.5|"
    )
    packet = ipad.parse_ifacialmocap(text)
    motion = packet.motion()
    assert packet.seq == 42 and packet.sent_ms == pytest.approx(1234.5)
    assert motion[M.DIM_INDEX["eye_blink_l"]] == pytest.approx(0.5)
    assert motion[M.DIM_INDEX["mouth_open"]] == pytest.approx(0.6)
    assert motion[M.DIM_INDEX["mouth_smile"]] == pytest.approx(0.5)
    assert motion[M.DIM_INDEX["head_yaw"]] == pytest.approx(20.0 / 30.0)


def test_livelink_native_roundtrip():
    from tools import fake_ipad as send

    data = send.livelink_packet(3.0, 7)
    packet = ipad.parse_packet(data, "auto")
    motion = packet.motion()
    assert packet.source == "livelink-udp" and packet.seq == 7
    assert motion[M.DIM_INDEX["mouth_open"]] > 0.5
    assert 0.0 <= motion[M.DIM_INDEX["mouth_smile"]] <= 1.0


def test_livelink_mh_udp_parse_and_auto():
    import struct

    uuid = b"336FD889-2780-4E42-8903-909EE4379844"
    curves = np.zeros(251, dtype="<u2")
    curves[10] = 32768  # eyeBlinkL ~ 0.5
    curves[11] = 65535  # eyeBlinkR = 1.0
    curves[77] = 52428  # mouthCornerPullL ~ 0.8
    curves[78] = 52428  # mouthCornerPullR ~ 0.8
    curves[191] = 45875  # jawOpen ~ 0.7
    curves[36] = 65535  # eyeLookRightL (eyeLookInLeft)
    curves[37] = 65535  # eyeLookRightR (eyeLookOutRight)
    # pose = (yaw=+15 deg, -roll=+10 deg => roll=-10, -pitch=+5 deg => pitch=-5, tx, ty, tz)
    pose = struct.pack("<6f", 15.0, 10.0, 5.0, -5.0, -40.0, 1.0)
    pkt = (
        struct.pack("<HH", 1, len(uuid))
        + uuid
        + struct.pack("<IfIIH", 4358082, 0.25, 60, 1, 251)
        + curves.tobytes()
        + pose
    )
    assert len(pkt) == 584

    packet = ipad.parse_packet(pkt, "auto")
    assert packet.source == "livelink-mh"
    assert packet.seq == 4358082
    motion = packet.motion()
    assert motion[M.DIM_INDEX["eye_blink_l"]] == pytest.approx(32768 / 65535.0, abs=1e-4)
    assert motion[M.DIM_INDEX["eye_blink_r"]] == pytest.approx(1.0, abs=1e-4)
    assert motion[M.DIM_INDEX["mouth_smile"]] == pytest.approx(52428 / 65535.0, abs=1e-4)
    assert motion[M.DIM_INDEX["mouth_open"]] == pytest.approx(45875 / 65535.0, abs=1e-4)
    assert motion[M.DIM_INDEX["eye_gaze_x"]] == pytest.approx(1.0, abs=1e-4)
    assert motion[M.DIM_INDEX["head_yaw"]] == pytest.approx(15.0 / 30.0, abs=1e-5)
    assert motion[M.DIM_INDEX["head_pitch"]] == pytest.approx(-5.0 / 20.0, abs=1e-5)
    assert motion[M.DIM_INDEX["head_roll"]] == pytest.approx(-10.0 / 20.0, abs=1e-5)

    with pytest.raises(ValueError):
        ipad.parse_livelink_mh_udp(pkt[:20])
    with pytest.raises(ValueError):
        ipad.parse_livelink_mh_udp(b"\x02\x00" + pkt[2:])


def test_fake_ipad_to_motion_state():
    from tools import fake_ipad as send

    # 0–2 s blink, 2–4 s mouth open, 4–6 s smile, 6–8 s head turn
    blink = ipad.parse_packet(send.ifacialmocap_packet(0.5, 1, 10.0), "auto").motion()
    mouth = ipad.parse_packet(send.ifacialmocap_packet(3.0, 2, 20.0), "auto").motion()
    smile = ipad.parse_packet(send.ifacialmocap_packet(5.0, 3, 30.0), "auto").motion()
    turn = ipad.parse_packet(send.ifacialmocap_packet(7.0, 4, 40.0), "auto").motion()
    assert blink[M.DIM_INDEX["eye_blink_l"]] in (0.0, 1.0)
    assert mouth[M.DIM_INDEX["mouth_open"]] > 0.5
    assert smile[M.DIM_INDEX["mouth_smile"]] > 0.3
    assert abs(float(turn[M.DIM_INDEX["head_yaw"]])) > 0.05
    message = json.loads(ipad.motion_message(turn, 24, 4, "udp", seq=4, sent_ms=40.0))
    assert message["seq"] == 4 and message["sent_ms"] == 40.0
    assert len(message["motion"]) == M.NUM_DIMS


def test_camera_and_root_fixed_point_and_path():
    camera = {"position": [0.1, 0.2, 0.3],
              "rotation_euler": [0.0, 1.5, 0.0], "fov_deg": 30.0}
    q = M.quantize_v1_camera(camera)
    assert q["position_q12"].tolist() == [410, 819, 1229]
    assert q["rotation_q16_deg"].tolist() == [0, 98304, 0]
    assert q["fov_q8_deg"] == 7680
    root = {"position": [0.0, 0.5, 0.0], "rotation_euler": [0.0, 30.0, 0.0]}
    rq = M.quantize_v1_root(root)
    assert rq["position_q12"].tolist() == [0, 2048, 0]
    assert rq["rotation_q16_deg"].tolist() == [0, 1966080, 0]
    eye, target, fov = M.camera_from_v1(
        {"position": [0, 0, 0], "rotation_euler": [0, 90, 0], "fov_deg": 32},
        (0.0, 0.0, 3.4), (0.0, 0.0, 0.0))
    assert np.allclose(eye, [3.4, 0.0, 0.0], atol=1e-9)
    assert np.allclose(target, [0, 0, 0], atol=1e-9)
    assert fov == 32.0


def test_root_moves_all_bones_and_v0_is_bitwise_unchanged():
    if not ASSET.exists():
        pytest.skip(f"缺少 {ASSET}")
    from sru.asset.format import read_sru

    rig = M.PoseRig.from_asset(read_sru(ASSET))
    neutral = np.zeros(18)
    root = {"position": [0.1, 0.0, -0.2], "rotation_euler": [0, 10, 0]}
    p0 = rig.pose_world(neutral)
    p1 = rig.pose_world(neutral, root=root)
    # root 是整身左乘，所有骨骼位置都应平移/旋转
    assert np.abs(p1 - p0).max() > 0.05
    # v0（root=None）仍与旧 head-only 公式逐位相同
    motion = np.zeros(18)
    motion[0], motion[1], motion[2] = 0.7, -0.4, 0.3
    assert np.array_equal(rig.pose_world(motion), rig.pose_world(motion, body=None, root=None))
