"""M3.3 片段 / iPad 包 / WebSocket 消息的快速测试。"""

from __future__ import annotations

import json

import numpy as np

from sru.rig import clips, ipad
from sru.rig.motion import DIM_INDEX, NUM_DIMS


def test_parse_livelink_packet():
    payload = {
        "Timestamp": 12.5,
        "FaceBlendShape.JawOpen": 0.7,
        "FaceBlendShape.MouthSmileLeft": 1.0,
        "FaceBlendShape.MouthSmileRight": 1.0,
        "HeadYaw": 15.0,
        "HeadPitch": -10.0,
        "HeadRoll": 5.0,
    }
    packet = ipad.parse_livelink(payload)
    motion = packet.motion()
    assert packet.source == "livelink"
    assert motion.shape == (NUM_DIMS,)
    assert motion[DIM_INDEX["mouth_open"]] == np.float32(0.7)
    assert motion[DIM_INDEX["mouth_smile"]] == np.float32(1.0)
    assert abs(float(motion[DIM_INDEX["head_yaw"]]) - 0.5) < 1e-6
    assert abs(float(motion[DIM_INDEX["head_pitch"]]) + 0.5) < 1e-6


def test_parse_ifacialmocap_packet():
    text = ("jawOpen-60.0|mouthSmile_L-100.0|mouthSmile_R-100.0|"
            "eyeBlinkLeft-50.0|= head#10.0,5.0,2.0,0,0,0|")
    packet = ipad.parse_ifacialmocap(text)
    motion = packet.motion()
    assert packet.source == "ifacialmocap"
    assert abs(float(motion[DIM_INDEX["mouth_open"]]) - 0.6) < 1e-6
    assert abs(float(motion[DIM_INDEX["mouth_smile"]]) - 1.0) < 1e-6
    assert abs(float(motion[DIM_INDEX["eye_blink_l"]]) - 0.5) < 1e-6


def test_clip_roundtrip_and_message(tmp_path):
    motion, fps = clips.builtin_clip("blink_talk")
    path = clips.write_clip(tmp_path / "x.motion.json", motion, fps, "x")
    read, fps2, meta = clips.read_clip(path)
    assert read.shape == motion.shape
    assert fps2 == fps
    assert meta["type"] == clips.CLIP_TYPE
    assert list(meta["dims"]) == list(clips.DIM_NAMES)
    message = json.loads(ipad.motion_message(read[0], fps2, 0, "clip"))
    assert len(message["motion"]) == NUM_DIMS
    assert message["dims"] == list(clips.DIM_NAMES)


def test_builtin_clips_are_valid():
    for name in clips.BUILTIN_CLIPS:
        motion, fps = clips.builtin_clip(name)
        assert motion.ndim == 2 and motion.shape[1] == NUM_DIMS
        assert np.isfinite(motion).all()
        assert motion.min() >= -1.0 and motion.max() <= 1.0
        assert fps > 0
