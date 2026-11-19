import numpy as np

from sru.rig import motion


def test_schema_is_frozen():
    assert motion.MOTION_VERSION == "0.1.0"
    assert motion.NUM_DIMS == 18
    assert motion.DIM_NAMES[0] == "head_yaw"
    assert motion.DIM_NAMES[-1] == "cam_distance"


def test_clamp_and_validate():
    m = motion.clamp_motion(np.full(18, 5.0, dtype=np.float32))
    motion.validate_motion(m[None])
    assert m.max() <= 1.0


def test_arkit_blink_maps_to_dim_3():
    m = motion.arkit_to_motion({"eyeBlinkLeft": 1.0})
    assert m[motion.DIM_NAMES.index("eye_blink_l")] == 1.0
