"""Viewer interaction tests (SDL dummy driver, scripted events)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "runs" / "a2p_512_final" / "best.pth"
CLIP = ROOT / "data" / "pool512" / "combo_test" / "combo_000012"

pytestmark = pytest.mark.skipif(
    not (CHECKPOINT.is_file() and CLIP.is_dir()), reason="needs a trained checkpoint and a clip"
)


def make_viewer(replay: bool = False):
    import torch

    from nru.viewer import Viewer, build_parser

    argv = ["--checkpoint", str(CHECKPOINT), "--headless"]
    argv += ["--device", "cuda" if torch.cuda.is_available() else "cpu"]
    if replay:
        argv += ["--replay", str(CLIP)]
    viewer = Viewer(build_parser().parse_args(argv))
    viewer.pg.event.clear()
    return viewer


def post(viewer, kind, **attrs):
    viewer.pg.event.post(viewer.pg.event.Event(kind, **attrs))


def test_right_drag_is_relative_and_continuous():
    viewer = make_viewer()
    pg = viewer.pg
    rect = viewer.preview_rect
    # Press far from the centre: an absolute mapping would jump to ~(+0.9, +0.9).
    press = (rect.x + int(rect.width * 0.95), rect.y + int(rect.height * 0.05))
    post(viewer, pg.MOUSEBUTTONDOWN, pos=press, button=3)
    viewer._frame(1 / 60)
    assert viewer.motion[15] == 0.0 and viewer.motion[16] == 0.0

    history = []
    for _ in range(40):
        post(viewer, pg.MOUSEMOTION, pos=press, rel=(-3, 2), buttons=(0, 0, 1))
        viewer._frame(1 / 60)
        history.append(viewer.motion[[15, 16]].copy())
    history = np.asarray(history)
    steps = np.abs(np.diff(history, axis=0))
    step_x = 3 / (rect.width / 2)
    step_y = 2 / (rect.height / 2)
    assert np.allclose(steps[:, 0], step_x, atol=1e-5)
    assert np.allclose(steps[:, 1], step_y, atol=1e-5)
    assert history[-1, 0] < 0 and history[-1, 1] < 0

    post(viewer, pg.MOUSEBUTTONUP, pos=press, button=3)
    post(viewer, pg.MOUSEMOTION, pos=press, rel=(50, 50), buttons=(0, 0, 0))
    viewer._frame(1 / 60)
    assert np.allclose(viewer.motion[[15, 16]], history[-1])
    viewer.pg.quit()


def test_replay_does_not_overwrite_sliders_in_edit_mode():
    viewer = make_viewer(replay=True)
    pg = viewer.pg
    for _ in range(5):
        viewer._frame(1 / 24)
    assert viewer.replay_playing and viewer.replay_index > 0
    assert np.allclose(viewer.motion, viewer.replay_motion[viewer.replay_index])
    assert viewer.target_psnr is not None  # target frame was found for A/B

    dim = 10  # smile
    bar = viewer._slider_rect(dim)
    post(viewer, pg.MOUSEBUTTONDOWN, pos=(bar.right, bar.centery), button=1)
    viewer._frame(1 / 24)
    assert not viewer.replay_playing and viewer.edited
    assert viewer.motion[dim] == pytest.approx(1.0)
    frozen = viewer.motion.copy()
    for _ in range(10):
        viewer._frame(1 / 24)
    assert np.allclose(viewer.motion, frozen)  # replay no longer writes the sliders
    assert viewer.target_psnr is None  # an edited pose has no matching target

    post(viewer, pg.MOUSEBUTTONUP, pos=(bar.right, bar.centery), button=1)
    post(viewer, pg.KEYDOWN, key=pg.K_SPACE)
    viewer._frame(1 / 24)
    viewer._frame(1 / 24)
    assert viewer.replay_playing and not viewer.edited
    assert np.allclose(viewer.motion, viewer.replay_motion[viewer.replay_index])
    viewer.pg.quit()


def test_every_slider_takes_effect_on_the_next_frame():
    from nru.motion import DIM_NAMES, DIM_RANGES, NUM_DIMS

    viewer = make_viewer()
    pg = viewer.pg
    neutral = viewer.renderer.render_batch(np.zeros((1, NUM_DIMS), dtype=np.float32))["image"][0]
    for dim in range(NUM_DIMS):
        viewer.motion[:] = 0.0
        bar = viewer._slider_rect(dim)
        post(viewer, pg.MOUSEBUTTONDOWN, pos=(bar.right, bar.centery), button=1)
        viewer._frame(1 / 60)
        hi = DIM_RANGES[DIM_NAMES[dim]][1]
        assert viewer.motion[dim] == pytest.approx(hi), DIM_NAMES[dim]  # no smoothing lag
        assert viewer.response is not None and viewer.response[0] == dim
        current = viewer.renderer.render_batch(viewer.motion[None])["image"][0]
        assert float((current - neutral).abs().max()) > 0.0, DIM_NAMES[dim]
        assert viewer.response[1] > 0.0, DIM_NAMES[dim]
        post(viewer, pg.MOUSEBUTTONUP, pos=(bar.right, bar.centery), button=1)
        viewer._frame(1 / 60)
    viewer.pg.quit()


def test_zoom_and_views_render():
    viewer = make_viewer(replay=True)
    pg = viewer.pg
    for key in (pg.K_f, pg.K_c, pg.K_f, pg.K_d, pg.K_f, pg.K_c):
        post(viewer, pg.KEYDOWN, key=key)
        viewer._frame(1 / 24)
    assert viewer.zoom_index == 0 and viewer.view == "target"
    viewer.pg.quit()
