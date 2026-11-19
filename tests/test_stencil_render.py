import numpy as np

from sru.core import golden, quantize
from sru.asset.format import SruAsset, read_sru, write_sru
from sru.asset.stencil import (
    WEIGHT_ONE, apply_stencils_float, build_stencils,
)
from sru.scene.raster import Camera, look_at


def grid_case(n=4):
    v = np.array([[float(i), float(j), 0.0] for j in range(n) for i in range(n)])
    q = []
    for j in range(n - 1):
        for i in range(n - 1):
            q.append([j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i])
    return v, np.asarray(q, dtype=np.int64)


def make_arrays(st):
    weights = st.row_template_weights if hasattr(st, "row_template_weights") else st.stencil_weights
    return (st.patch_neighbors, st.patch_row_template, st.patch_row_local, weights)


def test_integer_stencil_matches_float_within_one_ulp():
    v, q = grid_case(4)
    st = build_stencils(v, q)
    ctrl_q = np.rint(v * (1 << 12)).astype(np.int64)
    idx, w, _ = golden.build_stencil_terms(*make_arrays(st))
    C_int = golden.apply_stencils(ctrl_q, idx, w, frac_bits=14)
    C_float = apply_stencils_float(v, st)
    assert np.max(np.abs(C_int - np.rint(C_float.reshape(-1, 16, 3) * (1 << 12)))) <= 2


def test_shared_edge_controls_bit_identical():
    v, q = grid_case(4)
    st = build_stencils(v, q)
    ctrl_q = np.rint(v * (1 << 12)).astype(np.int64)
    idx, w, _ = golden.build_stencil_terms(*make_arrays(st))
    C = golden.apply_stencils(ctrl_q, idx, w, frac_bits=14)
    # 4x4 网格：每个 patch 4x4，右邻居在 x+1
    n = 4
    for j in range(n - 1):
        for i in range(n - 2):
            p1 = j * (n - 1) + i
            p2 = j * (n - 1) + i + 1
            assert np.array_equal(C[p1, 3], C[p2, 0])
            assert np.array_equal(C[p1, 15], C[p2, 12])
            assert np.array_equal(C[p1, 7], C[p2, 4])
            assert np.array_equal(C[p1, 11], C[p2, 8])


def test_row_weights_sum_to_power_of_two():
    v, q = grid_case(4)
    st = build_stencils(v, q)
    for w in st.row_template_weights:
        assert int(np.sum(w)) == WEIGHT_ONE


def test_golden_render_stencil_matches_direct(tmp_path):
    v, q = grid_case(4)
    st = build_stencils(v, q)
    ctrl_q = np.rint(v * (1 << 12)).astype(np.int64)
    P = st.num_patches
    asset = SruAsset(
        control_points=ctrl_q,
        patch_indices=np.zeros((0, 4, 4), dtype=np.int64),
        patch_basis=np.zeros(P, dtype=np.int8),
        patch_material=np.zeros(P, dtype=np.int32),
        patch_double_sided=np.ones(P, dtype=np.uint8),
        patch_flip=np.zeros(P, dtype=np.uint8),
        patch_texture_slot=np.full(P, -1, dtype=np.int32),
        patch_max_displacement=np.zeros(P, dtype=np.int32),
        materials=[{"category": "test", "color": [200, 200, 200]}],
        metadata={"source": "synthetic"},
        stencil_mode=True,
        patch_neighbors=st.patch_neighbors,
        patch_row_template=st.patch_row_template,
        patch_row_local=st.patch_row_local,
        stencil_weights=st.row_template_weights,
        stencil_frac_bits=14,
    )
    path = tmp_path / "stencil.sru"
    write_sru(path, asset)
    a2 = read_sru(path)
    assert a2.stencil_mode
    assert a2.num_patches == P

    idx, w, _ = golden.build_stencil_terms(*make_arrays(a2))
    C = golden.apply_stencils(np.asarray(a2.control_points, np.int64), idx, w, 14)

    cam = Camera(width=120, height=80, view=look_at((0, 0, 3), (0, 0, 0)))
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    f1 = golden.render_stencil(
        np.asarray(a2.control_points, np.int64), a2.patch_neighbors,
        a2.patch_row_template, a2.patch_row_local, a2.stencil_weights, cam_q,
        stencil_frac_bits=14)
    f2 = golden.render(C.reshape(P * 16, 3),
                       np.arange(P * 16, dtype=np.int64).reshape(P, 4, 4),
                       "bezier", cam_q)
    assert np.array_equal(f1.depth, f2.depth)
    assert np.array_equal(f1.gbuffer, f2.gbuffer)
    assert f1.stats["stencil_macs"] > 0
