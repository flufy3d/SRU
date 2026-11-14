import numpy as np

from sru.asset.cage import CageUnit
from sru.asset.fit import bezier_samples, evaluate_unit, fit_unit
from sru.asset.stencil import apply_stencils_float, build_stencils


def synthetic_case(n=4, samples=6, noise=0.002):
    v = np.array([[i * 0.1, j * 0.1, 0.02 * np.sin(i * 0.8) * np.cos(j * 0.8)]
                  for j in range(n) for i in range(n)], dtype=np.float64)
    q = []
    for j in range(n - 1):
        for i in range(n - 1):
            q.append([j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i])
    q = np.asarray(q, dtype=np.int64)
    st = build_stencils(v, q)
    C = apply_stencils_float(v, st)
    B, _, _ = bezier_samples(samples)
    verts, tris = [], []
    off = 0
    for p in range(st.num_patches):
        g = (B @ C[p].reshape(16, 3)).reshape(samples, samples, 3)
        idx = np.arange(samples * samples).reshape(samples, samples) + off
        verts.append(g.reshape(-1, 3))
        for a in range(samples - 1):
            for b in range(samples - 1):
                tris.append([idx[a, b], idx[a, b + 1], idx[a + 1, b + 1]])
                tris.append([idx[a, b], idx[a + 1, b + 1], idx[a + 1, b]])
        off += samples * samples
    rng = np.random.default_rng(0)
    vp = v + rng.normal(scale=noise, size=v.shape)
    return CageUnit("synthetic", "test", "test", vp, q,
                    np.concatenate(verts), np.asarray(tris, dtype=np.int64))


def test_fit_reduces_forward_error():
    u = synthetic_case()
    before = evaluate_unit(u, u.vertices, n_samples=6, reverse_samples=300)
    P, after = fit_unit(u, n_samples=6, iterations=4)
    assert after["forward_median_mm"] < before["forward_median_mm"] * 0.9
    assert after["forward_median_mm"] < 0.6
    ev = evaluate_unit(u, P, n_samples=8, reverse_samples=500)
    assert np.isfinite(ev["forward_median_mm"])
    assert ev["reverse_median_mm"] > 0.0
    assert ev["patches"] == u.quads.shape[0]


def test_fit_leaves_unit_without_original_unchanged():
    u = synthetic_case()
    u.orig_vertices = np.zeros((0, 3))
    u.orig_tris = np.zeros((0, 3), dtype=np.int64)
    P, st = fit_unit(u)
    assert np.allclose(P, u.vertices)
    assert st.get("skipped")
