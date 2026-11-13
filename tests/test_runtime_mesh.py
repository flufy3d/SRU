"""Tests for the pure-PyTorch mesh rasterizer and the torch runtime wrapper."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nru.deploy.bench_mesh import synthetic_mesh
from nru.deploy.mesh_runtime import MeshRuntime
from nru.runtime_mesh import Rasterizer, compute_vertex_normals


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _cube() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Axis-aligned cube at z 1.5..2.0, xy -0.25..0.25, CCW outward."""
    verts = []
    for z in (1.5, 2.0):
        for y in (-0.25, 0.25):
            for x in (-0.25, 0.25):
                verts.append((x, y, z))
    v = torch.tensor(verts, dtype=torch.float32)
    f = torch.tensor([
        [0, 1, 3], [0, 3, 2],     # z=1.5 (front, toward camera? winding outward)
        [4, 6, 7], [4, 7, 5],     # z=2.0
        [0, 4, 5], [0, 5, 1],     # y=-0.25
        [2, 3, 7], [2, 7, 6],     # y=0.25
        [0, 2, 6], [0, 6, 4],     # x=-0.25
        [1, 5, 7], [1, 7, 3],     # x=0.25
    ], dtype=torch.long)
    uv = torch.rand(8, 2)
    part = torch.arange(12, dtype=torch.uint8)
    return v, f, uv, part


def _quad(z: float = 2.0, size: float = 0.5):
    v = torch.tensor([
        [-size, -size, z], [size, -size, z], [size, size, z], [-size, size, z],
    ], dtype=torch.float32)
    f = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.long)
    uv = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    part = torch.tensor([3, 3], dtype=torch.uint8)
    return v, f, uv, part


def _raster(device, res=64, **kwargs) -> Rasterizer:
    kwargs.setdefault("fx", float(res))
    kwargs.setdefault("fy", float(res))
    kwargs.setdefault("cx", res / 2.0)
    kwargs.setdefault("cy", res / 2.0)
    kwargs.setdefault("near", 0.05)
    kwargs.setdefault("far", 10.0)
    kwargs.setdefault("aa", 1)
    return Rasterizer(res, device=device, **kwargs)


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


# ---------------------------------------------------------------------------
# shapes / dtypes / background
# ---------------------------------------------------------------------------
def test_shapes_dtypes_ranges(device):
    v, f, uv, part = _cube()
    r = _raster(device, 48, aa=2)
    out = r(v.to(device), f.to(device), uv.to(device), part.to(device))
    assert set(out) == {"depth", "normal", "uv", "part", "alpha", "visibility"}
    assert out["depth"].shape == (1, 48, 48)
    assert out["normal"].shape == (3, 48, 48)
    assert out["uv"].shape == (2, 48, 48)
    assert out["part"].shape == (1, 48, 48)
    assert out["alpha"].shape == (1, 48, 48)
    assert out["visibility"].shape == (1, 48, 48)
    assert out["depth"].dtype == torch.float32
    assert out["part"].dtype == torch.uint8
    assert out["visibility"].dtype == torch.uint8
    alpha = _np(out["alpha"][0])
    depth = _np(out["depth"][0])
    assert alpha.min() >= 0.0 and alpha.max() <= 1.0
    assert depth.min() >= 0.0
    bg = alpha == 0
    assert np.all(depth[bg] == 0)
    assert np.all(_np(out["normal"])[:, bg] == 0)
    assert np.all(out["part"][0][bg].cpu().numpy() == 0)
    assert np.all(out["visibility"][0][bg].cpu().numpy() == 0)
    assert np.all(_np(out["normal"])[:, alpha > 0].min() > -1.01)


def test_empty_mesh(device):
    r = _raster(device, 32)
    v = torch.zeros((0, 3), device=device)
    f = torch.zeros((0, 3), dtype=torch.long, device=device)
    uv = torch.zeros((0, 2), device=device)
    part = torch.zeros((0,), dtype=torch.uint8, device=device)
    out = r(v, f, uv, part)
    for key, shape in (("depth", (1, 32, 32)), ("normal", (3, 32, 32)),
                       ("uv", (2, 32, 32)), ("part", (1, 32, 32)),
                       ("alpha", (1, 32, 32)), ("visibility", (1, 32, 32))):
        assert out[key].shape == shape
        assert out[key].abs().sum() == 0


def test_all_triangles_behind_camera(device):
    v = torch.tensor([[-0.1, -0.1, -1.0], [0.1, -0.1, -1.0], [0.0, 0.1, -1.0]], device=device)
    f = torch.tensor([[0, 1, 2]], device=device)
    uv = torch.zeros((3, 2), device=device)
    part = torch.tensor([1], dtype=torch.uint8, device=device)
    out = _raster(device, 32)(v, f, uv, part)
    assert out["alpha"].abs().sum() == 0


# ---------------------------------------------------------------------------
# z-buffer / perspective
# ---------------------------------------------------------------------------
def test_cube_zbuffer(device):
    v, f, uv, part = _cube()
    r = _raster(device, 64)
    out = r(v.to(device), f.to(device), uv.to(device), part.to(device))
    depth = out["depth"][0]
    assert abs(float(depth[32, 32]) - 1.5) < 1e-5
    assert float(out["alpha"][0, 32, 32]) == 1.0
    # front face part id is 0 or 1 (the two front triangles)
    assert int(out["part"][0, 32, 32]) in (0, 1)
    # a pixel outside the cube is background
    assert float(out["alpha"][0, 0, 0]) == 0.0


def test_occlusion(device):
    v, f, uv, part = _quad(z=2.0)
    v2 = v.clone()
    v2[:, 2] = 1.0
    f2 = f + 4
    part2 = torch.tensor([5, 5], dtype=torch.uint8)
    verts = torch.cat([v, v2], 0)
    faces = torch.cat([f, f2], 0)
    uvs = torch.cat([uv, uv], 0)
    parts = torch.cat([part, part2], 0)
    r = _raster(device, 64, aa=1)
    out = r(verts.to(device), faces.to(device), uvs.to(device), parts.to(device))
    assert abs(float(out["depth"][0, 32, 32]) - 1.0) < 1e-5
    assert int(out["part"][0, 32, 32]) == 5


def test_perspective_depth_and_uv(device):
    """Slanted triangle: compare depth/UV against the perspective formula."""
    v = torch.tensor([[-0.4, -0.3, 1.8], [0.5, -0.2, 2.4], [-0.1, 0.6, 2.1]])
    f = torch.tensor([[0, 1, 2]])
    uv = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]])
    part = torch.tensor([7], dtype=torch.uint8)
    res, fx, cx = 96, 96.0, 48.0
    r = Rasterizer(res, fx=fx, fy=fx, cx=cx, cy=cx, near=0.05, far=10.0, aa=1, device=device)
    out = r(v.to(device), f.to(device), uv.to(device), part.to(device))
    depth = _np(out["depth"][0])
    uvm = _np(out["uv"])
    # pick an interior pixel
    yy, xx = 40, 44
    p = np.array([xx + 0.5, yy + 0.5])
    s = _np(torch.stack([fx * v[:, 0] / v[:, 2] + cx,
                         cx - fx * v[:, 1] / v[:, 2]], -1))
    a, b, c = s[0], s[1], s[2]
    area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    w0 = ((c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0])) / area
    w1 = ((a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0])) / area
    w2 = 1.0 - w0 - w1
    assert min(w0, w1, w2) > 0.05
    iz = 1.0 / v[:, 2].numpy()
    expected_z = 1.0 / (w0 * iz[0] + w1 * iz[1] + w2 * iz[2])
    expected_uv = (w0 * uv[0].numpy() * iz[0] + w1 * uv[1].numpy() * iz[1]
                   + w2 * uv[2].numpy() * iz[2]) / (w0 * iz[0] + w1 * iz[1] + w2 * iz[2])
    assert abs(depth[yy, xx] - expected_z) < 2e-5
    assert np.abs(uvm[:, yy, xx] - expected_uv).max() < 2e-5


# ---------------------------------------------------------------------------
# attributes
# ---------------------------------------------------------------------------
def test_part_and_uv_interpolation(device):
    """Two side-by-side quads with different parts and a linear UV ramp."""
    v = torch.tensor([
        [-0.5, -0.5, 2.0], [0.0, -0.5, 2.0], [0.0, 0.5, 2.0], [-0.5, 0.5, 2.0],
        [0.0, -0.5, 2.0], [0.5, -0.5, 2.0], [0.5, 0.5, 2.0], [0.0, 0.5, 2.0],
    ], device=device)
    f = torch.tensor([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], device=device)
    uv = torch.tensor([
        [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0],
        [0.2, 0.1], [0.4, 0.1], [0.4, 0.3], [0.2, 0.3],
    ], device=device)
    part = torch.tensor([11, 11, 22, 22], dtype=torch.uint8, device=device)
    r = _raster(device, 64, aa=1)
    out = r(v, f, uv, part)
    m = out["part"][0]
    assert set(np.unique(_np(m))) == {0, 11, 22}
    assert m[32, 20].item() == 11
    assert m[32, 44].item() == 22
    # u at the left edge ~0.0, at x=0 (pixel 15.5) ~1.0
    assert abs(float(out["uv"][0, 32, 16]) - 0.0) < 0.05
    assert abs(float(out["uv"][0, 32, 30]) - 0.9) < 0.05
    # right quad has a small constant-ish uv window
    assert 0.15 < float(out["uv"][0, 32, 44]) < 0.45


def test_flat_and_smooth_normals(device):
    v, f, uv, part = _quad(z=2.0)
    # front-facing quad, normals toward the viewer (+Z)
    flat = torch.tensor([[[0.0, 0.0, 1.0]] * 3] * 2)
    r = _raster(device, 64)
    out = r(v.to(device), f.to(device), uv.to(device), part.to(device), flat.to(device))
    n = _np(out["normal"][:, 32, 32])
    assert np.allclose(n, [0, 0, 1], atol=1e-5)
    # computed normals default to smooth and face the viewer
    out2 = r(v.to(device), f.to(device), uv.to(device), part.to(device))
    n2 = _np(out2["normal"][:, 32, 32])
    assert n2[2] > 0.99


def test_normals_face_viewer_for_inverted_winding(device):
    """A CW-wound (mirrored) quad still yields +Z normals on the visible side."""
    v, f, uv, part = _quad(z=2.0)
    f_flipped = f[:, [0, 2, 1]]
    r = _raster(device, 64)
    out = r(v.to(device), f_flipped.to(device), uv.to(device), part.to(device))
    n = _np(out["normal"][:, 32, 32])
    assert n[2] > 0.99


def test_alpha_supersampling(device):
    v, f, uv, part = _quad(z=2.0, size=0.21)
    hard = _raster(device, 64, aa=1)(v.to(device), f.to(device), uv.to(device), part.to(device))
    soft = _raster(device, 64, aa=2)(v.to(device), f.to(device), uv.to(device), part.to(device))
    a1 = _np(hard["alpha"][0])
    a2 = _np(soft["alpha"][0])
    assert set(np.unique(a1)).issubset({0.0, 1.0})
    assert ((a2 > 0) & (a2 < 1)).sum() > 0
    # interior stays fully covered; coverage is close
    assert abs(float(a1.sum()) - float(a2.sum())) < 40.0
    assert np.allclose(_np(hard["visibility"][0]), (a1 >= 0.5).astype(np.uint8))


def test_batch_shapes(device):
    v, f, uv, part = _cube()
    vb = torch.stack([v, v + torch.tensor([0.1, 0.0, 0.0])]).to(device)
    uvb = torch.stack([uv, uv])
    pb = torch.stack([part, part])
    r = _raster(device, 32)
    out = r(vb, f.to(device), uvb.to(device), pb.to(device))
    assert out["depth"].shape == (2, 1, 32, 32)
    assert out["normal"].shape == (2, 3, 32, 32)
    assert out["part"].shape == (2, 1, 32, 32)


# ---------------------------------------------------------------------------
# clipping / differentiability
# ---------------------------------------------------------------------------
def test_near_plane_clipping(device):
    # triangle with one vertex behind the near plane, two in front
    v = torch.tensor([[-0.3, -0.2, 0.01], [0.4, -0.2, 2.0], [-0.1, 0.4, 2.2]], device=device)
    f = torch.tensor([[0, 1, 2]], device=device)
    uv = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.5, 1.0]], device=device)
    part = torch.tensor([4], dtype=torch.uint8, device=device)
    out = _raster(device, 64)(v, f, uv, part)
    assert torch.isfinite(out["depth"]).all()
    assert float(out["alpha"].sum()) > 0
    covered = out["alpha"][0] > 0
    assert float(out["depth"][0][covered].min()) >= 0.05 - 1e-5


def test_project_landmarks_gradient(device):
    v, _, _, _ = _cube()
    v = v.to(device).requires_grad_(True)
    r = _raster(device, 64)
    idx = torch.tensor([0, 3, 5], device=device)
    uv = r.project_landmarks(v, idx)
    assert uv.shape == (3, 2)
    uv.sum().backward()
    assert v.grad is not None and torch.isfinite(v.grad).all() and v.grad.abs().sum() > 0


def test_soft_silhouette_gradient(device):
    v, f, _, _ = _quad(z=2.0, size=0.35)
    v = v.to(device).requires_grad_(True)
    r = _raster(device, 64)
    mask = r.soft_silhouette(v, f.to(device), sigma_px=1.0)
    assert mask.shape == (1, 64, 64)
    assert 0.0 <= float(mask.min().detach()) and float(mask.max().detach()) <= 1.0
    assert float(mask.sum().detach()) > 0
    mask.sum().backward()
    assert v.grad is not None and v.grad.abs().sum() > 0


def test_empty_soft_silhouette(device):
    r = _raster(device, 32)
    v = torch.zeros((0, 3), device=device)
    f = torch.zeros((0, 3), dtype=torch.long, device=device)
    out = r.soft_silhouette(v, f)
    assert out.shape == (1, 32, 32) and out.abs().sum() == 0


def test_validation_rejects_bad_part(device):
    v, f, uv, _ = _quad()
    part = torch.tensor([300, 3], dtype=torch.long, device=device)
    with pytest.raises(ValueError):
        _raster(device, 32).forward(v.to(device), f.to(device), uv.to(device), part)


def test_disk_dtypes(device):
    v, f, uv, part = _quad()
    out = _raster(device, 32)(v.to(device), f.to(device), uv.to(device), part.to(device))
    disk = Rasterizer.to_disk(out)
    assert disk["depth"].dtype == torch.float16
    assert disk["normal"].dtype == torch.float16
    assert disk["uv"].dtype == torch.float16
    assert disk["alpha"].dtype == torch.float16
    assert disk["part"].dtype == torch.uint8
    assert disk["visibility"].dtype == torch.uint8


def test_from_camera_json(tmp_path, device):
    import json
    path = tmp_path / "camera.json"
    path.write_text(json.dumps({
        "resolution": [64, 64], "fx": 64.0, "fy": 64.0, "cx": 32.0, "cy": 32.0,
        "near": 0.05, "far": 10.0,
    }), encoding="utf-8")
    r = Rasterizer.from_camera_json(path, device=device)
    assert r.height == 64 and r.width == 64
    assert r.camera.fx == 64.0 and r.camera.cy == 32.0
    r2 = Rasterizer.from_camera_json(path, resolution=32, device=device)
    assert r2.height == 32 and r2.camera.fx == 32.0 and r2.camera.cy == 16.0


def test_batched_per_face_uv(device):
    v, f, uv, part = _cube()
    vb = torch.stack([v, v]).to(device)
    # (B,F,3,2) per-corner UVs and (B,F) parts
    uvb = torch.rand(2, f.shape[0], 3, 2, device=device)
    pb = torch.stack([part, part]).to(device)
    out = _raster(device, 32)(vb, f.to(device), uvb, pb)
    assert out["uv"].shape == (2, 2, 32, 32)


def test_blender_parity_if_available(device):
    """Optional D2 gate check against the saved Blender probe (tmp/ is local)."""
    from pathlib import Path
    import json
    root = Path(__file__).resolve().parents[1] / "tmp/b8d_parity/out/view_0000"
    probe = root / "mesh.npz"
    if not probe.exists():
        pytest.skip("Blender parity probe not present (run tmp/b8d_parity/render_control.py)")
    mesh = np.load(probe)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    r = Rasterizer(512, fx=meta["fx"], fy=meta["fy"], cx=meta["cx"], cy=meta["cy"],
                   near=meta["near"], far=meta["far"], aa=2, device=device)
    out = r(torch.from_numpy(mesh["vertices"]).to(device),
            torch.from_numpy(mesh["faces"]).to(device),
            torch.from_numpy(mesh["uvs"]).to(device),
            torch.from_numpy(mesh["part_ids"]).to(device),
            torch.from_numpy(mesh["normals"]).to(device))
    ref_alpha = np.load(root / "alpha.npy") > 0.5
    our_alpha = out["alpha"][0].detach().cpu().numpy() > 0.5
    iou = (ref_alpha & our_alpha).sum() / max((ref_alpha | our_alpha).sum(), 1)
    assert iou >= 0.99
    ref_depth = np.load(root / "depth.npy")
    ref_norm = np.load(root / "normal.npy")
    ref_uv = np.load(root / "uv.npy")
    ref_part = np.load(root / "part.npy")
    our_alpha = out["alpha"][0].detach().cpu().numpy()
    mask = (np.load(root / "alpha.npy") >= 0.999) & (our_alpha >= 0.999)
    # exclude 1-px discontinuity/seam bands (see docs/results/b8_runtime.md)
    h, w = ref_depth.shape
    dp = np.pad(ref_depth, 1, mode="edge")
    ds = np.stack([dp[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)])
    drange = ds.max(0) - ds.min(0)
    up = np.pad(ref_uv, ((0, 0), (1, 1), (1, 1)), mode="edge")
    us = np.stack([up[:, dy:dy + h, dx:dx + w].transpose(1, 2, 0)
                   for dy in range(3) for dx in range(3)])
    uvrange = np.abs(us - ref_uv.transpose(1, 2, 0)[None]).max(-1).max(0)
    npad = np.pad(ref_norm, ((0, 0), (1, 1), (1, 1)), mode="edge")
    ns = np.stack([npad[:, dy:dy + h, dx:dx + w].transpose(1, 2, 0)
                   for dy in range(3) for dx in range(3)])
    ndot = (ns * ref_norm.transpose(1, 2, 0)[None]).sum(-1).min(0)
    mask &= (drange < 5e-3) & (uvrange < 1.0 / 512) & (ndot > np.cos(np.radians(5.0)))
    assert mask.sum() > 50_000
    depth_err = np.abs(out["depth"][0].detach().cpu().numpy() - ref_depth)[mask]
    n = out["normal"].detach().cpu().numpy()
    cos = (n * ref_norm).sum(0) / np.maximum(
        np.linalg.norm(n, axis=0) * np.linalg.norm(ref_norm, axis=0), 1e-9)
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))[mask]
    uv_err = np.linalg.norm(out["uv"].detach().cpu().numpy() - ref_uv, axis=0)[mask] * 512
    part_bad = (out["part"][0].detach().cpu().numpy() != ref_part)[mask].mean()
    assert depth_err.mean() < 1e-3
    assert ang.mean() < 1.0
    assert uv_err.mean() < 0.5
    assert part_bad < 0.005



# ---------------------------------------------------------------------------
# runtime wrapper / benchmark smoke
# ---------------------------------------------------------------------------
def test_mesh_runtime_synthetic(device):
    mesh = synthetic_mesh(seed=3)
    rt = MeshRuntime(mesh, resolution=64, device=str(device), aa=1)
    out = rt.render()
    assert out["depth"].shape == (1, 64, 64)
    assert out["alpha"].sum() > 0
    disk = rt.buffers_numpy(out)
    assert disk["depth"].dtype == np.float16
    assert disk["alpha"].dtype == np.float16
    info = rt.describe()
    assert info["vertices"] == len(mesh["vertices"])
    assert info["faces"] == len(mesh["faces"])
    out2 = rt.render(recompute_normals=True)
    assert out2["normal"].shape == (3, 64, 64)


def test_mesh_runtime_blendshapes(device):
    mesh = synthetic_mesh(seed=4)
    n = len(mesh["vertices"])
    deltas = np.zeros((7, n, 3), dtype=np.float32)
    deltas[0, :, 0] = 0.01
    rt = MeshRuntime(mesh, resolution=64, device=str(device), aa=1, blendshapes={"deltas": deltas})
    a = rt.pose_world()
    b = rt.pose_world([1.0, 0, 0, 0, 0, 0, 0])
    assert torch.allclose(b - a, torch.tensor([0.01, 0.0, 0.0], device=b.device))
    out = rt.render([1.0, 0, 0, 0, 0, 0, 0])
    assert out["alpha"].sum() > 0
    plain = MeshRuntime(mesh, resolution=64, device=str(device), aa=1)
    with pytest.raises(ValueError):
        plain.render([1.0, 0, 0, 0, 0, 0, 0])


def test_bench_smoke(device):
    mesh = synthetic_mesh(seed=5)
    rt = MeshRuntime(mesh, resolution=48, device=str(device), aa=1)
    rep = rt.benchmark(frames=3, warmup=1)
    assert rep["frames"] == 3
    assert rep["gpu_median_ms"] >= 0
    assert rep["faces"] == len(mesh["faces"])


def test_filter_samples_matches_default(device):
    v, f, uv, part = _quad(z=2.0, size=0.37)
    v = v.to(device); f = f.to(device); uv = uv.to(device); part = part.to(device)
    a = _raster(device, 64, aa=2, filter_samples=False)(v, f, uv, part)
    b = _raster(device, 64, aa=2, filter_samples=True)(v, f, uv, part)
    for key in ("depth", "uv", "part", "alpha", "visibility"):
        assert torch.allclose(a[key], b[key]), key


def test_brute_force_random(device):
    """Random overlapping triangles vs a scalar CPU z-buffer (depth/UV/part)."""
    rng = np.random.default_rng(1)
    res, fx, cx = 32, 32.0, 16.0
    n_tri = 5
    for _ in range(2):
        verts = np.stack([rng.uniform(-0.6, 0.6, n_tri * 3),
                          rng.uniform(-0.6, 0.6, n_tri * 3),
                          rng.uniform(1.5, 2.5, n_tri * 3)], -1).astype(np.float32)
        faces = np.arange(n_tri * 3, dtype=np.int64).reshape(-1, 3)
        uv = rng.random((n_tri * 3, 2)).astype(np.float32)
        part = np.arange(1, n_tri + 1, dtype=np.uint8)
        out = _raster(device, res, aa=1, clip_near=False, validate=False)(
            torch.from_numpy(verts).to(device), torch.from_numpy(faces).to(device),
            torch.from_numpy(uv).to(device), torch.from_numpy(part).to(device))
        depth = np.zeros((res, res)); pid = np.zeros((res, res), np.uint8)
        uvm = np.zeros((2, res, res))
        tri = verts[faces]
        sx = fx * tri[..., 0] / tri[..., 2] + cx
        sy = cx - fx * tri[..., 1] / tri[..., 2]
        for j in range(res):
            for i in range(res):
                px, py = i + 0.5, j + 0.5
                for t in range(n_tri):
                    x0, y0 = sx[t, 0], sy[t, 0]
                    x1, y1 = sx[t, 1], sy[t, 1]
                    x2, y2 = sx[t, 2], sy[t, 2]
                    area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
                    w0 = ((x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)) / area
                    w1 = ((x0 - x2) * (py - y2) - (y0 - y2) * (px - x2)) / area
                    w2 = 1.0 - w0 - w1
                    if min(w0, w1, w2) < 0:
                        continue
                    iz = 1.0 / tri[t, :, 2]
                    izp = w0 * iz[0] + w1 * iz[1] + w2 * iz[2]
                    d = 1.0 / izp
                    if depth[j, i] == 0 or d < depth[j, i]:
                        depth[j, i] = d
                        pid[j, i] = part[t]
                        uvm[:, j, i] = (w0 * uv[faces[t, 0]] * iz[0]
                                        + w1 * uv[faces[t, 1]] * iz[1]
                                        + w2 * uv[faces[t, 2]] * iz[2]) / izp
        rd = out["depth"][0].detach().cpu().numpy()
        rp = out["part"][0].detach().cpu().numpy()
        ru = out["uv"].detach().cpu().numpy()
        covered = depth > 0
        assert np.array_equal(out["alpha"][0].detach().cpu().numpy() > 0, covered)
        assert np.allclose(rd[covered], depth[covered], atol=1e-5)
        assert np.allclose(ru[:, covered], uvm[:, covered], atol=1e-5)
        assert np.array_equal(rp[covered], pid[covered])


def test_shader_export_forwarder():
    from nru.deploy import export_shader_onnx
    assert callable(export_shader_onnx.export_shader_onnx)
    assert callable(export_shader_onnx.main)


def test_shader_hook(device):
    rt = MeshRuntime(synthetic_mesh(seed=6), resolution=32, device=str(device), aa=1)
    with pytest.raises(RuntimeError):
        rt.shade({})
    seen: dict = {}

    def shader(buffers, **kwargs):
        seen["keys"] = sorted(buffers)
        seen["dtype"] = buffers["depth"].dtype
        seen["kwargs"] = kwargs
        return buffers

    rt.attach_shader(shader)
    out = rt.render()
    res = rt.shade(out, style_code=None)
    assert isinstance(res, dict) and isinstance(res["depth"], np.ndarray)
    assert seen["keys"] == ["alpha", "depth", "normal", "part", "uv", "visibility"]
    assert seen["dtype"] == np.float16
    assert seen["kwargs"] == {"style_code": None}
