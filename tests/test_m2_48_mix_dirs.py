"""M2.48：`compile` / `rig` 的笼目录与拟合目录参数。

覆盖：
- `load_fitted_units` 默认仍然读 `tmp/cage_grid/<budget>`（root=None）；
- 给了 `cage_dir` / `fit_dir` 时真的从这两个目录读，且拟合目录会覆盖笼顶点；
- `compile_asset(..., cage_dir=, fit_dir=)` 端到端用一份最小笼编出资产
  （跳过绑定与烘焙），控制点就是拟合目录里的顶点；
- `scripts/m2_6_rig.evaluate_budget` 接受同样的两个参数。
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np

from sru.asset import compile as C


def _write_tiny_cage(root: Path, dx: float = 0.0):
    """一份最小笼：1 个 4 点四边形 + 对应的原网格。"""
    root.mkdir(parents=True, exist_ok=True)
    v = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0],
                  [0.1, 0.1, 0.0], [0.0, 0.1, 0.0]], np.float64) + float(dx)
    np.savez(root / "u0.npz", vertices=v,
             quads=np.array([[0, 1, 2, 3]], np.int32),
             cage_comp=np.zeros(4, np.int32),
             orig_comp=np.zeros(4, np.int32),
             pin_boundary=np.array(0, np.int8), no_fit=np.array(1, np.int8),
             double_sided=np.array(1, np.int8),
             source_units=np.array(["u0"]),
             crease_edges=np.zeros((0, 2), np.int32))
    og = root / "orig"
    og.mkdir(exist_ok=True)
    np.savez(og / "u0.npz", vertices=np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0],
                                               [0.1, 0.1, 0.0], [0.0, 0.1, 0.0]]),
             triangles=np.array([[0, 1, 2], [0, 2, 3]], np.int64),
             orig_comp=np.zeros(4, np.int64))
    (root / "_manifest.json").write_text(json.dumps({
        "budget": 1, "units": [{"safe_name": "u0", "category": "脸皮",
                                "group": "face", "target": 4}]},
        ensure_ascii=False), encoding="utf-8")
    return v


def test_load_fitted_units_honours_dirs(tmp_path, monkeypatch):
    cage = tmp_path / "cage"
    fit = tmp_path / "fit"
    v = _write_tiny_cage(cage)
    fit.mkdir()
    np.savez(fit / "u0.npz", vertices=v + 0.25, quads=np.array([[0, 1, 2, 3]]), target=4)

    seen = {}

    def fake_load_units(budget):
        seen["budget"] = budget                     # 默认路径不带 root 参数
        return []

    monkeypatch.setattr(C, "load_units", fake_load_units)
    assert C.load_fitted_units(1) == []
    assert seen == {"budget": 1}                    # 默认行为：不带 cage_dir 参数
    monkeypatch.undo()

    u = C.load_fitted_units(1, cage_dir=cage, fit_dir=fit)
    assert len(u) == 1
    assert np.allclose(u[0].vertices, v + 0.25)     # 拟合目录覆盖笼顶点


def test_compile_asset_accepts_cage_dirs(tmp_path):
    cage = tmp_path / "cage"
    fit = tmp_path / "fit"
    v = _write_tiny_cage(cage)
    fit.mkdir()
    np.savez(fit / "u0.npz", vertices=v + 0.25, quads=np.array([[0, 1, 2, 3]]), target=4)
    out = tmp_path / "tiny.sru"
    asset = C.compile_asset(1, rig=False, bake=False, out=out,
                            cage_dir=cage, fit_dir=fit)
    assert int(asset.num_patches) == 1
    assert int(asset.num_control_points) == 4
    assert np.allclose(np.asarray(asset.control_points) / 4096.0, v + 0.25,
                       atol=1e-3)   # 控制点是 Q12
    assert out.exists()
    C.verify_roundtrip(out, asset)


def test_rig_evaluate_budget_accepts_cage_dirs():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import m2_6_rig as R
    sig = inspect.signature(R.evaluate_budget)
    assert "cage_dir" in sig.parameters and "fit_dir" in sig.parameters
    assert "cage_dir" in inspect.signature(C.compile_asset).parameters
    assert "fit_dir" in inspect.signature(C.compile_asset).parameters
