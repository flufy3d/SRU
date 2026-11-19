"""建笼工具链：合成网格的端到端构建 + official.json 的合法性。

不读溟月模型，也不碰 `tmp/` 里的现有资产。合成网格走与正式笼相同的
`tools.cage.base.run_build`：分配 → 建笼 → 拓扑清理 → 写 npz / orig /
_manifest.json / _summary.json，再用 `sru.asset.cage.load_units` 读回。
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import numpy as np

from sru.asset.cage import load_units
from tools.cage import base as B
from tools.cage import build as CB

REPO = Path(__file__).resolve().parents[1]
OFFICIAL = REPO / "tools" / "cage" / "official.json"


def _grid(n=8, extent=0.05):
    xs = np.linspace(-extent, extent, n)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    Z = 0.01 * np.cos(3.0 * X) * np.cos(3.0 * Y)
    v = np.stack([X, Y, Z], -1).reshape(-1, 3)
    t = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            t.append([a, a + 1, a + n + 1])
            t.append([a, a + n + 1, a + n])
    return v, np.asarray(t, np.int64)


def _synthetic_unit(name="synthetic_grid"):
    v, t = _grid()
    area = 0.5 * np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]],
                                         v[t[:, 2]] - v[t[:, 0]]), axis=1).sum()
    c = types.SimpleNamespace(
        index=0, positions=v, triangles=t, prim_index=0, source_mesh=None,
        stats=types.SimpleNamespace(surface_area=float(area),
                                    bbox_diag=float(np.linalg.norm(v.max(0) - v.min(0)))))
    return types.SimpleNamespace(safe_name=name, category="synthetic", group="test",
                                 components=[c], n_components=1, double_sided=True)


def test_synthetic_grid_builds_a_readable_cage_dir(tmp_path):
    """整套 build（不含拟合）输出结构合法，能被编译侧的笼读取器读回。"""
    out = tmp_path / "cage"
    B.run_build(budget=5000, out_dir=out, old_cage=out / "missing",
                units=[_synthetic_unit()], model=None, verbose=False)
    for name in ("_manifest.json", "_summary.json"):
        assert (out / name).is_file()
    assert (out / "orig" / "synthetic_grid.npz").is_file()
    units = load_units(5000, root=out)
    assert [u.safe_name for u in units] == ["synthetic_grid"]
    u = units[0]
    assert u.vertices.shape[1] == 3 and len(u.vertices) >= 4
    assert u.quads.shape[1] == 4 and len(u.quads) >= 1
    assert int(u.quads.max()) < len(u.vertices)
    assert u.orig_tris.shape[1] == 3 and len(u.orig_vertices) > 0
    assert u.category == "synthetic"


def test_official_config_is_numbers_and_names_only():
    """official.json 只用名字/数字，不含任何顶点坐标或面片索引。"""
    cfg = json.loads(OFFICIAL.read_text(encoding="utf-8"))
    CB._check_config(cfg, verbose=False)          # 阈值与当前代码一致
    totals = cfg["official_totals"]
    assert totals["control_points"] == 19446
    assert totals["quads"] == 16128
    assert len(cfg["units"]) == 90
    assert sum(u["control_points"] for u in cfg["units"]) == 19446
    assert sum(u["quads"] for u in cfg["units"]) == 16128
    # 只允许名字/数字；没有任何以几何命名的键或坐标数组
    forbidden = {"vertices", "positions", "triangles", "cage", "geometry", "v", "q"}

    def walk(x):
        if isinstance(x, dict):
            assert not (set(x) & forbidden), x
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        else:
            assert isinstance(x, (str, int, float, bool)) or x is None

    walk(cfg)


def test_official_lower_body_replacement_matches_reference_counts():
    """正式笼只替换下身单元；它的 7 个分量与点数/片数在配置里写清楚。"""
    cfg = json.loads(OFFICIAL.read_text(encoding="utf-8"))
    reps = cfg["replacements"]
    assert [r["unit"] for r in reps] == ["lower_body_Body_p1"]
    rep = reps[0]
    assert rep["order"] == [5, 6, 0, 2, 3, 4, 1]
    assert rep["expected"] == {"control_points": 598, "quads": 548}
    comps = {c["comp"]: c for c in rep["components"]}
    assert comps[5]["route"] == comps[6]["route"] == "blob"
    assert comps[0]["target"] == 205 and comps[1]["target"] == 165
    assert comps[2]["target"] == 147
