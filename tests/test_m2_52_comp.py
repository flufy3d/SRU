"""M2.52：按连通分量拆分 / 拼回控制笼，以及 `"<单元>#<分量>"` 配置键。

覆盖：
- `assemble_unit` 的通用路径（repack=True）与现有笼逐位相同（顶点 / 四边面 /
  cage_comp / 折痕边四项），包括顶点数组末尾有「边界钉住点」的单元；
- 替换某一个分量时，其他分量的顶点与四边形原样保留、下标重排正确，且被替换的
  分量在新笼里只剩一份（它原来的多段被合并掉）；
- `m2_52_comp.parse_key` 的解析与报错；
- `m2_48_mix.resolve_parts` 接受分量键并把它们与单元键区分开。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.m2_52_comp import assemble_unit, comp_current, parse_key, unit_layout
from scripts.m2_48_mix import resolve_parts


def _write_skirt_like(path: Path):
    """造一份「两个分量 + 末尾钉住点」的最小笼。

    分量 0：8 点 / 2 面；分量 1：4 点 / 1 面 + 2 枚钉住点（12 号被第二个四边形
    用到、13 号没有被任何四边形用到 —— 模拟 build 结尾追加的单元边界点）。
    """
    v = np.array([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        [2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 1.0, 0.0], [2.0, 1.0, 0.0],
        [0.0, 2.0, 0.0], [1.0, 2.0, 0.0], [1.0, 3.0, 0.0], [0.0, 3.0, 0.0],
        [5.0, 5.0, 0.0], [9.0, 9.0, 0.0],
    ], np.float64)
    q = np.array([
        [0, 1, 2, 3], [4, 5, 6, 7],
        [8, 9, 10, 11], [8, 11, 13, 12],
    ], np.int32)
    cc = np.array([0] * 8 + [1] * 6, np.int32)
    ce = np.array([[0, 3], [1, 2], [9, 13]], np.int32)
    np.savez(path, vertices=v, quads=q, cage_comp=cc, crease_edges=ce,
             orig_comp=cc, pin_boundary=np.array(0, np.int8),
             no_fit=np.array(1, np.int8), double_sided=np.array(1, np.int8))
    return v, q, cc, ce


def test_assemble_identity_bitwise(tmp_path):
    p = tmp_path / "u.npz"
    v, q, cc, ce = _write_skirt_like(p)
    fields, quads, cq, runs = unit_layout(p)
    assert [r["comp"] for r in runs] == [0, 1]
    # 通用路径（不替换任何分量）必须逐位复现原数组
    v2, q2, c2, ce2, info = assemble_unit(p, {}, repack=True)
    assert np.array_equal(v2, v)
    assert np.array_equal(q2, q)
    assert np.array_equal(c2, cc)
    assert np.array_equal(ce2, ce)
    assert info["vertices"] == len(v) and info["quads"] == len(q)
    # 快速路径也一样
    v3, q3, c3, ce3, _ = assemble_unit(p, {})
    assert np.array_equal(v3, v) and np.array_equal(q3, q)
    assert np.array_equal(c3, cc) and np.array_equal(ce3, ce)


def test_assemble_replaces_one_component(tmp_path):
    p = tmp_path / "u.npz"
    v, q, cc, ce = _write_skirt_like(p)
    bv = np.array([[10.0, 0.0, 0.0], [11.0, 0.0, 0.0],
                   [11.0, 1.0, 0.0], [10.0, 1.0, 0.0]], np.float64)
    bq = np.array([[0, 1, 2, 3]], np.int64)
    bc = np.full(4, 1, np.int64)
    be = np.zeros((0, 2), np.int64)
    v2, q2, c2, ce2, info = assemble_unit(p, {1: (bv, bq, bc, be)})
    # 分量 0 的 8 点 / 2 面原样在前面
    assert np.allclose(v2[:8], v[:8])
    assert np.array_equal(q2[:2], q[:2])
    assert np.array_equal(c2[:8], np.zeros(8))
    # 新块 4 点 / 1 面接在后面
    assert np.allclose(v2[8:], bv)
    assert np.array_equal(q2[2:], bq + 8)
    assert np.array_equal(c2[8:], bc)
    assert info["replaced"] == [1]
    assert info["vertices"] == 12 and info["quads"] == 3
    # 原来的钉住点随旧分量一起消失
    assert len(v2) == 8 + 4


def test_comp_current_counts_pinned_vertices(tmp_path):
    p = tmp_path / "u.npz"
    _write_skirt_like(p)
    cur = comp_current(p)
    assert cur[0] == {"points": 8, "quads": 2, "segments": 1, "creases": 2}
    # 分量 1：4 个本体顶点 + 2 个钉住点（一个被四边形用到、一个没用）
    assert cur[1]["points"] == 6
    assert cur[1]["quads"] == 2
    assert cur[1]["creases"] == 1


def test_parse_key():
    assert parse_key("upper_body_Body_p0#12") == ("upper_body_Body_p0", 12)
    assert parse_key("body_skin_Body_p3") == ("body_skin_Body_p3", None)
    assert parse_key("a_b#0") == ("a_b", 0)
    for bad in ("#3", "unit#x"):
        try:
            parse_key(bad)
        except ValueError:
            pass
        else:                                   # pragma: no cover
            raise AssertionError(f"{bad!r} 应该报错")


class _U:
    def __init__(self, name, category):
        self.safe_name = name
        self.category = category


def test_resolve_parts_accepts_component_keys():
    units = [_U("upper_body_Body_p0", "衣服-上身"),
             _U("skirt_Spring_59_skirt_p0", "衣服-裙摆")]
    parts = resolve_parts(units, {"衣服-上身": 0.9,
                                  "skirt_Spring_59_skirt_p0#0": 0.8})
    by_key = {k: (sel, r) for k, sel, r in parts}
    assert [u.safe_name for u in by_key["衣服-上身"][0]] == ["upper_body_Body_p0"]
    assert by_key["skirt_Spring_59_skirt_p0#0"] == ([], 0.8)
    try:
        resolve_parts(units, {"nope_Body_p0#3": 0.5})
    except SystemExit:
        pass
    else:                                       # pragma: no cover
        raise AssertionError("不存在的单元名应该报错")
