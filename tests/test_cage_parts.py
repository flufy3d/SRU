"""M2.3 控制笼测试：分类、碎片归并、混合四边/三角、拓扑与距离。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sru.asset.parts import (
    Component,
    Stats,
    Topology,
    Unit,
    _base_category,
    _face_component_role,
    _side_name,
    allocate_control_points,
    build_unit_set,
    component_stats,
    split_components,
    weld_vertices,
)
from sru.asset.quadcheck import (
    check_cage,
    closest_points_on_mesh,
    point_to_mesh_distances,
    point_triangle_distances,
    topology_of_mesh,
    triangulate_quads,
)
from sru.asset.vrm import (
    MaterialInfo,
    MeshInfo,
    MeshPrimitive,
    NodeInfo,
    VRMModel,
)


# --------------------------------------------------------------------------- #
# 合成网格
# --------------------------------------------------------------------------- #


def make_grid_quad(nx: int, ny: int, z: float = 0.0):
    xs = np.linspace(0.0, 1.0, nx + 1)
    ys = np.linspace(0.0, 1.0, ny + 1)
    verts = np.array([[x, y, z] for y in ys for x in xs], dtype=np.float64)
    faces = []
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            faces.append([a, a + 1, a + nx + 2, a + nx + 1])
    return verts, np.asarray(faces, dtype=np.int64)


def make_mixed_grid():
    """2x2 网格，把右下角一个四边面拆成两个三角形。"""
    v, q = make_grid_quad(2, 2)
    # q 顺序: (0,1,4,3), (1,2,5,4), (3,4,7,6), (4,5,8,7)
    quads = q[:3]
    tris = np.array([[q[3, 0], q[3, 1], q[3, 2]], [q[3, 0], q[3, 2], q[3, 3]]], dtype=np.int64)
    return v, quads, tris


def make_annulus():
    """去掉中心 2x2 的 4x4 网格：一个外环 + 一个内环，χ=0。"""
    v, q = make_grid_quad(4, 4)
    keep = []
    for f in q:
        c = v[f].mean(axis=0)
        if 0.34 < c[0] < 0.66 and 0.34 < c[1] < 0.66:
            continue
        keep.append(f)
    return v, np.asarray(keep, dtype=np.int64)


def make_stats(area: float, tri_count: int = 10) -> Stats:
    return Stats(
        tri_count=tri_count,
        vertex_count=6,
        surface_area=float(area),
        bbox_min=np.zeros(3),
        bbox_max=np.ones(3) * 0.1,
        topology=Topology(vertex_count=6, edge_count=9, face_count=tri_count,
                          triangle_count=tri_count, connected_components=1,
                          boundary_edges=0, boundary_loops=0, nonmanifold_edges=0,
                          euler_chi=1, orientable=True),
    )


def make_component(category: str, group: str, area: float, tri_count: int = 10) -> Component:
    return Component(
        index=0,
        positions=np.zeros((6, 3)),
        triangles=np.zeros((tri_count, 3), dtype=np.int64),
        stats=make_stats(area, tri_count),
        category=category,
        group=group,
        name=category,
        screen_diag_px=20.0,
        source_mesh="m",
        source_node="n",
        prim_index=0,
    )


def fake_unit(category: str, group: str, area: float, ncomp: int = 1, weight: float = 1.0) -> Unit:
    comps = [make_component(category, group, area / max(ncomp, 1)) for _ in range(ncomp)]
    return Unit(
        name=category,
        safe_name=category,
        category=category,
        group=group,
        mesh_name="m",
        node_name="n",
        prim_index=0,
        component_index=0,
        positions=np.zeros((6, 3)),
        triangles=np.zeros((10, 3), dtype=np.int64),
        stats=make_stats(area),
        components=comps,
        triangle_component=np.zeros(10, dtype=np.int32),
        importance_weight=weight,
    )


# --------------------------------------------------------------------------- #
# 几何与拓扑
# --------------------------------------------------------------------------- #


def test_point_triangle_distance_regions():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0])
    pts = np.array([
        [0.2, 0.2, 1.0],   # 面内投影
        [-1.0, -1.0, 0.0],  # 顶点 A 外
        [2.0, 2.0, 0.0],    # 斜边外
        [0.5, 0.5, 0.0],    # 斜边上
        [0.5, 0.0, 0.0],    # 边 AB 上
    ])
    d = point_triangle_distances(pts, a, b, c)
    assert d[0] == pytest.approx(1.0)
    assert d[1] == pytest.approx(np.sqrt(2.0))
    assert d[2] == pytest.approx(3.0 / np.sqrt(2.0))
    assert d[3] == pytest.approx(0.0)
    assert d[4] == pytest.approx(0.0)

    # 与暴力采样比较（只比较数量级，避免依赖采样误差）
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = rng.uniform(-1.0, 2.0, size=3)
        # 用大量重心坐标采样近似
        n = 20000
        u = rng.random(n)
        v = rng.random(n)
        m = u + v > 1.0
        u[m] = 1.0 - u[m]
        v[m] = 1.0 - v[m]
        surf = a[None, :] + u[:, None] * (b - a) + v[:, None] * (c - a)
        brute = np.min(np.linalg.norm(surf - p[None, :], axis=1))
        assert point_triangle_distances(p[None, :], a, b, c)[0] <= brute + 1e-2


def test_closest_point_on_mesh():
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    pts = np.array([[0.5, 0.5, 1.0], [2.0, 0.5, 0.0]], dtype=float)
    cp, d = closest_points_on_mesh(pts, v[tris])
    assert cp.shape == (2, 3)
    assert d[0] == pytest.approx(1.0)
    assert cp[0, 2] == pytest.approx(0.0, abs=1e-6)
    assert d[1] == pytest.approx(1.0)


def test_topology_grid():
    v, q = make_grid_quad(3, 3)
    topo = topology_of_mesh(v, q, np.zeros((0, 3), dtype=np.int64))
    assert topo.connected_components == 1
    assert topo.boundary_loops == 1
    assert topo.euler_chi == 1
    assert topo.nonmanifold_edges == 0
    assert topo.orientable is True


def test_topology_mixed_quad_triangle():
    v, q, t = make_mixed_grid()
    topo = topology_of_mesh(v, q, t)
    assert topo.quad_count == 3
    assert topo.triangle_count == 2
    assert topo.connected_components == 1
    assert topo.boundary_loops == 1
    assert topo.euler_chi == 1
    assert topo.nonmanifold_edges == 0
    assert topo.orientable is True


def test_topology_annulus():
    v, q = make_annulus()
    topo = topology_of_mesh(v, q, np.zeros((0, 3), dtype=np.int64))
    assert topo.connected_components == 1
    assert topo.boundary_loops == 2
    assert topo.euler_chi == 0
    perims = topo.boundary_loop_perimeters_mm
    assert len(perims) == 2 and perims[0] > perims[1]


def test_topology_open_strip():
    v = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0]], dtype=float)
    q = np.array([[0, 1, 4, 3], [1, 2, 5, 4]], dtype=np.int64)
    topo = topology_of_mesh(v, q, np.zeros((0, 3), dtype=np.int64))
    assert topo.boundary_loops == 1
    assert topo.euler_chi == 1


def test_check_cage_mixed_passes():
    v, q, t = make_mixed_grid()
    ref = {"connected_components": 1, "boundary_loops": 1, "euler_chi": 1,
           "orientable": True}
    orig_tris = np.vstack([triangulate_quads(q), t])
    chk = check_cage(v, q, t, v, orig_tris, ref,
                     bbox_diag_mm=141.4, n_samples=800)
    assert chk.manifold is True
    assert chk.orientable is True
    assert chk.topology_consistent is True
    assert chk.passed is True
    assert chk.orig_to_cage_p95_mm < 1e-6


def test_check_cage_detects_topology_change():
    v, q, t = make_mixed_grid()
    q2 = q[:1]
    t2 = t
    ref = {"connected_components": 1, "boundary_loops": 1, "euler_chi": 1,
           "orientable": True}
    orig_tris = np.vstack([triangulate_quads(q), t])
    chk = check_cage(v, q2, t2, v, orig_tris, ref,
                     bbox_diag_mm=141.4, n_samples=500)
    assert chk.topology_consistent is False
    assert chk.passed is False
    assert any("拓扑" in s for s in chk.fail_reasons)


# --------------------------------------------------------------------------- #
# 部件分类
# --------------------------------------------------------------------------- #


def test_base_category_names():
    assert _base_category("Body", "body_00001.001", "Material_upper_body") == ("衣服-上身", "upper")
    assert _base_category("Body", "body_00001.001", "Material_lower_body") == ("衣服-下身", "skirt")
    assert _base_category("Body", "body_00001.001", "Material_accessories") == ("配饰", "accessory")
    assert _base_category("Body", "body_00001.001", "Material_skin_unified") == ("身体皮肤", "body")
    assert _base_category("Hair", "head_00013", "Material_hair") == ("头发-主发块", "hair")
    assert _base_category("Spring_01_hair_00002", "head_00002", "Material_hair") == ("头发-摇摆束", "hair")
    assert _base_category("Spring_59_skirt", "body_00002.002", "Material_lower_body") == ("衣服-裙摆", "skirt")
    assert _base_category("Spring_60_whale_tail", "body_00004.002", "Material_lower_body") == ("配饰-鲸尾", "tail")
    assert _base_category("Spring_61_ribbon_left_loop", "body_00014.002", "Material_accessories") == ("配饰-丝带", "ribbon")


def _role_of(center, size, area_mm2, tri_count=100):
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    tri = np.array([[0, 1, 2]], dtype=np.int64)
    st = Stats(
        tri_count=tri_count, vertex_count=3, surface_area=area_mm2 * 1e-6,
        bbox_min=np.asarray(center) - np.asarray(size) / 2,
        bbox_max=np.asarray(center) + np.asarray(size) / 2,
        topology=Topology(vertex_count=3, edge_count=3, face_count=1,
                          triangle_count=1, connected_components=1,
                          boundary_edges=3, boundary_loops=1, nonmanifold_edges=0,
                          euler_chi=1, orientable=True),
    )
    c = Component(index=1, positions=pos, triangles=tri, stats=st,
                  category="", group="", name="", screen_diag_px=10.0,
                  source_mesh="m", source_node="Head", prim_index=0)
    face_st = Stats(
        tri_count=6642, vertex_count=3391, surface_area=80357.5e-6,
        bbox_min=np.array([-0.2026, 1.4196, 0.1838]),
        bbox_max=np.array([0.2023, 1.6939, 0.3650]),
        topology=Topology(vertex_count=3391, edge_count=10036, face_count=6642,
                          triangle_count=6642, connected_components=1,
                          boundary_edges=146, boundary_loops=5, nonmanifold_edges=0,
                          euler_chi=-3, orientable=True),
    )
    eyes = [np.array([0.0487, 1.5063, 0.3257]), np.array([-0.0491, 1.5063, 0.3257])]
    return _face_component_role(c, face_st, eyes, 1.5063)


def test_face_component_roles():
    cat, group, _ = _role_of((0.0487, 1.5063, 0.3257), (0.06, 0.03, 0.03), 1166, 1085)
    assert (cat, group) == ("眼睛", "eyes")
    cat, group, _ = _role_of((0.043, 1.545, 0.3385), (0.05, 0.010, 0.025), 247, 232)
    assert (cat, group) == ("眉毛", "brow_lash")
    cat, group, _ = _role_of((0.043, 1.519, 0.3304), (0.045, 0.011, 0.021), 96, 172)
    assert (cat, group) == ("睫毛", "brow_lash")
    cat, group, _ = _role_of((0.004, 1.472, 0.359), (0.004, 0.004, 0.004), 20, 22)
    assert (cat, group) == ("脸部-鼻子", "face")
    cat, group, _ = _role_of((0.131, 1.543, 0.263), (0.045, 0.036, 0.052), 3541, 992)
    assert (cat, group) == ("脸部-耳朵", "face")
    cat, group, _ = _role_of((0.0, 1.614, 0.257), (0.249, 0.159, 0.044), 44273, 3513)
    assert (cat, group) == ("头部-后脑皮肤", "body")
    cat, group, _ = _role_of((0.0, 1.591, 0.276), (0.185, 0.143, 0.053), 7861, 272)
    assert (cat, group) == ("脸部-额头", "face")
    assert _side_name(0.0) == "中"
    assert _side_name(0.05) == "x正"
    assert _side_name(-0.05) == "x负"


# --------------------------------------------------------------------------- #
# 单元构建：碎片归并 / 丢弃 / 头发束
# --------------------------------------------------------------------------- #


def _fake_model(node_name: str, mesh_name: str, material_name: str,
                positions: np.ndarray, triangles: np.ndarray) -> VRMModel:
    material = MaterialInfo(
        index=0, name=material_name, alpha_mode="OPAQUE", alpha_cutoff=None,
        double_sided=True, base_color_factor=[1, 1, 1, 1],
        base_color_texture=None, shade_color_factor=[0.5, 0.5, 0.5],
        shade_texture=None,
    )
    prim = MeshPrimitive(
        positions=np.asarray(positions, dtype=np.float64),
        normals=None, uvs=None,
        indices=np.asarray(triangles, dtype=np.int64).reshape(-1),
        joints=None, weights=None, material=0,
    )
    mesh = MeshInfo(index=0, name=mesh_name, primitives=[prim])
    node = NodeInfo(index=0, name=node_name, mesh=0, world_matrix=np.eye(4))
    return VRMModel(
        path="", gltf={}, bin_data=b"", asset={}, nodes=[node], meshes=[mesh],
        materials=[material], textures=[], images=[], skins=[], humanoid={},
        expressions_preset={}, expressions_custom={}, look_at={},
        first_person={}, meta={}, spring_bone={}, springs=[], colliders=[],
        collider_groups=[],
    )


def _box_component(offset, size=0.01):
    ox, oy, oz = offset
    v = np.array([
        [ox, oy, oz], [ox + size, oy, oz], [ox, oy + size, oz],
        [ox + size, oy + size, oz],
    ], dtype=np.float64)
    t = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
    return v, t


def test_build_units_merges_components_and_discards_subpixel():
    # 大分量 10mm、中等分量 5mm、微小分量 0.5mm（屏幕 <1px）
    v1, t1 = _box_component((0.0, 0.0, 0.0), 0.010)
    v2, t2 = _box_component((0.05, 0.0, 0.0), 0.005)
    v3, t3 = _box_component((0.1, 0.0, 0.0), 0.0005)
    positions = np.vstack([v1, v2, v3])
    triangles = np.vstack([t1, t2 + 4, t3 + 8])
    model = _fake_model("Body", "body_00001.001", "Material_upper_body", positions, triangles)
    us = build_unit_set(model)
    assert len(us.units) == 1
    u = us.units[0]
    assert u.category == "衣服-上身"
    assert u.n_components == 2
    assert len(us.discarded) == 1
    assert us.discarded[0].tri_count == 2
    assert us.discarded[0].screen_diag_px < 1.0


def test_build_units_hair_spring_is_one_unit():
    v1, t1 = _box_component((0.0, 0.0, 0.0), 0.01)
    v2, t2 = _box_component((0.05, 0.0, 0.0), 0.01)
    positions = np.vstack([v1, v2])
    triangles = np.vstack([t1, t2 + 4])
    model = _fake_model("Spring_01_hair_00002", "head_00002", "Material_hair",
                        positions, triangles)
    us = build_unit_set(model)
    assert len(us.units) == 1
    u = us.units[0]
    assert u.category == "头发-摇摆束"
    assert u.group == "hair"
    assert u.n_components == 2


# --------------------------------------------------------------------------- #
# 预算
# --------------------------------------------------------------------------- #


def test_allocate_control_points_shares():
    units = [
        fake_unit("脸皮", "face", 0.08, 1, 1.0),
        fake_unit("脸部-额头", "face", 0.008, 1, 1.0),
        fake_unit("眼睛", "eyes", 0.002, 1, 1.0),
        fake_unit("眉毛", "brow_lash", 0.0003, 1, 1.0),
        fake_unit("口内-唇", "mouth", 0.002, 1, 1.0),
        fake_unit("头发-主发块", "hair", 0.15, 1, 1.2),
        fake_unit("头发-摇摆束", "hair", 0.25, 1, 1.0),
        fake_unit("衣服-上身", "upper", 0.9, 1, 1.0),
        fake_unit("衣服-裙摆", "skirt", 3.2, 1, 1.0),
        fake_unit("身体皮肤", "body", 0.2, 1, 1.0),
        fake_unit("配饰-鲸尾", "tail", 0.6, 1, 1.0),
        fake_unit("配饰-丝带", "ribbon", 0.4, 1, 1.0),
        fake_unit("配饰", "accessory", 0.006, 1, 1.0),
    ]
    alloc = allocate_control_points(units, 5000)
    assert sum(alloc.values()) == 5000
    by_group = {}
    for i, u in enumerate(units):
        by_group[u.group] = by_group.get(u.group, 0) + alloc[i]
    face_related = by_group["face"] + by_group["eyes"] + by_group["brow_lash"] + by_group["mouth"]
    assert face_related >= 0.35 * 5000
    assert 0.20 * 5000 <= by_group["hair"] <= 0.25 * 5000
    assert 0.15 * 5000 <= by_group["upper"] <= 0.20 * 5000
    for i, u in enumerate(units):
        assert alloc[i] >= 3


def test_allocate_control_points_three_budgets():
    units = [fake_unit("脸皮", "face", 0.08), fake_unit("头发-摇摆束", "hair", 0.2),
             fake_unit("衣服-上身", "upper", 0.9), fake_unit("衣服-裙摆", "skirt", 3.0)]
    for budget in (1500, 3000, 5000):
        alloc = allocate_control_points(units, budget)
        assert sum(alloc.values()) == budget


# --------------------------------------------------------------------------- #
# 实际输出（需要 tmp/cage/5000；没有则跳过）
# --------------------------------------------------------------------------- #


def test_cage_outputs_manifold_and_topology_list():
    out = Path("tmp/cage/5000")
    summary_path = out / "_summary.json"
    if not summary_path.exists():
        pytest.skip("tmp/cage/5000 不存在")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["num_units"] == 84
    # 全部单元必须存在、流形
    for r in summary["units"]:
        p = out / f"{r['safe_name']}.npz"
        assert p.exists(), r["safe_name"]
        assert r["actual_points"] >= 3, r["safe_name"]
        assert r["manifold"] is True, r["safe_name"]
    # 脸皮必须通过，且不能退化成上一版的 ~100 个四边面
    face = [r for r in summary["units"] if r["safe_name"] == "face_skin_Head_p0"][0]
    assert face["passed"] is True
    assert face["actual_points"] > 800
    assert face["quad_faces"] > 600
    assert face["orig_to_cage_p95_pct"] < 3.0
    # 不通过名单必须与结果文档一致（文档由同一脚本生成）
    failed = {r["safe_name"] for r in summary["units"] if not r["passed"]}
    doc = Path("docs/results/m2_3_quadrangulation.md")
    if doc.exists():
        text = doc.read_text(encoding="utf-8")
        for name in failed:
            assert name in text, f"失败单元 {name} 未写进文档"
    assert summary["actual_points_total"] > 5000
    assert summary["target_points_total"] == 5000
