"""缝合的流式整数模型与整帧金模型的对照（小分辨率）。

四个机位（同 `tools/rtl/cases_depth.py`，按 144x108 缩放）、每个机位两种提交顺序：
自然顺序与 `golden.depth_bucket_order` 的深度分桶顺序。逐项比较：

1. 追加的缝合三角形 `(apex, a, b, patch, sub)` 排序后相同；
2. 两份 prep 各自 `render_prepared` 的深度图与 G-buffer 逐位相同；
3. `edge_table` 的边号/方向位与 `stitch._collect_pieces` 的分组/翻转一致；
4. 边缓冲容量给小了会抛错；
5. 把一条边的方向位取反后三角形集合变化；
6. 用 `D = max(Ea, Eb)` 与整组 `Dmax` 算出的分段下标相同。
"""

from __future__ import annotations

import ast
import copy
from pathlib import Path

import numpy as np
import pytest

from sru.core import fill, golden, quantize, stitch, stitch_stream
from sru.scene.raster import Camera, look_at
from sru.scene.scenes import teapot, torus

WIDTH, HEIGHT = 144, 108
STREAM_PATH = Path(__file__).resolve().parents[1] / "sru" / "core" / "stitch_stream.py"


def _triangles(prep, start):
    return sorted(zip(prep.q0[start:].tolist(),
                      prep.q1[start:].tolist(),
                      prep.q2[start:].tolist(),
                      prep.qpatch[start:].tolist(),
                      prep.qsub[start:].tolist()))


def _cases():
    return [
        ("teapot", teapot(), (0.0, 2.2, 4.0), (0.0, 0.0, 0.0)),
        ("torus", torus(), (0.0, 2.2, 4.0), (0.0, 0.0, 0.0)),
        ("teapot_close", teapot(), (0.0, 1.2, 2.0), (0.0, 0.0, 0.0)),
        ("torus_inside", torus(), (1.0, 0.15, 0.0), (0.0, 0.0, 1.0)),
    ]


@pytest.fixture(scope="module")
def frames():
    """一次准备/构建/渲染所有 4 机位 x 2 提交顺序，测试只读结果。"""
    out = []
    for name, scene, eye, target in _cases():
        cam = Camera(width=WIDTH, height=HEIGHT, view=look_at(eye, target))
        ctrl_q, index, basis = quantize.quantize_scene(scene)
        cam_q = quantize.quantize_camera(cam, rate=1.0)
        order = golden.depth_bucket_order(ctrl_q, index, cam_q)
        for label, proc in (("natural", None), ("sorted", order)):
            p_ref = fill.prepare(ctrl_q, index, basis, cam_q,
                                 fill.density_from_g(64), order=proc)
            p_str = fill.prepare(ctrl_q, index, basis, cam_q,
                                 fill.density_from_g(64), order=proc)
            table = stitch_stream.edge_table(p_ref.pc_all)

            s0 = int(p_ref.q0.size)
            st_ref = stitch.build(p_ref)
            s1 = int(p_str.q0.size)
            st_str = stitch_stream.build_stream(p_str, table)

            f_ref = fill.render_prepared(p_ref, "exact_interp", "interp")
            f_str = fill.render_prepared(p_str, "exact_interp", "interp")
            out.append({
                "name": name, "order": label,
                "prep_ref": p_ref, "prep_str": p_str,
                "table": table,
                "tri_ref": _triangles(p_ref, s0),
                "tri_str": _triangles(p_str, s1),
                "stats_ref": st_ref, "stats_str": st_str,
                "depth_ref": np.asarray(f_ref.depth),
                "depth_str": np.asarray(f_str.depth),
                "gbuf_ref": np.asarray(f_ref.gbuffer),
                "gbuf_str": np.asarray(f_str.gbuffer),
            })
    return out


def _vertex_arrays(prep):
    return (prep.vx, prep.vy, prep.vd, prep.vu, prep.vv,
            prep.vnx, prep.vny, prep.vnz, prep.vpatch, prep.vsub)


def _triangle_contents(prep, start):
    """缝合三角形的内容集合：三个顶点的 (x, y, 深度, u, v, 法线, 面片号) + 三角形的面片号。

    不含顶点号与子片号：缝合时追加的顶点副本的编号、子片的先后都可以随提交顺序变。
    """
    cols = (prep.vx, prep.vy, prep.vd, prep.vu, prep.vv,
            prep.vnx, prep.vny, prep.vnz, prep.vpatch)
    rows = []
    for q in (prep.q0[start:], prep.q1[start:], prep.q2[start:]):
        rows.append(np.stack([np.asarray(c)[q] for c in cols], axis=1))
    rec = np.concatenate(rows + [np.asarray(prep.qpatch[start:])[:, None]], axis=1)
    return sorted(map(tuple, rec.tolist()))


def test_stream_model_has_no_float():
    """整数模型里不出现浮点常量、真除法或 float()。"""
    tree = ast.parse(STREAM_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        assert not (isinstance(node, ast.Constant)
                    and isinstance(node.value, float)), node.lineno
        assert not (isinstance(node, ast.BinOp)
                    and isinstance(node.op, ast.Div)), node.lineno
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "float", node.lineno


def test_triangle_set_matches_build(frames):
    assert len(frames) == 8
    for case in frames:
        a = _vertex_arrays(case["prep_ref"])
        b = _vertex_arrays(case["prep_str"])
        for x, y in zip(a, b):
            assert np.array_equal(x, y), case["name"] + "/" + case["order"]
        assert case["tri_str"] == case["tri_ref"], (
            case["name"] + "/" + case["order"])
        for key in ("interfaces", "pairs_skipped", "coarse_segments",
                    "triangles", "degenerate", "corner_triangles"):
            assert int(case["stats_str"][key]) == int(case["stats_ref"][key]), (
                case["name"] + "/" + case["order"] + "/" + key)


def test_frame_bitwise_matches(frames):
    for case in frames:
        assert np.array_equal(case["depth_ref"], case["depth_str"]), (
            case["name"] + "/" + case["order"] + "/depth")
        assert np.array_equal(case["gbuf_ref"], case["gbuf_str"]), (
            case["name"] + "/" + case["order"] + "/gbuffer")


def test_prepare_repeatable(frames):
    """同一场景、同一提交顺序重新 prepare，顶点表与子片表逐位相同。"""
    case = frames[0]
    cam = Camera(width=WIDTH, height=HEIGHT,
                 view=look_at((0.0, 2.2, 4.0), (0.0, 0.0, 0.0)))
    ctrl_q, index, basis = quantize.quantize_scene(teapot())
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    p = fill.prepare(ctrl_q, index, basis, cam_q, fill.density_from_g(64))
    n = int(p.n_vertices)          # 缝合在后面追加了顶点副本，只比切分出的顶点
    assert int(case["prep_ref"].n_vertices) == n
    for x, y in zip(_vertex_arrays(case["prep_ref"]), _vertex_arrays(p)):
        assert np.array_equal(np.asarray(x)[:n], y)
    assert p.subs == case["prep_ref"].subs


def test_edge_table_matches_piece_keys(frames):
    for case in frames:
        prep = case["prep_ref"]
        table = case["table"]
        p = stitch._collect_pieces(prep)
        m = p["kind"] == 0
        # 槽位：u0/u1 由 hi 决定，v0/v1 同理（与 _collect_pieces 的 slot 一致）。
        slot = np.where(p["is_u"], np.where(p["hi"], 0, 1),
                        np.where(p["hi"], 2, 3))
        eid = table["edge_id"][p["orig"][m], slot[m]]
        flip = table["edge_flip"][p["orig"][m], slot[m]]

        assert np.array_equal(flip, p["flip"][m])

        # edge_count：每个边号被几个不同的原始面片用到（直接按定义重算一遍）。
        eid_all = table["edge_id"].reshape(-1)
        pid_all = np.repeat(np.arange(table["edge_id"].shape[0], dtype=np.int64),
                            table["edge_id"].shape[1])
        pairs = np.unique(np.stack([eid_all, pid_all], axis=1), axis=0)
        counts = np.bincount(pairs[:, 0], minlength=table["edge_count"].size)
        assert np.array_equal(counts, table["edge_count"])

        # 同组同号、不同组不同号：两边的分组是同一个划分。
        _, inv_key = np.unique(p["key_e"][m], axis=0, return_inverse=True)
        inv_key = np.asarray(inv_key).reshape(-1)
        _, inv_eid = np.unique(eid, return_inverse=True)
        inv_eid = np.asarray(inv_eid).reshape(-1)
        key_to_eid = {}
        eid_to_key = {}
        for k, e in zip(inv_key.tolist(), inv_eid.tolist()):
            assert key_to_eid.setdefault(k, e) == e
            assert eid_to_key.setdefault(e, k) == k


def test_capacity_too_small_raises(frames):
    case = frames[0]
    table = case["table"]
    with pytest.raises(ValueError):
        stitch_stream.build_stream(case["prep_ref"], table, capacity_vertices=1)


def test_flipped_direction_changes_triangles(frames):
    case = frames[0]                      # 茶壶：公共边与三角形足够
    p = copy.copy(case["prep_str"])
    table = case["table"]
    start = int(p.q0.size)
    tri_ref = case["tri_ref"]

    # 选一条有三角形产出的公共边，把一个槽位的方向位取反。
    used = stitch._collect_pieces(case["prep_ref"])
    m = used["kind"] == 0
    slot = np.where(used["is_u"], np.where(used["hi"], 0, 1),
                    np.where(used["hi"], 2, 3))
    eids = table["edge_id"][used["orig"][m], slot[m]]
    order = np.argsort(eids, kind="stable")
    pick = None
    for e in np.unique(eids).tolist():
        idx = np.nonzero(eids[order] == e)[0]
        if idx.size >= 2:
            pick = (int(used["orig"][m][order][idx[0]]),
                    int(slot[m][order][idx[0]]))
            break
    assert pick is not None

    bad = {k: np.array(v, copy=True) for k, v in table.items()}
    bad["edge_flip"][pick[0], pick[1]] = ~bad["edge_flip"][pick[0], pick[1]]

    stitch_stream.build_stream(p, bad)
    assert _triangles(p, start) != tri_ref


def _segments(p, gid, Dmax, nGE, per_pair):
    """按 build 的分组逻辑取所有配对，返回 q0/q1/j0/j1/jlast 的数组。"""
    n = p["n"]; num0 = p["num0"]; E = p["E"]
    rank = p["rank"]; orig = p["orig"]; hi = p["hi"]; flip = p["flip"]

    pairs = []
    for g in np.unique(gid).tolist():
        mem = np.nonzero(gid == g)[0]
        if mem.size < 2:
            continue
        if int(g) < nGE:
            for i in range(mem.size):
                for j in range(i + 1, mem.size):
                    if orig[mem[i]] != orig[mem[j]]:
                        pairs.append((int(mem[i]), int(mem[j])))
        else:
            lo = mem[~hi[mem]]
            hh = mem[hi[mem]]
            for a in lo.tolist():
                for b in hh.tolist():
                    pairs.append((int(a), int(b)))

    q0_l, q1_l, j0_l, j1_l, jl_l = [], [], [], [], []
    n_diff_e = 0
    for a, b in pairs:
        if int(E[a]) != int(E[b]):
            n_diff_e += 1
        if per_pair:
            D = max(int(E[a]), int(E[b]))
        else:
            D = int(Dmax[gid[a]])
        top = 1 << D
        nsa = 1 << (D - int(E[a]))
        nsb = 1 << (D - int(E[b]))
        n0a = (top - (int(num0[a]) + int(n[a])) * nsa) if flip[a] else int(num0[a]) * nsa
        n0b = (top - (int(num0[b]) + int(n[b])) * nsb) if flip[b] else int(num0[b]) * nsb
        lo = max(n0a, n0b)
        hi_n = min(n0a + int(n[a]) * nsa, n0b + int(n[b]) * nsb)
        if lo >= hi_n:
            continue
        fine_b = ((int(E[b]) > int(E[a])) or
                  ((int(E[b]) == int(E[a])) and (int(rank[b]) < int(rank[a]))))
        c, f = (a, b) if fine_b else (b, a)
        n0c, nsc = (n0a, nsa) if c == a else (n0b, nsb)
        n0f, nsf = (n0a, nsa) if f == a else (n0b, nsb)
        q0 = -((-(lo - n0c)) // nsc)
        q1 = -((-(hi_n - n0c)) // nsc)
        if q1 <= q0:
            continue
        for q in range(q0, q1):
            nq = n0c + q * nsc
            nq1 = nq + nsc
            a0 = -((-(nq - n0f)) // nsf)
            a1 = -((-(nq1 - n0f)) // nsf)
            q0_l.append(q0); q1_l.append(q1)
            j0_l.append(a0); j1_l.append(a1)
            jl_l.append(min(a1, int(n[f])))
    return (np.asarray(q0_l), np.asarray(q1_l),
            np.asarray(j0_l), np.asarray(j1_l), np.asarray(jl_l),
            int(n_diff_e))


def test_subpatch_order_does_not_change_triangles():
    """片内子片顺序改变时，缝合三角形集合保持一致（新规则：E 相等时 hi 为真的一侧算细侧）。

    用近景茶壶机位（并列的配对足够多），把 prep.subs 在每个面片内倒序后 build_stream，
    三角形集合（按顶点内容比较，见 `_triangle_contents`）与原顺序相同；且流式与整帧
    stitch.build 相同。
    """
    from sru.core import fill, golden, quantize, stitch, stitch_stream

    WIDTH, HEIGHT = 144, 108
    cam = Camera(width=WIDTH, height=HEIGHT, view=look_at((0.0, 1.2, 2.0), (0.0, 0.0, 0.0)))
    ctrl_q, index, basis = quantize.quantize_scene(teapot())
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    order = golden.depth_bucket_order(ctrl_q, index, cam_q)

    def _stream_triangles(prep):
        table = stitch_stream.edge_table(prep.pc_all)
        n0 = int(prep.q0.size)
        stitch_stream.build_stream(prep, table)
        return _triangle_contents(prep, n0)

    # 原顺序
    prep0 = fill.prepare(ctrl_q, index, basis, cam_q, fill.density_from_g(64), order=order)
    tri0 = _stream_triangles(prep0)

    # 片内倒序
    prep_rev = fill.prepare(ctrl_q, index, basis, cam_q, fill.density_from_g(64), order=order)
    subs = list(prep_rev.subs)
    rev = []
    i = 0
    while i < len(subs):
        j = i
        while j < len(subs) and int(subs[j]["orig"]) == int(subs[i]["orig"]):
            j += 1
        rev += subs[i:j][::-1]
        i = j
    # 子片换了位置，顶点与四边形记的子片下标跟着换
    new_rank = np.zeros(len(subs), dtype=np.int64)
    for k, sub in enumerate(rev):
        new_rank[int(sub["rank"])] = k
    prep_rev.subs = rev
    prep_rev.vsub = new_rank[prep_rev.vsub]
    prep_rev.qsub = new_rank[prep_rev.qsub]
    tri_rev = _stream_triangles(prep_rev)
    assert len(tri0) > 0
    assert tri_rev == tri0, "片内倒序改变了三角形集合"

    # 流式与整帧 stitch.build 相同
    p_whole = fill.prepare(ctrl_q, index, basis, cam_q, fill.density_from_g(64), order=order)
    n0w = int(p_whole.q0.size)
    stitch.build(p_whole)
    assert _triangle_contents(p_whole, n0w) == tri0, "流式与整帧不一致"


def test_pair_resolution_equals_group_dmax(frames):
    """`D = max(Ea, Eb)` 与整组 `Dmax` 得到相同的 q0/q1/j0/j1/jlast。"""
    prep = frames[4]["prep_ref"]          # teapot 近景：有幂次不同的边
    p = stitch._collect_pieces(prep)

    nP = int(p["n"].size)
    isE = p["kind"] == 0
    gid = np.zeros(nP, dtype=np.int64)
    nGE = 0
    if bool(isE.any()):
        uniq, inv = np.unique(p["key_e"][isE], axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        lex = np.lexsort(tuple(uniq[:, c] for c in range(11, -1, -1)))
        grank = np.empty(int(uniq.shape[0]), dtype=np.int64)
        grank[lex] = np.arange(int(uniq.shape[0]), dtype=np.int64)
        gid[isE] = grank[inv]
        nGE = int(uniq.shape[0])
    if bool((~isE).any()):
        uniqL, invL = np.unique(p["key_l"][~isE], return_inverse=True)
        gid[~isE] = nGE + np.asarray(invL).reshape(-1)
    Dmax = np.zeros(int(gid.max()) + 1, dtype=np.int64)
    np.maximum.at(Dmax, gid, p["E"])
    assert np.unique(p["E"]).size > 1      # 必须走到「幂次不同」的配对

    group = _segments(p, gid, Dmax, nGE, per_pair=False)
    pair = _segments(p, gid, Dmax, nGE, per_pair=True)
    assert group[5] > 0                   # 有幂次不同的配对
    for x, y in zip(group[:5], pair[:5]):
        assert np.array_equal(x, y)
    assert group[0].size > 0


def test_seam_triangles_use_current_patch(frames):
    """缝合三角形带后到一侧的面片号，三个顶点都在这个面片的参数空间里。"""
    checked = 0
    crossed = 0
    for case in frames:
        prep = case["prep_str"]
        nq = int(prep.q0.size) - int(prep.qseam.sum())
        nv = int(prep.n_vertices)
        assert int(np.asarray(prep.vx).size) == nv + int(prep.n_seam_vertices)
        tri = np.stack([prep.q0[nq:], prep.q1[nq:], prep.q2[nq:]], axis=1)
        if tri.size == 0:
            continue
        qp = np.asarray(prep.qpatch[nq:])
        qs = np.asarray(prep.qsub[nq:])
        # 三个顶点的面片号都等于三角形的面片号
        assert np.array_equal(prep.vpatch[tri], np.repeat(qp[:, None], 3, axis=1))
        # 三角形的子片是三个顶点里最后到的那个
        assert np.array_equal(prep.vsub[tri].max(axis=1), qs)
        # 追加的顶点：位置、深度、法线与某个原顶点相同，且落在当前面片的边界上
        extra = np.arange(nv, nv + int(prep.n_seam_vertices))
        if extra.size:
            crossed += int(extra.size)
            u = prep.vu[extra]
            v = prep.vv[extra]
            assert bool(np.all((u == 0) | (u == 65536) | (v == 0) | (v == 65536)))
            assert bool(np.all((u >= 0) & (u <= 65536) & (v >= 0) & (v <= 65536)))
            key = {}
            for i in range(nv):
                key.setdefault((int(prep.vx[i]), int(prep.vy[i]), int(prep.vd[i]),
                                int(prep.vnx[i]), int(prep.vny[i]), int(prep.vnz[i])), []).append(i)
            for e in extra.tolist():
                k = (int(prep.vx[e]), int(prep.vy[e]), int(prep.vd[e]),
                     int(prep.vnx[e]), int(prep.vny[e]), int(prep.vnz[e]))
                src = key.get(k)
                assert src, "追加的顶点找不到来源"
                assert any(int(prep.vpatch[i]) != int(prep.vpatch[e]) for i in src)
        checked += int(tri.shape[0])
    assert checked > 0 and crossed > 0


def test_seam_vertex_uv_matches_own_edge_vertex():
    """换算出的 (u, v) 就是当前面片自己在公共边同一点上的参数。

    两片共一条边、幂次不同：粗侧顶点一定与细侧某个顶点落在同一个参数点上。先到的是细侧时，
    粗侧（当前面片）自己的边界顶点带着它的 (u, v)；把提交顺序反过来，当前面片换成细侧，
    先到的粗侧顶点换算过去的 (u, v) 必须等于细侧自己在那一点的顶点的 (u, v)。
    """
    cam = Camera(width=WIDTH, height=HEIGHT, view=look_at((0.0, 2.2, 4.0), (0.0, 0.0, 0.0)))
    ctrl_q, index, basis = quantize.quantize_scene(teapot())
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    n_checked = 0
    for order in (None, np.arange(len(index))[::-1].copy()):
        prep = fill.prepare(ctrl_q, index, basis, cam_q, fill.density_from_g(64), order=order)
        nv = int(prep.n_vertices)
        table = stitch_stream.edge_table(prep.pc_all)
        stitch_stream.build_stream(prep, table)
        own = {}
        for i in range(nv):
            u, v = int(prep.vu[i]), int(prep.vv[i])
            if u in (0, 65536) or v in (0, 65536):
                own[(int(prep.vpatch[i]), u, v)] = i
        for e in range(nv, nv + int(prep.n_seam_vertices)):
            k = (int(prep.vpatch[e]), int(prep.vu[e]), int(prep.vv[e]))
            i = own.get(k)
            if i is None:
                continue        # 当前面片在这个参数点上没有自己的顶点（它是粗侧）
            # 同一个几何点：两侧各自求值，位置最多差几个 Q4 单位
            assert abs(int(prep.vx[e]) - int(prep.vx[i])) <= 8
            assert abs(int(prep.vy[e]) - int(prep.vy[i])) <= 8
            n_checked += 1
    assert n_checked > 20
