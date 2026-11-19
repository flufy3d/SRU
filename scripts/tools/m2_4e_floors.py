"""最小复现：simplify_group 的 floors 在预消三角形阶段不被尊重。

一个 20×8 的四边网格条带，最后两列是三角形（模拟 pair_quads 剩下的三角形）。
把它和另一片很平的大网格放进同一个 simplify_group，总目标设为 260（两片合计 320 顶点），
第一片 floors=140。如果 floors 生效，第一片不应低于 140。
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path('.').resolve()))
from sru.asset import quadsimp


def strip(nu=20, nv=8):
    v, q = [], []
    for j in range(nv):
        for i in range(nu):
            v.append([i * 0.01, j * 0.01, 0.0])
    idx = lambda i, j: j * nu + i
    for j in range(nv - 1):
        for i in range(nu - 1):
            q.append([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)])
    return np.asarray(v, float), np.asarray(q, np.int64)


def plate(n=12, size=0.2):
    v, t = [], []
    for j in range(n):
        for i in range(n):
            v.append([i * size / n, j * size / n, 0.5])
    idx = lambda i, j: j * n + i
    for j in range(n - 1):
        for i in range(n - 1):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            t.append([a, b, c])
            t.append([a, c, d])
    return np.asarray(v, float), np.asarray(t, np.int64)


def mesh(v, quads, tris):
    return quadsimp.build_mesh(v, np.asarray(tris, np.int64).reshape(-1, 3), quads, tris)


v1, q1 = strip()
t1 = np.zeros((0, 3), np.int64)
m1 = mesh(v1, q1, t1)
# 第二片：有大量三角形的小块
v2, t2 = plate()
m2 = quadsimp.build_mesh(v2, t2, np.zeros((0, 4), np.int64), t2)
n1, n2 = len(m1.v), len(m2.v)
print("before", n1, n2, "total", n1 + n2)
inter = []
tau = quadsimp.simplify_group([m1, m2], 260, floors=[140, 4], history=inter)
print("history first/last", inter[:2], inter[-2:])
def live(m):
    return quadsimp._live_vertices(m)
print("after", live(m1), live(m2), "tau", tau)
assert live(m1) >= 140, f"floors 没生效：第一片只剩 {live(m1)} 点（下限 140）"
