"""最小复现：simplify_group 在分量卡住时返回的顶点数可以高于 total_target（不报错、不告警）。

一条 20x8 的四边网格（160 点）收缩到 1 点：最后剩一个四边面（4 点）就再也抽不动，
函数在 tau=1.12 处返回，总数 4 > target 1。本轮真实例子是「唇 + 眼白」那份 149 点预算：
眼白两只各 137 点、唇 12 点，实得 286 点。调用方必须自己检查总数。
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path('.').resolve()))
from sru.asset import quadsimp

nu, nv = 20, 8
v = np.array([[i * 0.01, j * 0.01, 0.0] for j in range(nv) for i in range(nu)], float)
idx = lambda i, j: j * nu + i
q = np.array([[idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)]
              for j in range(nv - 1) for i in range(nu - 1)], np.int64)
m = quadsimp.build_mesh(v, np.zeros((0, 3), np.int64), q, np.zeros((0, 3), np.int64))
hist = []
tau = quadsimp.simplify_group([m], 1, history=hist)
total = quadsimp._live_vertices(m)
print('target 1, actual', total, 'tau', round(float(tau), 4), 'history tail', hist[-1])
assert total > 1, '没有卡住就不是这个复现'
