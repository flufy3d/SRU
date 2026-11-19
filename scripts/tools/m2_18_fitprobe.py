"""fit 对 hair_main 为什么不动：数一下 targets 的命中数。"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path('.').resolve()))
from sru.asset.cage import load_units
from sru.asset import fit as fitmod

u = [x for x in load_units(5000) if x.safe_name == 'hair_main_Hair_p0'][0]
u.no_fit = False
P, stats = fitmod.fit_unit(u, n_samples=8, iterations=1, verbose=False)
d = np.abs(P - np.asarray(u.vertices)).max()
print('max vertex move', float(d))
print('stats', {k: v for k, v in stats.items() if not isinstance(v, (list, dict))})
