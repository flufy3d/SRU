import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path('.').resolve()))
d = np.load('tmp/cage_grid/5000/upper_body_Body_p0.npz')
q = np.asarray(d['quads'], np.int64); v = np.asarray(d['vertices']); cc = np.asarray(d['cage_comp'])
sel = cc[q[:, 0]] == 13
qg = q[sel]
print('gem faces', len(qg), 'degenerate', int((qg[:, 2] == qg[:, 3]).sum()), 'points', len(np.unique(qg)))
from collections import Counter
cnt = Counter()
for f in qg:
    for i in range(4):
        a, b = int(f[i]), int(f[(i+1) % 4])
        if a == b:
            continue
        cnt[(min(a, b), max(a, b))] += 1
open_e = [k for k, c in cnt.items() if c == 1]
print('open edges', len(open_e))
