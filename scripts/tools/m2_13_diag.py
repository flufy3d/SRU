import json, sys
from pathlib import Path
import numpy as np
d = json.load(open('tmp/cage_grid/5000/_summary.json', encoding='utf-8'))
print('total', d['control_points'], 'quads', d['quads'], 'routes', d['route_counts'])
rows = [c for c in d['components'] if c['unit'] == 'upper_body_Body_p0']
for c in sorted(rows, key=lambda r: r['comp']):
    print(f"c{c['comp']:2d} target={c['target']:4d} actual={c['actual']:4d} quads={c['quads']:4d} "
          f"route={c['route']:14s} tris={c.get('tris_as_quads', 0)} crease={c.get('crease_edges', 0)} "
          f"res={c.get('residual_median_mm', 0):.2f}/{c.get('residual_p95_mm', 0):.2f}")
