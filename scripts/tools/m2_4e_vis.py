"""按类别统计原网格在三个验收镜头里的可见像素数（用来定 Mesh.weight）。"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path('.').resolve()))
sys.path.insert(0, str(Path('scripts').resolve()))
from sru.asset.parts import build_unit_set, load_model
import m2_4b_eval as ev

m = load_model(Path('../deepseek-chan-vrm/DeepSeek-chan.vrm'))
us = build_unit_set(m)
units = list(us.units)
cats, _ = ev.category_table()
out = {}
for preset in ("upper", "face", "full"):
    cam = ev.make_camera(preset)
    mask, cat, depth = ev.rasterize_ref(units, cam, cats)
    tot = mask.sum()
    row = {}
    for i, c in enumerate(cats):
        n = int((cat == i).sum())
        if n:
            row[c] = n
    out[preset] = {"total": int(tot), "pixels": row}
    print(preset, "total", int(tot))
    for c, n in sorted(row.items(), key=lambda x: -x[1]):
        print(f"   {c:16s} {n:7d} {n / tot * 100:6.2f}%")
import json
Path('tmp/m2_4e_visibility.json').write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')
