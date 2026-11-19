"""头发组收缩历史：主发块/摇摆束在每档 tau 的点数，权重的影响。"""
import sys, importlib.util, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path('.').resolve()))
spec = importlib.util.spec_from_file_location('cage_script', 'scripts/m2_4b_cage.py')
mod = importlib.util.module_from_spec(spec); sys.modules['cage_script'] = mod
spec.loader.exec_module(mod)
from sru.asset.parts import build_unit_set, load_model

model = load_model(mod.DEFAULT_MODEL)
units = list(build_unit_set(model).units)
for w in (3.2, 7.0, 14.0):
    mod.VIS_WEIGHT['头发-主发块'] = w
    built, info = mod.build_quadsimp_cages(units, 2760, mod._HAIR, verbose=False, model=model)
    hist = info['history']
    main = [h[1] for h in hist]
    print(f"weight {w}: tau_end {info['tau']:.4f} total {info['control_points']} totals@taus {main[:3]}...{main[-2:]}")
    rows = {k: [(r['comp'], r['actual']) for r in v[3]] for k, v in built.items()}
    print('  main pts', sum(a for _, a in rows.get('hair_main_Hair_p0', [])),
          'springs', sum(sum(a for _, a in v) for k, v in rows.items() if 'spring' in k))
