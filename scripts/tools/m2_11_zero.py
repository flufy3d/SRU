import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path('.').resolve())); sys.path.insert(0, str(Path('scripts').resolve()))
import m1_7c_reference as ref3
from sru import fill
for preset in ('upper',):
    case = ref3.mingyue_cases([preset], asset_path='tmp/mingyue_5000.sru')[0]
    prep = fill.prepare(case.ctrl_q, case.index, case.basis, case.cam_q,
                        fill.density_from_g(4 * 16, 0))
    nz = (np.asarray(prep.vnx) == 0) & (np.asarray(prep.vny) == 0) & (np.asarray(prep.vnz) == 0)
    print(preset, 'vertices', len(prep.vpatch), 'zero-normal vertices', int(nz.sum()),
          'patches with zero normal', len(np.unique(np.asarray(prep.vpatch)[nz])))
