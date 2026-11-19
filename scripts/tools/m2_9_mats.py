from pathlib import Path
import sys
sys.path.insert(0, str(Path('.').resolve()))
from sru.asset.parts import build_unit_set, load_model
m = load_model(Path('../deepseek-chan-vrm/DeepSeek-chan.vrm'))
print('materials', len(m.materials))
for i, mt in enumerate(m.materials):
    print(f'{i:3d} {mt.name:32s} double_sided={mt.double_sided}')
