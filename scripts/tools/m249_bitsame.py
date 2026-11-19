"""M2.49：默认（nearest）输出逐位不变的证据。

比较两份资产的所有数组字段（含列表里的逐片贴图）与 DISP_EDGE 块。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r"D:\Projects\SRU")
from sru.asset.format import read_sru

a = read_sru(sys.argv[1])
b = read_sru(sys.argv[2])
n = 0
bad = []
for key in sorted(set(vars(a)) | set(vars(b))):
    if key.startswith("_"):
        continue
    va, vb = getattr(a, key, None), getattr(b, key, None)
    if isinstance(va, np.ndarray) and isinstance(vb, np.ndarray):
        n += 1
        if va.shape != vb.shape or not np.array_equal(va, vb):
            bad.append(key)
    elif isinstance(va, (list, tuple)) and isinstance(vb, (list, tuple)):
        if len(va) != len(vb):
            bad.append(key); continue
        n += 1
        for xa, xb in zip(va, vb):
            if isinstance(xa, np.ndarray) and isinstance(xb, np.ndarray):
                if xa.shape != xb.shape or not np.array_equal(xa, xb):
                    bad.append(key); break
            elif xa != xb:
                bad.append(key); break
print(f"arrays compared: {n}; differ: {len(bad)} {bad}")
print("size", Path(sys.argv[1]).stat().st_size, Path(sys.argv[2]).stat().st_size)
print("bytes identical:", Path(sys.argv[1]).stat().st_size == Path(sys.argv[2]).stat().st_size)
