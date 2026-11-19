"""M2.45：不裂复检（数据级 + M3.4 口径破洞），读 tmp/rd45。"""
import json
import sys
from pathlib import Path

REPO = Path(r"D:\Projects\SRU")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import scripts.m2_44_shared as S  # noqa: E402

S.OUT_NEW = REPO / "tmp" / "rd45"

cmd = sys.argv[1]
parts = sys.argv[2].split(",")
ratios = sys.argv[3].split(",")
res = {}
for part in parts:
    for ratio in ratios:
        r = S.seam_stats(part, ratio) if cmd == "seam" else S.hole_stats(part, ratio)
        res[f"{part}/{ratio}"] = r
        print(part, ratio, json.dumps(r, ensure_ascii=False)[:900], flush=True)
out = REPO / "tmp" / "rd45" / "check"
out.mkdir(parents=True, exist_ok=True)
(out / f"{cmd}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False),
                                 encoding="utf-8")
