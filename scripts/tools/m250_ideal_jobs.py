"""M2.50：批量跑 scripts/m2_50_ideal.py（单零件 取色位置/贴图分辨率 拆分）。"""
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path("D:/Projects/SRU")
PY = str(REPO / ".venv" / "Scripts" / "python.exe")
PARTS = ["衣服-裙摆", "配饰-丝带", "头部-后脑皮肤", "头发-摇摆束", "脸皮", "身体皮肤"]
RATIOS = ["1.0", "0.8", "0.7", "0.6", "0.5"]


def run(job):
    part, ratio = job
    b = REPO / "tmp" / "rd50" / "base" / part / ratio / "asset.sru"
    d = REPO / "tmp" / "rd50" / "displaced" / part / ratio / "asset.sru"
    if not (b.exists() and d.exists()):
        return f"skip {part} {ratio}"
    log = REPO / "tmp" / "m250_logs" / f"ideal_{part}_{ratio}.log"
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        p = subprocess.run([PY, "-X", "utf8", "scripts/m2_50_ideal.py", "--part", part,
                            "--ratio", ratio, "--asset-base", str(b),
                            "--asset-displaced", str(d)],
                           cwd=str(REPO), stdout=fh, stderr=subprocess.STDOUT)
    return f"{part} {ratio} rc={p.returncode} {time.time()-t0:.0f}s"


if __name__ == "__main__":
    jobs = [(p, r) for p in PARTS for r in RATIOS]
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    with ThreadPoolExecutor(max_workers=n) as ex:
        for msg in ex.map(run, jobs):
            print(msg, flush=True)
    print("ALL DONE", flush=True)
