"""M2.50 单零件扫描的并行调度（实验用）。

每个任务 = (mode, part, ratio)，调用一次 scripts/m2_42_rd.py；已有缓存的档会直接复用。
"""
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path("D:/Projects/SRU")
PY = str(REPO / ".venv" / "Scripts" / "python.exe")

PARTS = ["衣服-裙摆", "配饰-丝带", "头部-后脑皮肤", "头发-摇摆束", "脸皮", "身体皮肤"]
RATIOS = ["1.0", "0.8", "0.7", "0.6", "0.5"]

jobs = []
# base 只缺 0.7（其余档在 tmp/rd49/nearest 的缓存里）；身体皮肤整条都缺
for part in PARTS:
    if part == "身体皮肤":
        jobs += [("base", part, r) for r in RATIOS]
    else:
        jobs.append(("base", part, "0.7"))
# displaced 全部要
for part in PARTS:
    jobs += [("displaced", part, r) for r in RATIOS]


def run(job):
    mode, part, ratio = job
    log = REPO / "tmp" / "m250_logs" / f"rd_{mode}_{part}_{ratio}.log"
    t0 = time.time()
    cmd = [PY, "-X", "utf8", "scripts/m2_42_rd.py", "--parts", part,
           "--ratios", ratio, "--disp-mode", "shared", "--color-sample", mode,
           "--out-root", f"tmp/rd50/{mode}", "--skip-images"]
    with open(log, "w", encoding="utf-8") as fh:
        p = subprocess.run(cmd, cwd=str(REPO), stdout=fh, stderr=subprocess.STDOUT)
    print(f"{mode:9s} {part:12s} {ratio} -> rc={p.returncode} "
          f"{time.time()-t0:.0f}s", flush=True)
    return p.returncode


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    print(f"{len(jobs)} jobs, {n} workers", flush=True)
    with ThreadPoolExecutor(max_workers=n) as ex:
        list(ex.map(run, jobs))
    print("ALL DONE", flush=True)
