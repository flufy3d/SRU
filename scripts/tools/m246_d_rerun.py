import sys
sys.path.insert(0, "D:/Projects/SRU"); sys.path.insert(0, "D:/Projects/SRU/scripts")
import m2_42_rd as RD
from sru.asset import bake as B
B.DISP_CAP_MODE = "patch"          # 与 M2.45 / rd45 的扫描同一套每片上限规则
RD.main(["--parts", "头发-主发块", "--ratios", "1.0", "0.5",
         "--disp-mode", "shared", "--no-quadsimp-1",
         "--out-root", "tmp/rd46", "--backend", "cuda"])
