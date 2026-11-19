import sys
sys.path.insert(0, "D:/Projects/SRU"); sys.path.insert(0, "D:/Projects/SRU/scripts")
import m2_42_rd as RD
RD.main(["--parts", "身体皮肤", "脸皮", "头发-主发块",
         "--ratios", "1.0", "--disp-mode", "zero", "--no-quadsimp-1",
         "--out-root", "tmp/rd46_before", "--backend", "cuda"])
