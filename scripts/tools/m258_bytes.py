#!/usr/bin/env python
"""M2.58：一份 .sru 的字节拆分（按 chunk + BAKE 内部再拆）。

    python tmp/m258_bytes.py --asset tmp/m258_int.sru --json tmp/m258_int_bytes.json

输出：控制点 / 面片表 / 模板 / 骨骼 / 表情 / 材质 / 摇摆 / 元数据 / 裁剪 /
烘焙（位移 / 颜色 / alpha / 等级表）/ 共享边列 / 纹理 / chunk 头与 CRC。
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sru.asset.format import read_sru  # noqa: E402
from sru.asset.render import bake_bytes  # noqa: E402

NAMES = {1: "ctrl", 2: "patch", 3: "texture", 4: "skin", 5: "expr",
         6: "material", 7: "spring", 8: "meta", 9: "stencil", 10: "trim",
         11: "bake", 12: "disp_edge"}


def chunk_sizes(path: Path):
    data = path.read_bytes()
    off = 20
    out = {}
    while off < len(data):
        ctype, length = struct.unpack("<II", data[off:off + 8])
        out[NAMES.get(ctype, f"chunk{ctype}")] = int(length) + 12
        off += 8 + length + 4
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", type=Path, required=True)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    asset = read_sru(a.asset)
    size = int(a.asset.stat().st_size)
    chunks = chunk_sizes(a.asset)
    b = bake_bytes(asset)
    de = asset.disp_edge
    edge_sub = 0
    if de is not None:
        cols = np.asarray(de["edge_cols"])
        edge_sub = int(cols.shape[0] * cols.shape[1] + 4 * int(de["edge_len"].size)
                       + np.asarray(de["vert_disp"]).size
                       + 4 * np.asarray(de["vert_step_q16"]).size
                       + 4 * 4 * int(asset.num_patches) + 5 * int(asset.num_patches))
    edge = int(chunks.get("disp_edge", 0))
    ctrl = int(chunks.get("ctrl", 0))
    patch = int(chunks.get("patch", 0)) + int(chunks.get("stencil", 0))
    bake_chunk = int(chunks.get("bake", 0))
    overhead = 12 + 8  # chunk 头 + CRC + BAKE 自身的 8 B 头
    out = {
        "asset": str(a.asset), "file_bytes": size,
        "version": hex(struct.unpack("<I", a.asset.read_bytes()[4:8])[0]),
        "chunks": chunks,
        "control_points": ctrl,
        "patch_table": patch,
        "bake_disp": b["disp"],
        "bake_color": b["color"],
        "bake_alpha": b["alpha"],
        "bake_level_tables": b["level_tables"],
        "bake_header_overhead": overhead,
        "bake_chunk_total": bake_chunk,
        "disp_edge_cols": edge,
        "disp_edge_samples_only": int(edge_sub),
        "other_chunks": int(sum(v for k, v in chunks.items()
                                if k not in ("ctrl", "patch", "stencil", "bake",
                                             "disp_edge"))),
        "level_hist_color": {int(k): int(v) for k, v in
                             zip(*np.unique(asset.level_log2_tables()[0],
                                            return_counts=True))},
        "level_hist_disp": {int(k): int(v) for k, v in
                            zip(*np.unique(asset.level_log2_tables()[1],
                                           return_counts=True))},
        "patches": int(asset.num_patches),
        "control_point_count": int(asset.num_control_points),
    }
    # 自检：拆分之和 == 文件字节
    total = (ctrl + patch + bake_chunk + edge + out["other_chunks"] + 20)
    out["sum_check"] = int(total)
    print(json.dumps(out, indent=1, ensure_ascii=False))
    if a.json:
        a.json.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        print("saved", a.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
