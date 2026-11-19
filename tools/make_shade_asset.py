#!/usr/bin/env python
"""M4.1：把正式资产重写成带 MToon 材质表的 0.5.1 资产（不重烘几何）。

  .venv/Scripts/python.exe -m tools.make_shade_asset \
      --base tmp/mingyue_5000.sru --out tmp/m41_shade.sru

只替换 MATERIAL 块和文件头版本；PATCH/CTRL/BAKE/... 逐字节不变。这样
M4.1 的图用的是正式资产的同一份几何与烘焙，不会因为重编引入差异。
正式资产本身不覆盖。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sru.asset.cage import load_units  # noqa: E402
from sru.asset.format import (CHUNK_MATERIAL, FORMAT_VERSION_MATERIAL,  # noqa: E402
                              MAGIC, read_sru)
from sru.asset.shade_table import build_shade_materials  # noqa: E402
from sru.asset.vrm import load_vrm  # noqa: E402
from sru.shading.shade import runtime_params  # noqa: E402


DEFAULT_MODEL = REPO.parent / "deepseek-chan-vrm" / "DeepSeek-chan.vrm"


def chunks(path: Path) -> dict[int, tuple[int, str]]:
    """chunk 类型 -> (长度, payload MD5)，用来证明只有 MATERIAL 变了。"""
    data = path.read_bytes()
    off = 20
    out = {}
    while off < len(data):
        t, ln = struct.unpack("<II", data[off:off + 8])
        off += 8
        payload = data[off:off + ln]
        off += ln
        crc = struct.unpack("<I", data[off:off + 4])[0]
        off += 4
        if (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
            raise SystemExit(f"chunk {t} CRC 错")
        out[t] = (ln, hashlib.md5(payload).hexdigest())
    return out


def rewrite_material(src: Path, dst: Path, materials: list[dict]) -> None:
    """只改文件头版本和 MATERIAL 块，其余 chunk 原样复制。

    不能走 `read_sru` + `write_sru`：BAKE 的 BC1 颜色块读出来会解码成 RGB565，
    再写回时重新选端点，字节不会与原文件相同（内容等价但无法做逐字节对账）。
    """
    data = src.read_bytes()
    off = 20
    out = bytearray(data[:20])
    struct.pack_into("<I", out, 4, FORMAT_VERSION_MATERIAL)
    payload = json.dumps(list(materials), ensure_ascii=False).encode("utf-8")
    seen_material = False
    while off < len(data):
        t, ln = struct.unpack("<II", data[off:off + 8])
        body = data[off + 8:off + 8 + ln]
        off += 8 + ln
        crc = struct.unpack("<I", data[off:off + 4])[0]
        off += 4
        if (zlib.crc32(body) & 0xFFFFFFFF) != crc:
            raise SystemExit(f"源文件 chunk {t} CRC 错")
        if t == CHUNK_MATERIAL:
            body = payload
            seen_material = True
        out += struct.pack("<II", t, len(body)) + body + struct.pack(
            "<I", zlib.crc32(body) & 0xFFFFFFFF)
    if not seen_material:
        raise SystemExit("源文件没有 MATERIAL 块")
    dst.write_bytes(bytes(out))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="M4.1 生成带材质表的资产")
    ap.add_argument("--base", type=Path, default=REPO / "tmp" / "mingyue_5000.sru")
    ap.add_argument("--out", type=Path, default=REPO / "tmp" / "make_shade_asset" / "mingyue_5000_shade.sru")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--budget", type=int, default=5000)
    ap.add_argument("--cage-dir", type=Path, default=REPO / "tmp" / "cage_grid" / "5000")
    ap.add_argument("--materials-json", type=Path,
                    default=REPO / "tmp" / "make_shade_asset" / "materials.json")
    args = ap.parse_args(argv)
    if args.out.resolve() == args.base.resolve():
        raise SystemExit("--out 不能覆盖正式资产")

    asset = read_sru(args.base)
    old_material_ids = np.asarray(asset.patch_material, dtype=np.int64).copy()
    old_cats = [m.get("category") for m in asset.materials]
    units = load_units(args.budget, root=args.cage_dir)
    model = load_vrm(args.model)
    rows = build_shade_materials(model, units, old_cats)
    for r in rows:
        r["runtime"] = runtime_params(r)
    asset.materials = rows
    if not np.array_equal(old_material_ids, np.asarray(asset.patch_material,
                                                      dtype=np.int64)):
        raise SystemExit("PATCH material 号被改动了——材质表顺序与资产不一致")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rewrite_material(args.base, args.out, rows)
    args.materials_json.parent.mkdir(parents=True, exist_ok=True)
    args.materials_json.write_text(json.dumps(rows, indent=1, ensure_ascii=False),
                                   encoding="utf-8")

    a = chunks(args.base)
    b = chunks(args.out)
    changed = [t for t in sorted(set(a) | set(b)) if a.get(t) != b.get(t)]
    print(json.dumps({
        "base": str(args.base), "out": str(args.out),
        "base_md5": hashlib.md5(args.base.read_bytes()).hexdigest(),
        "out_md5": hashlib.md5(args.out.read_bytes()).hexdigest(),
        "base_size": args.base.stat().st_size,
        "out_size": args.out.stat().st_size,
        "chunks_changed": changed,
        "material_chunk_changed": CHUNK_MATERIAL in changed,
        "patches": int(asset.num_patches),
        "materials": len(rows),
        "material_ids_unchanged": True,
        "materials_json": str(args.materials_json),
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
