#!/usr/bin/env python
"""用主机运行时库（`board/host/sru_rt.h`，C）重跑上板运行包，核对帧逐位一致。

运行包由 `python -m tools.board_run export <用例> <目录>` 导出（op 序列 + A 路预装区 +
期望帧）。这里**不回放 op 序列**，而是让运行时库自己做主机该做的事，运行包只用来
提供「这一帧的输入」和「期望帧」：

1. 资产：C 读 `.sru`、排 DDR 映像、算七张表；与运行包里的映像预装区、op 序列里写表的
   值逐字节核对（茶壶没有 `.sru`：常数表由 C 给，面片表 / 材质表取 op 序列里写的值）。
2. 每帧参数：相机、开关、基址取自 op 序列的寄存器写；着色配置拆成整数后由 C 重新打包，
   与 op 序列里写的 22 个字核对。
3. 上板（或 `--mock` 模拟后端）：`sru_dev_open`（含核心软复位）→ 装映像 → 写表 →
   写每帧参数（逐个读回）→ 根面片表进槽 0 → 渲染到帧槽 0 → 读回 → 与期望帧逐字节比较。
   `--frames N` 时连续渲 N 帧，根面片槽与帧槽轮流用 0 / 1，每帧都比较。

用法：

    python -m tools.board_rt tmp/board_run/core_teapot_l2
    python -m tools.board_rt tmp/board_run/core_mingyue_upper_l2 --frames 4
    python -m tools.board_rt tmp/board_run/core_teapot_l2 --mock      # 不要板卡

返回码：0 全部逐位一致；4 帧不一致；2 用法 / 运行包问题；3 核对或设备错误。
打印 `RT_FRAME k: MATCH|MISMATCH` 与 `RT_TIMING`（各步主机耗时）。
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from sru.board import coreregs, rt  # noqa: E402

OP_WRITE = 0
DEFAULT_ASSET = REPO / "tmp" / "m41_shade.sru"


class RtRunError(Exception):
    def __init__(self, message: str, code: int = 3) -> None:
        super().__init__(message)
        self.code = code


# --------------------------------------------------------------------------- 读运行包

def read_ops(path: Path) -> list[tuple[int, int, int]]:
    """ops.bin → [(op, 字地址, 写值)]。"""
    raw = path.read_bytes()
    if len(raw) % 24:
        raise RtRunError(f"{path} 的长度不是 24 的倍数", 2)
    return [struct.unpack_from("<6I", raw, i)[:3] for i in range(0, len(raw), 24)]


def frame_inputs(ops) -> tuple[dict, dict]:
    """从 op 序列取出启动前的寄存器值与写进去的七张表。

    表按核心的写入口语义回放：`TBL_SEL` 选表，`TBL_ADDR` 给下标，`TBL_WDATA0..7` 给数据，
    `TBL_WE` 写一项。只看第一次 `CTRL.start` 之前的写（运行包只有一帧）。
    """
    a = coreregs.addr
    names = {r.addr: r.name for r in coreregs.REGS}
    regs: dict[str, int] = {}
    tables = {name: {} for name in coreregs.TABLE_NAMES.values()}
    wdata = [0] * 8
    sel = addr = 0
    for op, waddr, val in ops:
        if op != OP_WRITE:
            continue
        if waddr == a("CTRL") and (val >> coreregs.CTRL_START) & 1:
            break
        if waddr == a("TBL_SEL"):
            sel = val
        elif waddr == a("TBL_ADDR"):
            addr = val
        elif a("TBL_WDATA0") <= waddr <= a("TBL_WDATA7"):
            wdata[waddr - a("TBL_WDATA0")] = val
        elif waddr == a("TBL_WE"):
            name = coreregs.TABLE_NAMES[sel]
            words = (coreregs.TABLE_BITS[name] + 31) // 32
            tables[name][addr] = sum(wdata[k] << (32 * k) for k in range(words))
        else:
            regs[names[waddr]] = val
    out_tables = {}
    for name, rows in tables.items():
        n = coreregs.TABLE_ROWS[name]
        out_tables[name] = [int(rows.get(i, 0)) for i in range(n)]
    return regs, out_tables


def scfg_from_regs(regs: dict) -> dict:
    """着色配置的 22 个寄存器字 → `tools.rtl.cases_core` 的 scfg 字典（逆打包）。"""
    def big(prefix: str, n: int) -> int:
        return sum(int(regs[f"{prefix}{k}"]) << (32 * k) for k in range(n))

    def sx(v: int, bits: int) -> int:
        v &= (1 << bits) - 1
        return v - (1 << bits) if v >> (bits - 1) else v

    ld, lw = big("LIGHT_DIR", 5), big("LIGHT_W", 6)
    hd, sky, gnd = big("HEMI_DIR", 2), big("HEMI_SKY", 2), big("HEMI_GROUND", 2)
    s = {}
    for i in range(3):
        for k, ax in enumerate("xyz"):
            s[f"l{i}{ax}"] = sx(ld >> (16 * (3 * i + k)), 16)
        for c in range(3):
            s[f"w_{i}_{c}"] = (lw >> (21 * (3 * i + c))) & ((1 << 21) - 1)
    for k, ax in enumerate(("hx", "hy", "hz")):
        s[ax] = sx(hd >> (16 * k), 16)
    for c, ch in enumerate("rgb"):
        s[f"sky_{ch}"] = (sky >> (21 * c)) & ((1 << 21) - 1)
        s[f"gnd_{ch}"] = (gnd >> (21 * c)) & ((1 << 21) - 1)
    s.update(inv2f=int(regs["SHADE_INV2F"]), width=int(regs["SHADE_W"]),
             height=int(regs["SHADE_H"]), bg=int(regs["SHADE_BG"]),
             unlit_eyes=int(regs["SHADE_UNLIT_EYES"]) & 1)
    return s


SHADE_NAMES = ([f"LIGHT_DIR{i}" for i in range(5)] + [f"LIGHT_W{i}" for i in range(6)]
               + ["HEMI_DIR0", "HEMI_DIR1", "HEMI_SKY0", "HEMI_SKY1", "HEMI_GROUND0",
                  "HEMI_GROUND1", "SHADE_INV2F", "SHADE_W", "SHADE_H", "SHADE_BG",
                  "SHADE_UNLIT_EYES"])


def _region(pkg: Path, manifest: dict, word_addr: int) -> bytes | None:
    for r in manifest["regions"]:
        if int(r["word_addr"]) == word_addr:
            return (pkg / r["file"]).read_bytes()
    return None


# --------------------------------------------------------------------------- 主流程

def prepare(pkg: Path, asset_path: Path | None, mock: bool) -> dict:
    """离线部分：C 算映像 / 表 / 着色打包，并与运行包核对。返回上板要用的东西。"""
    manifest = json.loads((pkg / "manifest.json").read_text(encoding="utf-8"))
    regs, op_tables = frame_inputs(read_ops(pkg / manifest["ops"]))
    sw = int(regs["CFG_SWITCH"])
    tex_base = int(regs["CFG_TEX_BASE"])
    uses_asset = bool(sw & (rt.SW_DISP | rt.SW_COLOR | rt.SW_OWNER))
    checks = []

    tables = rt.const_tables(mock)
    image = b""
    asset_cfg = {"tex_base": tex_base, "dir_words": int(regs["CFG_DIR_WORDS"]),
                 "bnd_base": int(regs["CFG_BND_BASE"])}
    if uses_asset:
        path = asset_path or DEFAULT_ASSET
        if not path.is_file():
            raise RtRunError(f"运行包用到资产，但 {path} 不存在（用 --asset 指定）", 2)
        t0 = time.perf_counter()
        asset = rt.Asset(path, mock)
        image, meta = asset.image()
        c_tables = asset.tables()
        cfg = asset.cfg(tex_base)
        checks.append(f"C 读资产 + 排映像 + 建表 {time.perf_counter() - t0:.3f} s")
        want = _region(pkg, manifest, tex_base)
        if want is None:
            raise RtRunError(f"运行包里没有起于字地址 {tex_base:#x} 的映像区", 2)
        if image != want:
            raise RtRunError(f"C 排的映像（{len(image)} B）与运行包的映像区（{len(want)} B）不同")
        checks.append(f"映像 {len(image)} 字节与运行包逐字节相同")
        for key in ("dir_words", "bnd_base"):
            if cfg[key] != asset_cfg[key]:
                raise RtRunError(f"资产配置 {key}：C {cfg[key]:#x}，运行包 {asset_cfg[key]:#x}")
        for name in ("disp_en", "owner_en", "color_en"):
            bit = {"disp_en": rt.SW_DISP, "owner_en": rt.SW_OWNER, "color_en": rt.SW_COLOR}[name]
            if bool(cfg[name]) != bool(sw & bit):
                raise RtRunError(f"资产开关 {name}：C {cfg[name]}，运行包 {int(bool(sw & bit))}")
        asset_cfg = cfg
        for name in ("pm", "mat"):
            if list(c_tables[name]) != op_tables[name]:
                raise RtRunError(f"C 建的表 {name} 与运行包写的不同")
        for i in range(rt.PM_ROWS):
            tables.pm[i] = int(c_tables["pm"][i])
        for i, row in enumerate(c_tables["mat"]):
            for k in range(rt.MAT_WORDS):
                tables.mat[i][k] = (int(row) >> (32 * k)) & 0xFFFFFFFF
        checks.append("面片 → 材质表、材质表与运行包相同（C 从 .sru 算出）")
    else:
        # 茶壶：没有 .sru，面片表 / 材质表用运行包写的值。
        for i in range(rt.PM_ROWS):
            tables.pm[i] = op_tables["pm"][i]
        for i in range(rt.MAT_ROWS):
            for k in range(rt.MAT_WORDS):
                tables.mat[i][k] = (op_tables["mat"][i] >> (32 * k)) & 0xFFFFFFFF
        checks.append("没有资产：面片表 / 材质表取运行包写的值")
    c_const = rt.tables_to_dict(tables)
    for name in ("lut", "rlut", "s2l", "l2s", "rsq"):
        if list(c_const[name]) != op_tables[name]:
            raise RtRunError(f"C 的常数表 {name} 与运行包写的不同")
    checks.append("五张常数表与运行包相同")

    scfg = scfg_from_regs(regs)
    words = rt.shade_pack(scfg, mock)
    want_words = [int(regs[n]) for n in SHADE_NAMES]
    if words != want_words:
        raise RtRunError(f"C 打包的着色配置与运行包不同：{words} / {want_words}")
    checks.append("着色配置 22 个字由 C 打包，与运行包相同")

    cam = {"focal": regs["CAM_FOCAL"], "near16": regs["CAM_NEAR16"],
           "near16_ctrl": regs["CAM_NEAR16_CTRL"], "width": regs["CAM_WIDTH"],
           "height": regs["CAM_HEIGHT"], "g_q4": regs["CFG_G_Q4"],
           "bspline": sw & rt.SW_BSPLINE}
    patch_base = int(regs["PATCH_BASE"])
    count = int(regs["PATCH_COUNT"])
    patches = _region(pkg, manifest, patch_base)
    if patches is None or len(patches) < count * rt.PATCH_BYTES:
        raise RtRunError(f"运行包里没有 {count} 片的根面片表（字地址 {patch_base:#x}）", 2)
    expect = (pkg / manifest["expect_frame"]).read_bytes()
    return {"manifest": manifest, "image": image, "tex_base": tex_base, "tables": tables,
            "asset_cfg": asset_cfg, "switches": sw, "cam": cam, "scfg": scfg,
            "gbuf_base": int(regs["CFG_GBUF_BASE"]),
            "patches": patches[:count * rt.PATCH_BYTES], "count": count, "expect": expect,
            "checks": checks}


def run(pkg: Path, *, asset_path: Path | None = None, mock: bool = False, frames: int = 1,
        timeout: float = 10.0, save: bool = True) -> int:
    prep = prepare(pkg, asset_path, mock)
    for line in prep["checks"]:
        print(f"RT_CHECK {line}", flush=True)
    w, h = int(prep["cam"]["width"]), int(prep["cam"]["height"])
    timing = {}
    bad = 0
    with rt.Device(mock=mock) as dev:
        info = dev.info()
        print(f"RT_DEV lanes={info['lanes']} clk={info['core_clk_hz']} "
              f"link=Gen{info['link_speed']}x{info['link_width']} "
              f"dma_chunk={info['dma_chunk_bytes']} chunks={info['dma_chunks']}", flush=True)
        t0 = time.perf_counter()
        if prep["image"]:
            img = rt.Image()
            buf = (rt.C.c_uint8 * len(prep["image"])).from_buffer_copy(prep["image"])
            img.data = rt.C.cast(buf, rt.C.POINTER(rt.C.c_uint8))
            img.bytes = len(prep["image"])
            img.words = len(prep["image"]) // 64
            rt._check(dev.lib, dev.lib.sru_dev_load_image(dev._h, rt.C.byref(img),
                                                          prep["tex_base"]), "装映像")
        timing["image_dma_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        dev.write_tables(prep["tables"])
        timing["tables_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        dev.set_frame(cam=prep["cam"], switches=prep["switches"], asset_cfg=prep["asset_cfg"],
                      scfg=prep["scfg"], gbuf_base=prep["gbuf_base"], verify=True)
        timing["set_frame_s"] = time.perf_counter() - t0
        for k in range(frames):
            slot = k % 2
            t0 = time.perf_counter()
            dev.submit_patches(slot, prep["patches"])
            t_patch = time.perf_counter() - t0
            stats = dev.render(slot, prep["count"], slot, timeout=timeout)
            t0 = time.perf_counter()
            got, _ = dev.read_frame(slot, w, h)
            t_read = time.perf_counter() - t0
            same = got == prep["expect"]
            ndiff = 0
            if not same:
                a = np.frombuffer(got, np.uint8).reshape(-1, 4)
                b = np.frombuffer(prep["expect"], np.uint8).reshape(-1, 4)
                ndiff = int(np.any(a != b, axis=1).sum())
                bad += 1
            fc = stats["frame_cycles"]
            fps = info["core_clk_hz"] / fc if fc else 0.0
            print(f"RT_FRAME {k}: {'MATCH' if same else 'MISMATCH'} slot={slot} "
                  f"status=0x{stats['status']:08X} frame_cycles={fc} ({fps:.1f} fps) "
                  f"quads={stats['quads']} hiz={stats['hiz_culled']} "
                  f"patch_dma={t_patch * 1e3:.2f}ms wait={stats['host_wait_s'] * 1e3:.2f}ms "
                  f"polls={stats['polls']} read={t_read * 1e3:.2f}ms"
                  + ("" if same else f" diff_pixels={ndiff}"), flush=True)
            if save and k == 0:
                (pkg / "rt_frame.bin").write_bytes(got)
    print("RT_TIMING " + " ".join(f"{k}={v * 1e3:.1f}ms" for k, v in timing.items()), flush=True)
    print(f"RT_RESULT {'MATCH' if bad == 0 else 'MISMATCH'} frames={frames} bad={bad}",
          flush=True)
    return 0 if bad == 0 else 4


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("package", type=Path)
    ap.add_argument("--asset", type=Path, default=None, help="资产 .sru（默认 tmp/m41_shade.sru）")
    ap.add_argument("--mock", action="store_true", help="用模拟后端（不要板卡）")
    ap.add_argument("--frames", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=10.0)
    args = ap.parse_args(argv)
    try:
        return run(args.package, asset_path=args.asset, mock=args.mock, frames=args.frames,
                   timeout=args.timeout)
    except RtRunError as exc:
        print(f"RT_ERROR {exc}", file=sys.stderr, flush=True)
        return exc.code
    except rt.RtError as exc:
        print(f"RT_ERROR {exc}", file=sys.stderr, flush=True)
        return 3


if __name__ == "__main__":
    sys.exit(main())
