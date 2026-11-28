#!/usr/bin/env python
"""换资产上板验收（M6.4）：同一份比特流里茶壶与溟月常驻，交替切换，每帧与金模型逐位比较。

计划书已定事项第 65–67 条。三份「常驻资产」：

- `T`：茶壶 `tmp/teapot.sru`（`python -m sru.asset.pack --scene teapot --material teapot`），
  没有贴图（映像 0 字节），面片表 / 材质表由 C 从 .sru 建出，先核对与运行包
  `core_teapot_l2` 写的相同；
- `M1`：溟月 `tmp/m41_shade.sru`，映像装在 A 路字地址 0x000_1000；
- `M2`：同一份溟月映像再装在 A 路字地址 0x080_0000（第 66 条：验证映像里的地址都相对基址）。

开头一次性把两份溟月映像 DMA 进 DDR、整张写一遍表；之后按 T → M1 → T → M2 … 切换
`--switches` 次。每次切换只做：`sru_dev_update_tables`（只比、只写这份资产用得到的行里
与片上现有内容不同的：面片表前「面片数」行、材质表前「材质数」行）+
`sru_dev_set_frame`（资产基址、开关、相机、着色），再送这个资产的根面片表、渲染、读回，
与期望帧逐字节比较。茶壶的期望帧与根面片表来自 `tmp/board_run/core_teapot_l2`，溟月的来自
`tmp/board_run/core_mingyue_upper_l2`（都是金模型导出；两个溟月基址共用同一帧）。

    python -m tools.board_switch --switches 24 --out tmp/m6switch

返回码：0 全部逐位一致；4 有不一致；2 用法 / 缺文件；3 运行错误。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sru.board import rt  # noqa: E402
from tools import board_rt  # noqa: E402

TEAPOT = REPO / "tmp" / "teapot.sru"
MINGYUE = REPO / "tmp" / "m41_shade.sru"
PKG_T = REPO / "tmp" / "board_run" / "core_teapot_l2"
PKG_M = REPO / "tmp" / "board_run" / "core_mingyue_upper_l2"
BASE_M1 = rt.TEX_BASE            # 0x000_1000
BASE_M2 = 0x0800000


def _configs(mock: bool) -> dict:
    """三份常驻资产各自的表、资产配置、每帧参数、根面片表与期望帧。"""
    for p in (TEAPOT, MINGYUE, PKG_T, PKG_M):
        if not p.exists():
            raise FileNotFoundError(f"缺 {p}（见 docs/board.md 3.14 节）")
    out = {}
    # 茶壶：运行包不用资产（开关全关），表由 C 从 teapot.sru 建，并核对与运行包相同。
    pt = board_rt.prepare(PKG_T, None, mock)
    ta = rt.Asset(TEAPOT, mock)
    tt = ta.tables_struct()
    want, got = rt.tables_to_dict(pt["tables"]), rt.tables_to_dict(tt)
    for name in ("lut", "rlut", "pm", "mat", "s2l", "l2s", "rsq"):
        if list(want[name]) != list(got[name]):
            raise ValueError(f"C 从 {TEAPOT.name} 建的表 {name} 与运行包 core_teapot_l2 不同")
    tcfg = ta.cfg(0)
    for k in ("disp_en", "owner_en", "color_en"):
        if tcfg[k]:
            raise ValueError(f"茶壶资产的 {k} 不该开")
    ti = ta.info()
    out["T"] = dict(pt, tables=tt, asset_cfg=pt["asset_cfg"], base=None,
                    pm_rows=ti["num_patches"], mat_rows=max(ti["num_materials"], 1))
    pm = board_rt.prepare(PKG_M, MINGYUE, mock)
    ma = rt.Asset(MINGYUE, mock)
    mt = ma.tables_struct()
    mi = ma.info()
    rows = {"pm_rows": mi["num_patches"], "mat_rows": max(mi["num_materials"], 1)}
    out["M1"] = dict(pm, tables=mt, asset_cfg=ma.cfg(BASE_M1), base=BASE_M1, **rows)
    if out["M1"]["asset_cfg"] != {**pm["asset_cfg"]}:
        raise ValueError("溟月在 0x1000 的资产配置与运行包不同")
    out["M2"] = dict(pm, tables=mt, asset_cfg=ma.cfg(BASE_M2), base=BASE_M2, **rows)
    return out


def run(args) -> int:
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    cfgs = _configs(args.mock)
    seq = [("T", "M1", "T", "M2")[i % 4] for i in range(args.switches)]
    log = []
    with rt.Device(mock=args.mock) as dev:
        dev.core_reset()
        t0 = time.perf_counter()
        image = cfgs["M1"]["image"]
        dma = []
        for base in (BASE_M1, BASE_M2):
            dma.append(dev.ddr_write(0, base * rt.WORD_BYTES, image))
        t_img = time.perf_counter() - t0
        t0 = time.perf_counter()
        dev.write_tables(cfgs["M1"]["tables"])
        t_full = time.perf_counter() - t0
        print(f"SWITCH_SETUP 溟月映像 {len(image)} B × 2（字地址 {BASE_M1:#x} / {BASE_M2:#x}）"
              f"DMA {dma[0] * 1e3:.1f} / {dma[1] * 1e3:.1f} ms；整张写七张表 {t_full * 1e3:.1f} ms"
              f"（装映像墙钟 {t_img:.2f} s）", flush=True)
        bad = 0
        for k, name in enumerate(seq):
            c = cfgs[name]
            slot = k & 1
            a = time.perf_counter()
            rows = dev.update_tables(c["tables"], c["pm_rows"], c["mat_rows"])
            b = time.perf_counter()
            dev.set_frame(cam=c["cam"], switches=c["switches"], asset_cfg=c["asset_cfg"],
                          scfg=c["scfg"], gbuf_base=c["gbuf_base"], verify=False)
            e = time.perf_counter()
            h2d = dev.submit_patches(slot, c["patches"])
            st = dev.render(slot, c["count"], slot, timeout=args.timeout)
            frame, rd = dev.read_frame(slot, int(c["cam"]["width"]), int(c["cam"]["height"]))
            same = frame == c["expect"]
            if not same:
                bad += 1
                (out / f"frame_{k:03d}_{name}.bin").write_bytes(frame)
            rec = {"k": k, "asset": name, "base": c["base"], "rows": rows,
                   "tables_ms": (b - a) * 1e3, "regs_ms": (e - b) * 1e3,
                   "switch_ms": (e - a) * 1e3, "patch_dma_ms": h2d * 1e3,
                   "frame_cycles": st["frame_cycles"], "status": st["status"],
                   "read_ms": rd * 1e3, "match": same}
            log.append(rec)
            print(f"SWITCH {k:02d} {name:2s} rows={rows:5d} tables={rec['tables_ms']:7.2f}ms "
                  f"regs={rec['regs_ms']:5.2f}ms patch_dma={rec['patch_dma_ms']:5.2f}ms "
                  f"cycles={st['frame_cycles']} {'MATCH' if same else 'MISMATCH'}", flush=True)
    (out / "switch.json").write_text(json.dumps({
        "sequence": seq, "image_bytes": len(cfgs["M1"]["image"]), "bases": [BASE_M1, BASE_M2],
        "full_tables_ms": t_full * 1e3, "image_dma_ms": [d * 1e3 for d in dma], "log": log},
        ensure_ascii=False, indent=1), encoding="utf-8")
    good = len(seq) - bad
    print(f"SWITCH_RESULT {'MATCH' if bad == 0 else 'MISMATCH'} good={good} bad={bad}", flush=True)
    return 0 if bad == 0 else 4


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--switches", type=int, default=24)
    ap.add_argument("--out", type=Path, default=REPO / "tmp" / "m6switch")
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--mock", action="store_true", help="模拟后端（只验流程，帧不会对）")
    args = ap.parse_args(argv)
    try:
        return run(args)
    except FileNotFoundError as exc:
        print(f"SWITCH_ERROR {exc}", file=sys.stderr, flush=True)
        return 2
    except (ValueError, rt.RtError) as exc:
        print(f"SWITCH_ERROR {exc}", file=sys.stderr, flush=True)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
