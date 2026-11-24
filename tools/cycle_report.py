#!/usr/bin/env python
"""帧周期估算表：按 RTL 的结构（前端按子片串行 + Hi-Z + 多路填充队列 + DDR）。

    python -m tools.cycle_report --camera upper --lanes 4
    python -m tools.cycle_report --camera face --lanes 4 --hiz on
    python -m tools.cycle_report --camera upper --lanes 1 --hiz off

资产默认是 `tmp/m41_shade.sru`（正式资产的编译结果，不进仓库）。没有就打印
提示并返回 1。`--n` 只取前 n 个面片号（默认全部），与 RTL 用例的 `--n` 含义相同。

模型常数在 `sru/core/cycle_model.py::DEFAULT_PARAMS`；本工具不改常数，也不按
机位调参。RTL 参考值是 2026-11-24 主干 `73c9cc9` 的实测帧拍数（只在 --n 0 时
打印）。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ASSET = REPO / "tmp" / "m41_shade.sru"

# (机位, 路数, Hi-Z) -> RTL 实测帧拍数（2026-11-24，主干 73c9cc9）
RTL_FRAME = {
    ("upper", 4, True): 2_957_204,
    ("full", 4, True): 3_426_947,
    ("face", 4, True): 5_562_723,
    ("upper", 1, False): 3_923_029,
}

CAMERAS = ("upper", "full", "face")


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--camera", choices=CAMERAS, default="upper")
    p.add_argument("--lanes", type=int, choices=(1, 2, 4), default=4)
    p.add_argument("--hiz", choices=("on", "off"), default="on")
    p.add_argument("--qdepth", type=int, default=8,
                   help="每路四边形队列深度（条，默认 8；单路顶层没有队列）")
    p.add_argument("--n", type=int, default=0,
                   help="只取前 n 个面片号（<= 0 为全部 16128 片）")
    return p.parse_args(argv)


def _prepare(camera: str, n: int):
    """正式资产 → (prep, depth)。与 tools/rtl/cases_gbuf_disp.py 的整帧用例同一路。"""
    from sru.asset.format import read_sru
    from sru.asset.textures import dense_disp, render_kwargs
    from sru.core import fill, golden, quantize
    from tools.evaluate_bake import make_camera

    # 与 tools/rtl/cases_depth.py 的整帧用例相同：切分间距 4 像素（G_Q4 = 64）。
    G_Q4, WIDTH, HEIGHT = 64, 800, 600

    t0 = time.time()
    asset = read_sru(ASSET)
    ti, tw, _k = golden.build_stencil_terms(
        asset.patch_neighbors, asset.patch_row_template, asset.patch_row_local,
        asset.stencil_weights)
    ctrl = np.asarray(golden.apply_stencils(
        np.asarray(asset.control_points, dtype=np.int64), ti, tw,
        frac_bits=int(asset.stencil_frac_bits)), dtype=np.int64).reshape(-1, 3)
    if ctrl.shape[0] % 16 != 0:
        raise ValueError("控制点行数不是 16 的倍数")
    total_roots = ctrl.shape[0] // 16
    index = np.arange(ctrl.shape[0], dtype=np.int64).reshape(total_roots, 4, 4)
    cam = make_camera(camera, WIDTH, HEIGHT)
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    ctrl_view = golden.view_transform(ctrl, np.asarray(cam_q.view))
    count = total_roots if n <= 0 else min(int(n), total_roots)
    if count <= 0:
        raise ValueError("面片数必须 >= 1")
    patch_index = index[:count]
    order = np.asarray(golden.depth_bucket_order(ctrl, patch_index, cam_q),
                       dtype=np.int64)
    dm = dense_disp(asset)
    kw = render_kwargs(asset, disp_map=dm)
    prep = fill.prepare(ctrl, patch_index, "bezier", cam_q,
                        fill.density_from_g(G_Q4), order=order, **kw)
    st = fill.stitch_prepared(prep)
    t1 = time.time()
    return prep, st, t0, t1


def _print_table(args, est, prep, st, t_prep, t_est, t_render):
    lanes = est["lanes"]
    front = est["front"]
    fps = est["front_per_sub_q8"]
    subs = est["subs"]
    sep = "-" * 78

    hiz_cn = "开" if args.hiz == "on" else "关"
    print(f"帧周期估算：{args.camera} 机位，{lanes} 路，Hi-Z {hiz_cn}，"
          f"队列深 {est['params'].quad_depth if lanes > 1 else 1}")
    print(f"资产 {ASSET.relative_to(REPO).as_posix()}，根面片 {prep.stats['patches']}，"
          f"子片 {subs}，顶点 {est['vertices']}，"
          f"四边形 {est['quads']} / {est['quads_all']}（Hi-Z 剔除 {est['hiz_culled']}，"
          f"缝合三角形 {int(st.get('triangles', 0))}）")
    print(sep)
    print("前端（属主复制，按子片串行）")
    names = (("recv", "收顶点"), ("corner", "角点表"), ("stitch", "等缝合登记"),
             ("query", "查边"), ("replay_hs", "回放握手"),
             ("replay_stall", "回放被挡"), ("upstream", "等上游"),
             ("other", "其它"))
    print(f"  {'段':<12}{'总拍数':>12}{'每子片':>12}")
    for key, label in names:
        print(f"  {label:<12}{front[key]:>12,}{fps[key] / 256:>12.2f}")
    print(f"  {'前端合计':<12}{est['front_end']:>12,}"
          f"{est['front_end'] / max(subs, 1):>12.2f}")
    print(f"  {'排空':<12}{est['tail']:>12,}")
    print(f"  {'整帧':<12}{est['total']:>12,}")
    print(sep)
    print("每路填充")
    print(f"  {'路':<4}{'收下':>10}{'输入被挡':>14}{'空闲':>12}"
          f"{'颜色装载':>10}{'颜色等待':>14}")
    for i, ln in enumerate(est["lane"]):
        print(f"  {i:<4}{ln['in_fire']:>10,}{ln['in_stall']:>14,}"
              f"{ln['in_idle']:>12,}{ln['color_loads']:>10,}"
              f"{ln['color_wait']:>14,}")
    print(sep)
    print(f"DDR：命令 {est['ddr']['cmds']:,} 条，字 {est['ddr']['words']:,}；"
          f"位移装载 {est['disp_loads']:,} 次，颜色装载 {est['color_loads_total']:,} 次")
    ref = RTL_FRAME.get((args.camera, lanes, args.hiz == "on"))
    if ref is not None and args.n <= 0:
        print(f"RTL 实测（2026-11-24）：{ref:,} 拍，误差 "
              f"{(est['total'] / ref - 1) * 100:+.1f}%")
    print(f"耗时：准备 {t_prep:.1f} s（含资产读入 / 切分 / 缝合），"
          f"估算 {t_est:.2f} s，深度图 {t_render:.2f} s")
    if lanes == 1:
        print("注：单路顶层（sru_gbuf_pipe）没有每路四边形队列，模型按深度 1 算。")


def main(argv=None) -> int:
    args = _parse_args(argv)
    if not ASSET.is_file():
        print(f"缺少正式资产 {ASSET.relative_to(REPO).as_posix()}；"
              f"按 docs/setup.md 第 3 节编译或拷贝后再跑。", file=sys.stderr)
        return 1
    from sru.core import cycle_model

    try:
        prep, st, t0, t1 = _prepare(args.camera, int(args.n))
    except Exception as exc:                     # 资产 / 参数错误
        print(f"准备失败：{exc}", file=sys.stderr)
        return 1
    t2 = time.time()
    depth = None
    if args.hiz == "on":
        from sru.core import fill
        frame = fill.render_prepared(prep, "exact_interp", "interp")
        depth = frame.depth
    t3 = time.time()
    from dataclasses import replace
    params = replace(cycle_model.DEFAULT_PARAMS, quad_depth=int(args.qdepth))
    est = cycle_model.estimate(prep, lanes=int(args.lanes),
                               hiz=args.hiz == "on", params=params, depth=depth)
    t4 = time.time()
    _print_table(args, est, prep, st, t2 - t0, t4 - t3, t3 - t2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
