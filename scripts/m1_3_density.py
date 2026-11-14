"""M1.3 密度与位宽实验：复现孔洞率曲线与图表。

用法：
    .venv/Scripts/python.exe scripts/m1_3_density.py
输出：
    docs/images/m1_3_density.png
    控制台表格
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sru.raster import Camera, look_at
from sru.scenes import teapot, torus
from sru import quantize
from sru.reference import render_reference, hole_metrics

RATES = [0.5, 0.625, 0.6875, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]
DEPTH_THRESHOLD = 0.1
STEPS = {"teapot": 512, "torus": 128}


def run_case(scene, eye, rates=RATES, k_cap=3, steps=512):
    cam = Camera(width=800, height=600, view=look_at(eye, (0, 0, 0)))
    ref = render_reference(scene, cam, steps=steps, steps_v=steps)
    rows = []
    for r in rates:
        t0 = time.time()
        fr = quantize.render_scene(scene, cam, rate=r, k_cap=k_cap)
        dt = time.time() - t0
        m = hole_metrics(fr, ref, depth_threshold=DEPTH_THRESHOLD)
        rows.append({
            "rate": r,
            "coverage_hole": m["coverage_hole_rate"],
            "depth_hole": m["depth_hole_rate"],
            "total_hole": m["total_hole_rate"],
            "spcp_x100": m["samples_per_covered_pixel_x100"],
            "samples": fr.stats["samples"],
            "subpatches": fr.stats["subpatches"],
            "dicer_bits": fr.stats["dicer_bits"],
            "undersampled": fr.stats["undersampled_patches"],
            "golden_only": m["golden_only_pixels"],
            "dt": dt,
        })
    return rows, ref


def kcap_table(scene, eye, rate, steps):
    cam = Camera(width=800, height=600, view=look_at(eye, (0, 0, 0)))
    ref = render_reference(scene, cam, steps=steps, steps_v=steps)
    print(f"  K_CAP comparison (rate={rate}, steps={steps})")
    print(f"  {'K':>3} {'bits':>5} {'subpatches':>11} {'samples':>9} {'spcp_x100':>10} {'hole%':>8} {'undersamp':>9}")
    for k in [2, 3, 4, 5]:
        fr = quantize.render_scene(scene, cam, rate=rate, k_cap=k)
        m = hole_metrics(fr, ref, depth_threshold=DEPTH_THRESHOLD)
        print(f"  {k:3d} {fr.stats['dicer_bits']:5d} {fr.stats['subpatches']:11d} {fr.stats['samples']:9d} {m['samples_per_covered_pixel_x100']:10d} {m['total_hole_rate']*100:8.4f} {fr.stats['undersampled_patches']:9d}")


def main():
    cases = {
        "teapot_default": (teapot(), (0.0, 2.2, 4.0), 512),
        "teapot_closeup": (teapot(), (0.0, 1.2, 2.0), 512),
        "torus": (torus(), (0.0, 2.2, 4.0), 128),
    }
    all_rows = {}
    for name, (scene, eye, steps) in cases.items():
        print(f"\n=== {name} (eye={eye}, steps={steps}) ===")
        print(f"{'rate':>7} {'cov_hole':>10} {'depth_hole':>10} {'total':>10} {'spcp_x100':>10} {'samples':>9} {'sub':>8} {'bits':>5} {'unders':>6} {'golden_only':>12} {'dt':>6}")
        rows, ref = run_case(scene, eye, rates=RATES, k_cap=3, steps=steps)
        all_rows[name] = rows
        for row in rows:
            print(f"{row['rate']:7.4f} {row['coverage_hole']:10.5f} {row['depth_hole']:10.5f} {row['total_hole']:10.5f} {row['spcp_x100']:10d} {row['samples']:9d} {row['subpatches']:8d} {row['dicer_bits']:5d} {row['undersampled']:6d} {row['golden_only']:12d} {row['dt']:6.2f}")
        print(f"  ref_covered={ref['covered_count']}")

    print("\n=== K_CAP comparison (teapot default, rate=1.0) ===")
    kcap_table(cases["teapot_default"][0], cases["teapot_default"][1], 1.0, 512)
    print("\n=== K_CAP comparison (torus, rate=1.0) ===")
    kcap_table(cases["torus"][0], cases["torus"][1], 1.0, 128)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print("matplotlib 不可用，跳过绘图:", e)
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, rows in all_rows.items():
        rates = [r["rate"] for r in rows]
        axes[0].plot(rates, [r["total_hole"] * 100 for r in rows], marker="o", label=name)
        axes[1].plot(rates, [r["spcp_x100"] / 100.0 for r in rows], marker="o", label=name)
    axes[0].set_xlabel("rate")
    axes[0].set_ylabel("hole rate (%)")
    axes[0].set_title("孔洞率 vs rate (独立参考)")
    axes[0].grid(True)
    axes[0].legend()
    axes[1].set_xlabel("rate")
    axes[1].set_ylabel("samples per covered pixel")
    axes[1].set_title("每被覆盖像素采样数 vs rate")
    axes[1].grid(True)
    axes[1].legend()
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "images", "m1_3_density.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"\n图已保存: {out}")


if __name__ == "__main__":
    main()
