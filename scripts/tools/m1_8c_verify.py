import sys, json, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import m1_7c_reference as ref3
from sru import golden, quantize
from sru.asset.format import read_sru
from sru.raster import Camera, look_at

PRESETS = ref3.base.PRESETS

def mingyue_cases_from(path, presets):
    asset = read_sru(path)
    ctrl_q = np.asarray(asset.control_points, dtype=np.int64)
    ti, tw, _ = golden.build_stencil_terms(asset.patch_neighbors, asset.patch_row_template,
                                           asset.patch_row_local, asset.stencil_weights)
    C = golden.apply_stencils(ctrl_q, ti, tw, frac_bits=asset.stencil_frac_bits)
    P = C.shape[0]; index = np.arange(P*16, dtype=np.int64).reshape(P,4,4)
    out = []
    for preset in presets:
        eye, target, fov = PRESETS[preset]
        cam = Camera(width=800, height=600, fov_y_deg=fov, view=look_at(eye, target))
        cam_q = quantize.quantize_camera(cam, rate=1.0)
        out.append(ref3.base.Case("mingyue_" + preset, cam, C.reshape(P*16,3), index,
                                  "bezier", None, None, 128))
    return out

def cases_for(tag):
    out = [("teapot", ref3.scene_case("teapot")), ("torus", ref3.scene_case("torus"))]
    for name in ("mingyue_5000.sru", "m1_7_mingyue_5000.sru"):
        p = ROOT / "tmp" / name
        if not p.exists(): continue
        sub = "cur" if name.startswith("mingyue") else "frozen"
        out += [(sub + "_" + c.name, c) for c in mingyue_cases_from(p, ["full","upper","face"])]
    return out

rows = []
for label, case in cases_for(""):
    g = 4.0
    t0 = time.time()
    a = golden.render(case.ctrl_q, case.index, case.basis, case.cam_q, g_px=g)
    b = golden.render(case.ctrl_q, case.index, case.basis, case.cam_q, g_px=g, cull_hiz=True, hiz_block=8)
    order = golden.depth_bucket_order(case.ctrl_q, case.index, case.cam_q, 64)
    d = golden.render(case.ctrl_q, case.index, case.basis, case.cam_q, g_px=g, order=order,
                      cull_hiz=True, hiz_block=8)
    det = np.array_equal(d.depth, golden.render(case.ctrl_q, case.index, case.basis,
                                                case.cam_q, g_px=g, order=order, cull_hiz=True,
                                                hiz_block=8).depth)
    def cyc(f):
        v = f.stats["samples"]; q = f.stats.get("quads", 0) + f.stats.get("seam_quads", 0)
        return v + 12*q + 2*f.stats["writes"]
    same = np.array_equal(a.depth, b.depth) and np.array_equal(a.gbuffer, b.gbuffer)
    same_sorted = np.array_equal(a.depth, d.depth) and np.array_equal(a.gbuffer, d.gbuffer)
    print("%-22s bitwise(hiz) %s  bitwise(hiz+sorted) %s  writes %7d -> %7d / %7d  cycles %8d -> %8d / %8d  det %s"
          % (label, same, same_sorted, a.stats["writes"], b.stats["writes"], d.stats["writes"],
             cyc(a), cyc(b), cyc(d), det), flush=True)
    rows.append(dict(case=label, same=same, same_sorted=same_sorted,
                     writes=a.stats["writes"], writes_hiz=b.stats["writes"],
                     writes_sorted=d.stats["writes"], cycles=cyc(a), cycles_hiz=cyc(b),
                     cycles_sorted=cyc(d), quads=a.stats.get("quads",0),
                     seam=a.stats.get("seam_quads",0), verts=a.stats["samples"],
                     culled=b.stats.get("hiz_culled_quads",0)))
json.dump(rows, open(ROOT/"tmp"/"m1_8c_verify.json","w"), ensure_ascii=False, indent=1)
