import sys, json
sys.path.insert(0, "D:/Projects/SRU")
import numpy as np
from sru.asset.format import read_sru
a = read_sru(sys.argv[1]); b = read_sru(sys.argv[2])
out = {}
def chk(name, x, y, lists=False):
    if lists:
        ok = len(x) == len(y) and all(np.array_equal(np.asarray(p), np.asarray(q)) for p, q in zip(x, y))
    else:
        ok = np.array_equal(np.asarray(x), np.asarray(y))
    out[name] = bool(ok)
chk("control_points", a.control_points, b.control_points)
chk("patch_row_template", a.patch_row_template, b.patch_row_template)
chk("patch_material", a.patch_material, b.patch_material)
chk("patch_double_sided", a.patch_double_sided, b.patch_double_sided)
chk("bake_level_log2", a.bake_level_log2, b.bake_level_log2)
chk("bake_disp_step_q16", a.bake_disp_step_q16, b.bake_disp_step_q16)
chk("bake_flags", a.bake_flags, b.bake_flags)
chk("bake_disp", a.bake_disp, b.bake_disp, lists=True)
chk("bake_color", a.bake_color, b.bake_color, lists=True)
chk("bake_alpha", a.bake_alpha, b.bake_alpha, lists=True)
chk("trim_data", a.trim_data, b.trim_data)
chk("trim_all_keep", a.trim_all_keep, b.trim_all_keep)
chk("cp_bone_weights", a.cp_bone_weights, b.cp_bone_weights)
chk("expression_increments", a.expression_increments, b.expression_increments)
out["neighbors"] = bool(len(a.patch_neighbors)==len(b.patch_neighbors) and all(np.array_equal(np.asarray(p),np.asarray(q)) for p,q in zip(a.patch_neighbors,b.patch_neighbors)))
out["stencil_weights"] = bool(len(a.stencil_weights)==len(b.stencil_weights) and all(np.array_equal(p,q) for p,q in zip(a.stencil_weights,b.stencil_weights)))
out["disp_edge_old_none"] = a.disp_edge is None
out["disp_edge_new_none"] = b.disp_edge is None
print(json.dumps(out, indent=1))
print("ALL_EQUAL", all(v for k,v in out.items() if isinstance(v,bool) and k not in ("disp_edge_old_none","disp_edge_new_none")))
