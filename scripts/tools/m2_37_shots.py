"""m2_37：三镜头的 IoU / 类别一致率（只做几何，不含位移与颜色）。"""
import sys
from pathlib import Path
import numpy as np
REPO = Path(r"D:\Projects\SRU")
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts"))
from sru.asset.format import read_sru
from sru.asset.parts import build_unit_set, load_model
from sru.raster import Camera, look_at
import m2_4b_eval as ev
from sru.asset.bake import PRESETS

model = load_model(Path(r"D:\Projects\deepseek-chan-vrm\DeepSeek-chan.vrm"))
units = list(build_unit_set(model).units)
cats, _ = ev.category_table()
for tag, asset_path in (("修改前", "tmp/mingyue_5000.sru"), ("修改后", "tmp/collar.sru")):
    a = read_sru(REPO / asset_path)
    for preset in ("upper", "face", "full"):
        eye, target, fov = PRESETS[preset]
        cam = Camera(width=800, height=600, fov_y_deg=fov, view=look_at(eye, target))
        fr = ev.render_golden(a, cam, rate=1.0)
        gcat = ev.golden_cat(fr, a, cats)
        gmask = np.asarray(fr.patch_id) >= 0
        gdepth = np.asarray(fr.depth, np.float64)
        rmask, rcat, rdepth = ev.rasterize_ref(units, cam, cats)
        m = ev.shot_metrics(gmask, gcat, gdepth, rmask, rcat, rdepth, cats)
        print(f"{tag} {preset:5s}: IoU {m['iou']:.4f} 类别一致率 {m['category_agreement']:.4f} "
              f"（合并头发 {m['category_agreement_merged_hair']:.4f}） 我们的像素 {m['golden_pixels']} "
              f"参考 {m['reference_pixels']}")
