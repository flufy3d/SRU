import sys
sys.path.insert(0, "D:/Projects/SRU"); sys.path.insert(0, "D:/Projects/SRU/scripts")
import numpy as np
from PIL import Image
from sru import clips, control_update as C, motion as M, spring as SP, golden, quantize
from sru.asset.format import read_sru
from sru.raster import Camera, look_at
import m2_5_eval as E
asset = read_sru(sys.argv[1] if len(sys.argv) > 1 else "tmp/mingyue_5000.sru")
md = asset.metadata
print("meta keys", list(md.keys())[:30])
data = C.ControlUpdateData.from_asset(asset); pose = M.PoseRig.from_asset(asset)
rig = SP.SpringRig(pose, asset.spring_data, asset.bone_nodes)
motion, fps, meta = clips.clip_argument("expression_combo")
mo = motion[:, M.DIM_INDEX["mouth_open"]]
print("mouth_open per frame", np.round(mo[:90], 2).tolist())
dm, cm, _ = E.dense_maps(asset)
cam = Camera(width=480, height=480, fov_y_deg=float(sys.argv[3]), view=look_at((0.0, float(sys.argv[4]), 1.45), (0.0, float(sys.argv[4]), 0.0)))
sim = SP.SpringSimulator(rig)
for _ in range(60): sim.advance(np.asarray(motion[0], float), 1 / 60)
frames = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [int(np.argmax(mo[:90]))]
for f in frames:
    m = np.asarray(motion[f], float)
    skin = pose.skin_matrices_float(m, sim, 1 / 24)
    wq = M.quantize_expression_weights(M.expression_weight_vector(m, asset.expression_names))
    rot, tr = M.quantize_skin_matrices(skin)
    ctrl = C.update(data, wq, rot, tr)
    fr = golden.render_stencil(np.asarray(ctrl, np.int64), asset.patch_neighbors, asset.patch_row_template,
        asset.patch_row_local, asset.stencil_weights, quantize.quantize_camera(cam, rate=1.0),
        stencil_frac_bits=int(asset.stencil_frac_bits), double_sided=np.asarray(asset.patch_double_sided),
        flip=np.asarray(asset.patch_flip), visibility="microquad", disp_map=dm,
        disp_step_q16=np.asarray(asset.bake_disp_step_q16, np.int64))
    rgb, keep = golden.deferred_color(fr, color_map=cm, ambient=255, diffuse=0)
    img = np.full(rgb.shape, 235, np.uint8); img[keep] = np.asarray(rgb, np.uint8)[keep]
    Image.fromarray(img).save(f"tmp/chin_{f}.png")
    np.save(f"tmp/chin_{f}_pid.npy", np.asarray(fr.patch_id))
    print("frame", f, "mouth_open", mo[f], "saved")
