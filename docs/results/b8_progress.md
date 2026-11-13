# B8 进度看板（自主运行）

最后更新：2026-11-13 09:10（自主推进）  
路线：Base Family + per-character adapter/residual + conditional shader  
契约：`docs/spec/base_family_v1.md`

## 当前阶段

M0 收尾 → M1 启动。

## 已完成

- H3 补拍 4 条（turn_pitch / heldout / expr / neutral），全部 QA 通过；heldout 作为整段验证。
- 基线复现：A2+ combo 40.581 dB、mocap 48.463 dB；hybrid full 22.445 dB / face 21.451 dB。
- 全仓测试：197 passed / 6 skipped（skip 原因均为缺 checkpoint/mediapipe/midteacher 数据）。
- Base Family 探针：MPFB 强 morph 仍出现唇/鼻褶皱、眼睑伪影、人颅骨；结论：`head_anime` 用独立共享二次元头 mesh，不用纯 MPFB morph preset。
- 契约 `docs/spec/base_family_v1.md` 已创建；M0 报告 `docs/results/b8_m0_review.md`。
- 每小时进度检查定时任务已创建（session 内复用）。
- **M1 C 完成（shader 骨架 + synthetic smoke）**：16 tests passed；250,200 params（backbone 179,208 / adapter 70,992）；0.970 GMAC/frame analytical、0.914 measured @512；ONNX opset 17、0 parity 0 custom ops；smoke loss 0.1367→0.0216、val best 0.0474 @200；产物 `runs/neural_shader/**`，独立复核 `runs/b8_m1/shader/verification.json`。注意：synthetic smoke 不是外观质量证据。
- **M1 A v2 完成（技术链路 + parity 通过，视觉 G1a 仍未过）**：`head_anime` 30,617 verts / 59,360 tris，hash `533a545c…`；曲面眼壳/眼窝、眼睑遮挡、脸颊/下颌/下巴、嘴唇/牙齿/舌头、缩短脖子；`head_real` 不变。独立复核：`tests/test_base_family.py` + `tests/test_control_maps.py` **15 passed**；`scripts/check_base_parity.py` frame 0：silhouette IoU **1.00000**、depth mean **0.000511 m**、normal mean **0.059°**、UV **0.164 px**、part mismatch **0.0028%**。control maps 已按 v2 重渲染；`data/b8/mingyue` 已用 v2 control maps 重建。
- **G1a 视觉判定：仍 FAIL（A 自评也 NOT PASS）**：眼/侧脸遮挡已改善，但颅骨仍像蛋、嘴唇/眼睑仍 primitive、脖子在 b1 closeup 仍像管、鼻子几乎不可见；整体是 stylized mannequin，不是 H3 级二次元头。作为 **provisional base** 允许继续管线集成，但不作为最终 G1a 通过；B 的头发/耳鳍/发带 + C 的 shader 到位后再做一次联合视觉评审，仍不行则换 CC0 anime head 模板。
- **held-out 侧脸覆盖不足**：A 的 7D 标签里 `pilot_05_heldout` 最大 yaw 仅 0.23（约 7°），不足以验证 ±30° 侧脸泛化；已补拍 `pilot_08_heldout_turn`（强左右转头 + blink/smile/mouth，seed 49），QA 通过（identity 0.866、bg SSIM 0.925、flicker 0.0176、无灰模，成本 11.90），只作 val，不进训练。
- **A 已补 pilot_08**：124 帧，119 valid（96.0%），5 帧（41–45）深侧脸被 mask；camera RMSE 4.64 px；yaw max **0.665（约 20°）**、blink L/R 0.871/0.865、mouth_open 0.626、smile 0.011；control maps 124 帧，parity frame 0：IoU 1.0、depth 0.000512 m、normal 0.059°、UV 0.161 px、part 0.003%。**注意**：pilot_08 只到约 20°，不是完整 ±30°；±30° 压力测试仍用 pilot_04（train），pilot_08 作为 held-out 的 3/4 侧脸泛化。
- **M2 评估 harness**：`nru/evaluate_shader.py`（all/front/side bucket、face PSNR/SSIM、mask IoU、char PSNR、part IoU、flicker）+ `tests/test_evaluate_shader.py` **5 passed**。用于 M2 对比当前 2D 和 3DGS 教师，不只看全图 PSNR。
- **C M2 readiness**：`configs/neural_shader_mingyue.yaml` + `--check-data`；`tests/test_neural_shader.py` **18 passed / 1 skipped**（real-data smoke skip，等 B 的 LDI）。数据检查正确列出 4 个缺失 `residual.npz`，**失败退出码已修为 2**（主代理复现：`exit=2`）。契约已更新为 `base-family-v1` landmark K=26（478 后续升级）。`data/b8/mingyue/style_code.npy` 已写入固定随机 128-d 占位（std 0.49），不再全零；M2 仍应把它作为可学习/烘焙的 per-character embedding。
- **主代理定向回归**：`tests/test_evaluate_shader.py + test_evaluate_geometry.py + test_base_family_dataset.py + test_neural_shader.py + test_runtime_mesh.py + test_integration_mesh_shader.py` → **65 passed / 1 skipped**。全仓唯一失败仍是 B 的 `test_actual_residual_if_present`（face_occlusion_turn_max >0.05，B 重建中）。
- **M2 一键编排**：`scripts/run_m2_pilot.py`（build dataset → check-data → 2-step smoke → 可选 500-step pilot）；`--dry-run` 已验证命令链。B 的 LDI 到位后直接 `--train`。
- **M2 计划**：`docs/results/b8_m2_plan.md`（目标、prerequisites、命令、2D baseline、side/front/face/part/flicker metrics、ablations、failure conditions、deliverables）。
- **B 第二版（canonical 3D + per-frame LDI）**：严格 G1s 仍 FAIL（adj 0.873–0.967、ear sym 0.595–0.836、frontal reproj 0.423–0.555）；G1r 视觉仍 FAIL（衣服锯齿/皮肤缺口、刘海块状、发带不贴合、侧发/耳鳍偏薄、side 60° 错位）；但 per-frame LDI 已按精确 schema 交付 5 个 pilot clip，`tests/test_segmentation.py + test_residual.py` **16 passed**，全仓 **293 passed / 7 skipped / 0 failed**。LDI 约 **3 GB/clip**（512, K=4），legacy clip_000000/1 待补。
- **真实数据 smoke 通过**：`data/b8/mingyue` 已含 5 clips（train 3/372、val 2/248），`--check-data` **PASS**；2-step smoke 有有限梯度；60-step real smoke loss **0.687→0.563**、`smoke_ok=True`。
- **M2 pilot 已完成但 FAIL（诊断）**：`runs/neural_shader/mingyue_pilot`，500 step；train 0.622→0.469，val best 0.4647，`smoke_ok=True`。但在 pilot_05/pilot_08 的 14 帧预览上：PSNR **13.49**、SSIM **0.448**、char PSNR **10.76**、face PSNR **13.26**、mask IoU **0.765**、flicker ratio **0.134**（过度平滑）。预览显示预测是暗色团块、脸扭曲、alpha 块状；根因是 B 的 residual LDI 仍块状/错位 + base 仍是 mannequin，不是 shader 训练步数不够。已停止继续训练，先修 G1r/G1a。失败报告：`docs/results/b8_m2_pilot_fail.md`。
- **找到并验证 CC0 二次元头候选**：`tmp/Vita.vrm`（VRM 0.x，`licenseName=CC0`，`allowedUserName=Everyone`，commercial allow；SHA256 `f2bf78…`；Face 2,339 verts / Body 6,648 / Hair 9,694；`tmp/vita_face_*.png`）。已让 A 评估作为 `head_anime_vita` 分支或视觉参考；记录 `docs/results/b8_vita_cc0.md`。
- **`head_anime_vita` 已导出（候选 `head_anime`）**：Face + Body 颅骨 + procedural neck，5,988 verts / 10,014 tris；closed skull（90° 不再是平面 mask）；7D 映射 `blink_l=Fcl_EYE_Close_L` / `blink_r=Fcl_EYE_Close_R` / `jaw_open=Fcl_MTH_A` / `smile=Fcl_MTH_Up`；hash `a437f4e0…`；A 测试 16 passed。渲染：`runs/base_family/head_anime_vita/views/vita_b1_*`、`h3_vs_head_anime_vita.png`。剩余：Face/Body 壳重叠未焊（crown seam）、jaw_open 仅嘴部、长脖子需 B collar/hair、无纹理。
- **A Vita H3 labels/control maps 完成 + parity PASS**：`data/base_family/h3_vita/<clip>/{labels.npz,camera.json,meta.json}` + `runs/base_family/control_maps_vita/<clip>/control.npz`；5 个 pilot clip，620 帧，121.4 MB；camera fit mean RMSE **4.75 px**（全部 <5 px）；总 valid **585/620 (94.4%)**：pilot_04 **94/124**（mask 30）、pilot_05 **124/124**、pilot_06 **124/124**、pilot_07 **124/124**、pilot_08 **119/124**（mask 41–45）。parity frame 0：IoU **1.00000**、depth **0.000497 m**、normal **0.056°**、UV **0.172 px**、part mismatch **0.0000%**，PASS。
  - 注意：pilot_04/pilot_05 的 pitch 在极端帧 clamp 到 1.0；`jaw_open` 是 mouth-only；`vita26` 26 点 landmarks（contract §4 已写 K=26，478 是后续升级）。A 测试 18 passed；全仓 298 passed / 6 skipped。
- **A HiTem3D base RGB/UV/eye 检查结果**：UV seam 修复（split 9,625 seam verts → **90,354 verts / 159,999 faces**，per-vertex UV seam-safe；npz 渲染 `runs/base_family/head_anime_mingyue_hitem3d/npz_views/` clean）；`rgb (124,3,512,512) uint8` 已加到 5 clip control maps。**但严重对齐问题**：rgb 来自 HiTem3D，depth/normal/uv/part/alpha/visibility 仍是 Vita；HiTem silhouette vs Vita visibility IoU **0.29–0.33**、coverage 0.83，不能训练。已让 A **P0 用 HiTem3D mesh+texture 重渲染全部 base buffers**（depth/normal/uv/part/alpha/visibility/landmark/rgb），必要时重拟合 camera/landmark；B 暂停 LDI 等一致 buffers。**Eye symmetry blocked**：HiTem3D atlas 没有独立 eye UV island，直接镜像会污染 forehead/hair patch；A 恢复 clean base。fallback：shader/texture eye overlay（B1/H3 对称眼 patch + blink L/R），或重新生成带 explicit eye separation 的资产。M2 仍暂停。
- **A `head_anime_mingyue_hitem3d` 集成完成（visual pass with caveats）**：`data/base_family/head_anime_mingyue_hitem3d/`；head/shoulders crop；decimate **81,040 verts / 159,999 faces**（源 8.0%）；保留 UVMap（479,997 loops）+ 4096 diffuse/PBR；rig 到 MPFB head/neck/spine；parts 自动 UV-colour+height；7D `blink_l/blink_r/jaw_open/smile` 存在，但 blink 只是 eyelid-region compression，**贴图眼睛仍睁开**，需 shader/texture-assisted；jaw/smile 有几何 shape keys。渲染 `runs/base_family/head_anime_mingyue_hitem3d/views/hitem3d_textured_yaw_{p00,p30,m30,p45,p90}.png` + `comparison_h3_b1_hitem3d.png`：头/发/发带/耳鳍/衣领/肩 coherent，front/±30/45/90 pass；贴图 pale/soft（不手工重绘）。A 测试 24 passed；全仓 307 passed / 7 skipped。
- **C base RGB 输入完成**：`NeuralShader` 新增 optional `base_rgb`（3 通道 prepend 到 stem，24→27；false 时 schema/ONNX 不变）；dataset 从 `control.npz["rgb"]` 读 `(T,3,512,512)` uint8/float16，归一化 [0,1]，缺失时 zeros + `has_base_rgb=False`，`require_base_rgb=True` 明确报错；`--check-data` 报 `base_rgb=yes/MISSING`；ONNX RGB 路径 16 inputs、parity passed；config `configs/neural_shader_mingyue_hitem3d.yaml`（root `data/b8/mingyue_hitem3d`, `base_rgb: true`）。HiTem3D 模型 **163,464 params / 0.9826 GMAC @512**；`tests/test_neural_shader.py` **24 passed**；全仓 **313 passed / 7 skipped**。A 仍在补 `rgb` + UV seam + eye symmetry；B 等 `rgb` 后 LDI。M2 仍暂停。
- **关键 shader gap：base RGB 未输入**。HiTem3D 有真实 4096 identity texture，但 `NeuralShader` 只吃 depth/normal/uv/part/alpha/visibility/landmark + residual，会从几何重建 identity，丢掉发丝/衣服/脸细节。已让 C 加 optional `base_rgb` 输入（dataset/model/train/eval/ONNX/config `neural_shader_mingyue_hitem3d.yaml`）；A 给 5 clip control.npz 加 `rgb (T,3,512,512)`；B 等 rgb 后重建 minimal/zero residual LDI。M2 仍暂停。
- **HiTem3D head close-up 复核**：`tmp/rh_3d/hitem3d/head_closeup/head_yaw_000/030.png` 显示真实二次元眼/鼻/嘴/发丝，脸是 neutral open-eye，identity 可用；贴图偏 soft/painterly，等 shader/color grade。60/90° close-up 被头发遮住（full-body 90° render 仍有侧脸）。7D：静态 mesh，无 eyelid/jaw blendshapes；A 需加简单 shape keys 或 texture/shader-based expressions，不能假设几何自带。A 正在集成 `head_anime_mingyue_hitem3d`。
- **HiTem3D 多图 image-to-3D 成功：带贴图全身溟月（当前最佳）**：RunningHub app `2032307627018948609`（workflow `2032024113782464513`），输入 Gemini turnaround（front/back/left/right，白底），`requestType=both`、`1536pro`、`face=2000000`；输出 `tmp/rh_3d/hitem3d/model.glb`（60.3MB，hash `f86e4c52…`），**1,032,851 verts / 1,996,708 faces**，UVMap + PBR + 2×4096 texture；成本 **989.23 points**、~21min。渲染 `tmp/rh_3d/hitem3d/views_std/std_yaw_000/045/090/180/270.png`：全身溟月长发/发带/耳鳍/女仆装/鲸尾，front/3/4/side/back 连贯，脸有眼睛/嘴；贴图略 pale。A 正在集成 `head_anime_mingyue_hitem3d`（decimate/UV/rig/7D），B 等它后做 minimal residual/LDI。Hunyuan3D untextured/H1/CLDA 仅 diagnostic。
- **RunningHub image-to-3D 成功：目前最好的溟月 3D 几何**：RunningHub AI App `1966439784782737409`（Hunyuan3D 2.1 workflow `1966417591575228417`）用 B1 图生 3D，**10.03 points/次、38–64s**。产出：B1 full `tmp/rh_3d/result_0.glb`（379k verts/793k faces，hash `b7adbef4…`）、head crop `tmp/rh_3d/head/result_0.glb`（353k verts/742k faces，hash `9a143ad3…`）、face crop（blob，reject）；high-res `result_1` 有 voxel striping。Clay 渲染 `tmp/rh_3d/*/views0/`：几何能读出溟月长发/发带/蝴蝶结/耳鳍/衬衫，front/3/4/side/back 连贯，**没有之前 base mismatch 的 shard/tan gap**。限制：**无 UV/无贴图/单材质**，脸是 smooth/closed-eye，hair/clothes merged，7D 未做。已让 A 选 head crop/full B1，scale/align、decimate、UV unwrap、B1/H3 多视角 bake texture、parts、rig、7D；B 等 A 的 `head_anime_mingyue_rh3d` 后重建 minimal residual/LDI。H1/CLDA 仅 diagnostic。报告 `docs/results/b8_runninghub_3d.md`。
- **A H1 per-character H3 head prototype FAIL，H2 not feasible**：`data/base_family/head_anime_mingyue_h1/`，6,559 verts / 12,156 tris，hash `2d541a60…`；visual hull 在 4 个 frontal-camera 视角下太粗（yaw clips 有大 translation），fallback 是 **2.5D front face shell + Vita skull/ear/neck cap**；front face silhouette IoU **0.9474**（目标 0.95），skin/head IoU **0.6619**；24-landmark nearest-shell RMSE 1.25px 不是独立 shape 证据。视觉 fail：jagged hairline/cheek seam、side 是 open 2.5D shell、skull/ears/neck 是 generic Vita caps。H2（rig/7D）在当前 mesh 上不可行；需要 watertight/welded retopo、eyelid/mouth topology、clean scalp/ear boundary。A 测试 23 passed；全仓 306 passed / 7 skipped。B 仍 blocked。
- **决策：head identity 切 per-character H3 head mesh**（2026-11-13）：用户确认。共享 body/bust、MPFB rig、7D control、expression-adapter 框架、shader/runtime 不变；per-character head 作为 identity shape basis。Vita 保留 template/fallback。计划 `docs/results/b8_h3_head_plan.md`；A 做 H1（neutral H3 head mesh + multi-view texture + front/3/4/side 对比，目标 landmark RMSE≤5px、silhouette IoU≥0.95），B phase2 hook 等 H1 后重建 view bank/residual。M2 仍暂停。
- **A identity fit prototype：Vita 拓扑不可行（not gate-passing）**：`data/base_family/head_anime_vita/identity/mingyue.npz`（hash `42bd4b0f…`，标记 `prototype_not_gate_passing`）；24 个可见 H3 landmarks + face-shell RBF；baseline RMSE **10.11 px / IoU 0.833** → fit **6.59 px / IoU 0.833**（目标 ≤5 px / ≥0.95）；feature ratios：eye opening +57.2%、mouth width +16.0%、chin/mouth height −34.9%。视觉 fail：额头压扁、下巴尖、脖子拉长。Vita 拓扑无法表达溟月的眼裂/下半脸；建议 **per-character H3 head mesh**（共享 body/bust/rig/7D/shader，只把 head identity 做成 per-character）。`head_anime_vita` hash 未变；A 测试 22 passed；全仓 306 passed / 6 skipped。B phase2 仍 blocked。
- **B Phase 2 hook 已指向 H1，仍 blocked**：检查顺序 `NRU_IDENTITY_HEAD_MESH` → `data/base_family/head_anime_mingyue_h1/mesh.npz` → `data/base_family/head_anime_mingyue/mesh.npz`；H1 未出现，`phase2/plan.json` 仍 blocked、`previews_generated=false`；未再生成 Vita 假预览；14 local tests passed。等 A H1。
- **B Phase 2 identity swap hook ready，blocked on A identity fit**：`nru/residual/identity.py` 解析 `NRU_IDENTITY_HEAD_MESH` / `data/base_family/head_anime_mingyue/mesh.npz` 或 identity deform NPZ；`nru/residual/clda_phase2.py` 复用 phase1c view bank/mirror/true 7D，仅换 base mesh，不再用 Vita clay_h3 图；identity head 缺失时拒绝渲染。`canonical/phase2/plan.json` 记录 blocked；`previews_generated=false`。全仓 305 passed / 6 skipped。A identity fit 仍未产出文件。
- **CLDA Phase 1c 完成：numeric gate 全 pass，human visual FAIL；根因是 base identity mismatch**：`canonical/phase1c/` 用 `clay_h3`（camera hash match=true）、face-mask 裁 hair alpha、镜像 negative-yaw view bank；residual/base black=0、visible_face_leak=0、neck/chest 0.80–0.99、holes<2%，所有 yaw 数值 pass。但 +20/+30/actual 3/4/actual side 仍有 **白色 clay shards（脸颊/耳侧）和深色 hair fragments（嘴/脸颊）**。这不是 alpha bug，而是 **Vita 通用头与溟月头型/发际线/耳位不一致**，H3 residual 无法对齐；继续裁 alpha 只会换位置。已切到根因修复：A 做 per-character identity fit（`head_anime_mingyue` 或 identity deformation），用 H3 neutral 26 landmarks + face/head silhouette 优化 global scale/face width/jaw/chin/eye spacing，目标 landmark RMSE≤5px、silhouette IoU≥0.95；B 暂停 shard 补丁，等 identity-fitted base 后重建 view bank。M2 仍暂停。
- **CLDA Phase 1b（view bank + true 7D）完成但 human visual FAIL，接近阈值**：`canonical/phase1b/` 3 个 per-view stack（front `pilot_05:0`、3/4 `pilot_04:13`、side `pilot_08:33`），4 层，512；runtime 最近 view + true 7D warp；top-2 blend 有 ghosting，已禁用。gate：residual black=0、base black=0、neck/chest 0.90–0.99、side **pass**；front/3/4 仅 `visible_face_leak` **0.0233/0.0214**（>0.02）fail。human visual 仍 fail：A 的 clay pose PNG 用 B1-closeup camera，B 无法直接合成，改用 h3_vita 几何上的 flat clay，导致脸颊/眼周 beige 多边形；side 只有 ~20°，无 negative-yaw / ±30° view bank。已让 A 出 `clay_h3`（h3_vita camera/pose），B 做 Phase 1c：用 clay_h3、face mask 裁 hair alpha（目标 leak<0.01）、镜像 negative-yaw view bank、真 7D ±20/±30 preview、gate 加 clay polygon/camera 检查。M2 仍暂停。
- **A `clay_h3`（h3_vita camera/pose）完成**：`runs/base_family/head_anime_vita/clay_h3/`，0/±20/±30 + `pilot_05:0` / `pilot_04:13`（yaw 23.9°）/ `pilot_08:33`（yaw 20.0°）；相机来自 `data/base_family/h3_vita/<clip>/camera.json`，control7/control_mask 记录在 `clay_h3_preview.json`；neutral clay、无深色眉/嘴块；head hash 仍 `a437f4e0…`；A 测试 21 passed；全仓 304 passed / 6 skipped。B 的 Phase 1c 用它合成，解决 B1-closeup 相机错位。
- **A neutral clay base preview 完成**：`runs/base_family/head_anime_vita/clay/`，5 个 yaw（0/±20/±30）+ 3 个 exact pose（pilot_05 f0 / pilot_04 f13 yaw 23.9° / pilot_08 f33 yaw 20.0°）；全头统一 matte clay，无纹理/异色，**near-black=0**，之前的深色眉/嘴块消失；`clay_preview.json` 记录 camera/control7/control_mask/head hash；头资产 hash 仍 `a437f4e0…`；A 测试 20 passed；全仓 302 passed / 6 skipped。B 的 Phase 1b 用这套干净 base 做真 7D + per-view canonical preview。
- **CLDA Phase 1 完成但 human visual FAIL（可修）**：`data/residual/mingyue_vita/canonical/canonical_phase1.npz`（hash `940465fe…`），4 层 `hair_back / body_clothes / hair_front / accessories`；front 结构 pass，头发/发带/耳鳍/衣服/高领连续，residual black=0，tan neck/chest 已消。3/4/side gate fail 是 **Vita base 眉毛/嘴的深色材质块**（base black 288/228 px），不是 CLDA alpha；而且当前 runtime 用 26-landmark 2D affine，三个预览几乎都是正面，**不是真 3/4/side**；phase1 还是 single-frame seed（`pilot_05:0`），3D pose-inverse/landmark 融合会 smear。已让 A 出 neutral clay base preview；让 B 做 Phase 1b：真 7D warp + **per-view canonical layers**（front/3/4/side view bank + yaw top-2 blend），不再强行融合成一张。M2 仍暂停。
- **A Vita upper-body bust 完成（CLDA 的 neck/chest base）**：`data/base_family/body_anime_vita_bust/`，843 verts / 1,682 tris，hash `0d232c4c…`，CC0；bbox z=1.270–1.475，全 `body_skin` part 1；MPFB weights `spine01/neck01/02/03`；neck seam min **0.78 mm** / mean **7.4 mm**；渲染 `runs/base_family/body_anime_vita_bust/views/bust_head_000/045/090.png` 无可见 gap/tan step；A 测试 19 passed；全仓 299 passed / 6 skipped。头资产 hash 未变（`a437f4e0…`）。臂根 caps/低模颈褶由 B 的 collar/衣服遮。
- **决策：residual 切 Canonical Layered Depth Avatar（CLDA）**（2026-11-13）：不再手工调 cards。用 A 的 Vita camera/7D + B 的自动 mask，把 H3 像素融合成 4 层 canonical `rgba/depth/normal/part/alpha/confidence`（`hair_back / body_clothes / hair_front / accessories`）；runtime 按 7D warp，D rasterizer + C shader 不变；K=4 LDI schema 不变。v5 cards 仅作初始化/诊断。计划：`docs/results/b8_clda_plan.md`；B 做 Phase 1（pilot_05 + pilot_04 单 clip preview），A 并行评估 Vita upper-body bust 以消除脖子/胸口接缝。
- **B v5 2.5D cards：pose 修好，身份件明显改善，但 human visual 仍 FAIL**：`data/residual/mingyue_vita` 的 5 个 clip 已用 Vita pose/camera（`pose_source=runs/base_family/control_maps_vita`，`control_mask=True`，各 124 帧，~2.99GB/clip）；4 个 slot `hair_back / clothes / hair_front_side / ear_headband_accessory`，实际 B1/H3 纹理；front/3/4/side 已能看到溟月长发、女仆发带、蝴蝶结、耳鳍、荷叶边衬衫，比 v4 大幅改善。但 3/4/side 有**黑色 card 块盖住眼/脸颊**（hair_front_side 在脸前、per-view alpha/RGB 不匹配或透明 RGB 黑边）；正面/侧面有**矩形 tan 脖子/胸口空档**；clothes 领口是硬 cutout；face 仍是平 tan（等 shader）。B 测试 17 passed。已要求 B：拆 bangs / hair_side_L/R、把侧发放到脸后、premultiplied/feathered alpha；补 neck/chest skin shell；clothes 领口改 V 形/曲线；加视觉 gate 检查 card 不盖眼/颊、无黑边、无 tan 矩形。M2 继续暂停。
- **B v4（Vita）built 但 human visual FAIL，且发现 LDI pose bug**：v4 用 Vita mesh 和多视角纹理，结构 gate `visual_gate_v4` pass；但 front/3/4/side 仍是 oversized swept hair cap、bangs wedge、bib-like clothes（透明洞/纹理 bleed），缺 side locks/ear fins/headband，**human visual 不通过**。更严重：`data/residual/mingyue/per_frame/pilot_05_heldout/meta.json` 的 `pose_source=data/b8/mingyue`，camera fit_points=9/rmse=4.206，而 Vita camera 是 10 点/rmse≈4.67；`nru/residual/ldi.py::load_clip_pose` 先读 `data/b8/mingyue/clips`，导致 **LDI 用 A v2 pose/camera，base depth/alpha 用 Vita，二者错位**。已要求 B：P0 修 pose 优先级并重生成到 `data/residual/mingyue_vita`；P1 放弃继续调 shell，改 **2.5D view-dependent cards**（hair_back / clothes / hair_front+bangs+side_locks / ear_fins+headband），用 B1/H3 实际像素和自动 mask，K=4 打包；human visual 通过前 M2 不训练。
- **B v3 完成（真实纹理 + smooth 3 层）**：`L00_hair_back` / `L01_clothes` / `L07_hair_front` 现在带 B1 实际纹理（std 30.7/77.9/35.1），不再纯色；UV clamp 到 [0,1]，part 0..31；5 个 pilot clip per-frame LDI 重生成；`tests/test_segmentation.py + test_residual.py` **16 passed**，全仓 **294 passed / 6 skipped / 0 failed**；结构 gate `visual_gate_v3.json` pass。
- **但 G1r 视觉仍 FAIL（主代理复核）**：头发仍是 smooth dome + blocky fringe；3/4/side 纹理拉伸、fringe 浮起；clothes 是白色 bib，不覆盖肩部；缺 side locks/ear fins/headband；base 仍是 mannequin 脸。`compare_h3_three_quarter.png` 与 H3 差距明显。结构 gate 不能替代视觉 gate；M2 仍暂停。
- **C 测试修复 + 3GB/clip 读取优化**：`tests/test_neural_shader.py` **19 passed**；`--check-data` PASS；real smoke **17.5s**（之前 ~310s）；新增 `_ResidualFrameReader` 从 ZIP_STORED `.npy` 按帧 seek，不再把 3GB/clip 读进内存；并发写 zip 的测试做稳定保护；缺失 residual 的 exit-2 测试改为临时数据副本。全仓 **294 passed / 6 skipped / 0 failed**。
- **2D baseline（同 val clips）**：`runs/b8_m2/2d_baseline_val`，248 帧：PSNR **18.85**、SSIM **0.560**、face PSNR **16.42**、face SSIM **0.442**、mask IoU **0.903**。这是 M2 必须超过的当前 2D 交付；front 已接近目标，side-face 才是差异点。
- **2D pilot_08 侧脸基线**：all PSNR **17.58**、side PSNR **17.16**（21 帧 |yaw|≥0.5）、face PSNR **17.05**、SSIM 0.608、char PSNR 14.74、flicker 0.441。侧脸面板 `panel_pilot_08_heldout_turn_f025/f033.png` 显示明显 blur/双脸/头发糊脸；PSNR 只比 front 低 0.5 dB，说明必须看结构/视觉，不能只看 PSNR。M2 目标：side PSNR ≥18.66、SSIM ≥0.64、无双脸/头发糊脸。
- **M1 D 完成（rasterizer + parity + benchmark）**：`tests/test_runtime_mesh.py` **27 passed**；grey model 512 parity IoU 0.9984–0.9988，depth mean 0.18–0.22 mm，normal mean 0.24°，UV 0.17 px，part mismatch 0%；512 持续 bench：aa=1 **4.93 ms**，aa=2 **12.06 ms**，aa=2+cull **8.98 ms**；aa=1 与 aa=2+cull 满足 ≤10 ms。产物 `runs/runtime/**`、`docs/results/b8_runtime.md`。
- **D 发现 A 的 head_anime 空间不一致（关键）**：D 的 `MeshRuntime` 与 A 的 control map 面积/深度范围一致，但整体偏移约 **(+3, −18) px / −21 mm world z**；仅平移对齐后 IoU 0.894、normal 8.8°、UV 24 px、part 6.3%。这是 A 的导出 mesh 与 Blender 渲染 rest transform 不一致，不是 rasterizer 问题（grey model 同路径 0.998 IoU / 0.24°）。已让 A bake evaluated/world rest transform 并加 parity test；修好前不能用 head_anime control maps 训练 shader。
- **端到端 runtime smoke（D rasterizer + C shader，grey model，512）**：跨模块测试 `tests/test_integration_mesh_shader.py` **1 passed**；rasterizer median **5.75 ms**，shader median **5.58 ms**，合计约 **11.3 ms/帧**（随机 shader 权重，仅接口/性能，不是画质证据）。证据 `runs/b8_m1/integration/verification.json`。
- **M1 B 第一版完成（技术链路通过，严格 gate 未过）**：自动分割 6 clips/744 帧、无人工 mask；`tests/test_segmentation.py` + `tests/test_residual.py` **14 passed**。但按契约严格阈值：adjacent fg IoU 0.873–0.967（pilot_04/clip_000001 <0.90）、ear symmetry 0.632–0.836（<0.85）、frontal reprojection 0.434–0.555（<0.85）→ **G1s strict FAIL**。Residual v1 预览中头发是浮动 image-space 碎片、发带漂浮、耳鳍脱离、3/4/side 层错位 → **G1r visual FAIL**（尽管 coverage 0.995 / occlusion 0.0027 / layer inversion 0）。已让 B 用 A 的 head_anime 3D base 重建；证据 `runs/b8_m1/residual/g1s_g1r_review_2026-11-13.md`。

## 进行中

- M1 A（`ses_e2da0337effeVOfHMlzVjZLtKt`）：Vita labels/control maps + parity 完成；现在并行评估/导出 Vita upper-body bust（`body_anime_vita_bust`），给 CLDA 的 `body_clothes` 层提供连续 neck/chest。
- M1 B（`ses_e2da0337dffenbA1NUBseqQ1s5`）：切 **CLDA Phase 1**（pilot_05 + pilot_04 单 clip canonical preview）；v5 cards 仅 diagnostic；不再手工调 card。
- M1 C：完成（19 tests；`_ResidualFrameReader` 按帧读 LDI；real smoke 17.5s）。
- M1 D：完成，rasterizer 接口冻结。
- 主代理：`nru/data/base_family_dataset.py`（schema/loader + 3 tests）、`nru/evaluate_geometry.py`（geometry/control metrics + 11 tests）、`docs/results/b8_m1_gates.md`（G1/G1a/G1r/G1s/G1d/G1c/G1i gate matrix）。
- M1 briefs：`docs/results/b8_m1_brief_A.md` … `_D.md`。

## 最近检查（02:05）

- `pytest -q`：**211 passed / 6 skipped**（新增 14 个主代理测试；skip 仍为缺 checkpoint/mediapipe/midteacher 数据）。
- import smoke：
  - OK：`nru.base.anime_head`、`nru.base.parts`、`nru.shader.model/losses/data/onnx`、`nru.runtime_mesh`、`nru.models.neural_shader`。
  - WIP：`nru.segmentation.parts` 依赖尚未写完的 `nru.segmentation.pipeline`（B 正在写）。
- 子代理产物（WIP，未验收）：
  - A：`nru/base/anime_head.py`（程序化共享二次元头：head/neck/brows/eyes/eyelids/mouth + 7D blink_l/blink_r/jaw_open/smile），`blender/base_family/preview_head.py`、`probe_grey*.py`。
  - B：`nru/segmentation/parts.py`、`data/residual/models/isnetis_anime_seg.onnx`（自动 anime 分割模型）；`nru/residual/` 仍空。
  - C：`nru/shader/{model,losses,data,onnx,blocks}.py`、`nru/models/neural_shader.py`、`nru/train_shader.py`、`configs/neural_shader_{smoke,512}.yaml`。
  - D：`nru/runtime_mesh.py`（接口/约定已按 brief 冻结）。
- 尚无 `runs/b8_m1/**` 与子代理验收文档；G1 系列 gate 未开始。
- 仓库根出现未跟踪垃圾文件 `nul`（Windows 重定向残留），已删除。
- **C 完成后的独立复核**：`tests/test_neural_shader.py` 16 passed；budget/ONNX/smoke 数字与 C 报告一致；证据 `runs/b8_m1/shader/verification.json`。
- 全仓 `pytest -q` 在 300s 超时（A/B/D 并行占 GPU/CPU，非代码失败）；等并行任务收敛后重跑全仓，先以定向测试为准。

## 最近检查（08:45）

- M2 pilot FAIL 已记录；诊断根因是 B 的 residual color atlas 是**纯色填充**（`L00_hair_back_color.png` / `L01_clothes_color.png` / `L07_hair_front_color.png`），不是实际 H3/B1 纹理；shader 无法从 flat-color 几何发明发丝/褶皱。
- A 的 Vita 探针：正面/30° 脸型明显优于程序化 mannequin，但 `face_only_090.png` 是**平面 mask**（后脑/颅骨缺失）；已要求 A 用 Body 头/颅骨 + Face 组合成 closed head。
- 定向测试：
  - A/B：`test_base_family.py + test_control_maps.py + test_segmentation.py + test_residual.py` → **30 passed / 1 failed**；失败是 LDI `uv.min()≈-0.0124` 越界（契约 [0,1]），已让 B clamp/repair。
  - 主代理/C/D：65 个定向测试 → **64 passed / 2 failed**；失败是 C 的测试假设（数据已齐时仍期待 exit 2）和 B 正在重写 residual 导致的 `BadZipFile` 并发读；已让 C 改成临时缺 residual 的用例 + 稳定 zip 保护。
- 全仓 `pytest -q` 未重跑：B/C 正在写文件，避免假失败；等 A/B/C 收敛后跑全仓。
- 当前 active：A（Vita closed head）、B（texture atlas + UV clamp + minimal residual）、C（test robustness）。D 完成。

## 阻塞/风险

- `head_anime` 的拓扑/7D retarget 是当前关键路径；若独立 mesh 做不出来，需要 CC0 anime head 模板或临时退回强 morph + 修正。
- 7D 逐眼 blink 标签不可靠；需要 `pilot_06_expr` 事件审计。
- 全自动耳鳍/发带分割风险最高；不允许人工 mask。
- 控制图/光栅器 parity 未测。
- C 的 shader 只有 250k 参数、0.97 GMAC/frame，容量可能不足以表现溟月的发丝/眼睛细节；M2 需在预算内做容量/纹理消融，必要时把 per-character adapter 用满 0.5M，或降低 context channel 换全分辨率细节。
- **缺 per-frame residual LDI 渲染器**：B 的 `residual.npz` 目前是静态 3D asset（canonical LDI），而 shader dataset 需要每帧 `residual.npz (T,K,...)`。已让 B 重建 3D residual 时加 `render_residual_ldi(asset, pose, camera, K=4)`（用 D 的 rasterizer + A 的 rig/anchors），并为 6 个 H3 clip 输出 per-frame LDI；否则 M2 无法训练。
- **character data root 已搭好（4 clips）**：`scripts/build_b8_dataset.py` 生成 `data/b8/mingyue/clips/{pilot_04,pilot_05,pilot_06,pilot_07}/{frames,masks,regions,params,control.npz,part_masks,camera.json,meta.json}`；`BaseFamilyDataset` 实测 train 3 clips/372 帧、val 1 clip/124 帧，control/base/part/camera 形状正确；`has_residual=False`，等 B 的 per-frame LDI。legacy clip_000000/1 + pilot_08 待 A/B 输出后加入。

## 下一步

1. A：修 `head_anime` 视觉（曲面眼/脸型/脖子/嘴）和 rest transform；加 rasterizer parity；把 pilot_08 加入 labels/control maps。
2. B：按 3D canonical head space 重建 residual；加 per-frame LDI renderer；按契约严格阈值重报 G1s（当前 FAIL）。
3. 主代理：等 A/B 最终资产后，用 `scripts/build_b8_dataset.py` 补齐 legacy clip_000000/1 + pilot_08；组装 `residual.npz`；跑 C 的真实 data smoke。
4. M1 gate 通过后进 M2（shader 真实训练 + 侧脸对比）；C 容量/纹理消融在 M2 做。

## 复现命令

```bash
# 测试
.venv/Scripts/python.exe -m pytest -q

# A2+ 基线
.venv/Scripts/python.exe -m nru.evaluate --checkpoint runs/a2p_512_final/best.pth --split combo_test --out runs/b8_m0/a2p_combo
.venv/Scripts/python.exe -m nru.evaluate --checkpoint runs/a2p_512_final/best.pth --split mocap_test --out runs/b8_m0/a2p_mocap

# hybrid full 32 帧
.venv/Scripts/python.exe tmp/eval_hybrid_full.py

# H3 QA
.venv/Scripts/python.exe tools/runninghub/h3_freeform.py --qa-only <mp4> --name <name> --out-dir <dir>
```
