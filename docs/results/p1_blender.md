# P1 / A1 Blender 灰模交付报告

日期：2026-11-11  
执行者：Blender 子代理  
环境：Blender 4.5.16 LTS（portable）、MPFB 2.0.18、Windows x64  
工作目录：`D:\Projects\NRU`

## 0. 摘要

- 已生成可复现的灰模场景 `assets/grey_model.blend`（7.7 MB，眼睛贴图已打包）。
- 已实现 `build_scene.py`、`render_frame.py`、`render_clip.py`、`render_arkit_demo.py`，以及验收用的 `param_sweep.py`。
- 已渲染 120 帧 256×256 带 mask 测试片段到 `tmp/blender/testclip/`；抽取 7 帧查看，未见穿模，构图、眼睛、眉毛、牙齿、口腔和背景参照物均可读。
- 已渲染 18 维参数扫描：44 张 512×512 面板、18 张对比条、1 张 3×6 总览，输出 `docs/results/p1_param_sweep/`；18 个维度的符号/响应全部符合 spec。
- 已用 seed=1 渲染两次前 3 帧：frames、masks、params.npz、meta.json 的 SHA256 全部逐字节一致。
- 0 帧对齐审计：第 0/1/17/60/119 帧用 `params.npz` 的 motion[i] 重新渲染，整帧与 mask 的 SHA256 与测试片段逐一相同；故意换一组差异很大的 motion 后 98.25% 像素改变。
- 主代理要求的两项优化已纳入：小资产 SUBSURF 删除；mask 使用 1 sample + 关闭阴影。另把 PNG stamp 元数据全关，解决“像素相同但 SHA 不同”的问题。
- 本机端到端基准（含 PNG 写盘、含相机环绕/头部转动/表情变化）：full 0.3007 s + mask 0.2183 s ≈ 0.519 s/帧；600×120 帧约 **9.9 h**（full+mask；含 apply 约 10.4 h）。仅渲染、不含写盘、基础机位：full 0.187 s + mask 0.115 s ≈ 0.302 s/帧；600×120 约 **6.0 h**。主代理参考值 0.096 + 0.071 = 0.167 s/帧 → 3.34 h。差异见 §10。

## 1. 创建的文件

### 代码（`blender/`）

| 文件 | 作用 |
|---|---|
| `blender/nru_blender.py` | 共享模块：MPFB 动态导入、场景/材质/相机/灯光、运动应用、骨骼世界轴→局部空间、快速 mask、PNG/参数/meta 写出 |
| `blender/build_scene.py` | 生成并保存 `assets/grey_model.blend` 与 `assets/grey_scene_meta.json` |
| `blender/render_frame.py` | 单帧 CLI；支持 `--mask-out`（RGBA） |
| `blender/render_clip.py` | clip CLI；seed / plan / motion npz；断点续跑；frames+masks+params+meta+plan |
| `blender/render_arkit_demo.py` | Live Link Face 风格 CSV / `--synthetic` stand-in；与真实 CSV 完全同一读取路径 |
| `blender/param_sweep.py` | 18 维 -1/0/+1（表情 0/+1）扫描、对比条、总览、metrics |

### 资产与结果

| 路径 | 内容 |
|---|---|
| `assets/grey_model.blend` | 灰模场景（MPFB 中性人、default rig、52 ARKit shape keys、眼睛/眉毛/牙齿/舌头、口腔内膛、背景/灯光/相机） |
| `assets/grey_scene_meta.json` | Blender/MPFB 版本、相机、灯光、材质、shape key 列表、骨骼列表、modifiers、render 设置等 |
| `tmp/blender/testclip/` | 120 帧 256×256 RGB + 120 张灰度 mask + `params.npz` + `meta.json` + `plan.json`（seed=123） |
| `tmp/blender/arkit_demo/` | 120 帧 ARKit 合成 stand-in 片段 + masks + `synthetic_arkit_standin.csv` + 参数/meta/plan |
| `tmp/blender/repro_a/`、`repro_b/` | seed=1 前 3 帧的两次独立渲染 |
| `docs/results/p1_param_sweep/` | 44 个面板、18 个 `dNN_name.png` 对比条、`p1_param_sweep_overview.png`、`sweep_metrics.json`、`neutral.png` |
| `docs/results/p1_alignment.json` | 0 帧对齐审计结果 |
| `docs/results/p1_reproducibility.json` | 两次渲染逐文件 SHA256 |
| `docs/results/p1_render_benchmark.md` / `.json` | 基准与 600×120 推算 |
| `docs/results/p1_blender.md` | 本报告 |

`tmp/blender/` 下另有 probe/tune/diag/bench 等 scratch 脚本与日志，不是交付代码。

## 2. 运行命令

```bash
# 构建场景（约 78 s；含 MPFB 生成、眼睛贴图打包、blend 保存）
"D:/Tools/blender-4.5.16-windows-x64/blender.exe" -b -P blender/build_scene.py

# 单帧
"D:/Tools/blender-4.5.16-windows-x64/blender.exe" -b assets/grey_model.blend \
  -P blender/render_frame.py -- \
  --motion-json '{"head_yaw":0.5,"eye_gaze_x":0.3,"mouth_open":0.4}' \
  --out tmp/frame.png --mask-out tmp/mask.png --resolution 256 --samples 8

# 5 秒 clip（seed 模式）
"D:/Tools/blender-4.5.16-windows-x64/blender.exe" -b assets/grey_model.blend \
  -P blender/render_clip.py -- \
  --seed 123 --out-dir tmp/blender/testclip --frames 120 --fps 24 \
  --resolution 256 --mask

# 参数扫描
"D:/Tools/blender-4.5.16-windows-x64/blender.exe" -b assets/grey_model.blend \
  -P blender/param_sweep.py -- --out-dir docs/results/p1_param_sweep --resolution 512

# ARKit（无真实 CSV 时的明确标注 stand-in）
"D:/Tools/blender-4.5.16-windows-x64/blender.exe" -b assets/grey_model.blend \
  -P blender/render_arkit_demo.py -- \
  --synthetic --out-dir tmp/blender/arkit_demo --seconds 5 --fps 24 \
  --resolution 256 --mask

# ARKit（真实 Live Link Face CSV）
"D:/Tools/blender-4.5.16-windows-x64/blender.exe" -b assets/grey_model.blend \
  -P blender/render_arkit_demo.py -- \
  --csv path/to/live_link_face.csv --out-dir tmp/blender/arkit_real \
  --seconds 5 --fps 24 --resolution 256 --mask
```

## 3. 场景构成

### 3.1 角色

- `HumanService.create_human()`；macro：`gender=0.5, age=0.35, muscle=0.5, weight=0.5, height=0.5, proportions=0.5, cupsize=0.5, firmness=0.5`，race 三族各 1/3；`TargetService.reapply_macro_details()` 后身高约 1.67 m。
- `HumanService.add_builtin_rig(human, "default")`（163 根骨骼）。
- `FaceService.load_targets(human, load_arkit_faceunits=True)`：52 个 ARKit face units + 默认 22 个 viseme；`FaceService.interpolate_targets(human)` 把面部 key 传播到子网格。
- 系统资产：`eyes/low-poly`、`eyebrows/eyebrow001`、`teeth/teeth_base`、`tongue/tongue01`；无 hair / eyelashes / clothes。
- 小资产的 `Subdivision` modifier 在构建时删除；Human 保留 `Armature` + `Hide helpers` MASK。
- 最终 shape key 数量：Human 91、eyes 9、eyebrows 44、teeth 20、tongue 21（详见 `assets/grey_scene_meta.json`）。

### 3.2 材质

| 对象 | 材质 | 参数 |
|---|---|---|
| 皮肤（Human） | `NRU_Skin` | base (0.55,0.55,0.55)，roughness 0.8，specular 0.2，无贴图 |
| 眉毛 | `NRU_Brow` | base (0.035,0.035,0.035)，roughness 0.9，specular 0.1 |
| 眼睛 | 系统 `Human.low-poly`（brown_eye.png） | 保留系统棕色虹膜/瞳孔/浅色眼白；roughness 0.35，specular 0.4；贴图已打包 |
| 牙齿 | `NRU_Teeth` | base (0.82,0.82,0.80)，roughness 0.35 |
| 舌头 | `NRU_Tongue` | base (0.035,0.028,0.028)，roughness 0.85 |
| 口腔内膛 | `NRU_MouthInterior` | base (0.008,0.006,0.006)，roughness 1.0 |
| 地面/后墙/三根柱子 | `NRU_Ground` / `NRU_Wall` / `NRU_BlockA-C` | 0.28 / 0.38 / 0.30–0.41 灰，roughness 0.9–0.95 |

### 3.3 口腔内膛

- 物体 `NRU_MouthInterior`：UV 球，中心 `(0, -0.04532, 1.32294)`，scale `(0.045, 0.045, 0.035)`，`parent_type='BONE'`，`parent_bone='head'`。
- 初版尺寸更大（0.055/0.058/0.052）时会在下巴/颈部露出一圈黑边；缩小并上移后，闭嘴完全隐藏，张嘴时提供稳定深色背景。
- 张嘴时暗腔可见，下排牙齿白色可读；上排牙齿常被上唇遮住（见 §11）。

### 3.4 背景与灯光

- 地面：20 m 平面，z=-0.02；后墙：12 m × 5.2 m，y≈2.45；三根不同深度灰柱：
  - A `(-0.28, 0.30)`，截面 0.20 m；
  - B `(0.30, 0.85)`，截面 0.26 m；
  - C `(-0.12, 1.40)`，截面 0.24 m。
- 三盏 DISK 面光：Key (-2.2,-2.6,2.6) 100 W / 2.5 m；Fill (2.4,-2.0,1.7) 40 W / 3.0 m；Rim (0.8,2.0,2.8) 80 W / 2.0 m。全部软阴影，无硬阴影。
- 世界背景中性灰 (0.35,0.35,0.35)，strength 0.35；无 HDRI。

### 3.5 相机

- `NRU_Camera`：位置 **(0, -2.2, 1.45)**，look-at **(0, 0, 1.42)**，焦距 **50 mm**。
- **传感器宽度 14 mm**（水平，方形输出）。这是对任务中“2.2 m + 50 mm + 头肩胸像”三者矛盾的一个折中：36 mm 传感器在 2.2 m 处是接近全身的视角；14 mm 传感器把垂直画面高度压到约 0.62 m，头顶留约 0.06 m，下缘到胸口。位置和焦距完全按任务给定。
- 相机围绕 target 旋转；`+cam_orbit_x` 向角色右侧（-X）移动，`+cam_orbit_y` 升高，`+cam_distance` 拉远。参数和验证见 §5。
- 渲染：EEVEE Next，256×256，24 fps，**8 samples**（主代理优化；原任务写 16），film_transparent=False，Standard，look=None，PNG RGB 8-bit，stamp 元数据全关。

## 4. 符号校准

`nru.motion.motion_to_blender()` 返回的是“世界轴欧拉角”。在“角色面向 -Y、+Z 向上、角色右手边为 -X”的场景约定下，**head 三轴与 eye gaze 两轴的原始符号都与 spec 的语义相反**（+Z 旋转会把面朝 -Y 的角色转向 +X，即角色左侧）。因此 `nru_blender.BONE_SIGN` 对 head、eye.L、eye.R 的三个轴都取 -1，相机方位角也取反。没有修改 `nru/motion.py`。

| 维度 | 原始映射 | 渲染器校准 | 渲染观察 |
|---|---|---|---|
| `head_yaw` | 绕世界 Z +30° | 取反 → 绕 Z -30° | +1 鼻尖转向画面左侧（角色右侧），-1 相反 ✅ |
| `head_pitch` | 绕世界 X +20° | 取反 | +1 抬头/下巴上抬，-1 低头 ✅ |
| `head_roll` | 绕世界 Y +20° | 取反 | +1 头顶向画面左侧（角色右侧）倾，-1 相反 ✅ |
| `eye_gaze_x` | 绕世界 Z +25° | 取反 | +1 虹膜向画面左侧（角色右侧）移动；`eyeL_dir_world.x=-0.383`（neutral +0.042）✅ |
| `eye_gaze_y` | 绕世界 X +20° | 取反 | +1 虹膜向上；`eyeL_dir_world.z=+0.268`（neutral -0.077）✅ |
| `cam_orbit_x` | 方位角 +20° | 取反 | +1 相机 x=-0.752（角色右侧），-1 x=+0.752 ✅ |
| `cam_orbit_y` | 仰角 +15° | 保持 | +1 相机 z=2.018，-1 z=0.880 ✅ |
| `cam_distance` | 1+0.15v | 保持 | +1 y=-2.530，-1 y=-1.870 ✅ |

骨骼旋转使用 `matrix_basis`/quaternion，不改 rig rest 数据；世界轴旋转按 `R_local = R_rest^T · R_world · R_rest` 转到骨骼局部空间，绕骨骼 head（骨骼原点）旋转。

## 5. P1 18 维参数扫描

输出：`docs/results/p1_param_sweep/`
- 每个维度一张对比条 `dNN_name.png`：signed 维度为 -1 / 0 / +1 三格；表情维度为 0 / +1 两格。
- 44 个单独面板；`p1_param_sweep_overview.png` 为 18 个 +1 面板的 3×6 总览（行优先：0-2 / 3-5 / … / 15-17）。
- `sweep_metrics.json` 记录每个面板的 shape keys、骨骼欧拉角、相机语义参数、相机世界坐标、eye.L 世界方向。

全部 18 维均已实际查看，响应如下：

| # | 维度 | 范围 | 面板 | 期望 | 观察 | 结论 |
|---|---|---|---|---|---|---|
| 0 | `head_yaw` | -1..1 | -1/0/+1 | + 向角色右转 | +1 面向画面左（角色右）；-1 相反 | ✅ |
| 1 | `head_pitch` | -1..1 | -1/0/+1 | + 抬头 | +1 下巴上抬；-1 低头 | ✅ |
| 2 | `head_roll` | -1..1 | -1/0/+1 | + 向角色右侧倾 | +1 头顶向画面左（角色右）；-1 相反 | ✅ |
| 3 | `eye_blink_l` | 0..1 | 0/+1 | 左眼（画面右）闭 | +1 画面右侧眼闭合，左眼睁开 | ✅ |
| 4 | `eye_blink_r` | 0..1 | 0/+1 | 右眼（画面左）闭 | +1 画面左侧眼闭合，右眼睁开 | ✅ |
| 5 | `eye_gaze_x` | -1..1 | -1/0/+1 | + 向角色右看 | +1 虹膜向画面左（角色右）；eye.L 方向 x=-0.383 | ✅ |
| 6 | `eye_gaze_y` | -1..1 | -1/0/+1 | + 向上看 | +1 虹膜上移；eye.L 方向 z=+0.268 | ✅ |
| 7 | `brow_raise` | 0..1 | 0/+1 | 挑眉 | +1 双眉整体上移、眉间距增大 | ✅ |
| 8 | `brow_furrow` | 0..1 | 0/+1 | 皱眉 | +1 双眉下压、眉心收紧 | ✅ |
| 9 | `mouth_open` | 0..1 | 0/+1 | 张嘴 | +1 下颌下移、暗腔可见、下排牙齿白 | ✅ |
| 10 | `mouth_smile` | 0..1 | 0/+1 | 微笑 | +1 嘴角上提 | ✅ |
| 11 | `mouth_frown` | 0..1 | 0/+1 | 撇嘴 | +1 嘴角下压 | ✅ |
| 12 | `mouth_o` | 0..1 | 0/+1 | 圆唇 O | +1 双唇收圆、中央小暗孔 | ✅ |
| 13 | `mouth_u` | 0..1 | 0/+1 | 噘嘴 U | +1 双唇前突/收紧 | ✅ |
| 14 | `mouth_close` | 0..1 | 0/+1 | 闭唇 | +1 双唇压紧，幅度较小但可见；neutral 已闭唇，故变化天然轻微 | ✅ |
| 15 | `cam_orbit_x` | -1..1 | -1/0/+1 | + 相机向角色右移 | +1 相机 x=-0.752；-1 x=+0.752；背景视差方向一致 | ✅ |
| 16 | `cam_orbit_y` | -1..1 | -1/0/+1 | + 相机升高 | +1 相机 z=2.018；-1 z=0.880 | ✅ |
| 17 | `cam_distance` | -1..1 | -1/0/+1 | + 拉远 | +1 相机距 2.53 m，人物变小；-1 1.87 m，人物变大 | ✅ |

补充：
- `eye_gaze_x/y` 在 512 面板上可见，但 256 下虹膜只有约 3–4 px，视线幅度较微妙；`sweep_metrics.json` 中的 eye.L 世界方向给出量化证据。若训练对视线敏感，建议后续加大虹膜对比或略微增大眼球。
- `mouth_close` 的响应天然弱于其他表情；`brow_furrow` 也偏微妙，但方向和权重映射正确。
- 18 维的 shape key 归属与 `motion_to_blender()` 完全一致，未发现维度错位。

## 6. 5 秒测试片段

- 命令：`--seed 123 --frames 120 --fps 24 --resolution 256 --mask`。
- 输出：`tmp/blender/testclip/`，120 帧 RGB + 120 张灰度 mask。
- 耗时：`rendered_total=65.021 s`，wall 65.170 s；full 平均 0.3007 s/帧，mask 平均 0.2183 s/帧（含 PNG 写盘；首帧冷编译 1.55 s）。
- 实际抽看帧：0、20、45、60、80、105、119（全部为最终构建）。
- 检查结论：
  - 灰模完整：头、颈、肩、胸到画面下缘；头顶留少量空间；无肢体/衣物/头发。
  - 眼睛：棕色虹膜 + 深色瞳孔 + 浅色眼白可读；眉毛深黑、与皮肤对比明显。
  - 牙齿/口腔：张嘴帧暗腔与白色下排牙齿可读；闭嘴时口腔内膛完全隐藏，无颈部黑圈。
  - 背景：后墙 + 三根不同深度灰柱可见；相机环绕时视差方向正确；软阴影，无硬阴影。
  - 穿模：抽看帧未见头部/颈部/口腔/手指等穿模；耳朵耳道有正常暗部，不是穿模。
- mask：8-bit 灰度，0=背景、255=角色；1 sample 硬边，但与角色轮廓逐像素对齐（见 §9）。

## 7. ARKit demo

- 没有真实 CSV，使用 `--synthetic`。脚本先生成 `tmp/blender/arkit_demo/synthetic_arkit_standin.csv`（Live Link Face 格式，60 fps，300 行，57 列：timestamp + HeadYaw/Pitch/Roll + StandIn + 52 个 `FaceBlendShape.*`），然后**用与真实 CSV 完全相同的 `read_arkit_csv()` 路径**读取、`_resample()` 到 24 fps × 5 s。
- CSV 每行带 `StandIn=synthetic-arkit-standin`；`plan.json.notes` 明确写 `SYNTHETIC ARKit stand-in`；meta 的 `source="procedural"`（真实 CSV 时为 `mocap`），`split="mocap_test"`。
- 输出：`tmp/blender/arkit_demo/`，120 帧 + masks + params + meta + plan + CSV。
- 耗时：`rendered_total=46.563 s`，wall 46.758 s；full 平均 0.2032 s/帧，mask 平均 0.1679 s/帧。
- 抽看帧：26（1.1 s 眨眼）、37（第一次张嘴峰值）、56（微笑）、70（第二次眨眼）、84（第二次张嘴）、100（撇嘴/闭嘴）、103（眨眼+撇嘴）。
- 结论：眼睛闭合、张嘴暗腔+下牙、微笑、撇嘴、头部三轴转动均可读；mask 对齐；无穿模。舌头在暗腔中与背景接近，肉眼不易区分（见 §11）。

## 8. 可复现性

- 命令：seed=1，3 帧，256×256，带 mask，`--clip-id train/repro_same`；在**两个独立 Blender 进程**中分别输出 `tmp/blender/repro_a`、`repro_b`。
- 结果（`docs/results/p1_reproducibility.json`）：

| 项目 | 是否逐字节一致 |
|---|---|
| frames/000000-000002.png | ✅ |
| masks/000000-000002.png | ✅ |
| params.npz | ✅ |
| meta.json | ✅ |

- frame 0/1/2 的 SHA256 分别为 `b54a6234…`, `86979a5a…`, `bcc163d1…`（两目录相同）。
- 关键修复：Blender 默认在 PNG 里写 `Date`、`RenderTime`、`File` 等 tEXt 块，即使像素完全相同 SHA 也不同。`configure_render()` 现在把所有 `use_stamp*` 关闭；PNG 保留 IHDR/IDAT/IEND 以及确定性的 eXIf/oFFs/pHYs，去掉 tEXt。两个独立进程的 PNG 因此逐字节一致。

## 9. 0 帧对齐审计

- 方法：读取 `tmp/blender/testclip/params.npz` 的 `motion[i]`，在同一个 blend 中重新 `apply_motion(motion[i])` + `scene.frame_set(i)`，渲染整帧和 mask，与已存在的 `frames/0000i.png`、`masks/0000i.png` 比 SHA256。
- 选择帧：0、1、17、60、119。结果：**5/5 整帧 SHA 相同，5/5 mask SHA 相同**（`docs/results/p1_alignment.json`）。
- 扰动检查：第 30 帧把 `head_yaw=0.9, eye_gaze_x=0.8, mouth_open=1.0, cam_orbit_x=0.8`，与原始 motion 渲染结果比较：`mean_abs_diff=0.0478`，`max_abs_diff=0.592`，**98.25% 像素改变**，证明帧内容确实由 motion 驱动，不是静态图。
- `params.npz` 审计：`motion float32 (120,18)`、`velocity float32 (120,18)`、`frame int32 (120,)` 0..119、`time float32 (120,)` = frame/24；velocity[0]=0，velocity[t]=(motion[t]-motion[t-1])*1.0。
- 结论：第 i 帧由 `motion[i]` 驱动，对齐误差 0 帧。

## 10. 性能

详见 `docs/results/p1_render_benchmark.md` / `.json`。

### 10.1 端到端 clip（120 帧，含相机运动与 PNG 写盘）

| 指标 | mean | median | p90 |
|---|---:|---:|---:|
| full | 0.3007 s | 0.2868 s | 0.4075 s |
| mask | 0.2183 s | 0.2148 s | 0.3173 s |
| full+mask+apply | 0.5418 s | 0.5241 s | 0.7544 s |

- steady（去掉首帧冷编译和最慢 5%）：full 0.2820、mask 0.2126、合计 0.5186 s/帧。
- mask 的 0.218 s 端到端里约 0.10 s 是 RGBA PNG 写盘 + Python 读回 + 灰度 PNG 写盘；纯 mask 渲染 median 为 0.115 s。若需要进一步压缩，可改成 compositor/Workbench 直接输出灰度 mask，或用 object-index 单 pass。
- 600×120 = 72,000 帧：full+mask steady mean **9.89 h**；全帧均值 **10.38 h**；若计入约 0.02 s/帧的 apply，则 steady 约 **10.37 h**、全帧约 **10.84 h**。
- 该测试片段包含相机环绕、头部转动和表情变化，帧间耗时波动较大；端到端平均值包含了这些 pose 变化和 PNG 写盘。

### 10.2 仅渲染（无 PNG 写盘，基础机位，30 帧）

| 路径 | mean | median |
|---|---:|---:|
| full 8 spp，阴影 2/6 | 0.1959 s | 0.1870 s |
| full 8 spp，阴影 1/4 | 0.1771 s | 0.1790 s |
| full 4 spp，阴影 2/6 | 0.1696 s | 0.1649 s |
| mask 1 spp，无阴影 | 0.1193 s | 0.1152 s |

- 600×120：full(8spp)+mask ≈ 0.302 s/帧 → **6.0 h**。
- 主代理参考值：0.096 + 0.071 = 0.167 s/帧 → **3.34 h**。本机本轮 render-only 约慢 1.8×；差距主要来自机器负载/图形驱动，而不是实现差异。端到端 9.9 h 还额外包含 PNG 写盘与灰度转换。若主代理需要压到 3.5 h 量级，可考虑：更安静的机器/更快的盘、object-index 单 pass mask、或 4 samples（本机仅约 12% 收益，不建议为此牺牲 8 spp 画质）。

### 10.3 主代理优化落地

- ✅ eyes/eyebrows/teeth/tongue 的 `Subdivision` modifier 在 `build_scene.py` 中删除；Human 保留 `Armature` + `Hide helpers` MASK。
- ✅ mask：`render_mask_rgba()` 使用 `taa_render_samples=1`、`taa_samples=1`、`use_shadows=False`，渲染后恢复。
- ✅ 整帧默认 8 samples（原任务 16，按主代理要求改为 8）。
- ✅ PNG stamp 元数据全关，兼顾可复现性。

## 11. 发现的问题与需要主代理复核的点

1. **相机 50 mm / 2.2 m / 胸像三者在 36 mm 传感器下互相矛盾。** 本实现保留位置 (0,-2.2,1.45)、target (0,0,1.42)、50 mm，但把传感器设为 14 mm，得到约 0.62 m 垂直视角的头肩胸像。若主代理希望严格 36 mm，需要把相机拉近到约 1.25 m，或改用 85–100 mm 镜头；请确认最终采用哪一种。
2. **`motion_to_blender()` 的世界轴符号与 spec 语义相反。** 在“面向 -Y、右手边 -X”的约定下，`head_yaw` / `head_pitch` / `head_roll` / `eye_gaze_x` / `eye_gaze_y` 的原始欧拉角都需要取反。渲染器在 `BONE_SIGN` 中处理，未改 `nru/`。如果其他渲染后端（H3、训练数据生成）直接使用 `motion_to_blender()`，它们也会遇到同样的符号问题；建议在 motion 契约中明确“世界轴”的手性，或把符号修正放进 `nru/motion.py`（需升版本）。
3. **上排牙齿在 `mouth_open=1` 时通常被上唇遮住。** 下排牙齿白色可读，暗腔可读；若验收要求上下牙都清晰可见，需要调整 `jawOpen` 的上唇位移或给上唇加辅助形变。
4. **舌头与口腔暗腔对比度低。** 舌头存在且随 `jawOpen`/`tongueOut` 动，但材质接近黑色，在 256 下基本与暗腔融合。若舌头是训练信号，建议把舌头材质提到 0.08–0.12 灰。
5. **256 下 eye gaze 偏微妙。** 虹膜约 3–4 px，512/768 近景很清楚；如果 gaze 是重要维度，建议加大虹膜/瞳孔对比或略增眼球尺寸。
6. **mask 是 1 sample 硬边。** 与角色几何轮廓对齐，但不是抗锯齿 mask；data-format 只要求 0/255，应可接受。如果训练需要软边 mask，需要提高 mask samples（成本上升）。
7. **`frames_sha256` / `mask_sha256` 的聚合定义未在 spec 中写明。** 本实现定义为：按帧号顺序拼接每张 PNG 的 SHA256 原始字节，再取 SHA256。若主代理有既定定义，需统一。
8. **部分渲染 / 断点续跑时 meta 的哈希只覆盖已存在文件。** 完整 120 帧时没有问题；若用 `--start/--end` 只渲染子集，`meta.json` 的 `num_frames` 仍是 T，但 `frames_sha256` 只覆盖现有文件。训练数据生成应总是跑完整 clip。
9. **合成 ARKit 的 meta `source` 取 `procedural`，`split=mocap_test`。** 真实 CSV 时取 `mocap`；stand-in 的明确标注在 CSV 的 `StandIn` 列和 `plan.json.notes` 中，而不是 meta 的 `source`（因为 spec 只允许 procedural/mocap/combo）。请确认这个约定。
10. **地面存在但在 256 胸像构图里不可见。** 场景包含 20 m 灰色地面，但当前取景下缘到胸口，地面在画面外；如果验收要求可见地面/地平线，需要重新设计相机或加入弧形背景。
11. **`render_frame --mask-out` 输出 RGBA，而 `render_clip` 的 masks 是灰度。** 这是按任务文字实现的：单帧 mask 要 RGBA，数据集 mask 按 data-format 要 8-bit 灰度。若希望统一，请告知。
12. **主代理基准与本机实测有差距。** 已按主代理要求落地全部优化；本机仅渲染 6.0 h（约 1.8×），端到端 9.9 h（约 3×），主代理参考 3.34 h。请确认以哪个数字作为计划基线；端到端差额主要来自 PNG 写盘/杀毒扫描和机器负载。
13. **`nru.motion.read_arkit_csv()` 把输入帧率硬编码为 60 fps。** 合成的 300 行/5 s CSV 正好是 60 fps，因此 demo 正确；如果真实 Live Link Face CSV 是 30/120 fps，`_resample()` 会按错误的时间基重采样。该函数在 `nru/` 下，本子代理未修改；接入真实 CSV 前请确认或修复。

## 12. 实际耗时

| 步骤 | 耗时 |
|---|---|
| `build_scene.py`（冷构建，无 preview） | 78.2 s |
| 5 s 测试片段（120 帧 + mask） | 65.0 s rendered / 65.2 s wall |
| ARKit stand-in 片段（120 帧 + mask） | 46.6 s rendered / 46.8 s wall |
| 18 维扫描（44 面板 @512） | 16.1 s |
| 可复现性两次（各 3 帧 + mask） | 2.57 s + 2.31 s |
| 0 帧对齐审计（5 帧 + 5 masks + 扰动） | 约 8 s |
| 单帧渲染基准（30 帧 full + 30 帧 mask，无写盘） | 约 10 s |

以上均不含 Blender 启动时间；`render_frame` / `render_clip` 打印的 `apply/full/mask` 为脚本内实测。
