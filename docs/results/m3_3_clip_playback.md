# M3.3 片段回放与 iPad 桥

日期：2026-11-14。分支 `m1-m3`。资产：冻结副本 `tmp/m3_1_mingyue.sru`。查看器：`vrm-viewer/`。

## 一句话结论

沿用查看器已有的 Motion State JSON 片段格式，做了 3 段内置片段；金模型逐帧走
motion → 摇摆骨骼 → 定点控制点更新 → 面片渲染，90 帧 400×300 片段 **每帧平均 2.99 s**（其中控制点
更新平均 1.97 ms、摇摆骨骼 51 ms），输出 PNG 序列 + GIF + 8 帧联系表（系统没有 ffmpeg）。iPad 桥用
**iFacialMocap 的公开 UDP 文本格式**（[官方通信规范](https://www.ifacialmocap.com/for-developer/)）
和 Live Link Face CSV 字段名的 JSON 包，经本地 **WebSocket** 广播；查看器加了 `?ws=` 输入通道，
实测浏览器收到 **144 帧**外部 Motion State 并写进滑条。查看器与金模型的参数映射用同一套规则分别
计算：120 帧片段上表情权重最大差 **2.85e-8**、头部旋转矩阵最大差 **1.19e-8**。

## 运行命令

```sh
# 3 段内置片段写到 sru/data/clips/
python - <<'PY'
from sru import clips
print(clips.ensure_builtin_clips())
PY

# 金模型离线渲染（默认 look_around 前 90 帧）
python scripts/m3_3_render_clip.py
python scripts/m3_3_render_clip.py --clip blink_talk --frames 60
python scripts/m3_3_render_clip.py --no-video

# iPad / 片段 -> WebSocket 广播（查看器打开 ?ws=8765）
python -m sru.ipad --source clip --clip look_around --fps 24 --ws-port 8765
python -m sru.ipad --source udp --protocol ifacialmocap --udp-port 49983 --ws-port 8765
python -m sru.ipad --test-sender --protocol ifacialmocap --seconds 2

# 查看器
cd vrm-viewer && npm run dev
# http://127.0.0.1:5173/?ws=8765
```

输出：`tmp/m3_3_clip_frames/`（PNG 序列，不入仓库）、`tmp/m3_3_clip.gif`、`tmp/m3_3_clip.json`、
`docs/images/m3_3_clip_sheet.png`（入仓库）。

## 1. 片段格式与内置片段

格式沿用 `vrm-viewer/src/motion.js` 的 `parseMotionPayload` 和
`vrm-viewer/public/samples/combo_000037.motion.json`：

```json
{
  "version": "0.1.0",
  "type": "motion-state-v0",
  "name": "look_around",
  "fps": 24.0,
  "num_frames": 120,
  "duration_s": 5.0,
  "dims": ["head_yaw", "... 18 维，顺序按 motion-state-v0"],
  "motion": [[0.0, "... 18 个数"], "... 120 帧"]
}
```

读取器兼容两种简化形式：裸 `[[...]]` 和 `{"motion": [[...]], "fps": 24}`。
`dims` 必须与 `sru.motion.DIM_NAMES` 完全一致（测试覆盖）。

内置片段（`sru/data/clips/`，24 fps，120 帧 = 5 s）：

| 文件 | 内容 | 用到的维 |
|---|---|---|
| `blink_talk.motion.json` | 眨眼说话：张嘴/圆唇/噘嘴/微笑按 0.9–1.6 Hz 起伏，每约 2.2 s 眨一次，眉与头轻微动 | mouth_open/o/u/smile、eye_blink_l/r、brow_raise、head_pitch |
| `look_around.motion.json` | 转头看左右：yaw/pitch/roll 4–6 s 周期，视线跟随，偶尔眨眼，相机轻微环绕 | head_yaw/pitch/roll、eye_gaze_x/y、eye_blink_l/r、cam_orbit_x |
| `expression_combo.motion.json` | 表情组合：微笑↔撇嘴、挑眉↔皱眉、张嘴与 O 型、视线绕圈 | mouth_smile/frown/open/o、brow_raise/furrow、eye_gaze_x/y |

片段只写 `motion`，不写速度；与 `vrm-motion-bridge-v0.md` 第 5 节一致。相机三维在片段里可选，
iPad 实时输入时由运行时 CLI `--camera` 提供。

## 2. 金模型离线渲染

`scripts/m3_3_render_clip.py` 对每一帧：

1. `SpringSimulator.advance(motion, dt)`：固定 1/60 子步推进摇摆骨骼（M3.2）；
2. 定点控制点更新（M3.1）：`ControlUpdateData` + `quantize_skin_matrices` + `control_update.update`；
3. `golden.render_stencil`（微面元填充）；
4. 写 PNG；最后拼 8 帧联系表 + GIF（无 ffmpeg）。

实测（`look_around` 前 90 帧，400×300，bust 镜头）：

| 项 | 数值 |
|---|---|
| 渲染帧数 | 90 |
| 每帧控制点更新（含蒙皮矩阵量化） | 平均 **1.97 ms**（1.3–2.2 ms） |
| 每帧摇摆骨骼（167 关节 + 229 骨姿态） | 平均 **50.8 ms** |
| 每帧面片渲染 | 平均 **2.99 s**（最长 3.17 s） |
| 90 帧总时间 | **275.8 s** |
| 视频 | 系统 `ffmpeg` 不存在 → **GIF**（`tmp/m3_3_clip.gif`）+ PNG 序列；没有 mp4 |
| 联系表 | [`docs/images/m3_3_clip_sheet.png`](../images/m3_3_clip_sheet.png) |

![M3.3 clip sheet](../images/m3_3_clip_sheet.png)

看图（8 帧，按时间顺序，左上→右下）：片段是「转头看左右」。frame 0 中性；随后头向画面左
（角色右）转、视线跟随、刘海/侧发滞后；中段头转回并低一点，前发从前额滑到脸侧；后段再向另一侧
转，发束在肩前摆动。**运动正确**：视线（虹膜）与头转方向一致，眨眼帧眼睛闭合，发束滞后于头。
**静态问题不归本轮**：头发仍是碎片化笼，很多发束是细条/缺口；脸/眼比原网格略大、口内单元外露
（M2.4/M2.6 已知）。没有因片段回放产生新的破面。

## 3. WebSocket 桥与查看器入口

### 3.1 桥（`sru/ipad.py`）

- 原有：`UDPFaceReceiver` 接收两种 iPad 面捕包 → `FacePacket.motion()` → 18 维；
  `_test_sender` 可构造测试包。`read_arkit_csv` 可回放 Live Link Face CSV。
- 新增 `MotionBroadcaster`（`websockets` 17.4 的同步服务器）：`ws://127.0.0.1:8765`，
  每条消息：

```json
{"type":"motion-state-v0","version":"0.1.0","fps":24,"frame":12,
 "source":"clip","dims":["head_yaw","..."],"motion":[0.1,"... 18 个数"]}
```

查看器只读 `motion`（18 个数），其他字段用于调试。固定帧率发送（片段按 `fps`，实时输入按
`--fps`，默认 24）；`--seconds 0` 表示一直运行。

- `--source clip`：读内置片段/JSON，循环回放（片段自带相机维；`--camera` 可覆盖）。
- `--source udp`：监听 UDP，把最新一帧转成 18 维后广播；`--protocol auto|livelink|ifacialmocap`。

### 3.2 查看器改动（只加输入通道）

`vrm-viewer/src/main.js` 末尾增加约 40 行：`?ws=8765` 或 `?ws=ws://host:port` 时连接，收到
`{"motion":[...]}` 后 `pauseClip(); applyMotion(values)`；断线 2 s 重连；状态栏显示连接与帧数。
**没有改渲染、映射、相机或姿态代码**。

实测两条链路（浏览器会话已关闭，Vite/桥进程已停止）：

1. **片段源**：`python -m sru.ipad --source clip --clip blink_talk --seconds 90 --ws-port 8766`
   + 浏览器 `?ws=8766`，状态栏「外部 Motion State：ws://127.0.0.1:8766 · 144 帧」，
   滑条值与本片段一致（某帧 `mouth_open +0.26`、`brow_raise +0.25`、`head_pitch -0.07`）。
2. **UDP 源**：`--source udp --protocol ifacialmocap --udp-port 49984 --ws-port 8767` +
   `--test-sender --protocol ifacialmocap --port 49984` + 浏览器 `?ws=8767`，
   状态栏「外部 Motion State：ws://127.0.0.1:8767 · 168 帧」，滑条
   `head_yaw +0.10`、`head_pitch -0.24`、`head_roll +0.07`、`mouth_open +0.53`、
   `mouth_smile +0.23`，与发送端 `10·sin(t)/30`、`5·cos(t)/20`、`3·sin(0.7t)/20`、
   `0.5+0.5·sin(1.3t)`、`0.5+0.5·sin(2t)` 的瞬时值一致。

## 4. iPad 数据格式与 ARKit → 18 维

### 4.1 数据包格式（公开文档）

| 来源 | 格式 | 实现 |
|---|---|---|
| **iFacialMocap v1/v2**（[官方规范](https://www.ifacialmocap.com/for-developer/)，2026-11-14 查阅） | UDP 文本，`name-value|...|= head#ex,ey,ez,px,py,pz|rightEye#...|leftEye#...|`；参数 0–100，角度为度 | `parse_ifacialmocap`；值 /100；头部 Euler X/Y/Z 映射到 `(yaw,pitch,roll)=(Y,X,Z)` |
| **Live Link Face CSV 字段**（Epic 的 CSV 导出列名 `FaceBlendShape.*`） | 本桥的 UDP 包定义为 **JSON**：`{"Timestamp":..., "FaceBlendShape.JawOpen":0.7, "HeadYaw":15, ...}` | `parse_livelink`；字段名与 CSV 一致，数值 0–1、头部为度 |
| 片段文件 | 见第 1 节 JSON | `sru.clips.read_clip` |

> **待真机校准：** Live Link Face 的实时 UDP 流没有公开协议文档，本桥采用的是「JSON 化的 CSV 字段」
> 这一自定义封装（字段名严格采用 Epic CSV 导出），**没有真机验证**。iFacialMocap 的文本格式是官方
> 文档格式，解析已用构造包验证；头部轴向/符号（iFacialMocap 的 Euler 定义与 VRM 的 +Y/+Z 语义）
> 仍需真机对照一次。

### 4.2 ARKit 52 → Motion State v0

沿用 `docs/spec/motion-state-v0.md` 第 3 节的表（`sru.motion.arkit_to_motion`），不新增维度：

| 目标维 | 来源 |
|---|---|
| `head_yaw/pitch/roll` | 头部角度 / 30、/20、/20，clamp |
| `eye_blink_l/r` | `eyeBlinkLeft/Right` |
| `eye_gaze_x` | `0.5*(eyeLookInLeft+eyeLookOutRight) - 0.5*(eyeLookOutLeft+eyeLookInRight)` |
| `eye_gaze_y` | `0.5*(eyeLookUpLeft+eyeLookUpRight) - 0.5*(eyeLookDownLeft+eyeLookDownRight)` |
| `brow_raise` | `browInnerUp + 0.5*(browOuterUpLeft+browOuterUpRight)`，clamp |
| `brow_furrow` | `0.5*(browDownLeft+browDownRight)` |
| `mouth_open` | `jawOpen` |
| `mouth_smile` | `0.5*(mouthSmileLeft+mouthSmileRight)` |
| `mouth_frown` | `0.5*(mouthFrownLeft+mouthFrownRight)` |
| `mouth_o` | `mouthFunnel` |
| `mouth_u` | `mouthPucker` |
| `mouth_close` | `mouthClose` |
| `cam_*` | 运行时滑条/CLI 提供，不从 iPad 来 |

iFacialMocap 的 `_L/_R` 后缀由 `_arkit_key` 转成 ARKit 的 `Left/Right` 命名；数值 /100。

## 5. 动作一致性验证

### 5.1 参数层（逐帧）

- Python：`sru.motion.expression_weights`（14 个 detail/look 表情）与 `head_world_rotation`。
- 查看器侧：Node 直接 import `vrm-viewer/src/vrmBridge.js` 的 `EXPRESSION_BINDINGS`、
  `HEAD_LIMITS`、`GAZE_INPUT_DEG` 和 `vrm-viewer/src/motion.js` 的 `parseMotionPayload`，
  按 `VrmMotionBridge.apply()` 的同一顺序算权重与 `q = qY·qX·qZ`（three.js Quaternion/Matrix4）。
- 输入：`sru/data/clips/look_around.motion.json` 的 120 帧。

| 量 | 120 帧最大差 |
|---|---:|
| 14 个表情权重 | **2.85e-8** |
| 头部旋转矩阵 3×3 | **1.19e-8** |

差异来自片段 JSON 的 6 位小数和 float32/float64，不是映射差异。数值表在
`tmp/m3_3_viewer_params.json` / `tmp/m3_3_match.json`。

### 5.2 画面层

- 查看器：已用 `?ws=8766` 接收片段广播 144 帧（状态栏计数），滑条与片段值一致；浏览器截图本轮没有
  保存（工具只返回文本/数据 URL，未落盘）。
- 金模型：第 2 节的 8 帧联系表。
- 因此「同一段片段在查看器和金模型里动作一致」做到了**参数逐帧一致（1e-8 量级）+ 查看器实际接收
  144 帧**；**没有做逐帧画面并排**（查看器没有导出逐帧截图的入口，本轮时间不够）。

### 5.3 iPad 实时驱动

**真机未验证（没有设备），但 UDP → 查看器的构造包链路已验证：**
- `--test-sender` 构造 iFacialMocap 文本包（官方格式），`parse_packet` 解析出正确的 18 维
  （`tests/test_ipad.py`）；
- 实跑 UDP 49984 → 桥 → WS 8767 → 浏览器 `?ws=8767`，查看器收到 **168 帧**，滑条值与发送端
  的正弦公式一致（见第 3.2 节）；
- 片段源也跑通同一广播链路（144 帧）。
仍待真机校准：iFacialMocap 头部 Euler 的轴向/符号、Live Link Face 的实时包格式（无公开文档）。

## 6. 测试

| 测试 | 内容 | 结果 |
|---|---|---|
| `test_parse_livelink_packet` | JSON 包 → 18 维（张嘴/微笑/头部） | 通过 |
| `test_parse_ifacialmocap_packet` | 官方文本格式 → 18 维 | 通过 |
| `test_clip_roundtrip_and_message` | 片段写/读、dims、WebSocket 消息 | 通过 |
| `test_builtin_clips_are_valid` | 3 段内置片段范围/有限性 | 通过 |
| `tests/test_ipad.py` | 4 个用例 | **4 passed，0.1 s** |
| `tests/test_spring.py` | 6 个用例（M3.2） | 6 passed，2.8–3.6 s |
| 全量 `python -m pytest` | 与 M3.2 一起 | **273 passed，57.15 s** |

## 7. 没做到 / 未达标

1. **查看器与金模型的逐帧画面并排没有做**；一致性到参数层（1e-8）和查看器实际接收 144 帧。
2. **iPad 真机实时驱动未验证**；只有构造包 + UDP → WS → 浏览器链路。
3. **没有 ffmpeg**，视频是 GIF + PNG 序列；GIF 只有 200 px 宽。
4. 片段渲染 400×300、90 帧用了约 4–5 分钟；没有做更长片段或更高分辨率。
5. Live Link Face 的实时 UDP 包格式没有公开文档，本桥的 JSON 封装是自定义的，需真机校准。
6. 查看器只加了 `?ws=` 输入通道；没有做录制、时间轴同步、丢帧补偿。

## 8. 发现的规范 / 计划书问题

1. **计划书 M3.3 要求「iPad 经本地 WebSocket 桥同时驱动查看器」**，但查看器原本没有 WebSocket
   入口；本轮只加了 `?ws=` 输入通道（约 40 行），没有改渲染。建议把「查看器输入通道」列为 M3.3
   的正式产出，避免下一轮重复约定。
2. **查看器与金模型的片段相机口径不同**：查看器的相机由自身包围盒决定，金模型用固定 bust 镜头；
   片段里的 `cam_*` 只在各自实现里解释。建议规范补一条「片段回放的相机基准」。
3. **Live Link Face 没有公开的实时 UDP 协议**；`sru/ipad.py` 文件头原来写「UDP JSON」但没有出处。
   本轮把来源和「待真机校准」写进文档，建议规范明确只支持 iFacialMocap 官方文本格式，或由用户
   提供真机抓包后再定 Live Link 的格式。
4. **Motion State v0 没有片段版本/帧号字段**；查看器读取时用 `fps` + 数组下标，桥的消息另外加了
   `frame`。建议在 `vrm-motion-bridge-v0.md` 第 5 节把 `name`、`frame` 等可选字段写清。
5. **`vrm-viewer/public/samples/` 的两段现成片段是 24 fps、120 帧**，但 `motion` 的数组没有和
   `dims` 做一致性校验；本轮 `sru.clips.read_clip` 校验了 18 维，建议查看器也加。

## 2026-11-16 在 16399 点资产上重跑

`python scripts/m3_3_render_clip.py --frames 12 --no-video`：12 帧跑完，控制点更新每帧 7.6 毫秒，金模型渲染每帧约 9.3 秒
（旧资产约 3 秒一帧；面片数从约 4000 涨到 12973）。

## 2026-11-18 收尾

资产：`tmp/mingyue_5000.sru`（16128 片 / 19446 点，格式 0.5.0），金模型统一经
`sru.asset.render.render_kwargs` 读位移与烘焙色。查看器截图走浏览器 capture 模式
（`?capture=1`，见 `vrm-viewer/src/main.js`）POST 到 `scripts/m3_3_shot_server.py`；
这是仓库里第一次有「查看器逐帧落盘」的脚本，M2.5/M2.6 的参考图其实是离线原网格
光栅（`scripts/m2_5_eval.py::rasterize_ref`），不是查看器截图，本轮沿用同一台
无人值守浏览器（cloudcli-browser）并把落盘接口补上。

### A.1 逐帧画面并排

```bash
# 金模型（8 帧/段，800×600，cuda，位移+烘焙色）
.venv/Scripts/python.exe scripts/m3_3_render_clip.py --clip look_around \
  --frames 120 --picks 0,17,34,51,68,85,102,119 --size 800 600 --textured \
  --backend cuda --save-masks --camera 0 1.50 0.55 0 1.50 0 25 \
  --out-dir tmp/m3b/gold_look_face --image-dir tmp/m3b/gold_look_face
.venv/Scripts/python.exe scripts/m3_3_render_clip.py --clip blink_talk ...同上...
# 查看器：浏览器打开
# http://127.0.0.1:5173/?capture=1&clip=/m3/look_around.motion.json&frames=0,17,...\
#   &cam=0,1.50,0.55,0,1.50,0,25&w=800&h=600&name=look_around&pose=tpose
# 数字与并排图
.venv/Scripts/python.exe scripts/m3_3_side_by_side.py --clip look_around --tag look_around ...
```

机位用 M2.5 的 **face** 预设 `(0,1.50,0.55)->(0,1.50,0) fov 25`，查看器统一
`pose=tpose`（金模型是静止 T-pose；查看器默认「自然垂手」会多出 30° 手臂差）。
片段的 `cam_*` 三维在两边都置零，相机口径单列在 M3.5 B.2。

| 片段 | 帧 | IoU 最小 / 平均 | 头部朝向差 | 表情权重最大差 | 嘴部区域像素差 | 眼部区域像素差 |
|---|---|---:|---:|---:|---:|---:|
| look_around | 0,17,34,51,68,85,102,119 | **0.9966 / 0.9990** | 0.048° | 4.86e-7 | 23.54 | 22.85 |
| blink_talk | 同上 | **0.9932 / 0.9939** | 0.048° | 4.51e-7 | 24.16 | 23.24 |

M2.5 的轮廓门槛 **IoU ≥ 0.98**，两段都过。嘴/眼像素差是两边原样 RGB 的平均绝对差：
查看器有 3 盏灯 + 半球光，金模型是 `ambient=255` 的平光，所以这个数包含着色差，
不是色差指标的 8。头部朝向从两边骨骼矩阵读：金模型取
`pose[head]·rest[head]^-1`，查看器取 head 世界四元数相对加载时 rest 四元数。
0.048° 是常数，来源是 VRM 归一化骨骼 rest 与资产 rest 的基差，不是运动差
（骨骼**位置**逐位相同，见下）。表情权重最大差 5e-7，来源是 float32。

**嘴部可见机位的补充**：上面 M2.5 face 机位把嘴裁在画面下缘。为了给嘴/眼数字，
另拍了正常头肩机位 `(0,1.47,0.95)->(0,1.47,0) fov 32`：blink_talk 第 34 帧
IoU **0.9686**、嘴部 MAE 23.00、眼部 22.81；look_around 第 0 帧 IoU 0.9966 不适用该机位。
换成 `0.75 m` / `0.68 m` 也分别是 0.9674 / 0.9702。**这两个数低于 0.98**，原因不是
运动：把摇摆骨骼关掉（`spring=0`）仍是 0.9764；M2.5 静态 upper 机位对同一资产是
0.9859。低在**头发/衣服的轮廓近似**（原网格 vs 16128 片面片），不是帧间动作。
因此主验收用 M2.5 的 face 机位（过 0.98），嘴部可见机位的 IoU 如实记为未过。

并排图（每帧左查看器 / 右金模型）：

- `tmp/m3b/side_frames/m3_3_side_look_around_<帧>.png`（未入库）、`..._sheet.png`
- `tmp/m3b/side_frames/m3_3_side_blink_talk_<帧>.png`（未入库）、`..._sheet.png`
- GIF：`tmp/m3b/m3_3_side_look_around.gif`、`tmp/m3b/m3_3_side_blink_talk.gif`

### A.2 iPad 协议、映射与链路

**协议有两条，都是 App 原生格式（不是自定义 JSON）：**

| App | 端口 | 包格式 | 实现 |
|---|---|---|---|
| iFacialMocap v1/v2 | UDP **49983** | 文本，`name-value|...|=head#ex,ey,ez,px,py,pz|rightEye#...|leftEye#...|`；v2（App 1.1.8+）用 `&` 分隔名字和值；参数 0–100，角度为度。官方：<https://www.ifacialmocap.com/for-developer/>（2026-11-18 查阅） | `parse_ifacialmocap`，支持 `-`/`&`、前导 `?`、`sru_meta-<seq>,<sent_ms>`（本桥测延迟用，App 不会发） |
| Live Link Face（Epic，UE 5） | UDP **11111** | 二进制 v6，大端：`u8 version=6 | i32 device_id_len | device_id | i32 subject_len | subject | u32 frame | f32 subframe | u32 fps_num | u32 fps_den | u8 count | f32 × count`；count=61（52 ARKit + HeadYaw/Pitch/Roll + 6 个眼角度）。字段顺序来自公开反序列化实现 <https://github.com/aelzeiny/Animoji/blob/main/livelink.py>（它引用 `AppleARKitLiveLinkSource.cpp`，2026-11-18 查阅） | `parse_livelink_udp`，`parse_packet` 按首字节 6 自动识别 |

`--protocol livelink` 现在指 Live Link Face 原生 UDP；旧的「JSON 化 CSV 字段」保留为
`--protocol livelink-json`（只用于旧测试，不再作为 App 格式声明）。

**52 ARKit → Motion State v0 18 维**（沿用 `sru.motion.arkit_to_motion`，与
`docs/spec/motion-state-v0.md` 第 3 节同一张表；Live Link 的 61 个 float 前 52 个按
`ARKIT_52` 顺序，索引 52/53/54 是 HeadYaw/Pitch/Roll）：

| 目标维 | 来源 |
|---|---|
| `head_yaw/pitch/roll` | 头部角 /30、/20、/20，clamp；iFacialMocap 的 Euler X/Y/Z 映射到 `(yaw,pitch,roll)=(Y,X,Z)`，Live Link 直接取索引 52/53/54 |
| `eye_blink_l/r` | `eyeBlinkLeft/Right` |
| `eye_gaze_x` | `0.5*(eyeLookInLeft+eyeLookOutRight)-0.5*(eyeLookOutLeft+eyeLookInRight)` |
| `eye_gaze_y` | `0.5*(eyeLookUpLeft+eyeLookUpRight)-0.5*(eyeLookDownLeft+eyeLookDownRight)` |
| `brow_raise` | `browInnerUp+0.5*(browOuterUpLeft+browOuterUpRight)`，clamp |
| `brow_furrow` | `0.5*(browDownLeft+browDownRight)` |
| `mouth_open` | `jawOpen` |
| `mouth_smile` | `0.5*(mouthSmileLeft+mouthSmileRight)` |
| `mouth_frown` | `0.5*(mouthFrownLeft+mouthFrownRight)` |
| `mouth_o` | `mouthFunnel` |
| `mouth_u` | `mouthPucker` |
| `mouth_close` | `mouthClose` |
| `cam_*` | 运行时 CLI/滑条，不从 iPad 来 |

**模拟发送端**：`scripts/m3_3_fake_ipad.py`，60 Hz，四段各 2 s（眨眼、张嘴、微笑、转头），
支持 `--protocol ifacialmocap|livelink`、`--drop-every`、`--reorder-every`、`--log`。

```bash
# 终端 1：截图 sink（查看器 capture/live 钩子 POST 到这里）
.venv/Scripts/python.exe scripts/m3_3_shot_server.py --port 8898 --out-dir tmp/m3b/capture
# 终端 2：桥（同时落盘收到的 Motion State）
.venv/Scripts/python.exe -m sru.ipad --source udp --protocol ifacialmocap \
  --udp-port 49983 --ws-port 8765 --fps 24 --seconds 24 \
  --record tmp/m3b/ipad_record.motion.json
# 浏览器：http://127.0.0.1:5173/?ws=8765&snap=1
# 终端 3：60 Hz 模拟 iPad
.venv/Scripts/python.exe scripts/m3_3_fake_ipad.py --protocol ifacialmocap \
  --seconds 8 --log tmp/m3b/live_send.json
```


**整条链路实测**（8 s 发送，`--source udp --protocol ifacialmocap --fps 24 --ws-port 8765`）：

| 项 | 结果 |
|---|---|
| 发送 | 480 包（60 Hz × 8 s） |
| UDP 接收 | **480 包，seq 缺口 0，乱序 0**；UDP+解析延迟中位 **0.04 ms**、p95 **2.52 ms**（单独 3 s 测） |
| 桥输出 | 193 条（24 fps 定速广播；60→24 的帧是**按设计丢弃**，不是网络丢包），seq 缺口 0/乱序 0 |
| 查看器收到 | 143 条（含下面断线重连的两段），画面有响应；4 张截图见下 |
| 端到端延迟（发送时间戳 → 查看器 `Date.now()`） | 中位 **146.4 ms**、p95 **188.5 ms**（不带截图钩子；带 `snap=1` 的 8 s 跑为 256.9 / 517.6 ms，PNG 编码拖慢浏览器事件循环） |
| 故意丢包/乱序 | `--drop-every 50 --reorder-every 70`：生成 300、发出 295，桥报 **缺口 7、乱序 2**，广播不中断 |
| 断线重连 | 停桥后查看器 2 s 重试；第二次桥启动后从 seq=1 重新收到，样本在 8.7 s 后恢复（143 条样本中第 71 条起为第二段） |

端到端 146 ms 比 UDP 段高两个数量级，瓶颈是浏览器事件循环 + 24 fps 桥 + PNG 截图，
不是 UDP。要压到 50 ms 以内需要把桥改成 60 fps 直发、查看器用 OffscreenCanvas/Worker；
本轮没有改。

**4 张查看器截图**（正常查看器，`?ws=8765&snap=1`，由页面自己 POST PNG）：

- `docs/images/m3_3_ipad_live_blink.png`（闭眼）
- `docs/images/m3_3_ipad_live_mouth.png`（张嘴）
- `docs/images/m3_3_ipad_live_smile.png`（微笑）
- `docs/images/m3_3_ipad_live_turn.png`（转头）

**金模型回放**：桥 `--record tmp/m3b/ipad_record.motion.json` 落盘 193 帧（24 fps），
再用 `scripts/m3_3_render_clip.py --clip tmp/m3b/ipad_record.motion.json --picks 0,28,...,192`
渲 8 帧（800×600、位移+色），联系表 `docs/images/m3_3_ipad_gold_sheet.png`。

**真机接入步骤**（未实测，供用户以后试）：

1. iPad 装 **iFacialMocap**（App Store）。手机与 PC 同一局域网。
2. App → 齿轮 → Destination Settings：IP 填 PC 的局域网地址（`ipconfig` 的 IPv4），
   Port 填 **49983**，Protocol 选 **UDP**；打开 tracking 页面开始发送。
3. PC 防火墙放行入站 UDP **49983**（iFacialMocap）/ **11111**（Live Link Face），
   以及 TCP **8765**（WebSocket，仅本机可只放行 127.0.0.1）。
4. PC 跑 `.venv/Scripts/python.exe -m sru.ipad --source udp --protocol ifacialmocap --udp-port 49983 --ws-port 8765`，
   浏览器开 `http://127.0.0.1:5173/?ws=8765`。
5. Live Link Face：App → Live Link → 添加目标 IP/端口 11111，打开 Live；PC 用
   `--protocol livelink --udp-port 11111`。头部角度的单位和符号仍需真机对照一次
   （公开反序列化只给出字段顺序，没有单位说明；本实现按度处理）。

### 本轮没做到

1. 真机 iPad 仍未测（用户 2026-11-18 决定只打通连线）。
2. 嘴部可见机位的 IoU 0.968–0.970 低于 0.98，原因是静态头发/衣服轮廓；M2.5 face
   机位过线。
3. 端到端 146 ms 偏高，见上。

### 全量测试

`python -m pytest -q --durations=10`：**486 passed，69.69 s**（安静机器；浏览器/Vite
还在跑时同一套测试是 230 s，测试本身没变慢）。新增 `tests/test_m3_finish.py` 5 条
0.06 s，覆盖两种协议、模拟发送端往返、相机/root 定点与 v0 逐位不变。
