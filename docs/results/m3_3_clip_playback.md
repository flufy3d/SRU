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
