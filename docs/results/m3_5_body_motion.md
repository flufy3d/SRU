# M3.5 身体动作

日期：2026-11-15。分支 `m1-m3`。资产：`tmp/m3_1_mingyue.sru`（4695 控制点）。

## 一句话结论

Motion State 升到 **v1.0.0**（v0 的严格超集，18 维不动），启用一小集身体骨骼（spine/neck/双臂）和
六自由度根/相机字段。新增 `body_wave` 片段（抬右手挥手 + 转身上身 + 点头）；金模型与查看器用同一张
映射表逐帧对比 **120 帧**：表情权重最大差 **2.77e-8**，6 根身体骨 + head 的旋转矩阵最大差
**7.3e-9**。定点控制点更新对 v1 身体姿态仍不溢出（最大平移 0.98 m / Q20，控制点全在 int16），
v0 18 维路径与旧公式**逐位相同（0.0）**。

## 运行命令

```sh
node scripts/m3_5_viewer_ref.mjs      # 查看器侧参数（Node 导入 vrm-viewer 模块）
python scripts/m3_5_body.py           # 一致性/位宽/6 帧全身联系表（约 45 s）
python -m pytest tests/test_body.py -q
```

## 1. 版本升级方式

- v0 的 18 维字段名、顺序、范围**不变**，`motion-state-v0.md` 原样保留。
- 新建 [`docs/spec/motion-state-v1.md`](../spec/motion-state-v1.md)：v1.0.0 = v0 的超集。
  - v0 数据（无 `version` 或 `"0.1.0"`）在 v1 代码下的解释不变；v1 字段缺省时全部中性。
  - 追加可选字段：`body`（每帧 6×6 数组，沿用 v0 预留字段名）、`root`、`camera`。
  - 不把身体值塞进 18 维；片段同时保留 `motion`（18 维）和 `body`。
- 规范没有写清的地方，本轮定的方案：
  - `body` 是**逐帧数组**（`motion` 的平行数组），不是单帧对象；
  - 角度单位为度，世界轴，正值语义按表；
  - `camera` 给出时覆盖 18 维相机三维；`root` 是整身世界变换，只作用于蒙皮结果
    （摇摆骨骼仍在世界坐标模拟，root 对发/裙的惯性没有二次加速）。
  这些已写进 v1 规范第 2、3 节。

## 2. 身体通道表（第一代启用）

| 字段 | 骨骼 | 轴 / 范围 | 正方向 | 实现 |
|---|---|---|---|---|
| `spine[1]` | `spine` | 世界 Y，±40° | 角色向右转 | `qY(+v)` |
| `spine[0]` | `spine` | 世界 X，±20° | 前倾 | `qX(+v)` |
| `spine[2]` | `spine` | 世界 Z，±20° | 向右倾 | `qZ(+v)` |
| `neck[0..2]` | `neck` | X/Y/Z，±20° | 同头部 | 同 |
| `left/right_arm[0]` | `left/rightUpperArm` | 世界 Z，±90° | 手向上抬 | 左 `+`、右 `−` |
| `left/right_arm[1]` | 同上 | 世界 Y，±90° | 手向前摆 | 左 `−`、右 `+` |
| `left/right_arm[2]` | 同上 | 骨骼长轴（世界 X），±60° | 外旋 | `+` |
| `left/right_arm[3]` | `left/rightLowerArm` | 世界 Y，0..120° | 屈肘 | 左 `−`、右 `+` |
| `arm[4..5]`、双腿 | — | 保留，必须为 0 | — | 不实现 |

`sru.motion.body_clamped` / `_rotations_for` 与 `vrm-viewer/src/vrmBridge.js` 的 `BODY_BINDINGS`
是同一张表；查看器只改参数解析与骨骼应用，不改渲染。

## 3. 两边同步与一致性

- Python：`PoseRig.pose_world(motion, body)` 对 spine/neck/双臂施加世界轴旋转，父骨骼带动后代；
  `SpringSimulator.advance(..., body=body)` 让头发/裙子随身体动。
- 查看器：`VrmMotionBridge.apply(motion, body)` → `applyBody()` 用标准化 humanoid 骨骼的
  `restQuats × qZ/qY/qX`；`main.js` 的 `state.body` 从 WebSocket 消息的 `body` 字段写入。
- 逐帧对比（Node 直接 import `vrmBridge.js` 的 `BODY_BINDINGS`、`EXPRESSION_BINDINGS`、
  `motion.js` 的 `parseMotionPayload`，与上一轮同一方法）：

| 量 | 120 帧最大差 |
|---|---:|
| 14 个表情权重 | **2.77e-8** |
| spine 旋转 | **1.1e-16** |
| neck 旋转 | **0.0** |
| leftUpperArm | **0.0** |
| rightUpperArm | **2.2e-16** |
| leftLowerArm | **0.0** |
| rightLowerArm | **1.2e-16** |
| head 旋转 | **7.3e-9** |

差异只来自片段 JSON 的 6 位小数与 float32/float64。

## 4. 位宽核对（v1 身体姿态）

`body_wave` 全 120 帧，逐帧量化蒙皮矩阵并跑 `control_update`：

| 项 | 实测 | 设计上限 |
|---|---:|---:|
| `|R_q14|` 最大 | 16384 | 32767（int16） |
| `|t_q20|` 最大 | 1,027,833 = **0.980 m** | 2^24 = 16.78 m |
| 控制点范围 | -3080 … 7146 | ±32767（int16） |
| 饱和控制点 | **0** | — |

结论：v1 身体姿态的旋转组合更大，但**单骨骼平移上界仍是绕世界锚点的 |p - R p| ≤ 2|p| ≈ 3 m**，
0.98 m 远低于 16 m；Q14 旋转不变；控制点仍在 int16。`docs/spec/fixed-point-v0.md` 第 13 节的
位宽与不溢出证明**仍然成立**，本轮不需要加位宽。

## 5. v0 兼容

用 v0 的 18 维运动（head yaw 0.7/pitch -0.4/roll 0.3）比较新 `pose_world` 与旧「只有 head」手写公式：
**最大差 0.0**（逐位）。`tests/test_control_update.py` 的中性逐位、`tests/test_motion.py` 全部通过；
v0 片段在 v1 代码下与 M3.1 的笼顶点路径逐位一致（body=None）。

## 6. 身体动作片段与看图

片段：`sru/data/clips/body_wave.motion.json`（v1.0.0，120 帧 @24 fps）：
- 18 维：`head_yaw` ±0.45、`head_pitch` ±0.20、微笑、眨眼；
- `body`：spine yaw ±20°、pitch ±4°；右臂抬 70°、前摆 ±15°、肘 15–95° 挥手；左臂轻抬 8°。

联系表：`docs/images/m3_5_body_sheet.png`（左原网格同一蒙皮矩阵 / 右金模型，400×500，6 帧）。

![M3.5 body sheet](../images/m3_5_body_sheet.png)

看图：

- **frame 0/40/80**：右臂抬起、肘弯曲（挥手），左臂略抬；胸像转向（spine yaw）让左右肩高度和
  发束位置变化；头随 `head_yaw/pitch` 点动。参考与金模型方向一致。
- **frame 20/60/100**：肘角变化，前臂在头侧上下摆；金模型袖子/手臂的粗面片随骨骼动，肩部没有
  明显塌陷；躯干和裙腰随 spine 转，裙摆在前几帧有左右摆动（v0 里裙不动，是因为没有身体骨骼）。
- **问题（静态笼）**：金模型手臂/裙子的面片很粗，裙面有大洞和缺片（当前控制笼重做中）；头发仍是
  碎片化。脸/眼的静态问题同前。**运动方向正确**：抬臂、屈肘、转上身、点头都能看出来；没有明显的
  肩/肘蒙皮撕裂或手臂反向。
- 手臂抬起后一度伸出画面上缘的照片已调整相机重拍；本联系表把举手包含在画面内。

## 7. 测试

| 测试 | 内容 | 结果 |
|---|---|---|
| `test_v0_pose_bitwise_matches_head_only` | v0 18 维 pose 与旧 head-only 公式逐位 | 通过 |
| `test_body_rotations_move_expected_bones` | spine/右臂旋转改变对应骨骼的 world 矩阵 | 通过 |
| `test_body_clamp_ranges` | body 范围 clamp、保留位清零 | 通过 |
| `test_body_clip_format_v1` | body_wave 的 version/type/body 形状 | 通过 |
| `tests/test_body.py` | 4 个用例 | **4 passed，<0.5 s** |
| 全量 `python -m pytest` | 与 M3.2/M3.3/M3.4 一起 | **273 passed，57.15 s** |

## 8. 没做到 / 未达标

1. **查看器的片段回放没有接 `body`**：`state.body` 只从 WebSocket 消息读取；用片段文件在查看器里
   播放时身体字段会被忽略。要完整支持需要在 `motion.js`/`advanceClip` 里逐帧应用 `body`。
   **2026-11-16 已补**：`motion.js` 的 `parseMotionPayload` 解析逐帧 `body`、`interpolateBody` 负责
   帧间插值；`main.js` 的 `loadClip`/`seekClip`/`advanceClip` 写 `state.body`，与 WebSocket 通道共用
   `VrmMotionBridge.apply(motion, body)`。`node scripts/m3_5_clip_body.mjs`：120 帧 × 7 根骨骼与
   WebSocket 同帧结果四元数差 **0**；v0 示例片段解析出 `body === null`，应用路径不变。
2. **没有浏览器画面一致性截图**：一致性到参数层（1e-8）和骨骼矩阵，没有查看器逐帧截图并排。
3. 身体通道只做了 spine/neck/双臂；腿、手指、root 运动、六自由度相机只实现数据通路/规范，
   没有动作片段验证。
4. 金模型手臂/裙子的粗面片和缺片是静态笼问题；肩/肘的蒙皮质量只能粗看，不能作为最终质量结论。
5. 没有做 RTL；位宽是主机端实测 + 区间分析。

## 9. 发现的规范 / 计划书问题

1. **v0 规范没有写清升版本的具体格式**（是加字段、换文件名还是新文件）。本轮按「新文件
   `motion-state-v1.md` + `version: 1.0.0` + v0 超集」处理，建议计划书/规范固化这条规则。
2. **预留字段 `body` 没有子字段语义**（`spine` 的三轴顺序、`left_arm` 六个数各是什么）。本轮
   定义了第一代语义；如果以后要与别的动捕格式互通，需要重新对齐，建议在 v1 规范里标注
   「本项目的定义，不是 VRM/ARKit 标准」。
3. **查看器的片段格式只解析 `motion`**，没有 `body`/`root`/`camera` 的逐帧支持；建议在
   `vrm-motion-bridge-v0.md` 第 5 节或 v1 规范里明确片段读取器必须支持这些字段。
4. **`root` 与摇摆骨骼的交互没有规范**：本实现把 root 当作蒙皮后变换，摇摆骨骼不感受 root 加速度。
   如果以后要做「整体移动时头发惯性」，需要把 root 纳入世界坐标模拟，建议写明当前限制。
5. **计划书 M3.5 说「启用预留的身体骨骼和六自由度相机字段」，但没给验收用的具体通道集**。
   本轮选了 4+4 个自由度（spine 3 + neck 3 + 双臂 8），建议在计划书里给出最小集合，避免每个
   实现选不同子集。

## 2026-11-16 在 16399 点资产上重跑

`python scripts/m3_5_body.py`：120 帧，查看器与金模型的骨骼旋转最大差 7.3e-9、表情权重最大差 2.8e-8；
v0 片段姿态差 0；饱和的控制点 0 个（控制点范围 −3062..7161，16 位上限 32767）。每帧渲染约 12 秒。
