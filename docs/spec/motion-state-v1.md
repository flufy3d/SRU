# Motion State v1（v0 的超集）

版本：`1.1.0`  
日期：2026-11-18  
状态：有效。v0（`motion-state-v0.md`，18 维）字段名、顺序、范围**不变**；v1 只追加可选字段。
v0 数据在 v1 下的解释与 v0 完全相同；读取 v0 时所有 v1 字段取中性值。

变更记录：

- **1.1.0（2026-11-18）**：追加第 6 节「root / camera 的定点接口」。只是把已有的
  `root` / `camera` 字段在硬件接口上的量化步长写清，字段语义、默认值和 v0 行为都不变；
  1.0.0 的片段在 1.1.0 读取器下逐位相同。
- 1.0.0（2026-11-15）：v0 的超集，追加可选的 `body`、`root`、`camera`。

## 1. 18 维

与 `motion-state-v0.md` 第 1 节逐字段相同（`MOTION_VERSION_V0 = "0.1.0"` 继续作为 18 维的版本）。
v1 的 `version` 为 `"1.1.0"`；读取器也接受 `"1.0.0"`（字段与 1.1.0 相同，只少第 6 节的定点约定）。

## 2. 追加字段（全部可选，缺省 = 中性）

```json
{
  "version": "1.1.0",
  "type": "motion-state-v1",
  "fps": 24,
  "motion": [[18 个数], "..."],
  "body": [[
    ["spine pitch", "spine yaw", "spine roll"],
    ["neck pitch", "neck yaw", "neck roll"],
    ["upper raise", "upper forward", "upper twist", "elbow bend", 0, 0],
    ["upper raise", "upper forward", "upper twist", "elbow bend", 0, 0],
    [0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0]
  ], "..."],
  "root": [{"position": [0, 0, 0], "rotation_euler": [0, 0, 0]}, "..."],
  "camera": [{"position": [0, 0, 0], "rotation_euler": [0, 0, 0], "fov_deg": 30}, "..."]
}
```

- `body` 每帧一项，结构沿用 v0 第 2 节的预留字段名
  `spine / neck / left_arm / right_arm / left_leg / right_leg`（数组顺序相同）。
- `root.position` 单位米，`root.rotation_euler` 单位度（世界轴 X/Y/Z），范围 ±0.5 m / ±30°。
- `camera.position` 单位米（相对默认相机），`camera.rotation_euler` 度，`fov_deg` 度；
  给出 `camera` 时**覆盖** 18 维里的 `cam_orbit_* / cam_distance`。
- 行为空或字段缺失时，与 v0 完全等价。

## 3. 身体通道定义（第一代启用的小集合）

所有角度单位为度；正方向按角色语义（`+` 见下表）。旋转取世界轴，施加在 VRM 1.0 标准化
humanoid 骨骼的静止世界位置；`q = qY(yaw) · qX(pitch) · qZ(roll)`，与头部的写法一致
（`vrmBridge.js` 的 `setWorldAxisRotation`）。父骨骼的旋转带动所有后代。

| 字段 | 骨骼 | 轴 / 范围 | 正方向 |
|---|---|---|---|
| `spine[1]` | `spine` | 绕世界 Y，±40° | + 角色向右转（同 `head_yaw`） |
| `spine[0]` | `spine` | 绕世界 X，±20° | + 前倾（躯干向 +Z 弯） |
| `spine[2]` | `spine` | 绕世界 Z，±20° | + 向角色右侧倾 |
| `neck[0..2]` | `neck` | X/Y/Z，±20° | 同头部的 pitch/yaw/roll |
| `left_arm[0]` / `right_arm[0]` | `leftUpperArm` / `rightUpperArm` | 绕世界 Z，±90° | + 手向上抬（两侧同一语义，代码按左右取符号） |
| `left_arm[1]` / `right_arm[1]` | 同上 | 绕世界 Y，±90° | + 手向前摆（+Z） |
| `left_arm[2]` / `right_arm[2]` | 同上 | 绕骨骼自身长轴（世界 X），±60° | + 外旋 |
| `left_arm[3]` / `right_arm[3]` | `leftLowerArm` / `rightLowerArm` | 绕世界 Y，0..120° | + 屈肘（手向前） |
| `*_arm[4..5]` | — | 保留，必须为 0 | — |
| `left_leg/right_leg` | — | 保留，必须为 0 | — |

左右符号：角色面向 +Z、+Y 向上时，左臂静止沿 +X、右臂沿 -X。
抬臂 `+raise`：左臂绕 Z 正转、右臂绕 Z 负转；前摆 `+forward`：左臂绕 Y 负转、右臂绕 Y 正转；
屈肘 `+bend`：左前臂绕 Y 负转、右前臂绕 Y 正转。实现见 `sru.rig.motion.body_rotations` 与
`vrm-viewer/src/vrmBridge.js` 的 `BODY_BINDINGS`，两边用同一张表。

**第一代不启用 `hips`**：裙子挂在 `hips` 下，只转 `spine` 不会让裙链摆动。需要裙摆响应时
用 `root.rotation_euler`（整体偏航）或另加 hips 通道（升 1.x）。2026-11-18 的 `body_twist`
片段就是「spine 扭转 + 小角度 root 偏航」，用来同时驱动上身和裙链。

## 4. 兼容与升版本规则

- v0 的 18 维不新增、不改名、不改范围；`Motion State v0` 的定义继续由 `motion-state-v0.md` 冻结。
- 读取器按 `version` 分流：
  - 无 `version` 或 `"0.1.0"` → v0，18 维 + 相机三维；
  - `"1.0.0"` / `"1.1.0"` → v1，18 维 + 可选 body/root/camera。
- v1 读取器必须能读 v0 文件，结果与 v0 读取器逐位相同（同一条 motion 向量）。
- v1 写出的片段同时保留 `motion`（18 维）与可选 `body`，不把身体值塞进 18 维。
- 未来增加身体/手指/道具通道时按 `1.x` 追加；删除或改变语义升 `2.0.0`。

## 5. 验收

- 一段身体动作片段在查看器与金模型里逐帧一致（骨骼旋转矩阵与表情权重）。
- 只有 18 维的 v0 片段在 v1 代码下逐位得到与 v0 代码相同的笼顶点。
- 定点控制点更新的位宽对 v1 身体姿态仍然成立（见 M3.5 结果文档）。

## 6. root / camera 的定点接口（1.1.0）

`root` 和 `camera` 在主机端仍以浮点 JSON 传递；进入硬件接口前按下面的步长量化。
量化一律「向最近舍入、半数向上」，与 `sru.rig.motion.round_half_up` 相同。

| 量 | 定点 | 分辨率 | 范围 / 说明 |
|---|---|---|---|
| `camera.position` | 有符号 Q12（int32） | 1/4096 m = **0.244 mm** | ±0.5 m 远小于 int32 |
| `camera.rotation_euler` | 有符号 Q16 度（int32） | 1/65536° = **1.53e-5°** | ±30° |
| `camera.fov_deg` | 无符号 Q8 度（int32） | 1/256° = **0.0039°** | 1–120° |
| `root.position` | 有符号 Q12（int32） | 0.244 mm | ±0.5 m |
| `root.rotation_euler` | 有符号 Q16 度（int32） | 1.53e-5° | ±30° |
| 最终视图矩阵 | 有符号 Q12（现有 `quantize.quantize_camera`） | 平移 0.244 mm / 旋转 1/4096 ≈ 0.014° | 与 M1.2 的金模型相机入口相同 |
| 焦距 | 整数像素（`round(focal)`） | 1 px | 800×600 / fov 30 时 1119–1120 px |

结论：相机六自由度的位置量化与现有视图矩阵 Q12 同一分辨率；角度用 Q16 是因为
0.014° 的视图矩阵旋转步长在 3.4 m 距离上约 0.8 mm，会把「相机绕行」的轮廓偏移
放大到 1 像素附近，Q16 的 1.5e-5° 远小于此。`camera` / `root` 只影响视图矩阵和
蒙皮后的世界变换，不改变面片、切分或填充的位宽；v0 路径不经过这些量化，逐位不变。

实现：`sru.rig.motion.quantize_v1_camera` / `quantize_v1_root`；测试
`tests/test_m3_finish.py` 检查 Q12/Q16/Q8 步长与 v0 逐位不变。
