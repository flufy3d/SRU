# Motion State v1（v0 的超集）

版本：`1.0.0`  
日期：2026-11-15  
状态：有效。v0（`motion-state-v0.md`，18 维）字段名、顺序、范围**不变**；v1 只追加可选字段。
v0 数据在 v1 下的解释与 v0 完全相同；读取 v0 时所有 v1 字段取中性值。

## 1. 18 维

与 `motion-state-v0.md` 第 1 节逐字段相同（`MOTION_VERSION_V0 = "0.1.0"` 继续作为 18 维的版本）。
v1 的 `version` 为 `"1.0.0"`。

## 2. 追加字段（全部可选，缺省 = 中性）

```json
{
  "version": "1.0.0",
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
屈肘 `+bend`：左前臂绕 Y 负转、右前臂绕 Y 正转。实现见 `sru.motion.body_rotations` 与
`vrm-viewer/src/vrmBridge.js` 的 `BODY_BINDINGS`，两边用同一张表。

## 4. 兼容与升版本规则

- v0 的 18 维不新增、不改名、不改范围；`Motion State v0` 的定义继续由 `motion-state-v0.md` 冻结。
- 读取器按 `version` 分流：
  - 无 `version` 或 `"0.1.0"` → v0，18 维 + 相机三维；
  - `"1.0.0"` → v1，18 维 + 可选 body/root/camera。
- v1 读取器必须能读 v0 文件，结果与 v0 读取器逐位相同（同一条 motion 向量）。
- v1 写出的片段同时保留 `motion`（18 维）与可选 `body`，不把身体值塞进 18 维。
- 未来增加身体/手指/道具通道时按 `1.x` 追加；删除或改变语义升 `2.0.0`。

## 5. 验收

- 一段身体动作片段在查看器与金模型里逐帧一致（骨骼旋转矩阵与表情权重）。
- 只有 18 维的 v0 片段在 v1 代码下逐位得到与 v0 代码相同的笼顶点。
- 定点控制点更新的位宽对 v1 身体姿态仍然成立（见 M3.5 结果文档）。
