# Motion State v0（冻结版）

版本：`0.1.0`  
冻结日期：2026-11-11  
状态：A0 冻结。任何字段增删、顺序变化、范围变化都必须升版本号。

## 1. 18 维定义

所有维度按下列顺序存放在一个 `float32[18]` 向量中。归一化维度范围是 `[-1, 1]`，表情类维度有效范围是 `[0, 1]`，负值在驱动层按 0 处理。

| # | 名称 | 范围 | 含义 | Blender 驱动 |
|---|---|---|---|---|
| 0 | `head_yaw` | [-1,1] | 头部左右转，+ 为角色向右转 | `head` 骨骼，绕世界 Z 轴 ±30° |
| 1 | `head_pitch` | [-1,1] | 头部俯仰，+ 为抬头 | `head` 骨骼，绕世界 X 轴 ±20° |
| 2 | `head_roll` | [-1,1] | 头部侧倾，+ 为向角色右侧倾 | `head` 骨骼，绕世界 Y 轴 ±20° |
| 3 | `eye_blink_l` | [0,1] | 左眼眨眼 | `eyeBlinkLeft` 形变 |
| 4 | `eye_blink_r` | [0,1] | 右眼眨眼 | `eyeBlinkRight` 形变 |
| 5 | `eye_gaze_x` | [-1,1] | 视线左右，+ 为角色向右看 | `eye.L` / `eye.R` 骨骼，绕世界 Z 轴 ±25° |
| 6 | `eye_gaze_y` | [-1,1] | 视线上下，+ 为向上看 | `eye.L` / `eye.R` 骨骼，绕世界 X 轴 ±20° |
| 7 | `brow_raise` | [0,1] | 挑眉 | `browInnerUp` + `browOuterUpLeft/Right` |
| 8 | `brow_furrow` | [0,1] | 皱眉 | `browDownLeft/Right` |
| 9 | `mouth_open` | [0,1] | 张嘴 | `jawOpen` |
| 10 | `mouth_smile` | [0,1] | 微笑 | `mouthSmileLeft/Right` |
| 11 | `mouth_frown` | [0,1] | 撇嘴 | `mouthFrownLeft/Right` |
| 12 | `mouth_o` | [0,1] | 圆唇（O 型） | `mouthFunnel` |
| 13 | `mouth_u` | [0,1] | 噘嘴（U 型） | `mouthPucker` |
| 14 | `mouth_close` | [0,1] | 闭唇 | `mouthClose` |
| 15 | `cam_orbit_x` | [-1,1] | 相机环绕左右，+ 为相机向角色右侧移动 | 相机方位角 ±20° |
| 16 | `cam_orbit_y` | [-1,1] | 相机环绕上下，+ 为相机升高 | 相机仰角 ±15° |
| 17 | `cam_distance` | [-1,1] | 相机远近，+ 为拉远 | 距离 0.85×–1.15× |

### 速度

帧网络输入是 `18 + 18 = 36` 维：

```text
input = concat(motion[t], velocity[t])
velocity[t] = (motion[t] - motion[t-1]) * (24 / fps)
```

`velocity[0] = 0`。训练时统一按 24fps 计算；推理时按实际帧率换算到 24fps。

## 2. 预留字段（第一代不使用）

以下字段只出现在数据包/运行时 JSON 中，不进入 18 维向量。A0 冻结字段名，第一代必须原样保留：

```json
{
  "body": {
    "spine": [0, 0, 0],
    "neck": [0, 0, 0],
    "left_arm": [0, 0, 0, 0, 0, 0],
    "right_arm": [0, 0, 0, 0, 0, 0],
    "left_leg": [0, 0, 0, 0, 0, 0],
    "right_leg": [0, 0, 0, 0, 0, 0]
  },
  "camera": {
    "position": [0, 0, 0],
    "rotation_euler": [0, 0, 0],
    "fov_deg": 30
  },
  "root": {
    "position": [0, 0, 0],
    "rotation_euler": [0, 0, 0]
  }
}
```

第一代运行时遇到这些字段直接忽略。

## 3. ARKit 52 → 18 映射

`nru/motion.py` 中的 `arkit_to_motion()` 实现下表。输入同时包含 52 个 blendshape 和可选的头部角度（度）。

| 目标维 | 来源 |
|---|---|
| `head_yaw` | `head_deg[0] / 30`，clamp |
| `head_pitch` | `head_deg[1] / 20`，clamp |
| `head_roll` | `head_deg[2] / 20`，clamp |
| `eye_blink_l` | `eyeBlinkLeft` |
| `eye_blink_r` | `eyeBlinkRight` |
| `eye_gaze_x` | `0.5*(eyeLookInLeft + eyeLookOutRight) - 0.5*(eyeLookOutLeft + eyeLookInRight)` |
| `eye_gaze_y` | `0.5*(eyeLookUpLeft + eyeLookUpRight) - 0.5*(eyeLookDownLeft + eyeLookDownRight)` |
| `brow_raise` | `browInnerUp + 0.5*(browOuterUpLeft + browOuterUpRight)`，clamp |
| `brow_furrow` | `0.5*(browDownLeft + browDownRight)` |
| `mouth_open` | `jawOpen` |
| `mouth_smile` | `0.5*(mouthSmileLeft + mouthSmileRight)` |
| `mouth_frown` | `0.5*(mouthFrownLeft + mouthFrownRight)` |
| `mouth_o` | `mouthFunnel` |
| `mouth_u` | `mouthPucker` |
| `mouth_close` | `mouthClose` |
| `cam_*` | 不来自 ARKit，由运行时滑条/鼠标提供 |

实时 iPad 输入（Live Link Face / iFacialMocap）先用该表得到 15 个面部维，相机 3 维由用户控制。

## 4. 18 → Blender 映射

`motion_to_blender()` 返回：

- `shape_keys: dict[str, float]`，直接写 `key_blocks[name].value`；
- `bones: dict[str, (rx, ry, rz)]`，世界轴旋转（弧度），脚本负责转换到骨骼局部空间；
- `camera: dict`，包含 `azimuth_deg`、`elevation_deg`、`distance_scale`。

表情形变按以下权重分配：

| 维 | 形变 |
|---|---|
| `eye_blink_l` | `eyeBlinkLeft = v` |
| `eye_blink_r` | `eyeBlinkRight = v` |
| `brow_raise` | `browInnerUp = 0.8v`，`browOuterUpLeft = v`，`browOuterUpRight = v` |
| `brow_furrow` | `browDownLeft = 0.8v`，`browDownRight = 0.8v`，`browInnerUp += 0.2v` |
| `mouth_open` | `jawOpen = v` |
| `mouth_smile` | `mouthSmileLeft = v`，`mouthSmileRight = v` |
| `mouth_frown` | `mouthFrownLeft = v`，`mouthFrownRight = v` |
| `mouth_o` | `mouthFunnel = v` |
| `mouth_u` | `mouthPucker = v` |
| `mouth_close` | `mouthClose = v` |

同一形变被多个维驱动时取 `max`，避免叠加超限。

## 5. 验收脚本

- `python -m nru.motion --selftest`：检查维度顺序、范围、ARKit 映射、速度计算。
- `blender -b -P blender/render_frame.py -- --motion-json '{...}' --out x.png`：P1 ①。
- `blender -b -P blender/render_clip.py -- --motion data/.../params.npz --out ...`：P1 ②。
- `python -m nru.motion --arkit-csv <csv> --out <npz>`：P1 ③。


## 6. 实现补充：Blender 世界轴手性

`motion_to_blender()` 返回的是“世界轴欧拉角”，不是骨骼局部欧拉角。Blender 场景约定为角色面向 -Y、角色右手边为 -X；在这个约定下，`head_yaw` / `head_pitch` / `head_roll` / `eye_gaze_x` / `eye_gaze_y` 的原始世界轴旋转需要取反才能得到 spec 中的语义方向。渲染器在 `blender/nru_blender.py` 的 `BONE_SIGN` 中统一取反，并在 P1 参数扫描中逐维验证。

因此：

- 训练数据 / 学生模型 / 运行时看到的 `+head_yaw` 等语义是 spec 定义的“角色向右转”等，方向正确。
- 如果新的后端直接调用 `motion_to_blender()`，必须同样应用 `BONE_SIGN`，或使用 `nru.motion` 中未来新增的 `motion_to_backend()` 语义接口。
- 本节只是澄清，不改变 18 维字段、顺序或范围，版本仍为 `0.1.0`。

## 7. VRM 后端（2026-11-13 新增）

18 维到 VRM 1.0 的表情/骨骼/相机映射见
[`vrm-motion-bridge-v0.md`](vrm-motion-bridge-v0.md)。该后端不改变本节字段和范围；
查看器实现位于 `vrm-viewer/`，`params.npz` 可用 `scripts/export_motion_clip.py` 转成回放 JSON。
