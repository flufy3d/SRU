# Motion State v0 → VRM 1.0 桥接规范

版本：`0.1.1`  
日期：2026-11-16  
状态：有效。18 维契约不变。SRU 的控制点更新（计划书 M3.1）沿用本文的映射。  
变更：0.1.1 新增 §3.1.1「嘴形组归一化」（仅映射行为，不改维度表）。

## 1. 范围

本文定义冻结的 Motion State v0（`docs/spec/motion-state-v0.md`）如何驱动一个 VRM 1.0 角色。
查看器是 SRU 的参考渲染器，下面这条链路给出每一维的标准答案：

```text
18 维参数 / ARKit / 片段 JSON
        ↓
vrm-viewer（three.js + @pixiv/three-vrm）
        ↓
VRM 表情 + humanoid 骨骼 + 相机
```

本文只定义参数到角色的映射，不涉及面片资产和硬件。

## 2. 契约

- 18 维字段名、顺序、范围与 `sru/rig/motion.py`、`docs/spec/motion-state-v0.md` **完全一致**。
- `MOTION_VERSION` 仍为 `0.1.0`；本桥接不新增、不删除维度。
- 表情类维度在驱动层 clamp 到 `[0, 1]`；负值按 0。
- 相机三维仍由运行时提供，不从 ARKit 来。
- 速度（18 维差分）不需要：VRM 查看器逐帧插值即可，片段 JSON 只存 `motion`。

## 3. 18 维映射

### 3.1 表情

优先使用 DeepSeek-chan VRM 的 `detail_*` 自定义表情，而不是 `happy` / `angry` 等 preset。
原因是 preset 会把眼睛和嘴绑在一起（例如 `happy` 同时驱动眼型和嘴型），单维扫描时无法判断
是哪一维在动。`detail_*` 是拆开的部件，适合接口验证。

| # | Motion State | VRM 目标 | 增益 | 说明 |
|---|---|---|---|---|
| 3 | `eye_blink_l` | `detail_blink_L` | 1.0 | 左眼眨眼 |
| 4 | `eye_blink_r` | `detail_blink_R` | 1.0 | 右眼眨眼 |
| 7 | `brow_raise` | `detail_brow_surprised` | 1.0 | 挑眉；模型里最接近「双眉上抬」的部件 |
| 8 | `brow_furrow` | `detail_brow_angry` | 1.0 | 皱眉 |
| 9 | `mouth_open` | `detail_aa` | 1.0 | 张嘴 |
| 10 | `mouth_smile` | `detail_happy_mouth` | 1.0 | 仅嘴部微笑，不带动眼睛 |
| 11 | `mouth_frown` | `detail_sad_mouth` | 1.0 | 撇嘴 |
| 12 | `mouth_o` | `detail_oh` | 1.0 | O 型 |
| 13 | `mouth_u` | `detail_ou` | 1.0 | U 型 |
| 14 | `mouth_close` | `detail_ih` | 0.65 | **近似**：VRM 1.0 没有 `mouthClose` 形变，`ih` 是此模型最接近的闭口形状 |

同一目标被多于一维驱动时取 `max`，不叠加，避免超过 1.0。每帧先 `resetValues()` 再写入，
保证滑条归零时没有残留权重。

#### 3.1.1 嘴形组归一化

嘴形组 = Motion State v0 中名字以 `mouth_` 开头、且在上表里有表情目标的全部维度：
`mouth_open`→`detail_aa`、`mouth_smile`→`detail_happy_mouth`、`mouth_frown`→`detail_sad_mouth`、
`mouth_o`→`detail_oh`、`mouth_u`→`detail_ou`、`mouth_close`→`detail_ih`（增益 0.65）。

先按上表算出每个嘴形维度的原始权重（含 gain 与 `[0,1]` 钳制），记它们的和为 `S`：

```text
w_d = clamp(clamp(x_d, 0, 1) · g_d, 0, 1)        d ∈ 嘴形组
S   = Σ_d w_d
w'_d = w_d · (1/S)  若 S > 1
w'_d = w_d          若 S ≤ 1
w'_d / w'_e = w_d / w_e                         组内比例不变
```

即 `S > 1` 时整组乘以 `1/S`，归一化后合计恰为 1；`S ≤ 1` 时逐位不变。眨眼、眉毛、视线、
头部和相机维度不参与，也不受影响。归一化在 `max` 合并到表情目标之前完成，Python
（`sru/rig/motion.py` 的 `expression_weights`）与查看器（`vrmBridge.js` 的 `apply`）用同一公式、
同一求和顺序；Python 侧用 float64 计算（不经过 `clamp_motion` 的 float32 中转），与 JS double
逐位一致。实测 `mouth_open 0.48` / `mouth_smile 0.98` / `mouth_o 0.87` 两边都得到
`detail_aa 0.20600858369098712`、`detail_happy_mouth 0.4206008583690987`、
`detail_oh 0.37339055793991416`。

原因：`detail_aa` / `detail_happy_mouth` / `detail_oh` 等嘴形各自都会移动舌头和牙齿。
片段 `expression_combo` 同时给 `mouth_open 0.48`、`mouth_smile 0.98`、`mouth_o 0.87`
（合计 2.33）时，叠加后舌头下移 24–40 mm、前移约 36 mm，穿出下巴。原模型在同样权重下
也穿；把合计限制到 1 是用户确认的行为决定（2026-11-16）。这是映射层行为，Motion State v0
的 18 维名称、顺序、范围不变。

### 3.2 头部与视线

使用 VRM 1.0 标准化 humanoid 骨骼（`getNormalizedBoneNode`），而不是原始骨骼局部轴。
标准化骨骼在 rest pose 下旋转为单位四元数，因此可以直接用世界轴组合。

| # | Motion State | 骨骼 | 幅度 | 轴向 |
|---|---|---|---|---|
| 0 | `head_yaw` | `head` 骨 | ±30° | 绕 Y；`+` 为角色向右转，所以取负 |
| 1 | `head_pitch` | `head` 骨 | ±20° | 绕 X；`+` 为抬头，所以取负 |
| 2 | `head_roll` | `head` 骨 | ±20° | 绕 Z；`+` 为角色向右倾，取正 |
| 5 | `eye_gaze_x` | `lookLeft` / `lookRight` 表情 → 虹膜形态键 | lookAt 输入 ±90° | `+` 为角色向右看，查看器写 `yaw = -90×x` |
| 6 | `eye_gaze_y` | `lookUp` / `lookDown` 表情 → 虹膜形态键 | lookAt 输入 ±90° | `+` 为向上看，查看器写 `pitch = -90×y` |

头部只驱动 `head` 骨，和旧 Blender 后端的语义一致；不额外分给 `neck`，避免同一角度被放大。
视线通过 VRM 的 `lookAt`（`type: "expression"`）驱动：`lookLeft/Right/Up/Down` 四个 preset
绑定到 `Head` 的 `EA_look_*` 形态键，只平移两块虹膜网格（约 ±1.2cm / ±0.7cm），眼白和眼睑不动。
查看器把 `vrm.lookAt.autoUpdate` 关掉，直接写 `yaw` / `pitch`，让模型自己的 range map 决定
最终表情权重。

> **2026-11-13 模型修复**：旧版 DeepSeek-chan 的 `lookLeft/Right/Up/Down` 没有
> `morphTargetBinds`，`Head` 又全部绑定到 `head` 骨，所以视线完全不响应。现在的模型已经
> 补上 4 个虹膜形态键并重新绑定；旧模型仍会显示 `WEAK`，请使用修复后的 `.vrm`。

### 3.3 相机

| # | Motion State | 映射 |
|---|---|---|
| 15 | `cam_orbit_x` | 围绕头部目标点的方位角 ±20°；`+` 为相机向角色右侧移动 |
| 16 | `cam_orbit_y` | 仰角 ±15°；`+` 为相机升高 |
| 17 | `cam_distance` | 距离 `1.0 ± 0.15×`；`+` 为拉远 |

相机目标点在模型载入后由包围盒和 `head` 骨世界位置确定，约为「头中心向下 0.1×身高」，
基础距离约 `0.8×身高`。这样默认构图是头肩/上半身，适合检查面部；相机参数改变时仍围绕该目标点。

## 4. 姿态

Motion State v0 没有身体通道，原始 VRM 是 T-pose。查看器默认把 `leftUpperArm` / `rightUpperArm`
绕 Z 轴放下约 62°，作为**仅查看器**的自然垂手姿态；可以点「姿态」切回 T-pose。

这个姿态：

- 不属于 18 维，不写入片段，不影响参数契约；
- 只改标准化上臂/前臂骨，不改网格、材质或表情；
- 换模型时如果肩部形状不匹配，可以切回 T-pose 再检查。

## 5. 片段格式

查看器接受三种 JSON：

```json
[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
```

```json
{ "motion": [0, 0, "... 18 个数"] }
```

```json
{
  "version": "0.1.0",
  "type": "motion-state-v0",
  "fps": 24,
  "num_frames": 120,
  "dims": ["head_yaw", "..."],
  "motion": [[0, 0, "... 18 个数"], "... 120 帧"]
}
```

`tools/export_motion_clip.py` 把现有 `params.npz` 转成第三种：

```bash
python tools/export_motion_clip.py data/pool512/combo_test/combo_000037 \
  --out vrm-viewer/public/samples/combo_000037.motion.json
```

播放时按 `fps` 推进，帧间线性插值；拖动任意滑条会暂停片段并进入手动模式。

## 6. 验收

- 18 维全部在查看器中可写、可读、可导出。
- 18 维响应验证：逐维推到极值，与中性帧比较 256×256 渲染的 RGB 差。
- DeepSeek-chan 上 **18/18** 维有可测响应（2026-11-13 修复视线与领口宝石之后）。
- 详细数字、截图和运行方式见 `docs/reference-viewer.md`。
- 模型许可：CC BY-NC-SA 4.0；模型文件不进入本仓库。
