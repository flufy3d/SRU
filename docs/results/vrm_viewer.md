# VRM 查看器（2026-11-13）

> 2026-11-14：项目转为 SRU 后，这个查看器是参考渲染器和驱动链路的验收工具。
> 下文是 11-13 的原始记录，文中「不训练、不蒸馏」等说法对应当时的神经网络路线。

## 1. 一句话

B 阶段 H3 路线停止后，第一条可检查的替代链路已经打通：**DeepSeek-chan VRM 1.0 导入
→ Motion State v0 18 维接线 → 浏览器查看器**。不训练、不蒸馏、不跑学生模型。

![VRM viewer](../images/vrm_viewer.png)

## 2. 交付物

| 路径 | 内容 |
|---|---|
| `vrm-viewer/` | Vite + three.js + `@pixiv/three-vrm` 浏览器查看器 |
| `vrm-viewer/src/motion.js` | 18 维 schema、范围、分组、预设、JSON 片段解析 |
| `vrm-viewer/src/vrmBridge.js` | 18 维 → VRM 表情 / lookAt / humanoid 骨骼 / 相机；自然垂手姿态 |
| `vrm-viewer/src/main.js` | 渲染、滑条、鼠标、片段播放、响应验证、截图/导出 |
| `scripts/export_motion_clip.py` | `params.npz` → 查看器 JSON |
| `vrm-viewer/public/samples/combo_000037.motion.json` | 来自 A 阶段组合测试集的 120 帧示例（9 个维度同时激活） |
| `vrm-viewer/public/samples/combo_000034.motion.json` | 另一个 9 维示例，含 `eye_gaze_x`，可直接看修复后的视线 |
| `docs/spec/vrm-motion-bridge-v0.md` | 映射、轴向、限制、片段格式 |

DeepSeek-chan 的 VRM（33 MB，CC BY-NC-SA 4.0）不进入本仓库；本地复制到
`vrm-viewer/public/DeepSeek-chan.vrm` 即可，`public/*.vrm` 已加入 `.gitignore`。

## 3. 运行

```bash
cd vrm-viewer
npm install
npm run dev
# http://127.0.0.1:5173
```

生产构建：

```bash
npm run build
npm run preview
# http://127.0.0.1:4173
```

## 4. 导入与接线

- 载入 DeepSeek-chan：默认读 `public/DeepSeek-chan.vrm`；也可拖入或点「载入 VRM」。
- 载入片段：`combo_000037.motion.json` 或任意 `params.npz` 导出的 JSON；支持播放/暂停/拖动。
- 18 个滑条与 `docs/spec/motion-state-v0.md` 一一对应，值域一致。
- 左键拖拽转头、右键拖拽镜头、滚轮远近，都会回写对应参数；拖滑条会自动暂停片段。
- 导出参数：当前 18 维 + 命名 JSON。
- 截图：`S` 或浏览器截图；相机参数和表情都在画面里。

载入后的实际对象：

- `DeepSeek-chan`，VRM 1.0，41 个表情（18 preset + 23 custom）
- 标准化 humanoid：`head`、`leftEye`、`rightEye`、`leftUpperArm` 等齐全
- 40 条 spring bone 链，由 `vrm.update(dt)` 正常更新

## 5. 18 维响应验证

查看器内置「验证 18 维」：逐维推到极值，用 256×256 离屏渲染与中性帧比较。
`mean Δ` 是 RGB 平均绝对差（0–255），`changed` 是变化像素比例。判定阈值：
`mean Δ > 0.02` 或 `changed > 0.05%`。

2026-11-13 实测（自然垂手姿态，默认头肩构图）：

| 参数 | mean Δ | changed | 结果 |
|---|---:|---:|---|
| `head_yaw` | 36.955 | 39.79% | PASS |
| `head_pitch` | 32.738 | 37.56% | PASS |
| `head_roll` | 37.607 | 38.85% | PASS |
| `eye_blink_l` | 0.506 | 0.59% | PASS |
| `eye_blink_r` | 0.507 | 0.59% | PASS |
| `eye_gaze_x` | 0.247 | 0.31% | PASS |
| `eye_gaze_y` | 0.197 | 0.24% | PASS |
| `brow_raise` | 0.058 | 0.12% | PASS |
| `brow_furrow` | 0.112 | 0.16% | PASS |
| `mouth_open` | 0.104 | 0.09% | PASS |
| `mouth_smile` | 0.059 | 0.06% | PASS |
| `mouth_frown` | 0.024 | 0.04% | PASS |
| `mouth_o` | 0.038 | 0.04% | PASS |
| `mouth_u` | 0.025 | 0.05% | PASS |
| `mouth_close` | 0.025 | 0.04% | PASS |
| `cam_orbit_x` | 43.573 | 51.42% | PASS |
| `cam_orbit_y` | 39.728 | 51.31% | PASS |
| `cam_distance` | 39.294 | 47.87% | PASS |

**18/18 PASS**。

### 5.1 模型侧修复（2026-11-13）

查看器本身没有改 18 维契约；这次修的是 DeepSeek-chan 资产：

- **领口宝石**：顶部 8 个顶点原先约 98% 绑定到 `head`，抬头/低头时会跟着下巴拉成长条。
  现在刚性绑定到 `chest`，头部动作不再影响宝石形状。
- **视线**：`Head` 上新增 4 个虹膜形态键（`EA_look_left/right/up/down`），只平移两块虹膜网格
  （约 ±1.2cm / ±0.7cm）；VRM 的 `lookLeft/Right/Up/Down` preset 绑定到这些形态键，
  `lookAt.type` 保持 `expression`。`eye_gaze_x/y` 通过 `vrm.lookAt` 驱动，眼白和眼睑不动。
- **头发穿胸**：转头时长发会插进胸前布料。把 `chest` 胶囊 collider 半径从 0.12 提到 **0.15**，
  两侧胸部 sphere collider 从 0.08 提到 **0.13**；动态转头时头发被推到胸前表面之外，
  不再穿进 blouse。
- 修复后的 `.vrm` 与 `.blend` 已提交到
  [flufy3d/deepseek-chan-vrm](https://github.com/flufy3d/deepseek-chan-vrm)。
  旧的 `.vrm` 仍然会在这两维显示 `WEAK`。

## 6. 片段回放

`combo_000037` 同时激活 9 个维度：`head_pitch`、`head_roll`、`eye_blink_r`、`brow_furrow`、
`mouth_o`、`mouth_close`、`cam_orbit_x`、`cam_orbit_y`、`cam_distance`。`combo_000034`
额外覆盖 `eye_gaze_x`，可以直接检查修复后的视线。回放验证了：

- `params.npz` 的 18 维可以直接导出并在浏览器中逐帧驱动 VRM；
- 片段播放与滑条是同一个状态：拖动滑条会暂停，空格继续；
- 相机三维与表情/头部可以同时变化；
- spring bone 随头部/身体运动自然摆动。

## 7. 性能

本次验证在 CloudCLI 的软件 WebGL 会话中做，界面显示约 10 fps；这**不是** GPU 基准，
也不代表普通浏览器。查看器没有做性能优化（92k 多边形、66 个网格、40 条 spring 链）。
本机 RTX 显卡上的实际帧率尚未记录，等用户本地打开后再补。
如果后续要长期使用，优先做：合并骨骼/网格、限制 pixel ratio、按需更新 spring bone。

## 8. 明确没做

- 没有训练、蒸馏、H3、中间教师、学生模型、INT8/FPGA。
- 没有身体动作、手指、下半身；只有自然垂手/ T-pose 两种查看姿态。
- 没有 iPad UDP 输入（现有 `sru/ipad.py` 仍可用于旧链路；接到 viewer 需要 WebSocket 桥）。
- 没有表情混合/口型同步策略；滑条直接写权重。
- 没有做身体动作/手指/下半身；VRM 的 T-pose 和自然垂手是仅查看器姿态。

## 9. 下一步（如果要继续）

1. 把 `sru/ipad.py` 的 UDP 数据经一个本地 WebSocket 桥接到 viewer，验证 iPad 实时驱动。
2. 给 viewer 加片段录制/导出（当前只导出单帧），以及表情预设的命名/保存。
3. 后续工作见 `docs/SRU-总体计划书.md` 的 M3。

## 10. 许可与署名

模型：`DeepSeek-chan.vrm`，来自 [flufy3d/deepseek-chan-vrm](https://github.com/flufy3d/deepseek-chan-vrm)，
CC BY-NC-SA 4.0。

- 原作角色「溟月」：上善无形（CC BY-NC-SA 4.0）
- 女仆版设计：ZipZipPipe（CC BY-NC-SA 4.0）
- 3D 模型：ニケ

模型文件不随本仓库分发；查看器只读取本地文件。
