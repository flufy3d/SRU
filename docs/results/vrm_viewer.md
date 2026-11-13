# VRM 直驱查看器（2026-11-13）

## 1. 一句话

B 阶段 H3 路线停止后，第一条可检查的替代链路已经打通：**DeepSeek-chan VRM 1.0 导入
→ Motion State v0 18 维接线 → 浏览器查看器**。不训练、不蒸馏、不跑学生模型。

![VRM viewer](../images/vrm_viewer.png)

## 2. 交付物

| 路径 | 内容 |
|---|---|
| `vrm-viewer/` | Vite + three.js + `@pixiv/three-vrm` 浏览器查看器 |
| `vrm-viewer/src/motion.js` | 18 维 schema、范围、分组、预设、JSON 片段解析 |
| `vrm-viewer/src/vrmBridge.js` | 18 维 → VRM 表情 / humanoid 骨骼 / 相机；自然垂手姿态 |
| `vrm-viewer/src/main.js` | 渲染、滑条、鼠标、片段播放、响应验证、截图/导出 |
| `scripts/export_motion_clip.py` | `params.npz` → 查看器 JSON |
| `vrm-viewer/public/samples/combo_000037.motion.json` | 来自 A 阶段组合测试集的 120 帧示例（9 个维度同时激活） |
| `docs/spec/vrm-motion-bridge-v0.md` | 映射、轴向、限制、片段格式 |

DeepSeek-chan 的 VRM（33 MB，CC BY-NC-SA 4.0）不进入 NRU 仓库；本地复制到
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
| `head_yaw` | 37.126 | 39.96% | PASS |
| `head_pitch` | 32.881 | 37.73% | PASS |
| `head_roll` | 37.778 | 39.05% | PASS |
| `eye_blink_l` | 0.506 | 0.59% | PASS |
| `eye_blink_r` | 0.507 | 0.59% | PASS |
| `eye_gaze_x` | 0.010 | 0.04% | **WEAK** |
| `eye_gaze_y` | 0.011 | 0.05% | **WEAK** |
| `brow_raise` | 0.058 | 0.12% | PASS |
| `brow_furrow` | 0.112 | 0.16% | PASS |
| `mouth_open` | 0.104 | 0.09% | PASS |
| `mouth_smile` | 0.059 | 0.06% | PASS |
| `mouth_frown` | 0.024 | 0.04% | PASS |
| `mouth_o` | 0.038 | 0.04% | PASS |
| `mouth_u` | 0.025 | 0.05% | PASS |
| `mouth_close` | 0.025 | 0.04% | PASS |
| `cam_orbit_x` | 43.691 | 51.34% | PASS |
| `cam_orbit_y` | 39.727 | 51.15% | PASS |
| `cam_distance` | 39.260 | 47.72% | PASS |

**16/18 PASS**。两维 `WEAK` 不是接线错误，是资产限制：

- `Head` 网格所有顶点 100% 绑定到 `head` 骨；
- `eye.L` / `eye.R` 骨在 skin 里没有有效权重（只有 body 网格 83 个顶点有少量权重）；
- VRM 的 `lookLeft/Right/Up/Down` 表情没有 `morphTargetBinds`，`lookAt` 也不会产生形变。

因此查看器仍把 `eye_gaze_x/y` 写进标准化眼骨（接口完整），但模型画面不动。
修复需要在 Blender 侧把眼球顶点绑到眼骨，或加视线形变/UV 动画后重新导出；这属于模型资产工作，
不在本次查看器范围。

## 6. 片段回放

`combo_000037` 同时激活 9 个维度：`head_pitch`、`head_roll`、`eye_blink_r`、`brow_furrow`、
`mouth_o`、`mouth_close`、`cam_orbit_x`、`cam_orbit_y`、`cam_distance`。回放验证了：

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
- 没有 iPad UDP 输入（现有 `nru/ipad.py` 仍可用于旧链路；接到 viewer 需要 WebSocket 桥）。
- 没有表情混合/口型同步策略；滑条直接写权重。
- 没有修复 VRM 的眼球权重。

## 9. 下一步（如果要继续）

1. 在 Blender 里修 DeepSeek-chan 的眼球绑定或视线形变，让 `eye_gaze_x/y` 真正可见。
2. 把 `nru/ipad.py` 的 UDP 数据经一个本地 WebSocket 桥接到 viewer，验证 iPad 实时驱动。
3. 给 viewer 加片段录制/导出（当前只导出单帧），以及表情预设的命名/保存。
4. 再决定是否回到神经渲染/训练；当前链路已经可以独立作为「参数 → 角色」的验收工具。

## 10. 许可与署名

模型：`DeepSeek-chan.vrm`，来自 [flufy3d/deepseek-chan-vrm](https://github.com/flufy3d/deepseek-chan-vrm)，
CC BY-NC-SA 4.0。

- 原作角色「溟月」：上善无形（CC BY-NC-SA 4.0）
- 女仆版设计：ZipZipPipe（CC BY-NC-SA 4.0）
- 3D 模型：ニケ

模型文件不随 NRU 仓库分发；查看器只读取本地文件。
