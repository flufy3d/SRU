# SRU VRM Motion Viewer

把冻结的 **Motion State v0（18 维）** 直接接到 VRM 1.0 角色上的浏览器查看器。
它是 SRU 的参考渲染器：同一组参数下 three-vrm 画出的溟月是标准答案，软件金模型和板卡输出都与它比较。

![viewer](../docs/images/vrm_viewer.png)

## 运行

```bash
cd vrm-viewer
npm install
npm run dev
# 打开 http://127.0.0.1:5173
```

模型默认从 `vrm-viewer/public/DeepSeek-chan.vrm` 读取。第一次运行前复制一次：

```bash
# 在本仓库根目录（Git Bash / WSL）
mkdir -p vrm-viewer/public
cp ../deepseek-chan-vrm/DeepSeek-chan.vrm vrm-viewer/public/
```

```powershell
# Windows PowerShell
New-Item -ItemType Directory -Force vrm-viewer\public | Out-Null
Copy-Item ..\deepseek-chan-vrm\DeepSeek-chan.vrm vrm-viewer\public\
```

也可以不复制：打开页面后把 `.vrm` 拖进去，或点右上角「载入 VRM」。
`public/*.vrm` 已被 git 忽略，模型不会进入本仓库（33 MB，且是 CC BY-NC-SA 4.0）。

生产构建：

```bash
npm run build
npm run preview
# http://127.0.0.1:4173
```

## 操作

| 操作 | 效果 |
|---|---|
| 左侧 18 个滑条 | 直接写入 Motion State v0，范围与 `docs/spec/motion-state-v0.md` 一致 |
| 左键拖拽画面 | 转头（`head_yaw` / `head_pitch`） |
| 右键拖拽画面 | 镜头环绕（`cam_orbit_x` / `cam_orbit_y`，同时回写滑条） |
| 滚轮 | 镜头远近（`cam_distance`） |
| 空格 | 播放 / 暂停参数片段 |
| `R` | 全部归零 |
| `1`–`7` | 预设：中性、微笑、眨眼、看右、惊讶、皱眉、镜头右 |
| `S` | 保存当前画面 PNG |
| 「验证 18 维」 | 逐维推到极值，与中性帧做像素差，确认每一维都有响应（本资产 18/18） |
| 「姿态」 | 自然垂手 / T-pose；只影响查看器，不写入 18 维 |

## 参数片段

现有 `params.npz` 先用 Python 转成浏览器可读的 JSON：

```bash
python tools/export_motion_clip.py data/pool512/combo_test/combo_000037 \
  --out vrm-viewer/public/samples/combo_000037.motion.json
```

然后点「载入片段」，或直接把 JSON 拖进画面。片段按 `fps` 播放，帧间线性插值；
拖动滑条会自动暂停，进入手动模式。

片段里如果带 Motion State v1 的可选 `body`（逐帧 6×6，度），回放会走与 WebSocket 通道相同的
`VrmMotionBridge.apply(motion, body)` 路径逐帧驱动 spine / neck / 双臂；没有 `body` 的 v0 片段
行为与之前完全相同。一致性检查：`（历史脚本 scripts/m3_5_clip_body.mjs，已删，见标签 pre-refactor-2026-11-19）`（片段帧与同帧 WebSocket 消息的
骨骼四元数逐位相等）。

仓库里带了两个示例（来自 A 阶段组合测试集）：

- `public/samples/combo_000037.motion.json`：9 维同时激活，含头部/相机/表情；
- `public/samples/combo_000034.motion.json`：9 维同时激活，含 `eye_gaze_x`，可直接看修复后的视线。

## 映射

18 维到 VRM 的完整映射、轴向约定和已知近似见
[`docs/spec/vrm-motion-bridge-v0.md`](../docs/spec/vrm-motion-bridge-v0.md)。
一句话：

- 头 / 视线 → VRM 标准化 humanoid `head`、`leftEye`、`rightEye` 骨骼；
- 眨眼、眉毛、嘴型 → VRM 表情（优先用 `detail_*` 自定义表情，避免 preset 把眼睛和嘴绑在一起）；
- 相机三维 → 围绕头部目标点的方位角 / 仰角 / 距离。

2026-11-13 的 DeepSeek-chan 模型修复了视线：`lookLeft/Right/Up/Down` 现在绑定到
`Head` 的虹膜形态键，`eye_gaze_x/y` 通过 VRM lookAt 驱动虹膜移动。旧的模型文件在这两维上会
显示 WEAK；请使用修复后的 `DeepSeek-chan.vrm`。

> 模型修复同时处理了领口宝石和头发穿胸：宝石顶部 8 个顶点从 `head` 改绑 `chest`；
> 胸部 collider 半径加大（chest 0.15 / 两侧 sphere 0.13），转头时长发不再插进胸前布料。

## 模型许可

`DeepSeek-chan.vrm` 来自 [flufy3d/deepseek-chan-vrm](https://github.com/flufy3d/deepseek-chan-vrm)，
**CC BY-NC-SA 4.0**，非商用，必须署名，改作/再分发需同协议。

- 原作角色「溟月」：上善无形（CC BY-NC-SA 4.0）
- 女仆版设计：ZipZipPipe（CC BY-NC-SA 4.0）
- 3D 模型：ニケ

模型文件不随本仓库分发。
