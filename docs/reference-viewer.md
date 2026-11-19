# 参考查看器与面捕

定位：`vrm-viewer/` 是 three.js + `@pixiv/three-vrm` 的浏览器查看器，**是参考渲染器和驱动链路的
验收工具，不是产品**。同一份 Motion State、同一个相机下，three-vrm 渲染的溟月就是 SRU 的标准答案
（外观与表情/骨骼映射）；头发摆动轨迹不作为标准（[animation](animation.md) 第 3 节）。
查看器只读取本地模型，模型文件不进仓库。

## 1. 运行与模型放置

```bash
cp ../deepseek-chan-vrm/DeepSeek-chan.vrm vrm-viewer/public/
cd vrm-viewer
npm install
npm run dev        # http://127.0.0.1:5173
# 生产构建
npm run build && npm run preview   # http://127.0.0.1:4173
```

`public/*.vrm` 已在 `.gitignore` 里。查看器有 4 个源文件：`main.js`（渲染、滑条、片段、capture）、
`motion.js`（18 维 schema/范围/分组/片段解析）、`vrmBridge.js`（18 维 → VRM 表情/lookAt/
humanoid 骨骼/相机）、`style.css`。

![查看器与 18 维控制面板](images/reference_viewer.png)

## 2. 18 维滑条与 URL 开关

默认界面是 18 维滑条 + 相机拖拽 + 片段播放。URL 开关是给对照/评审用的，不改渲染默认值：

| 开关 | 作用 |
|---|---|
| `?pose=tpose` | 查看姿态（默认自然垂手） |
| `?ws=8765` | 接本地 WebSocket 的 Motion State（iPad 桥或片段广播） |
| `?clip=/m3/look_around.motion.json` | 回放片段；常与 `?capture` 一起用 |
| `?capture=1&w=800&h=600&cam=ex,ey,ez,tx,ty,tz,fov` | capture 模式：按指定相机出帧并 POST |
| `?save=http://127.0.0.1:8898&name=xxx&frames=0,10,...` | capture 的接收端、文件名、帧号 |
| `?snap=1` | WebSocket 驱动时每 20 帧截一张 |
| `?shadow=1` | 打开查看器阴影（默认关） |
| `?shadowvis=1` | 阴影可见性图（纯白 Lambert、只留 key 光，评审阴影用） |
| `?shadowmapsize=4096` | 查看器阴影图分辨率 |
| `?lightyaw=` / `?lightpitch=` | 转 key 光（度数），用于光向扫描 |
| `?keyonly=1` | 只留 key 光 |
| `?spring=0` | 关摇摆骨骼（静态对照用） |
| `?motion_camera=1` | 相机也跟 18 维的 `cam_*` 走 |
| `?audit` | 打开 18 维响应审计面板 |

## 3. 与金模型的对照方法

1. **同一相机、同一姿态**：查看器用 capture 模式，`cam` 与金模型的 eye/target/fov 完全一致；
   姿态用 `?pose=tpose&spring=0`（静态对照）或同一片段、同一帧号。
2. **接收端**：`tools/capture_server.py` 起一个 HTTP sink，查看器把 PNG / mask / JSON POST 过来。
   金模型侧用 `tools/render_review.py` 出同一机位的帧、线框和统计。
3. **指标**：IoU 用两边 mask；颜色 MAE / CIE76 ΔE 只算两边都覆盖的像素；深度对原三角网格光栅，
   不用查看器深度（capture 不导出）。定义见 [acceptance](acceptance.md) 第 2 节。
4. **静态七机位**：full / upper / face / back / side / hair / hand；G4 的三联图就是这套。

```bash
# 终端 1：接收端
.venv/Scripts/python.exe -X utf8 -m tools.capture_server --port 8899
# 浏览器（逐个机位打开，name/cam 换掉）
# http://127.0.0.1:5173/?capture=1&w=800&h=600&pose=tpose&spring=0&shadow=1\
#   &save=http://127.0.0.1:8899&name=review_face&frames=0&cam=0,1.5,0.55,0,1.5,0,25
# 金模型侧
.venv/Scripts/python.exe -X utf8 -m tools.render_review --viewer-dir tmp/g4/viewer --size 800 600
```

![G4 上半身三联图（左查看器 / 中 SRU / 右线框）](images/final_upper.png)

## 4. iPad 面捕链路

两条链路都从 App 原生格式进 `sru/rig/ipad.py`，再经本地 WebSocket 推给查看器：

```text
iPad App ──UDP 49983 (iFacialMocap) 或 11111 (Live Link Face)──→ sru.rig.ipad
        ──WebSocket 8765──→ 查看器（?ws=8765）──→ three-vrm 渲染
```

- iFacialMocap：文本包，参数 0–100，角度为度；官方通信规范
  <https://www.ifacialmocap.com/for-developer/>（2026-11-18 查阅）。
- Live Link Face：二进制 v6，大端，61 个 float = 52 ARKit + HeadYaw/Pitch/Roll + 6 个眼角度。
- 52 ARKit → 18 维的映射与 [`spec/motion-state-v0.md`](spec/motion-state-v0.md) 第 3 节同一张表。
- 模拟发送端 `tools/fake_ipad.py` 覆盖协议、丢包、乱序、重连；真机未测。

```bash
# 桥（iPad 源）
.venv/Scripts/python.exe -X utf8 -m sru.rig.ipad --source udp --protocol ifacialmocap \
    --udp-port 49983 --ws-port 8765 --fps 24
# 模拟发送端
.venv/Scripts/python.exe -X utf8 -m tools.fake_ipad --protocol ifacialmocap --seconds 8
# 浏览器
# http://127.0.0.1:5173/?ws=8765
```

实测（2026-11-18）：480 包，UDP 0 丢包/0 乱序；桥 24 fps；查看器端到端中位 146.4 ms、
p95 188.5 ms；断线 2 s 重连。`tools/export_motion_clip.py` 可把 `params.npz` 或片段目录
转成查看器的 JSON。

![iPad 实时驱动：眨眼](images/ipad_live_blink.png)

![iPad 驱动与金模型的联系表](images/ipad_gold_sheet.png)

## 5. 已知差异

- **头发摆动轨迹**：查看器用 three-vrm 的每帧 `delta` 与随帧变化的骨长；金模型固定 1/60 s 子步、
  恒定骨长、碰撞迭代到收敛。单次推出口径下预热差 0.0004 mm，运动中 10–14 mm；
  迭代到收敛后最大可达 119 mm，但不穿模。按计划书已定事项 18，轨迹不作为验收标准。
- **光照与阴影**：查看器的 key 光、半球光、色调映射已对齐；阴影默认关，打开时 `?shadow=1` 会抬高
  目标点，光向差约 10.2°，对照时要显式对齐（M4.2 补做的三项修正之一）。
- **描边/rim/matcap/自发光**：溟月 10 个材质的这些参数全为 0/关，所以参考图上没有描边像素；
  金模型实现了描边段，默认关。
- **眼睛**：查看器把 yaw/pitch 交给 three-vrm 的 expression applier；金模型走同一张映射表，
  逐帧表情权重最大差 2.85e-8。注视是形态键平移虹膜，不是眼骨旋转。
- **查看器自身修复**：领口宝石改绑 `chest`、虹膜加 4 个形态键、胸部碰撞体半径加大
  （chest 0.12→0.15、sphere 0.08→0.13），修好后头发不再穿胸。这些是模型侧修复，
  已提交到 `flufy3d/deepseek-chan-vrm`。

![运动中的头发与胸口（对照用）](images/clip_hair_chest_0027.png)

![右肘弯曲：查看器与金模型对照](images/clip_elbow_closeup.png)

## 6. 维护范围

- **不改查看器的渲染去迁就 SRU**。对照数字不好看时先查金模型；查看器只加输入/观测通道
  （`?ws`、`?capture`、`?shadowvis`、`?lightyaw` 等），默认关。
- 不追求查看器的性能：92k 多边形、66 个网格、40 条 spring 链；软件 WebGL 会话约 10 fps，
  不是 GPU 基准。
- 查看器不做训练、蒸馏、INT8、FPGA、身体/手指/下半身编辑；这些不属于它的职责。

## 7. 试过但没采用的路线

- **用查看器深度当深度参考**：capture 不导出深度，深度一律对原三角网格光栅。
- **让查看器输出当「像素级标准答案」**：只在外观/表情/骨骼映射上作参考；摇摆骨骼轨迹按金模型。
- **为了对齐数字改查看器的光照/阴影默认值**：禁止；只加默认关闭的观测开关。
- **把查看器当运行时产品**：不，运行时是 SRU 板卡；查看器只做参考与面捕链路验证。

历史细节（18 维逐维验证表、查看器性能、iPad 协议）见标签 `pre-refactor-2026-11-19` 里的
`vrm_viewer.md`、`m3_3_clip_playback.md`、`m3_5_body_motion.md`、`m4_1_shading.md`。
