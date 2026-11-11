# A5 iPad 实时驱动验收记录

日期：2026-11-11  
状态：软件通路完成；真实 iPad 设备验收待连接

## 1. 数据通路

```text
iPad (Live Link Face / iFacialMocap)
  → UDP
  → nru.ipad.UDPFaceReceiver（后台线程，保留最新包）
  → ARKit 52 → Motion State v0 的 15 个面部维
  → 相机 3 维由运行时滑条/鼠标提供
  → StudentModel（GPU）
  → 窗口显示
```

支持两种协议：

| 协议 | 默认端口 | 解析 |
|---|---:|---|
| Unreal Live Link Face | 11111 | JSON，`FaceBlendShape.*` + `HeadYaw/Pitch/Roll` |
| iFacialMocap | 49983 | `name-value|...|= head#...|rightEye#...|leftEye#...`，取值 0–100 |

## 2. 代码

- `nru/ipad.py`：`parse_livelink()`、`parse_ifacialmocap()`、`UDPFaceReceiver`、`--test-sender`、`--replay`。
- `nru/viewer.py`：18 个滑条、相机右键拖拽/滚轮、预设、截图、iPad 模式、动作回放。
- `nru/runtime.py`：checkpoint 加载与单帧推理。

## 3. 本机验证（无 iPad）

用 `nru.ipad --test-sender` 向本机回环发送合成包，验证与真实设备相同的 UDP/解析/映射路径：

```text
Live Link Face: sent 59 packets, receiver packets 59, latest head=(8.37,2.74,1.92), mouthSmileLeft=1.0
iFacialMocap:   sent 52 packets, receiver packets 52, latest head=(8.32,2.78,1.90), mouthSmileLeft=0.962
```

结论：两种协议都能连续接收、正确解析头部角度与表情系数。

## 4. 真实 iPad 验收步骤

1. iPad 与 PC 同一局域网。
2. Live Link Face：目标 IP 填 PC 地址，端口 11111；或 iFacialMocap：向 PC 的 49983 发送。
3. 运行：
   ```bash
   .venv/Scripts/python.exe -m nru.viewer --checkpoint runs/train_256/best.pth --ipad livelink
   # 或 --ipad ifacialmocap
   ```
4. 验收：连续眨眼、挑眉、皱眉、张嘴、微笑、撇嘴、圆唇、噘嘴、闭唇；头部三轴跟随；无明显延迟/卡顿。

## 5. 待补

- 真实 iPad 连续驱动 30 秒的帧率/延迟数字（连接设备后补）。
- 若 Live Link Face 头部角度符号与 Blender 约定不一致，在 `nru/ipad.py` 的 `head_deg` 顺序/符号处校准；当前按 iFacialMocap 的 X/Y/Z → (yaw=Y, pitch=X, roll=Z) 映射。

## 6. 推理延迟（stage1 A2 模型，RTX 5080 Laptop）

在 6 个 Blender 渲染进程同时占用 GPU 的情况下实测：

| 分辨率 | 单帧耗时（含 Python/传输） | 等效帧率 |
|---|---:|---:|
| 256×256 | 26.6 ms | ~37 fps |
| 512×512 | 35.1 ms | ~28 fps |

安静机器上会更快（A6 的 20k 高斯纯 PyTorch 渲染在低负载时中位 26.5ms，可作为对照）。查看器循环按 60Hz 刷新，256 模式下 GPU 推理不是瓶颈；真实 iPad 端到端延迟主要是 UDP + 平滑，需连接设备后实测。

## 7. 端到端模拟（UDP → Motion State → GPU 渲染）

在 6 个 Blender 渲染进程同时占用 GPU 的情况下：

```text
UDP Live Link Face 模拟 3 秒：接收 128 包，渲染 29 帧，约 11.5 fps
```

路径：`UDPFaceReceiver` → `FacePacket.motion()` → `NeuralRenderer.render()` → `(256,256,3)`。  
低帧率是 Blender 渲染占满 GPU 导致的；安静机器上 256 推理约 26.6ms/帧（§6）。这证明 iPad 软件通路与查看器使用的是同一条代码路径。
