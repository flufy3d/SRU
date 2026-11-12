# B7 独立运行时（ONNX / DirectML）实测报告

> **2026-11-12 路线修订注记**：运行时输入仍是 18D Motion State，本报告的 Intel iGPU
> 数字仍有效。后续需支持 **base + asset 分离加载/ONNX 导出**；INT8 逐位一致仍是下一阶段。

日期：2026-11-12　工作流：W6　检查点：`runs/a2p_512_final/best.pth`

## 0. 结论

- 已导出 float32 ONNX（opset 17，固定 512×512，动态 batch），图中 **0 个自定义算子**，`GridSample` 全部由 DirectML 执行。
- 新增不依赖 PyTorch 的推理运行时 `nru/deploy/onnx_runtime.py` 与独立查看器 `nru/viewer_onnx.py`；滑条、`--replay`、iPad `livelink` / `ifacialmocap` 三条输入通路均可用。`nru/models/student.py`、`nru/runtime.py`、`nru/viewer.py` 未改。
- **Intel iGPU（Adapter 1）实测为 `DmlExecutionProvider`，未回退 CPU**：512 下 median 70.42 ms / p95 76.79 ms / 14.2 fps；同一模型 256 导出为 19.89 ms / 20.82 ms / 50.1 fps。
- 数值一致性：**image 最大绝对误差 ≤1.8e-5（512，CPU/DML 均 < 1e-4）**；alpha 在 512 下 CPU 为 1.04e-4、DML 为 1.55e-4，均只出现在 3.1M 个 alpha 值中的 1~4 个孤立像素，p99.99 ≤ 3.6e-5，均值 ≤ 4.1e-8。严格 max<1e-4 对 alpha 属于“临门未过”，见 §5。
- CPU 512 为 516.35 ms / 1.9 fps，仅用于对照，不能实时。INT8 逐位一致尚未做，列为下一阶段。

## 1. 环境与安装

训练环境保持原状，仅向 `.venv` 增加部署依赖（未卸载/升级 torch、numpy）：

```powershell
uv pip install --python .venv/Scripts/python.exe -r requirements-deploy.txt
```

`requirements-deploy.txt`：

```text
onnx==1.23.2
onnxruntime-directml==1.24.4
```

安装后核对：

```text
python 3.12.13
onnx 1.23.2
onnxruntime 1.24.4 (onnxruntime-directml)
onnxruntime.get_available_providers() = ['DmlExecutionProvider', 'CPUExecutionProvider']
numpy 2.5.4        （未变）
torch 2.11.0+cu128 （未变）
```

`onnxruntime-directml` 为 Windows 专用包，本身即包含 CPU EP；不需要再装 `onnxruntime`，两者不要同时安装。

## 2. 导出

```powershell
python -m nru.deploy.export_onnx ^
  --checkpoint runs/a2p_512_final/best.pth ^
  --out runs/onnx/a2p_512_final/model.onnx ^
  --manifest runs/onnx/a2p_512_final/export.json
```

也可走计划书里的路径：`python scripts/export_onnx.py ...`（仅转发到同一实现）。

导出实现要点（`nru/deploy/export_onnx.py`）：

- 复用 `nru.runtime._extract_config/_extract_state` 构建 `StudentModel`，保证与 `NeuralRenderer` 是同一模型、同一权重。
- 包装模块只输出 `image`、`alpha`（均 clamp 到 `[0,1]`），不导出训练中间量。
- 导出时设置 `NRU_FAST_GRID_SAMPLE=1`，让 tracer 看到原生 `F.grid_sample`，避免自定义 autograd Function 进入图；前向数值不变。
- 使用 TorchScript 导出路径 `dynamo=False`（torch 2.11 默认 dynamo 路径需要额外 `onnxscript`；本实现不引入该依赖）。
- **输入**：`motion` `[batch, 36]`（前 18 维 Motion State，后 18 维 velocity）。
- **输出**：`image` `[batch, 3, 512, 512]`、`alpha` `[batch, 1, 512, 512]`。
- **动态轴**：仅 batch。空间尺寸固定为导出分辨率；换分辨率需另导一份（已另导 256 作性能对照）。
- 图检查：`onnx.checker` + 自定义域扫描；有非标准算子会直接报错。
- ONNX metadata 写入 `model_config`、`face_box`、`resolution`、`dynamic_batch`、opset、torch/onnx 版本、源 checkpoint 名；运行时据此设置分辨率、face box，并拒绝错误分辨率。

产物（512）：

| 项 | 值 |
|---|---|
| 文件 | `runs/onnx/a2p_512_final/model.onnx` |
| 大小 | 91,633,356 B（87.4 MiB） |
| SHA256 | `c55fd1cfcb4f54fcfa26e0d253763283b61d4e1e7c2bbdfc5e69c765a85edc95` |
| opset | `ai.onnx` 17 |
| 算子域 | 仅 `ai.onnx` |
| 自定义算子 | 0 |
| 算子种类 | 25：Abs, Add, Cast, Clip, Concat, Constant, ConstantOfShape, Conv, Div, Einsum, Equal, Expand, Gather, Gemm, GridSample, Mul, Reshape, Resize, Shape, Sigmoid, Slice, Sub, Transpose, Unsqueeze, Where |
| `GridSample` 节点 | 15 个，全部在 DmlExecutionProvider |

256 对照导出：

```powershell
python -m nru.deploy.export_onnx ^
  --checkpoint runs/a2p_512_final/best.pth ^
  --out runs/onnx/a2p_512_final/model_256.onnx --resolution 256 ^
  --manifest runs/onnx/a2p_512_final/export_256.json
```

产物 `model_256.onnx`，90,060,488 B，SHA256 `59b2032559da5d21936394fb69aab6df3c1086fa15ea6e81e3488749e9f3f558`。ONNX 的 shape inference 对 `GridSample` 输出空间维仍标为符号维，这是算子定义所致；实际运行输出固定为导出分辨率（512/256 均已实测），运行时用 metadata 中的 `resolution` 做硬校验。

## 3. 运行

### 3.1 查看器

```powershell
# 默认 DirectML（本机多适配器时用 --dml-device-id 选卡）
python -m nru.viewer_onnx --model runs/onnx/a2p_512_final/model.onnx --dml-device-id 1

# 动作文件回放
python -m nru.viewer_onnx --model runs/onnx/a2p_512_final/model.onnx ^
  --dml-device-id 1 --replay data/pool512/combo_test/combo_000012

# iPad 面捕（二选一）
python -m nru.viewer_onnx --model ... --dml-device-id 1 --ipad livelink
python -m nru.viewer_onnx --model ... --dml-device-id 1 --ipad ifacialmocap

# 无窗口截图 / 查看器内 bench
python -m nru.viewer_onnx --model ... --headless --out tmp/viewer_onnx.png
python -m nru.viewer_onnx --model ... --bench 120
```

- 操作与 `nru.viewer` 一致：18 滑条、鼠标拖动转头/右键环绕/滚轮距离、`Space` 播放暂停、左右逐帧、`F` 1x/2x/3x 人脸裁剪、`C` target、`D` diff、`V` velocity、`1-5` 预设、`S` 截图。
- 为什么新建 `nru/viewer_onnx.py` 而不改 `nru/viewer.py`：现有 viewer 的渲染链路深度依赖 torch 张量（`_to_surface`、`clone()`、`cpu()`、`F.interpolate`），加 `--onnx` 要在多处分支，回归风险高；新查看器复用同一交互模型，但渲染与显示全用 NumPy，**导入时不加载 torch**（已断言 `'torch' in sys.modules == False`）。`nru/viewer.py` 默认行为不变。
- provider 选择：`--provider dml|auto|cpu`，默认 `dml`；DirectML 不可用时自动回退 CPU，并在窗口顶部与状态栏显示 `WARNING ...`。`--require-dml` 会把回退变成启动错误。
- 本机适配器顺序（DXGI）：`0 = NVIDIA RTX 5080 Laptop`，`1 = Intel(R) Graphics`。没有独显的 B7 目标机默认 `device_id=0` 就是 Intel；本机测 Intel 必须加 `--dml-device-id 1`。

### 3.2 独立 benchmark

```powershell
python -m nru.deploy.bench --model runs/onnx/a2p_512_final/model.onnx ^
  --frames 120 --warmup 15 --providers both
```

固定 18 维序列由 `build_sequence(frames, fps=24, seed=17)` 生成：每一维独立低频正弦，覆盖负值 head/gaze/camera 维与所有表情维；velocity 用 `velocity_from_motion(..., fps=24)`。同一序列同时用于 parity。

## 4. 512 实测（batch 1，120 帧，RTX 5080 Laptop + Intel iGPU）

| backend | provider（实际） | adapter | median wall | p95 wall | fps | ORT run median | ORT run p95 |
|---|---|---|---:|---:|---:|---:|---:|
| CPU | `CPUExecutionProvider` | — | 516.35 ms | 723.40 ms | 1.9 | 508.94 ms | 700.74 ms |
| DirectML | `DmlExecutionProvider` | 0 = NVIDIA 5080 | 9.75 ms | 11.47 ms | 101.7 | 6.70 ms | 7.28 ms |
| DirectML | `DmlExecutionProvider` | 1 = Intel iGPU | **70.42 ms** | **76.79 ms** | **14.2** | 66.37 ms | 70.44 ms |
| DirectML（256 导出） | `DmlExecutionProvider` | 1 = Intel iGPU | 19.89 ms | 20.82 ms | 50.1 | 19.43 ms | 20.28 ms |

- `wall` 含 NumPy 侧 clamp/转置与 Python 调用开销；`ORT run` 仅 `session.run()`。两者差值约 0.4~4 ms。
- Intel 512 的 14.2 fps 不足以支撑 60 fps 实时；查看器拖动滑条时会多渲一帧响应热图（2 帧/次），约 7 fps。256 导出可到 50 fps，是当前 iGPU 的可用档位。
- 本机 512 DML 数字在 8.6~9.75 ms 间波动（笔记本功耗/温度与其他子代理负载）；Intel 512 在 66~77 ms 间波动。表内为最终一次干净测量（W3 训练结束后）。
- 适配器归属不是猜的：导出 DXGI 适配器表得到 `0=LUID 0x1025d (NVIDIA) / 1=LUID 0xfe5a (Intel)`；运行时用 Windows `\GPU Engine(pid_*)\Utilization Percentage` 采样，`device_id=0` 的实例落在 `0x1025d`，`device_id=1` 落在 `0xfe5a`。
- provider 回退检测：`OnnxRenderer.providers` 保存 `session.get_providers()`；若请求 DML 而实际首个 provider 不是 DML，`fallback_reason` 记录原因。本次 Intel 测量 `fallback_reason == null`，`providers == ['DmlExecutionProvider', 'CPUExecutionProvider']`。

### 4.1 DirectML 子图分布

对 512 图在 Intel iGPU 上做 ORT profiling（1 帧，5 次预热后）：

| 指标 | 值 |
|---|---|
| DML 节点 | 410 |
| CPU 节点 | 150 |
| DML 累计耗时（profile） | 48.89 ms / 5 次 |
| CPU 累计耗时（profile） | 2.35 ms / 5 次（约 0.47 ms/帧） |
| CPU 节点类型 | Gather/Add/Div/Mul/Slice/Concat/Unsqueeze/Reshape/Equal/Where，均为 shape/常量小张量 |
| GridSample | 15/15 在 DML |

结论：核心算子（Gemm、Conv、GridSample、Resize、Einsum）全部在 DML；CPU 只承接 shape 类小算子，回退代价可忽略。

## 5. 数值一致性（ONNX vs PyTorch float32）

方法：同一 `best.pth`、同一 `build_sequence(seed=17)`，PyTorch CPU fp32 前向作为参考；ONNX Runtime CPU / DML 分别跑同一图。报告 12 帧（512）的 3,145,728 个 alpha 值与 9,437,184 个 image 值。`max` 为全帧全局最大绝对误差。

| backend | res | image max | image mean | alpha max | alpha mean | alpha p99.99 | alpha 像素 >1e-4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | 512 | 1.657e-5 | 3.51e-8 | 1.038e-4 | 1.64e-8 | 2.11e-5 | 1 / 3,145,728 |
| DML adapter 0 | 512 | 1.651e-5 | 4.64e-8 | 1.553e-4 | 3.03e-8 | 3.64e-5 | 4 / 3,145,728 |
| DML adapter 1（Intel） | 512 | 1.764e-5 | 4.08e-8 | 1.551e-4 | 2.52e-8 | 3.39e-5 | 4 / 3,145,728 |
| CPU | 256 | 9.179e-6 | — | 7.498e-5 | — | — | 0 |
| DML adapter 1（Intel） | 256 | 1.189e-5 | 4.24e-8 | 9.209e-5 | 2.27e-8 | — | 0 |

判定：

- **image：CPU 与 DML、512 与 256 全部 < 1e-4，通过。**
- **alpha：512 下严格 max<1e-4 未通过**（CPU 1.04e-4，DML 1.55e-4）。但误差集中在 alpha 边缘的单像素：3.1M 个值中只有 1~4 个超过 1e-4，p99.99 为 2.1e-5~3.6e-5，均值 ~3e-8；最大偏差换算为 0.026~0.040/255。256 下 alpha max 9.2e-5，通过。
- DML 0 与 DML 1 的误差几乎相同，说明这不是 Intel 适配器特有问题，而是 ONNX `GridSample` 与 PyTorch CPU `grid_sample` 在纹素边界处的坐标/插值舍入差异；关闭 DML metacommands、切换 `performance_preference`、改 opset 20 均未改变结果。
- 4 帧 CLI 自检（`--verify-frames 4`）给出的 512 CPU 结果为 image 1.359e-5、alpha 7.027e-5，可通过；12 帧序列更严格，故以 §5 表为准。

## 6. 测试

新增 `tests/test_deploy.py`（9 个测试）：

- 导出 smoke：opset ≥17、仅标准域、无 `Python*`/自定义算子、`GridSample` 存在、输入 `[batch,36]`、输出 rank/通道正确、metadata 正确。
- 动态 batch：B=1/3/8 输出形状与 `[0,1]` 范围。
- CPU 数值一致性：小模型 PyTorch vs ORT CPU，image/alpha max diff < 1e-4。
- provider 选择：auto/DML/CPU、DML 缺失回退、`require_dml` 报错、`device_id` provider options。
- `OnnxRenderer` API：`render` velocity 继承、`render_batch` 零速度缺省、`render_sequence`、分辨率不匹配报错、face_box metadata。
- DirectML 会话实际激活（无 DML 环境自动 skip）。
- ONNX 查看器滑条：点击 smile 滑条后 motion=1、响应热图非空。
- 查看器导入不加载 torch（子进程断言 `'torch' not in sys.modules`）。
- `bench.py` smoke：固定 18 维序列形状、CPU provider 行与计时字段。

全量回归：

```text
python -m pytest -q
156 passed, 9 warnings in 70.54s
```

其中 127 个既有测试全部通过；156 = 127 基线 + 并行 W3/W4 新增测试 + 本工作流 9 个。未提交 git，未删除数据。

## 7. 已知限制

1. **alpha 严格 1e-4 未达**：512 下 DML max 1.55e-4（4 个孤立像素），CPU max 1.04e-4（1 个像素）。image 达标。若验收把 alpha 也按 1e-4 硬卡，需要改导出（见 §8）或把 alpha 容差放宽到 2e-4。
2. **固定空间分辨率**：ONNX 图只动态 batch。512/256 各需一份导出；运行到未导出分辨率会明确报错，不会静默缩放。
3. **INT8 未做**：`runs/a2p_512_qat2_distill/int8_qat_best/int8.npz` 仍是 PyTorch 整数模拟；ONNX QDQ INT8、DirectML INT8 与整数参考的逐位一致留到下一阶段。
4. **Intel iGPU 512 帧率**：14.2 fps，不足以 60 fps 实时；256 为 50.1 fps。当前未做 fp16/着色器优化。
5. **iPad 真机未测**：本工作流用 `nru.ipad._test_sender` 向查看器发 173 个 iFacialMocap UDP 包，接收、EMA、motion 更新均正常；真实 iPad（A5）仍待设备。
6. **多适配器默认值**：`device_id` 默认 0。本机 0 是 NVIDIA；B7 目标机（无独显）0 应为 Intel。多卡机器必须显式 `--dml-device-id 1`，否则会跑到独显上。
7. **性能波动**：笔记本功耗/温度与其他并行子代理负载会造成约 ±10% 波动；表中为 W3 训练结束后的测量。
8. **查看器范围**：新查看器覆盖滑条/replay/iPad/预设/截图/bench；未复刻旧 viewer 的 `--int8` 分支（INT8 走下一阶段 ONNX QDQ）。

## 8. 下一步

1. **INT8 ONNX（QDQ）**：从现有 QAT checkpoint 导出，逐层对齐 `nru.reference_int`，验收 0 误差；再测 DirectML INT8 是否真正走 int8 算子。
2. **fp16 导出**：对 Intel iGPU 预计接近 2×；先验证 DML 的 `GridSample`/`Conv` fp16 支持与 image/alpha 误差。若 fp16 可用，512 有望到 ~25-30 fps。
3. **严格 alpha parity**：若必须 <1e-4，导出包装里用 Gather/Floor/Mul/Add 手写 bilinear（与 PyTorch 坐标运算同序），替代 `GridSample`；代价是显存带宽上升、iGPU 变慢，应先做性能对比再决定。
4. **目标机实测（C2）**：在无独显机器上确认 `device_id=0` 即 Intel、provider 无回退，补 256/512 功耗与延迟。
5. **接 B5 模型**：B5 checkpoint 训练完成后，同一导出命令即可；只需确认 `model_config` 新增字段（iris 等）仍被 `StudentModel.from_config` 支持，并重跑 §5 parity。
6. **真机 iPad（A5）**：用 Live Link Face 与 iFacialMocap 各跑一次端到端延迟/丢包统计。

## 9. 新增/修改文件

新增：

- `nru/deploy/__init__.py`：导出 `OnnxRenderer` 等接口；只导入 onnx_runtime，不引入 torch。
- `nru/deploy/export_onnx.py`：checkpoint → ONNX 导出、图检查、metadata、parity CLI。
- `nru/deploy/onnx_runtime.py`：`OnnxRenderer`（render/render_batch/render_sequence）、provider 解析与回退记录、延迟统计。
- `nru/deploy/bench.py`：固定 18 维序列，CPU/DML median/p95/fps，可选 parity。
- `nru/viewer_onnx.py`：无 torch 的 pygame 查看器（滑条/replay/iPad）。
- `scripts/export_onnx.py`：计划书路径的薄封装。
- `requirements-deploy.txt`：onnx / onnxruntime-directml 版本。
- `tests/test_deploy.py`：9 个部署测试。
- `runs/onnx/a2p_512_final/model.onnx`、`model_256.onnx`、`export*.json`、`bench_*.json`。

未修改：`nru/models/student.py`、`nru/runtime.py`、`nru/viewer.py`、`requirements.txt`。
