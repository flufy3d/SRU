# A3 硬件约束版设计（INT8 + 纯整数参考）

版本：`0.1.0`（草案，A2 完成后冻结）

## 1. 目标

- 量化版相对浮点版 PSNR 下降 ≤ 1dB。
- 纯整数参考模型与量化模型输出**逐位一致**（0 误差）。
- 产出逐层算力清单：每层 MACs、权重/激活位宽、片上存储、是否查表。

## 2. 量化约定

| 项 | 约定 |
|---|---|
| 权重 | 对称 INT8，per-output-channel scale |
| 激活 | 对称 INT8，per-tensor scale（校准集统计，EMA 或 percentile） |
| 偏置 | INT32，`bias_q = round(bias / (s_x * s_w))` |
| 累加 | INT32 |
| 重新量化 | `y_q = clamp(round(acc * M / 2^S) + zp, -127, 127)`，`M` 为 INT32 乘子，`S` 为移位 |
| 舍入 | 远离零四舍五入（round-half-away-from-zero），与 numpy `np.round` 不同，参考模型和训练模拟必须用同一函数 |
| 溢出 | 参考模型用 INT64 中间量检查，确认不超 INT32 后固定为 INT32 |

`M / 2^S` 用定点乘子实现：`M = round(scale * 2^S)`，`S` 取使 `M < 2^31` 的最大整数。

## 3. 逐层整数化

### 3.1 FrameNet

- Linear：INT8×INT8→INT32，requantize 到 INT8。
- SiLU：8bit 输入 LUT，256 项，输出 INT8；LUT 由浮点 SiLU 在每层输入 scale 上采样后量化得到。
- 输出头：
  - `z`：INT8。
  - `char_warp` / `scene_warp`：INT8，解释为归一化偏移；部署时转成定点坐标偏移（例如 Q12）。

### 3.2 warp 上采样

- 16×16 → H×W 双线性：权重来自定点坐标，使用 INT16 权重、INT32 累加。
- 为避免每像素重复计算，可预计算 4 个邻点索引和权重（每帧一次，O(HW)）。
- 偏移加到基准 grid 上，得到定点采样坐标 `(qx, qy)`，Q12。

### 3.3 特征表采样

- 特征表 INT8，per-tensor scale。
- 双线性：4 邻点 × INT16 权重 → INT32 累加 → 右移 → INT8。
- 边界用 clamp（对应 `padding_mode="border"`）。

### 3.4 FiLM

- `gamma, beta` 由 `z` 经 Linear 得到，INT8。
- `feat = feat * (1 + gamma) + beta`：把 `1+gamma` 量化到 INT8（Q7），INT8×INT8→INT32，requantize；beta 用同 scale 加到 INT32 后一起 requantize。

### 3.5 Pixel MLP

- 全部 1×1 Conv，INT8×INT8→INT32；每层 requantize 到 INT8。
- SiLU 用 256 项 LUT。
- 最后一层输出 4/3 通道 INT8，sigmoid 用 256 项 LUT（输入 scale 映射到 [0,1]）。

### 3.6 合成

- alpha INT8（0..255 映射），char/scene RGB INT8。
- `out = round((alpha * char + (255-alpha) * scene) / 255)`，INT32 中间量，输出 INT8。

## 4. 参考模型与量化模型的一致性

- `nru/quantize.py`：
  - 读取浮点 `best.pth`；
  - 跑校准集，统计每层激活 scale；
  - 产出 `int8.npz`（所有权重、bias、scale、LUT、移位）；
  - 产出 `int8.json`（逐层清单）。
- `nru/reference_int.py`：纯 numpy INT8/INT32 实现，逐层与 `int8.npz` 对齐。
- `nru/quantized_torch.py`：PyTorch INT8 仿真（用 int32 tensor / float 存整数），用于批量评估和逐位对比。
- 测试 `tests/test_int_reference.py`：随机输入 32 帧，比较参考模型与量化模型每个中间层、最终输出，要求 `max_abs_diff == 0`。

## 5. QAT

- 先用 PTQ（校准 + 量化）测 PSNR；若下降 > 1dB，再做 QAT：
  - 在浮点模型插入 fake-quant（round + clamp），用相同舍入函数；
  - 训练 2~5 epoch，学习率 1e-4；
  - 导出时冻结 scale。
- QAT 只训练权重，不训练 scale（除非 PTQ 不达标）。

## 6. 逐层算力清单

`int8.json` 每层字段：

```json
{
  "name": "renderer.char_decoder.0",
  "type": "conv1x1",
  "in_ch": 16, "out_ch": 32,
  "macs_per_pixel": 512,
  "weight_bits": 8,
  "act_bits": 8,
  "weight_bytes": 512,
  "act_bytes_per_pixel": 32,
  "note": "SiLU LUT"
}
```

汇总：

- 每像素 MACs（角色层 + 场景层 + 合成）；
- 每帧 MACs（256/512、60fps）；
- 权重总量、特征表大小、LUT 大小；
- 预计 DSP/ALM 占用（C1 用）。

## 7. 验收命令

```bash
python -m nru.quantize --checkpoint runs/.../best.pth --out runs/.../int8
python -m nru.evaluate_int --int8 runs/.../int8 --split combo_test
pytest tests/test_int_reference.py -q
```
