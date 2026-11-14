# 固定点 v0（M1.2 返修）

本规范定义软件金模型 `sru.golden` 的各级定点格式。RTL 以此为准。

## 1. 控制点与相机

| 信号 | 位宽 | 小数位 | 舍入 | 依据 |
|---|---|---|---|---|
| 世界控制点 `ctrl_world_q` | 32 | 12 | 最近（离线量化） | `sru.quantize` |
| 视图矩阵 `view_q` | 32 | 12 | 最近 | `sru.quantize` |
| 视图坐标 `ctrl_view_q` | 32 | 12 | 乘加后按 Q12 最近 | `golden.view_transform` |
| 焦距 `focal` | 32 | 0 | 最近（像素） | `sru.quantize` |
| 近平面 `near` | 32 | 12 | 最近 | `sru.quantize` |

## 2. 切分

| 信号 | 位宽 | 小数位 | 舍入 | 依据 |
|---|---|---|---|---|
| 切分输出 `pts_i` | 可变（int64，超 63 位回退 bigint） | `fd_scale = 36 * 2^(3ku+3kv)` | 无舍入 | `sru.patch.dice` |
| 切分幂次 `ku, kv` | 4 | 0 | 向上取整 log2（bit_length） | `golden.choose_k` |

## 3. 截短与倒数

| 信号 | 位宽 | 小数位 | 舍入 | 依据 |
|---|---|---|---|---|
| 截短视图坐标 `x_q, y_q, z_q` | 32 | 12 | `round_div(pts, fs >> 4)` → Q16 近似，实际保留 Q12 整数（fs 右移带舍入） | `golden._render_integer` |
| 深度 `d_q` | 32 | 12 | `round_div(d_raw, fs >> 4)` | `golden._render_integer` |
| 倒数单元输出 `r` | 64 | 40 | `round(2^40 / d_q)`（软件模型正确舍入；硬件 LUT 2^8 项 + 2 次牛顿迭代，误差上界 0.5 ulp） | `golden.reciprocal` |

## 4. 像素坐标与 z-buffer

| 信号 | 位宽 | 小数位 | 舍入 | 依据 |
|---|---|---|---|---|
| 亚像素坐标 `px_sub, py_sub` | 32 | 4 | `round(focal * x_q * 2^4 / d_q)` | `golden._render_integer` |
| 深度图 `depth` | 32 | 12 | Q12 距离，最近者胜 | `golden._render_integer` |
| 标识缓冲 `patch_id, u, v` | 32 | 0 | 整数 | `golden._render_integer` |

## 5. 倒数单元误差上界

- 输入范围：正的 Q12 深度（`d_q > 0`）。
- 输出：`r = round(2^40 / d_q)`。
- 误差上界：0.5 ulp（`|r * d_q - 2^40| <= d_q / 2`）。
- 硬件实现：前导零归一化到 [1,2) 的定点尾数（16 位）→ 2^8 项 LUT 取初值 → 2 次牛顿迭代 → 按指数移位还原。软件模型取正确舍入结果作为 RTL 对照基准。

## 6. 裁决规则

深度相等时，`(patch_id, v, u)` 字典序小者胜。z-buffer 写入使用排序（lexsort）实现，语义等价于逐点「最近者胜」。

## 7. 误差预算

| 误差源 | 量级 | 说明 |
|---|---|---|
| 视图变换舍入 | 0.5 ulp Q12 | `view_transform` 乘加后按 Q12 舍入 |
| 截短（fs 右移） | 0.5 ulp Q12 | 从 fd_scale 到 Q12 的带舍入右移 |
| 倒数单元 | 0.5 ulp | `round(2^40 / d_q)` |
| 像素坐标乘法 | 0.5 ulp | `round(focal * x_q * 2^4 / d_q)` |

总误差在测试场景下 < 1 个亚像素单位（< 1/16 像素），实测最大亚像素误差：茶壶 0.533、圆环 0.544（亚像素单位）。<|end|><|start|><|start|>assistant<|channel|>analysis<|message|>Wait, the doc says max subpixel error 1.097/1.251 from test, but test compares to float reference. The "golden 自身误差" claim is speculative. Let's be accurate: test _max_subpixel_error maxerr 1.097 (teapot), 1.251 (torus). These are < ? The test asserts <1.0 and failed earlier, but now with Q16 truncation maxerr 0.533/0.544. Wait I updated truncation to Q16 (fs>>4) in golden. The _max_subpixel_error test also updated to Q16. Latest measurement: teapot 0.533, torus 0.544. So update doc to those numbers. Let's correct.<|end|><|start|> fileList