# 固定点 v0（M1.2）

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
| 切分输出 `pts_i` | 可变（bigint 回退） | `fd_scale = 36 * 2^(3ku+3kv)` | 无舍入 | `sru.patch.dice` |
| 切分幂次 `ku, kv` | 4 | 0 | 向上取整 log2（bit_length） | `golden.choose_k` |

## 3. 倒数与像素坐标

| 信号 | 位宽 | 小数位 | 舍入 | 依据 |
|---|---|---|---|---|
| 倒数单元输出 `r` | 80 | 80 | 最近（round(2^80 / d)） | `golden.reciprocal` |
| 深度 `d_q` | 32 | 12 | 最近 | `golden._render_integer` |
| 亚像素坐标 `px_sub, py_sub` | 32 | 4 | 最近 | `golden._render_integer` |

## 4. z-buffer

| 信号 | 位宽 | 小数位 | 舍入 | 依据 |
|---|---|---|---|---|
| 深度图 `depth` | 32 | 12 | Q12 距离 | 最近者胜；等深度时按 (片号, v, u) 升序 |
| 标识缓冲 `patch_id, u, v` | 32 | 0 | 整数 | 最近者胜 |

## 5. 倒数单元误差上界

输入范围：所有正的 Q12 深度（或原始深度）；输出 `r = round(2^80 / d)`。
误差上界：0.5 ulp（相对误差不超过 0.5 * 2^(-80) * d）。