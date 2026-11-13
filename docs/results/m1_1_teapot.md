# M1.1 犹他茶壶与 Bézier 基

## 一句话结论

`patch.py` 已支持 Bézier 基（与 B 样条共用放大因子 36·2^(3k)），茶壶 32 片数据从公开来源落盘，`--scene teapot` 可渲染 800×600 茶壶图，B 样条/Bézier 两种基在同一曲面上切分结果逐位一致；20 项测试全部通过。

## 运行命令

```bash
.venv/Scripts/python.exe -m sru.render --scene teapot --out tmp/teapot.png
# -> {"out": "tmp\\teapot.png", "patches": 32, "patches_visible": 32,
#    "patches_k_clamped": 32, "samples": 130668, "covered_pixels": 76460,
#    "samples_per_covered_pixel": 1.71, "dicer_bits": 65, "k_max": 6}

.venv/Scripts/python.exe -m pytest
# -> 20 passed
```

图片复制到 `docs/images/m1_1_teapot.png`。

## 实测数字

- 茶壶数据：306 个控制点、32 片、每片 16 个控制点索引（来源 `dasch/graphics` 的 `data/teapot.data`，对应 Newell/Blinn 茶壶，800×600 默认相机）。
- 渲染：32 片全部可见，采样点 130668，覆盖像素 76460，每被覆盖像素 1.71 个采样，切分寄存器位宽 65 位（bigint 回退），单方向最大幂次 6。
- 测试：20 项（原有 16 + 新增 4），全部通过。

![茶壶渲染图](../images/m1_1_teapot.png)

## 没做到的部分 / 遗留

- 所有 32 片都达到 `MAX_K=6` 并被截断（`patches_k_clamped=32`），密度上界仍偏保守；位宽 65 位超出 63 位，走 Python 大整数慢路径。这两点留给 M1.3 收紧密度与位宽。
- 视图变换、透视除法、法线、着色仍为浮点占位（M1.2 任务）。
- 位移贴图、材质、阴影、半透明未实现。
- 茶壶坐标做了居中与 0.5 缩放以适配默认相机；原始数据仍保存在 `sru/data/teapot.data`。