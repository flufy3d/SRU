# M1.2 全定点通路（返修二轮）

## 一句话结论

`sru.golden` 已作为 RTL 对照的唯一入口：视图变换、面片设置、切分、截短、倒数（LUT 2^8 + 2 次牛顿迭代）、像素坐标、深度与 z-buffer 全部整数化；茶壶与圆环均可经 `--golden` 出图，亚像素坐标与有理数参考最大误差 0.500/0.500（亚像素单位，< 1/16 像素），两次运行逐字节一致，32 项测试全部通过。向量化后茶壶 0.15 秒、圆环 2.25 秒。

## 运行命令

```bash
.venv/Scripts/python.exe -m sru.render --scene teapot --golden --out tmp/teapot_golden.png
# -> {"out": "tmp\\teapot_golden.png", "patches": 32, "patches_visible": 32,
#    "samples": 135200, "covered_pixels": 64264,
#    "samples_per_covered_pixel": 2, "samples_per_covered_pixel_x100": 210,
#    "dicer_bits": 65, "k_max": 6, "discarded": 0}

.venv/Scripts/python.exe -m sru.render --scene torus --golden --out tmp/torus_golden.png
# -> {"out": "tmp\\torus_golden.png", "patches": 1152, "patches_visible": 1152,
#    "samples": 4867200, "covered_pixels": 249192,
#    "samples_per_covered_pixel": 19, "samples_per_covered_pixel_x100": 1953,
#    "dicer_bits": 60, "k_max": 6, "discarded": 0}

.venv/Scripts/python.exe -m pytest
# -> 32 passed
```

图复制到 `docs/images/m1_2_teapot.png`、`docs/images/m1_2_torus.png`。

## 实测数字

- 最大亚像素坐标误差：茶壶 0.500 亚像素单位（0.0313 像素）、圆环 0.500 亚像素单位（0.0313 像素），均 < 1 亚像素单位（< 1/16 像素）。
- 倒数单元：LUT 2^8 项（10 位表项，`floor(2^33 / m_mid)`）+ 2 次牛顿迭代（向下取整），相对误差上界 2^-22；实测最大相对误差 1.16e-7（E=0 密集抽样）/ 1.66e-7（随机跨范围）。
- 各级位宽：控制点/视图坐标 Q12；截短 Q16；深度 Q16；倒数尾数 24 位 + 移位数 s=47+E；亚像素 4 位；切分寄存器 60~65 位（int64 / bigint）。
- 运行时间：茶壶 0.15 秒，圆环 2.25 秒（numpy 向量化）。
- 测试：32 项全部通过。

## 没做到的部分 / 遗留

- 密度仍偏保守：圆环每被覆盖像素约 19.5 个采样，超出 M1.3 的 8 个预算；孔洞率与密度上界留给 M1.3。
- `choose_k` 为整数保守近似。
- 法线、G-buffer、着色未实现（M1.4）；当前可视化为深度灰度图。
- 倒数单元右移截断带来 < 2^-23 附加相对误差，综合上界 2^-22。

## 发现的计划书/规范问题

- 计划书 M1.2 验收要求「金模型里没有浮点运算」；本实现将浮点严格限制在 `sru.quantize`（离线量化）与 `sru.raster`（参考实现），`sru.golden` 通过 AST 静态检查。
- 深度格式统一为 Q16（此前规范误标 Q12）：截短 `fs >> 4` 后视图坐标与深度均为 Q16，近平面比较 `d_q > near << 4`。
- `patch.required_bits` 改为按基矩阵与二项式增长严格计算，茶壶 65 位 / 圆环 60 位。