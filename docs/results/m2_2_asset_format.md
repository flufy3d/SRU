# M2.2 资产格式

## 一句话结论

实现了 `.sru` v0.1.0 二进制资产格式（魔数+版本+分块+CRC32）与读写器，
圆环/茶壶写入再读回后 golden G-buffer 逐位相同；控制点定点格式 Q12/int16，
与 `quantize_scene` 同一量化规则，读回整数直接进 golden。

## 运行命令

```bash
python -m sru.asset.pack --scene teapot --out tmp/teapot.sru
python -m sru.asset.pack --scene torus  --out tmp/torus.sru
python -m sru.render --asset tmp/teapot.sru --golden --out tmp/teapot_asset.png
python -m pytest tests/test_asset_format.py -q
```

## 实测数字

- 茶壶：32 片，控制点 316，`.sru` 文件大小 3525 字节。
- 圆环：1152 片，控制点 1152，`.sru` 文件大小 54520 字节。
- 往返：`tests/test_asset_format.py` 9 项全部通过，包含 G-buffer 逐位相同（400×300）。
- 损坏文件：翻转任意字节被 CRC 检出；未知 chunk 被跳过（前向兼容）。

## 位宽结论

- 控制点：16 位/坐标，Q12（分辨率 0.244 mm，范围 ±2.048 m），满足脸部 0.5 mm 目标；与 golden Q12 一致。
- 面片索引：16 位（原语规范预算 13 位不够，控制点可能 > 8192）。
- 贴图纹素：4 字节（规范预算一致），v0 允许贴图块为空。

## 没做到的部分

- 贴图块（M2.5）为空，未烘焙位移/颜色。
- 蒙皮/表情块仅在合成数据上验证往返，未从 VRM 编译。
- 混合基类型（同一资产内 B 样条与 Bézier 混用）的 PatchScene 转换不支持。

## 发现的规范/计划书问题

- 原语规范第 1 节预算「面片索引 13 位」在控制点数 > 8192 时不足；本格式选用 16 位，片上索引预算从 1.04 Mb 增至 1.28 Mb（5000 片），仍在可接受范围。
- 计划书 M2.2 验收「圆环和茶壶能写成 .sru 再读回渲染，结果逐位不变」已达成（G-buffer 逐位相同）。
PY