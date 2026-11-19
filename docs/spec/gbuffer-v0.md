# G-buffer v0（M1.4）

每像素 64 位，用于延迟着色与 z-buffer 载荷。

## 字段布局（64 位）

| 字段 | 位宽 | 位偏移 | 编码 |
|---|---|---|---|
| 深度 `depth` | 16 | 48 | Q12（由 Q16 视图深度右移 4 位），空像素为 0 |
| 法线 `normal` | 18 | 30 | 八面体编码：低 9 位 `tx`，高 9 位 `ty`（有符号），`tz` 解码恢复 |
| 面片编号 `patch_id` | 14 | 16 | 0..16383 |
| 贴图坐标 `u` | 8 | 8 | 0..255（64 纹素 × 4 倍精度，原始面片参数） |
| 贴图坐标 `v` | 8 | 0 | 0..255 |

总位宽 16+18+14+8+8 = 64 位。

## 关键决定

- **深度**：z-buffer 内部使用 32 位 Q16 深度进行比较；G-buffer 存储 16 位 Q12（右移 4 位），
  仅用于存储/回读。超出 16 个单位（Q12 最大 65535/4096 = 16.0）时饱和到 0xFFFF 并计数
  （`stats` 可扩展记录）。比较始终使用完整 Q16 深度，与 G-buffer 截短副本互不混用。
- **法线**：八面体编码 2×9 位，解码后与原法线夹角实测 < 0.5°（茶壶/圆环最大 0.47°）。
- **面片编号**：14 位，支持 ≥ 1 万片；材质由 patch_id 查每片属性表得到，不占 G-buffer 位。
- **贴图坐标**：u、v 为原始面片上的参数 (u,v) 的定点值（Q8，6 位整数 + 2 位小数），
  支持 64×64 纹素；子片拆分路径折算到原始面片参数。
- **空像素**：`depth == 0`。

## 48 万像素预算

800×600 = 480000 像素 × 64 位 = 30.72 Mbit，与计划书 30.7 Mb 预算一致。

## 编码/解码整数算法

### 八面体编码 `oct_encode(nx, ny, nz)`（Q1.14 法线 -> 9 位）

```
SCALE = 255
l1 = |nx|+|ny|+|nz|  (l1==0 -> 1)
ax = (|nx|*SCALE + l1//2) // l1
ay = (|ny|*SCALE + l1//2) // l1
tx = sign(nx)*ax,  ty = sign(ny)*ay
if nz < 0:  # 下半球折叠
    tx = sign(tx)*(SCALE - |ty|)
    ty = sign(ty)*(SCALE - |tx|)
tx = clip(tx, -SCALE, SCALE)
ty = clip(ty, -SCALE, SCALE)
```

### 八面体解码 `oct_decode(tx, ty)`（9 位 -> 有符号整数三分量）

```
SCALE = 255
x = tx; y = ty   (tx,ty 已转为有符号 9 位: >=256 -> -512)
z = SCALE - |x| - |y|
if z < 0:
    sx = sign(x); sy = sign(y)
    ax = |x|; ay = |y|
    x = sx*(SCALE - ay)
    y = sy*(SCALE - ax)
# z 保持 SCALE - |x| - |y|（可能为负）
return (x, y, z)
```

解码后需按模长归一化为单位向量。

### G-buffer 打包

```
gdepth = clip(depth_q16 >> 4, 0, 65535)          # Q12
tx, ty = oct_encode(nx, ny, nz)                   # 9 位
normal_field = (tx & 0x1FF) | ((ty & 0x1FF) << 9) # 18 位
word = (gdepth << 48) | (normal_field << 30) | (patch_id << 16) | (u << 8) | v
```

### G-buffer 解包

```
depth = (word >> 48) & 0xFFFF
normal_field = (word >> 30) & 0x3FFFF
tx = normal_field & 0x1FF;  if tx >= 256: tx -= 512
ty = (normal_field >> 9) & 0x1FF; if ty >= 256: ty -= 512
normal = oct_decode(tx, ty)
patch_id = (word >> 16) & 0x3FFF
u = (word >> 8) & 0xFF
v = word & 0xFF
```

## 法线计算

法线由原始面片控制点与全局参数 (u,v) 的解析偏导得到（幂基求值），
编码前定点法线为 Q1.14 整数；G-buffer 中仅存八面体编码。
退化（叉乘为零）时回退为 `(0, 0, 2^14)`。

## 裁决规则与发射顺序（M1.5）

采样点发射顺序：面片提交顺序 → 子片遍历顺序 → 行 v → 列 u。
z-buffer 规则：深度严格更小者胜；相等时先到者（发射序号更小）胜。
因此 z-buffer 只需严格小于比较，无需存储裁决键；golden 的排序实现按
`(pixel, depth, seq)` 升序，与之等价。PY

## u/v/法线的语义（M1.8）

64 位 G-buffer 里的 u、v、法线在**微面元填充**方式下是**屏幕空间插值的结果**，不是某个采样点的值：
它们由微四边形四个角点的属性按重心权重在四边形内插值（u/v 是 Q16 原始面片参数，法线插值后再归一化）。
接缝处的 u/v 取**较细一侧**的参数化（见 `sru/core/stitch.py`）。因此延迟着色按 (patch_id, u, v) 取贴图时，
取到的是像素中心处的参数，纹素误差的实测中位数 0.09–0.37（g=4，64×64 贴图）。
