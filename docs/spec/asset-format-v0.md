# SRU 资产格式 v0（asset-format-v0）

版本：`0.1.0`  
日期：2026-11-14  
状态：M2.2 定稿。与原语规范 `docs/spec/primitive-fd-bicubic-v0.md` 第 1 节预算对照。

## 1. 设计目标

- **二进制、小端**，带魔数与版本。
- **分块（chunk）**：每块 `type (u32) | length (u32) | payload | crc32 (u32)`，CRC32 覆盖 payload。
- **运行时（FPGA 侧）数据为主**：控制点、面片索引、每片属性以定点整数存储，顺序读取友好。
- **离线/主机端数据为辅**：骨骼、表情、材质、摇摆骨骼、元数据可用 JSON 块。
- **前向兼容**：未知 chunk 类型跳过（按 length 跳过并校验 CRC）。

## 2. 文件头（20 字节）

| 偏移 | 字段 | 类型 | 说明 |
|---|---|---|---|
| 0 | magic | 4 bytes | `SRU\0` (0x00555253) |
| 4 | format_version | u32 | `0x00010000`（0.1.0） |
| 8 | ctrl_frac_bits | u8 | 控制点小数位（默认 12） |
| 9 | ctrl_coord_bits | u8 | 控制点坐标位宽（默认 16） |
| 10 | skin_weight_frac | u8 | 蒙皮权重小数位（默认 12） |
| 11 | reserved | u8 | 0 |
| 12 | num_control_points | u32 | 控制点数量 |
| 16 | num_patches | u32 | 面片数量 |

## 3. 控制点表（CTRL chunk, type=1）

- 负载：`num_control_points × 3` 个 `int16`，顺序 `x,y,z`。
- **定点格式：Q12，16 位有符号**，即 1 ulp = 1/4096 m ≈ 0.244 mm。
- 范围：±8 m（int16 / 4096），覆盖溟月约 1.5 m 身高及控制点外扩。

### 3.1 位宽论证

原语规范第 1 节预算为「每控制点 48 位 = 3×16」。本格式采用 **16 位/坐标**：

- 溟月包围盒约 1.5 m 高；控制点坐标以模型中心为原点，最大偏移 < 1 m，远在 ±8 m 范围内。
- M2.4 精度目标：脸部中位误差 < 0.5 mm。Q12 分辨率 0.244 mm < 0.5 mm，满足。
- 与 golden 里视图空间 Q12 的关系：golden 的世界控制点 `ctrl_world_q` 也是 Q12（`sru.quantize.CTRL_FRAC_BITS = 12`），但用 32 位存储。资产用 16 位是其**截短副本**，要求所有控制点坐标在 int16 范围内（运行时由编译器保证）；读回后符号扩展为 int64，与 golden 直接使用的整数**逐位相同**（不再经过浮点量化）。这就是 M2.2「关键一致性」的实现：资产的定点格式与 `quantize_scene` 的量化规则是同一个函数（`CTRL_FRAC_BITS=12`）。

## 4. 面片表（PATCH chunk, type=2）

负载布局（小端）：

| 字段 | 类型 | 说明 |
|---|---|---|
| count | u32 | 面片数 P |
| indices | u16[P×16] | 每片 16 个控制点索引（4×4），行主序 |
| basis | u8[P] | 0=B 样条，1=Bézier |
| material | u16[P] | 材质编号 |
| double_sided | u8[P] | 双面标志 |
| flip | u8[P] | 法线翻转标志 |
| texture_slot | i16[P] | 贴图槽位，-1 表示无 |
| max_displacement | i16[P] | 最大位移幅度（Q12 定点，米） |

### 4.1 索引位宽论证

原语规范预算为 13 位（支持 ≤ 8192 控制点）。本格式采用 **16 位**：

- M2.3 四边化后控制点数目标约 5000–8000，可能超过 8192（奇异点、边界加密）。
- 13 位在控制点数 > 8192 时溢出；16 位支持 ≤ 65535，余量充足，且与 DDR/片上索引 1 Mb 预算（5000 片 × 16 × 13 位 = 1.04 Mb）相比，16 位为 5000 × 16 × 16 = 1.28 Mb，仍在片上索引预算（1 Mb 有余量可扩至 1.3 Mb+）范围内；若超预算，编译器可按部件分块索引。
- 因此：**13 位不够，选 16 位**。

### 4.2 每片属性

- `basis`：基类型（B 样条 / Bézier）。
- `material`：材质编号，由材质表解析。
- `double_sided`：头发、裙摆等双面部件不剔除背面。
- `flip`：法线翻转（内表面）。
- `texture_slot`：该片位移/颜色贴图槽位。
- `max_displacement`：位移上界（M2.5 烘焙后填入），密度选择时计入（风险表：位移后采样点间距变大）。

## 5. 贴图块（TEXTURE chunk, type=3，可选/可空）

v0 允许贴图块为空（M2.5 才烘焙）。若存在，负载为不透明的字节流（由编译器定义布局），运行时按 DDR 顺序读取。

- 布局：按面片 `(u,v)` 为坐标，64×64 纹素 + 多级（mipmap），每纹素 4 字节（RGBA8 或位移+颜色打包，规范预算 4 字节/纹素）。
- 存储顺序与 DDR 突发一致：行优先，mip 从大到小连续存放。
- 空贴图块：编译器可完全省略该 chunk；读取器返回 `texture_chunk = None`。

## 6. 蒙皮块（SKIN chunk, type=4，JSON）

```json
{
  "bone_names": ["root", "..."],
  "bone_parents": [-1, 0, "..."],
  "bone_rest_matrices": [[16 floats], "..."],
  "cp_bone_indices": [[b0, b1, b2, b3], "..."],
  "cp_bone_weights": [[w0, w1, w2, w3], "..."],
  "skin_weight_frac": 12
}
```

- 每控制点最多 4 个骨骼：`cp_bone_indices` 为骨骼索引，`cp_bone_weights` 为定点权重，和为 `1 << skin_weight_frac`（默认 4096）。
- 骨骼表：名称、父节点索引（-1 为根）、静止矩阵（4×4，浮点，主机端）。
- inverse bind 矩阵可由静止矩阵离线求逆得到，v0 先存静止矩阵；M2.6 绑定转移时补充 inverse bind。

## 7. 表情增量块（EXPR chunk, type=5，JSON）

```json
{
  "expression_names": ["smile", "..."],
  "increments": [
    {"name": "smile", "increments": [{"cp": 12, "dx": 10, "dy": 2, "dz": -1}, "..."]},
    ...
  ]
}
```

- 稀疏存储：每个表情只存受影响的控制点索引 + 定点增量（Q12，int16 范围）。
- 表情名称表与 VRM expressions 对应（preset + custom）。

## 8. 材质表（MATERIAL chunk, type=6，JSON）

v0 定义字段，M4 使用；v0 先留默认值。每项示例：

```json
{"category": "skin", "alpha_mode": "OPAQUE", "double_sided": true,
 "base_color_factor": [0.8, 0.8, 0.8, 1.0],
 "shade_color_factor": [0.5, 0.5, 0.5],
 "shading_shift": 0.0, "shading_toony": 0.9,
 "outline_mode": "none", "outline_width": 0.0}
```

- `category`：skin/hair/eye/cloth/accessory 等，用于 M4 选择着色电路。
- MToon 派生参数以浮点存储（主机端），运行时 M4 转定点。

## 9. 摇摆骨骼与碰撞体（SPRING chunk, type=7，JSON）

主机端数据：springs（每条链的 joints、stiffness、gravity、drag、hitRadius、center、colliderGroups）、colliders（球/胶囊：所属节点、偏移、半径/尾点）、colliderGroups。与 VRMC_springBone 一致。

## 10. 元数据块（META chunk, type=8，JSON）

来源、许可、署名等。溟月为 CC BY-NC-SA 4.0，编译出的资产**必须**带上署名与许可信息，例如：

```json
{"source": "DeepSeek-chan.vrm", "license": "CC BY-NC-SA 4.0",
 "authors": ["..."], "credit": "required", "generator": "sru.asset.pack"}
```

## 11. 运行时 vs 主机端

| 块 | 运行时（FPGA） | 主机端 |
|---|---|---|
| CTRL | ✓（片上 RAM） | ✓ |
| PATCH | ✓（片上索引） | ✓ |
| TEXTURE | ✓（DDR） | ✓ |
| SKIN（权重部分） | ✓（控制点更新） | ✓ |
| SKIN（骨骼表/矩阵） | ✗ | ✓ |
| EXPR | ✗（主机转控制点） | ✓ |
| MATERIAL | ✗（M4 主机） | ✓ |
| SPRING | ✗ | ✓ |
| META | ✗ | ✓ |

## 12. 大小估计（5000 片、约 8000 控制点）

| 块 | 估计大小 | 依据 |
|---|---|---|
| CTRL | 8000 × 3 × 2 = 48 KB | Q12 int16 |
| PATCH | 5000 × (16×2 + 1 + 2 + 1 + 1 + 2 + 2) ≈ 200 KB | 16 位索引 + 属性 |
| TEXTURE | 5000 × 64×64 × 4 × 1.33 ≈ 109 MB（含 mipmap） | DDR，v0 可空 |
| SKIN | ~8000 × 4 × (2+2) + 骨骼表 ≈ 128 KB + | JSON |
| EXPR | 稀疏，< 1 MB | 41 表情 |
| MATERIAL/META/SPRING | < 100 KB | JSON |

与原语规范第 1 节预算对照：

- 控制点：预算 0.24 Mb（5000 × 48 位）；本格式 48 KB ≈ 0.38 Mb（8000 点），同量级。
- 面片索引：预算 1.04 Mb（5000 × 16 × 13 位）；本格式 1.28 Mb（16 位），略超预算，见 §4.1。
- 贴图：预算 82–109 MB，一致。

## 13. 校验与错误

- 魔数不符、版本不符、CRC 不符 → 抛 `SruFormatError`，信息含块类型。
- 控制点超出 int16 范围、索引超出 uint16 范围 → 写入时抛 `SruFormatError`。
- 未知 chunk 类型 → 跳过（前向兼容）。
PY