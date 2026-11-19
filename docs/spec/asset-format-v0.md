# SRU 资产格式 v0（asset-format-v0）

版本：`0.5.1`

日期：2026-11-18  
状态：M4.1 更新（0.5.1）：MATERIAL chunk 在每行里增加 MToon 派生参数
（`mtoon`）与运行时定点参数（`runtime`，第 8 节）。PATCH 的 `material`
号不变（仍是每片的材质表下标），块的布局不变；只有 `--shade-mtoon`
编译时写 0.5.1，默认仍写 0.5.0，读取端接受 0.2.x–0.5.x。

历史：M2.58 更新（0.5.0）：BAKE chunk 的等级表拆成两张——颜色/alpha 一张、位移一张
（第 16 节）。两张表逐片相同时仍按 0.4.1 布局写出，所以默认规则的文件与 0.4.1
逐字节相同。

历史：M2.5 更新（0.3.0）：新增 **BAKE chunk**（每片位移 8 位 + 颜色 RGB565 + alpha 8 位，
每片独立分辨率等级 1/2/4/8/16/32/64）。新增 **PATCH mode=2**：邻域按「角点 → 各角点一环」的规范角色顺序排列，
行局部索引移到 STENCIL 模板表里，不再逐片存；mode=1（0.2.0/0.2.1）仍可读。
其余块与 0.2.1 相同。与原语规范
`docs/spec/primitive-fd-bicubic-v0.md` 第 1 节预算对照。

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
| 4 | format_version | u32 | `0x00050000`（0.5.0）；M4.1 的材质表写 `0x00050001`。同 major.minor 的补丁版本可互读 |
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
- 与 golden 里视图空间 Q12 的关系：golden 的世界控制点 `ctrl_world_q` 也是 Q12（`sru.core.quantize.CTRL_FRAC_BITS = 12`），但用 32 位存储。资产用 16 位是其**截短副本**，要求所有控制点坐标在 int16 范围内（运行时由编译器保证）；读回后符号扩展为 int64，与 golden 直接使用的整数**逐位相同**（不再经过浮点量化）。这就是 M2.2「关键一致性」的实现：资产的定点格式与 `quantize_scene` 的量化规则是同一个函数（`CTRL_FRAC_BITS=12`）。

## 4. 面片表（PATCH chunk, type=2）

负载以 `count u32` + `mode u8` 开头。

### 4.0 mode=0：旧 16 索引面片（茶壶/圆环）

| 字段 | 类型 | 说明 |
|---|---|---|
| indices | u16[P×16] | 每片 16 个控制点索引（4×4），行主序 |
| basis | u8[P] | 0=B 样条，1=Bézier |
| material | u16[P] | 材质编号 |
| double_sided | u8[P] | 双面标志 |
| flip | u8[P] | 法线翻转标志 |
| texture_slot | i16[P] | 贴图槽位，-1 表示无 |
| max_displacement | i16[P] | 最大位移幅度（Q12 定点，米） |

### 4.1 mode=1：模板面片（M2.4 溟月）

每片不再存 16 个独立 Bézier 控制点，而存：

| 字段 | 类型 | 说明 |
|---|---|---|
| neighbor_offsets | u32[P+1] | 每片邻域顶点在 `neighbor_flat` 中的起止 |
| neighbor_flat | u16[] | 邻域笼顶点索引，总长 = ΣK |
| row_template | u16[P×16] | 每片 16 行的行模板编号 |
| row_local_offsets | u32[P×16+1] | 每行局部索引在 `row_local_flat` 中的起止 |
| row_local_flat | u8[] | 每行在邻域表里的局部索引（K≤30，8 位） |
| material | u16[P] | 材质编号 |
| double_sided | u8[P] | 双面标志（溟月全部 1） |
| flip | u8[P] | 法线翻转标志 |
| texture_slot | i16[P] | 贴图槽位，-1 表示无 |
| max_displacement | i16[P] | 最大位移幅度（Q12 定点，米） |

运行时：取第 p 片第 k 行的行模板权重 `w_k`、局部索引 `loc_k`、邻域表 `neigh_p`，则
`Bézier_k = round(Σ_j w_k[j] · ctrl[neigh_p[loc_k[j]]] / 2^14)`。相邻片公共边使用同一个行模板和同一组邻域顶点，结果逐位相同。

### 4.2 mode=2：规范角色排序（M2.4b）

每片的 16 行用到的顶点只可能来自「4 个角点 + 各角点的一环」。把这些顶点按
**角点 0..3、然后每个角点的一环（从指向下一个角点的方向起按环上角度排序）** 的固定顺序排列，
每一行用到的局部索引序列就只取决于该片的局部连接，也就是只取决于行模板。因此：

| 字段 | 类型 | 说明 |
|---|---|---|
| neighbor_offsets | u32[P+1] | 每片邻域顶点在 `neighbor_flat` 中的起止 |
| neighbor_flat | u16[] | 邻域笼顶点索引，总长 = ΣK（规范顺序） |
| row_template | u16[P×16] | 每片 16 行的行模板编号 |
| material / double_sided / flip / texture_slot / max_displacement | — | 与 mode=1 相同 |

STENCIL 块在 mode=2 下每张模板多存一份 slot 序列：

| 字段 | 类型 | 说明 |
|---|---|---|
| num_templates | u32 | 模板数 |
| frac_bits | u8 | Q14 |
| 每模板 | — | `n_terms u16` + `weights i16[n]` + `slots u8[n]` |

读回时 `patch_row_local[p][k] = slots[row_template[p,k]]`，运行时数据与 mode=1 完全一致。
5000 档实测：模板 2949 张、权重 17,235 个；PATCH 261,123 B、STENCIL 76,469 B，
合计 337,592 B（2.70 Mb），比 0.2.1 的 861,783 B 少 2.55 倍。渲染结果与 mode=1 逐位相同
（`tests/test_asset_gridcage.py::test_asset_mode2_roundtrip_matches_mode1`）。

## 4bis. 行模板表（STENCIL chunk, type=9）

| 字段 | 类型 | 说明 |
|---|---|---|
| num_templates | u32 | 行模板数 T |
| frac_bits | u8 | 权重小数位，默认 14 |
| 每模板 | — | `n_terms u16` + `weights i16[n_terms]`，Q14 整数，和恰为 2^14 |

权重只取决于局部连接（行类型、角点价、边界标志），与顶点索引无关。5000 档实测 65 张行模板、495 个权重。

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

v0.2.1：

```json
{
  "bone_names": ["root", "..."],
  "bone_parents": [-1, 0, "..."],
  "bone_rest_matrices": [[16 floats], "..."],
  "bone_inverse_bind_matrices": [[16 floats], "..."],
  "bone_nodes": [0, "... (glTF 节点索引)"],
  "humanoid": {"hips": 0, "head": 3, "...": 0},
  "cp_bone_indices": [[b0, b1, b2, b3], "..."],
  "cp_bone_weights": [[w0, w1, w2, w3], "..."],
  "skin_weight_frac": 12
}
```

- 每控制点最多 4 个骨骼：`cp_bone_indices` 为骨骼索引，`cp_bone_weights` 为定点权重，
  和为 `1 << skin_weight_frac`（默认 4096）。
- 骨骼表：名称、父节点索引（-1 为根）、静止世界矩阵、inverse bind matrix（均为 4×4 浮点，主机端）。
  `bone_nodes` 是每根骨骼对应的 glTF 节点索引，`humanoid` 是 VRM humanoid 名称到骨骼索引的映射，
  供 M3.1 的姿态/表情驱动直接使用。
- 0.2.0 只存静止矩阵；0.2.1 按 M2.6 要求补上 inverse bind。
- **权重部分运行时需要（控制点更新）；骨骼表/inverse bind 只主机端用。**
  当前两类数据同在 JSON 块里。M2.6 实测 5000 档 SKIN 块 315,441 B，而按
  `4894 × 4 × (2+2)` 的二进制估计只有约 78 KB；JSON 文本是主要开销。
  下一版应把 `cp_bone_indices/weights` 拆成二进制数组块，或整块改用二进制。

## 7. 表情增量块（EXPR chunk, type=5，JSON）

v0.2.1：

```json
{
  "expression_names": ["aa", "..."],
  "expr_frac_bits": 16,
  "increments": [
    {"name": "aa", "cps": [12, 45, "..."], "dx": [10, 2, "..."],
     "dy": [2, 0, "..."], "dz": [-1, 4, "..."]},
    ...
  ]
}
```

- 稀疏存储：每个表情只存受影响的控制点索引 + 定点增量。
- **小数位 `expr_frac_bits` 默认 16**：1 ulp = 1/65536 m ≈ 0.0153 mm，int16 范围 ±0.5 m。
  0.2.0 文本写的 Q12（0.244 mm/ulp）对眨眼、眉毛这类 0.1–1 mm 的增量太粗，M2.6 改为 Q16。
  平移/微表情最大实测 32–36 mm，远小于 ±0.5 m。
- 紧凑数组：`cps` + `dx/dy/dz` 等长数组。旧 per-entry 形式
  `{"name":"smile","increments":[{"cp":12,"dx":10,"dy":2,"dz":-1}]}` 继续读取。
- 表情名称表与 VRM expressions 对应（preset + custom，按 VRM 顺序）。
- 运行时不需要该块：主机端把表情权重换算成控制点增量。
- M2.6 实测 5000 档：41 个表情、19,870 个受影响的控制点项、46,088 个非零分量，
  EXPR 块 368,745 B（JSON）。如果改成 `cps u16` + `dx/dy/dz i16` 的二进制数组，
  按 19,870×2 + 46,088×2 估算约 132 KB，约 2.8 倍压缩。

## 8. 材质表（MATERIAL chunk, type=6，JSON）

### 8.1 默认（0.5.0 及以前）的最小字段

```json
{"category": "skin", "color": [224, 170, 150]}
```

`category` 是编译器给单元类别的名字；`color` 只用于按类别上色的调试图。
没有 `mtoon` / `runtime` 字段的资产**必须**走着色前的旧平光路径，行为与
加入 0.5.1 之前逐位相同（`sru.shading.shade.table_from_asset` 返回 `None`）。

### 8.2 0.5.1：MToon 参数与运行时定点表

`compile --shade-mtoon`（或 `tools/make_shade_asset.py`）把每行写成：

```json
{
  "index": 4, "name": "Material_hair", "category": "头发-主发块",
  "shade_class": "hair",
  "unit_names": ["hair_main_Hair_p0", "..."],
  "mtoon": {
    "base_color_factor": [1, 1, 1],
    "shade_color_factor": [0.64, 0.64, 0.64],
    "base_color_texture": 4, "shade_multiply_texture": 4,
    "shade_is_base_texture": true,
    "shade_over_base_linear": [0.64, 0.64, 0.64],
    "shading_shift": 0.0, "shading_toony": 0.9,
    "rim_color": [0, 0, 0], "rim_fresnel_power": 1.0,
    "rim_lift": 0.0, "rim_lighting_mix": 0.0,
    "matcap_texture": null, "matcap_factor": [1, 1, 1],
    "outline_width_mode": "none", "outline_width": 0.0,
    "outline_color": [0, 0, 0], "outline_lighting_mix": 1.0,
    "emissive_factor": [0, 0, 0], "emissive_strength": 1.0,
    "alpha_mode": "OPAQUE", "double_sided": true,
    "uv_animation": {"scroll_x": 0, "scroll_y": 0, "rotation": 0}
  },
  "runtime": {
    "class_id": 1, "flags": 0,
    "shade_mul_q8": [164, 164, 164],
    "shading_a_q16": -6554, "shading_inv": 327685,
    "rim_color_q12": [0, 0, 0], "rim_power": 1,
    "rim_lift_q8": 0, "rim_mix_q8": 0,
    "outline_color_q12": [0, 0, 0], "outline_mix_q8": 256,
    "emissive_q12": [0, 0, 0]
  }
}
```

- `category` 仍是单元的类别名；`shade_class` 是着色电路用的四类之一
  （`skin` / `hair` / `eye` / `cloth`，其余 `other`），由
  `sru.asset.shade_table.classify_text` 的关键词规则得出：先看单元类别名，再看
  VRM 材质名。规则是名称关键词表，不按溟月的零件名写例外。溟月的眼睛没有独立
  材质（眼白/虹膜/高光与脸皮共用 `Material_head.001`），所以只能在资产里按单元
  类别把这三行标成 `eye`；换模型时如果 VRM 本身有眼睛材质，名称关键词会直接命中。
- `mtoon` 保存 VRM 的原始参数（主机端浮点，便于复查和换算法）；`runtime` 是
  `sru.shading.shade.runtime_params` 转出的整数，M5 的 RTL 参数表直接吃这些整数：
  - `shade_mul_q8`：线性空间 `shadeColor / diffuseColor`，Q8（256 = 1.0）。
    溟月所有材质的 `shadeMultiplyTexture` 与底色贴图是同一张，所以这是精确的；
    不同时这一版退化成每通道常数，`flags` 的 bit3 置 1（`SHADE_MAP_APPROX`）。
  - `shading_a_q16 = round((toony - 1 - shift) · 65536)`，
    `shading_inv = round(2^32 / ((2-2·toony)·65536))`；运行时
    `shading_q8 = clip(((N·L_q16 - a_q16)·inv) >> 24, 0, 256)`，无除法。
  - `rim_*`：Q12 颜色、整数幂 1..8、Q8 lift/mix。
  - `outline_*`：Q12 颜色、Q8 lighting mix；`flags` bit2 是描边开关
    （`outlineWidthMode != none && outlineWidthFactor > 0`）。
  - `flags`：bit0 不受光照（眼睛/自发光）、bit1 边缘光、bit2 描边、
    bit3 阴影贴图近似、bit4 UV 动画（本版未实现）。
- **存储**：PATCH 的 `material` 号不变，因此 PATCH 逐字节不变；MATERIAL 从
  1,337 B（24 行最小字段）增到 33,666 B（24 行完整参数），文件 +32,329 B。
  第二张阴影色烘焙贴图按同一 BC1 格式要 **5.91 MB**（`bake_bytes` 的 color
  项），按 1 B/纹素也要约 5.9 MB；每材质系数只要 3 B。溟月的阴影贴图与底色
  贴图相同，系数法没有精度损失，所以选系数法。
- **兼容**：0.5.1 只改 MATERIAL 的 JSON 内容，块的 type/length/CRC 规则不变。
  读取端按 `(version >> 8) == 0x500` 接受 0.5.0/0.5.1；旧读取器不认识 JSON 里
  多出来的字段，仍能读 `category` / `color`（如果有）并按旧方式显示。
- **不能走 `read_sru` + `write_sru` 重写**：BAKE 的 BC1 颜色块读出来会解码成
  RGB565，再写回时重新选端点，内容等价但字节会变。M4.1 的
  `tools/make_shade_asset.py` 直接改文件头和 MATERIAL chunk，其余 chunk
  原样复制，便于逐字节对账。

### 8.3 0.5.2（M4.4）：alphaMode / alphaCutoff 与贴图 alpha

M4.4 给 `runtime` 增加两个整数键（`mtoon` 本来就有 `alpha_mode` / `alpha_cutoff`）：

```json
"runtime": {
  "class_id": 0, "flags": 32,
  "alpha_mode": 2, "alpha_cutoff_q8": 128,
  "shadow_alpha_q8": 217, "..."
}
```

- `alpha_mode`：0 = OPAQUE，1 = MASK，2 = BLEND。旧资产没有这个键时按 0；
  这时贴图 alpha 完全忽略，M4.1/M4.2/M4.3 的输出逐位不变。
- `alpha_cutoff_q8 = round(alphaCutoff × 256)`（默认 128 = 0.5），只在 MASK 用。
  运行时比较 `alpha8 >= cutoff_q8`（8 位 alpha 与 8 位阈值，无除法）。
- BAKE 的 alpha 语义（`alpha_bits=8`，旧字段）在 0.5.2 明确：
  - OPAQUE：alpha 常数 255（`flags` bit2 置 1，不存字节），与 0.5.1 相同；
  - MASK / BLEND：每纹素存**贴图 alpha × 片内覆盖**（片外仍为 0），1 B/纹素；
    整片都是 255 时仍按常数片省略。
  - 旧资产（0.5.1 及以前）的 alpha 只有几何覆盖 mask；读取端没法区分，按
    材质 `alpha_mode` 决定用不用：OPAQUE 不用，MASK/BLEND 会用错（因此要在
    0.5.2 以后重编这类资产）。
- 版本：`0.5.2 = 0x00050002`。读取端接受 0.5.0–0.5.2；写出端在不带
  `--shade-mtoon` 时仍是 0.5.0（默认编译逐字节不变），带 `--shade-mtoon`
  时写 0.5.2。旧读取器不认识的 JSON 键会被忽略，块布局没有变。
- 存储：8 位比 4 位多 1 B/纹素，但 BLEND 的渐变需要 ≥6 位才不出现台阶；
  1 位只够 MASK 的镂空。选择 8 位（与 0.3.0 以来 BAKE 的 `alpha_bits` 一致），
  常数片省略。示例资产 36 片 / 64²：alpha 40 960 B（全部存是 147 456 B，
  省 72%）；溟月的 16 128 片全是常数，alpha 0 B。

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

## 12. 大小（M2.4 实测，5000 档）

| 项 | 实测 | 说明 |
|---|---:|---|
| 控制点 | **4894** | 纯四边笼顶点，Q12 |
| CTRL 块 | 29,364 B = **0.235 Mb** | 4894×3×16 位，符合 0.24 Mb 预算 |
| 面片 | **3813** | 一个纯四边面对应一片 |
| PATCH 邻域索引 | 约 106.6 KB | ΣK ≈ 53,300 × 2 B |
| PATCH 行模板编号 | 122,016 B | 3813×16×2 B |
| PATCH 行局部索引 | 342,205 B | 每行 term 的 8 位局部索引 |
| STENCIL 行模板表 | 约 1.0 KB | 65 张、495 个权重 |
| PATCH + STENCIL 合计 | **861,783 B = 6.89 Mb** | 实测 chunk；0.2.0 文档的 571,847 B 是统计脚本漏算属性数组的估算 |
| TEXTURE | 3813 × 64×64 × 4 × 1.33 ≈ 83 MB | DDR，M2.5 才烘焙 |
| SKIN | ~4894 × 4 × (2+2) ≈ 78 KB + 骨骼表 | JSON，M2.6 |
| EXPR | 稀疏，< 1 MB | 41 表情 |
| MATERIAL/META/SPRING | < 100 KB | JSON |
| 文件总大小 | 892,854 B | `tmp/mingyue_5000.sru` |

> 更正：0.2.0 文本把「PATCH + STENCIL」写成 571,847 B（4.57 Mb），那是 `stencil.stats` 里
> 邻域+行模板编号+行局部索引+模板表四项之和，不是文件里的 PATCH chunk；实际 PATCH chunk
> 860,658 B + STENCIL 1,125 B = 861,783 B（6.89 Mb），是 1.04 Mb 预算的 6.6 倍。
> 差异来自每片属性数组和 chunk 头，以及统计脚本没有计入所有邻域数据。0.2.1 起以实测 chunk 为准。

### 12.2 M2.4b 实测（5000 档，0.2.2，mode=2）

| 块 | 实测 | 说明 |
|---|---:|---|
| CTRL | 29,538 B | 4923 个控制点，Q12 |
| PATCH | 261,123 B | mode=2（规范角色邻域 + 16 行模板号） |
| STENCIL | 76,469 B | 2949 张行模板，含 slot 序列 |
| PATCH + STENCIL | **337,592 B = 2.70 Mb** | 是 1.04 Mb 预算的 2.6 倍（0.2.1 是 6.6 倍） |
| SKIN | 316,320 B | 229 骨骼 + 4923×4 权重，JSON |
| EXPR | 389,453 B | 41 表情，20,797 个控制点项 |
| SPRING | 38,326 B | 未变 |
| META | 4,852 B | 含 M2.4b 统计 |
| 文件总大小 | 1,117,534 B | `tmp/mingyue_5000.sru` |

### 12.1 M2.6 实测（5000 档，0.2.1）

| 块 | 实测 | 说明 |
|---|---:|---|
| CTRL | 29,364 B | 与 0.2.0 相同 |
| PATCH + STENCIL | 861,783 B | 与 0.2.0 相同（6.89 Mb，超 1.04 Mb 预算） |
| SKIN | 315,441 B | 229 骨骼 + 4894×4 权重，JSON；二进制估计约 78 KB |
| EXPR | 368,745 B | 41 表情、19,870 个控制点项、46,088 个非零分量；二进制估计约 132 KB |
| SPRING | 38,326 B | 40 条链、11 个碰撞体、4 组 |
| META | 4,831 B | 含 M2.6 统计 |
| 文件总大小 | 1,619,822 B | `tmp/mingyue_5000.sru` |
| 1500 / 3000 档总大小 | 526,037 / 926,351 B | 同样含 SKIN/EXPR/SPRING |

**控制点预算 0.24 Mb 仍然成立**（29,364 B = 0.235 Mb）。M2.6 没有增加每帧必须更新的
控制点数量；表情增量是主机端算到控制点上的稀疏表，蒙皮权重是运行时控制点更新用。

**面片索引超预算 4.4 倍**。原因与压缩办法见原语规范第 1 节与 M2.4 结果文档第 2 节：行局部索引是主要开销；按规范角色顺序从模板推导局部索引后，估算可降到约 0.72 Mb。本轮没有实现该排序，资产里仍存局部索引。

## 13. 校验与错误

- 魔数不符、版本不符、CRC 不符 → 抛 `SruFormatError`，信息含块类型。
- 控制点超出 int16 范围、索引超出 uint16 范围 → 写入时抛 `SruFormatError`。
- 蒙皮权重为负，或每行和既不是 0 也不是 `2^skin_weight_frac` → 写入时抛错。
- 表情增量超出 int16 范围、`expr_frac_bits` 不在 1–20 → 写入时抛错。
- 未知 chunk 类型 → 跳过（前向兼容）。
PY
## 14. TRIM chunk（M2.4e，0.2.3）

裁剪距离场回答「面片参数域上这一点是否属于该部件」。它不增加控制点，与位移贴图同一次读取：
每个面片可选带一张 N×N 的 8 位有符号标量，正值保留、负值在渲染时丢弃。

### 14.1 布局

```
u8  N           每方向格点数（8/16/32；本轮默认 16）
u8  reserved    0
f32 range_mm    量化半幅 R（默认 4.0 mm，trim=0 对应 q=128）
u32 patch_count P
u32 trim_count  all_keep=0 的片数
f32 tau_mm      烘焙容差（默认 1.5 mm）
u8  all_keep[P] 1 = 整片保留、无数据；0 = 后面有 N*N 字节
u8  data[trim_count][N*N]  按面片顺序，仅 all_keep=0 的片
```

`trim = q/255 * 2R - R`（mm）。双线性读取；零等值线就是裁剪线。面片拓扑（PATCH/STENCIL）不变，
旧读取器遇到未知 chunk 10 会跳过，仍能渲染无裁剪版本。

### 14.2 实测存储（5000 档，3393 片）

| 方案 | 需裁剪片 | 字节 |
|---|---:|---:|
| N=16 全部片 | 3393 | 868,608 |
| N=16 只存需要裁剪 | 748 | 191,744 |
| N=8 只存需要裁剪 | 726 | 46,464 |

建议默认 N=8；需要更细的刘海缺口时用 N=16。只存 `all_keep=0` 的片是必须的，否则每片 2048 位
会把资产推高约 7 Mb。


## 15. BAKE chunk（M2.5，0.3.0）

每片面片在自己的参数域 (u,v) 上带一张边长 `L = 2^level` 的贴图（1..64）。位移与
颜色同一次读取，alpha 独立。全部是整数，DDR 顺序读。

```
u8  version=1
u8  disp_bits=8
u8  color_format=1        # 1 = RGB565
u8  alpha_bits=8
u32 patch_count P
u8  level_log2[P]         # 0..6 -> L = 1,2,4,8,16,32,64
i32 disp_step_q16[P]      # 位移每级 = 1/65536 m；d = (q-128)*step
# 每片按面片顺序：
u8  disp[L*L]             # 128 = 0
u16 color[L*L]            # RGB565（r5 g6 b5），小端
u8  alpha[L*L]
```

- 位移读数：`d_q16 = (q - 128) * step_q16`（一次乘法），沿顶点法线 Q1.14 位移：
  `P += (d_q16 * n) >> 14`（三次乘法）。每次位移的范围是 `±127*step`。
- 颜色读数：G-buffer 的 u8/v8 双线性采样，亚纹素权重 `(u8*L) & 255`。
- 固定 64×64 × 4 B = 16 KB/片时 3625 片要 58 MB；分级后实测见
  `docs/asset-compiler.md`。
- 旧读取器遇到未知 chunk 11 会按 CRC 跳过，仍能渲染无位移版本。

## 16. BAKE chunk v2（0.5.0，M2.58）：颜色 / alpha 与位移各一张等级表

0.4.1 及以前每片只有一张 `level_log2[P]`，位移、颜色、alpha 三张图共用，格式上
必须取 `max(L_color, L_disp)`。M2.55 实测这在内容自适应规则下是文件字节的唯一
瓶颈（颜色要 32 的片把位移也按 32 存：1 024 B/片）；0.5.0 把等级表拆成两张。

```
u8  version=4
u8  disp_bits=8
u8  color_format=1|2      # 1 = RGB565，2 = BC1（与 0.4.1 的 ver=3 相同）
u8  alpha_bits=8
u32 patch_count P
u8  color_level_log2[P]   # 颜色与 alpha 用：0..6 -> L = 1,2,4,8,16,32,64
u8  disp_level_log2[P]    # 位移用：0..6（本规范只用到 0..4，即 ≤16）
i32 disp_step_q16[P]
u8  flags[P]              # bit0 位移常数、bit1 颜色常数、bit2 alpha 常数
# 每片按面片顺序（尺寸各按自己的等级）：
u8  disp[Ld*Ld]           # 128 = 0；常数片 1 B
u16 color[Lc*Lc] / BC1    # 颜色用 Lc
u8  alpha[Lc*Lc]          # alpha 用 Lc；常数片不存
```

- **位宽**：两张等级表都是 u8，有效值 0..6（`L = 1 << v`）。硬件侧每片有两个
  **3 比特**等级字段（颜色 / 位移各一，值 0..5 对应 1..32；0.5.0 的颜色上限仍
  是 32，位移上限 16 = 4），可以在片描述符里并排放；文件里保留 u8 是为了不引入
  位打包、读取端逐片取一次即可。
- **位移等级与颜色等级独立**：位移只用 Ld 的纹素数，颜色与 alpha 只用 Lc 的。
  一张 32 级颜色 + 1 级位移的常数位移片，位移只占 1 B（0.4.1 下要 1 024 B）。
- **兼容规则**：
  - 读取端接受 0.2.x / 0.3.x / 0.4.x / 0.5.x。BAKE ver=1/2/3 只有一张表，
    读出来两张表取同一个值（`bake_disp_level_log2 == bake_level_log2`）；
  - 写出端在两张表**逐片相同**时退回 0.4.1 布局（文件头 `0x00040001`、BAKE
    ver=2/3、单张表），所以 `--level-rule view`（旧规则，M2.63 起不再是默认）产出的文件与
    0.4.1 逐字节相同；只有两张表不同（`--level-rule intrinsic`，M2.63 起的默认）才写 0.5.0；
  - 旧读取器遇到 0.5.0 文件会因版本号拒绝（不是「跳过 chunk」），这是有意的：
    ver=4 的 BAKE 块布局不同，按旧布局解析会把等级表读成步长。
- **共享边列**（DISP_EDGE，0.4.1）：一条公共边的列长度 = 两侧片**位移**等级的最大
  值（沿用 0.4.1 的规则）。两侧位移等级不同时，等级低的一侧在烘焙时把同一列重采样
  进自己的边圈纹素，边界位移仍然逐点相同。
- 规范不变的部分：位移读数、颜色双线性采样、常数片标记的语义与 0.4.1 相同；
  颜色/alpha 与位移在参数域上的纹素中心位置也不变（各自 `i/L`），只是 L 可以不同。
