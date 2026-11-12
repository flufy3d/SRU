# Base + 角色 asset 格式 v1（W4）

版本：`1.0.0`
冻结日期：2026-11-12
状态：格式已实现并通过真实 checkpoint 数值等价验证（max abs diff = 0）。
范围：只新增 `nru/assets/**`、`scripts/{split,merge}_checkpoint.py`、`tests/test_assets.py`；
**未修改** `nru/models/student.py`、`nru/runtime.py`、`nru/train.py` 或任何数值路径。

## 1. 结论

| 项 | 结果 |
|---|---|
| 真实 checkpoint | `runs/a2p_512_final/best.pth`（22,375,831 params） |
| base | 28 keys，355,735 params，`base.pth` 1.43 MB |
| asset | 3 keys，22,020,096 params，`asset.npz` 88.08 MB |
| state split→merge | 逐 tensor 逐位一致，max abs diff = 0 |
| 8 帧渲染（512×512） | image / alpha 逐位一致，max abs diff = 0（目标 <1e-7） |
| 测试 | `tests/test_assets.py` 11 passed；全仓 167 passed |

产物指纹（`runs/assets/mingyue`）：

```text
model_config_hash = d8909fa01fc01b77723eeb069b09ab0b27d43e67b8cd69fc198d4da5d3e9fcd0
base_sha256       = ea24057e51b12631a5afd4b47fc0600e33995b68d90b06fab68cea7187130244
```

关键发现：**“asset 是小权重”的假设不成立**。A2+ 512 的 asset 比 base 大 62 倍，
因为角色特征表、场景表和 expression basis 都在 asset；base 只有 0.36M 参数。
这反而有利于 W5：冻结 base 后仍有 22.0M 可训练参数。

## 2. 文件布局

```text
runs/assets/mingyue/
  base.pth       # 共享 base：权重 + 完整 model_config + asset key 期望布局
  asset.npz      # 角色张量（float32，dense，无 pickle）
  asset.json     # 角色元数据（Asset dataclass）
  split_verify.json   # 可选：merge_checkpoint.py --json-out 的验证报告
```

`base.pth` 可以放在任意共享位置（例如 `runs/base/base.pth`）；asset 目录通过
`asset.json.base_sha256` 绑定 base 内容。一个 base 可对应多个 asset 目录，只要
`model_config` 与 base 兼容。

命令：

```bash
# 拆分（--force 才会覆盖已有文件）
.venv/Scripts/python.exe scripts/split_checkpoint.py \
    --checkpoint runs/a2p_512_final/best.pth \
    --out-dir runs/assets/mingyue --name mingyue \
    --face-box 0.36483538150787354 0.32669612765312195 0.6351646184921265 0.6611260175704956 \
    --notes "A2+ 512 final; face_box from a2p_acceptance/response/response.json"

# 合并 + 数值验证
.venv/Scripts/python.exe scripts/merge_checkpoint.py \
    --checkpoint runs/a2p_512_final/best.pth \
    --asset-dir runs/assets/mingyue \
    --json-out runs/assets/mingyue/split_verify.json
```

## 3. Key 归属

拆分规则在 `nru/assets/split.py`，按 key 前缀/全名匹配。**未知 key 直接报错**：
新结构必须显式决定归属，不能默默落进 base。

### 3.1 base（共享）

| key | 说明 |
|---|---|
| `frame_net.trunk.0.*`、`trunk.2.*` | Motion(36) → hidden |
| `frame_net.z_head.*` | hidden → z (16) |
| `frame_net.char_warp_head.*` | → char_warp (2×16×16) |
| `frame_net.scene_warp_head.*` | → scene_warp (2×16×16) |
| `frame_net.dyn_head.*` | → dyn 系数（`dyn_basis>0` 时） |
| `renderer.char_film.*` / `renderer.scene_film.*` | FiLM(z)，共享运动语义 |
| `renderer.char_decoder.*` | 共享 1×1 像素解码器（RGB+alpha） |
| `renderer.scene_decoder.*` | 共享 1×1 像素解码器（RGB） |

A2+ 512 共 28 个 key / 355,735 params：`frame_net` 346,656（97.4%）、
两个 pixel decoder 7,447（2.1%）、两个 FiLM 1,632（0.5%）。

### 3.2 asset（每角色）

| key | shape（A2+ 512） | numel |
|---|---|---|
| `renderer.char_feature_table` | `(24, 256, 256)` | 1,572,864 |
| `renderer.scene_feature_table` | `(24, 512, 512)` | 6,291,456 |
| `renderer.char_dyn_basis` | `(16, 24, 192, 192)` | 14,155,776 |
| `iris.texture` | `(2, 3, 64, 64)` | 仅 `iris_layer=True` |
| `iris.iris_mask` | `(2, 1, 64, 64)` | 仅 iris |
| `iris.warp_mask` | `(2, 1, 64, 64)` | 仅 `iris_warp_mask="tight"` |
| `iris.aligner.*`、`iris.head.*` | 小 MLP | 仅 iris |

### 3.3 与计划草案的差异（实际 state_dict 校正）

1. **iris 前缀是 `iris.*`，不是 `renderer.iris.*`。** `StudentModel` 把
   `IrisLayer` 注册在顶层（`self.iris`），所以实际 key 为 `iris.texture` 等。
   `split.py` 同时接受两种前缀，但真实权重只会出现 `iris.*`。
2. **iris 整体归 asset。** `IrisLayer.aligner/head` 从 Motion 预测屏幕空间眼框，
   而眼框位置属于角色脸部几何，不是共享运动语义；iris texture/mask 更是角色外观。
   若未来需要“共享 iris 几何 + 每角色纹理”，可把 `iris.aligner/head` 移入 base，
   但需要先证明眼框在 canonical rig 上跨角色一致。
3. **`char_film` / `scene_film` 归 base。** 它们是 `z → (gamma, beta)` 的共享
   调制层，符合计划 §6.1 的“共享 FiLM/常量”；角色差异由被调制的特征表承担。
4. **`char_dyn_basis` 归 asset。** 它是局部表情基（眼睑/口腔/牙齿），是角色
   外观的一部分；`frame_net.dyn_head` 只输出系数，留在 base。

非持久 buffer 不在 state dict 中，由 `model_config` 重建：
`renderer.dyn_center`、`renderer.dyn_half`（来自 `dyn_window`）、`iris.boxes`
（来自 `iris_boxes`）。因此 `asset.json` 必须携带完整 `model_config`。

## 4. `base.pth`

`torch.save` 的 dict，`weights_only=True` 可安全加载：

| 字段 | 说明 |
|---|---|
| `format` / `format_version` | `"nru.base"` / `"1.0.0"` |
| `created` | UTC ISO-8601 |
| `source` | 来源 checkpoint 路径 |
| `model_config` | 完整架构配置（与 `StudentModel.to_config()` 一致） |
| `model_config_hash` | 规范化 JSON 的 SHA256 |
| `base_state` | 共享权重（28 keys） |
| `base_keys` / `asset_keys` / `asset_shapes` | 期望的 key 布局，加载时校验 |
| `base_numel` / `asset_numel` | 参数量统计 |
| `state_sha256` | base 权重的**内容**哈希 |

内容哈希只覆盖 key/dtype/shape/原始字节，不覆盖文件字节，所以重新
`torch.save` 同一份 base 不会让已有 asset 失效；任一权重变化都会失配。

## 5. `asset.json`（`Asset` dataclass）

| 字段 | 示例 / 说明 |
|---|---|
| `name` | `mingyue` |
| `asset_format_version` | `1.0.0`（major 不兼容时拒绝加载） |
| `motion_version` | `0.1.0`（来自 `nru.motion.MOTION_VERSION`） |
| `created` | `2026-11-12T17:32:43+00:00` |
| `source` | 来源 checkpoint |
| `resolution` | `[512, 512]`，asset 训练/推理的规范分辨率 |
| `face_box` | `[x0,y0,x1,y1]` 归一化；`null` 表示未知 |
| `model_config` | 完整架构配置，可直接 `StudentModel.from_config()` |
| `model_config_hash` | 配置 SHA256；与 base 不一致时拒绝合并 |
| `base_sha256` | 绑定的 base 内容哈希；防止换 base 后静默跑错 |
| `asset_keys` / `asset_shapes` | npz 的 key/形状清单，加载时逐项校验 |
| `notes` | 自由文本（来源、face_box 出处等） |

`face_box` 只服务相机/裁剪等消费端，不参与网络前向。溟月的值来自
`runs/a2p_512_final/a2p_acceptance/response/response.json`（sweep512 中性帧
regions），因为 `best.pth` 本身没有 `face_box`、旁边也没有 `face_box.json`。
注意：`nru/runtime.py` 当前在缺失时会回退到 `LEGACY_FACE_BOX=(0.33,0.38,0.67,0.74)`，
那是 256 构图的值；W7 接入 base+asset 时应优先读 `asset.json.face_box`。

## 6. `asset.npz`

- 只存 asset 张量；base 张量永远不在 npz 里。
- `np.savez`（无压缩）、`allow_pickle=False`、dense、`float32`；bf16 暂不支持
  （列出 dtype，避免把量化/半精度权重误存成不可逆格式）。
- 加载时 `torch.from_numpy(...).clone()`，dtype/shape 与训练时一致，拆分前后
  逐位相同。
- 不存优化器状态；asset 训练需要断点续训时，优化器状态单独保存（见 §8）。

## 7. 数值等价结果

`scripts/merge_checkpoint.py` 做三层检查：

1. 文件里的 base/asset 与原 checkpoint 的拆分结果逐位一致；
2. `merge_state(base, asset)` 与原 `model` state dict 逐位一致；
3. 原 checkpoint 模型与 `load_asset_model(base, asset_dir)` 在固定 8 帧序列上
   的 `image` / `alpha` 逐位一致。

固定 8 帧覆盖：neutral、head(yaw/pitch/roll)、eyes(blink/gaze/brow)、
mouth(open/smile/close)、mouth(O/U/frown)、camera(orbit/distance)、
以及 head+eye+mouth+camera 组合。序列定义在
`nru/assets/verify.py::fixed_motion_sequence()`，脚本和测试共用，速度由
`motion_to_input()` 计算（首帧速度为 0）。

实际结果（A2+ 512 final，CPU，512×512）：

```text
base_matches_checkpoint   : bitwise=True max_abs_diff=0.000e+00 keys=28
asset_matches_checkpoint  : bitwise=True max_abs_diff=0.000e+00 keys=3
merge_matches_checkpoint  : bitwise=True max_abs_diff=0.000e+00 keys=31
render : frames=8 resolution=[512, 512]
         image_max=0.000e+00 alpha_max=0.000e+00 bitwise=True
```

完整报告：`runs/assets/mingyue/split_verify.json`。`merge_checkpoint.py`
在 diff ≥1e-7 时返回非零退出码，可直接当 CI/关卡脚本。

## 8. 加载与训练用法

### 8.1 运行时加载

```python
from nru.assets import load_asset_model

model, asset = load_asset_model(
    "runs/assets/mingyue/base.pth", "runs/assets/mingyue", device="cuda"
)
# model 已 eval()；asset.face_box / asset.resolution / asset.name 可直接用
out = model(motion_input)   # motion_input: (B, 36) = 18D motion + 18D velocity
```

`load_asset_model` 会校验 `model_config_hash`、`base_sha256`、asset key 布局，
任一不匹配都抛 `ValueError`，不会静默加载错配权重。W7 的
`NeuralRenderer`/ONNX 导出可以复用这个入口，或把同一逻辑搬进 `nru/runtime.py`。

### 8.2 asset 训练（W5）

第一代建议冻结 base，只训练 asset：

```python
from nru.assets import load_asset_model, split_state_dict, state_sha256
from nru.assets.asset import Asset, save_asset

model, asset = load_asset_model(BASE, ASSET_DIR)
frozen_prefixes = (
    "frame_net.",
    "renderer.char_decoder.",
    "renderer.scene_decoder.",
    "renderer.char_film.",
    "renderer.scene_film.",
)
for name, parameter in model.named_parameters():
    parameter.requires_grad_(not name.startswith(frozen_prefixes))

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad], lr=5e-4, weight_decay=1e-4
)

# ... 训练循环（H3 帧 + 反推 18D；与现有 nru.train 损失口径一致）...

base_state, asset_state, meta = split_state_dict(model.state_dict(), model.to_config())
assert state_sha256(base_state) == asset.base_sha256, "base changed; do not reuse this asset binding"
save_asset(
    ASSET_DIR,
    Asset(
        name=asset.name,
        resolution=asset.resolution,
        face_box=asset.face_box,
        source=asset.source,
        model_config=model.to_config(),
        base_sha256=asset.base_sha256,
        asset_keys=meta["asset_keys"],
        asset_shapes=meta["asset_shapes"],
        notes=asset.notes,
    ),
    asset_state,
)
```

- 冻结时 `state_sha256(base_state)` 必须等于 `asset.base_sha256`；保存前断言，
  防止误改 base。
- 若解冻 base 的某一块（计划 §6.2 可选项），base 就不再共享，必须重新生成
  base 并更新所有 asset 的 `base_sha256`。多角色场景下建议给 base 目录加版本号
  （`runs/assets/base_v2/base.pth`），不要原地覆盖。
- 新角色只需要一张参考图 + H3 视频 + 反推标签；asset 训练产出新的
  `asset.npz/json`，base 不变。

## 9. 容量与训练成本

| 组件 | params | fp32 大小 | 占 asset |
|---|---:|---:|---:|
| `char_dyn_basis` | 14,155,776 | 56.6 MB | 64.3% |
| `scene_feature_table` | 6,291,456 | 25.2 MB | 28.6% |
| `char_feature_table` | 1,572,864 | 6.3 MB | 7.1% |
| **asset 合计** | **22,020,096** | **88.1 MB** | 100% |

AdamW 的 fp32 状态约 `22.0M × 12 B ≈ 264 MB`，外加权重 88 MB；显存不是瓶颈，
主要成本是 GPU 前向和 H3 数据量。若后续 asset 太大，可优先尝试：
`dyn_table` 192→128、`scene_table` 512→384，但会改变模型配置，需要新 base
（`channels`/`warp_grid` 等必须一致）或至少重新拆分。

## 10. 限制与未决项

1. **跨体型/五官比例需要 geometry adapter。** v1 只支持同一 canonical rig：
   base 的 `frame_net` 与共享 decoder 假设输入 motion 的语义和画面构图一致，
   并且 `load_asset_model` 要求 asset 与 base 的**完整 `model_config`** 相同
   （包括 `dyn_window`、`iris_boxes`、`resolution`；运行时仍可用
   `model(x, resolution=...)` 以另一分辨率渲染，但训练/资产配置是规范的）。
   asset 只改变表与表情基，不足以处理头部大小/五官位置的大幅差异。第二代可加：
   - 低秩 warp residual（每角色 `2×K` 参数）叠加到 `char_warp/scene_warp`；
   - 每角色 `base grid` offset / scale；
   - 每角色 face/eye/mouth region 的仿射校准。
   这些都需要新增 asset key，属于格式 minor/major 升级；若要让
   `dyn_window`/`iris_boxes` 等几何参数每角色不同，需要把“结构兼容性校验”
   从完整 config hash 拆成结构字段 hash + per-asset geometry 段，同样属于
   格式升级。
2. **base 是否冻结没有写死在格式里。** v1 只要求“同一 base + 多 asset”时 base
   不变；训练脚本可以解冻，但解冻后的 base 必须作为新 base 发布，并重绑所有
   asset 的 `base_sha256`。
3. **iris 未在 A2+ 512 final 中启用**（`iris_layer=False`），所以溟月 asset.npz
   只有 3 个 key。iris 的归属已用合成小模型测试覆盖；W5 若开启 iris，asset 会
   多出 `iris.*` 9 个 key，且 `model_config` 必须带 `iris_boxes` 等参数。
   注意 base.pth 也记录了 `iris_layer` 与期望 asset key 布局，因此启用 iris 需要
   新建一个 `iris_layer=True` 的 base（frame_net/decoder 权重可原样复用），再
   重新拆分并绑定 asset；不能在旧 base 上直接加 iris asset。
4. **`face_box` 只是元数据**，不影响网络数值；runtime 尚未消费 asset.json，
   仍可能回退到 256 构图的 `LEGACY_FACE_BOX`（W7 处理）。
5. **格式不做跨版本自动迁移。** `asset_format_version` major 不同直接拒绝；
   新增字段需要升 minor 并更新 `Asset.from_dict` 的严格 key 检查。
6. **npz 未压缩。** 88 MB 对单角色可接受；多角色批量分发时可在外层打包压缩，
   但不要改变 npz 内 dtype/shape，否则破坏逐位等价。

## 11. 测试覆盖

`tests/test_assets.py`（11 个测试，全部通过）：

- `test_split_partitions_every_key`：key 全覆盖、互斥、numel 守恒、shape 元数据；
- `test_key_ownership`：frame_net/decoder/FiLM 在 base；三张表 + `iris.*` 在 asset；
- `test_split_without_optional_layers`：无 dyn/iris 的默认结构只产生两张特征表；
- `test_merge_is_bitwise_lossless`：split→merge 逐位一致，重建模型 3 帧逐位一致；
- `test_split_rejects_unknown_keys`：未知 key 必须报错；
- `test_merge_rejects_overlap`：base/asset 重叠 key 必须报错；
- `test_base_and_asset_files_roundtrip`：`base.pth`/`asset.npz`/`asset.json`
  写读、元数据、hash、`load_asset_model` 实例化；
- `test_asset_rejects_bad_model_config_hash` / `test_asset_base_hash_binding`：
  元数据与 base 绑定校验；
- `test_fixed_motion_sequence_coverage`：8 帧覆盖头/眼/嘴/相机、首帧速度为 0；
- `test_real_checkpoint_split_equivalence`：真实 checkpoint 拆分等价；
  checkpoint 缺失时 skip；为控制测试时间，真实网络用 2 帧 / 128px（全卷积，
  结构与 512 相同），完整 8 帧 / 512px 由 `scripts/merge_checkpoint.py` 覆盖。

运行：

```bash
.venv/Scripts/python.exe -m pytest tests/test_assets.py -q
.venv/Scripts/python.exe -m pytest -q          # 全仓回归
```
