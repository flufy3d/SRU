# 数据包格式 v0（冻结版）

版本：`0.1.0`  
冻结日期：2026-11-11

## 1. 目录布局

```text
data/
  pool/
    train/
      clip_000000/
        meta.json
        params.npz
        frames/000000.png ... 000119.png
        masks/000000.png ... 000119.png
    combo_test/
      ...
    mocap_test/
      ...
  manifests/
    pool_v0.json
    combo_test_v0.json
    mocap_test_v0.json
```

一个 clip 固定 5 秒。默认 `fps=24`，`num_frames=120`；分辨率由配置决定，首版为 256×256，后续可升 512×512。

## 2. `params.npz`

| 键 | dtype | shape | 说明 |
|---|---|---|---|
| `motion` | float32 | (T, 18) | Motion State v0，范围见 motion-state-v0.md |
| `velocity` | float32 | (T, 18) | 按 24fps 归一化的速度，首帧为 0 |
| `frame` | int32 | (T,) | Blender 帧号，从 0 开始 |
| `time` | float32 | (T,) | 秒，`frame / fps` |

## 3. `meta.json`

```json
{
  "clip_id": "train/clip_000000",
  "split": "train",
  "source": "procedural",
  "fps": 24,
  "num_frames": 120,
  "resolution": [256, 256],
  "seed": 12345,
  "motion_version": "0.1.0",
  "scene_version": "grey-v0",
  "blender_version": "4.5.16",
  "params_sha256": "…",
  "frames_sha256": "…",
  "mask_sha256": "…"
}
```

`source` 取值：`procedural`、`mocap`、`combo`。

## 4. 画面与遮罩

- `frames/XXXXXX.png`：RGB 8bit，sRGB，无 alpha。整帧教师画面（角色 + 场景）。
- `masks/XXXXXX.png`：8bit 灰度，0=背景，255=角色。只用于检验学出来的透明度，不作为网络输入。
- 帧号与 `params.npz` 的 `frame` 一一对应，**对齐误差必须为 0 帧**：第 i 张图必须由 `motion[i]` 驱动。

## 5. Manifest

`data/manifests/*.json`：

```json
{
  "name": "pool_v0",
  "version": "0.1.0",
  "created": "2026-11-11T...",
  "fps": 24,
  "num_frames": 120,
  "resolution": [256, 256],
  "clips": [
    {"clip_id": "train/clip_000000", "meta_sha256": "…", "frames_sha256": "…"}
  ],
  "total_clips": 600,
  "total_frames": 72000
}
```

测试集 manifest 额外包含 `frozen_at` 和 `frozen_by`，并由 `scripts/freeze_testset.py` 生成 SHA256 清单。冻结后任何文件变化都会导致校验失败。

## 6. 测试集定义

- `combo_test`：40 段，训练中未出现过的参数组合。组合以“每段激活的参数集合 + 幅度档位”定义，训练集禁止出现完全相同的集合。
- `mocap_test`：5 段，来自真实 iPad ARKit 录制（或等价的公开 ARKit 录制），经 `nru.motion.arkit_to_motion()` 转成 18 维；每段 5 秒。
- 测试集只允许在 A1 冻结一次；之后只能新增版本目录，不得原地修改。

## 7. 读取接口

`nru/data/dataset.py` 提供：

```python
ds = ClipDataset(root, split="train", resolution=256, load_mask=True)
sample = ds[i]
# sample["image"]: float32[3,H,W] in [0,1]
# sample["mask"]:  float32[1,H,W] in [0,1]
# sample["motion"]: float32[18]
# sample["velocity"]: float32[18]
# sample["clip_id"], sample["frame"]
```

训练时按 clip 采样连续帧，至少覆盖 `t-1` 以计算速度；第一代为逐帧训练，不要求时序网络。


## 8. 实现补充（不改变字段）

- `frames_sha256` / `mask_sha256` 的聚合定义：按帧号升序，把每张 PNG 文件的 SHA256 **原始字节**（32 字节）依次拼接，再对整个拼接结果取 SHA256。`params_sha256` / `meta_sha256` 是单文件 SHA256。
- Blender 默认会在 PNG 中写入 `Date` / `RenderTime` / `File` 等 tEXt 块。正式渲染关闭 stamp 元数据；批量快速渲染（`scripts/render_clip_fast.py`）跳过逐文件重编码，因此 PNG 元数据可能不同，但**解码后的像素一致**。审计/对齐比较以解码像素为准。
- mask 是 1 sample 的角色轮廓，边缘为硬边 0/255；这是有意为之，训练时按弱提示使用。
- 2026-11-13 起，VRM 查看器可直接回放 `params.npz` 的 `motion`：
  `python scripts/export_motion_clip.py <clip> --out <clip>.motion.json`。导出文件只含
  `motion`，不改变本文件的 `params.npz` / `meta.json` 契约。
