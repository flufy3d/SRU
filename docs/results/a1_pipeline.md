# A1 Blender 数据管线验收记录

日期：2026-11-11  
状态：600 训练 + 40 组合 + 5 动捕全部生成并审计通过；测试集已冻结

## 1. 计划

由 `scripts/make_clip_plans.py` 生成，`configs/split_v0.json` 记录：

| split | 段数 | 内容 |
|---|---:|---|
| `train` | 600 | 每段 3–6 个面部维 + 可选相机维，seed `20261111+i` |
| `combo_test` | 40 | 训练中未出现的组合；4 单维 + 6 双维 + 30 多维修饰 |
| `mocap_test` | 5 | AI-SPEAK 真实 ARKit 52 录制（CC BY 4.0），5 位说话人 |

覆盖检查：18 维训练覆盖最小 156、最大 434，全部 ≥20；组合激活集合与训练集完全不相交；所有 motion 合法、首帧中性、首帧 velocity=0。

## 2. 渲染

- 场景：`assets/grey_model.blend`（Blender 4.5.16 + MPFB 2.0.18，52 ARKit 形变，灰模 + 灰色背景/柱子 + 三灯）。
- 输出：`data/pool/<split>/<clip_id>/`，含 `frames/000000..000119.png`（256×256 RGB）、`masks/`（8bit 灰度）、`params.npz`、`meta.json`、`plan.json`。
- 5 秒、24fps、120 帧。
- 快速路径：`scripts/render_clip_fast.py` + `assets/grey_model_fast.blend`，关闭小资产 SUBSURF、mask 1 sample/无阴影、跳过 PNG 元数据重编码。实测约 0.15–0.2 s/帧（安静机器），600 段约 3–4 小时；并行 3 进程受 GPU 串行化限制，吞吐约 4 段/分钟。
- 断点续跑：`scripts/generate_pool.py --resume`。

## 3. 测试集冻结

```bash
.venv/Scripts/python.exe scripts/freeze_testset.py
.venv/Scripts/python.exe scripts/freeze_testset.py --verify
```

结果：

```text
froze data/manifests/combo_test_v0.json: 40 clips, 4800 frames
froze data/manifests/mocap_test_v0.json: 5 clips, 600 frames
OK combo_test_v0.json
OK mocap_test_v0.json
```

## 4. 审计

```bash
.venv/Scripts/python.exe scripts/audit_dataset.py --root data/pool/combo_test --plans-root data/plans --report docs/results/a1_combo_audit.md
.venv/Scripts/python.exe scripts/audit_dataset.py --root data/pool/mocap_test --plans-root data/plans --report docs/results/a1_mocap_audit.md
```

结果：combo 40 段 **0 errors / 0 warnings**；mocap 5 段 **0 errors / 0 warnings**。

审计覆盖：meta/params 一致、motion 范围、首帧中性、velocity 公式、帧号连续、PNG 尺寸/模式、params 与 plan/mocap npz 一致、首帧中性像素一致。

## 5. 0 帧对齐

- A 的 P1 对齐审计：随机抽 0/1/17/60/119 帧，用 `params.npz` 的 `motion[i]` 重新渲染，**5/5 整帧 SHA 相同、5/5 mask SHA 相同**（`docs/results/p1_alignment.json`）。
- 扰动检查：换一组差异大的 motion 后 98.25% 像素改变，证明帧内容由 motion 驱动。
- 结论：第 i 帧由 `motion[i]` 驱动，对齐误差 **0 帧**。

## 6. 可复现性

- A 的两次独立渲染（seed=1，前 3 帧）：frames、masks、params.npz、meta.json 全部逐字节一致（`docs/results/p1_reproducibility.json`）。
- 快速路径跳过 PNG 元数据重编码，因此批量数据的 PNG 元数据可能不同；审计以解码像素为准，首帧中性检查已改为像素哈希。

## 7. 训练池完成情况

- `data/pool/train`：**600/600 段完成**，72,000 帧。
- `data/pool/combo_test`：40 段，4,800 帧。
- `data/pool/mocap_test`：5 段，600 帧。
- 合计 **645 段 / 77,400 帧 / 5.20 GB**。
- 训练池审计：**600 段，0 errors / 0 warnings**（`docs/results/a1_train_audit.md`）。
- 全量审计（645 段 + manifest）：**0 errors / 0 warnings**（`docs/results/a1_full_audit.md`）。
- 全量 manifest：`data/manifests/pool_v0.json`，645 clips / 77,400 frames，`verify_manifest` **0 errors**。
- 生成时间：约 04:17–06:12，6 个 Blender worker；单段 30–45s（受 GPU 串行化限制），安静机器 fast path 约 0.15–0.2s/帧。

## 8. 已知限制

- 相机 50mm / 2.2m / 14mm sensor 是 A 为实现“头肩胸像”做的等效选择；画面构图符合计划，但不是严格 36mm sensor。
- 地面在 256 胸像构图下不可见；视差参照物由不同深度的背景柱子提供。
- mask 为 1 sample 硬边；按弱提示使用。
- 上排牙齿在张嘴时多数被上唇遮住；下牙/暗腔可读。
- 真实 iPad 尚未连接；mocap_test 使用公开真实 ARKit 录制代替。
