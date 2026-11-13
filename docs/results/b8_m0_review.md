# B8 M0 审查报告（Base Family 路线）

日期：2026-11-13  
状态：M0 进行中；基线/H3/Base Family 可行性已完成，控制图 benchmark 待补。  
契约：`docs/spec/base_family_v1.md`

## 1. 结论摘要

1. **Base Family 决策被 M0 探针支持，但实现方式需要修正**：把 MPFB 真实头做“强 anime morph”仍会得到人颅骨 + 唇/鼻褶皱 + 眼睑伪影，不能作为生产 `head_anime`。`head_anime` 必须是**独立的共享二次元头 mesh**（7D blendshape retarget），不是纯 MPFB morph preset。
2. **H3 数据补齐**：4 条新片全部生成并 QA 通过；其中 `pilot_05_heldout` 作为整段留出，训练集为 `face + turn + turn_pitch + expr + neutral`。
3. **基线复现通过**：A2+ combo 40.581 dB / mocap 48.463 dB；hybrid full 32 帧留出 22.445 dB / face 21.451 dB；与文档一致。
4. **测试绿**：197 passed / 6 skipped；6 个 skip 均有明确原因（缺 checkpoint/mediapipe/midteacher 数据），不是新失败。全仓测试总数仍为 203。
5. **7D 控制与全自动 part 分割已写入契约**；这两项是 M1 的主要风险。

## 2. 已锁定决策

| 项 | 决策 |
|---|---|
| Base | 直接 Base Family：`head_real` + `head_anime`，共享 body/rig/control/shader |
| 角色资产 | 含 identity adapter + 7D expression offsets |
| 控制 | 7D：yaw/pitch/roll/blink_l/blink_r/mouth_open/smile |
| H3 | 4 条新片；heldout 整段留出 |
| Part mask | 全自动，不引入人工标注 |
| 背景 | 角色层优先，静态图/旧 2D |
| 验收 | 按提案阈值 |

## 3. H3 新数据

| clip | 角色 | 帧数 | 成本 | QA |
|---|---|---:|---:|---|
| `pilot_04_turn_pitch` | train | 124 | 7.31 | 通过 |
| `pilot_05_heldout` | **val** | 124 | 6.80 | 通过 |
| `pilot_06_expr` | train | 124 | 10.71 | 通过 |
| `pilot_07_neutral` | train | 124 | 6.46 | 通过 |
| **合计** | | **496** | **31.28** | 余额 5501.81 |

QA 数字（`h3_freeform.py --qa-only`）：

| clip | identity face hist mean/min | bg SSIM mean/min | max shift px | flicker MAD mean/max | grey max | >0.25 帧 |
|---|---:|---:|---:|---:|---:|---:|
| turn_pitch | 0.810 / 0.559 | 0.889 / 0.852 | 0.2 | 0.0277 / 0.0486 | 0.015 | 0 |
| heldout | 0.840 / 0.685 | 0.908 / 0.874 | 0.2 | 0.0186 / 0.0389 | 0.011 | 0 |
| expr | 0.834 / 0.784 | 0.900 / 0.884 | 0.3 | 0.0134 / 0.0302 | 0.009 | 0 |
| neutral | 0.918 / 0.903 | 0.901 / 0.877 | 0.3 | 0.0082 / 0.0130 | 0.010 | 0 |

视觉覆盖：
- `turn_pitch`：左右 3/4 侧脸、pitch、roll、wink、smile、neutral。
- `heldout`：正脸/轻 3/4、smile、mouth open、wink、neutral；与训练段表演顺序不同。
- `expr`：双眼 blink、单眼 wink、mouth open、smile、neutral；适合 7D blink 校准/审计。
- `neutral`：轻微呼吸/眨眼，无转头/笑/张嘴；适合 neutral 一致性。

说明：`identity face hist min` 在侧脸/大表情时下降属预期；逐帧 QA 图在各自 `contact_sheet.png`。

## 4. 基线复现

| 项 | 命令 | 结果 | 文档值 |
|---|---|---|---:|
| A2+ combo | `python -m nru.evaluate --checkpoint runs/a2p_512_final/best.pth --split combo_test` | PSNR **40.581** / SSIM 0.9858 / face 36.488 / IoU 0.9980 | 40.60 |
| A2+ mocap | 同上 `--split mocap_test` | PSNR **48.463** / SSIM 0.9973 / face 40.662 / IoU 0.9999 | 48.46 |
| hybrid full 32 帧 | `tmp/eval_hybrid_full.py`（只读加载 best.pth + val_every=8） | PSNR **22.445** / SSIM 0.6932 / face PSNR **21.451** / face SSIM 0.6726 / IoU 0.9403 | 22.445 / 21.451 |
| 全仓测试 | `python -m pytest -q -rs` | **197 passed, 6 skipped** | 202/1（旧） |

6 个 skip：
1. `runs/train_256_final/best.pth` 不存在（1）；
2. 主环境无 `mediapipe`（1）；
3. `proto_1s` pair 不存在（4，midteacher 可选路径）。

结论：基线数字与文档一致；测试无回归。skip 数从 1 变 6 是清理后的数据/依赖缺失，不是代码失败。

产物：
- `runs/b8_m0/a2p_combo/`、`runs/b8_m0/a2p_mocap/`
- `runs/b8_m0/hybrid_full/`

## 5. Base Family 可行性探针（关键负结果）

**方法**：只读 Blender 探针，在 `assets/grey_model.blend` 的 `Human` Basis shape key 上施加区域 morph：
- 头整体 scale 1.08 / 1.06；
- 下颌收窄、下巴缩短；
- 鼻投影压平、鼻翼收窄；
- 嘴缩小；
- 眼睑上下拉开、眼裂加宽；
- 脸颊外扩/前移。

渲染 0°/30°/60°/90°，512，`b1_closeup`：`tmp/m0_anime_morph/views/`。

**结果**：
- 唇部出现明显褶皱/挤压；
- 鼻翼/鼻梁出现台阶状伪影；
- 眼睑区域出现拉伸/破面（眼球未同步缩放）；
- 颅骨、下巴、面部体积仍明显是真实人头，不是溟月的二次元头。

**结论**：
- 纯 MPFB 区域 morph 不能作为生产 `head_anime`；
- 需要**独立的通用二次元头 mesh**（共享分支），把 7D blendshape（blink L/R、jawOpen、smile）retarget 上去；
- MPFB morph preset 只保留为初始化/诊断；
- 这仍然满足 Base Family：`head_real` 与 `head_anime` 都是共享分支，不是每角色建模。

**影响**：
- M1 A 的工作从“morph preset”改为“anime head mesh + 7D retarget + neck/rig 对接”；
- 需要额外的 head mesh 资产与 retarget 测试；
- 如果独立 anime head 的 7D blink 语义不兼容，需要单独建眼睑/嘴部控制。

## 6. 契约状态

`docs/spec/base_family_v1.md` 已创建，包含：
- Base Family 双分支、自动分支选择；
- 7D 控制与逐眼 blink 审计要求；
- geometry buffer / part ID / residual / sample schema / model I/O / runtime asset；
- 全自动 part segmentation 契约与自动 QA；
- 目录边界与 M0/M1 gates。

待补：
- 控制图/光栅器 benchmark（256/512 时间、存储、parity 预算）；
- M0 gate 最终签署。

## 7. 主要风险

| 风险 | 现状 | 下一步 |
|---|---|---|
| `head_anime` 独立 mesh 的 rig/7D retarget | 新增工作量 | M1 A 先做 neck 对接 + blink L/R + jaw/smile 的最小可用集 |
| 7D 逐眼 blink 标签 | H3 单眼 blink 有画面但标签不可靠 | 用 `pilot_06_expr` 做事件审计；报告逐眼 F1；失败则明确 fallback |
| 全自动耳鳍/发带分割 | 无人工 mask，风险最高 | 自动颜色/对称/时序 + 可选 anime segmentation/SAM 自动 mask；M1 专项 gate |
| 基础 head branch 选择 | 需要自动 | 参考图风格先验 + 双分支拟合分数 |
| 控制图/光栅器 gap | 未测 | M0 余下 benchmark；训练用 on-the-fly 光栅器 |

## 8. M0 剩余

1. 控制图 benchmark：depth/normal/UV/part/alpha/landmark，256/512，时间/体积。
2. 光栅器 parity 预算：silhouette IoU、depth、normal、UV。
3. 把 `head_anime` 独立 mesh 的构建方案写成 A 的 M1 brief（含 7D retarget、neck seam、eye/teeth/tongue 处理）。
4. M0 gate 签署后启动 M1 子代理；M1 前不改实现代码。
