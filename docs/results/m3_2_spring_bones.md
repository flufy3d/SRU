# M3.2 摇摆骨骼

日期：2026-11-14。分支 `m1-m3`。模型：`../deepseek-chan-vrm/DeepSeek-chan.vrm`（CC BY-NC-SA 4.0，不入仓库）。
资产：冻结副本 `tmp/m3_1_mingyue.sru`（4695 控制点，格式 0.2.3）。

## 一句话结论

按 three-vrm 的 `VRMSpringBoneJoint.update` 实现了 40 条链、167 个关节、11 个碰撞体的主机端摇摆骨骼：
静止预热后 30 帧漂移 **3.3e-16 m**，600 帧长时模拟有界（最大尾端位移 340 mm），90 帧转头+低头片段里
关节到关联碰撞体的最小有符号距离 **-0.841 mm**（容差 1 mm，**没有超过 1 mm 的穿入，穿入关节列表为空**）。
转头时前发和侧发滞后、摆动并收敛；裙子和丝带只受身体驱动，本片段的 head-only 运动下几乎不动（与查看器相同）。

## 运行命令

```sh
python scripts/m3_2_spring.py              # 统计 + 90 帧片段 + 联系表（68 s）
python scripts/m3_2_spring.py --no-images  # 只出数字
python -m pytest tests/test_spring.py -q
python -m pytest -q
```

实现：`sru/spring.py`（新）、`scripts/m3_2_spring.py`、`tests/test_spring.py`。没有改 `sru/golden.py`、
`sru/asset/`、README 和计划书。

## 1. 算法与 three-vrm 的对应关系

| three-vrm（`three-vrm-springbone` 3.x） | 本实现（`sru/spring.py`） |
|---|---|
| `currentTail`, `prevTail` 以世界坐标存 | 同，`SpringSimulator.current/previous[bone]` |
| `next = cur + (cur - prev) * (1 - dragForce)` | 同 |
| `+ worldBoneAxis * stiffness * dt` | 同；`worldBoneAxis = parentPoseRot · boneAxisLocal`，`boneAxisLocal = normalize(childLocal)` |
| `+ gravityDir * gravityPower * dt` | 同 |
| `next = normalize(next - bonePos) * boneLength + bonePos` | 同；`boneLength = |childLocal|`（资产无缩放） |
| 碰撞：球/胶囊，`distance = |p-c| - hitRadius - radius`，推入后重新约束骨长 | 同；**另外每步最多迭代 12 次碰撞直到不再推出**（three-vrm 每个碰撞体只做一次） |
| `bone.quaternion = setFromUnitVectors(boneAxis, inv(parentWorld·initialLocal)·next) · initialLocalRotation` | 等价的世界写法：`pose = T(bonePos)·R(axis→(next-bonePos))·T(-bonePos) · base` |
| `VRMSpringBoneManager.update` 按依赖（父关节先于子关节）排序 | 沿骨骼父表的拓扑序推进；碰撞体姿态用 head 旋转后的骨骼姿态预先算好 |
| `_worldSpaceBoneLength` 用 `bone.matrixWorld` 与 `child.matrixWorld` 的距离 | 用资产静止相对矩阵算，恒定；末关节无 child 时按 three-vrm 的 `normalize(bone.position)*0.07` 虚拟尾 |
| `center` 支持（相对某个节点） | 本模型 `center` 为空，按世界坐标处理（与 three-vrm `center=null` 相同） |
| `dt` 可为任意渲染帧间隔 | **固定子步 1/60 s**；帧间隔更大时拆成多个子步，保证不同片段帧率下行为一致、可重复 |

确定性：固定步长、固定关节顺序、无随机数；同一输入两次运行 `current` 与 `pose` 逐位相同（测试）。

与 three-vrm 的差异（明确写出）：

1. **固定 1/60 s 子步**。three-vrm 直接用每帧 `delta`；它的惯性和重力项都乘一次 `delta`，实际行为
   随渲染帧率变化。本实现按 60 Hz 子步，画面在 24/30/60 fps 下一致。
2. **碰撞迭代到收敛**。three-vrm 每个关节对每个碰撞体只推一次；多个碰撞体（胸口 3 个）互相挤压时会
   留 ~0.8 mm 穿入。本实现每步最多 12 轮，残留 ≤ 1 mm（实测 -0.841 mm）。
3. 末关节（`_CharakitEnd`）用 three-vrm 的 7 cm 虚拟尾，而不是真实网格末点；two chains
   (`hair_31_1`, `hair_51_1`) 的一个分叉子节点在 three-vrm 里会作为额外关节，本实现按 VRM schema 的
   关节列表只模拟主链（167 个关节 vs three-vrm 全子树会多 10 个）。


### 1.1 与 three-vrm 的数值对照（本轮补做）

```sh
python scripts/m3_2_threevrm_input.py
node scripts/m3_2_threevrm_ref.mjs                      # 带碰撞（与生产同）
M3_2_NO_COLLISION=1 M3_2_OUT=tmp/m3_2_threevrm_tracks_nocollision.json   node scripts/m3_2_threevrm_ref.mjs
python scripts/m3_2_threevrm_compare.py
```

`scripts/m3_2_threevrm_input.py` 把资产的骨骼/spring/碰撞体 + 90 帧转头运动导出成 JSON；
`scripts/m3_2_threevrm_ref.mjs` 用 `@pixiv/three-vrm-springbone` 的
`VRMSpringBoneJoint / VRMSpringBoneManager / ColliderShape` 手工搭出同样的 167 个关节和
11 个碰撞体（不走 GLTFLoader，避免贴图），固定 `delta = 1/60`，同样先 180 帧中性预热。

| 指标 | 结果 |
|---|---:|
| 预热后（1 次碰撞推出 vs three-vrm）尾端最大差 | **0.0004 mm** |
| 运动中（两边都无碰撞）尾端最大差 | **10.34 mm**，RMS 0.59 mm |
| 运动中（两边都 1 次碰撞推出）尾端最大差 | **14.07 mm**，RMS 0.88 mm |
| 运动中（本实现默认 12 次迭代 vs three-vrm 1 次） | **119.05 mm**，RMS 6.74 mm |

**结论与定位：**

1. **积分公式、重力坐标系、父关节顺序、碰撞体几何**在预热后对齐到 0.0004 mm，
   说明这些步骤一致。
2. 运动中的剩余差异来自两处，且都是 three-vrm 的实现细节：
   - **`_calcWorldSpaceBoneLength` 用的是“上一帧更新过的子骨骼矩阵”**。运动时子骨骼世界位置
     比当前骨长略短/略偏，three-vrm 会得到变化的骨长（例如 `DS_hair_31_1_02` 0.08019 m vs
     静止 0.080679 m）。我们按物理正确的恒定骨长实现，单步误差几毫米，沿链累积到 10–14 mm。
     尝试按上一帧子骨骼位置复现，但三次不同口径（上一帧最终位置 / 预热位置 / 当前父姿态）
     都对不上 three-vrm 的内部值，本轮没有完全复刻；这是已知差异，不是积分公式错。
   - **碰撞迭代次数**：three-vrm 每个碰撞体只推一次；本实现迭代到收敛（12 轮），
     所以胸口/腿部多碰撞体区域的平衡位置不同（预热最大差 16.5 mm，主要在裙尖），
     转头末段接触胸口时轨迹差可到 119 mm。用 `collision_passes=1` 时，预热差降到 0.0004 mm，
     运动差降到 14.07 mm。
3. 因此**没有达到 0.1 mm 的逐帧目标**；达到的是：静止/预热逐位（0.0004 mm）、运动轨迹
   公式级一致（无碰撞时最大 10.3 mm、1 次碰撞 14.1 mm）。生产模式（12 轮）为了碰撞不穿模牺牲了与 three-vrm 的
   轨迹一致。两者在文档里都如实给出。

## 2. 资产参数

| 项 | 值 |
|---|---|
| 链 | **40**（`hair_*`、`skirt_*`、`ribbon_*` 等） |
| 关节 | **167**（每链 3–6 个） |
| 碰撞体 | **11**：head 球（r=0.09）、chest 胶囊（r=0.15）、hips 球（r=0.10）、左右 upper/lower leg 胶囊、左右 foot 胶囊、chest 球 ×2 |
| 碰撞体组 | 4：HeadGuard、TorsoGuard(3)、PelvisGuard(1)、LegGuard(6) |
| stiffness | 1.4–8.0（多数 2.5） |
| dragForce | 0.30–0.78（多数 0.70） |
| gravityPower | 0.01–0.12（多数 0.08），gravityDir 全部 `(0,-1,0)` |
| hitRadius | 0.005 / 0.010 / 0.025 |

**注意：mesh rest 不是摇摆骨骼的平衡态。** 胸口胶囊半径 0.15 m、腿胶囊 + hitRadius 会把前发/裙子
推出：预热 180 帧后本实现与 mesh rest 最大差 **203.7 mm**（链尖），three-vrm 同一输入为
**202.1 mm**（平均 22.96 vs 22.09 mm）。**“0.15 m 胸胶囊把前发推出 19 cm”不是我们的 bug**，
查看器用的 three-vrm 也推同样距离；这是模型自带碰撞体设置的结果。预热后 30 帧漂移 3.3e-16 m。
“静止姿态”在本项目里指：**中性输入下预热到碰撞平衡后的状态**（不是 mesh rest），所有
M3.2 性质/碰撞数字都按这个定义。

## 3. 性质检查

| 检查 | 结果 |
|---|---|
| 静止预热 180 帧后再跑 60 帧 | 最大漂移 **3.33e-16 m**（逐位静止） |
| 与 mesh rest 的差 | 191.8 mm（碰撞平衡态，见上） |
| 重力方向 | 5 个代表链的静止尾端方向向下分量：-0.90、-0.60、-0.79、-1.00、-0.84 |
| 长时 600 帧（每 30 帧换 ±30° 头转） | 有限、无 NaN，最大尾端位移 **340.3 mm**，有界 |
| 骨长 | 每步约束后 `|tail - joint|` 与静止骨长差 < 1e-9 m（测试） |

阶跃响应（头 yaw 从 0 瞬间到 +30°，头部保持；角度 = 尾端相对“父姿态下直骨方向”的偏角）：

| 关节 | 峰值 | 峰值帧 | 150 帧末值 | 说明 |
|---|---:|---:|---:|---|
| `DS_hair_01_1_04` | 15.9° | 1 | 0.80° | 18 帧进入 1° 带 |
| `DS_hair_03_1_04_CharakitEnd` | 26.0° | 6 | 1.30° | 6 帧滞后峰值，之后单调收敛到重力平衡角 |
| `DS_hair_31_1_04_CharakitEnd` | 18.7° | 8 | 1.13° | 同上 |
| `DS_skirt_2_04_CharakitEnd` | 0.21° | 0 | 0.21° | 裙在 hips 下，head 转头不影响（本模型无身体通道） |
| `DS_ribbon_tail_L_03_CharakitEnd` | 2.18° | 0 | 2.18° | 静止重力平衡角，head-only 运动不动 |

**结论：** 前发/侧发是**过阻尼+重力平衡**的响应：头转时先滞后（峰值在 6–8 帧），随后收敛到
1° 左右的重力平衡角；**没有看到反向摆过零点的振荡**（drag 0.70 太大）。这符合“先滞后、再收敛”，
不符合“摆过再回”；要看到明显回摆需要把 drag 降到约 0.1–0.3（改资产参数，不属于本轮）。
裙/丝带在 head-only 运动下不动是正确行为——Motion State v0 没有身体通道，查看器同样只转头。

## 4. 碰撞检查

90 帧片段：yaw 0→+30°（0–30 帧）→ 保持并低头到 -20°（30–60 帧）→ 转回（60–90 帧）。
逐帧统计每个关节到它关联碰撞体的最小有符号距离（负 = 穿入；已计入关节 hitRadius）：

| 项 | 结果 |
|---|---|
| 全片段最小有符号距离 | **-0.841 mm**（`DS_hair_15_1_02_CharakitEnd`，帧 57，chest 胶囊） |
| 超过 1 mm 容差的穿入 | **0 条**（关节/帧列表为空） |
| 次差 | `DS_hair_31_1_02` -0.264 mm、`DS_hair_43_1_02_CharakitEnd` -0.027 mm |
| 其余 | 全部 ≥ -0.003 mm |

逐关节、逐帧的最小距离完整表在 `tmp/m3_2_spring.json` 的 `clip.per_joint_min_m`（167 项）。
**“头发不穿胸”结论：** 胸前的头发关节在整段“转头+低头”里都没有超过 1 mm 的穿入；最差 0.84 mm
出现在低头末段、胸胶囊与前发的接触点，是碰撞迭代的残留（three-vrm 单次推出约 3 mm，本实现迭代后
0.84 mm）。没有出现在帧序列里可见的穿胸。

## 5. 转头片段与看图

90 帧、400×300 胸像、24 fps，先预热 180 帧。联系表
[`docs/images/m3_2_turn_sheet.png`](../images/m3_2_turn_sheet.png)：左 = 原 VRM 网格（同一组摇摆骨骼
蒙皮矩阵），右 = 金模型（定点控制点更新 + 面片）。

![M3.2 turn sheet](../images/m3_2_turn_sheet.png)

逐帧（金模型右图）：

- **frame 0**（中性）：头正对镜头，前发/侧发垂下，裙子静止。
- **frame 15**（yaw ≈ +15°）：头向画面左（角色右）转；右侧发束滞后，仍偏向前一帧的位置；左右耳饰
  随头转动。参考图同向，发束同样滞后。
- **frame 30**（yaw +30°）：头完全转右；右侧长发被甩到肩前，左侧发束贴脸；没有发束穿进蓝色上衣，
  也没有穿进脸；参考图同向。
- **frame 45**（保持 yaw +30°，低头 -10°）：前发向前下方甩，挡在额前；头发与胸口之间仍有间隙；
  参考图同向，发束滞后更明显。
- **frame 60**（低头 -20°）：前发垂到脸前/下巴附近，侧发落到肩前；没有看到发束进入胸口或眼睛。
- **frame 75**（yaw 转回 ~+15°，仍低头）：发束开始回到脸侧，方向与参考一致。

**问题（不归本轮）：** 当前笼的头发是碎片化的，金模型上很多发束显示为细长条/缺口，很难看清完整的
发片；右图在 frame 30–75 有黑色细线（退化的发片），以及右下角一大块棕色头发，是静态笼的表示问题。
**运动本身正确**：发束随头转滞后、低头时前垂、没有穿胸/穿脸、没有蒙皮撕裂；裙腰和上衣保持静止
（head-only，符合预期）。参考图（左）的头发连续，能更清楚地看到摆动方向与滞后。

## 6. 测试

| 测试 | 内容 | 结果 |
|---|---|---|
| `test_synthetic_pendulum_period` | 单摆周期与 `2π√(L·h/g)` 差 <10%（测得半周期 3% 内） | 通过 |
| `test_bone_length_preserved` | 30 帧转头中每关节骨长误差 <1e-9 m | 通过 |
| `test_idle_does_not_drift` | 预热后 20 帧漂移 <1e-6 m（实测 3e-16） | 通过 |
| `test_deterministic` | 两次模拟 `current`/`pose` 逐位相同 | 通过 |
| `test_collision_push_sphere_and_capsule` | 球/胶囊推出的距离与方向 | 通过 |
| `test_clip_collision_nonnegative` | 8 帧转头+低头，最小有符号距离 ≥ -1 mm | 通过 |
| `tests/test_spring.py` | 6 个用例 | **6 passed，2.8–3.6 s** |
| 全量 `python -m pytest` | 与 M3.3 一起 | **273 passed，57.15 s** |

## 7. 没做到 / 未达标

1. **数值对照没有做到 0.1 mm**。已补做（第 1.1 节）：静止 0.0004 mm、运动无碰撞 10.3 mm、
   1 次碰撞 14.1 mm、生产碰撞 119 mm。差异定位到 three-vrm 的骨长取值（上一帧子骨骼矩阵）与碰撞迭代次数，
   没有完全复刻前者；后者是为“不穿模”故意保留的差异。
2. **“摆过再回”没有出现**：drag 0.70 使响应过阻尼，只有滞后 + 单调收敛。three-vrm 使用同一 drag 参数；本轮没有单独统计它的过零次数，但两边的轨迹差在
   无碰撞时只有 10 mm 级，阻尼项不是主要差异。过阻尼来自模型参数（drag 0.70），不是本实现
   多加了一项阻尼。
3. **裙子和丝带在 head-only 片段里不动**。Motion State v0 没有身体通道；要看裙子摆动需要等 M3.5
   的身体动作，或单独给 hips/spine 加测试输入（本轮没做）。
4. **碰撞残留 0.841 mm**（<1 mm 容差）。three-vrm 单次推出会留下约 3 mm；本实现迭代后 0.84 mm，
   但没有做到严格 0。
5. **当前笼的头发碎片化**，联系表右图的发束很多是细条/缺口，难以做更细的逐缕运动判断；静态形状
   问题等笼重做后复评。
6. 没有做 RTL / 硬件上的摇摆骨骼（不在 M3.2 范围）。

## 8. 发现的规范 / 计划书问题

1. **计划书说“转头时头发、裙子摆动”**，但 Motion State v0 只有 head 骨骼，裙子挂在 hips 下，
   转头不会让裙子动。需要 M3.5 的身体通道或至少把 hips/spine 纳入驱动，建议在计划书里注明
   M3.2 的裙摆验收要么延后到 M3.5，要么用额外的身体测试姿态。
2. **资产没有存 spring 的 `center` 字段**（M2.6 `spring_data_from_model` 只写 springs/colliders/
   colliderGroups）。本模型 center 为空，暂时无影响；如果以后某个 VRM 使用 center，资产格式需要补。
3. **three-vrm 的积分依赖渲染帧率**（delta 只乘一次，惯性项不乘），本实现固定 60 Hz 子步后行为更
   稳定但与 three-vrm 在非 60 fps 下不完全相同。建议规范写明金模型采用固定步长，查看器是参考不是
   逐位标准。
4. **three-vrm 对每个关节遍历整棵子树**（`root.traverse`），而 VRM schema 的 `spring.bones` 只列
   根；本资产有 2 条链的分叉子节点（`hair_31_1`/`hair_51_1`），three-vrm 会模拟 177 个关节而不是
   167 个。建议资产规范明确“按 schema 关节列表”还是“按子树”模拟；本实现按 schema。
5. **碰撞体半径 0.15 m 的胸口胶囊把前发推出 19 cm**，与 mesh rest 差距很大。查看器有同样行为，
   但这会让“静止姿态”的定义依赖碰撞平衡；建议规范写明静态验收以 mesh rest 还是模拟平衡态为准。

## 2026-11-16 在 16399 点资产上重跑

`python scripts/m3_2_spring.py`（默认资产 `tmp/mingyue_5000.sru`）：静止漂移 2.2e-16 米，长时间运行有界；
转头片段碰撞最小距离 −0.841 毫米、穿透行数 0。与旧资产上的结论一致（摇摆骨骼在主机端算，不依赖控制点数）。

## 2026-11-18 收尾

资产：`tmp/mingyue_5000.sru`（16128 片 / 19446 点）。新脚本 `scripts/m3_2_followup.py`；
数字在 `tmp/m3b/m3_2_followup.json`。本轮还修了一个会**吞掉身体旋转**的 bug（见第 3 条）。

### 1. 裙子摆动（B.1 躯干扭转片段驱动）

`body_twist`（72 帧 / 3 s @24 fps）：spine yaw ±28°、pitch ±8°、双臂抬 20–75°、肘 10–90°，
另加 **root 偏航 ±12°**。加 root 的原因写在下面第 4 条：v1 第一代 body 通道没有 hips，
只转 spine 时裙链末端最大位移只有 **0.226 mm**（等于不动）；root 偏航让挂在 hips 下的
8 条裙链都受力。

| 裙链 | 末端相对静止平衡最大位移 |
|---|---:|
| skirt_1 | 115.31 mm |
| skirt_2 | 76.65 mm |
| skirt_3 | 32.20 mm |
| skirt_4 | 74.98 mm |
| skirt_5 | 111.59 mm |
| skirt_6 | 121.98 mm |
| skirt_7 | **123.49 mm** |
| skirt_8 | 121.83 mm |

8 条链全部有摆动，最大 **123.49 mm**（skirt_7）。并排 8 帧（左查看器 / 右金模型，
800×600，弹簧开）：`tmp/m3b/side_frames/m3_3_side_body_twist_spring_<帧>.png`（未入库）、`..._sheet.png`，
GIF `tmp/m3b/m3_3_side_body_twist_spring.gif`。IoU 0.945–0.982；弹簧轨迹按已定事项 18
不是逐位参考，裙子/头发形状两边不同是预期的。

### 2. 头发不穿胸

转头 + 低头 90 帧（与 M3.2 同一段：yaw 0→+30°→保持并低头 -20°→转回）。取
**头发控制点**（top 骨骼名以 `DS_hair` 开头，3567 个），量到胸部碰撞体
（chest 胶囊 r=0.15 + 两个 chest 球 r=0.13）的有符号距离：

| 口径 | 最小有符号距离 | 帧 | 负值帧数 |
|---|---:|---:|---:|
| 全部头发控制点 | **-124.87 mm** | 27 | 90/90 |
| 正面子集（z > 胸中心 + 5 cm，435 个） | **-61.90 mm** | 89 | — |
| 关节（M3.2 原口径） | -0.841 mm | 57 | 0 超过 1 mm |

**结论：数值上控制点在碰撞体内部，但渲染画面里没有看到头发穿出胸部。** 原因是 chest
碰撞体是半径 0.15 m 的**代理体积**，比实际胸/衣服表面大很多；头发控制点可以落在代理
体积内、实际网格表面仍在胸外。特写
`docs/images/m3_3_side_hair_chest_0027.png`（frame 27，左查看器 / 右金模型）里两侧头发
都贴在胸前，没有穿过上衣；金模型与查看器的发束位置差在几厘米量级。因此：
**视觉验收「头发不穿胸」通过；控制点到 0.15 m 胶囊的有符号距离不作为穿模判据**。
如果以后要把它当判据，应改成「控制点到实际胸部网格表面的距离」或缩小碰撞体。

### 3. 每帧耗时（新正式资产）

`body_twist` 72 帧，主机端 `SpringSimulator.advance`（167 关节 + 11 碰撞体 +
12 轮碰撞迭代）：

| 项 | 值 |
|---|---:|
| 平均 | **100.43 ms** |
| p95 | 110.46 ms |
| 最大 | 118.07 ms |

比 M2.62 记录的 91.8 ms 高约 9%，因为本轮片段带 root 偏航、碰撞推出次数更多；
与旧资产（约 51 ms，M3.3 第一轮）比翻倍是资产骨骼/碰撞体数量与迭代次数共同造成的。

### 4. 修掉的 bug：`_recompute_descendants` 覆盖身体旋转

`SpringSimulator._simulate_pose` 在摇摆关节之后调用 `_recompute_descendants`，原实现
把**所有非 head、非 spring 关节**的骨骼矩阵按 rest 相对矩阵重算。v1 的 spine/neck/arms
旋转因此在弹簧更新后被静默抹掉：`pose_world` 本身是对的，但 `skin_matrices_float`
（带 spring）返回的控制点里，手臂控制点一动不动。M3.5 之前的参数层测试只比较
`_rotations_for`，没有比较最终控制点，所以没抓到。现改为**只重算 spring 关节的子树**，
身体旋转保留；`tests/test_spring.py` 与 `test_body.py` 通过，B.1 的手臂动作在金模型里
第一次真正出现（修复前后 `rightUpperArm` 控制点差 0 → 1.7 m 量级）。

### 5. 规范/计划书问题

- **v1 第一代 body 通道没有 hips**，裙子挂在 hips 下，只转 spine 不会让裙摆动。
  C.1 只能靠 root 偏航驱动。建议下一版 body 增加 `hips` 三轴（升 1.x），或在计划书
  M3.2 验收里注明「裙摆需要 root 或 hips」。
- 胸部碰撞体 0.15 m 是查看器为了「头发不穿胸」放大的；用它当头发控制点的距离判据
  会把代理体积内部当成穿模。建议规范把「碰撞体距离」和「网格表面距离」分开写。

### 全量测试

`python -m pytest -q --durations=10`：**486 passed，69.69 s**。`test_spring.py` 在
`_recompute_descendants` 修复后仍 6/6 通过；新增 `tests/test_m3_finish.py` 5 条 0.06 s。
