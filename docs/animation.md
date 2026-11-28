# 动画与驱动

定位：把 Motion State（18 维，或 v1 的 body/root/camera）变成控制笼顶点位置，再交给
[golden-model](golden-model.md) 的切分/填充；同时提供摇摆骨骼、片段回放和 iPad 面捕桥。
代码在 `sru/rig/`。

## 1. Motion State 契约

- **v0（0.1.0，2026-11-11 冻结）**：18 维 `float32`，名称、顺序、范围不能动。
  顺序：`head_yaw / head_pitch / head_roll / eye_blink_l / eye_blink_r / eye_gaze_x /
  eye_gaze_y / brow_raise / brow_furrow / mouth_open / mouth_smile / mouth_frown /
  mouth_o / mouth_u / mouth_close / cam_orbit_x / cam_orbit_y / cam_distance`。
  规范见 [`spec/motion-state-v0.md`](spec/motion-state-v0.md)。
- **v1（1.0.0 起，现行 1.1.0）**：v0 的严格超集，追加可选的 `body`（spine/neck/双臂）、
  `root`、`camera`；不把身体值塞进 18 维。规范见 [`spec/motion-state-v1.md`](spec/motion-state-v1.md)。
- 嘴形权重合计限制到 1：`mouth_*` 六维按各自增益算出权重后，合计超过 1 时整组按比例缩小。
  原因：同时张嘴 0.48、微笑 0.98、O 形 0.87 时，几个形态各自移动舌头和牙齿，舌头会从下巴穿出。
  金模型与查看器用同一规则。

实现：`sru/rig/motion.py`（映射、量化、片段读写）与 `sru/rig/control_update.py`（全整数）。

## 2. 控制点更新

链路：Motion State → 表情权重（14 个 detail/look 表情）+ head/身体骨骼蒙皮矩阵 →
每控制点：`P = LBS(静止位置 + Σ α·增量)`。**2026-11-28 起全部在主机 CPU 上做**（计划书已定事项第 52 条，
第 17 条「表情累加在芯片里」作废）：编译实现在 `board/host/rt_cage.c`，与本节的 Python 金模型逐位一致，见第 10 节。

| 信号 | 位宽 / 小数位 | 范围 / 舍入 |
|---|---|---|
| 表情权重 α | 17 无符号 / Q16 | 0..65536，最近、半数向上 |
| 表情增量 Δ（资产） | 16 有符号 / Q16 | ±0.5 m，离线量化 |
| 静止控制点 P（资产） | 16 有符号 / Q12 | ±8 m |
| 变形位置 D | 21 有符号 / Q16（实现 int64） | 表情项精确累加后只舍入一次 |
| 蒙皮旋转 R | 16 有符号 / Q14 | ±2，最近 |
| 蒙皮平移 t | 32 有符号 / Q20 | ±16 m（设计） |
| 输出控制点 | 16 有符号 / Q12 | 超界饱和，加权和后一次舍入 |

实测（正式资产，2026-11-18）：18 维画面响应 **18/18**；定点对浮点 64 位参考最大
**0.1577 mm**（上界 0.25 mm）；一次更新约 **9.96 ms**（90 帧片段平均）；
每帧约 **23.7 万次乘加**，4 个乘法器占 150 MHz 一帧周期的 2.4%；极值姿态饱和控制点数 0。
`control_update` 通过 AST 无浮点检查。

遗留：嘴部 `mouth_smile` / `mouth_frown` 的幅度偏弱。

## 3. 摇摆骨骼

`sru/rig/spring.py` 按 three-vrm `VRMSpringBoneJoint.update` 的同一公式实现：
40 条链、167 个关节、11 个碰撞体；固定 1/60 s 子步（帧间隔更大时拆多个子步），
恒定骨长，碰撞迭代到收敛（每步最多 12 次，three-vrm 每个碰撞体只推一次）。

- 确定性：固定步长、固定关节顺序、无随机数；同一输入两次运行 `current` 与 `pose` 逐位相同。
- 静止预热 30 帧漂移 3.3e-16 m；600 帧长时模拟有界。
- 关节到碰撞体的最小有符号距离 **−0.841 mm**（容差 1 mm），超过 1 mm 的穿入关节为 0。
- 正式资产上每帧 **100.43 ms**（p95 110.46 ms）；裙摆 8 条链在 body_twist 下末端最大位移
  **123.49 mm**（最小 32.20 mm）。
- 与查看器的差异：单次碰撞推出口径下预热差 0.0004 mm，运动中 10–14 mm（three-vrm 的骨长
  随上一帧变化，本实现用恒定骨长）；迭代到收敛后最大差可达 119 mm，但不穿模。
  头发摆动轨迹不作为验收标准（计划书已定事项 18），表情与骨骼映射才是。

**2026-11-28 起浮点段的金模型是 C 实现**（计划书已定事项第 58 条）：`board/host/rt_skel.c`（姿态、摇摆骨骼、表情权重、量化），
Python 经 `sru/rig/native.py` 调它，`tools/render_clip.py` 默认走它（`--python-spring` 走原 Python 参考）。
原 Python 实现留作参考：三个内置片段与三个 body 片段对拍，表情权重 Q16、量化后的旋转 Q14 / 平移 Q20 **逐元素相同**，
蒙皮矩阵浮点差 ≤ 4.8e-14、摇摆末端差 ≤ 3.7e-15 m（`tests/test_host_skel.py`，容差 1 µm / 1 LSB）。见第 10 节。

## 4. 片段回放

内置片段 `blink_talk` / `look_around` / `expression_combo`（`sru/data/clips/`），格式沿用
查看器 `motion.js` 的 `parseMotionPayload`。`tools/render_clip.py` 逐帧走
motion → 摇摆骨骼 → 控制点更新 → 渲染，可输出 PNG 序列、GIF、联系表。

正式资产、800×600、CUDA、单进程、90 帧 `look_around`：平均 **1.290 s/帧**，
控制点更新 9.96 ms、摇摆骨骼 91.8 ms、总 133.5 s（位移模式的固有代价，约为旧资产 0.87 s/帧的 1.49 倍）。
默认深度阴影下约 **30 s/帧**（CPU 约 61 s，光源通道占 93%，软件模型暂不优化）。

```bash
# 片段渲染（缩小参数便于快速检查）
.venv/Scripts/python.exe -X utf8 -m tools.render_clip --clip look_around --frames 8 \
    --size 400 300 --no-video
# 带光照/深度阴影
.venv/Scripts/python.exe -X utf8 -m tools.render_clip --clip blink_talk --frames 1 \
    --size 200 150 --workers 1 --no-video --lit
```

![18 维逐维响应联系表](images/dims_sheet_1.png)

![转头片段：发束滞后与摆动](images/spring_turn_sheet.png)

![眨眼说话片段：查看器 | 金模型并排](images/clip_blink_talk_sheet.png)

![转头看左右片段：查看器 | 金模型并排](images/clip_look_around_sheet.png)

## 5. iPad 面捕桥

`sru/rig/ipad.py`，入口 `python -m sru.rig.ipad`。支持三种 App 原生包格式（`--protocol auto` 自动识别）：

| App | 端口 | 包格式 |
|---|---:|---|
| iFacialMocap v1/v2 | UDP **49983** | 文本 `name-value|...|=head#...|rightEye#...|leftEye#...|`，参数 0–100，角度为度 |
| Live Link Face（ARKit，TrueDepth） | UDP **11111** | 二进制 v6，大端；61 个 float = 52 ARKit + HeadYaw/Pitch/Roll + 6 个眼角度 |
| Live Link Face 1.5+（MetaHuman，含非 TrueDepth） | UDP **11111** | 二进制 v1，小端（584 B）；251 个 uint16 `CTRL_expressions.*` + 6 个 float32 头部姿态（`yaw, -roll, -pitch` 度 + 3 平移 cm） |

52 ARKit → 18 维的映射与 [`spec/motion-state-v0.md`](spec/motion-state-v0.md) 第 3 节同一张表
（`sru/rig/motion.py::arkit_to_motion`）；MetaHuman 251 通道先按 `Ada.dna` 索引映射到对应 ARKit 通道再进同一张表。
桥把 Motion State 经本地 WebSocket 推给查看器（查看器打开 `?ws=8765` 或 `?ws=ws://<host>:8765`），
也可 `--record` 落盘成片段 JSON。

实测：
- 2026-11-18（模拟发送端）：480 包，UDP **0 丢包 / 0 乱序**；桥 24 fps；
  查看器端到端中位 **146.4 ms**、p95 **188.5 ms**；断线 2 s 重连；故意丢包/乱序计数正确。
- 2026-11-28（真机 **iPad Air 4**，无 TrueDepth，家庭网络经 Tailscale DERP 中继约 97 ms 连入公司内网 PC）：
  Live Link Face 1.5+ 发 584 B v1 MetaHuman 251 通道 UDP 包至 11111，桥 24 fps 经 WebSocket 驱动
  `vrm-viewer`，实测表情以及头部左右摇头、上下点头、左右歪头六个方向全部对齐；端到端实机延迟未单独打点测量。

```bash
# 模拟发送端
.venv/Scripts/python.exe -X utf8 -m tools.fake_ipad --protocol ifacialmocap --seconds 1 --port 49999
# 桥（片段源）
.venv/Scripts/python.exe -X utf8 -m sru.rig.ipad --source clip --clip look_around --fps 24 --ws-port 8765
# 桥（iPad 源，auto 同时识别 Live Link Face ARKit v6 / MetaHuman v1 / JSON / iFacialMocap）
.venv/Scripts/python.exe -X utf8 -m sru.rig.ipad --source udp --protocol auto \
    --udp-port 11111 --ws-host 0.0.0.0 --ws-port 8765 --fps 24
# 查看器截图接收端（对照/评审用）
.venv/Scripts/python.exe -X utf8 -m tools.capture_server --port 8899
```

![iPad 链路实拍：眨眼](images/ipad_live_blink.png)

### C 版收包（2026-11-28，M6.3）

实时路径不用 Python（计划书已定事项第 53、62 条），所以收包和 ARKit → 18 维的转换移植进了主机运行时库：
`board/host/rt_face.c`，接口是 `sru_rt.h` 的 `sru_face_*`。

- 支持上表三种 App 原生格式，`auto` 的识别规则与 Python 相同：
  - iFacialMocap 文本，含模拟器自带的 `sru_meta` 序号与发送时刻；
  - Live Link Face ARKit v6；
  - Live Link Face 1.5+ MetaHuman v1（251 通道），2026-11-28 跟进 `08b2625`。

  桥自定义的 Live Link JSON 只给 M3.3 的测试用，C 不支持。
- 收包线程只留最新一包，按序号数丢包和乱序，规则同 `UDPFaceReceiver`。
- **与 Python 逐位一致**：`tests/test_host_face.py` 共 8 项，覆盖以下几类输入：
  - 模拟器两种协议各 400 个包；
  - 手写的写法变体：v2 的 `&`、`?` 前缀、`_L/_R`、大小写、指数、重复、非有限值、坏值；
  - 3000 条随机拼的报文；
  - Live Link 截断、版本错、曲线个数错的包；
  - MetaHuman 包：300 个随机通道值与头部姿态（有的不带姿态），以及截断、曲线数不足 192、声明比实际多、版本错；
  - 收包线程的丢包和乱序计数。

  比较的是 52 个系数、头部角、序号、发送时刻，以及 float32 的 Motion State。
- **已知差别：** Python 的 `float()` 接受下划线分组（`1_0`）和非 ASCII 空白，C 不接受，会把该字段当解析失败跳过。
  非有限值（`nan`、`inf`）照 Python 原样传下去，由实时程序 `sru_live` 在用之前丢掉，改用上一帧的输入。
- 开销：Python 桥解析一包再转换，中位 40 µs（p99 70–145 µs）。C 只要几 µs，相比一帧 24.5 ms 两者都可以忽略。
  改用 C 是为了不多一个进程、一跳进程间通信和 GC 抖动，不是为了速度。
- 端到端（面捕 → 板卡 → 窗口）的实测见 [board](board.md) 3.13 节。

## 6. 身体动作与相机六自由度

Motion State v1 启用 spine、neck、左右上臂/前臂共 6 组通道，以及 `root`、`camera`。
正方向与轴的表在 [`spec/motion-state-v1.md`](spec/motion-state-v1.md)；
查看器（`vrmBridge.js`）与金模型用同一张表。

- 定点位宽（v1.1.0 第 6 节）：位置 Q12、欧拉角 Q16 度、fov Q8 度；最终视图矩阵仍是 Q12。
  选 Q16 的理由：Q12 的 0.014° 在 3.4 m 处约 0.8 mm，接近 1 像素，相机绕行需要更细的输入角。
- 实测（正式资产，2026-11-18）：`body_twist`（spine 扭转/点头/抬臂/屈肘 + root 偏航）8 帧，
  骨骼世界位置与查看器 **0.0 mm**，轮廓 IoU 0.9785–0.9836（平均 0.9815，7/8 帧 ≥0.98）；
  `body_orbit` 6 帧 IoU 0.9793–0.9831（平均 0.9812）。两段各有 1 帧略低于 0.98，用户已接受。
- 髋部通道暂不加，留到做全身动作时一起加。

![身体动作联系表](images/body_motion_sheet.png)

![右肘弯曲特写](images/clip_elbow_closeup.png)

## 7. 运动中的接缝与孔洞

口径：参考 = 同一帧、同一组**变形后**面片控制点的像素中心参考帧；内部孔洞率与轮廓平均有符号偏移
按 [golden-model](golden-model.md) 第 5 节的两条线；公共边逐位一致单独统计。

正式资产、400×300 抽样（2026-11-18）：

| 项 | 不带位移 | 带位移（`--disp`） | 线 |
|---|---:|---:|---:|
| 内部孔洞最大 | 0.0141% | **0.0345%** | 0.05% |
| 轮廓平均偏移 | 0.073 px | **0.156 px** | 0.25 px |
| 公共边不一致 | 0 | 0（187 400 行） | 0 |

body_twist 带位移：内部孔洞 0.0299%、轮廓 0.154 px、公共边 0 不一致。

历次修过的接缝问题：脸皮公共边的单像素裂缝来自 `sru/core/stitch.py` 把反向后的公共边参数写成
降序，配对全部被跳过；修正后同帧 40 像素/31 处 → 18 像素/10 处。另一种裂缝是「位移幅度超过
到另一层的距离」而不是射线打错层：薄壳层间 0.4–2 mm，修法是命中面法线同向 + 位移 ≤ 到反层面
的最近距离。

![运动孔洞掩码（胸像）](images/holes_body_bust.png)

## 8. 验收与遗留

| 项 | 现行数字 | 日期 |
|---|---|---|
| 18 维响应 | 18/18；定点-浮点最大 0.1577 mm | 2026-11-18 |
| 表情转移 | 40/40（严格口径 0 失败） | 2026-11-18 |
| 摇摆骨骼 | 关节最小有符号距离 −0.841 mm，>1 mm 穿入 0；100.43 ms/帧 | 2026-11-18 |
| 片段回放 | 8 帧并排 face 机位 IoU 0.9932–0.9990；1.29 s/帧 | 2026-11-18 |
| 身体动作 | body_twist 0.9815、body_orbit 0.9812 | 2026-11-18 |
| 运动孔洞 | 0.0345% / 0.156 px / 0 不一致（带位移） | 2026-11-18 |
| iPad | 模拟发送端全链路通；真机 iPad Air 4（Live Link Face 1.5+ MetaHuman 251 通道）跨 Tailscale 表情与三轴转头全通 | 2026-11-28 |

遗留：真机端到端延迟打点；髋部通道；嘴部两个表情幅度；`mouth_close` 等通道在极端组合下的
穿模只能靠权重合限制约；深度阴影下片段出图约 30 s/帧，只用于对照帧。

## 9. 试过但没采用的路线

- **纯点采样的运动参考**：已被同一个像素中心参考帧取代（否则孔洞率与参考帧自身误差混在一起）。
- **让查看器的头发摆动轨迹当标准**：边界条件不同（three-vrm 骨长逐帧变），只用作表情/骨骼映射参考。
- **真机 iPad 作为验收前置**：用户决定先跳过，模拟发送端覆盖协议、丢包、乱序、重连。
- **髋部/腿部通道现在加**：留到全身动作时一起做，避免在只有上半身验收镜头时引入未验证的自由度。

历史细节（每一维的响应、与 three-vrm 的逐帧对照、孔洞口径）见标签
`pre-refactor-2026-11-19` 里的 `m3_*.md`。

## 10. 主机实时动画链（M6.2，2026-11-28）

一句话：Motion State → 摇摆骨骼 → 控制点更新 → 模板展开 → 视图变换 → 提交顺序 → 邻接表 → 根面片表，整条链在主机上
用 C 实现（`board/host/rt_skel.c` 浮点段、`board/host/rt_cage.c` 整数段，接口 `board/host/sru_rt.h`），
正式资产胸像机位每帧约 **4 ms**（i7-5820K，12 线程）；Python 金模型约 677 ms。上板片段回放与金模型逐位一致，
见 [board](board.md) 3.12 节。

| 段 | Python 金模型（ms） | C（ms，12 线程） | 口径 |
|---|---|---|---|
| 摇摆骨骼 + 权重 + 量化 | 84–94 | 0.18 | C 为金模型，Python 参考按容差对拍 |
| 控制点更新 | 9.3 | 0.36 | 逐位一致 |
| 模板展开 | 419 | 0.97 | 逐位一致；相同模板行只算一次（258 048 行 → 154 374 行，项数 1.44M → 0.75M） |
| 视图变换 | 13 | 0.49 | 逐位一致（整数「半到偶」= `np.rint`） |
| 提交顺序 | 22 | 0.29 | 逐位一致（计数排序） |
| 邻接表 | 103 | 1.44 | 逐位一致（哈希，按首次出现编号；位置意外重合也一样） |
| 打包 | 17 | 0.26 | 逐位一致（`patchrec.pack` 格式） |

- 邻接表（根面片记录里的边号 / 方向 / count）是按视图空间控制点的位置匹配的，所以每帧都要算，不是常数。
- C 段的数字取自 3.12 节上板回放的三段平均；单段数字见 `tests/test_host_cage.py` / `test_host_skel.py` 的子代理报告。
- 测试：`python -m pytest tests/test_host_rt.py tests/test_host_cage.py tests/test_host_skel.py tests/test_board_clip.py -q`。

**没做到 / 存疑：** 邻接表没有做跨帧增量（12 线程下约省 0.2 ms，不值得冒逐位风险）；`sru_cage_order` / `sru_cage_patches`
的 `buckets = 0` 表示默认 64（Python 会当成 1）；负的骨骼号 / 表情顶点号 C 报错，numpy 会按从尾部计的下标静默接受。
