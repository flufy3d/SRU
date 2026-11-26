# tools/

可重复运行的构建 / 验收工具。这里的东西不是运行时依赖：`sru/` 不 import `tools/`，
工具可以 import `sru`。

## 怎么跑

从仓库根目录运行（两种写法等价）：

```bash
python -m tools.evaluate_bake --shots upper
python tools/evaluate_bake.py --shots upper
```

- 每个工具文件顶部把仓库根目录插进 `sys.path`（`REPO = Path(__file__).resolve().parents[1]`，
  `tools/cage/*` 用 `parents[2]`），所以两种写法都能 import `sru` 与其它工具。
- 工具之间一律用包导入：`from tools import evaluate_bake as E`、
  `from tools.cage import rd as RD`。`tools/` 与 `tools/cage/` 都有 `__init__.py`，
  不用 `sys.path` 拼接 `scripts/`（`scripts/` 已删除）。
- 库内命令入口只有四个，直接 `python -m`：`sru.asset.compile`、`sru.asset.pack`、
  `sru.cli.render`、`sru.rig.ipad`。

## 输出

默认输出写到 `tmp/` 下按工具名分的子目录（`tmp/evaluate_bake/`、`tmp/render_clip/`、
`tmp/cage/` 等），不再往 `docs/images/` 写。输入资产、笼、拟合目录仍在 `tmp/` 下
（例如 `tmp/cage_mix/m262_shoe`、`tmp/fit_mix/m262_shoe`），工具不会往那里写新文件。

## 清单

| 工具 | 做什么 |
|---|---|
| `evaluate_bake.py` | M2.5 三镜头烘焙验收（IoU / 类别 / 深度 / 颜色 / 孔洞） |
| `evaluate_asset.py` | 整套镜头 + 环绕 + 色点评估；`--judge` 判定已有评估 JSON |
| `evaluate_obj.py` | 通用 OBJ 资产评估（Spot 流程） |
| `compile_obj.py` | 通用 OBJ → `.sru` |
| `check_rig.py` | 表情/蒙皮转移验收（40/40） |
| `check_dims.py` | 18 维 Motion State 响应；兼作片段/孔洞的参考光栅 |
| `check_spring.py` | 摇摆骨骼验收 |
| `render_clip.py` | 片段离线渲染（可选含光照/阴影） |
| `check_motion_holes.py` | 运动孔洞与公共边接缝 |
| `wireframe.py` | 线框对照（原网格 / 面片 / 控制笼） |
| `render_review.py` | 七机位最终画面对比 + 放大细节页（需要查看器截图） |
| `make_shade_asset.py` | 正式资产 + MToon 材质表 |
| `fake_ipad.py` | 模拟 iPad 面捕发送端 |
| `capture_server.py` | 查看器 capture 接收端 |
| `export_motion_clip.py` | 片段导出给查看器 |
| `inventory_vrm.py` | VRM 清点 |
| `rtl_sim.py` | RTL 仿真入口：导出向量 → vlog 编译 → vsim 仿真 → 逐位比较（Questa 串行） |
| `board_run.py` | 上板运行包：`export` 把核心仿真用例打包，`run` 经主机工具回放并逐位比较帧（见 docs/board.md 3.10） |
| `cage/` | 从 VRM 重建控制笼（`build.py` 主入口，`rd.py` / `components.py` / `alloc.py` / `audit.py`） |
