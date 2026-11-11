# P1 环境准备记录

日期：2026-11-11  
机器：Windows，RTX 5080 Laptop 16GB（sm_120），CUDA 驱动 616.92

## 1. Blender

- 版本：**Blender 4.5.16 LTS**（build 2026-11-10）
- 安装方式：官方 zip 解压，portable 模式，不写系统注册表。
- 路径：`D:\Tools\blender-4.5.16-windows-x64\blender.exe`
- 选择 4.5 LTS 而不是 5.x：MPFB 官方兼容 4.2–5.2，4.5 是长期支持版；5.3 刚发布，插件/渲染 API 风险高。版本已写入 `tools/env.lock.json`。

验证：

```bash
"D:/Tools/blender-4.5.16-windows-x64/blender.exe" --version
# Blender 4.5.16 LTS
```

## 2. MPFB

- 版本：**2.0.18**（2026-10-10）
- 来源：Blender Extensions 平台 `add-on-mpfb-v2.0.18.zip`
- 安装：`blender --command extension install-file -r user_default -e mpfb-v2.0.18.zip`
- 安装位置：`D:\Tools\blender-4.5.16-windows-x64\portable\extensions\user_default\mpfb`
- 用户数据：`...\portable\extensions\.user\user_default\mpfb\data`

## 3. 资产包

| 包 | 用途 | 来源 |
|---|---|---|
| `makehuman_system_assets` | eyes / eyebrows / teeth / tongue / skins | MakeHuman Community，CC0 |
| `faceunits01` | 52 个 ARKit 表情形变 | MakeHuman Community，CC0 |
| `visemes01` | Microsoft 口型（备用） | MakeHuman Community，CC0 |
| `visemes02` | Meta/Oculus 口型（备用） | MakeHuman Community，CC0 |

安装方式：zip 解压到 MPFB 用户数据目录 `...\mpfb\data\`。

## 4. Python / PyTorch

- Python **3.12.13**（uv 管理）
- venv：`D:\Projects\NRU\.venv`
- PyTorch **2.11.0+cu128**，torchvision 0.26.0
- CUDA 可用，GPU：NVIDIA GeForce RTX 5080 Laptop GPU，capability 12.0
- 其他：numpy 2.5.4、scipy、scikit-image、tensorboard、tqdm、pyyaml、pytest、einops、pandas、matplotlib、pygame、imageio、imageio-ffmpeg

验证：

```bash
.venv/Scripts/python.exe tools/check_env.py
# "ok": true
```

## 5. 已知限制

- P3（Quartus）按用户要求跳过。
- 当前没有连接 iPad。A5 的 UDP 接收代码用本机模拟包验证；真实 iPad 的最终验收需要设备。
- 灰模没有头发/服装/睫毛，符合 3.3 节。
- 系统资产的眼睛材质使用 MakeHuman 的 brown 材质；若渲染出来虹膜不够深，在场景脚本里替换为程序化材质。

## 6. 复现命令

```bash
# 环境自检
.venv/Scripts/python.exe tools/check_env.py

# 生成灰模场景
"D:/Tools/blender-4.5.16-windows-x64/blender.exe" -b -P blender/build_scene.py

# 渲染单帧
"D:/Tools/blender-4.5.16-windows-x64/blender.exe" -b assets/grey_model.blend \
  -P blender/render_frame.py -- --motion-json '{"head_yaw":0.4}' --out tmp/frame.png
```
