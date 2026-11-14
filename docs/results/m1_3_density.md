# M1.3 密度与位宽实验（最终）

## 一句话结论

> **M1.8（2026-11-14）**：可见性一级已改为微面元填充，本文数字是**点采样方式**下的历史结果；新数字见
> `docs/results/m1_8_microquad_golden.md`。


采用自适应逐子片拆分（按层级向量化）+ 局部原点位宽保证：K_CAP=4、DICER_REG_BITS=48、
SPLIT_MAX_DEPTH=8、rate 默认 1.0、密度方案 maxadj 安全系数 4。茶壶默认视角孔洞率
0.0666%（<0.1%，达标），spcp_x100=925（>800，未达标）；圆环孔洞率 0.1683%
（>0.1%，未达标），spcp_x100=862。寄存器位宽 ≤48 位，undersampled 0。
茶壶孔洞率达标但 spcp 超标，圆环两项均未达标；M1.3 保持「完成实验，验收未全过」。

## 运行命令

```bash
.venv/Scripts/python.exe -m pytest
# -> 46 passed (test_golden + test_density)

.venv/Scripts/python.exe -m sru.render --scene teapot --golden --rate 1.0 --out docs/images/m1_3_teapot.png
.venv/Scripts/python.exe -m sru.render --scene torus --golden --rate 1.0 --out docs/images/m1_3_torus.png
.venv/Scripts/python.exe -m sru.render --scene teapot --golden --rate 1.0 --eye 0.0 1.2 2.0 --out docs/images/m1_3_teapot_closeup.png
```

## 实测数字

- 茶壶默认视角（800×600，rate=1.0，独立参考 256 步）：孔洞率合计 0.0666%
  （覆盖 0.0357% + 深度 0.0309%），spcp_x100=925，子片 5073，采样 1167385，
  覆盖像素 126180，dicer_bits 48，bitwidth_splits 31，undersampled 0，耗时 1.0s。
- 圆环（800×600，rate=1.0，独立参考 64 步）：孔洞率合计 0.1683%
  （覆盖 0.0056% + 深度 0.1627%），spcp_x100=862，子片 17818，采样 2148706，
  覆盖像素 249139，dicer_bits 48，bitwidth_splits 7297，undersampled 0，耗时 3.5s。
- 茶壶特写（eye=(0,1.2,2.0)，rate=1.0）：孔洞率合计 34.47%
  （覆盖 18.69% + 深度 15.77%），spcp_x100=615，子片 7452，采样 1873736，
  覆盖像素 304209，dicer_bits 47，discarded 16，耗时 3.0s。
- 寄存器位宽：茶壶 48 位、圆环 48 位（≤ DICER_REG_BITS=48）。
- 确定性：两次运行逐字节一致；patch 顺序置换结果一致。

## 密度估计对比（茶壶，默认视角，rate=1.0）

| 方案 | 安全系数 | spcp_x100 | 孔洞率% | 子片数 |
|---|---|---|---|---|
| (i) maxadj | 3 | 696 | 0.1237 | 3491 |
| (i) maxadj | 4 | 925 | 0.0666 | 5073 |
| (ii) polyline | 1 | 518 | 0.6813 | 2885 |
| (ii) polyline | 2 | 1949 | 0.0404 | 9679 |
| (iii) bbox | 3 | 20914 | 2.40 | 35237 |
| (iii) min(maxadj×3, polyline×1) | — | 543 | 1.33 | 1076 |

选定 maxadj 安全系数 4：在孔洞率 <0.1% 下 spcp 最少（925）。

## 孔洞掩码图

![圆环孔洞掩码](../images/m1_3_torus_holes.png)

红色：覆盖孔洞（参考覆盖但 golden 未覆盖）；蓝色：深度孔洞（golden 深度比参考远 >0.1）。
圆环深度孔洞集中在外侧高曲率/轮廓区域（平均半径 273px，覆盖像素平均 205px），
对应 silhouette 处 point sampling 漏掉前表面、z-buffer 落到后表面的情况。

## 深度阈值说明

深度阈值 0.1 为视图空间距离，对应 Q16 深度量化步长 (1/65536) 的约 6500 倍，
远大于单像素内的深度量化噪声，但小于 silhouette 处前后表面间距（~1.0）。
该阈值对茶壶、圆环统一使用；若设为 0.2，茶壶孔洞率 0.086%、圆环 0.12%，差异不大，
说明孔洞主体为真实覆盖缺口而非阈值边界。

## 子片数与位宽

- 茶壶：5073 子片（面片设置次数），k 直方图 ku: [0,0,210,1059,3804]、kv: [0,0,134,696,4243]。
- 圆环：17818 子片，bitwidth_splits 7297（因位宽额外拆分）。
- 寄存器位宽严格上界 48 位（DICER_REG_BITS），max_bits 实测茶壶 48、圆环 48。

## 对关卡 G1 的意义

点采样（采样点直接写 z-buffer、不做点间填充）前提下，茶壶无法同时满足
spcp_x100 ≤ 800 与孔洞率 <0.1%：安全系数 3 时 spcp 696 但孔洞 0.124%；
安全系数 4 时孔洞 0.067% 但 spcp 925。2 的幂取整平均浪费约 30%（安全系数 3.3 与 4.0
的 req 仅相差 1 个 2 的幂档位）。这为规范 9.1 第 6 条的备选（2–4 像素微面元 + 点间填充）
提供了支持：纯点采样在 silhouette 区域存在构造性孔洞，微面元填充可消除。

![茶壶](../images/m1_3_teapot.png)

![圆环](../images/m1_3_torus.png)

![茶壶特写](../images/m1_3_teapot_closeup.png)
