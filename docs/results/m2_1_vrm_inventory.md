# M2.1 VRM 清点报告

来源：`D:\Projects\deepseek-chan-vrm\DeepSeek-chan.vrm`（CC BY-NC-SA 4.0，不入仓库）

## 1. 总览

| 项 | 数值 |
|---|---:|
| 节点数 | 295 |
| mesh 数 | 66 |
| primitive 数 | 73 |
| 三角面总数 | 92344 |
| 顶点总数（primitive 顶点，含重复） | 63544 |
| 材质数 | 10 |
| 贴图数 | 8 |
| 蒙皮数 | 1 |
| 关节数（主蒙皮） | 229 |
| 表情数（preset） | 18 |
| 表情数（custom） | 23 |
| 表情总数 | 41 |
| 摇摆骨骼链数 | 40 |
| 碰撞体数 | 11 |
| 碰撞体组数 | 4 |

preset 表情名：aa, angry, blink, blinkLeft, blinkRight, ee, happy, ih, lookDown, lookLeft, lookRight, lookUp, neutral, oh, ou, relaxed, sad, surprised

custom 表情名：detail_aa, detail_angry_eye, detail_angry_mouth, detail_blink, detail_blink_L, detail_blink_R, detail_brow_angry, detail_brow_happy, detail_brow_relaxed, detail_brow_sad, detail_brow_surprised, detail_ee, detail_happy_eye, detail_happy_mouth, detail_ih, detail_oh, detail_ou, detail_relaxed_eye, detail_relaxed_mouth, detail_sad_eye, detail_sad_mouth, detail_surprised_eye, detail_surprised_mouth

## 2. 逐 primitive 表

| mesh/节点 | prim | 三角面 | 顶点 | 材质 | alphaMode | doubleSided | 基色贴图 | 带 alpha | 形态键数 | 受影响骨骼数 |
|---|---:|---:|---:|---|---|---|---|---|---:|---:|
| Body / body_00001.001 | 0 | 24845 | 16600 | Material_upper_body | OPAQUE | True | 4096x4096 | 否 | 0 | 15 |
| Body / body_00001.001 | 1 | 3311 | 1980 | Material_lower_body | OPAQUE | True | 4096x4096 | 否 | 0 | 9 |
| Body / body_00001.001 | 2 | 160 | 102 | Material_accessories | OPAQUE | True | 4096x4096 | 否 | 0 | 2 |
| Body / body_00001.001 | 3 | 2311 | 1488 | Material_skin_unified | OPAQUE | True | 4096x4096 | 否 | 0 | 45 |
| Hair / head_00013 | 0 | 5965 | 3783 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 1 |
| Head / head_00001.002 | 0 | 14883 | 9082 | Material_head.001 | OPAQUE | True | 4096x4096 | 否 | 27 | 1 |
| Head / head_00001.002 | 1 | 725 | 475 | DeepSeek_Mouth_Inner | OPAQUE | True | - | - | 27 | 1 |
| Head / head_00001.002 | 2 | 192 | 144 | DeepSeek_Mouth_Teeth | OPAQUE | True | - | - | 27 | 1 |
| Head / head_00001.002 | 3 | 324 | 972 | DeepSeek_Mouth_Tongue | OPAQUE | True | 1024x1024 | 否 | 27 | 1 |
| Head / head_00001.002 | 4 | 525 | 1575 | DeepSeek_Mouth_LipSkin | OPAQUE | True | 1024x1024 | 否 | 27 | 1 |
| Spring_01_hair_00002 / head_00002 | 0 | 3729 | 2798 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 13 |
| Spring_02_hair_00003 / head_00003 | 0 | 1093 | 861 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 5 |
| Spring_03_hair_00007 / head_00007 | 0 | 924 | 754 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 7 |
| Spring_04_hair_00008 / head_00008 | 0 | 921 | 741 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 7 |
| Spring_05_hair_00009 / head_00009 | 0 | 368 | 294 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_06_hair_00010 / head_00010 | 0 | 365 | 284 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_07_hair_00012 / head_00012 | 0 | 312 | 212 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 2 |
| Spring_08_hair_00017 / head_00017 | 0 | 209 | 156 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 5 |
| Spring_09_hair_00018 / head_00018 | 0 | 204 | 143 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 5 |
| Spring_10_hair_00019 / head_00019 | 0 | 183 | 149 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_11_hair_00020 / head_00020 | 0 | 179 | 146 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_12_hair_00021 / head_00021 | 0 | 174 | 138 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_13_hair_00025 / head_00025 | 0 | 164 | 131 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 4 |
| Spring_14_hair_00026 / head_00026 | 0 | 164 | 131 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 4 |
| Spring_15_hair_00027 / head_00027 | 0 | 154 | 127 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_16_hair_00028 / head_00028 | 0 | 150 | 127 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_17_hair_00029 / head_00029 | 0 | 148 | 116 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_18_hair_00030 / head_00030 | 0 | 146 | 120 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_19_hair_00031 / head_00031 | 0 | 144 | 115 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 5 |
| Spring_20_hair_00034 / head_00034 | 0 | 136 | 109 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 4 |
| Spring_21_hair_00036 / head_00036 | 0 | 132 | 114 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_22_hair_00037 / head_00037 | 0 | 128 | 98 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_23_hair_00038 / head_00038 | 0 | 126 | 86 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_24_hair_00039 / head_00039 | 0 | 126 | 86 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_25_hair_00040 / head_00040 | 0 | 123 | 107 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_26_hair_00041 / head_00041 | 0 | 120 | 95 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_27_hair_00042 / head_00042 | 0 | 116 | 92 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 2 |
| Spring_28_hair_00043 / head_00043 | 0 | 116 | 92 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_29_hair_00044 / head_00044 | 0 | 114 | 94 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_30_hair_00045 / head_00045 | 0 | 112 | 86 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_31_hair_00046 / head_00046 | 0 | 1673 | 1249 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 5 |
| Spring_32_hair_00047 / head_00047 | 0 | 112 | 86 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 6 |
| Spring_33_hair_00048 / head_00048 | 0 | 104 | 83 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_34_hair_00049 / head_00049 | 0 | 104 | 83 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_35_hair_00050 / head_00050 | 0 | 112 | 117 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 5 |
| Spring_36_hair_00051 / head_00051 | 0 | 100 | 80 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 2 |
| Spring_37_hair_00052 / head_00052 | 0 | 100 | 77 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_38_hair_00053 / head_00053 | 0 | 100 | 80 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 2 |
| Spring_39_hair_00054 / head_00054 | 0 | 98 | 79 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_40_hair_00057 / head_00057 | 0 | 1534 | 1161 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 9 |
| Spring_41_hair_00058 / head_00058 | 0 | 92 | 71 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 2 |
| Spring_42_hair_00059 / head_00059 | 0 | 92 | 71 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 6 |
| Spring_43_hair_00060 / head_00060 | 0 | 85 | 69 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_44_hair_00061 / head_00061 | 0 | 81 | 66 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_46_hair_00063 / head_00063 | 0 | 70 | 90 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 4 |
| Spring_47_hair_00064 / head_00064 | 0 | 68 | 61 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 4 |
| Spring_48_hair_00065 / head_00065 | 0 | 68 | 72 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 6 |
| Spring_49_hair_00066 / head_00066 | 0 | 64 | 51 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 2 |
| Spring_50_hair_00067 / head_00067 | 0 | 64 | 53 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 2 |
| Spring_51_hair_00068 / head_00068 | 0 | 1338 | 991 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 5 |
| Spring_52_hair_00069 / head_00069 | 0 | 62 | 66 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 4 |
| Spring_53_hair_00070 / head_00070 | 0 | 57 | 46 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 1 |
| Spring_54_hair_00071 / head_00071 | 0 | 47 | 47 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 2 |
| Spring_55_hair_00074 / head_00074 | 0 | 42 | 30 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 2 |
| Spring_56_hair_00079 / head_00079 | 0 | 1239 | 938 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 5 |
| Spring_57_hair_00081 / head_00081 | 0 | 8 | 10 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_58_hair_00083 / head_00083 | 0 | 1134 | 994 | Material_hair | OPAQUE | True | 4096x4096 | 否 | 0 | 5 |
| Spring_59_skirt / body_00002.002 | 0 | 13388 | 8541 | Material_lower_body | OPAQUE | True | 4096x4096 | 否 | 0 | 39 |
| Spring_60_whale_tail / body_00004.002 | 0 | 3031 | 1674 | Material_lower_body | OPAQUE | True | 4096x4096 | 否 | 0 | 6 |
| Spring_61_ribbon_left_loop / body_00014.002 | 0 | 504 | 286 | Material_accessories | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_62_ribbon_right_loop / body_00016.002 | 0 | 504 | 289 | Material_accessories | OPAQUE | True | 4096x4096 | 否 | 0 | 3 |
| Spring_63_ribbon_left_tail / body_00017.002 | 0 | 978 | 566 | Material_accessories | OPAQUE | True | 4096x4096 | 否 | 0 | 4 |
| Spring_64_ribbon_right_tail / body_00018.002 | 0 | 970 | 564 | Material_accessories | OPAQUE | True | 4096x4096 | 否 | 0 | 4 |

## 3. 逐材质表（MToon）

| # | 名称 | alphaMode | doubleSided | baseColorFactor | shadeColorFactor | shadingShift | shadingToony | outlineMode | outlineWidth | rimMix | uvAnimScroll |
|---:|---|---|---|---|---|---|---:|---|---:|---:|---|
| 0 | Material_upper_body | OPAQUE | True | [0.8, 0.8, 0.8, 1.0] | [0.512, 0.512, 0.512] | 0 | 0.8999999761581421 | none | 0 | 0 | 0,0 |
| 1 | Material_lower_body | OPAQUE | True | [0.8, 0.8, 0.8, 1.0] | [0.512, 0.512, 0.512] | 0 | 0.8999999761581421 | none | 0 | 0 | 0,0 |
| 2 | Material_accessories | OPAQUE | True | [1.0, 1.0, 1.0, 1.0] | [0.64, 0.64, 0.64] | 0 | 0.8999999761581421 | none | 0 | 0 | 0,0 |
| 3 | Material_skin_unified | OPAQUE | True | [1.0, 1.0, 1.0, 1.0] | [0.64, 0.64, 0.64] | 0 | 0.8999999761581421 | none | 0 | 0 | 0,0 |
| 4 | Material_hair | OPAQUE | True | [1.0, 1.0, 1.0, 1.0] | [0.64, 0.64, 0.64] | 0 | 0.8999999761581421 | none | 0 | 0 | 0,0 |
| 5 | Material_head.001 | OPAQUE | True | [1.0, 1.0, 1.0, 1.0] | [0.64, 0.64, 0.64] | 0 | 0.8999999761581421 | none | 0 | 0 | 0,0 |
| 6 | DeepSeek_Mouth_Inner | OPAQUE | True | [0.27, 0.037, 0.037, 1.0] | [0.173, 0.024, 0.024] | 0 | 0.8999999761581421 | none | 0 | 0 | 0,0 |
| 7 | DeepSeek_Mouth_Teeth | OPAQUE | True | [0.96, 0.92, 0.86, 1.0] | [0.614, 0.589, 0.55] | 0 | 0.8999999761581421 | none | 0 | 0 | 0,0 |
| 8 | DeepSeek_Mouth_Tongue | OPAQUE | True | [0.93, 0.38, 0.33, 1.0] | [0.595, 0.243, 0.211] | 0 | 0.8999999761581421 | none | 0 | 0 | 0,0 |
| 9 | DeepSeek_Mouth_LipSkin | OPAQUE | True | [1.0, 1.0, 1.0, 1.0] | [0.64, 0.64, 0.64] | 0 | 0.8999999761581421 | none | 0 | 0 | 0,0 |

## 4. 逐表情表

| 名称 | 类型 | isBinary | 绑定 mesh 节点 | 形态键索引 | 影响顶点数 |
|---|---|---|---|---|---:|
| aa | preset | False | Head | [0] | 12248 |
| angry | preset | False | Head | [3, 8, 15] | 12248 |
| blink | preset | False | Head | [1] | 12248 |
| blinkLeft | preset | False | Head | [12] | 12248 |
| blinkRight | preset | False | Head | [13] | 12248 |
| ee | preset | False | Head | [21] | 12248 |
| happy | preset | False | Head | [2, 7, 14] | 12248 |
| ih | preset | False | Head | [19] | 12248 |
| lookDown | preset | False | Head | [26] | 12248 |
| lookLeft | preset | False | Head | [23] | 12248 |
| lookRight | preset | False | Head | [24] | 12248 |
| lookUp | preset | False | Head | [25] | 12248 |
| neutral | preset | False | - | [] | 0 |
| oh | preset | False | Head | [22] | 12248 |
| ou | preset | False | Head | [20] | 12248 |
| relaxed | preset | False | Head | [5, 10, 17] | 12248 |
| sad | preset | False | Head | [4, 9, 16] | 12248 |
| surprised | preset | False | Head | [6, 11, 18] | 12248 |
| detail_aa | custom | False | Head | [0] | 12248 |
| detail_angry_eye | custom | False | Head | [8] | 12248 |
| detail_angry_mouth | custom | False | Head | [15] | 12248 |
| detail_blink | custom | False | Head | [1] | 12248 |
| detail_blink_L | custom | False | Head | [12] | 12248 |
| detail_blink_R | custom | False | Head | [13] | 12248 |
| detail_brow_angry | custom | False | Head | [3] | 12248 |
| detail_brow_happy | custom | False | Head | [2] | 12248 |
| detail_brow_relaxed | custom | False | Head | [5] | 12248 |
| detail_brow_sad | custom | False | Head | [4] | 12248 |
| detail_brow_surprised | custom | False | Head | [6] | 12248 |
| detail_ee | custom | False | Head | [21] | 12248 |
| detail_happy_eye | custom | False | Head | [7] | 12248 |
| detail_happy_mouth | custom | False | Head | [14] | 12248 |
| detail_ih | custom | False | Head | [19] | 12248 |
| detail_oh | custom | False | Head | [22] | 12248 |
| detail_ou | custom | False | Head | [20] | 12248 |
| detail_relaxed_eye | custom | False | Head | [10] | 12248 |
| detail_relaxed_mouth | custom | False | Head | [17] | 12248 |
| detail_sad_eye | custom | False | Head | [9] | 12248 |
| detail_sad_mouth | custom | False | Head | [16] | 12248 |
| detail_surprised_eye | custom | False | Head | [11] | 12248 |
| detail_surprised_mouth | custom | False | Head | [18] | 12248 |

## 5. 按部件分组（M2.3 面片预算依据）

| 部件 | primitive 数 | 三角面 | 顶点 | 包围盒 (x,y,z 尺寸) | 双面 | alphaMode | 边界边 | 非流形边 | 连通分量 | 顶点数(焊接后) |
|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| 衣服-上身 (prims=1) | 1 | 24845 | 16600 | 1.222, 0.347, 0.287 | True | OPAQUE | 2116 | 112 | 30 | 13331 |
| 衣服-下身/裙 (prims=1) | 1 | 3311 | 1980 | 0.302, 1.008, 0.221 | True | OPAQUE | 229 | 0 | 7 | 1773 |
| 配饰 (prims=1) | 1 | 160 | 102 | 0.044, 0.050, 0.052 | True | OPAQUE | 30 | 0 | 1 | 95 |
| 身体皮肤 (prims=1) | 1 | 2311 | 1488 | 1.518, 0.423, 0.249 | True | OPAQUE | 295 | 0 | 14 | 1302 |
| 头发-主发块 (prims=1) | 1 | 5965 | 3783 | 0.302, 0.216, 0.279 | True | OPAQUE | 949 | 10 | 3 | 3432 |
| 脸 (面部皮肤) (prims=1) | 1 | 14883 | 9082 | 0.405, 0.274, 0.181 | True | OPAQUE | 1108 | 8 | 19 | 8000 |
| 口内 (prims=4) | 4 | 1766 | 3166 | 0.057, 0.042, 0.061 | True | OPAQUE | 144 | 4 | 4 | 957 |

注：头发摇摆束共 **57 条独立 mesh**（`Spring_01..Spring_58` 中的 hair mesh；另有 1 个主发块 `Hair`）。57 条合计 19728 三角面、14193 个顶点。上一版这里写「0 条」是错的：清点时把 hair spring 并进了主发块，M2.3 的 `build_unit_set` 按 `Spring_*_hair_*` 节点名重新分出了 57 个单元。

## 6. 与计划书/查看器数字的核对

| 项目 | 计划书/查看器 | 本脚本读到 | 结论 |
|---|---|---|---|
| 三角面 | 约 9.2 万 | 92344 | 一致（92344 ≈ 9.2 万） |
| 网格 (mesh) 数 | 66（查看器） | 66 mesh / 66 个带 mesh 的节点 | 一致：查看器按 node/mesh 对象计数 = 66 |
| primitive 数 | 未明确 | 73 | 查看器的 66 是 mesh 对象数，primitive 数是 73（body/head 各自含多个 material primitive） |
| 表情数 | 41 | 41 (18 preset + 23 custom) | 一致 |
| 摇摆骨骼链 | 40 | 40 | 一致 |
| 碰撞体 | 11 | 11 | 一致 |
| 材质 | MToon | 10 个，alphaMode 全部 OPAQUE | 无 MASK/BLEND；alpha 仅贴图内 alpha |

### 发现的计划书/文档问题

- 计划书写「约 9.2 万三角面」，实测 92344，一致。
- M2.1 验收写「66 个网格」：VRM 的 `meshes` 数组也是 66，且每个 mesh 对应一个带 mesh 的 node（66 个 Mesh 对象），three.js 里 `scene.traverse` 计到的 Mesh 对象数为 66。primitive 数（按材质拆分）为 73，不能与 66 混用。
- 计划书硬件表写「40 条摇摆骨骼链」，模型实际 40 条 spring，一致。
- 模型所有材质 alphaMode 为 OPAQUE，贴图 alpha 仅部分 PNG 含非平凡 alpha；带 alpha 的部件在 M2.5 需单独处理。
- morph target 仅含 POSITION 增量，无 NORMAL 增量（135 个 target sets 全部只有 POSITION）。

## 7. M2.3/M2.4 参考信息

- 控制点数量待 M2.3 四边化后确定；本清点提供各部件三角面数与流形性。
- 包围盒尺寸单位为 glTF 米制（模型约 1.5m 高）。
