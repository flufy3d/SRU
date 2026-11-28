#!/usr/bin/env python
"""渲染核心 `sru_core` 的整帧仿真用例。

测试平台 `tb_core`（`rtl/tb/top/tb_core.sv`）只通过核心的端口说话：寄存器口由 `op`
向量驱动，A / B 两路各一个 512 位存储模型。A 路在仿真开始时按 `mem` 流预装「主机
写好的内容」（资产映像 + 这一帧的根面片表），B 路不预装。一帧的流程：

    经寄存器口写两组查找表、着色器的五张表、相机、开关、各基址、着色器配置
    → 写 CTRL[0] 启动 → 轮询 STATUS 等完成（要求 done=1、8 个粘滞错误位全 0）
    → 读统计（打印 TB_STAT）→ 把 A 路模型里帧缓冲的 30000 个字导出 `frame` 流。

七个用例（另有一个读出延迟验收用例）：

- `core_upper_n600`：正式资产胸像机位前 600 个面片（位移 / 属主复制 / 缝合 / 颜色 /
  Hi-Z 全开），`LANES = 1`。期望帧与 `frame_e2e_upper --n 600` 的 `fb` 流逐位相同：
  直接调用 `cases_frame_e2e._frame_e2e_export`，取它的 `in` 流做根面片表、`img` 流做
  资产映像、`fb` 流做期望帧，所以两边是同一份金模型（不多算、不复制）。
- `core_upper_n600_l2` / `core_upper_n600_l4`：同上，`LANES = 2` / `4`。
- `core_teapot`：茶壶 800×600 整帧（缝合开、Hi-Z 开、位移 / 属主复制 / 颜色关），
  `LANES = 1`。茶壶没有资产贴图与材质，期望帧的来历见 `_teapot_scene` 的注释与
  `docs/board.md` 3.8 节：单一材质（一行中性 MToon 参数，所有面片指向它）+ 查看器
  灯光（`shade.viewer_lights`，与 frame_e2e 同一组世界空间灯光常数），G-buffer 的
  低 16 位按 `sru_shade` 的固定行为当 RGB565 解。
- `core_teapot_l2` / `core_teapot_l4`：同上，`LANES = 2` / `4`。
- `core_two_frames`：茶壶前 8 个面片、两个不同机位连续两帧；第二帧换帧缓冲基址、
  换机位（换视图空间控制点，所以换一张根面片表），核对两帧都对、第二帧不受第一帧
  残留影响、统计每帧重新计。
- `core_teapot_l4_slow`：同 `core_teapot_l4`，但 B 路读延迟固定 80 拍（`+rlat=80`），
  用来验收读出拍数基本不随 DDR 读延迟变化。默认 5–40 拍随机的用例不变。

其中 `_l2` / `_l4` 是 2 路 / 4 路，其余 1 路。
正式资产不在（`tmp/m41_shade.sru`）时 `core_upper_*` 报明确的错误（与
`gbuf_disp_*` / `frame_e2e_*` 的跳过方式相同）；茶壶与两帧用例不依赖资产。

跑法：

    python -m tools.rtl_sim core_upper_n600      --seed 1 --bp 50
    python -m tools.rtl_sim core_teapot          --seed 7 --bp 0
    python -m tools.rtl_sim core_teapot_l4       --seed 23 --bp 80
    python -m tools.rtl_sim core_two_frames      --seed 1 --bp 50
"""

from __future__ import annotations

import numpy as np

from sru.board import coreregs, patchrec
from tools.rtl.cases import CASES, Case, Stream
from tools.rtl.cases_frame_e2e import _frame_e2e_export
from tools.rtl.cases_frame_writer import _pack_words
from tools.rtl.cases_shade import ASSET_BG, _pack_mat_row
from tools.rtl.vec import Field

WIDTH, HEIGHT = 800, 600
FRAME_WORDS = (WIDTH // 16) * HEIGHT          # 30000
NPIX = WIDTH * HEIGHT

# A 路各区的字地址（用例自己定，写进对应的寄存器）。
GBUF_BASE = 0x000_4000                        # B 路 G-buffer 载荷区
FB_BASE = 0x040_0000                          # 第一帧的帧缓冲
FB_BASE2 = 0x080_0000                         # core_two_frames 的第二帧
TEAPOT_PATCH_BASE = 0x000_1000                # 茶壶用例的根面片表
TEAPOT_PATCH_BASE2 = 0x000_2000               # 第二帧的表（不同机位、不同控制点）

# --------------------------------------------------------------------------- op 向量
OP_WRITE = 0
OP_READ = 1
OP_WAIT = 2
OP_DELAY = 3
OP_DUMP = 4
OP_PRINT = 5

OP_FIELDS = [
    Field("op", 3, False),
    Field("addr", 10, False),
    Field("wdata", 32, False),
    Field("exp", 32, False),
    Field("mask", 32, False),
]

MEM_FIELDS = [Field("addr", 32, False), Field("data", 512, False)]
FRAME_FIELDS = [Field("addr", 25, False), Field("data", 512, False)]

OP_SOURCE = ("tools.rtl.cases_core.Ops（写 / 读并比较 / 等完成 / 延时 / 导出帧缓冲 / "
             "打印统计）")
MEM_SOURCE = ("主机写进 A 路 DDR 的内容：资产映像（sru.asset.ddrimage.build_image）与"
              "根面片表（sru.board.patchrec.pack）")
FRAME_SOURCE = "把 A 路存储模型里帧缓冲的 30000 个字原样导出（地址 + 512 位数据）"


class Ops:
    """寄存器口操作序列（记录字段见 OP_FIELDS）。"""

    def __init__(self) -> None:
        self.rows: list[tuple[int, int, int, int, int]] = []
        self.frames = 0

    def _add(self, op: int, addr: int, wdata: int = 0, exp: int = 0,
             mask: int = 0) -> None:
        if not 0 <= addr < 1024:
            raise ValueError(f"寄存器字地址 {addr:#x} 超出 10 位")
        self.rows.append((op, int(addr), int(wdata) & 0xFFFFFFFF,
                          int(exp) & 0xFFFFFFFF, int(mask) & 0xFFFFFFFF))

    def write(self, name: str, value: int) -> None:
        self._add(OP_WRITE, coreregs.addr(name), value)

    def write_bits(self, name: str, field: str, value: int) -> None:
        """按位域拼一个寄存器值（其余位 0）再写。"""
        self.write(name, coreregs.bits(name, field, value))

    def read(self, name: str, value: int = 0, mask: int = 0xFFFFFFFF) -> None:
        self._add(OP_READ, coreregs.addr(name), 0, value, mask)

    def read_any(self, name: str) -> None:
        """读但不比对（时序相关的寄存器 / 统计）。"""
        self._add(OP_READ, coreregs.addr(name), 0, 0, 0)

    def wait(self, timeout: int = 40_000_000) -> None:
        self._add(OP_WAIT, 0, timeout)

    def delay(self, cycles: int) -> None:
        self._add(OP_DELAY, 0, cycles)

    def dump(self) -> None:
        self._add(OP_DUMP, 0)
        self.frames += 1

    def print_stat(self) -> None:
        self._add(OP_PRINT, 0)

    def columns(self) -> dict:
        return {
            "op": np.array([r[0] for r in self.rows], dtype=np.int64),
            "addr": np.array([r[1] for r in self.rows], dtype=np.int64),
            "wdata": np.array([r[2] for r in self.rows], dtype=np.int64),
            "exp": np.array([r[3] for r in self.rows], dtype=np.int64),
            "mask": np.array([r[4] for r in self.rows], dtype=np.int64),
        }


# --------------------------------------------------------------------------- 表写入

def _table_rows(name: str, values) -> None:
    """检查表项的条数与位宽。"""
    rows = coreregs.TABLE_ROWS[name]
    bits = coreregs.TABLE_BITS[name]
    arr = np.asarray(values, dtype=object).reshape(-1)
    if arr.size != rows:
        raise ValueError(f"表 {name} 有 {arr.size} 项，应为 {rows}")
    for v in arr:
        if int(v) < 0 or int(v) >= (1 << bits):
            raise ValueError(f"表 {name} 的项 {v} 超出 {bits} 位")


def _write_tables(ops: Ops, tables: dict, order: tuple) -> None:
    """按顺序把每张表写进 `TBL_SEL` / `TBL_ADDR` / `TBL_WDATA0..7` / `TBL_WE`。"""
    for name in order:
        values = tables[name]
        _table_rows(name, values)
        bits = coreregs.TABLE_BITS[name]
        words = (bits + 31) // 32
        if name not in coreregs.TABLE_SEL:
            raise ValueError(f"未知的表 {name}")
        ops.write("TBL_SEL", coreregs.TABLE_SEL[name])
        for i, v in enumerate(np.asarray(values, dtype=object).reshape(-1)):
            ops.write("TBL_ADDR", i)
            iv = int(v)
            for k in range(words):
                ops.write(f"TBL_WDATA{k}", (iv >> (32 * k)) & 0xFFFFFFFF)
            ops.write("TBL_WE", 1)


# --------------------------------------------------------------------------- 内存映像

def _mem_records(regions: list[tuple[int, bytes]]) -> tuple[list[int], list[int]]:
    """`[(起始字地址, 字节)]` → 预装记录（地址 + 512 位字）。"""
    addrs: list[int] = []
    data: list[int] = []
    for base, raw in regions:
        if len(raw) % 64:
            raise ValueError(f"映像字节数 {len(raw)} 不是 64 的倍数")
        for off in range(0, len(raw), 64):
            addrs.append(base + off // 64)
            data.append(int.from_bytes(raw[off:off + 64], "little"))
    return addrs, data


def _patch_table_bytes(cols: dict) -> bytes:
    """从 `in` 流的列（pid / eid0..3 / flip / count0..3 / p_a_b_c）拼根面片表。"""
    n = len(np.asarray(cols["pid"]).reshape(-1))
    pids = np.asarray(cols["pid"], dtype=np.int64)
    eids = np.stack([np.asarray(cols[f"eid{s}"], dtype=np.int64) for s in range(4)],
                    axis=1)
    flips = np.asarray(cols["flip"], dtype=np.int64)
    counts = np.stack([np.asarray(cols[f"count{s}"], dtype=np.int64)
                       for s in range(4)], axis=1)
    ctrl = np.stack([np.asarray(cols[f"p_{a}_{b}_{c}"], dtype=np.int64)
                     for a in range(4) for b in range(4) for c in range(3)],
                    axis=1).reshape(n, 4, 4, 3)
    return patchrec.pack(pids, eids, flips, counts, ctrl)


def _regions_of_image(base: int, words) -> tuple[int, bytes]:
    raw = b"".join(int(v).to_bytes(64, "little") for v in words)
    return base, raw


# --------------------------------------------------------------------------- 一帧的寄存器序列

def _camera_regs(ops: Ops, cam: dict) -> None:
    for name, key in (("CAM_FOCAL", "focal"), ("CAM_NEAR16_CTRL", "near16_ctrl"),
                      ("CAM_NEAR16", "near16"), ("CAM_WIDTH", "width"),
                      ("CAM_HEIGHT", "height"), ("CFG_G_Q4", "g_q4")):
        ops.write(name, int(cam[key]))
        ops.read(name, int(cam[key]) & ((1 << coreregs.reg(name).fields[0].width) - 1))
    ops.write_bits("CFG_SWITCH", "bspline", int(cam["bspline"]))


def _switch(ops: Ops, *, bspline: int, hiz: int, stitch: int, disp: int,
            owner: int, color: int) -> None:
    value = (coreregs.bits("CFG_SWITCH", "bspline", bspline)
             | coreregs.bits("CFG_SWITCH", "hiz_en", hiz)
             | coreregs.bits("CFG_SWITCH", "stitch_en", stitch)
             | coreregs.bits("CFG_SWITCH", "disp_en", disp)
             | coreregs.bits("CFG_SWITCH", "owner_en", owner)
             | coreregs.bits("CFG_SWITCH", "color_en", color))
    ops.write("CFG_SWITCH", value)
    ops.read("CFG_SWITCH", value, mask=0x3F)


def _shade_config(ops: Ops, scfg: dict) -> None:
    """着色器配置：写若干个 32 位寄存器并读回。"""
    light_dir = 0
    for i in range(3):
        for k, a in enumerate("xyz"):
            light_dir |= (int(scfg[f"l{i}{a}"]) & 0xFFFF) << (16 * (3 * i + k))
    light_w = 0
    for i in range(3):
        for c in range(3):
            light_w |= (int(scfg[f"w_{i}_{c}"]) & ((1 << 21) - 1)) << (21 * (3 * i + c))
    hemi_dir = ((int(scfg["hx"]) & 0xFFFF)
                | ((int(scfg["hy"]) & 0xFFFF) << 16)
                | ((int(scfg["hz"]) & 0xFFFF) << 32))
    hemi_sky = ((int(scfg["sky_r"]) & ((1 << 21) - 1))
                | ((int(scfg["sky_g"]) & ((1 << 21) - 1)) << 21)
                | ((int(scfg["sky_b"]) & ((1 << 21) - 1)) << 42))
    hemi_gnd = ((int(scfg["gnd_r"]) & ((1 << 21) - 1))
                | ((int(scfg["gnd_g"]) & ((1 << 21) - 1)) << 21)
                | ((int(scfg["gnd_b"]) & ((1 << 21) - 1)) << 42))
    words = {
        "light_dir": (light_dir, 144, 5),
        "light_w": (light_w, 189, 6),
        "hemi_dir": (hemi_dir, 48, 2),
        "hemi_sky": (hemi_sky, 63, 2),
        "hemi_gnd": (hemi_gnd, 63, 2),
    }
    for group, (value, bits, nwords) in words.items():
        if value >= (1 << bits):
            raise ValueError(f"{group} = {value:#x} 超出 {bits} 位")
        for k in range(nwords):
            name = {"light_dir": "LIGHT_DIR", "light_w": "LIGHT_W",
                    "hemi_dir": "HEMI_DIR", "hemi_sky": "HEMI_SKY",
                    "hemi_gnd": "HEMI_GROUND"}[group] + str(k)
            w = (value >> (32 * k)) & 0xFFFFFFFF
            ops.write(name, w)
            ops.read(name, w)
    ops.write("SHADE_INV2F", int(scfg["inv2f"]))
    ops.read("SHADE_INV2F", int(scfg["inv2f"]) & 0xFFFF)
    ops.write("SHADE_W", int(scfg["width"]))
    ops.write("SHADE_H", int(scfg["height"]))
    ops.write("SHADE_BG", int(scfg["bg"]))
    ops.write_bits("SHADE_UNLIT_EYES", "data", int(scfg["unlit_eyes"]))
    ops.read("SHADE_W", int(scfg["width"]) & 0x3FF)
    ops.read("SHADE_H", int(scfg["height"]) & 0x3FF)
    ops.read("SHADE_BG", int(scfg["bg"]) & 0xFF)
    ops.read("SHADE_UNLIT_EYES", int(scfg["unlit_eyes"]) & 1)


def _run_frame(ops: Ops, *, cam: dict, sw: dict, bases: dict, scfg: dict,
               patch_base: int, patch_count: int, fb_base: int) -> None:
    """一帧的参数、启动、等待完成、读统计、导出帧缓冲。"""
    _camera_regs(ops, cam)
    _switch(ops, **sw)
    for name, key in (("CFG_TEX_BASE", "tex_base"), ("CFG_DIR_WORDS", "dir_words"),
                      ("CFG_BND_BASE", "bnd_base"), ("CFG_GBUF_BASE", "gbuf_base")):
        ops.write(name, int(bases[key]))
        ops.read(name, int(bases[key]) & 0x01FF_FFFF)
    ops.write("PATCH_BASE", patch_base)
    ops.write("PATCH_COUNT", patch_count)
    ops.read("PATCH_BASE", patch_base & 0x01FF_FFFF)
    ops.read("PATCH_COUNT", patch_count & 0xFFFF)
    ops.write("FB_BASE", fb_base)
    ops.read("FB_BASE", fb_base & 0x01FF_FFFF)
    _shade_config(ops, scfg)

    ops.write("CTRL", 1 << coreregs.CTRL_START)
    ops.wait()
    # done = 1、busy = 0、8 个粘滞错误位全 0。
    ops.read("STATUS", 1 << coreregs.STATUS_DONE, mask=0xFFFF)
    for name in ("CLEAR_CYCLES", "RENDER_CYCLES", "SHADE_CYCLES", "FRAME_CYCLES",
                 "STAT_QUADS", "STAT_HIZ_CULLED", "STAT_SEAM_QUADS",
                 "STAT_UPD_DROPPED", "ST_TIE_READS", "ST_COLOR_LOADS",
                 "ST_COLOR_WAIT", "ST_OWNER_QUERIES", "ST_OWNER_EDGE",
                 "ST_OWNER_CORNER", "ST_OWNER_WAIT", "STAT_LANE0_QUADS",
                 "STAT_LANE1_QUADS", "STAT_LANE2_QUADS", "STAT_LANE3_QUADS",
                 "STAT_LANE0_FRAGS", "STAT_LANE1_FRAGS", "STAT_LANE2_FRAGS",
                 "STAT_LANE3_FRAGS", "A_RD_CMDS", "A_WR_CMDS", "B_RD_CMDS",
                 "B_WR_CMDS", "PF_DIAG0", "PF_DIAG1", "PF_DIAG2", "PF_DIAG3"):
        ops.read_any(name)
    ops.print_stat()
    ops.dump()


# --------------------------------------------------------------------------- 正式资产

def _upper_export(params: dict, lanes: int, camera: str = "upper", n_default: int = 600):
    """溟月某个机位的前 n 片（n = 0 为全部 16 128 片）：期望帧就是 frame_e2e_<机位> 的 fb 流。"""
    n = n_default
    if n_default > 0:
        label = f"core_{camera}_n{n}" + ("" if lanes == 1 else f"_l{lanes}")
    else:
        label = f"core_mingyue_{camera}" + ("" if lanes == 1 else f"_l{lanes}")
    if int(params.get("n", 0)) > 0:
        n = int(params["n"])
    ins, exps = _frame_e2e_export({**params, "n": n}, label, camera)
    byname = {s.arg: s for s in ins}
    for name in ("cfg", "img", "lut", "rlut", "cam", "in",
                 "pm", "mat", "s2l", "l2s", "rsq", "scfg"):
        if name not in byname:
            raise ValueError(f"{label}：frame_e2e 的输入流里没有 {name}")
    cfg = {k: int(v[0]) for k, v in byname["cfg"].columns.items()}
    cam = {k: int(v[0]) for k, v in byname["cam"].columns.items()}
    scfg = {k: int(v[0]) for k, v in byname["scfg"].columns.items()}
    patch_base = 0x000_4000 + 0x0010_0000     # 映像之后（映像 30 MB ≈ 0x7378E 字）
    patch_raw = _patch_table_bytes(byname["in"].columns)
    patch_count = len(np.asarray(byname["in"].columns["pid"]).reshape(-1))

    img_words = np.asarray(byname["img"].columns["data"], dtype=object)
    tex_base = int(cfg["tex_base"])
    regions = [_regions_of_image(tex_base, img_words), (patch_base, patch_raw)]
    mem_addr, mem_data = _mem_records(regions)

    ops = Ops()
    _prologue(ops, lanes)
    _write_tables(ops, {
        "lut": byname["lut"].columns["data"],
        "rlut": byname["rlut"].columns["data"],
        "pm": byname["pm"].columns["data"],
        "mat": byname["mat"].columns["data"],
        "s2l": byname["s2l"].columns["data"],
        "l2s": byname["l2s"].columns["data"],
        "rsq": byname["rsq"].columns["data"],
    }, ("lut", "rlut", "pm", "mat", "s2l", "l2s", "rsq"))

    _run_frame(
        ops, cam=cam,
        sw={"bspline": cam["bspline"], "hiz": 1, "stitch": 1,
            "disp": cfg["disp_en"], "owner": cfg["owner_en"],
            "color": cfg["color_en"]},
        bases={"tex_base": tex_base, "dir_words": cfg["dir_words"],
               "bnd_base": cfg["bnd_base"], "gbuf_base": GBUF_BASE},
        scfg=scfg, patch_base=patch_base, patch_count=patch_count, fb_base=FB_BASE)

    fb = {s.arg: s for s in exps}["fb"]
    exp_addr = np.asarray(fb.columns["addr"], dtype=np.int64)
    exp_data = np.asarray(fb.columns["data"], dtype=object)
    # frame_e2e 的帧缓冲基址是 0；本核心把它放在 FB_BASE（映像与根面片表之外），
    # 数据逐位不动，只把地址平移到 FB_BASE 起。
    if exp_addr.size != FRAME_WORDS or int(exp_addr[0]) != 0:
        raise ValueError(f"{label}：frame_e2e 的 fb 流不是 0 起的 {FRAME_WORDS} 个字")
    exp_addr = FB_BASE + np.arange(FRAME_WORDS, dtype=np.int64)
    print(f"{label} 向量：{patch_count} 个根面片，LANES={lanes}，期望帧取 "
          f"frame_e2e_{camera} --n {n} 的 fb 流（{exp_addr.size} 个字）；"
          f"映像 {len(img_words)} 字 @ {tex_base:#x}，根面片表 @ {patch_base:#x}，"
          f"帧缓冲 @ {FB_BASE:#x}", flush=True)
    return _streams(ops, mem_addr, mem_data, exp_addr, exp_data)


def _prologue(ops: Ops, lanes: int) -> None:
    ops.read("ID", coreregs.ID_VALUE)
    ops.read("CLK_HZ", coreregs.CLK_HZ)
    ops.read("LANES", lanes)
    ops.read("STATUS", 0, mask=0xFFFF)


# --------------------------------------------------------------------------- 茶壶

# 茶壶用的一行材质（中性 MToon：toony = 0.9、shift = 0、shade/base = 0.5、无 rim /
# 自发光 / 描边）。runtime_params 把它变成 shade_mul_q8 = 128、a_q16 = -6554、
# inv = 327685、class = other；与 frame_e2e 用的材质表是同一套 `shade.runtime_params`
# 与同一张 256 位行布局。灯光用 `shade.viewer_lights`，世界空间常数与 frame_e2e 相同。
TEAPOT_MATERIAL = {
    "mtoon": {
        "base_color_factor": [1.0, 1.0, 1.0],
        "shade_color_factor": [0.5, 0.5, 0.5],
        "shading_toony": 0.9,
        "shading_shift": 0.0,
    },
    "shade_class": "other",
}


def _shade_material_row() -> int:
    from sru.shading import shade

    table = shade.ShadeTable.from_materials([dict(TEAPOT_MATERIAL)])
    if len(table) != 1 or not table.has_table:
        raise ValueError("茶壶材质没有生成 MToon 参数")
    arr = table.arrays()
    return _pack_mat_row(arr, 0)


class _ColorBoundFrame:
    """把 G-buffer 帧包成「颜色模式」：低 16 位按 RGB565 解。

    `sru_shade` 没有颜色 / 参数模式的开关——它固定按颜色模式解 G-buffer 的低 16 位
    （见该模块文件头）。茶壶用例的 `cfg_color_en = 0`，填充写进低 16 位的是 u8 / v8，
    硬件照样把它们当 RGB565，所以期望帧也必须这样算：这里只给 `shade.shade` 一个
    `color_bound = True` 的视图，G-buffer 字本身不动。
    """

    def __init__(self, frame) -> None:
        self.gbuffer = frame.gbuffer
        self.depth = frame.depth
        self.color_bound = True


def _teapot_scene(*, eye, target, count: int, label: str) -> dict:
    """一个茶壶机位的根面片表、相机、着色配置与期望帧。

    期望帧的来源（与 `gbuf_stitch_teapot_hiz` 同一份金模型）：
        prep = fill.prepare(ctrl_q, index[:count], basis, cam_q, ..., order=order)
        fill.stitch_prepared(prep)
        frame = fill.render_prepared(prep, "exact_interp", "interp")
    再对 frame 调 `shade.shade`（shadow=None、不描边、颜色模式、背景 235、单一材质）。
    """
    from sru.core import fill, golden, quantize
    from sru.scene.raster import Camera, look_at
    from sru.shading import shade
    from tools.rtl.cases_depth import G_Q4, HEIGHT as H, WIDTH as W
    from tools.rtl.cases_dice_front import _scene

    cam = Camera(width=W, height=H, view=look_at(eye, target))
    ctrl_q, index, basis = quantize.quantize_scene(_scene("teapot"))
    cam_q = quantize.quantize_camera(cam, rate=1.0)
    ctrl_view = golden.view_transform(ctrl_q, np.asarray(cam_q.view))
    if ctrl_view.min() < -(1 << 31) or ctrl_view.max() > (1 << 31) - 1:
        raise ValueError(f"{label}：视图空间控制点超出 32 位有符号范围")
    total = len(index)
    n = total if count <= 0 else min(count, total)
    patch_index = np.asarray(index[:n], dtype=np.int64)
    order = np.asarray(golden.depth_bucket_order(ctrl_q, patch_index, cam_q),
                       dtype=np.int64)
    if order.size != n or np.unique(order).size != n:
        raise ValueError(f"{label}：depth_bucket_order 不是 {n} 个面片的排列")
    pids = order.copy()
    ctrl = np.ascontiguousarray(ctrl_view[patch_index[order]], dtype=np.int64)

    prep = fill.prepare(ctrl_q, patch_index, basis, cam_q,
                        fill.density_from_g(G_Q4), order=order)
    st = fill.stitch_prepared(prep)
    frame = fill.render_prepared(prep, "exact_interp", "interp")
    depth = np.asarray(frame.depth, dtype=np.int64)
    if frame.gbuffer is None or int((depth != -1).sum()) == 0:
        raise ValueError(f"{label}：这个机位没有覆盖任何像素，换一个机位")

    # 邻接表（与带缝合的用例相同）。
    from sru.core import stitch_stream

    table = stitch_stream.edge_table(prep.pc_all)
    ecnt = np.asarray(table["edge_count"], dtype=np.int64)
    eids = np.asarray(table["edge_id"], dtype=np.int64)
    eflip = np.asarray(table["edge_flip"], dtype=bool)
    eid_cols = np.stack([eids[pids, s] for s in range(4)], axis=1)
    count_cols = np.stack([np.minimum(ecnt[eids[pids, s]], 7) for s in range(4)],
                          axis=1)
    flips = np.sum(eflip[pids].astype(np.int64) << np.arange(4, dtype=np.int64),
                   axis=1)
    ctrl3 = ctrl.reshape(n, 4, 4, 3)
    patch_raw = patchrec.pack(pids, eid_cols, flips, count_cols, ctrl3)

    # 期望颜色：单一材质 + 查看器灯光 + 颜色模式。
    mat_row = _shade_material_row()
    table1 = shade.ShadeTable.from_materials([dict(TEAPOT_MATERIAL)])
    lights = shade.viewer_lights(cam_q.view)
    pmat = np.zeros(16384, dtype=np.int64)
    rgb = np.asarray(shade.shade(_ColorBoundFrame(frame), None, table1, pmat, lights,
                                 cam_q, unlit_eyes=False, outline=False,
                                 background=ASSET_BG, shadow=None), dtype=np.uint8)
    if rgb.shape != (H, W, 3):
        raise ValueError(f"{label}：着色结果形状 {rgb.shape} 不对")

    focal = int(cam_q.focal)
    inv2f = int(round((1 << 16) / (2.0 * max(focal, 1))))
    if inv2f > 256:
        raise ValueError(f"{label}：inv2f_q16 = {inv2f} 超过 256")
    near16 = int(cam_q.near) * 16
    scale = int(golden.BSPLINE_SCALE) if basis == "bspline" else 1
    cam_regs = {
        "focal": focal, "near16_ctrl": int(cam_q.near) * scale * 16,
        "near16": near16, "width": W, "height": H, "g_q4": G_Q4,
        "bspline": 1 if basis == "bspline" else 0,
    }
    scfg = {}
    for i in range(3):
        for k, a in enumerate("xyz"):
            scfg[f"l{i}{a}"] = int(lights.dirs_q14[i][k])
        for c in range(3):
            scfg[f"w_{i}_{c}"] = int(lights.weights_q12[i][c])
    for k, a in enumerate(("hx", "hy", "hz")):
        scfg[a] = int(lights.hemi_dir_q14[k])
    for c, name in enumerate(("r", "g", "b")):
        scfg[f"sky_{name}"] = int(lights.hemi_sky_q12[c])
        scfg[f"gnd_{name}"] = int(lights.hemi_ground_q12[c])
    scfg.update({"inv2f": inv2f, "width": W, "height": H, "bg": ASSET_BG,
                 "unlit_eyes": 0})
    print(f"{label} 向量：茶壶 {n} / {total} 个根面片，机位 {tuple(eye)} -> "
          f"{tuple(target)}，basis={basis}，覆盖像素 {int((depth != -1).sum())} / "
          f"{NPIX}，缝合三角形 {int(st['triangles'])}，材质 1 行 "
          f"(0x{mat_row:064X})，focal {focal}，inv2f {inv2f}", flush=True)
    return {"cam": cam_regs, "scfg": scfg, "patch_raw": patch_raw,
            "patch_count": n, "rgb": rgb, "mat_row": mat_row}


def _teapot_export(params: dict, lanes: int, count: int = 0):
    label = "core_teapot" + ("" if lanes == 1 else f"_l{lanes}")
    if int(params.get("n", 0)) > 0:
        count = int(params["n"])
    sc = _teapot_scene(eye=(0.0, 2.2, 4.0), target=(0.0, 0.0, 0.0), count=count,
                       label=label)
    mem_addr, mem_data = _mem_records([(TEAPOT_PATCH_BASE, sc["patch_raw"])])
    ops = Ops()
    _prologue(ops, lanes)
    tables = _teapot_tables(sc["mat_row"])
    _write_tables(ops, tables, ("lut", "rlut", "pm", "mat", "s2l", "l2s", "rsq"))
    _run_frame(
        ops, cam=sc["cam"],
        sw={"bspline": sc["cam"]["bspline"], "hiz": 1, "stitch": 1,
            "disp": 0, "owner": 0, "color": 0},
        bases={"tex_base": 0, "dir_words": 0, "bnd_base": 0,
               "gbuf_base": GBUF_BASE},
        scfg=sc["scfg"], patch_base=TEAPOT_PATCH_BASE,
        patch_count=sc["patch_count"], fb_base=FB_BASE)
    words = _pack_words(sc["rgb"])
    if words.size != FRAME_WORDS:
        raise ValueError(f"{label}：帧缓冲字数 {words.size} != {FRAME_WORDS}")
    exp_addr = FB_BASE + np.arange(FRAME_WORDS, dtype=np.int64)
    return _streams(ops, mem_addr, mem_data, exp_addr, words)


def _teapot_tables(mat_row: int) -> dict:
    """茶壶的七张表：两组查找表、面片表全 0、一行材质、三张着色查找表。"""
    from sru.core.normal import _RSQRT_LUT
    from sru.shading import shade

    s2l = np.asarray(shade._SRGB_TO_LIN, dtype=np.int64)
    l2s = np.asarray(shade._LIN_TO_SRGB, dtype=np.int64)
    rsq = np.asarray(_RSQRT_LUT, dtype=np.int64)
    if s2l.shape != (256,) or l2s.shape != (257,) or rsq.shape != (256,):
        raise ValueError(f"查找表尺寸不对：{s2l.shape}/{l2s.shape}/{rsq.shape}")
    from sru.core import golden

    mat = np.zeros(64, dtype=object)
    mat[0] = mat_row
    return {
        "lut": np.asarray(golden.RECIP_LUT, dtype=np.int64),
        "rlut": rsq.copy(),
        "pm": np.zeros(16384, dtype=np.int64),
        "mat": mat,
        "s2l": s2l,
        "l2s": l2s,
        "rsq": rsq,
    }


# --------------------------------------------------------------------------- 连续两帧

TWO_FRAMES = [
    {"eye": (0.0, 2.2, 4.0), "target": (0.0, 0.0, 0.0),
     "patch_base": TEAPOT_PATCH_BASE, "fb_base": FB_BASE},
    {"eye": (0.0, 1.2, 2.0), "target": (0.0, 0.0, 0.0),
     "patch_base": TEAPOT_PATCH_BASE2, "fb_base": FB_BASE2},
]
TWO_FRAMES_COUNT = 8


def _two_frames_export(params: dict, lanes: int = 1):
    label = "core_two_frames"
    scenes = []
    regions = []
    for k, cfg in enumerate(TWO_FRAMES):
        sc = _teapot_scene(eye=cfg["eye"], target=cfg["target"],
                           count=TWO_FRAMES_COUNT, label=f"{label}[{k}]")
        scenes.append(sc)
        regions.append((cfg["patch_base"], sc["patch_raw"]))
    mem_addr, mem_data = _mem_records(regions)

    ops = Ops()
    _prologue(ops, lanes)
    tables = _teapot_tables(scenes[0]["mat_row"])
    if scenes[1]["mat_row"] != scenes[0]["mat_row"]:
        raise ValueError(f"{label}：两帧的材质行不一致")
    _write_tables(ops, tables, ("lut", "rlut", "pm", "mat", "s2l", "l2s", "rsq"))
    for k, (cfg, sc) in enumerate(zip(TWO_FRAMES, scenes)):
        _run_frame(
            ops, cam=sc["cam"],
            sw={"bspline": sc["cam"]["bspline"], "hiz": 1, "stitch": 1,
                "disp": 0, "owner": 0, "color": 0},
            bases={"tex_base": 0, "dir_words": 0, "bnd_base": 0,
                   "gbuf_base": GBUF_BASE},
            scfg=sc["scfg"], patch_base=cfg["patch_base"],
            patch_count=sc["patch_count"], fb_base=cfg["fb_base"])

    addr_parts, data_parts = [], []
    for cfg, sc in zip(TWO_FRAMES, scenes):
        words = _pack_words(sc["rgb"])
        if words.size != FRAME_WORDS:
            raise ValueError(f"{label}：帧缓冲字数 {words.size} != {FRAME_WORDS}")
        addr_parts.append(cfg["fb_base"] + np.arange(FRAME_WORDS, dtype=np.int64))
        data_parts.append(words)
    exp_addr = np.concatenate(addr_parts)
    exp_data = np.concatenate([np.asarray(d, dtype=object) for d in data_parts])
    print(f"{label} 向量：茶壶前 {TWO_FRAMES_COUNT} 个面片、两个机位各一帧；"
          f"帧缓冲 @ {TWO_FRAMES[0]['fb_base']:#x} / {TWO_FRAMES[1]['fb_base']:#x}",
          flush=True)
    return _streams(ops, mem_addr, mem_data, exp_addr, exp_data)


# --------------------------------------------------------------------------- 流

def _streams(ops: Ops, mem_addr: list[int], mem_data: list[int],
             exp_addr, exp_data) -> tuple[list[Stream], list[Stream]]:
    if ops.frames != 1 and ops.frames != 2:
        raise ValueError(f"导出 {ops.frames} 帧，期望 1 或 2")
    if len(exp_addr) != ops.frames * FRAME_WORDS:
        raise ValueError(f"期望帧 {len(exp_addr)} 个字，应为 "
                         f"{ops.frames * FRAME_WORDS}")
    ins = [
        Stream(arg="op", fields=list(OP_FIELDS), columns=ops.columns(),
               source=OP_SOURCE),
        Stream(arg="mem", fields=list(MEM_FIELDS),
               columns={"addr": np.array(mem_addr, dtype=np.int64),
                        "data": np.array(mem_data, dtype=object)},
               source=MEM_SOURCE),
    ]
    exps = [
        Stream(arg="frame", fields=list(FRAME_FIELDS),
               columns={"addr": np.asarray(exp_addr, dtype=np.int64),
                        "data": np.asarray(exp_data, dtype=object)},
               source=FRAME_SOURCE, mode="ordered"),
    ]
    return ins, exps


# --------------------------------------------------------------------------- 登记

# 源文件表：直接取多路顶层的用例表（`sru_gbuf_lanes` 的全部依赖），去掉它的测试平台
# 与只给它的用例用的辅助模块，再加上核心顶层与本用例的测试平台。
from tools.rtl import cases_gbuf_lanes as _lanes_cases  # noqa: E402

_SOURCES = [s for s in _lanes_cases._SOURCES_LANES if "/tb/" not in s]
_SOURCES += [
    "rtl/src/shell/sru_rd_adapt.sv",
    "rtl/src/shell/sru_wr_adapt.sv",
    "rtl/src/shade/sru_shade.sv",
    "rtl/src/tex/sru_frame_writer.sv",
    "rtl/src/top/sru_patch_feed.sv",
    "rtl/src/top/sru_core.sv",
    "rtl/tb/common/vec_sink.sv",
    "rtl/tb/top/tb_core.sv",
]

CASES["core_upper_n600"] = Case(
    name="core_upper_n600", top="tb_core_l1", sources=list(_SOURCES),
    export=lambda p: _upper_export(p, 1), default_n=600,
)

CASES["core_upper_n600_l2"] = Case(
    name="core_upper_n600_l2", top="tb_core_l2", sources=list(_SOURCES),
    export=lambda p: _upper_export(p, 2), default_n=600,
)

CASES["core_upper_n600_l4"] = Case(
    name="core_upper_n600_l4", top="tb_core_l4", sources=list(_SOURCES),
    export=lambda p: _upper_export(p, 4), default_n=600,
)

# 溟月整帧（全部 16 128 片，位移 / 属主复制 / 缝合 / 颜色全开），三个标准机位，2 路（上板用）。
for _cam in ("upper", "face", "full"):
    CASES[f"core_mingyue_{_cam}_l2"] = Case(
        name=f"core_mingyue_{_cam}_l2", top="tb_core_l2", sources=list(_SOURCES),
        export=(lambda c: (lambda p: _upper_export(p, 2, c, 0)))(_cam), default_n=0,
    )

CASES["core_teapot"] = Case(
    name="core_teapot", top="tb_core_l1", sources=list(_SOURCES),
    export=lambda p: _teapot_export(p, 1), default_n=0,
)

CASES["core_teapot_l2"] = Case(
    name="core_teapot_l2", top="tb_core_l2", sources=list(_SOURCES),
    export=lambda p: _teapot_export(p, 2), default_n=0,
)

CASES["core_teapot_l4"] = Case(
    name="core_teapot_l4", top="tb_core_l4", sources=list(_SOURCES),
    export=lambda p: _teapot_export(p, 4), default_n=0,
)

# 读出对 DDR 延迟不敏感的验收用例：B 路读延迟固定 80 拍（默认是 5–40 随机）。
CASES["core_teapot_l4_slow"] = Case(
    name="core_teapot_l4_slow", top="tb_core_l4", sources=list(_SOURCES),
    export=lambda p: _teapot_export(p, 4), default_n=0,
    plusargs=["+rlat=80"],
)

# 同上，2 路（上板用的路数，已定事项第 51 条）：每路字缓冲 4 项时 80 拍延迟够不够。
CASES["core_teapot_l2_slow"] = Case(
    name="core_teapot_l2_slow", top="tb_core_l2", sources=list(_SOURCES),
    export=lambda p: _teapot_export(p, 2), default_n=0,
    plusargs=["+rlat=80"],
)

CASES["core_two_frames"] = Case(
    name="core_two_frames", top="tb_core_l1", sources=list(_SOURCES),
    export=lambda p: _two_frames_export(p, 1), default_n=0,
)
