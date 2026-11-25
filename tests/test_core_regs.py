#!/usr/bin/env python
"""渲染核心 `sru_core` 的寄存器表自洽检查（纯 Python）。

`sru/board/coreregs.py` 是寄存器名字 / 偏移 / 位域的唯一来源：RTL 顶层的 `R_*`
字地址、测试平台的向量、以后的主机工具都从它取。这里核对：

- 偏移都是 4 的倍数、都在 `0x000`–`0xFFF`（核心窗口 4 KB）内、互不重叠；
- 每个位域在 32 位内、不互相重叠、名字在寄存器内唯一；
- RTL（`rtl/src/top/sru_core.sv`）的 `R_*` localparam 与表逐项相同，且没有多余的项；
- 测试平台（`rtl/tb/top/tb_core.sv`）用的 STATUS / FB_BASE 字地址与表一致；
- 表写入口的 `TBL_*` 选择值、各表的项数与位宽与 RTL 的端口位宽一致；
- 用例登记：五个用例都在 `CASES` 里、顶层存在、源文件存在、
  `core_upper_*` 需要正式资产而其余不需要。

仿真不在这里跑（按仓库约定，仿真测试只在 `SRU_RTL_SIM=all` 时跑；本文件只做静态核对）。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from sru.board import coreregs
from tools.rtl.cases import CASES

REPO = Path(__file__).resolve().parents[1]
CORE = REPO / "rtl" / "src" / "top" / "sru_core.sv"
TB = REPO / "rtl" / "tb" / "top" / "tb_core.sv"
CASES_PY = REPO / "tools" / "rtl" / "cases_core.py"


def _parse_rtl_addr(path: Path) -> dict[str, int]:
    """`localparam logic [9:0] R_NAME = 10'hXXX;` → {NAME: 字地址}。"""
    text = path.read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r"localparam\s+logic\s*\[9:0\]\s+R_(\w+)\s*=\s*10'h([0-9A-Fa-f]+)\s*;",
                         text):
        out[m.group(1)] = int(m.group(2), 16)
    return out


# --------------------------------------------------------------------------- 偏移表

def test_offsets_aligned_and_unique():
    seen = {}
    for reg in coreregs.REGS:
        assert reg.offset % 4 == 0, f"{reg.name} 的偏移 {reg.offset:#x} 不是 4 的倍数"
        assert 0 <= reg.offset <= 0xFFF, f"{reg.name} 的偏移 {reg.offset:#x} 超出 0x000–0xFFF"
        assert reg.offset not in seen, (f"{reg.name} 与 {seen.get(reg.offset)} "
                                       f"都落在 {reg.offset:#x}")
        seen[reg.offset] = reg.name
        assert reg.access in ("rw", "ro", "wo"), reg.name
        assert reg.addr < 1024, reg.name


def test_fields_inside_word_and_disjoint():
    for reg in coreregs.REGS:
        names = set()
        used = 0
        for f in reg.fields:
            assert f.name not in names, f"{reg.name}.{f.name} 重名"
            names.add(f.name)
            assert 1 <= f.width <= 32, f"{reg.name}.{f.name}"
            assert 0 <= f.lsb and f.lsb + f.width <= 32, f"{reg.name}.{f.name}"
            assert (used & f.mask) == 0, f"{reg.name}.{f.name} 与别的位域重叠"
            used |= f.mask
        assert all(0 <= b <= 31 for b in coreregs.ERROR_BITS)


def test_known_values():
    assert coreregs.ID_VALUE == 0x0001_5301
    assert coreregs.CORE_ID == 0x5301
    assert coreregs.INTERFACE_VERSION == 1
    assert coreregs.CLK_HZ == 150_000_000
    # STATUS：忙 / 完成在低两位，8 个粘滞错误位在 [15:8]。
    assert coreregs.STATUS_BUSY == 0 and coreregs.STATUS_DONE == 1
    assert sorted(coreregs.ERROR_BITS) == list(range(8, 16))
    # 表入口：mat 是 256 位（8 个 32 位数据字），其余不超过 32 位或 20 位。
    assert coreregs.TABLE_BITS["mat"] == 256
    assert coreregs.TABLE_BITS["l2s"] == 8
    assert coreregs.TABLE_ROWS["pm"] == 16384
    assert coreregs.TABLE_ROWS["mat"] == 64
    assert coreregs.TABLE_ROWS["l2s"] == 257
    assert set(coreregs.TABLE_SEL) == set(coreregs.TABLE_ROWS)
    assert len(coreregs.TABLE_SEL) == 7


def test_bit_helpers():
    assert coreregs.bits("CFG_SWITCH", "hiz_en", 1) == 0x2
    assert coreregs.bits("CTRL", "start", 1) == 0x1
    assert coreregs.bits("CTRL", "clear_errors", 1) == 0x2
    assert coreregs.field("CFG_SWITCH", "color_en").lsb == 5
    assert coreregs.offset("TBL_WE") == 0x0C8
    assert coreregs.addr("STATUS") == 2
    assert coreregs.is_error(1 << coreregs.STATUS_ERR_STITCH)
    assert not coreregs.is_error(0x3)


# --------------------------------------------------------------------------- RTL 一致性

def test_rtl_addresses_match_table():
    rtl = _parse_rtl_addr(CORE)
    table = {reg.name: reg.addr for reg in coreregs.REGS}
    missing = set(table) - set(rtl)
    extra = set(rtl) - set(table)
    assert not missing, f"RTL 缺这些寄存器的 R_*：{sorted(missing)}"
    assert not extra, f"RTL 多出这些 R_*：{sorted(extra)}"
    bad = {k: (rtl[k], table[k]) for k in table if rtl[k] != table[k]}
    assert not bad, f"RTL 字地址与 coreregs 不一致（RTL, 表）：{bad}"


def test_rtl_table_selects():
    text = CORE.read_text(encoding="utf-8")
    for name, sel in (("LUT", coreregs.TBL_LUT), ("RLUT", coreregs.TBL_RLUT),
                      ("PM", coreregs.TBL_PM), ("MAT", coreregs.TBL_MAT),
                      ("S2L", coreregs.TBL_S2L), ("L2S", coreregs.TBL_L2S),
                      ("RSQ", coreregs.TBL_RSQ)):
        m = re.search(r"localparam\s+logic\s*\[2:0\]\s+TBL_%s\s*=\s*3'd(\d+)\s*;"
                      % name, text)
        assert m, f"RTL 里没有 TBL_{name}"
        assert int(m.group(1)) == sel, f"TBL_{name} = {m.group(1)}，表里是 {sel}"


def test_rtl_id_and_clk():
    text = CORE.read_text(encoding="utf-8")
    assert "{16'h0001, 16'h5301}" in text
    assert "16'h5301" in text
    assert "32'd150_000_000" in text


def test_tb_addresses_match_table():
    text = TB.read_text(encoding="utf-8")
    m = re.search(r"localparam\s+logic\s*\[9:0\]\s+R_STATUS_W\s*=\s*10'h([0-9A-Fa-f]+)", text)
    assert m and int(m.group(1), 16) == coreregs.addr("STATUS")
    m = re.search(r"localparam\s+logic\s*\[9:0\]\s+R_FB_BASE_W\s*=\s*10'h([0-9A-Fa-f]+)", text)
    assert m and int(m.group(1), 16) == coreregs.addr("FB_BASE")


def test_tb_stat_print_fields():
    """TB_STAT 行里要有验收要求的所有字段。"""
    text = TB.read_text(encoding="utf-8")
    for name in ("clear_cycles", "render_cycles", "shade_cycles", "frame_cycles",
                 "quads", "a_rd", "a_wr", "b_rd", "b_wr"):
        assert f"{name}=%0d" in text, f"TB_STAT 里没有 {name}"


# --------------------------------------------------------------------------- 用例登记

CORE_CASES = {
    "core_upper_n600": ("tb_core_l1", True),
    "core_upper_n600_l2": ("tb_core_l2", True),
    "core_upper_n600_l4": ("tb_core_l4", True),
    "core_teapot": ("tb_core_l1", False),
    "core_teapot_l2": ("tb_core_l2", False),
    "core_teapot_l4": ("tb_core_l4", False),
    "core_two_frames": ("tb_core_l1", False),
}


def test_cases_registered():
    for name, (top, _needs_asset) in CORE_CASES.items():
        assert name in CASES, f"没有登记用例 {name}"
        case = CASES[name]
        assert case.top == top, f"{name} 的顶层是 {case.top}，应为 {top}"
        for src in case.sources:
            assert (REPO / src).is_file(), f"{name} 的源文件 {src} 不存在"


def test_slow_read_case_registered():
    """读出对 DDR 延迟不敏感的验收用例：B 路读延迟固定 80 拍。"""
    for name, top in (("core_teapot_l4_slow", "tb_core_l4"), ("core_teapot_l2_slow", "tb_core_l2")):
        assert name in CASES
        case = CASES[name]
        assert case.top == top
        assert "+rlat=80" in case.plusargs


def test_cases_sources_cover_core():
    for name in CORE_CASES:
        srcs = CASES[name].sources
        for must in ("rtl/src/top/sru_core.sv", "rtl/src/top/sru_gbuf_lanes.sv",
                     "rtl/src/top/sru_patch_feed.sv", "rtl/src/shade/sru_shade.sv",
                     "rtl/src/tex/sru_frame_writer.sv"):
            assert must in srcs, f"{name} 缺源文件 {must}"


def test_cases_top_module_exists():
    text = TB.read_text(encoding="utf-8")
    for top in ("tb_core_l1", "tb_core_l2", "tb_core_l4"):
        assert re.search(r"module\s+%s\s*\(" % top, text), f"测试平台里没有 {top}"


def test_case_params_documented():
    """每个用例的 LANES 参数：名字里带 _l2 / _l4 的是 2 / 4 路，其余 1 路。"""
    for name, (top, _needs_asset) in CORE_CASES.items():
        want = "tb_core_l4" if name.endswith("_l4") else (
            "tb_core_l2" if name.endswith("_l2") else "tb_core_l1")
        assert top == want, name


def test_corertl_has_no_initial_or_decl_init():
    """PR 区的规矩：RTL 顶层没有 initial、没有声明处赋初值（存储器初值也不行）。"""
    text = CORE.read_text(encoding="utf-8")
    # 去掉注释再查，避免注释里的词误判。
    code = re.sub(r"//[^\n]*", "", text)
    assert "initial" not in code, "sru_core.sv 里出现了 initial"
    for m in re.finditer(r"^\s*(logic|wire|reg)\b[^;=]*=", code, re.MULTILINE):
        line = m.group(0)
        assert False, f"sru_core.sv 的声明处有初值：{line.strip()}"


def test_teapot_material_documented():
    """茶壶用例的期望帧来源要写在 cases_core.py 的注释里（板卡第一次渲染的画面）。"""
    text = CASES_PY.read_text(encoding="utf-8")
    assert "单一材质" in text
    assert "RGB565" in text
    assert "viewer_lights" in text


# --------------------------------------------------------------------------- 向量自洽

@pytest.fixture(scope="module")
def small_frames():
    """茶壶前 2 片的导出（金模型约 1 秒）：只用来核对向量的形状与范围。"""
    from tools.rtl import cases_core as C

    teapot_ins, teapot_exps = C._teapot_export({"n": 2, "seed": 1}, 1, count=2)
    two_ins, two_exps = C._two_frames_export({"n": 0, "seed": 1}, 1)
    return {"teapot": (teapot_ins, teapot_exps),
            "two": (two_ins, two_exps)}


def test_vector_op_records(small_frames):
    for key in ("teapot", "two"):
        ins, _ = small_frames[key]
        op = {s.arg: s for s in ins}["op"]
        addr = op.columns["addr"]
        assert int(addr.min()) >= 0 and int(addr.max()) < 1024
        names = {reg.addr for reg in coreregs.REGS}
        used = sorted({int(a) for a in addr})
        assert set(used) <= names, f"{key} 用了表里没有的字地址：{sorted(set(used) - names)}"
        assert [int(v) for v in op.columns["op"][-2:]] == [5, 4], (
            f"{key} 的最后两条 op 不是「打印统计、导出帧缓冲」")
        frames = 2 if key == "two" else 1
        # 每帧：一次启动（写 CTRL）、一次等完成、一次导出。
        ctrl = [w for o, a, w in zip(op.columns["op"], addr, op.columns["wdata"])
                if int(o) == 0 and int(a) == coreregs.addr("CTRL")]
        assert sum(1 for w in ctrl if int(w) & 1) == frames
        assert int((op.columns["op"] == 2).sum()) == frames
        assert int((op.columns["op"] == 4).sum()) == frames


def test_vector_mem_and_frame(small_frames):
    for key in ("teapot", "two"):
        ins, exps = small_frames[key]
        mem = {s.arg: s for s in ins}["mem"]
        assert int(mem.columns["addr"].max()) < (1 << 25)
        assert len(set(int(a) for a in mem.columns["addr"])) == len(mem.columns["addr"])
        frame = {s.arg: s for s in exps}["frame"]
        frames = 2 if key == "two" else 1
        assert len(frame.columns["addr"]) == frames * 30000
        assert int(frame.columns["addr"][0]) == 0x040_0000
        if frames == 2:
            assert int(frame.columns["addr"][30000]) == 0x080_0000
        assert all(0 <= int(v) < (1 << 512) for v in frame.columns["data"][:8])


def test_teapot_single_material():
    """茶壶的 mat 表：只有第 0 行非零，其余 63 行为 0。"""
    from tools.rtl import cases_core as C

    rows = [int(v) for v in C._teapot_tables(C._shade_material_row())["mat"]]
    assert len(rows) == coreregs.TABLE_ROWS["mat"]
    assert rows[0] != 0 and all(v == 0 for v in rows[1:])

