"""主机运行时库 `sru_rt`（board/host/sru_rt.h）的离线测试。

编出模拟后端的 DLL（`sru_rt_mock.dll`，与 `build.ps1 -Lib` 同样的源文件与选项），经
`sru/board/rt.py` 调用，核对：

- C 解析 `.sru` 后排的 DDR 映像与 `sru.asset.ddrimage.build_image` 逐字节相同
  （合成小资产：BC1 / RGB565 两种颜色格式、8 种常数块组合、带共享边块与不带；
  正式资产在 `tmp/m41_shade.sru` 时也比，没有就跳过）；
- 面片表 / 材质表与 `tools/rtl/cases_shade.py` 相同；常数表头文件没有过时；
- 着色配置的打包与 `tools/rtl/cases_core.py::_shade_config` 相同；
- C 里抄的外壳 / 核心寄存器偏移与 `profiles/sru_shell.ini`、`sru/board/coreregs.py` 一致；
- 模拟后端上的整条设备流程（打开 → 装资产 → 写表 → 每帧参数逐个读回 → 根面片表 →
  渲染 → 读帧）；
- 坏文件给出明确错误。

`rt` fixture（编模拟后端 DLL，全量只编一次）在 tests/conftest.py；找不到 gcc 时这些测试跳过。
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT / "board" / "host"
OFFICIAL = ROOT / "tmp" / "m41_shade.sru"


# --------------------------------------------------------------------------- 合成资产

MATERIALS = [
    {"name": "skin", "runtime": {
        "class_id": 0, "flags": 0, "shade_mul_q8": [164, 150, 140], "shading_a_q16": -6554,
        "shading_inv": 327685, "rim_color_q12": [0, 10, 4095], "rim_power": 3,
        "rim_lift_q8": 256, "rim_mix_q8": 128, "outline_color_q12": [1, 2, 3],
        "outline_mix_q8": 256, "emissive_q12": [0, 0, 7]}},
    {"name": "hair", "runtime": {
        "class_id": 1, "flags": 5, "alpha_mode": 1, "alpha_cutoff_q8": 64,
        "shadow_alpha_q8": 99, "shade_mul_q8": [256, 0, 1], "shading_a_q16": 3000,
        "shading_inv": 99999, "rim_color_q12": [4095, 4095, 4095], "rim_power": 15,
        "rim_lift_q8": 512, "rim_mix_q8": 256, "outline_color_q12": [0, 0, 0],
        "outline_mix_q8": 0, "emissive_q12": [4095, 0, 0]}},
]


def _asset(*, color_bc1: bool, with_edge: bool, split_levels: bool):
    """8 片的非模板资产（mode 0），覆盖 8 种常数块组合与 1..32 的等级。"""
    from sru.asset.format import SruAsset

    P = 8
    rng = np.random.default_rng(11)
    lc = np.array([0, 1, 2, 3, 4, 5, 2, 3], np.uint8)
    ld = (np.array([1, 0, 3, 2, 5, 4, 1, 0], np.uint8) if split_levels else lc.copy())
    flags = np.arange(8, dtype=np.uint8)            # 0..7：三种常数块的全部组合
    disp, color, alpha = [], [], []
    for p in range(P):
        Lc, Ld = 1 << int(lc[p]), 1 << int(ld[p])
        d = rng.integers(0, 256, (Ld, Ld), dtype=np.uint8)
        c = rng.integers(0, 65536, (Lc, Lc), dtype=np.uint16)
        a = rng.integers(0, 256, (Lc, Lc), dtype=np.uint8)
        if flags[p] & 1:
            d[:] = d.flat[0]
        if flags[p] & 2:
            c[:] = c.flat[0]
        if flags[p] & 4:
            a[:] = 255
        disp.append(d)
        color.append(c)
        alpha.append(a)
    ctrl = np.zeros((16, 3), np.int64)
    ctrl[:, 0] = np.arange(16) * 64
    a = SruAsset(
        control_points=ctrl,
        patch_indices=np.arange(P * 16, dtype=np.int64).reshape(P, 4, 4) % 16,
        patch_basis=np.zeros(P, np.int8),
        patch_material=np.array([0, 1, 0, 1, 1, 0, 1, 0], np.int32),
        patch_double_sided=np.ones(P, np.uint8),
        patch_flip=np.zeros(P, np.uint8),
        patch_texture_slot=np.full(P, -1, np.int32),
        patch_max_displacement=np.zeros(P, np.int32),
        materials=[dict(m) for m in MATERIALS],
        metadata={"source": "test_host_rt"},
        bake_level_log2=lc,
        bake_disp_level_log2=ld if split_levels else None,
        bake_disp_step_q16=rng.integers(1, 1 << 20, P).astype(np.int32),
        bake_disp=disp, bake_color=color, bake_alpha=alpha, bake_flags=flags,
        bake_color_mode=1 if color_bc1 else 0,
    )
    if with_edge:
        E, L, V = 6, 16, 10
        peid = rng.integers(-1, E, (P, 4)).astype(np.int32)
        a.disp_edge = {
            "patch_edge_id": peid,
            "patch_edge_flip": rng.integers(0, 2, (P, 4)).astype(bool),
            "patch_edge_pinned": rng.integers(0, 2, (P, 4)).astype(bool),
            "patch_degenerate": rng.integers(0, 2, P).astype(bool),
            "patch_corner_vid": rng.integers(0, V, (P, 4)).astype(np.int32),
            "edge_cols": rng.integers(0, 256, (E, L), dtype=np.uint8),
            "edge_len": np.array([1, 2, 4, 8, 16, 4], np.int32),
            "edge_step_q16": rng.integers(0, 256, E).astype(np.int32),
            "vert_disp": rng.integers(0, 256, V, dtype=np.uint8),
            "vert_step_q16": rng.integers(0, 256, V).astype(np.int32),
        }
    return a


def _python_tables(asset):
    import tools.rtl.cases  # noqa: F401
    from sru.shading import shade
    from tools.rtl.cases_shade import NPM, _pack_mat_row

    table = shade.table_from_asset(asset)
    arr = table.arrays()
    n = min(len(table), 64)
    mat = [_pack_mat_row(arr, i) for i in range(n)] + [0] * (64 - n)
    pm = np.asarray(asset.patch_material, np.int64)
    return pm[np.minimum(np.arange(NPM), pm.size - 1)], mat


@pytest.mark.parametrize("color_bc1,with_edge,split", [
    (False, False, False), (True, True, False), (True, True, True), (False, True, True)])
def test_image_and_tables_match_python(rt, tmp_path, color_bc1, with_edge, split):
    from sru.asset.ddrimage import build_image
    from sru.asset.format import read_sru, write_sru

    path = tmp_path / "a.sru"
    write_sru(path, _asset(color_bc1=color_bc1, with_edge=with_edge, split_levels=split))
    py = read_sru(path)
    want, meta = build_image(py, base=rt.TEX_BASE)
    c = rt.Asset(path)
    got, cmeta = c.image()
    assert got == want
    for key in ("dir_words", "step_words", "bnd_word0", "data_word0", "words"):
        assert cmeta[key] == meta[key], key
    pm, mat = _python_tables(py)
    t = c.tables()
    assert np.array_equal(t["pm"], pm)
    assert t["mat"] == mat
    cfg = c.cfg(0x2000)
    assert cfg == {"tex_base": 0x2000, "dir_words": meta["dir_words"],
                   "bnd_base": 0x2000 + meta["bnd_word0"], "disp_en": 1,
                   "owner_en": int(with_edge), "color_en": 1}
    info = c.info()
    assert info["num_patches"] == 8 and info["has_bake"] == 1
    assert info["bake_color_bc1"] == int(color_bc1)
    c.close()


@pytest.mark.skipif(not OFFICIAL.is_file(), reason="没有正式资产 tmp/m41_shade.sru")
def test_official_asset_image_matches_python(rt):
    from sru.asset.ddrimage import build_image
    from sru.asset.format import read_sru

    py = read_sru(OFFICIAL)
    want, _ = build_image(py, base=rt.TEX_BASE)
    c = rt.Asset(OFFICIAL)
    got, _ = c.image()
    assert len(got) == len(want) == 30_001_984
    assert got == want
    pm, mat = _python_tables(py)
    t = c.tables()
    assert np.array_equal(t["pm"], pm) and t["mat"] == mat
    c.close()


def test_const_tables_header_current(rt):
    from sru.core import golden, normal
    from sru.shading import shade
    from tools import gen_host_tables

    assert (HOST / "rt_tables.h").read_text(encoding="utf-8") == gen_host_tables.render()
    t = rt.tables_to_dict(rt.const_tables())
    assert np.array_equal(t["lut"], golden.RECIP_LUT)
    assert np.array_equal(t["rlut"], normal._RSQRT_LUT)
    assert np.array_equal(t["rsq"], normal._RSQRT_LUT)
    assert np.array_equal(t["s2l"], shade._SRGB_TO_LIN)
    assert np.array_equal(t["l2s"], shade._LIN_TO_SRGB)
    assert not t["pm"].any() and not any(t["mat"])


def test_shade_pack_matches_cases_core(rt):
    import tools.rtl.cases  # noqa: F401
    from tools.rtl.cases_core import OP_WRITE, Ops, _shade_config
    from tools.board_rt import SHADE_NAMES, scfg_from_regs
    from sru.board import coreregs

    rng = np.random.default_rng(5)
    for _ in range(20):
        s = {}
        for i in range(3):
            for ax in "xyz":
                s[f"l{i}{ax}"] = int(rng.integers(-16384, 16385))
            for c in range(3):
                s[f"w_{i}_{c}"] = int(rng.integers(0, 1 << 21))
        for ax in ("hx", "hy", "hz"):
            s[ax] = int(rng.integers(-16384, 16385))
        for ch in "rgb":
            s[f"sky_{ch}"] = int(rng.integers(0, 1 << 21))
            s[f"gnd_{ch}"] = int(rng.integers(0, 1 << 21))
        s.update(inv2f=int(rng.integers(0, 257)), width=800, height=600,
                 bg=int(rng.integers(0, 256)), unlit_eyes=int(rng.integers(0, 2)))
        ops = Ops()
        _shade_config(ops, s)
        regs = {}
        for op, addr, wdata, _e, _m in ops.rows:
            if op == OP_WRITE:
                regs[coreregs.BY_OFFSET[addr * 4].name] = wdata
        assert rt.shade_pack(s) == [regs[n] for n in SHADE_NAMES]
        assert scfg_from_regs(regs) == s


def _defines(text: str, prefix: str) -> dict:
    return {m.group(1): int(m.group(2), 16)
            for m in re.finditer(rf"#define {prefix}(\w+)\s+0x([0-9A-Fa-f]+)u", text)}


def test_register_offsets_match_profile_and_coreregs(rt):
    from sru.board import coreregs

    src = (HOST / "rt_dev.c").read_text(encoding="utf-8")
    ini = (HOST / "profiles" / "sru_shell.ini").read_text(encoding="utf-8")
    sections: dict[str, dict] = {}
    cur = sections.setdefault("", {})
    for line in ini.splitlines():
        h = re.match(r"\s*\[(\w+)\]", line)
        if h:
            cur = sections.setdefault(h.group(1), {})
            continue
        m = re.match(r"\s*(\w+)\s*=\s*(0x[0-9A-Fa-f]+|\d+)", line)
        if m:
            cur[m.group(1)] = int(m.group(2), 0)
    keys = {**sections["regs"], **sections["sru"]}
    sh = _defines(src, "SH_")
    pairs = {"SHELL_ID": "shell_id", "ID": "id", "DMA_VERSION": "dma_version",
             "DMA_CHUNK_SHIFT": "dma_chunk_shift", "DMA_CHUNK_COUNT": "dma_chunk_count",
             "DMA_CTRL": "dma_ctrl", "DMA_STATUS": "dma_status", "DMA_H2D": "dma_h2d",
             "DMA_D2H": "dma_d2h", "CHUNK_TABLE": "dma_chunk_table",
             "DDR_STATUS": "ddr_status", "CORE_STATUS": "core_status",
             "CORE_CTRL": "core_ctrl", "CORE_WINDOW": "core_window"}
    for c_name, ini_name in pairs.items():
        assert sh[c_name] == keys[ini_name], c_name
    db = _defines(src, "DB_")
    for c_name in ("FPGA_LO", "FPGA_HI", "LENGTH", "CHUNK0", "DESC_SHIFT", "LOOPS", "MAX_OUT",
                   "SEQ", "STAT_LO", "STAT_HI", "ERR", "STATE"):
        assert db[c_name] == sections["dma"][c_name.lower()], c_name
    cr = _defines(src, "CR_")
    names = {"ID": "ID", "CTRL": "CTRL", "STATUS": "STATUS", "CLK_HZ": "CLK_HZ",
             "LANES": "LANES", "CAM_FOCAL": "CAM_FOCAL", "CAM_NEAR16C": "CAM_NEAR16_CTRL",
             "CAM_NEAR16": "CAM_NEAR16", "CAM_WIDTH": "CAM_WIDTH", "CAM_HEIGHT": "CAM_HEIGHT",
             "CFG_G_Q4": "CFG_G_Q4", "CFG_SWITCH": "CFG_SWITCH", "CFG_TEX_BASE": "CFG_TEX_BASE",
             "CFG_DIR_WORDS": "CFG_DIR_WORDS", "CFG_BND_BASE": "CFG_BND_BASE",
             "CFG_GBUF_BASE": "CFG_GBUF_BASE", "PATCH_BASE": "PATCH_BASE",
             "PATCH_COUNT": "PATCH_COUNT", "FB_BASE": "FB_BASE", "SHADE0": "LIGHT_DIR0",
             "TBL_SEL": "TBL_SEL", "TBL_ADDR": "TBL_ADDR", "TBL_WE": "TBL_WE",
             "TBL_WDATA0": "TBL_WDATA0", "CLEAR_CYCLES": "CLEAR_CYCLES",
             "RENDER_CYCLES": "RENDER_CYCLES", "SHADE_CYCLES": "SHADE_CYCLES",
             "FRAME_CYCLES": "FRAME_CYCLES", "STAT_QUADS": "STAT_QUADS",
             "STAT_HIZ": "STAT_HIZ_CULLED", "STAT_SEAM": "STAT_SEAM_QUADS",
             "TIE_READS": "ST_TIE_READS", "COLOR_LOADS": "ST_COLOR_LOADS",
             "COLOR_WAIT": "ST_COLOR_WAIT"}
    for c_name, py_name in names.items():
        assert cr[c_name] == coreregs.offset(py_name), c_name
    assert coreregs.offset("SHADE_UNLIT_EYES") == coreregs.offset("LIGHT_DIR0") + 4 * 21


def test_mock_device_flow(rt, tmp_path):
    """模拟后端：整条设备流程；模拟核心把给定的帧写进 FB_BASE，读回应原样。"""
    from sru.asset.format import write_sru

    path = tmp_path / "a.sru"
    write_sru(path, _asset(color_bc1=True, with_edge=True, split_levels=False))
    frame = np.random.default_rng(3).integers(0, 256, 800 * 600 * 4, dtype=np.uint8).tobytes()
    (tmp_path / "frame.bin").write_bytes(frame)
    os.environ["SRU_MOCK_CORE"] = "render"
    os.environ["SRU_MOCK_CORE_FRAME"] = str(tmp_path / "frame.bin")
    try:
        asset = rt.Asset(path)
        img, _ = asset.image()
        with rt.Device(mock=True) as dev:
            info = dev.info()
            assert info["lanes"] == 2 and info["core_clk_hz"] == 150_000_000
            cfg = dev.load_asset(asset, rt.TEX_BASE)
            assert cfg["disp_en"] == 1 and cfg["owner_en"] == 1
            assert dev.ddr_read(0, rt.TEX_BASE * 64, len(img)) == img
            scfg = {f"l{i}{a}": 100 * i - 50 for i in range(3) for a in "xyz"}
            scfg.update({f"w_{i}_{c}": 1000 + i + c for i in range(3) for c in range(3)})
            scfg.update(hx=1, hy=-2, hz=3, sky_r=4, sky_g=5, sky_b=6, gnd_r=7, gnd_g=8,
                        gnd_b=9, inv2f=40, width=800, height=600, bg=235, unlit_eyes=1)
            cam = {"focal": 1600, "near16": 160, "near16_ctrl": 160, "width": 800,
                   "height": 600, "g_q4": 64, "bspline": 0}
            dev.set_frame(cam=cam, switches=rt.SW_HIZ | rt.SW_STITCH | rt.SW_DISP
                          | rt.SW_OWNER | rt.SW_COLOR, asset_cfg=cfg, scfg=scfg, verify=True)
            assert dev.core_read(0x060 + 4 * 21) == 1
            table = bytes(range(256)) * 10
            for slot in (0, 1):
                dev.submit_patches(slot, table)
                addr = (rt.PATCH_SLOT_BASE + slot * rt.PATCH_SLOT_WORDS) * 64
                assert dev.ddr_read(0, addr, len(table)) == table
                stats = dev.render(slot, 10, slot)
                assert stats["status"] & 2
                got, _ = dev.read_frame(slot, 800, 600)
                assert got == frame
        asset.close()
    finally:
        os.environ.pop("SRU_MOCK_CORE", None)
        os.environ.pop("SRU_MOCK_CORE_FRAME", None)


def test_bad_files_give_clear_errors(rt, tmp_path):
    from sru.asset.format import write_sru

    bad = tmp_path / "bad.sru"
    bad.write_bytes(b"XYZ\x00" + bytes(40))
    with pytest.raises(rt.RtError, match="魔数"):
        rt.Asset(bad)
    with pytest.raises(rt.RtError, match="打不开"):
        rt.Asset(tmp_path / "missing.sru")
    good = tmp_path / "good.sru"
    write_sru(good, _asset(color_bc1=False, with_edge=False, split_levels=False))
    raw = bytearray(good.read_bytes())
    raw[40] ^= 0xFF                                   # CTRL 块里的一个字节
    bad.write_bytes(bytes(raw))
    with pytest.raises(rt.RtError, match="CRC"):
        rt.Asset(bad)


def test_update_tables_writes_only_changed_rows(rt):
    """换资产（M6.4）：增量写表只写与片上现有内容不同的行，且只看资产用得到的行。"""
    total = 256 + 256 + rt.PM_ROWS + rt.MAT_ROWS + 256 + 257 + 256
    old = os.environ.get("SRU_MOCK_CORE")
    os.environ["SRU_MOCK_CORE"] = "render"               # 模拟后端挂上渲染核心
    try:
        _update_tables_checks(rt, total)
    finally:
        if old is None:
            os.environ.pop("SRU_MOCK_CORE", None)
        else:
            os.environ["SRU_MOCK_CORE"] = old


def _update_tables_checks(rt, total: int) -> None:
    with rt.Device(mock=True) as dev:
        t = rt.const_tables(True)
        assert dev.update_tables(t) == total                # 第一次没有影子：整张写
        assert dev.update_tables(t) == 0
        t.pm[5] = 3
        t.mat[2][7] = 1
        assert dev.update_tables(t) == 2
        t.pm[100] = 9
        assert dev.update_tables(t, pm_rows=50, mat_rows=1) == 0   # 第 100 行这份资产用不到
        assert dev.update_tables(t) == 1
        dev.write_tables(t)                                  # 整张写后影子仍然有效
        assert dev.update_tables(t) == 0
        dev.core_reset()                                     # 复位后不假设片上表还在
        assert dev.update_tables(t) == total


def test_teapot_sru_tables_match_board_case(rt, tmp_path):
    """`sru.asset.pack --scene teapot --material teapot` 的 .sru：C 建的表与上板茶壶用例相同。"""
    from sru.asset import pack
    from tools.rtl import cases_core

    out = tmp_path / "teapot.sru"
    assert pack.main(["--scene", "teapot", "--material", "teapot", "--out", str(out)]) == 0
    a = rt.Asset(out, mock=True)
    info = a.info()
    assert (info["num_patches"], info["num_materials"], info["patch_mode"]) == (32, 1, 0)
    got = a.tables()
    want = cases_core._teapot_tables(cases_core._shade_material_row())
    for name in ("lut", "rlut", "pm", "s2l", "l2s", "rsq"):
        assert list(got[name]) == [int(x) for x in want[name]], name
    assert got["mat"] == [int(x) for x in want["mat"]]
    assert a.cfg(0)["disp_en"] == a.cfg(0)["owner_en"] == a.cfg(0)["color_en"] == 0
