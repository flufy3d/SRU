"""主机运行时库 `sru_rt`（C，`board/host/sru_rt.h`）的 ctypes 绑定。

只给测试与对拍用：Python 经它调用与实时程序同一份编译代码，核对资产映像、核心表
与上板帧逐位一致。实时路径本身不经过 Python（计划书已定事项第 53 条）。

两份 DLL（`board/host/build.ps1 -Lib` 编出）：

- `sru_rt.dll`：真机后端（KMDF 驱动 1.1）；
- `sru_rt_mock.dll`：离线模拟后端（`bar_mock.c`），不需要板卡。

同一进程里只能装其中一份做设备操作（两份各有自己的后端全局状态）。
"""

from __future__ import annotations

import ctypes as C
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
BUILD = REPO / "board" / "host" / "build"

WORD_BYTES = 64
PATCH_BYTES = 256
MAX_PATCHES = 16384
MAT_ROWS = 64
MAT_WORDS = 8
PM_ROWS = 16384
SHADE_WORDS = 22

TEX_BASE = 0x0001000
PATCH_SLOT_BASE = 0x1000000
PATCH_SLOT_WORDS = 0x0010000
FB_SLOT_BASE = 0x1100000
FB_SLOT_WORDS = 0x0010000
GBUF_BASE = 0x0004000

SW_BSPLINE, SW_HIZ, SW_STITCH, SW_DISP, SW_OWNER, SW_COLOR = (1 << i for i in range(6))


class RtError(RuntimeError):
    """运行时库返回失败；消息是 `sru_rt_last_error()`。"""


# --------------------------------------------------------------------------- 结构体

class AssetInfo(C.Structure):
    _fields_ = [(n, C.c_uint32) for n in (
        "format_version", "num_ctrl", "num_patches", "patch_mode", "num_materials",
        "has_bake", "has_disp_edge", "bake_color_bc1", "ctrl_frac_bits",
        "stencil_frac_bits", "num_stencils")]


class Image(C.Structure):
    _fields_ = [("data", C.POINTER(C.c_uint8)), ("bytes", C.c_uint64), ("words", C.c_uint32),
                ("dir_words", C.c_uint32), ("step_words", C.c_uint32),
                ("bnd_word0", C.c_uint32), ("data_word0", C.c_uint32)]


class Tables(C.Structure):
    _fields_ = [("lut", C.c_uint32 * 256), ("rlut", C.c_uint32 * 256),
                ("pm", C.c_uint32 * PM_ROWS), ("mat", (C.c_uint32 * MAT_WORDS) * MAT_ROWS),
                ("s2l", C.c_uint32 * 256), ("l2s", C.c_uint32 * 257), ("rsq", C.c_uint32 * 256)]


class AssetCfg(C.Structure):
    _fields_ = [(n, C.c_uint32) for n in (
        "tex_base", "dir_words", "bnd_base", "disp_en", "owner_en", "color_en")]


class Camera(C.Structure):
    _fields_ = [(n, C.c_uint32) for n in (
        "focal", "near16", "near16_ctrl", "width", "height", "g_q4", "bspline")]


class Shade(C.Structure):
    _fields_ = [("light_dir", (C.c_int32 * 3) * 3), ("light_w", (C.c_uint32 * 3) * 3),
                ("hemi_dir", C.c_int32 * 3), ("hemi_sky", C.c_uint32 * 3),
                ("hemi_ground", C.c_uint32 * 3), ("inv2f", C.c_uint32),
                ("width", C.c_uint32), ("height", C.c_uint32), ("bg", C.c_uint32),
                ("unlit_eyes", C.c_uint32)]


class FrameCfg(C.Structure):
    _fields_ = [("cam", Camera), ("switches", C.c_uint32), ("asset", AssetCfg),
                ("gbuf_base", C.c_uint32), ("shade", Shade)]


class DevInfo(C.Structure):
    _fields_ = [(n, C.c_uint32) for n in (
        "shell_id", "dma_version", "ddr_status", "core_status", "core_id", "core_clk_hz",
        "lanes", "dma_chunk_bytes", "dma_chunks")] + [("link_speed", C.c_int),
                                                      ("link_width", C.c_int)]


class FrameStats(C.Structure):
    _fields_ = [(n, C.c_uint32) for n in (
        "status", "clear_cycles", "render_cycles", "shade_cycles", "frame_cycles", "quads",
        "hiz_culled", "seam_quads", "tie_reads", "color_loads", "color_wait")] + [
        ("host_wait_s", C.c_double), ("polls", C.c_uint32)]


# --------------------------------------------------------------------------- 装库

_LIBS: dict[str, C.CDLL] = {}


def dll_path(mock: bool) -> Path:
    """DLL 的位置：默认 `board/host/build/`；环境变量 `SRU_RT_DLL_DIR` 可改（测试用）。"""
    base = Path(os.environ.get("SRU_RT_DLL_DIR") or BUILD)
    return base / ("sru_rt_mock.dll" if mock else "sru_rt.dll")


def load(mock: bool = True) -> C.CDLL:
    """装 DLL 并声明函数签名（同一份只装一次）。"""
    path = dll_path(mock)
    key = str(path)
    if key in _LIBS:
        return _LIBS[key]
    if not path.is_file():
        raise FileNotFoundError(f"{path} 不存在；先运行 board/host/build.ps1 -Lib")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(path.parent))
    lib = C.CDLL(str(path))
    P, VP = C.POINTER, C.c_void_p
    sig = {
        "sru_rt_last_error": (C.c_char_p, []),
        "sru_rt_version": (C.c_uint32, []),
        "sru_asset_load": (C.c_int, [C.c_char_p, P(VP)]),
        "sru_asset_free": (None, [VP]),
        "sru_asset_get_info": (C.c_int, [VP, P(AssetInfo)]),
        "sru_asset_build_image": (C.c_int, [VP, P(Image)]),
        "sru_image_free": (None, [P(Image)]),
        "sru_tables_init": (None, [P(Tables)]),
        "sru_asset_tables": (C.c_int, [VP, P(Tables)]),
        "sru_asset_cfg": (C.c_int, [VP, P(Image), C.c_uint32, P(AssetCfg)]),
        "sru_shade_pack": (C.c_int, [P(Shade), P(C.c_uint32)]),
        "sru_dev_open": (C.c_int, [P(VP)]),
        "sru_dev_close": (None, [VP]),
        "sru_dev_get_info": (C.c_int, [VP, P(DevInfo)]),
        "sru_dev_core_reset": (C.c_int, [VP]),
        "sru_dev_core_read": (C.c_int, [VP, C.c_uint32, P(C.c_uint32)]),
        "sru_dev_core_write": (C.c_int, [VP, C.c_uint32, C.c_uint32]),
        "sru_dev_shell_read": (C.c_int, [VP, C.c_uint32, P(C.c_uint32)]),
        "sru_dev_ddr_write": (C.c_int, [VP, C.c_int, C.c_uint64, VP, C.c_uint64]),
        "sru_dev_ddr_read": (C.c_int, [VP, C.c_int, C.c_uint64, VP, C.c_uint64]),
        "sru_dev_write_tables": (C.c_int, [VP, P(Tables)]),
        "sru_dev_update_tables": (C.c_int, [VP, P(Tables), C.c_uint32, C.c_uint32,
                                            P(C.c_uint32)]),
        "sru_dev_load_image": (C.c_int, [VP, P(Image), C.c_uint32]),
        "sru_dev_load_asset": (C.c_int, [VP, VP, C.c_uint32, P(AssetCfg)]),
        "sru_dev_set_frame": (C.c_int, [VP, P(FrameCfg), C.c_int]),
        "sru_dev_patch_buf": (P(C.c_uint8), [VP, C.c_int]),
        "sru_dev_submit_patches": (C.c_int, [VP, C.c_int, C.c_uint32]),
        "sru_dev_start": (C.c_int, [VP, C.c_int, C.c_uint32, C.c_int]),
        "sru_dev_wait": (C.c_int, [VP, C.c_double, P(FrameStats)]),
        "sru_dev_read_frame": (P(C.c_uint8), [VP, C.c_int, C.c_uint32, C.c_uint32]),
        "sru_dev_last_dma_s": (C.c_double, [VP]),
    }
    for name, (res, args) in sig.items():
        f = getattr(lib, name)
        f.restype = res
        f.argtypes = args
    _LIBS[key] = lib
    return lib


def _check(lib: C.CDLL, rc: int, what: str) -> None:
    if rc != 0:
        msg = lib.sru_rt_last_error().decode("utf-8", "replace")
        raise RtError(f"{what}：{msg}")


# --------------------------------------------------------------------------- 资产

class Asset:
    """C 解析的 `.sru`（只读）。"""

    def __init__(self, path, mock: bool = True) -> None:
        self.lib = load(mock)
        self._h = C.c_void_p()
        _check(self.lib, self.lib.sru_asset_load(str(path).encode("utf-8"), C.byref(self._h)),
               f"读资产 {path}")

    def close(self) -> None:
        if self._h:
            self.lib.sru_asset_free(self._h)
            self._h = C.c_void_p()

    def __del__(self) -> None:          # pragma: no cover - 析构时机由解释器决定
        try:
            self.close()
        except Exception:
            pass

    @property
    def handle(self) -> C.c_void_p:
        return self._h

    def info(self) -> dict:
        i = AssetInfo()
        _check(self.lib, self.lib.sru_asset_get_info(self._h, C.byref(i)), "资产信息")
        return {n: int(getattr(i, n)) for n, _ in AssetInfo._fields_}

    def image(self) -> tuple[bytes, dict]:
        """`(映像字节, 各区字偏移)`，对照 `ddrimage.build_image`。"""
        img = Image()
        _check(self.lib, self.lib.sru_asset_build_image(self._h, C.byref(img)), "排映像")
        try:
            data = C.string_at(img.data, img.bytes) if img.bytes else b""
            meta = {n: int(getattr(img, n)) for n, _ in Image._fields_ if n != "data"}
        finally:
            self.lib.sru_image_free(C.byref(img))
        return data, meta

    def cfg(self, tex_base: int = TEX_BASE) -> dict:
        img = Image()
        _check(self.lib, self.lib.sru_asset_build_image(self._h, C.byref(img)), "排映像")
        try:
            cfg = AssetCfg()
            _check(self.lib, self.lib.sru_asset_cfg(self._h, C.byref(img), tex_base,
                                                    C.byref(cfg)), "资产配置")
        finally:
            self.lib.sru_image_free(C.byref(img))
        return {n: int(getattr(cfg, n)) for n, _ in AssetCfg._fields_}

    def tables_struct(self) -> Tables:
        t = Tables()
        _check(self.lib, self.lib.sru_asset_tables(self._h, C.byref(t)), "建表")
        return t

    def tables(self) -> dict:
        return tables_to_dict(self.tables_struct())


def tables_to_dict(t: Tables) -> dict:
    out = {n: np.ctypeslib.as_array(getattr(t, n)).astype(np.int64).copy()
           for n in ("lut", "rlut", "pm", "s2l", "l2s", "rsq")}
    mat = np.ctypeslib.as_array(t.mat).astype(np.uint64)
    out["mat"] = [sum(int(mat[i, k]) << (32 * k) for k in range(MAT_WORDS))
                  for i in range(MAT_ROWS)]
    return out


def const_tables(mock: bool = True) -> Tables:
    lib = load(mock)
    t = Tables()
    lib.sru_tables_init(C.byref(t))
    return t


def shade_struct(scfg: dict) -> Shade:
    """`tools.rtl.cases_core` 的 scfg 字典 → `Shade`。"""
    s = Shade()
    for i in range(3):
        for k, a in enumerate("xyz"):
            s.light_dir[i][k] = int(scfg[f"l{i}{a}"])
        for c in range(3):
            s.light_w[i][c] = int(scfg[f"w_{i}_{c}"])
    for k, a in enumerate(("hx", "hy", "hz")):
        s.hemi_dir[k] = int(scfg[a])
    for c, n in enumerate("rgb"):
        s.hemi_sky[c] = int(scfg[f"sky_{n}"])
        s.hemi_ground[c] = int(scfg[f"gnd_{n}"])
    s.inv2f = int(scfg["inv2f"])
    s.width = int(scfg["width"])
    s.height = int(scfg["height"])
    s.bg = int(scfg["bg"])
    s.unlit_eyes = int(scfg["unlit_eyes"])
    return s


def shade_pack(scfg: dict, mock: bool = True) -> list[int]:
    lib = load(mock)
    words = (C.c_uint32 * SHADE_WORDS)()
    s = shade_struct(scfg)
    _check(lib, lib.sru_shade_pack(C.byref(s), words), "打包着色配置")
    return [int(w) for w in words]


# --------------------------------------------------------------------------- 设备

class Device:
    """一块板卡（或模拟后端）。用 `with Device(...) as dev:`。"""

    def __init__(self, mock: bool = False) -> None:
        self.lib = load(mock)
        self._h = C.c_void_p()
        _check(self.lib, self.lib.sru_dev_open(C.byref(self._h)), "打开设备")

    def close(self) -> None:
        if self._h:
            self.lib.sru_dev_close(self._h)
            self._h = C.c_void_p()

    def __enter__(self) -> "Device":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def info(self) -> dict:
        i = DevInfo()
        _check(self.lib, self.lib.sru_dev_get_info(self._h, C.byref(i)), "设备信息")
        return {n: int(getattr(i, n)) for n, _ in DevInfo._fields_}

    def core_reset(self) -> None:
        _check(self.lib, self.lib.sru_dev_core_reset(self._h), "核心复位")

    def core_read(self, off: int) -> int:
        v = C.c_uint32()
        _check(self.lib, self.lib.sru_dev_core_read(self._h, off, C.byref(v)), "读核心寄存器")
        return int(v.value)

    def ddr_write(self, ch: int, byte_addr: int, data: bytes) -> float:
        buf = C.create_string_buffer(bytes(data), len(data))
        _check(self.lib, self.lib.sru_dev_ddr_write(self._h, ch, byte_addr, buf, len(data)),
               "DDR 写")
        return float(self.lib.sru_dev_last_dma_s(self._h))

    def ddr_read(self, ch: int, byte_addr: int, length: int) -> bytes:
        buf = C.create_string_buffer(length)
        _check(self.lib, self.lib.sru_dev_ddr_read(self._h, ch, byte_addr, buf, length),
               "DDR 读")
        return buf.raw

    def load_asset(self, asset: Asset, tex_base: int = TEX_BASE) -> dict:
        cfg = AssetCfg()
        _check(self.lib, self.lib.sru_dev_load_asset(self._h, asset.handle, tex_base,
                                                     C.byref(cfg)), "装资产")
        return {n: int(getattr(cfg, n)) for n, _ in AssetCfg._fields_}

    def write_tables(self, t: Tables) -> None:
        _check(self.lib, self.lib.sru_dev_write_tables(self._h, C.byref(t)), "写表")

    def update_tables(self, t: Tables, pm_rows: int = 0, mat_rows: int = 0) -> int:
        """只写与片上现有内容不同的行（换资产用），返回写了的行数。

        pm_rows / mat_rows：资产只用得到的面片表 / 材质表行数（0 = 整张），其余行不比不写。"""
        n = C.c_uint32()
        _check(self.lib, self.lib.sru_dev_update_tables(self._h, C.byref(t), pm_rows, mat_rows,
                                                        C.byref(n)), "增量写表")
        return int(n.value)

    def set_frame(self, *, cam: dict, switches: int, asset_cfg: dict, scfg: dict,
                  gbuf_base: int = GBUF_BASE, verify: bool = True) -> None:
        f = FrameCfg()
        for n, _ in Camera._fields_:
            setattr(f.cam, n, int(cam[n]))
        f.switches = int(switches)
        for n, _ in AssetCfg._fields_:
            setattr(f.asset, n, int(asset_cfg.get(n, 0)))
        f.gbuf_base = int(gbuf_base)
        f.shade = shade_struct(scfg)
        _check(self.lib, self.lib.sru_dev_set_frame(self._h, C.byref(f), int(verify)),
               "写每帧参数")

    def submit_patches(self, slot: int, table: bytes) -> float:
        n = len(table) // PATCH_BYTES
        if n * PATCH_BYTES != len(table) or not 0 < n <= MAX_PATCHES:
            raise ValueError(f"根面片表 {len(table)} 字节不是 1..{MAX_PATCHES} 片")
        buf = self.lib.sru_dev_patch_buf(self._h, slot)
        C.memmove(buf, table, len(table))
        _check(self.lib, self.lib.sru_dev_submit_patches(self._h, slot, n), "送根面片表")
        return float(self.lib.sru_dev_last_dma_s(self._h))

    def render(self, slot: int, count: int, fb_slot: int, timeout: float = 10.0) -> dict:
        _check(self.lib, self.lib.sru_dev_start(self._h, slot, count, fb_slot), "启动")
        st = FrameStats()
        rc = self.lib.sru_dev_wait(self._h, timeout, C.byref(st))
        stats = {n: (float(getattr(st, n)) if n == "host_wait_s" else int(getattr(st, n)))
                 for n, _ in FrameStats._fields_}
        _check(self.lib, rc, "等完成")
        return stats

    def read_frame(self, fb_slot: int, width: int, height: int) -> tuple[bytes, float]:
        p = self.lib.sru_dev_read_frame(self._h, fb_slot, width, height)
        if not p:
            _check(self.lib, -1, "读帧")
        return C.string_at(p, width * height * 4), float(self.lib.sru_dev_last_dma_s(self._h))
