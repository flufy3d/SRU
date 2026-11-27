"""渲染核心 `sru_core` 的寄存器表（名字 → 字节偏移、位域）。

一张表两处用：`rtl/src/top/sru_core.sv` 的 `R_*` 字地址 localparam、测试平台的向量
（`tools/rtl/cases_core.py`）与以后的主机工具都从这里取，不在多处手抄数字。
`tests/test_core_regs.py` 核对 RTL / 测试平台里的常数与这张表一致。

约定与外壳的核心窗口相同（`docs/board.md` 第 2.2 节）：

- 偏移是 BAR0 核心窗口内的**字节**偏移（`csr_addr` 是字地址 = 偏移 / 4）；
- 32 位寄存器，未列出的地址读 0、写忽略；
- `csr_rdata` 在读请求的下一拍有效；
- 位域 `lsb` / `width` 从 0 起。

`ID` 的高 16 位是接口版本（1），低 16 位是核心标识（`0x5301`，与 `core_id` 相同）。
"""

from __future__ import annotations

from dataclasses import dataclass, field as _dataclass_field


@dataclass(frozen=True)
class Field:
    """一个寄存器里的位域（从 LSB 起）。"""

    name: str
    lsb: int
    width: int

    @property
    def mask(self) -> int:
        return ((1 << self.width) - 1) << self.lsb


@dataclass(frozen=True)
class Reg:
    """一个 32 位寄存器。"""

    name: str
    offset: int
    access: str                       # "rw" / "ro" / "wo"
    fields: tuple = _dataclass_field(default_factory=tuple)
    note: str = ""

    @property
    def addr(self) -> int:
        """字地址（写进 `csr_addr`）。"""
        return self.offset // 4

    def field(self, name: str) -> Field:
        for f in self.fields:
            if f.name == name:
                return f
        raise KeyError(f"{self.name} 没有位域 {name}")


# --------------------------------------------------------------------------- 常数

ID_VALUE = 0x0001_5301            # {16'h0001, 16'h5301}
CORE_ID = 0x5301
INTERFACE_VERSION = 0x0001
CLK_HZ = 150_000_000

# 表写入口的 `TBL_SEL` 取值（写 `TBL_WE` 时给对应的表一个单拍写使能）。
TBL_LUT = 0
TBL_RLUT = 1
TBL_PM = 2
TBL_MAT = 3
TBL_S2L = 4
TBL_L2S = 5
TBL_RSQ = 6

TABLE_NAMES = {
    TBL_LUT: "lut",
    TBL_RLUT: "rlut",
    TBL_PM: "pm",
    TBL_MAT: "mat",
    TBL_S2L: "s2l",
    TBL_L2S: "l2s",
    TBL_RSQ: "rsq",
}

# 每张表的项数与每项位宽（超过 32 位的表用 `TBL_WDATA0..7` 拼）。
TABLE_ROWS = {"lut": 256, "rlut": 256, "pm": 16384, "mat": 64,
              "s2l": 256, "l2s": 257, "rsq": 256}
TABLE_BITS = {"lut": 10, "rlut": 20, "pm": 8, "mat": 256,
              "s2l": 16, "l2s": 8, "rsq": 20}
TABLE_SEL = {name: sel for sel, name in TABLE_NAMES.items()}

# `STATUS` 的位。
STATUS_BUSY = 0
STATUS_DONE = 1
STATUS_ERR_OVERFLOW = 8       # sru_patch_split 的栈溢出
STATUS_ERR_RANGE = 9          # sru_quad_assemble 的坐标越界
STATUS_ERR_STITCH = 10        # sru_stitch 的四个错误标志
STATUS_ERR_DISP = 11          # 位移级的越界 / 步长超宽
STATUS_ERR_OWNER = 12         # 属主复制
STATUS_ERR_COUNT = 13         # sru_frame_writer 的 err_count（s_last 位置）
STATUS_ERR_PATCH_FEED = 14    # sru_patch_feed 的 err（读数据 last 位置）
STATUS_ERR_GD_RANGE = 15      # G-buffer 载荷地址的 bit 25（不允许）

ERROR_BITS = (STATUS_ERR_OVERFLOW, STATUS_ERR_RANGE, STATUS_ERR_STITCH,
              STATUS_ERR_DISP, STATUS_ERR_OWNER, STATUS_ERR_COUNT,
              STATUS_ERR_PATCH_FEED, STATUS_ERR_GD_RANGE)

# `CTRL` 的位。
CTRL_START = 0
CTRL_CLEAR_ERRORS = 1

# `CFG_SWITCH` 的位。
SW_BSPLINE = 0
SW_HIZ_EN = 1
SW_STITCH_EN = 2
SW_DISP_EN = 3
SW_OWNER_EN = 4
SW_COLOR_EN = 5


# --------------------------------------------------------------------------- 寄存器表

def _f(name: str, lsb: int, width: int) -> Field:
    return Field(name, lsb, width)


_SHADER_WORDS = (
    # 灯光方向（cfg_light_dir[143:0]，9 个 16 位有符号 Q1.14）
    ["LIGHT_DIR%d" % i for i in range(5)]
    # 灯光权重（cfg_light_w[188:0]，9 个 21 位无符号 Q12）
    + ["LIGHT_W%d" % i for i in range(6)]
    # 半球光（cfg_hemi_dir[47:0] / cfg_hemi_sky[62:0] / cfg_hemi_ground[62:0]）
    + ["HEMI_DIR0", "HEMI_DIR1", "HEMI_SKY0", "HEMI_SKY1",
       "HEMI_GROUND0", "HEMI_GROUND1"]
    # cfg_inv2f / cfg_w / cfg_h / cfg_bg / cfg_unlit_eyes
    + ["SHADE_INV2F", "SHADE_W", "SHADE_H", "SHADE_BG", "SHADE_UNLIT_EYES"]
)

_SHADER_NOTES = {
    "LIGHT_DIR0": "cfg_light_dir[31:0]：l0x / l0y，各 16 位 Q1.14",
    "LIGHT_DIR1": "cfg_light_dir[63:32]：l0z / l1x",
    "LIGHT_DIR2": "cfg_light_dir[95:64]：l1y / l1z",
    "LIGHT_DIR3": "cfg_light_dir[127:96]：l2x / l2y",
    "LIGHT_DIR4": "cfg_light_dir[143:128]：l2z（只用 [15:0]）",
    "LIGHT_W0": "cfg_light_w[31:0]：l0r / l0g，各 21 位 Q12",
    "LIGHT_W1": "cfg_light_w[63:32]：l0b / l1r（[20:0] / [41:21]）",
    "LIGHT_W2": "cfg_light_w[95:64]：l1g / l1b",
    "LIGHT_W3": "cfg_light_w[127:96]：l2r / l2g",
    "LIGHT_W4": "cfg_light_w[159:128]：l2b / 空",
    "LIGHT_W5": "cfg_light_w[188:160]：[28:0] 有效",
    "HEMI_DIR0": "cfg_hemi_dir[31:0]：hx / hy",
    "HEMI_DIR1": "cfg_hemi_dir[47:32]：hz（[15:0]）",
    "HEMI_SKY0": "cfg_hemi_sky[31:0]：r / g",
    "HEMI_SKY1": "cfg_hemi_sky[62:32]：b（[30:0]）",
    "HEMI_GROUND0": "cfg_hemi_ground[31:0]：r / g",
    "HEMI_GROUND1": "cfg_hemi_ground[62:32]：b（[30:0]）",
    "SHADE_INV2F": "round(2^16 / (2*focal))，<= 256",
    "SHADE_W": "画面宽（像素），800",
    "SHADE_H": "画面高（像素），600",
    "SHADE_BG": "背景灰（8 位）",
    "SHADE_UNLIT_EYES": "[0] 眼睛不受光照",
}


def _build_regs() -> tuple:
    regs = [
        Reg("ID", 0x000, "ro", (), "0x0001_5301（高 16 位接口版本 1，低 16 位核心标识）"),
        Reg("CTRL", 0x004, "wo", (_f("start", CTRL_START, 1),
                                 _f("clear_errors", CTRL_CLEAR_ERRORS, 1)),
            "只写；[0] 启动一帧，[1] 清粘滞错误（空闲时把流水线软复位）"),
        Reg("STATUS", 0x008, "ro",
            (_f("busy", STATUS_BUSY, 1), _f("done", STATUS_DONE, 1),
             _f("err_overflow", STATUS_ERR_OVERFLOW, 1),
             _f("err_range", STATUS_ERR_RANGE, 1),
             _f("err_stitch", STATUS_ERR_STITCH, 1),
             _f("err_disp", STATUS_ERR_DISP, 1),
             _f("err_owner", STATUS_ERR_OWNER, 1),
             _f("err_count", STATUS_ERR_COUNT, 1),
             _f("err_patch_feed", STATUS_ERR_PATCH_FEED, 1),
             _f("err_gd_range", STATUS_ERR_GD_RANGE, 1)),
            "[0] 忙 [1] 完成（启动时清）[15:8] 粘滞错误位"),
        Reg("CLK_HZ", 0x00C, "ro", (), "150000000"),
        Reg("LANES", 0x010, "ro", (), "本核心的填充路数（1 / 2 / 4）"),

        # ---- 每帧参数 ----
        Reg("CAM_FOCAL", 0x020, "rw", (_f("focal", 0, 16),), "焦距（16 位）"),
        Reg("CAM_NEAR16_CTRL", 0x024, "rw", (_f("near16_ctrl", 0, 32),),
            "near * scale * 16"),
        Reg("CAM_NEAR16", 0x028, "rw", (_f("near16", 0, 32),), "near * 16"),
        Reg("CAM_WIDTH", 0x02C, "rw", (_f("width", 0, 12),), "画面宽"),
        Reg("CAM_HEIGHT", 0x030, "rw", (_f("height", 0, 12),), "画面高"),
        Reg("CFG_G_Q4", 0x034, "rw", (_f("g_q4", 0, 8),), "切分密度参数"),
        Reg("CFG_SWITCH", 0x038, "rw",
            (_f("bspline", SW_BSPLINE, 1), _f("hiz_en", SW_HIZ_EN, 1),
             _f("stitch_en", SW_STITCH_EN, 1), _f("disp_en", SW_DISP_EN, 1),
             _f("owner_en", SW_OWNER_EN, 1), _f("color_en", SW_COLOR_EN, 1)),
            "开关位"),
        Reg("CFG_TEX_BASE", 0x03C, "rw", (_f("base", 0, 25),),
            "资产映像的起始字地址"),
        Reg("CFG_DIR_WORDS", 0x040, "rw", (_f("words", 0, 25),),
            "面片目录表的字数"),
        Reg("CFG_BND_BASE", 0x044, "rw", (_f("base", 0, 25),),
            "边界记录表的起始字地址"),
        Reg("CFG_GBUF_BASE", 0x048, "rw", (_f("base", 0, 25),),
            "G-buffer 载荷区（B 路）的起始字地址"),
        Reg("PATCH_BASE", 0x04C, "rw", (_f("base", 0, 25),),
            "根面片表的起始字地址（A 路）"),
        Reg("PATCH_COUNT", 0x050, "rw", (_f("count", 0, 16),), "这一帧的根面片数"),
        Reg("FB_BASE", 0x054, "rw", (_f("base", 0, 25),),
            "帧缓冲的起始字地址（A 路）"),

        # ---- 着色器配置 ----
    ]
    off = 0x060
    for name in _SHADER_WORDS:
        regs.append(Reg(name, off, "rw", (_f("data", 0, 32),),
                        _SHADER_NOTES[name]))
        off += 4

    # ---- 表写入口 ----
    regs += [
        Reg("TBL_SEL", 0x0C0, "rw", (_f("sel", 0, 3),),
            "0 lut / 1 rlut / 2 pm / 3 mat / 4 s2l / 5 l2s / 6 rsq"),
        Reg("TBL_ADDR", 0x0C4, "rw", (_f("addr", 0, 14),), "表内下标"),
        Reg("TBL_WE", 0x0C8, "wo", (_f("we", 0, 1),),
            "写 1 给 `TBL_SEL` 选的表一个单拍写使能"),
    ]
    for i in range(8):
        regs.append(Reg("TBL_WDATA%d" % i, 0x0CC + 4 * i, "rw",
                        (_f("data", 0, 32),),
                        "第 %d 个 32 位数据字（`mat` 需要 8 个）" % i))

    # ---- 只读统计 ----
    regs += [
        Reg("CLEAR_CYCLES", 0x100, "ro", (), "启动到 zbuf_busy 落下的拍数"),
        Reg("RENDER_CYCLES", 0x104, "ro", (), "启动 sru_patch_feed 到 idle 的拍数"),
        Reg("SHADE_CYCLES", 0x108, "ro", (), "start_dump 到帧写完的拍数"),
        Reg("FRAME_CYCLES", 0x10C, "ro", (), "启动到置完成位的拍数"),
        Reg("STAT_QUADS", 0x110, "ro", (), "进到 Hi-Z 这一级的四边形数"),
        Reg("STAT_HIZ_CULLED", 0x114, "ro", (), "被 Hi-Z 剔掉的四边形数"),
        Reg("STAT_SEAM_QUADS", 0x118, "ro", (), "送进填充的缝合三角形数"),
        Reg("STAT_UPD_DROPPED", 0x11C, "ro", (), "Hi-Z 更新事件丢弃数"),
        Reg("ST_TIE_READS", 0x120, "ro", (), "各路并列回读次数之和"),
        Reg("ST_COLOR_LOADS", 0x124, "ro", (), "各路颜色块装载次数之和"),
        Reg("ST_COLOR_WAIT", 0x128, "ro", (), "各路因装载挡住片段的拍数之和"),
        Reg("ST_OWNER_QUERIES", 0x12C, "ro", (), "属主复制的查询次数"),
        Reg("ST_OWNER_EDGE", 0x130, "ro", (), "属主复制：边命中次数"),
        Reg("ST_OWNER_CORNER", 0x134, "ro", (), "属主复制：角点改动次数"),
        Reg("ST_OWNER_WAIT", 0x138, "ro", (), "属主复制等待拍数"),
    ]
    for i in range(4):
        regs.append(Reg("STAT_LANE%d_QUADS" % i, 0x140 + 4 * i, "ro", (),
                        "第 %d 路收到的四边形数（LANES 以外读 0）" % i))
    for i in range(4):
        regs.append(Reg("STAT_LANE%d_FRAGS" % i, 0x150 + 4 * i, "ro", (),
                        "第 %d 路送进 z-buffer 的片段数（LANES 以外读 0）" % i))
    regs += [
        Reg("A_RD_CMDS", 0x160, "ro", (), "A 路读命令数"),
        Reg("A_WR_CMDS", 0x164, "ro", (), "A 路写命令数"),
        Reg("B_RD_CMDS", 0x168, "ro", (), "B 路读命令数"),
        Reg("B_WR_CMDS", 0x16C, "ro", (), "B 路写命令数"),
        # 根面片读路径的诊断（查 err_patch_feed 用；每帧启动时清零，计数低 16 位回绕）。
        Reg("PF_DIAG0", 0x170, "ro",
            (_f("rec_idx", 0, 16), _f("word_idx", 20, 2), _f("rx_left", 22, 8),
             _f("last", 30, 1), _f("valid", 31, 1)),
            "sru_patch_feed 第一次置 err 那个字的现场（valid = 0 表示本帧没出错）"),
        Reg("PF_DIAG1", 0x174, "ro", (_f("words", 0, 16), _f("lasts", 16, 16)),
            "sru_patch_feed 收下的读数据字数 / 其中 last = 1 的字数"),
        Reg("PF_DIAG2", 0x178, "ro", (_f("words", 0, 16), _f("lasts", 16, 16)),
            "写进根面片弹性 FIFO 的字数 / 其中 last = 1 的字数"),
        Reg("PF_DIAG3", 0x17C, "ro", (_f("in_words", 0, 16), _f("out_lasts", 16, 16)),
            "sru_rd_adapt 从外壳 A 路收下的读数据字数 / 送出且 last = 1 的字数"),
    ]
    return tuple(regs)


REGS = _build_regs()
BY_NAME = {r.name: r for r in REGS}
BY_OFFSET = {r.offset: r for r in REGS}


def reg(name: str) -> Reg:
    return BY_NAME[name]


def offset(name: str) -> int:
    return BY_NAME[name].offset


def addr(name: str) -> int:
    """字地址（`csr_addr` 的值）。"""
    return BY_NAME[name].addr


def field(name: str, field_name: str) -> Field:
    return BY_NAME[name].field(field_name)


def bits(name: str, field_name: str, value: int) -> int:
    """把 `value` 放到寄存器 `name` 的位域 `field_name` 上（其余位 0）。"""
    f = field(name, field_name)
    return (int(value) & ((1 << f.width) - 1)) << f.lsb


def is_error(status: int) -> bool:
    return any((status >> b) & 1 for b in ERROR_BITS)


def markdown_table() -> str:
    """本文档用的寄存器表（`docs/board.md` 3.8 节由它生成）。"""
    lines = ["| 偏移 | 名称 | 读写 | 说明 |", "|---|---|---|---|"]
    rw = {"rw": "RW", "ro": "RO", "wo": "WO"}
    for r in REGS:
        note = r.note
        if r.fields:
            note = "；".join(
                "%s[%d]" % (f.name, f.lsb) if f.width == 1
                else "%s[%d:%d]" % (f.name, f.lsb + f.width - 1, f.lsb)
                for f in r.fields) + ("；" + note if note else "")
        lines.append("| `0x%03X` | `%s` | %s | %s |"
                     % (r.offset, r.name, rw[r.access], note))
    return "\n".join(lines)


if __name__ == "__main__":       # pragma: no cover - 手工生成文档用
    print(markdown_table())
