#!/usr/bin/env python
"""生成主机运行时库用的常数表头文件 `board/host/rt_tables.h`。

渲染核心有四张与资产无关的常数表（`sru/board/coreregs.py` 的 `TBL_*`），金模型里
它们由浮点离线算出（sRGB 曲线、倒数、倒平方根）。主机运行时库是 C，不重算浮点，
直接把金模型的整数表抄成数组：

| 头文件里的数组 | 金模型来源 | 写进核心的表 |
|---|---|---|
| `RT_RECIP_LUT[256]` | `sru.core.golden.RECIP_LUT` | `lut` |
| `RT_RSQRT_LUT[256]` | `sru.core.normal._RSQRT_LUT` | `rlut` 与 `rsq` |
| `RT_SRGB_TO_LIN[256]` | `sru.shading.shade._SRGB_TO_LIN` | `s2l` |
| `RT_LIN_TO_SRGB[257]` | `sru.shading.shade._LIN_TO_SRGB` | `l2s` |

另附：

- `RT_BSPLINE_SCALE`（`golden.BSPLINE_SCALE`，`CAM_NEAR16_CTRL` 用）；
- `RT_SHADOW_ALPHA_BY_CLASS`（`shade.SHADOW_ALPHA_BY_CLASS`，材质行缺 `shadow_alpha_q8` 时的默认值）；
- `RT_MAT_*` 材质表一行 256 位的位域（`tools.rtl.cases_shade.MAT_LAYOUT`，与
  `rtl/src/shade/sru_shade.sv` 的 `MAT_*_LSB` 一致）。

用法：

    python -m tools.gen_host_tables            # 重写头文件
    python -m tools.gen_host_tables --check    # 只比较，不一致返回 1

`tests/test_host_rt.py` 用 `--check` 的同一个函数核对头文件没有过时。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

OUT = REPO / "board" / "host" / "rt_tables.h"


def _array(name: str, ctype: str, values) -> str:
    vals = [int(v) for v in values]
    lines = [f"static const {ctype} {name}[{len(vals)}] = {{"]
    for i in range(0, len(vals), 12):
        lines.append("    " + ", ".join(str(v) for v in vals[i:i + 12]) + ",")
    lines.append("};")
    return "\n".join(lines)


def render() -> str:
    from sru.core import golden, normal
    from sru.shading import shade
    import tools.rtl.cases  # noqa: F401  先载入用例表，避免 cases_shade 的循环导入
    from tools.rtl.cases_shade import MAT_LAYOUT

    recip = list(golden.RECIP_LUT)
    rsqrt = list(normal._RSQRT_LUT)
    s2l = list(shade._SRGB_TO_LIN)
    l2s = list(shade._LIN_TO_SRGB)
    if (len(recip), len(rsqrt), len(s2l), len(l2s)) != (256, 256, 256, 257):
        raise ValueError("常数表的项数与核心的表不符")
    parts = [
        "/*",
        " * rt_tables.h — 渲染核心的四张常数表（由 tools/gen_host_tables.py 生成，不要手改）。",
        " *",
        " * 来源（金模型的整数表，逐项照抄）：",
        " *   RT_RECIP_LUT   sru.core.golden.RECIP_LUT        -> 核心表 lut",
        " *   RT_RSQRT_LUT   sru.core.normal._RSQRT_LUT       -> 核心表 rlut 与 rsq",
        " *   RT_SRGB_TO_LIN sru.shading.shade._SRGB_TO_LIN   -> 核心表 s2l",
        " *   RT_LIN_TO_SRGB sru.shading.shade._LIN_TO_SRGB   -> 核心表 l2s",
        " */",
        "#ifndef RT_TABLES_H",
        "#define RT_TABLES_H",
        "",
        "#include <stdint.h>",
        "",
        f"#define RT_BSPLINE_SCALE {int(golden.BSPLINE_SCALE)}",
        "",
        _array("RT_SHADOW_ALPHA_BY_CLASS", "uint32_t", shade.SHADOW_ALPHA_BY_CLASS),
        "",
        "/* 材质表一行（256 位）的位域：最低位与位宽。 */",
        *[f"#define RT_MAT_{name.upper()}_LSB {lsb}\n#define RT_MAT_{name.upper()}_W {w}"
          for name, lsb, w in MAT_LAYOUT],
        "",
        _array("RT_RECIP_LUT", "uint32_t", recip),
        "",
        _array("RT_RSQRT_LUT", "uint32_t", rsqrt),
        "",
        _array("RT_SRGB_TO_LIN", "uint32_t", s2l),
        "",
        _array("RT_LIN_TO_SRGB", "uint32_t", l2s),
        "",
        "#endif",
        "",
    ]
    return "\n".join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="只比较，不写文件")
    args = ap.parse_args(argv)
    text = render()
    if args.check:
        same = OUT.is_file() and OUT.read_text(encoding="utf-8") == text
        print(f"{OUT.relative_to(REPO).as_posix()}：{'一致' if same else '过时'}")
        return 0 if same else 1
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"写出 {OUT.relative_to(REPO).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
