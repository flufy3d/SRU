#!/usr/bin/env python
"""从金模型生成 RTL 用的常数表。

现在只有一张：位宽阈值表 `rtl/src/dice/sru_bw_thresh.svh`。

    python -m tools.rtl.gen_consts          # 重新生成 rtl/src/dice/sru_bw_thresh.svh

`fill._bw_exceed_threshold(ku, kv)` 给出「`patch.required_bits(ca, ku, kv, "bezier")`
超过 `golden.DICER_REG_BITS` 的最小 ca」。RTL 的 `sru_patch_split` 判位宽时只做一次
`max_abs_rel >= bw_thresh(ku,kv)` 的比较，表里的常数必须与金模型逐位一致，所以由本
工具生成、提交，`tests/test_rtl_split.py` 断言文件内容与 `bw_thresh_svh()` 相同。
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sru.core import golden, patch  # noqa: E402

OUT = REPO / "rtl" / "src" / "dice" / "sru_bw_thresh.svh"

# ku、kv 的取值范围：1..KC（金模型 `golden.K_CAP`）；0 在 RTL 里被钳到 1，不进表。
KU_MIN, KU_MAX = 1, 4
THRESH_BITS = 48                 # 与 sru_patch_split 的 CW 一致（阈值 < 2^48）


def _thresh(ku: int, kv: int) -> int:
    from sru.core import fill
    return int(fill._bw_exceed_threshold(ku, kv))


def bw_thresh_svh() -> str:
    """`rtl/src/dice/sru_bw_thresh.svh` 的完整内容（逐字）。"""
    vals = {}
    for ku in range(KU_MIN, KU_MAX + 1):
        for kv in range(KU_MIN, KU_MAX + 1):
            thr = _thresh(ku, kv)
            if not 0 <= thr < (1 << THRESH_BITS):
                raise AssertionError(
                    f"阈值 [{ku}][{kv}] = {thr} 不在 [0, 2^{THRESH_BITS}) 内，"
                    f"CW = {THRESH_BITS} 放不下")
            vals[(ku, kv)] = thr

    coef_ok = all(int(patch.required_bits_coef(ku, kv, "bezier")) > 0
                  for ku in range(KU_MIN, KU_MAX + 1)
                  for kv in range(KU_MIN, KU_MAX + 1))
    if not coef_ok:
        raise AssertionError("required_bits_coef 出现非正系数，阈值表不再单调")

    # 自检 `case ({ku, kv})` 的解码：ku、kv 各 3 位，选择子是 ku*8 + kv。按这个解码把
    # 表重读一遍，与金模型的阈值逐项相同；表外的选择子（ku/kv = 0 或 5..7）落 default。
    table = {ku * 8 + kv: vals[(ku, kv)]
             for ku in range(KU_MIN, KU_MAX + 1)
             for kv in range(KU_MIN, KU_MAX + 1)}
    all_ones = (1 << THRESH_BITS) - 1
    for ku in range(8):
        for kv in range(8):
            sel = ku * 8 + kv
            got = table.get(sel, all_ones)
            in_table = (KU_MIN <= ku <= KU_MAX and KU_MIN <= kv <= KU_MAX)
            want = vals[(ku, kv)] if in_table else all_ones
            if got != want:
                raise AssertionError(
                    f"bw_thresh 解码自检失败：ku={ku} kv={kv} 选择子 {sel} "
                    f"得到 {got}，应为 {want}")

    lines = [
        "// 由 tools/rtl/gen_consts.py 生成（sru.core.fill._bw_exceed_threshold），不要手改",
        f"// 位宽阈值：max_abs_rel >= bw_thresh(ku, kv) 等价于 "
        f"patch.required_bits(max_abs_rel, ku, kv, \"bezier\") > {golden.DICER_REG_BITS}。",
        "// ku、kv = 1..4（金模型 KC = %d）；default 返回全 1（任何输入都判超）" % golden.K_CAP,
        "function automatic logic [%d:0] bw_thresh(" % (THRESH_BITS - 1),
        "    input logic [2:0] ku,",
        "    input logic [2:0] kv",
        ");",
        "    case ({ku, kv})",
    ]
    for ku in range(KU_MIN, KU_MAX + 1):
        for kv in range(KU_MIN, KU_MAX + 1):
            # case ({ku, kv}) 的选择子是 3 位 ku 拼 3 位 kv，所以键是 ku*8 + kv。
            lines.append(f"        6'd{ku * 8 + kv}: bw_thresh = {THRESH_BITS}'d{vals[(ku, kv)]};")
    lines += [
        f"        default: bw_thresh = {THRESH_BITS}'h{'F' * (THRESH_BITS // 4)};",
        "    endcase",
        "endfunction",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    text = bw_thresh_svh()
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"写入 {OUT.relative_to(REPO).as_posix()}（{len(text.splitlines())} 行）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
