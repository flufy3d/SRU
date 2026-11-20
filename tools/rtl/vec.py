#!/usr/bin/env python
"""RTL 测试向量的文件格式 `sru-vec-1`（Python 侧实现）。

一个向量 = 一个二进制文件 `X.bin` + 一个同名 JSON 头 `X.json`。二进制文件只有记录，
没有文件头、没有分隔；记录由若干字段按声明顺序首尾相接，末尾补 0x00 到 4 字节的倍数：

  - 每个字段占 nbytes = ceil(bits / 8) 字节，大端（高位字节在前），二进制补码；
    有符号字段符号扩展到整字节，无符号字段高位补 0；
  - 第 i 个字段在记录里的字节偏移是 byte_offset，它的最低位在整条记录（按大端整数看）
    的第 lsb = 8 * (record_bytes - byte_offset - nbytes) 位。

SystemVerilog 侧 `logic [record_bytes*8-1:0] rec; $fread(rec, fd);` 读一条记录后，
字段值就是 `rec[lsb +: bits]`。JSON 头记录格式名、记录字节数、条数、字段表、
金模型函数名（source）、git 短哈希（有未提交改动时带 `-dirty`）和调用者参数。

本文件是工具，不是金模型；不 import `sru`。用法：

    from tools.rtl import vec
    vec.write_vec("tmp/vec/dice.bin", fields, columns,
                  source="sru.core.patch.dice", params={"scene": "teapot"})
    hdr, cols = vec.read_vec("tmp/vec/dice.bin")
    res = vec.compare(fields, expected, got, mode="sorted", key=["patch"])
"""

from __future__ import annotations

import json
import operator
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

FORMAT = "sru-vec-1"
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


# --------------------------------------------------------------------------- 字段

@dataclass(frozen=True)
class Field:
    """一个记录字段：名字（合法标识符）、位宽（>= 1）、是否有符号。"""

    name: str
    bits: int
    signed: bool

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _NAME_RE.match(self.name):
            raise ValueError(f"字段名不是合法标识符：{self.name!r}")
        if not isinstance(self.bits, int) or isinstance(self.bits, bool) or self.bits < 1:
            raise ValueError(f"字段 {self.name} 的位宽必须是 >= 1 的整数：{self.bits!r}")
        if not isinstance(self.signed, (bool, np.bool_)):
            raise ValueError(f"字段 {self.name} 的 signed 必须是 bool：{self.signed!r}")


def _validate_fields(fields) -> list[Field]:
    fields = list(fields)
    if not fields:
        raise ValueError("至少要有一个字段")
    seen: set[str] = set()
    for f in fields:
        if not isinstance(f, Field):
            raise ValueError(f"字段必须是 Field：{f!r}")
        if f.name in seen:
            raise ValueError(f"字段名重复：{f.name}")
        seen.add(f.name)
    return fields


def _nbytes(bits: int) -> int:
    return (bits + 7) // 8


def record_bytes(fields) -> int:
    """记录字节数：各字段字节数之和向上取整到 4 的倍数。"""
    fields = _validate_fields(fields)
    total = sum(_nbytes(f.bits) for f in fields)
    return (total + 3) & ~3


def field_layout(fields) -> list[dict]:
    """每个字段在记录里的名字、位宽、有符号性、字节数、字节偏移和最低位位置。"""
    fields = _validate_fields(fields)
    rb = (sum(_nbytes(f.bits) for f in fields) + 3) & ~3
    out = []
    off = 0
    for f in fields:
        nb = _nbytes(f.bits)
        out.append({
            "name": f.name,
            "bits": f.bits,
            "signed": bool(f.signed),
            "nbytes": nb,
            "byte_offset": off,
            "lsb": 8 * (rb - off - nb),
        })
        off += nb
    return out


# --------------------------------------------------------------------------- 打包

def _columns_checked(fields: list[Field], columns: dict) -> dict:
    names = [f.name for f in fields]
    if not isinstance(columns, dict):
        raise ValueError("columns 必须是 {字段名: 数组} 的字典")
    missing = [n for n in names if n not in columns]
    extra = [k for k in columns if k not in set(names)]
    if missing:
        raise ValueError(f"columns 缺少字段：{missing}")
    if extra:
        raise ValueError(f"columns 多出字段：{extra}")
    lens = {len(np.asarray(columns[n])) for n in names}
    if len(lens) != 1:
        raise ValueError(f"columns 各列长度不等：{ {n: len(np.asarray(columns[n])) for n in names} }")
    return {n: np.asarray(columns[n]) for n in names}


def _range_error(f: Field, count: int, idx: int, value: int) -> ValueError:
    if f.signed:
        lo, hi = -(1 << (f.bits - 1)), (1 << (f.bits - 1)) - 1
    else:
        lo, hi = 0, (1 << f.bits) - 1
    return ValueError(
        f"字段 {f.name}（{f.bits} 位{'有' if f.signed else '无'}符号）"
        f"第 {idx} 条记录的值 {value} 越界：[{lo}, {hi}]，共 {count} 条"
    )


def _field_values(col, f: Field) -> np.ndarray:
    """把一列转成能直接按大端打包的整数数组，并做范围检查。"""
    arr = np.asarray(col)
    n = arr.shape[0]
    if f.signed:
        lo, hi = -(1 << (f.bits - 1)), (1 << (f.bits - 1)) - 1
    else:
        lo, hi = 0, (1 << f.bits) - 1

    if arr.dtype == object:
        if not f.signed and f.bits == 64:
            vals = np.empty(n, dtype=np.uint64)
        else:
            vals = np.empty(n, dtype=np.int64)
        for i in range(n):
            v = operator.index(arr[i])
            if not (lo <= v <= hi):
                raise _range_error(f, n, i, v)
            vals[i] = v
        return vals

    if arr.dtype.kind == "b":
        arr = arr.astype(np.int64)
    if arr.dtype.kind not in "iu":
        raise ValueError(f"字段 {f.name} 的列必须是整数数组，实际 dtype={arr.dtype}")

    if arr.dtype.kind == "u":
        # 无符号输入不可能为负，只需在 uint64 域里查上界。
        u = np.asarray(arr, dtype=np.uint64)
        if hi < (1 << 64) - 1:
            bad = u > np.uint64(hi)
            if bad.any():
                i = int(np.argmax(bad))
                raise _range_error(f, n, i, int(u[i]))
        if not f.signed and f.bits == 64:
            return u
        return u.astype(np.int64)

    # 有符号输入：先在 int64 域里查范围，再按目标位宽决定是否转 uint64。
    vals = np.asarray(arr, dtype=np.int64)
    bad = np.zeros(n, dtype=bool)
    if f.signed:
        if lo > -(1 << 63):
            bad |= vals < lo
        if hi < (1 << 63) - 1:
            bad |= vals > hi
    else:
        bad |= vals < 0
        if f.bits < 64:
            bad |= vals > hi
    if bad.any():
        i = int(np.argmax(bad))
        raise _range_error(f, n, i, int(vals[i]))
    if not f.signed and f.bits == 64:
        return vals.astype(np.uint64)
    return vals


def pack_records(fields, columns) -> np.ndarray:
    """把各列打包成 (count, record_bytes) 的 uint8 记录数组。"""
    fields = _validate_fields(fields)
    cols = _columns_checked(fields, columns)
    rb = record_bytes(fields)
    count = len(cols[fields[0].name])
    out = np.zeros((count, rb), dtype=np.uint8)
    for lay, f in zip(field_layout(fields), fields):
        off, nb = lay["byte_offset"], lay["nbytes"]
        if f.bits <= 64:
            vals = _field_values(cols[f.name], f)
            be = vals.astype(">u8" if (not f.signed and f.bits == 64) else ">i8")
            out[:, off:off + nb] = be.view(np.uint8).reshape(-1, 8)[:, 8 - nb:]
        else:
            arr = np.asarray(cols[f.name], dtype=object)
            for i in range(count):
                v = operator.index(arr[i])
                if f.signed:
                    in_range = -(1 << (f.bits - 1)) <= v <= (1 << (f.bits - 1)) - 1
                else:
                    in_range = 0 <= v <= (1 << f.bits) - 1
                if not in_range:
                    raise _range_error(f, count, i, v)
                out[i, off:off + nb] = np.frombuffer(
                    int(v).to_bytes(nb, "big", signed=f.signed), dtype=np.uint8)
    return out


# --------------------------------------------------------------------------- 解包

def _unpack_fast(rec: np.ndarray, off: int, nb: int, signed: bool) -> np.ndarray:
    count = rec.shape[0]
    if nb == 8:
        buf = np.ascontiguousarray(rec[:, off:off + 8])
        if signed:
            return buf.view(">i8").reshape(-1).astype(np.int64)
        return buf.view(">u8").reshape(-1).astype(np.uint64)
    buf = np.zeros((count, 8), dtype=np.uint8)
    if signed:
        fill = np.where((rec[:, off] & 0x80) != 0, 0xFF, 0x00).astype(np.uint8)
        buf[:, :8 - nb] = fill[:, None]
    buf[:, 8 - nb:] = rec[:, off:off + nb]
    return buf.view(">i8").reshape(-1).astype(np.int64)


def unpack_records(fields, raw) -> dict[str, np.ndarray]:
    """把二进制记录解成 {字段名: 列}。raw 可以是 bytes 或 uint8 数组。"""
    fields = _validate_fields(fields)
    rb = record_bytes(fields)
    if isinstance(raw, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(raw, dtype=np.uint8)
    else:
        arr = np.asarray(raw)
        if arr.dtype != np.uint8:
            arr = arr.astype(np.uint8)
        arr = arr.reshape(-1)
    if arr.size % rb != 0:
        raise ValueError(f"字节数 {arr.size} 不是记录长度 {rb} 的整数倍")
    count = arr.size // rb
    rec = arr.reshape(count, rb)
    out: dict[str, np.ndarray] = {}
    for lay, f in zip(field_layout(fields), fields):
        off, nb = lay["byte_offset"], lay["nbytes"]
        if f.bits <= 64:
            out[f.name] = _unpack_fast(rec, off, nb, f.signed)
        else:
            col = np.empty(count, dtype=object)
            for i in range(count):
                col[i] = int.from_bytes(rec[i, off:off + nb].tobytes(), "big", signed=f.signed)
            out[f.name] = col
    return out


# --------------------------------------------------------------------------- 文件

def _json_path(path) -> Path:
    return Path(path).with_suffix(".json")


def _git_rev() -> str:
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                             capture_output=True, text=True, timeout=10)
        if rev.returncode != 0 or not rev.stdout.strip():
            return "unknown"
        sha = rev.stdout.strip()
        st = subprocess.run(["git", "status", "--porcelain"], cwd=REPO,
                            capture_output=True, text=True, timeout=10)
        if st.returncode == 0 and st.stdout.strip():
            return sha + "-dirty"
        return sha
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def write_vec(path, fields, columns, *, source: str, params: dict | None = None) -> dict:
    """写 `.bin` 与同名 `.json` 头，返回写出的头。"""
    fields = _validate_fields(fields)
    raw = pack_records(fields, columns)
    header = {
        "format": FORMAT,
        "record_bytes": int(raw.shape[1]),
        "count": int(raw.shape[0]),
        "fields": [{"name": f.name, "bits": f.bits, "signed": bool(f.signed)} for f in fields],
        "source": str(source),
        "git": _git_rev(),
        "params": {} if params is None else params,
    }
    p = Path(path)
    p.write_bytes(raw.tobytes())
    _json_path(p).write_text(
        json.dumps(header, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return header


def _header_fields(header: dict) -> list[Field]:
    try:
        return [Field(str(d["name"]), int(d["bits"]), bool(d["signed"]))
                for d in header["fields"]]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"JSON 头的 fields 不合法：{exc}") from exc


def read_vec(path) -> tuple[dict, dict[str, np.ndarray]]:
    """读 `.json` 头与 `.bin`，返回 (头, 各列)。"""
    p = Path(path)
    try:
        header = json.loads(_json_path(p).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON 头不是合法 JSON：{exc}") from exc
    if header.get("format") != FORMAT:
        raise ValueError(f"格式不是 {FORMAT}：{header.get('format')!r}")
    fields = _header_fields(header)
    rb = record_bytes(fields)
    if int(header["record_bytes"]) != rb:
        raise ValueError(f"头里的 record_bytes={header['record_bytes']} 与字段表算出的 {rb} 不符")
    data = p.read_bytes()
    count = int(header["count"])
    if len(data) != count * rb:
        raise ValueError(f"文件大小 {len(data)} 字节 != count {count} × record_bytes {rb}")
    return header, unpack_records(fields, data)


def read_raw(path, fields) -> dict[str, np.ndarray]:
    """只读 `.bin`（仿真输出没有 JSON 头）。"""
    fields = _validate_fields(fields)
    return unpack_records(fields, Path(path).read_bytes())


# --------------------------------------------------------------------------- 比较

@dataclass
class CompareResult:
    ok: bool
    n_expected: int
    n_actual: int
    n_mismatch: int
    mismatches: list[dict]

    def report(self) -> str:
        lines = [
            f"记录数：期望 {self.n_expected}，实际 {self.n_actual}；"
            f"不一致 {self.n_mismatch} 条",
        ]
        if self.ok:
            lines.append("结果：一致")
        else:
            lines.append("结果：不一致")
        for m in self.mismatches:
            e, a = m["expected"], m["actual"]
            lines.append(
                f"  [{m['index']}] {m['field']}：期望 {e} ({e:#x})，实际 {a} ({a:#x})")
        return "\n".join(lines)


def _sort_index(fields: list[Field], cols: dict[str, np.ndarray],
                key: list[str] | None) -> np.ndarray:
    names = [f.name for f in fields]
    if key is None:
        order = list(names)
    else:
        key = list(key)
        unknown = [k for k in key if k not in set(names)]
        if unknown:
            raise ValueError(f"排序键里有未声明的字段：{unknown}")
        if len(set(key)) != len(key):
            raise ValueError(f"排序键里有重复字段：{key}")
        order = key + [n for n in names if n not in set(key)]
    if not order:
        return np.arange(0, dtype=np.int64)
    if any(cols[n].dtype == object for n in order):
        n = len(cols[order[0]])
        return np.asarray(sorted(
            range(n), key=lambda i: tuple(int(cols[nm][i]) for nm in order)), dtype=np.int64)
    # np.lexsort 最后一个键最优先，所以把主键放最后。
    return np.lexsort([cols[n] for n in reversed(order)])


def compare(fields, expected, actual, *, mode: str = "ordered",
            key: list[str] | None = None, max_report: int = 10) -> CompareResult:
    """逐字段比较两组记录，返回 CompareResult。"""
    fields = _validate_fields(fields)
    if mode not in ("ordered", "sorted"):
        raise ValueError(f"mode 只能是 'ordered' 或 'sorted'，实际 {mode!r}")
    if max_report < 0:
        raise ValueError(f"max_report 不能为负：{max_report}")
    names = [f.name for f in fields]
    exp_cols, act_cols = {}, {}
    for label, src, dst in (("expected", expected, exp_cols), ("actual", actual, act_cols)):
        for n in names:
            if n not in src:
                raise ValueError(f"{label} 缺少字段：{n}")
            a = np.asarray(src[n])
            if a.ndim != 1:
                raise ValueError(f"{label}[{n}] 必须是一维数组，实际形状 {a.shape}")
            dst[n] = a
    n_exp = len(exp_cols[names[0]]) if names else 0
    n_act = len(act_cols[names[0]]) if names else 0

    if mode == "sorted":
        ie = _sort_index(fields, exp_cols, key)
        ia = _sort_index(fields, act_cols, key)
        exps = [exp_cols[n][ie] for n in names]
        acts = [act_cols[n][ia] for n in names]
    else:
        exps = [exp_cols[n] for n in names]
        acts = [act_cols[n] for n in names]

    n = min(n_exp, n_act)
    diff = np.zeros(n, dtype=bool)
    rec_idx: list[np.ndarray] = []
    fld_idx: list[np.ndarray] = []
    exp_at: list[np.ndarray] = []
    act_at: list[np.ndarray] = []
    for fi, (f, ev, av) in enumerate(zip(fields, exps, acts)):
        ev, av = ev[:n], av[:n]
        if ev.dtype == object or av.dtype == object:
            neq = np.array([int(x) != int(y) for x, y in zip(ev, av)], dtype=bool)
        else:
            neq = ev != av
        diff |= neq
        idx = np.flatnonzero(neq)
        if idx.size > max_report:
            idx = idx[:max_report]
        if idx.size:
            rec_idx.append(idx)
            fld_idx.append(np.full(idx.size, fi, dtype=np.int64))
            exp_at.append(ev[idx])
            act_at.append(av[idx])

    mismatches: list[dict] = []
    if rec_idx:
        ri = np.concatenate(rec_idx)
        fii = np.concatenate(fld_idx)
        ea = np.concatenate(exp_at)
        aa = np.concatenate(act_at)
        order = np.lexsort((fii, ri))[:max_report]
        for k in order:
            mismatches.append({
                "index": int(ri[k]),
                "field": fields[int(fii[k])].name,
                "expected": int(ea[k]),
                "actual": int(aa[k]),
            })

    n_mismatch = int(diff.sum())
    ok = (n_exp == n_act) and n_mismatch == 0
    return CompareResult(ok=ok, n_expected=n_exp, n_actual=n_act,
                         n_mismatch=n_mismatch, mismatches=mismatches)


# --------------------------------------------------------------------------- SV 头

def write_svh(path, prefix: str, fields) -> None:
    """生成测试平台 `` `include `` 用的 localparam 头（记录字节/位数 + 每字段宽度与 LSB）。"""
    fields = _validate_fields(fields)
    if not isinstance(prefix, str) or not _NAME_RE.match(prefix):
        raise ValueError(f"prefix 不是合法标识符：{prefix!r}")
    P = prefix.upper()
    rb = record_bytes(fields)
    lines = [
        "// 由 tools/rtl/vec.py 生成，不要手改",
        f"localparam int {P}_RB = {rb};      // 记录字节数",
        f"localparam int {P}_RW = {8 * rb};      // 记录位数 = 8 * {P}_RB",
    ]
    for lay in field_layout(fields):
        name = lay["name"].upper()
        lines.append(f"localparam int {P}_{name}_W = {lay['bits']};")
        lines.append(f"localparam int {P}_{name}_LSB = {lay['lsb']};")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
