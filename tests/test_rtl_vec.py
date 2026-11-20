"""`tools/rtl/vec.py` 的测试：手工字节、往返、范围检查、对拍、SV 头、速度。"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from tools.rtl import vec
from tools.rtl.vec import Field


# --------------------------------------------------------------------------- 1. 手算例子

def test_hand_computed_example():
    fields = [Field("a", 12, False), Field("b", 48, True), Field("c", 1, False)]
    assert vec.record_bytes(fields) == 12
    assert vec.field_layout(fields) == [
        {"name": "a", "bits": 12, "signed": False, "nbytes": 2, "byte_offset": 0, "lsb": 80},
        {"name": "b", "bits": 48, "signed": True, "nbytes": 6, "byte_offset": 2, "lsb": 32},
        {"name": "c", "bits": 1, "signed": False, "nbytes": 1, "byte_offset": 8, "lsb": 24},
    ]
    raw = vec.pack_records(fields, {
        "a": np.array([0xABC], dtype=np.int64),
        "b": np.array([-2], dtype=np.int64),
        "c": np.array([1], dtype=np.int64),
    })
    assert raw.dtype == np.uint8
    assert raw.shape == (1, 12)
    expected = bytes([0x0A, 0xBC, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFE, 0x01, 0x00, 0x00, 0x00])
    assert raw[0].tobytes() == expected
    cols = vec.unpack_records(fields, expected)
    assert cols["a"].tolist() == [0xABC]
    assert cols["b"].tolist() == [-2]
    assert cols["c"].tolist() == [1]


# --------------------------------------------------------------------------- 2. 往返

def _roundtrip_columns(n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    u64 = ((rng.integers(0, 1 << 62, n, dtype=np.uint64) << np.uint64(2))
           | rng.integers(0, 4, n, dtype=np.uint64))
    u64[0] = 0
    u64[1] = np.uint64(2 ** 64 - 1)
    u64[2] = np.uint64(2 ** 63)
    s64 = rng.integers(-(1 << 63), (1 << 63) - 1, n, dtype=np.int64)
    s64[0] = -(1 << 63)
    s64[1] = (1 << 63) - 1
    s64[2] = 0
    s100 = np.array(
        [int(rng.integers(-(1 << 62), 1 << 62, dtype=np.int64)) * (1 << 37) for _ in range(n)],
        dtype=object)
    s100[0] = -(1 << 99)
    s100[1] = (1 << 99) - 1
    s100[2] = -1
    s100[3] = 0
    return {
        "u1": rng.integers(0, 2, n, dtype=np.int64),
        "u12": rng.integers(0, 1 << 12, n, dtype=np.int64),
        "s48": rng.integers(-(1 << 47), 1 << 47, n, dtype=np.int64),
        "s60": rng.integers(-(1 << 59), 1 << 59, n, dtype=np.int64),
        "u64": u64,
        "s64": s64,
        "s100": s100,
    }


def test_write_read_roundtrip(tmp_path):
    fields = [Field("u1", 1, False), Field("u12", 12, False), Field("s48", 48, True),
              Field("s60", 60, True), Field("u64", 64, False), Field("s64", 64, True),
              Field("s100", 100, True)]
    n = 1000
    cols = _roundtrip_columns(n, seed=20261120)
    path = tmp_path / "roundtrip.bin"
    header = vec.write_vec(path, fields, cols, source="sru.core.patch.dice",
                           params={"scene": "teapot", "rate": 1.0})

    assert header["format"] == "sru-vec-1"
    assert header["count"] == n
    assert header["record_bytes"] == vec.record_bytes(fields)
    assert header["fields"] == [{"name": f.name, "bits": f.bits, "signed": f.signed}
                                for f in fields]
    assert header["source"] == "sru.core.patch.dice"
    assert header["params"] == {"scene": "teapot", "rate": 1.0}
    assert isinstance(header["git"], str) and header["git"]
    assert path.exists() and path.with_suffix(".json").exists()
    assert path.stat().st_size == n * header["record_bytes"]

    header2, got = vec.read_vec(path)
    assert header2 == header
    for f in fields:
        assert len(got[f.name]) == n
        if got[f.name].dtype == object:
            assert list(got[f.name]) == list(cols[f.name])
        else:
            assert np.array_equal(got[f.name], cols[f.name])
    assert got["s64"].dtype == np.int64
    assert got["u64"].dtype == np.uint64
    assert got["u1"].dtype == np.int64
    assert got["s100"].dtype == object


# --------------------------------------------------------------------------- 3. 范围检查

def test_range_checks():
    fields = [Field("s48", 48, True), Field("u12", 12, False)]
    with pytest.raises(ValueError) as ei:
        vec.pack_records(fields, {
            "s48": np.array([0, 1 << 47], dtype=np.int64),
            "u12": np.array([0, 0], dtype=np.int64),
        })
    msg = str(ei.value)
    assert "s48" in msg and "1" in msg and str(1 << 47) in msg

    with pytest.raises(ValueError) as ei:
        vec.pack_records(fields, {
            "s48": np.array([-1], dtype=np.int64),
            "u12": np.array([-1], dtype=np.int64),
        })
    msg = str(ei.value)
    assert "u12" in msg and "0" in msg and "-1" in msg


def test_range_checks_wide_and_extremes():
    fields = [Field("s100", 100, True), Field("u64", 64, False)]
    with pytest.raises(ValueError):
        vec.pack_records(fields, {"s100": np.array([1 << 99], dtype=object),
                                  "u64": np.array([0], dtype=np.uint64)})
    with pytest.raises(ValueError):
        vec.pack_records(fields, {"s100": np.array([0], dtype=object),
                                  "u64": np.array([-1], dtype=np.int64)})
    raw = vec.pack_records(fields, {
        "s100": np.array([-(1 << 99), (1 << 99) - 1], dtype=object),
        "u64": np.array([np.uint64(2 ** 64 - 1), np.uint64(0)], dtype=np.uint64),
    })
    got = vec.unpack_records(fields, raw)
    assert list(got["s100"]) == [-(1 << 99), (1 << 99) - 1]
    assert got["u64"].tolist() == [2 ** 64 - 1, 0]


# --------------------------------------------------------------------------- 4. 顺序对拍

def test_compare_ordered():
    fields = [Field("u12", 12, False), Field("s48", 48, True)]
    rng = np.random.default_rng(5)
    n = 20
    actual = {
        "u12": rng.integers(0, 1 << 12, n, dtype=np.int64),
        "s48": rng.integers(-(1 << 47), 1 << 47, n, dtype=np.int64),
    }
    expected = {k: v.copy() for k, v in actual.items()}
    res = vec.compare(fields, expected, actual)
    assert res.ok and res.n_mismatch == 0 and res.mismatches == []

    expected["s48"][5] ^= 1
    res = vec.compare(fields, expected, actual)
    assert not res.ok
    assert res.n_mismatch == 1
    assert len(res.mismatches) == 1
    m = res.mismatches[0]
    assert m["index"] == 5
    assert m["field"] == "s48"
    assert m["expected"] == int(expected["s48"][5])
    assert m["actual"] == int(actual["s48"][5])
    text = res.report()
    assert "期望" in text and "s48" in text and "(0x" in text


# --------------------------------------------------------------------------- 5. 条数不同

def test_compare_count_mismatch():
    fields = [Field("x", 16, False)]
    expected = {"x": np.array([1, 2, 3, 4, 5], dtype=np.int64)}
    actual = {"x": np.array([1, 2, 3], dtype=np.int64)}
    res = vec.compare(fields, expected, actual)
    assert not res.ok
    assert res.n_expected == 5 and res.n_actual == 3
    assert res.n_mismatch == 0
    assert res.mismatches == []


# --------------------------------------------------------------------------- 6. 排序对拍

def test_compare_sorted():
    fields = [Field("u12", 12, False), Field("s48", 48, True)]
    rng = np.random.default_rng(11)
    n = 200
    expected = {
        "u12": rng.permutation(np.arange(n, dtype=np.int64)) % (1 << 12),
        "s48": rng.integers(-(1 << 47), 1 << 47, n, dtype=np.int64),
    }
    perm = rng.permutation(n)
    actual = {k: v[perm] for k, v in expected.items()}
    assert not vec.compare(fields, expected, actual).ok
    res = vec.compare(fields, expected, actual, mode="sorted")
    assert res.ok and res.n_mismatch == 0
    res = vec.compare(fields, expected, actual, mode="sorted", key=["u12"])
    assert res.ok

    bad = {k: v.copy() for k, v in actual.items()}
    bad["s48"][3] += 1
    res = vec.compare(fields, expected, bad, mode="sorted", key=["u12"])
    assert not res.ok
    assert res.n_mismatch == 1
    assert res.mismatches[0]["field"] == "s48"


def test_compare_sorted_wide_field():
    fields = [Field("k", 16, False), Field("w", 100, True)]
    rng = np.random.default_rng(12)
    n = 50
    expected = {
        "k": np.arange(n, dtype=np.int64),
        "w": np.array([int(rng.integers(-(1 << 62), 1 << 62, dtype=np.int64)) * (1 << 37)
                       for _ in range(n)], dtype=object),
    }
    perm = rng.permutation(n)
    actual = {"k": expected["k"][perm], "w": expected["w"][perm]}
    assert vec.compare(fields, expected, actual, mode="sorted").ok


# --------------------------------------------------------------------------- 7. max_report

def test_max_report():
    fields = [Field("x", 32, False)]
    n = 50
    expected = {"x": np.arange(n, dtype=np.int64)}
    actual = {"x": np.arange(n, dtype=np.int64) + 1}
    res = vec.compare(fields, expected, actual)
    assert not res.ok
    assert res.n_mismatch == 50
    assert len(res.mismatches) == 10
    assert [m["index"] for m in res.mismatches] == list(range(10))
    res2 = vec.compare(fields, expected, actual, max_report=0)
    assert res2.n_mismatch == 50 and res2.mismatches == []


# --------------------------------------------------------------------------- 8. write_svh

def test_write_svh(tmp_path):
    fields = [Field("a", 12, False), Field("b", 48, True), Field("c", 1, False)]
    path = tmp_path / "params.svh"
    vec.write_svh(path, "in", fields)
    text = path.read_text(encoding="utf-8")
    for line in [
        "localparam int IN_RB = 12;",
        "localparam int IN_RW = 96;",
        "localparam int IN_A_W = 12;",
        "localparam int IN_A_LSB = 80;",
        "localparam int IN_B_W = 48;",
        "localparam int IN_B_LSB = 32;",
        "localparam int IN_C_W = 1;",
        "localparam int IN_C_LSB = 24;",
    ]:
        assert line in text


# --------------------------------------------------------------------------- 9. read_raw 长度

def test_read_raw_bad_length(tmp_path):
    fields = [Field("a", 12, False), Field("b", 48, True), Field("c", 1, False)]
    path = tmp_path / "bad.bin"
    path.write_bytes(b"\x00" * 13)
    with pytest.raises(ValueError) as ei:
        vec.read_raw(path, fields)
    msg = str(ei.value)
    assert "13" in msg and "12" in msg


# --------------------------------------------------------------------------- 10. 速度

def test_pack_unpack_speed():
    fields = [Field("f14", 14, False), Field("f16", 16, True), Field("f32", 32, True),
              Field("f48", 48, True), Field("f48b", 48, False), Field("f1", 1, False)]
    n = 1_000_000
    rng = np.random.default_rng(7)
    cols = {
        "f14": rng.integers(0, 1 << 14, n, dtype=np.int64),
        "f16": rng.integers(-(1 << 15), 1 << 15, n, dtype=np.int64),
        "f32": rng.integers(-(1 << 31), 1 << 31, n, dtype=np.int64),
        "f48": rng.integers(-(1 << 47), 1 << 47, n, dtype=np.int64),
        "f48b": rng.integers(0, 1 << 48, n, dtype=np.int64),
        "f1": rng.integers(0, 2, n, dtype=np.int64),
    }
    t0 = time.perf_counter()
    raw = vec.pack_records(fields, cols)
    got = vec.unpack_records(fields, raw)
    dt = time.perf_counter() - t0
    print(f"\n[speed] pack+unpack 100 万条 × 6 字段：{dt:.3f} s")
    for f in fields:
        assert np.array_equal(got[f.name], cols[f.name])
    assert dt < 3.0


# --------------------------------------------------------------------------- 其它格式细节

def test_padding_and_empty(tmp_path):
    fields = [Field("x", 8, False)]
    raw = vec.pack_records(fields, {"x": np.array([1, 2, 3], dtype=np.int64)})
    assert raw.shape == (3, 4)
    assert raw[:, 1:].tolist() == [[0, 0, 0]] * 3

    empty_path = tmp_path / "empty.bin"
    header = vec.write_vec(empty_path, fields, {"x": np.array([], dtype=np.int64)},
                           source="test.empty")
    assert header["count"] == 0
    hdr2, cols = vec.read_vec(empty_path)
    assert hdr2["count"] == 0 and cols["x"].shape == (0,)
    assert vec.read_raw(empty_path, fields)["x"].shape == (0,)


def test_read_vec_rejects_bad_header_and_size(tmp_path):
    fields = [Field("x", 16, False)]
    path = tmp_path / "v.bin"
    vec.write_vec(path, fields, {"x": np.array([1, 2], dtype=np.int64)}, source="test")

    bad = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    bad["format"] = "sru-vec-0"
    path.with_suffix(".json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        vec.read_vec(path)

    good = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    good["format"] = "sru-vec-1"
    path.with_suffix(".json").write_text(json.dumps(good), encoding="utf-8")
    path.write_bytes(b"\x00" * 6)  # count=2, record_bytes=4 -> 需要 8 字节
    with pytest.raises(ValueError):
        vec.read_vec(path)


def test_columns_validation():
    fields = [Field("a", 8, False), Field("b", 8, False)]
    with pytest.raises(ValueError):
        vec.pack_records(fields, {"a": np.array([1])})
    with pytest.raises(ValueError):
        vec.pack_records(fields, {"a": np.array([1]), "b": np.array([1]), "c": np.array([1])})
    with pytest.raises(ValueError):
        vec.pack_records(fields, {"a": np.array([1, 2]), "b": np.array([1])})
