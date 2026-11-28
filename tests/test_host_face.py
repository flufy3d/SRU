"""面捕收包（运行时库 `board/host/rt_face.c`）与 Python 桥逐位对拍。

核对：
- C 解析 iFacialMocap 文本 / Live Link Face ARKit v6 / MetaHuman v1（251 通道）得到的 52 个系数、头部角、序号、发送时刻
  与 `sru/rig/ipad.py::parse_packet` 相同；
- C 的 ARKit → Motion State 与 `sru/rig/motion.py::arkit_to_motion` 的 float32 结果逐位相同；
- 模拟器（`tools/fake_ipad.py`）两种协议的包、手写的各种写法、随机拼出的报文、坏包；
- 收包线程的丢包 / 乱序计数与 `UDPFaceReceiver` 的规则一致。

已知差别（rt_face.c 文件头）：Python float() 接受的下划线分组和非 ASCII 空白，C 不接受，
随机报文里不生成这两类。`rt` fixture（编模拟后端 DLL）在 tests/conftest.py。
"""

from __future__ import annotations

import math
import random
import socket
import struct
import time

import numpy as np
import pytest

from sru.rig import ipad
from sru.rig.motion import ARKIT_52, arkit_to_motion
from tools import fake_ipad


@pytest.fixture(scope="module")
def face(rt):
    from sru.board import rt_face

    return rt_face


def _same(a: float, b: float) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return a == b and math.copysign(1.0, a) == math.copysign(1.0, b)


def _check(face, data: bytes, camera=(0.0, 0.0, 0.0)) -> None:
    """C 与 Python 对同一个包：要么都失败，要么各字段与 Motion State 逐位相同。"""
    try:
        py = ipad.parse_packet(data, "auto")
    except (ValueError, struct.error) as exc:
        with pytest.raises(ValueError):
            face.parse(data)
        return exc
    c = face.parse(data)
    for i, name in enumerate(ARKIT_52):
        assert _same(c.arkit[i], float(py.arkit.get(name, 0.0))), (data, name)
    for i in range(3):
        assert _same(c.head_deg[i], float(py.head_deg[i])), (data, i)
    assert bool(c.has_seq) == (py.seq is not None), data
    if py.seq is not None:
        assert c.seq == py.seq, data
    assert bool(c.has_sent) == (py.sent_ms is not None), data
    if py.sent_ms is not None:
        assert _same(c.sent_ms, py.sent_ms), data
    m_py = arkit_to_motion(py.arkit, head_deg=py.head_deg, camera=camera).astype(np.float32)
    m_c = face.to_motion(c, camera)
    assert m_c.dtype == np.float32
    np.testing.assert_array_equal(m_c.view(np.uint32), m_py.view(np.uint32), err_msg=repr(data))
    return None


def test_arkit_order(face):
    assert face.arkit_names() == list(ARKIT_52)


def test_fake_sender_packets(face):
    """模拟器两种协议：8 s 一圈的四段动作，各取 400 个时刻。"""
    for i in range(400):
        t = i * 0.0213
        _check(face, fake_ipad.ifacialmocap_packet(t, i, 1.7e12 + i * 16.67))
        _check(face, fake_ipad.livelink_packet(t, i))


def test_handwritten_variants(face):
    cases = [
        b"eyeBlink_L-50.0|eyeBlink_R-25|jawOpen-100|=head#10.5,-20.25,3,0,0,0|",
        b"?eyeBlinkLeft&12.5|mouthSmile_R&80|=head#1&2&3&4&5&6|",                   # v2 的 &
        b"eyeblinkleft-30|MOUTHSMILELEFT-40|mouthsmile_l-10|browInnerUp-1e2|",       # 大小写、指数
        b"  jawOpen-5|jawOpen-7|  |=head#1,2|=foo#1,2,3|=head|",                      # 重复、空段、头部不足 3 项
        b"jawOpen--5|mouthFunnel-+7.5|mouthPucker-.5|mouthClose-5.|tongueOut-abc|",  # 符号、坏值
        b"eyeLookInLeft-80|eyeLookOutRight-20|eyeLookUpLeft-10|eyeLookDownRight-90|",
        b"browOuterUp_L-60|browOuterUp_R-70|browInnerUp-90|browDown_L-5|browDown_R-15|",
        b"mouthFrown_L-33.3|mouthFrown_R-66.6|=head#400,-400,90|",                   # 夹到 [-1, 1]
        b"jawOpen-nan|eyeBlink_L-inf|eyeBlink_R--inf|mouthSmile_L-Infinity|",       # 非有限值照 Python
        b"sru_meta-12,1700000000123.5|jawOpen-40|",
        b"sru_meta&7,99|sru_meta-8,100|",                                             # 只认第一个
        b"sru_meta-x,1|jawOpen-1|", b"sru_meta-5|", b"sru_meta-5,abc|", b"sru_meta-+5, 2.5 ,9|",
        b"=head#a,b,c|", b"=head# 1 , 2 , 3 |", b"|||", b"", b"   ", b"noValueHere|",
        b"jawOpen-1\x00|", b"jawOpen-0x10|", b"jawOpen-1e|", b"jawOpen-e5|", b"jawOpen-.|",
    ]
    for data in cases:
        _check(face, data)
    _check(face, cases[0], camera=(0.25, -3.0, 2.0))                                 # 相机三维照夹
    # 全部 52 个名字都带值
    rng = random.Random(1)
    text = "|".join(f"{n}-{rng.uniform(-20, 120):.3f}" for n in ARKIT_52) + "|=head#3,4,5|"
    _check(face, text.encode())


def test_random_messages(face):
    """随机拼报文：名字（含错名、_L/_R、大小写）、分隔符、数字写法。"""
    rng = random.Random(20261128)
    names = list(ARKIT_52) + ["eyeBlink_L", "eyeBlink_R", "mouthSmile_L", "JAWOPEN", "bogus",
                              "sru_meta", "head", ""]
    nums = ["0", "1", "-1", "100", "50.5", "1e2", "-2.5e-1", ".5", "5.", "+3", "nan", "inf",
            "-inf", "abc", "", " 7 ", "1e400", "-0", "0.0001"]
    for _ in range(3000):
        parts = []
        for _ in range(rng.randint(0, 8)):
            r = rng.random()
            if r < 0.15:
                vals = ",".join(rng.choice(nums) for _ in range(rng.randint(0, 6)))
                parts.append(f"=head#{vals}")
            elif r < 0.25:
                parts.append(f"sru_meta-{rng.choice(nums)},{rng.choice(nums)}")
            else:
                sep = rng.choice(["-", "&", "-", ""])
                pre = rng.choice(["", "?", " "])
                parts.append(f"{pre}{rng.choice(names)}{sep}{rng.choice(nums)}")
        _check(face, ("|".join(parts) + rng.choice(["|", ""])).encode())


def test_livelink_malformed(face):
    good = fake_ipad.livelink_packet(1.0, 42)
    _check(face, good)
    _check(face, good + b"\x00" * 9)                                                 # 尾部多余字节不管
    for cut in (1, 3, 5, 20, 40, len(good) - 1):
        _check(face, good[:cut])                                                     # 截断：两边都失败
    _check(face, bytes([7]) + good[1:])                                              # 版本不对 → 走文本
    bad_count = bytearray(good)
    bad_count[1 + 4 + 13 + 4 + 3 + 16] = 30
    _check(face, bytes(bad_count))
    # 52 条曲线（没有头部角）
    values = np.arange(52, dtype=">f4") / 52
    pkt = struct.pack(">Bi", 6, 0) + struct.pack(">i", 0) + struct.pack(">IfII", 9, 0, 60, 1)
    _check(face, pkt + bytes([52]) + values.tobytes())
    with pytest.raises(ValueError, match="JSON"):
        face.parse(b'{"jawOpen": 1}')


def _mh_packet(curves, pose=None, frame=4358082, device=b"336FD889-2780-4E42-8903-909EE4379844",
               count=None) -> bytes:
    """Live Link Face 1.5+ MetaHuman v1 包（格式同 ipad.py::parse_livelink_mh_udp）。"""
    curves = np.asarray(curves, dtype="<u2")
    n = len(curves) if count is None else count
    pkt = struct.pack("<HH", 1, len(device)) + device + struct.pack("<IfIIH", frame, 0.25, 60, 1, n)
    pkt += curves.tobytes()
    if pose is not None:
        pkt += struct.pack("<6f", *pose)
    return pkt


def test_livelink_metahuman(face):
    """MetaHuman 251 通道：随机通道值与头部姿态、没有姿态、截断、曲线数不对、版本不对。"""
    rng = np.random.default_rng(2026)
    for i in range(300):
        curves = rng.integers(0, 65536, 251)
        if i % 5 == 0:
            curves[rng.random(251) < 0.5] = 0
        pose = tuple(float(x) for x in rng.uniform(-90, 90, 6).astype(np.float32))
        pkt = _mh_packet(curves, pose if i % 7 else None, frame=int(rng.integers(0, 2**32)))
        _check(face, pkt)
        assert face.parse(pkt).protocol == face.LIVELINK_MH
    good = _mh_packet(rng.integers(0, 65536, 251), (15.0, 10.0, 5.0, -5.0, -40.0, 1.0))
    assert len(good) == 584
    c = face.parse(good)
    assert (c.head_deg[0], c.head_deg[1], c.head_deg[2]) == (15.0, -5.0, -10.0)
    _check(face, _mh_packet(np.full(192, 40000)))                                  # 最少 192 条
    _check(face, _mh_packet(np.full(191, 40000)))                                  # 191 条：两边都失败
    _check(face, _mh_packet(np.full(251, 7), count=252))                           # 声明比实际多
    _check(face, good + b"\x00" * 3)
    for cut in (2, 4, 10, 40, 57, 400, 559, 560, 583):
        _check(face, good[:cut])
    _check(face, b"\x02\x00" + good[2:])                                           # 版本 2 → 走文本
    with pytest.raises(ValueError):
        face.parse(b"\x02\x00" + good[2:], "livelink-mh")
    _check(face, b"\x01\x00\x00")                                                  # 不到 4 字节 → 文本


def test_receiver_counts(face):
    """收包线程：最新一包、丢包与乱序计数（规则同 UDPFaceReceiver）。"""
    with face.Receiver(port=0, protocol="auto") as rx:
        pkt, st = rx.latest()
        assert pkt is None and st["packets"] == 0
        seqs = [0, 1, 2, 5, 4, 6, 6, 10]               # 跳 2 个、乱序 1、重复 1、再跳 3 个
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for q in seqs:
            s.sendto(fake_ipad.ifacialmocap_packet(0.5, q, 1000.0 + q), ("127.0.0.1", rx.port))
            time.sleep(0.01)
        s.sendto(b"\x06\x00", ("127.0.0.1", rx.port))  # 坏包
        s.close()
        deadline = time.time() + 3.0
        while time.time() < deadline:
            pkt, st = rx.latest()
            if st["packets"] + st["bad"] == len(seqs) + 1:
                break
            time.sleep(0.02)
        assert st == {"packets": len(seqs), "bad": 1, "seq_gaps": 2 + 3, "reordered": 2}
        assert pkt is not None and pkt.seq == 10 and pkt.sent_ms == 1010.0
        assert abs(pkt.recv_ms - time.time() * 1000.0) < 5000.0


def test_wall_clock(face):
    assert abs(face.wall_ms() - time.time() * 1000.0) < 100.0
