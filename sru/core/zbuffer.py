"""M1.5 z-buffer 读-改-写行为模型（带同像素前递）。

裁决规则（0.7.0，计划书已定事项第 34 条）：深度小者胜；深度相等时比较载荷。
载荷是整数（`int` 或 numpy 整数）时它就是 64 位 G-buffer 字，按整数比较，小者胜
（字非负，所以等价于无符号比较）；载荷不是整数时保持原来的「相等时保留当前值」。
深度与字都相等的写入在硬件可见的输出上不可区分，保留哪一个都一样。因此裁决与
写入顺序无关。
"""

from __future__ import annotations

import numpy as np


def _key_less(a, b) -> bool:
    """载荷的裁决：两者都是整数时返回 a < b，否则返回 False。"""
    if isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer)):
        return int(a) < int(b)
    return False


def _normalize_samples(samples):
    out = []
    for s in samples:
        if isinstance(s, (tuple, list)):
            addr, depth, payload = s[0], s[1], (s[2] if len(s) > 2 else None)
        elif isinstance(s, dict):
            addr = s["addr"] if "addr" in s else s["address"]
            depth = s["depth"]
            payload = s.get("payload", s.get("data", None))
        else:
            addr = getattr(s, "addr", getattr(s, "address", None))
            depth = getattr(s, "depth", None)
            payload = getattr(s, "payload", getattr(s, "data", None))
        out.append((int(addr), int(depth), payload))
    return out


class ZBufferModel:
    def __init__(self, num_pixels, read_latency=1, pipeline_stages=1, forward_depth=0,
                 empty_depth=-1):
        self.num_pixels = int(num_pixels)
        self.read_latency = int(read_latency)
        self.pipeline_stages = int(pipeline_stages)
        self.forward_depth = int(forward_depth)
        self.empty_depth = int(empty_depth)
        self.write_delay = max(1, int(read_latency) + max(0, int(pipeline_stages) - 1))

    def run(self, samples):
        samples = _normalize_samples(samples)
        mem_depth = [self.empty_depth] * self.num_pixels
        mem_payload = [None] * self.num_pixels
        inflight = []  # list of dict: addr, depth, payload, write_time
        D = self.forward_depth

        for t, (addr, depth, payload) in enumerate(samples):
            # 提交已完成的写回
            commit = [e for e in inflight if e["write_time"] <= t]
            for e in commit:
                mem_depth[e["addr"]] = e["depth"]
                mem_payload[e["addr"]] = e["payload"]
            inflight = [e for e in inflight if e["write_time"] > t]

            # 前递：在最近 D 个在途项中找同地址
            cur_depth = None
            cur_payload = None
            found = False
            if D > 0 and inflight:
                recent = inflight[-D:]
                for e in reversed(recent):
                    if e["addr"] == addr:
                        cur_depth = e["depth"]
                        cur_payload = e["payload"]
                        found = True
                        break
            if not found:
                cur_depth = mem_depth[addr]
                cur_payload = mem_payload[addr]

            empty = (cur_depth == self.empty_depth)
            if empty or depth < cur_depth or (depth == cur_depth and _key_less(payload, cur_payload)):
                res_depth = depth
                res_payload = payload
            else:
                # 深度更大、或深度相等且当前载荷的键更小：保持当前值
                res_depth = cur_depth
                res_payload = cur_payload

            inflight.append({
                "addr": addr,
                "depth": res_depth,
                "payload": res_payload,
                "write_time": t + self.write_delay,
            })

        # 提交剩余
        for e in inflight:
            mem_depth[e["addr"]] = e["depth"]
            mem_payload[e["addr"]] = e["payload"]

        return mem_depth, mem_payload


def run_zbuffer(samples, num_pixels, read_latency=1, pipeline_stages=1,
                forward_depth=0, empty_depth=-1):
    model = ZBufferModel(num_pixels, read_latency=read_latency,
                         pipeline_stages=pipeline_stages,
                         forward_depth=forward_depth,
                         empty_depth=empty_depth)
    return model.run(samples)


def pixel_hit_stats(pix):
    pix = np.asarray(pix).ravel()
    N = pix.size
    res = {}
    lags = [1, 2, 3, 4, 8]
    for k in lags:
        if N > k:
            res[f"hit_rate_lag{k}"] = np.mean(pix[k:] == pix[:-k])
        else:
            res[f"hit_rate_lag{k}"] = 0
    # 最长同像素连续命中长度
    if N == 0:
        res["longest_run"] = 0
        return res
    changes = np.concatenate(([True], pix[1:] != pix[:-1]))
    run_starts = np.nonzero(changes)[0]
    run_ends = np.concatenate((run_starts[1:], np.array([N])))
    lengths = run_ends - run_starts
    res["longest_run"] = int(lengths.max()) if lengths.size else 1
    return res


def compare_error_count(depth_out, golden_depth):
    depth_out = np.asarray(depth_out).ravel()
    golden_depth = np.asarray(golden_depth).ravel()
    # 以 golden 为基准；空像素 (-1) 也参与
    return int(np.sum(depth_out != golden_depth))
