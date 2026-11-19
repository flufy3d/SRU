"""双三次 B 样条面片：浮点参考求值与位精确的前向差分切分。

约定（见 docs/spec/primitive-fd-bicubic-v0.md）：

- 一片由 4x4 控制点 ``P[a][b]`` 定义，``a`` 沿 u，``b`` 沿 v，参数域 [0,1]^2。
- 切分步长 h = 2^-k，两个方向各自取 ku、kv，输出 (2^kv + 1) x (2^ku + 1) 个采样点。
- 整数切分的输出带固定比例 ``fd_scale(ku, kv) = 36 * 2^(3ku + 3kv)``：
  36 来自 B 样条基的 1/6（两个方向），2^(3k) 是每个方向的保护位。
  在这个比例下递推没有任何舍入，结果与多项式精确值逐位相等。
- 递推只用加法；初值只用移位和常系数加法（6a = 4a + 2a）。
"""

from __future__ import annotations

import numpy as np
from functools import lru_cache

from . import xp as _xp

# 6 * (B 样条基 -> 幂基)。第 i 行是 t^i 的系数，列是 4 个控制点。
BSPLINE_M6 = np.array(
    [
        [1, 4, 1, 0],
        [-3, 0, 3, 0],
        [3, -6, 3, 0],
        [-1, 3, -3, 1],
    ],
    dtype=np.int64,
)

# 6 * (Bézier 基 -> 幂基)。Bézier 基本身分母为 1，这里统一乘 6 以与 B 样条共用 36 的放大因子
# （fd_scale = 36 * 2^(3ku+3kv)），便于下游不区分基类型。第 i 行是 t^i 的系数，列是 4 个控制点。
BEZIER_M6 = 6 * np.array(
    [
        [1, 0, 0, 0],
        [-3, 3, 0, 0],
        [3, -6, 3, 0],
        [-1, 3, -3, 1],
    ],
    dtype=np.int64,
)

BASIS_MATRICES = {"bspline": BSPLINE_M6, "bezier": BEZIER_M6}


def _basis_matrix(basis: str) -> np.ndarray:
    if basis not in BASIS_MATRICES:
        raise ValueError(f"未知基类型 {basis!r}，可选 {sorted(BASIS_MATRICES)}")
    return BASIS_MATRICES[basis]

def fd_scale(ku: int, kv: int) -> int:
    """整数切分输出相对真实坐标的放大倍数。"""
    return 36 << (3 * ku + 3 * kv)


def fd_init_matrix(k: int) -> np.ndarray:
    """幂基系数 (c0..c3) -> t=0 处的 (f, d1, d2, d3)，整体放大 2^(3k)。"""
    s = 1 << k
    return np.array(
        [
            [s * s * s, 0, 0, 0],
            [0, s * s, s, 1],
            [0, 0, 2 * s, 6],
            [0, 0, 0, 6],
        ],
        dtype=object,
    )


def eval_float(ctrl: np.ndarray, u: np.ndarray, v: np.ndarray, basis: str = "bspline") -> np.ndarray:
    """浮点参考：ctrl (..., 4, 4, C)，u/v 可广播，返回 (..., *u.shape, C)。"""
    m = _basis_matrix(basis).astype(np.float64) / 6.0
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    bu = np.stack([u**i for i in range(4)], axis=-1) @ m  # (..., 4)
    bv = np.stack([v**i for i in range(4)], axis=-1) @ m
    return np.einsum("...a,...b,...abc->...c", bu, bv, np.asarray(ctrl, dtype=np.float64))


from functools import lru_cache


@lru_cache(maxsize=None)
def required_bits_coef(ku: int, kv: int, basis: str = "bspline") -> int:
    """`required_bits` 里 `bound = ctrl_max_abs * coef` 的那个系数（只依赖 ku,kv）。

    抽出来是为了让批量判定 `required_bits(...) > 位数` 退化成一次整数比较：
    调用方每一帧要判上千个子片，逐点调用 `required_bits` 是纯 Python 开销。
    这里的值与 `required_bits` 逐位一致（ca >= 0 时 max(ca*x) = ca*max(x)）。
    """
    m = _basis_matrix(basis).astype(object)
    au = fd_init_matrix(ku) @ m  # (4, 4)
    av = fd_init_matrix(kv) @ m  # (4, 4)
    lu = [int(sum(abs(int(x)) for x in row)) for row in au]
    lv = [int(sum(abs(int(x)) for x in row)) for row in av]

    # 递推过程中寄存器会累积更高阶差分：d_r(t) = sum_{q>=r} C(2^k, q-r) * d_q(0)。
    # 用二项式系数把行绝对值和严格放大，得到每个寄存器在整段递推中的上界。
    def growth(L, k):
        n = 1 << k
        c = [1, n, n * (n - 1) // 2, n * (n - 1) * (n - 2) // 6]
        out = [0, 0, 0, 0]
        for r in range(4):
            for q in range(r, 4):
                out[r] += c[q - r] * L[q]
        return out

    lu_g = growth(lu, ku)
    lv_g = growth(lv, kv)

    coef = 0
    for a in range(4):
        for b in range(4):
            cand = lu_g[a] * lv_g[b]
            if cand > coef:
                coef = cand
    return int(coef)


@lru_cache(maxsize=None)
def required_bits(ctrl_max_abs: int, ku: int, kv: int, basis: str = "bspline") -> int:
    """切分器寄存器位宽的严格上界（含符号位）。

    对给定 (ku, kv, basis)，用 |fd_init_matrix(k) @ M| 的行绝对值和
    作为每个差分寄存器（f, d1, d2, d3 × 两个方向）的严格上界：
    每个方向的 4 个寄存器上界 L[a] = sum_j |(fd_init_matrix(k) @ M)[a, j]|；
    二维寄存器 (a, b) 的上界 = ctrl_max_abs * L_u[a] * L_v[b]。
    fd_init_matrix 已含 2^(3k) 的保护位，行绝对值和保守地覆盖递推过程中
    的二项式增长（C(2^k, r) <= 2^(kr)）。
    """
    bound = int(ctrl_max_abs) * required_bits_coef(int(ku), int(kv), basis)
    if bound < 1:
        bound = 1
    return bound.bit_length() + 1


def dice(ctrl: np.ndarray, ku: int, kv: int, basis: str = "bspline", tangents: bool = False):
    if tangents:
        return dice_with_tangents(ctrl, ku, kv, basis=basis)
    """位精确前向差分切分。

    ctrl: 整数数组 (N, 4, 4, C)。返回 (N, 2^kv + 1, 2^ku + 1, C)，
    数值 = fd_scale(ku, kv) * X(u_i, v_j)，精确无舍入。
    位宽不超过 63 位时用 int64，否则退回 Python 大整数（慢，但仍精确）。
    """
    ctrl = np.asarray(ctrl)
    if not (np.issubdtype(ctrl.dtype, np.integer) or ctrl.dtype == object):
        raise TypeError("dice() 只接受整数控制点；先做定点量化")
    if ctrl.ndim != 4 or ctrl.shape[1:3] != (4, 4):
        raise ValueError("ctrl 形状必须是 (N, 4, 4, C)")
    n, _, _, c = ctrl.shape
    max_abs = int(max(abs(int(ctrl.max())), abs(int(ctrl.min())))) if ctrl.size else 0
    dtype = np.int64 if required_bits(max_abs, ku, kv, basis) <= 63 else object

    m = _basis_matrix(basis).astype(object)
    eu = fd_init_matrix(ku)
    ev = fd_init_matrix(kv)
    mu = (eu @ m).astype(object)
    mv = (ev @ m).astype(object)
    ctrl_o = ctrl.astype(object)
    # d[n, i, j, c]：u 方向第 i 阶差分的 v 方向第 j 阶差分。
    # 用两次矩阵乘法（BLAS）替代 einsum，加速大批量子片。
    if dtype != object:
        # int/float fast path
        N, _, _, C = ctrl.shape
        ctrl_r = np.asarray(ctrl).astype(dtype).transpose(0, 3, 1, 2).reshape(N * C, 4, 4)
        mu64 = np.asarray(mu).astype(dtype)
        mv64 = np.asarray(mv).astype(dtype)
        d_r = mu64 @ ctrl_r @ mv64.T
        d = d_r.reshape(N, C, 4, 4).transpose(0, 2, 3, 1).astype(dtype)
    else:
        d = np.einsum("ia,nabc,jb->nijc", mu, ctrl_o, mv).astype(dtype)

    nu, nv = 1 << ku, 1 << kv
    out = np.empty((n, nv + 1, nu + 1, c), dtype=dtype)
    for j in range(nv + 1):
        row = d[:, :, 0, :].copy()  # (N, 4, C)：本行的 f, du1, du2, du3
        for i in range(nu + 1):
            out[:, j, i] = row[:, 0]
            row[:, 0] += row[:, 1]
            row[:, 1] += row[:, 2]
            row[:, 2] += row[:, 3]
        d[:, :, 0] += d[:, :, 1]
        d[:, :, 1] += d[:, :, 2]
        d[:, :, 2] += d[:, :, 3]
    return out


def max_ctrl_step(ctrl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每片在 u、v 方向上相邻控制点的最大间距，是 |dX/du|、|dX/dv| 的上界。

    均匀三次 B 样条的导数是相邻控制点差的凸组合，所以这个上界是严格的。
    ctrl: (N, 4, 4, C) 浮点。返回两个 (N,) 数组。
    """
    ctrl = np.asarray(ctrl, dtype=np.float64)
    du = np.linalg.norm(ctrl[:, 1:] - ctrl[:, :-1], axis=-1).max(axis=(1, 2))
    dv = np.linalg.norm(ctrl[:, :, 1:] - ctrl[:, :, :-1], axis=-1).max(axis=(1, 2))
    return du, dv



BS2BZ_INT = np.array(
    [[1, 4, 1, 0],
     [0, 4, 2, 0],
     [0, 2, 4, 0],
     [0, 1, 4, 1]],
    dtype=object,
)

BZ2BS_INT = np.array(
    [[6, -7, 2, 0],
     [0, 2, -1, 0],
     [0, -1, 2, 0],
     [0, 2, -7, 6]],
    dtype=object,
)


def _transform_ctrl(ctrl: np.ndarray, M: np.ndarray) -> np.ndarray:
    ctrl = np.asarray(ctrl)
    if ctrl.shape[-2:] == (4, 4):
        tmp = np.einsum("ui,...ij->...uj", M, ctrl.astype(object))
        return np.einsum("vj,...uj->...uv", M, tmp)
    if len(ctrl.shape) >= 3 and ctrl.shape[-3:-1] == (4, 4):
        tmp = np.einsum("ui,...ijc->...ujc", M, ctrl.astype(object))
        return np.einsum("vj,...ujc->...uvc", M, tmp)
    raise ValueError("ctrl 的最后两维必须是 (4, 4)")


def bspline_to_bezier(ctrl: np.ndarray) -> np.ndarray:
    """把均匀三次 B 样条控制点转为等价的 Bézier 控制点（浮点，分母 6）。

    B 样条控制点为整数时，结果一般有分母 6；如需整数控制点，
    请先将 B 样条控制点整体放大 6 倍再调用本函数。
    """
    out = _transform_ctrl(ctrl, BS2BZ_INT)
    return out.astype(np.float64) / 36.0


def bezier_to_bspline(ctrl: np.ndarray) -> np.ndarray:
    """把 Bézier 控制点转为等价的均匀三次 B 样条控制点（整数矩阵，整数输入保持整数）。"""
    out = _transform_ctrl(ctrl, BZ2BS_INT)
    if np.issubdtype(np.asarray(ctrl).dtype, np.integer):
        return out.astype(np.int64)
    return out.astype(np.float64)


def bspline_to_bezier_int(ctrl: np.ndarray) -> np.ndarray:
    """B 样条 -> Bézier 的纯整数版本。

    前提：输入的 B 样条控制点已经整体放大 36 倍（即真实控制点 * 36），
    这样转换矩阵 BS2BZ_INT 的除数 36 能整除，结果为整数 Bézier 控制点。
    不做任何浮点运算与除法以外的舍入；仅做整数矩阵乘加与一次精确的整除。
    """
    ctrl = np.asarray(ctrl)
    if not np.issubdtype(ctrl.dtype, np.integer):
        raise TypeError("bspline_to_bezier_int 只接受整数控制点")
    out = _transform_ctrl(ctrl, BS2BZ_INT)
    out = np.asarray(out)
    # 输入已放大 36 倍，输出除以 36 得到整数 Bézier 控制点（精确整除）。
    if np.any(out % 36 != 0):
        raise ValueError("输入未按 36 倍放大，转换结果不是整数")
    return (out // 36).astype(np.int64)


# 兼容别名
bspline_to_bezier_integer = bspline_to_bezier_int
bspline_to_bezier_exact = bspline_to_bezier_int


def actual_max_reg(ctrl, ku: int, kv: int, basis: str = "bezier") -> int:
    """切分器递推过程中寄存器绝对值的最大值（实际位宽依据）。"""
    ctrl = np.asarray(ctrl)
    if ctrl.ndim == 3:
        ctrl = ctrl[None, ...]
    if ctrl.size == 0:
        return 0
    m = _basis_matrix(basis).astype(object)
    eu = fd_init_matrix(ku)
    ev = fd_init_matrix(kv)
    d = np.einsum("ia,nabc,jb->nijc", eu @ m, ctrl.astype(object), ev @ m).astype(object)
    nu, nv = 1 << ku, 1 << kv
    maxreg = 0
    for j in range(nv + 1):
        row = d[:, :, 0, :].copy()
        if row.size:
            maxreg = max(maxreg, int(np.max(np.abs(row))))
        for i in range(nu + 1):
            if row.size:
                maxreg = max(maxreg, int(np.max(np.abs(row[:, 0, :]))))
            row[:, 0, :] = row[:, 0, :] + row[:, 1, :]
            row[:, 1, :] = row[:, 1, :] + row[:, 2, :]
            row[:, 2, :] = row[:, 2, :] + row[:, 3, :]
            if row.size:
                maxreg = max(maxreg, int(np.max(np.abs(row))))
        d[:, :, 0, :] = d[:, :, 0, :] + d[:, :, 1, :]
        d[:, :, 1, :] = d[:, :, 1, :] + d[:, :, 2, :]
        d[:, :, 2, :] = d[:, :, 2, :] + d[:, :, 3, :]
        if d.size:
            maxreg = max(maxreg, int(np.max(np.abs(d))))
    return int(maxreg)


def _round_div_int(num, den):
    """整数四舍五入除法（支持标量与数组，半入舍入离开零）。"""
    xp = _xp.module_of(num)
    arr = xp.asarray(num)
    if den < 0:
        num = -xp.asarray(num)
        den = -den
        arr = xp.asarray(num)
    half = den // 2
    out = xp.where(arr >= 0, (arr + half) // den, -((-arr + half) // den))
    if np.isscalar(num) and np.ndim(num) == 0 and not isinstance(num, np.ndarray):
        return int(out)
    return out


def split_bezier_ctrl(ctrl, axis: int = 0):
    """把一个三次 Bézier 面片沿参数方向 axis（0=u，1=v）在 t=1/2 处拆成两片。

    ctrl: (..., 4, 4, C) 或 (4, 4, C) 的整数数组。返回 (left, right)，形状与输入一致。
    拆分后的控制点按整数舍入回输入的定点格式（分母 2/4/8）。
    输入在显卡上时（GPU 后端）拆分也在卡上做，结果仍是同一后端。
    """
    xp = _xp.module_of(ctrl)
    ctrl = xp.asarray(ctrl)
    squeeze = False
    if ctrl.ndim == 3:
        ctrl = ctrl[None, ...]
        squeeze = True
    if ctrl.ndim != 4 or ctrl.shape[-3:-1] != (4, 4):
        raise ValueError("ctrl 形状必须是 (..., 4, 4, C)")

    # 在指定方向上拆分：axis=0 -> 沿 u（第 2 维），axis=1 -> 沿 v（第 3 维）。
    if axis == 0:
        # 对每一行 v 做 de Casteljau
        P = ctrl  # (B,4,4,C)
        left = xp.empty_like(P)
        right = xp.empty_like(P)
        # L0=P0, L1=(P0+P1)/2, L2=(P0+2P1+P2)/4, L3=(P0+3P1+3P2+P3)/8
        left[:, 0, :, :] = P[:, 0, :, :]
        left[:, 1, :, :] = _round_div_int(P[:, 0, :, :] + P[:, 1, :, :], 2)
        left[:, 2, :, :] = _round_div_int(P[:, 0, :, :] + 2 * P[:, 1, :, :] + P[:, 2, :, :], 4)
        left[:, 3, :, :] = _round_div_int(P[:, 0, :, :] + 3 * P[:, 1, :, :] + 3 * P[:, 2, :, :] + P[:, 3, :, :], 8)
        right[:, 0, :, :] = left[:, 3, :, :].copy()
        right[:, 1, :, :] = _round_div_int(P[:, 1, :, :] + 2 * P[:, 2, :, :] + P[:, 3, :, :], 4)
        right[:, 2, :, :] = _round_div_int(P[:, 2, :, :] + P[:, 3, :, :], 2)
        right[:, 3, :, :] = P[:, 3, :, :]
    elif axis == 1:
        P = ctrl
        left = xp.empty_like(P)
        right = xp.empty_like(P)
        left[:, :, 0, :] = P[:, :, 0, :]
        left[:, :, 1, :] = _round_div_int(P[:, :, 0, :] + P[:, :, 1, :], 2)
        left[:, :, 2, :] = _round_div_int(P[:, :, 0, :] + 2 * P[:, :, 1, :] + P[:, :, 2, :], 4)
        left[:, :, 3, :] = _round_div_int(P[:, :, 0, :] + 3 * P[:, :, 1, :] + 3 * P[:, :, 2, :] + P[:, :, 3, :], 8)
        right[:, :, 0, :] = left[:, :, 3, :].copy()
        right[:, :, 1, :] = _round_div_int(P[:, :, 1, :] + 2 * P[:, :, 2, :] + P[:, :, 3, :], 4)
        right[:, :, 2, :] = _round_div_int(P[:, :, 2, :] + P[:, :, 3, :], 2)
        right[:, :, 3, :] = P[:, :, 3, :]
    else:
        raise ValueError("axis 必须是 0 或 1")

    if squeeze:
        left = left[0]
        right = right[0]
    # 保持整数 dtype
    if ctrl.dtype.kind in "iu":
        left = left.astype(ctrl.dtype)
        right = right.astype(ctrl.dtype)
    return left, right


def dice_with_tangents(ctrl: np.ndarray, ku: int, kv: int, basis: str = "bspline"):
    ctrl = np.asarray(ctrl)
    if not (np.issubdtype(ctrl.dtype, np.integer) or ctrl.dtype == object):
        raise TypeError("dice_with_tangents() 只接受整数控制点")
    if ctrl.ndim != 4 or ctrl.shape[1:3] != (4, 4):
        raise ValueError("ctrl 形状必须是 (N, 4, 4, C)")
    n, _, _, c = ctrl.shape
    max_abs = int(max(abs(int(ctrl.max())), abs(int(ctrl.min())))) if ctrl.size else 0
    dtype = np.int64 if required_bits(max_abs, ku, kv, basis) <= 63 else object

    m = _basis_matrix(basis).astype(object)
    eu = fd_init_matrix(ku)
    ev = fd_init_matrix(kv)
    mu = (eu @ m).astype(object)
    mv = (ev @ m).astype(object)
    ctrl_o = ctrl.astype(object)

    if dtype != object:
        N, _, _, C = ctrl.shape
        ctrl_r = np.asarray(ctrl).astype(dtype).transpose(0, 3, 1, 2).reshape(N * C, 4, 4)
        mu64 = np.asarray(mu).astype(dtype)
        mv64 = np.asarray(mv).astype(dtype)
        d_r = mu64 @ ctrl_r @ mv64.T
        d = d_r.reshape(N, C, 4, 4).transpose(0, 2, 3, 1).astype(dtype)
    else:
        d = np.einsum("ia,nabc,jb->nijc", mu, ctrl_o, mv).astype(dtype)

    nu, nv = 1 << ku, 1 << kv
    pos = np.empty((n, nv + 1, nu + 1, c), dtype=dtype)
    du = np.empty((n, nv + 1, nu + 1, c), dtype=dtype)
    dv = np.empty((n, nv + 1, nu + 1, c), dtype=dtype)

    for j in range(nv + 1):
        row = d[:, :, 0, :].copy()
        rv1 = d[:, :, 1, :].copy()
        rv2 = d[:, :, 2, :].copy()
        rv3 = d[:, :, 3, :].copy()
        for i in range(nu + 1):
            pos[:, j, i, :] = row[:, 0, :]
            du[:, j, i, :] = 6 * row[:, 1, :] - 3 * row[:, 2, :] + 2 * row[:, 3, :]
            dv[:, j, i, :] = 6 * rv1[:, 0, :] - 3 * rv2[:, 0, :] + 2 * rv3[:, 0, :]
            row[:, 0, :] += row[:, 1, :]
            row[:, 1, :] += row[:, 2, :]
            row[:, 2, :] += row[:, 3, :]
            rv1[:, 0, :] += rv1[:, 1, :]
            rv1[:, 1, :] += rv1[:, 2, :]
            rv1[:, 2, :] += rv1[:, 3, :]
            rv2[:, 0, :] += rv2[:, 1, :]
            rv2[:, 1, :] += rv2[:, 2, :]
            rv2[:, 2, :] += rv2[:, 3, :]
            rv3[:, 0, :] += rv3[:, 1, :]
            rv3[:, 1, :] += rv3[:, 2, :]
            rv3[:, 2, :] += rv3[:, 3, :]
        d[:, :, 0, :] += d[:, :, 1, :]
        d[:, :, 1, :] += d[:, :, 2, :]
        d[:, :, 2, :] += d[:, :, 3, :]
    return pos, du, dv
