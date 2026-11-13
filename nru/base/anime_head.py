"""Procedural shared anime head for the NRU Base Family (v2).

Pure numpy (no bpy) so the mesh, 7D blendshapes and rig weights can be tested
and exported deterministically.

v2 replaces the flat eye decals of v1 with recessed ellipsoid eyeballs seated
in sculpted sockets, curved eyelids + lash, and a curved oval mouth with
teeth/tongue.  The face has cheek/jaw/chin/lip structure and a readable small
nose.  The neck is shortened to a stub that overlaps the MPFB body neck.

7D blendshapes (deltas in metres, rest pose = all zero):

* ``blink_l``  upper-lid curtain over the character's LEFT eye (+X)
* ``blink_r``  same for the character's RIGHT eye (-X)
* ``jaw_open`` lower jaw/chin rotate down; mouth opens to an oval
* ``smile``    mouth corners lift, cheeks raise
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .parts import PART_INDEX

# ---------------------------------------------------------------------------
# Dimensions (metres)
# ---------------------------------------------------------------------------
HEAD_CENTER = np.array([0.0, -0.016, 1.553], dtype=np.float64)
HEAD_RADII = np.array([0.110, 0.106, 0.104], dtype=np.float64)

EYE_CENTER_X = 0.0405
EYE_CENTER_Y = -0.0945
EYE_CENTER_Z = 1.5240
EYE_RADII = np.array([0.0245, 0.0185, 0.0190])
IRIS_ANGLE = 0.72
PUPIL_ANGLE = 0.31

BROW_Z = 1.5630
MOUTH_Z = 1.4690

# Visible eye-opening ellipse (half-width / half-heights) on the eyeball.
EYE_OPEN_A = 0.0235
EYE_OPEN_B_UP = 0.0125
EYE_OPEN_B_DOWN = 0.0110
EYE_OPEN_B = 0.0110

JAW_PIVOT = np.array([0.0, -0.048, 1.505], dtype=np.float64)
JAW_ANGLE = np.deg2rad(18.0)

SEGMENTS = 176
RINGS = 144
NECK_SEGMENTS = 64
NECK_RINGS = 10
NECK_BOTTOM_Z = 1.340
NECK_TOP_Z = 1.475
NECK_CENTER_Y = -0.026
NECK_BOTTOM_R = (0.0500, 0.0450)
NECK_TOP_R = (0.0520, 0.0470)

ANIME_BLENDSHAPES = ("blink_l", "blink_r", "jaw_open", "smile")

# Material slots (name, rgb, roughness, specular)
MATERIALS = (
    ("NRU_AnimeSkin", (0.62, 0.55, 0.52), 0.80, 0.08),
    ("NRU_AnimeLash", (0.030, 0.028, 0.035), 0.55, 0.10),
    ("NRU_AnimeWhite", (0.80, 0.80, 0.78), 0.45, 0.20),
    ("NRU_AnimeIris", (0.08, 0.30, 0.62), 0.22, 0.45),
    ("NRU_AnimeIrisRim", (0.025, 0.09, 0.24), 0.25, 0.40),
    ("NRU_AnimePupil", (0.006, 0.008, 0.016), 0.18, 0.50),
    ("NRU_AnimeHighlight", (1.0, 1.0, 1.0), 0.10, 0.50),
    ("NRU_AnimeMouth", (0.055, 0.012, 0.015), 0.85, 0.05),
    ("NRU_AnimeTeeth", (0.90, 0.895, 0.86), 0.30, 0.35),
    ("NRU_AnimeTongue", (0.42, 0.12, 0.14), 0.75, 0.15),
    ("NRU_AnimeBrow", (0.030, 0.030, 0.040), 0.60, 0.10),
    ("NRU_AnimeLip", (0.46, 0.29, 0.28), 0.88, 0.03),
)
MAT_SKIN = 0
MAT_LASH = 1
MAT_WHITE = 2
MAT_IRIS = 3
MAT_IRIS_RIM = 4
MAT_PUPIL = 5
MAT_HIGHLIGHT = 6
MAT_MOUTH = 7
MAT_TEETH = 8
MAT_TONGUE = 9
MAT_BROW = 10
MAT_LIP = 11


@dataclass
class MeshData:
    verts: np.ndarray
    faces: np.ndarray
    uvs: np.ndarray
    part_id: np.ndarray
    material: np.ndarray
    weights: dict[str, np.ndarray] = field(default_factory=dict)
    groups: dict[str, np.ndarray] = field(default_factory=dict)
    group_t: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def num_verts(self) -> int:
        return int(len(self.verts))

    @property
    def num_faces(self) -> int:
        return int(len(self.faces))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def smoothstep(edge0: float, edge1: float, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def _ellipsoid_y(x, z, ec, radii, offset: float = 0.0):
    """Front y of an ellipsoid at (x, z); positive offset is toward camera."""
    rx, ry, rz = radii
    q = 1.0 - ((np.asarray(x) - ec[0]) / rx) ** 2 - ((np.asarray(z) - ec[2]) / rz) ** 2
    return ec[1] - ry * np.sqrt(np.maximum(q, 0.0)) - offset


def _face_y_at(head_verts: np.ndarray, xq: np.ndarray, zq: np.ndarray,
               sigma: float = 0.010) -> np.ndarray:
    """Smooth local face-surface y at (x, z) via a weighted quadratic fit."""
    hv = head_verts[head_verts[:, 1] < HEAD_CENTER[1]]
    xq = np.atleast_1d(np.asarray(xq, dtype=np.float64))
    zq = np.broadcast_to(np.asarray(zq, dtype=np.float64), xq.shape)
    out = np.empty(len(xq), dtype=np.float64)
    for i, (x, z) in enumerate(zip(xq, zq)):
        d2 = (hv[:, 0] - x) ** 2 + (hv[:, 2] - z) ** 2
        m = d2 < (3.0 * sigma) ** 2
        if m.sum() < 12:
            m = d2 < (5.0 * sigma) ** 2
        dx, dz, y = hv[m, 0] - x, hv[m, 2] - z, hv[m, 1]
        w = np.exp(-(dx * dx + dz * dz) / (2.0 * sigma * sigma))
        X = np.stack([np.ones_like(dx), dx, dz, dx * dx, dx * dz, dz * dz], axis=1)
        A = X.T @ (X * w[:, None]) + 1e-8 * np.eye(6)
        rhs = (X * w[:, None]).T @ y
        try:
            out[i] = np.linalg.solve(A, rhs)[0]
        except np.linalg.LinAlgError:
            out[i] = float(np.sum(w * y) / max(np.sum(w), 1e-12))
    return out


def _grid_faces(rows: int, cols: int, base: int, wrap: bool = True) -> np.ndarray:
    faces = []
    for i in range(rows - 1):
        for j in range(cols - 1):
            a = base + i * cols + j
            faces.append((a, a + 1, a + cols + 1))
            faces.append((a, a + cols + 1, a + cols))
    return np.asarray(faces, dtype=np.int32)


def _uv_sphere(center, radius, seg: int, rings: int):
    """UV sphere with duplicated seam column; returns verts/faces/uvs/dirs."""
    center = np.asarray(center, dtype=np.float64)
    radius = np.asarray(radius, dtype=np.float64)
    verts = [center + np.array([0.0, 0.0, radius[2]])]
    dirs = [np.array([0.0, 0.0, 1.0])]
    uvs = [np.array([0.5, 0.0])]
    for i in range(1, rings):
        phi = np.pi * (i / rings) - np.pi / 2.0
        for j in range(seg + 1):
            theta = 2.0 * np.pi * (j % seg) / seg + 0.5 * np.pi
            d = np.array([np.cos(phi) * np.cos(theta),
                          np.cos(phi) * np.sin(theta),
                          np.sin(phi)])
            verts.append(center + d * radius)
            dirs.append(d)
            uvs.append(np.array([j / seg, i / rings]))
    bottom = len(verts)
    verts.append(center - np.array([0.0, 0.0, radius[2]]))
    dirs.append(np.array([0.0, 0.0, -1.0]))
    uvs.append(np.array([0.5, 1.0]))
    faces = []
    ring0 = 1
    for j in range(seg):
        faces.append((0, ring0 + j, ring0 + j + 1))
    for i in range(rings - 2):
        r0 = ring0 + i * (seg + 1)
        r1 = r0 + seg + 1
        for j in range(seg):
            faces.append((r0 + j, r0 + j + 1, r1 + j + 1))
            faces.append((r0 + j, r1 + j + 1, r1 + j))
    last = ring0 + (rings - 2) * (seg + 1)
    for j in range(seg):
        faces.append((bottom, last + j + 1, last + j))
    return (np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32),
            np.asarray(uvs, dtype=np.float64), np.asarray(dirs, dtype=np.float64))


def _cylinder(z0, z1, r0, r1, center_y, seg, rings, cap_bottom=True):
    verts, uvs = [], []
    for i in range(rings + 1):
        t = i / rings
        z = z0 + (z1 - z0) * t
        rx = r0[0] + (r1[0] - r0[0]) * t
        ry = r0[1] + (r1[1] - r0[1]) * t
        for j in range(seg + 1):
            a = 2.0 * np.pi * (j % seg) / seg
            verts.append(np.array([rx * np.cos(a), center_y + ry * np.sin(a), z]))
            uvs.append(np.array([j / seg, t]))
    faces = []
    for i in range(rings):
        r0i = i * (seg + 1)
        r1i = r0i + seg + 1
        for j in range(seg):
            faces.append((r0i + j, r0i + j + 1, r1i + j + 1))
            faces.append((r0i + j, r1i + j + 1, r1i + j))
    if cap_bottom:
        cidx = len(verts)
        verts.append(np.array([0.0, center_y, z0]))
        uvs.append(np.array([0.5, 0.5]))
        for j in range(seg):
            faces.append((cidx, j + 1, j))
    return np.asarray(verts), np.asarray(faces, dtype=np.int32), np.asarray(uvs)


def _spherical_cap(ec, radii, gaze, angle, rings, seg, offset, material,
                   part, bone):
    """Cap on an ellipsoid around ``gaze``; returns verts/faces/uvs."""
    g = _norm(np.asarray(gaze, dtype=np.float64))
    helper = np.array([0.0, 0.0, 1.0]) if abs(g[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = _norm(np.cross(g, helper))
    v = np.cross(g, u)
    verts = [ec + radii * g + g * offset]
    uvs = [np.array([0.5, 0.5])]
    for i in range(1, rings + 1):
        th = angle * i / rings
        for j in range(seg + 1):
            a = 2.0 * np.pi * (j % seg) / seg
            d = np.cos(th) * g + np.sin(th) * (np.cos(a) * u + np.sin(a) * v)
            verts.append(ec + radii * d + d * offset)
            uvs.append(np.array([0.5 + 0.5 * (i / rings) * np.cos(a),
                                 0.5 + 0.5 * (i / rings) * np.sin(a)]))
    faces = []
    for j in range(seg):
        faces.append((0, 1 + j, 1 + j + 1))
    for i in range(rings - 1):
        r0 = 1 + i * (seg + 1)
        r1 = r0 + seg + 1
        for j in range(seg):
            faces.append((r0 + j, r1 + j, r1 + j + 1))
            faces.append((r0 + j, r1 + j + 1, r0 + j + 1))
    verts = np.asarray(verts)
    return verts, np.asarray(faces, dtype=np.int32), np.asarray(uvs)


class _Builder:
    def __init__(self):
        self.verts = []
        self.faces = []
        self.uvs = []
        self.part = []
        self.material = []
        self.weights = {}
        self.groups = {}
        self.group_t = {}

    def add(self, verts, faces, uvs, part_id, material, weights=None):
        start = sum(len(v) for v in self.verts)
        verts = np.asarray(verts, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int64)
        self.verts.append(verts)
        self.faces.append(faces + start)
        self.uvs.append(np.asarray(uvs, dtype=np.float64))
        self.part.append(np.full(len(faces), int(part_id), dtype=np.uint8))
        self.material.append(np.full(len(faces), int(material), dtype=np.uint8))
        if weights:
            for bone, w in weights.items():
                w = np.asarray(w, dtype=np.float64).reshape(-1)
                self.weights.setdefault(bone, []).append((start, len(verts), w))
        return start

    def add_group(self, name, start, count, t=None):
        idx = np.arange(start, start + count, dtype=np.int64)
        self.groups.setdefault(name, []).append(idx)
        if t is not None:
            self.group_t.setdefault(name, []).append(np.asarray(t, dtype=np.float64))

    def finish(self, num_verts: int) -> MeshData:
        verts = np.concatenate(self.verts, axis=0)
        faces = np.concatenate(self.faces, axis=0)
        uvs = np.concatenate(self.uvs, axis=0)
        part_id = np.concatenate(self.part, axis=0)
        material = np.concatenate(self.material, axis=0)
        a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        keep = area > 1e-12
        faces, part_id, material = faces[keep], part_id[keep], material[keep]
        weights = {}
        for bone, chunks in self.weights.items():
            w = np.zeros(num_verts, dtype=np.float64)
            for start, count, values in chunks:
                w[start:start + count] += values
            weights[bone] = w
        groups = {name: np.concatenate(chunks) for name, chunks in self.groups.items()}
        group_t = {name: np.concatenate(chunks) for name, chunks in self.group_t.items()}
        return MeshData(verts=verts, faces=faces, uvs=uvs, part_id=part_id,
                        material=material, weights=weights, groups=groups,
                        group_t=group_t)


# ---------------------------------------------------------------------------
# Head sculpt
# ---------------------------------------------------------------------------
def _head_point(dirs: np.ndarray) -> np.ndarray:
    d = dirs
    x = HEAD_CENTER[0] + HEAD_RADII[0] * d[:, 0]
    y = HEAD_CENTER[1] + HEAD_RADII[1] * d[:, 1]
    z = HEAD_CENTER[2] + HEAD_RADII[2] * d[:, 2]
    front = np.clip(-d[:, 1], 0.0, 1.0) ** 1.2
    absx = np.abs(x)

    # Skull: slight crown flattening and temple flattening.
    z -= 0.003 * smoothstep(1.620, 1.650, z)
    temple = np.exp(-((absx - 0.078) / 0.018) ** 2 - ((z - 1.575) / 0.030) ** 2)
    y += 0.0020 * temple * (d[:, 1] > 0)

    # Jaw taper.
    jaw_t = smoothstep(1.535, 1.450, z)
    x *= 1.0 - 0.17 * jaw_t ** 1.2
    y += 0.006 * jaw_t * front

    # Lower face plane: push the front of the jaw/chin forward.
    front_chin = np.clip(-d[:, 1] * 3.0, 0.0, 1.0) ** 0.7
    chin_w = smoothstep(1.535, 1.462, z) * front_chin
    y_target = -0.119 + 0.05 * (z - 1.468)
    y = y * (1.0 - 0.70 * chin_w) + y_target * 0.70 * chin_w

    # Chin pad and jawline.
    y -= 0.0024 * np.exp(-(x / 0.020) ** 2 - ((z - 1.458) / 0.012) ** 2) * front_chin
    y += 0.0012 * np.exp(-(x / 0.012) ** 2 - ((z - 1.451) / 0.004) ** 2) * front
    jaw_line = np.exp(-((absx - (0.074 - 0.18 * (z - 1.49))) / 0.011) ** 2
                      - ((z - 1.492) / 0.026) ** 2)
    y += 0.0024 * jaw_line * front

    # Cheekbones and buccal hollow.
    cheek = np.exp(-((absx - 0.060) / 0.020) ** 2 - ((z - 1.523) / 0.020) ** 2)
    x += np.sign(x) * 0.0060 * cheek
    y -= 0.0070 * cheek * front
    hollow = np.exp(-((absx - 0.070) / 0.013) ** 2 - ((z - 1.492) / 0.014) ** 2)
    y += 0.0018 * hollow * front

    # Eye sockets: wide, deep wells so the recessed eyeball is visible only
    # through the opening and is occluded by the face at the sides.
    for ex in (-EYE_CENTER_X, EYE_CENTER_X):
        d2 = ((x - ex) / 0.040) ** 2 + ((z - EYE_CENTER_Z) / 0.032) ** 2
        well = (1.0 - smoothstep(0.25, 1.00, d2))
        y += 0.0060 * well * front

    # Brow ridge.
    y -= 0.0030 * np.exp(-((z - 1.558) / 0.010) ** 2) * np.exp(-(absx / 0.070) ** 4) * front

    # Nose: bridge + tip + alae + nostril dents.
    bridge = np.exp(-(x / 0.0075) ** 2) * smoothstep(1.562, 1.515, z) * (
        1.0 - smoothstep(1.492, 1.474, z))
    y -= 0.0018 * bridge * front
    tip = np.exp(-(x / 0.0090) ** 2 - ((z - 1.497) / 0.0100) ** 2)
    y -= 0.0105 * tip * front
    alae = np.exp(-((absx - 0.0120) / 0.0060) ** 2 - ((z - 1.493) / 0.0080) ** 2)
    y -= 0.0030 * alae * front
    nostril = np.exp(-((absx - 0.0090) / 0.0030) ** 2 - ((z - 1.490) / 0.0030) ** 2)
    y += 0.0022 * nostril * front

    # Philtrum + lips.
    y += 0.0018 * np.exp(-(x / 0.006) ** 2 - ((z - 1.482) / 0.006) ** 2) * front
    y -= 0.0032 * np.exp(-(x / 0.020) ** 2 - ((z - 1.477) / 0.0045) ** 2) * front
    y -= 0.0030 * np.exp(-(x / 0.019) ** 2 - ((z - 1.461) / 0.0045) ** 2) * front
    y += 0.0020 * np.exp(-(x / 0.018) ** 2 - ((z - 1.469) / 0.0012) ** 2) * front
    # Lip corners.
    y += 0.0016 * np.exp(-((absx - 0.022) / 0.0045) ** 2 - ((z - 1.467) / 0.0045) ** 2) * front
    return np.stack([x, y, z], axis=1)


def _jaw_weight(x, y, z):
    front = smoothstep(0.045, -0.020, y)
    # The upper lip (z ~1.474) stays put; the lower lip/chin follows the jaw.
    low = smoothstep(1.475, 1.458, z)
    return np.clip(front * low, 0.0, 1.0)


def _smile_delta(verts: np.ndarray, mouth_idx: np.ndarray | None = None) -> np.ndarray:
    d = np.zeros_like(verts)
    x, y, z = verts[:, 0], verts[:, 1], verts[:, 2]
    front = smoothstep(0.040, -0.020, y)
    w = 0.022
    for sx in (-1.0, 1.0):
        cw = np.exp(-((x - sx * 0.023) / 0.012) ** 2 - ((z - MOUTH_Z) / 0.010) ** 2) * front
        d[:, 0] += sx * 0.0040 * cw
        d[:, 1] += -0.0010 * cw
        d[:, 2] += 0.0080 * cw
    cheek = (np.exp(-((np.abs(x) - 0.052) / 0.020) ** 2
                    - ((z - (MOUTH_Z + 0.026)) / 0.022) ** 2) * front * 0.6)
    d[:, 2] += 0.0030 * cheek
    d[:, 1] += -0.0010 * cheek
    if mouth_idx is not None and len(mouth_idx):
        mx = verts[mouth_idx, 0]
        d[mouth_idx, 2] += 0.0070 * (np.abs(mx) / w) ** 2
    return d


# ---------------------------------------------------------------------------
# Main build
# ---------------------------------------------------------------------------
def build_anime_head() -> MeshData:
    b = _Builder()

    # --- head shell -----------------------------------------------------
    hv, hf, huv, hd = _uv_sphere([0, 0, 0], [1, 1, 1], SEGMENTS, RINGS)
    head_verts = _head_point(hd)
    head_start = b.add(head_verts, hf, huv, PART_INDEX["face_skin"], MAT_SKIN)
    head_count = len(head_verts)

    fc = head_verts[hf].mean(axis=1)
    part = np.full(len(hf), PART_INDEX["face_skin"], dtype=np.uint8)
    part[(fc[:, 1] > 0.010) | ((fc[:, 2] > 1.610) & (fc[:, 1] > -0.055))] = PART_INDEX["scalp"]
    b.part[-1][:] = part
    lips = (((fc[:, 0] / 0.0260) ** 2 + ((fc[:, 2] - 1.4685) / 0.0088) ** 2) < 1.0) & (fc[:, 1] < -0.095)
    b.material[-1][lips] = MAT_LIP
    jw = _jaw_weight(head_verts[:, 0], head_verts[:, 1], head_verts[:, 2])
    b.weights.setdefault("head", []).append((head_start, head_count, 1.0 - jw))
    b.weights.setdefault("jaw", []).append((head_start, head_count, jw))
    b.add_group("head_shell", head_start, head_count)

    # --- neck + collar fold --------------------------------------------
    nv, nf, nuv = _cylinder(NECK_BOTTOM_Z, NECK_TOP_Z, NECK_BOTTOM_R, NECK_TOP_R,
                            NECK_CENTER_Y, NECK_SEGMENTS, NECK_RINGS, cap_bottom=True)
    nstart = b.add(nv, nf, nuv, PART_INDEX["body_skin"], MAT_SKIN)
    nz = nv[:, 2]
    head_w = smoothstep(1.420, 1.468, nz) * 0.9
    neck03 = smoothstep(1.395, 1.445, nz) * (1.0 - head_w)
    neck02 = (1.0 - smoothstep(1.395, 1.445, nz)) * (1.0 - head_w)
    b.weights.setdefault("head", []).append((nstart, len(nv), head_w))
    b.weights.setdefault("neck03", []).append((nstart, len(nv), neck03))
    b.weights.setdefault("neck02", []).append((nstart, len(nv), neck02))
    b.add_group("neck", nstart, len(nv))

    # --- eyes: curved shell seated in a sculpted socket -----------------
    # The shell follows the face (and the socket hollow), with a small dome at
    # the centre.  It is recessed behind the socket rim, so at 60-90 degrees the
    # face and nose occlude the far eye instead of showing a flat plate.
    IRIS_R = 0.0175
    PUPIL_R = 0.0075
    dome_z = max(EYE_OPEN_B_UP, EYE_OPEN_B_DOWN)

    for side, sx in (("L", 1.0), ("R", -1.0)):
        ec = np.array([sx * EYE_CENTER_X, EYE_CENTER_Y, EYE_CENTER_Z])

        def eye_surface(xq, zq, offset):
            base = _face_y_at(head_verts, xq, zq)
            dome = np.clip(1.0 - ((np.asarray(xq) - ec[0]) / EYE_OPEN_A) ** 2
                           - ((np.asarray(zq) - ec[2]) / dome_z) ** 2, 0.0, 1.0)
            return base + offset - 0.0028 * dome

        # Sclera almond.
        # Inner corner (toward the nose) is shorter, like an anime eye; this
        # also prevents a sclera sliver at the inner corner during blink.
        x_inner = ec[0] - sx * EYE_OPEN_A * 0.90
        x_outer = ec[0] + sx * EYE_OPEN_A * 0.98
        xs = np.linspace(x_inner, x_outer, 41)
        xr = np.clip((xs - ec[0]) / EYE_OPEN_A, -1.0, 1.0)
        root = np.sqrt(np.maximum(1.0 - xr * xr, 0.0))
        zt = ec[2] + EYE_OPEN_B_UP * root
        zb = ec[2] - EYE_OPEN_B_DOWN * root
        rows = 9
        vv, uuv = [], []
        for t in np.linspace(0.0, 1.0, rows):
            z = zt + t * (zb - zt)
            y = eye_surface(xs, z, -0.0010)
            vv.append(np.stack([xs, y, z], axis=1))
            uuv.append(np.array([[j / (len(xs) - 1), t] for j in range(len(xs))]))
        vv = np.concatenate(vv)
        uuv = np.concatenate(uuv)
        ff = _grid_faces(rows, len(xs), 0)
        sstart = b.add(vv, ff, uuv, PART_INDEX[f"eye_white_{side}"], MAT_WHITE,
                       weights={f"eye.{side}": np.ones(len(vv))})
        b.add_group(f"eye_white_{side}", sstart, len(vv))

        # Iris: circle clipped to the almond, on a slightly forward layer.
        n = 33
        xi = np.linspace(ec[0] - IRIS_R, ec[0] + IRIS_R, n)
        izz = np.sqrt(np.maximum(IRIS_R ** 2 - (xi - ec[0]) ** 2, 0.0))
        xr_i = np.clip((xi - ec[0]) / EYE_OPEN_A, -1.0, 1.0)
        root_i = np.sqrt(np.maximum(1.0 - xr_i * xr_i, 0.0))
        s_top = ec[2] + EYE_OPEN_B_UP * root_i
        s_bot = ec[2] - EYE_OPEN_B_DOWN * root_i
        it = np.minimum(ec[2] + izz, s_top - 0.0003)
        ib = np.maximum(ec[2] - izz, s_bot + 0.0003)
        irows = 7
        iv, iuv = [], []
        for t in np.linspace(0.0, 1.0, irows):
            z = it + t * (ib - it)
            y = eye_surface(xi, z, -0.0014)
            iv.append(np.stack([xi, y, z], axis=1))
            iuv.append(np.array([[j / (n - 1), t] for j in range(n)]))
        iv = np.concatenate(iv)
        iuv = np.concatenate(iuv)
        if_ = _grid_faces(irows, n, 0)
        istart = b.add(iv, if_, iuv, PART_INDEX[f"eye_iris_{side}"], MAT_IRIS,
                       weights={f"eye.{side}": np.ones(len(iv))})
        b.add_group(f"iris_{side}", istart, len(iv))

        # Pupil.
        npup = 17
        xp = np.linspace(ec[0] - PUPIL_R, ec[0] + PUPIL_R, npup)
        pz = np.sqrt(np.maximum(PUPIL_R ** 2 - (xp - ec[0]) ** 2, 0.0))
        prow = 5
        pv, puv = [], []
        for t in np.linspace(0.0, 1.0, prow):
            z = (ec[2] + pz) + t * (-2.0 * pz)
            y = eye_surface(xp, z, -0.0017)
            pv.append(np.stack([xp, y, z], axis=1))
            puv.append(np.array([[j / (npup - 1), t] for j in range(npup)]))
        pv = np.concatenate(pv)
        puv = np.concatenate(puv)
        b.add(pv, _grid_faces(prow, npup, 0), puv,
              PART_INDEX[f"eye_iris_{side}"], MAT_PUPIL,
              weights={f"eye.{side}": np.ones(len(pv))})

        # Highlight.
        hx, hz, hr = ec[0] + sx * 0.0062, ec[2] + 0.0068, 0.0026
        xs_h = np.linspace(hx - hr, hx + hr, 11)
        hzz = np.sqrt(np.maximum(hr ** 2 - (xs_h - hx) ** 2, 0.0))
        hv, huv = [], []
        for t in np.linspace(0.0, 1.0, 3):
            z = (hz + hzz) + t * (-2.0 * hzz)
            y = eye_surface(xs_h, z, -0.0019)
            hv.append(np.stack([xs_h, y, z], axis=1))
            huv.append(np.array([[j / 10, t] for j in range(11)]))
        hv = np.concatenate(hv)
        b.add(hv, _grid_faces(3, 11, 0), np.concatenate(huv),
              PART_INDEX[f"eye_iris_{side}"], MAT_HIGHLIGHT,
              weights={f"eye.{side}": np.ones(len(hv))})

        # Upper/lower lids (skin) and lash.
        xs_l = np.linspace(ec[0] - EYE_OPEN_A * 1.04, ec[0] + EYE_OPEN_A * 1.04, 33)
        xr_l = np.clip((xs_l - ec[0]) / EYE_OPEN_A, -1.0, 1.0)
        root_l = np.sqrt(np.maximum(1.0 - xr_l * xr_l, 0.0))
        zt_l = ec[2] + EYE_OPEN_B_UP * root_l
        zb_l = ec[2] - EYE_OPEN_B_DOWN * root_l
        lid_rows = 5
        lv, luv = [], []
        for t in np.linspace(0.0, 1.0, lid_rows):
            z = (zt_l - 0.0010) + t * 0.0085
            y = eye_surface(xs_l, z, -0.0018)
            lv.append(np.stack([xs_l, y, z], axis=1))
            luv.append(np.array([[j / (len(xs_l) - 1), t]
                                 for j in range(len(xs_l))]))
        lv = np.concatenate(lv)
        lstart = b.add(lv, _grid_faces(lid_rows, len(xs_l), 0), np.concatenate(luv),
                       PART_INDEX["face_skin"], MAT_SKIN,
                       weights={"head": np.ones(len(lv))})
        b.add_group(f"lid_skin_upper_{side}", lstart, len(lv),
                    np.repeat(np.linspace(0.0, 1.0, lid_rows), len(xs_l)))

        # Lower lid.
        ll, lluv = [], []
        for t in np.linspace(0.0, 1.0, 4):
            z = (zb_l + 0.0010) - t * 0.0070
            y = eye_surface(xs_l, z, -0.0018)
            ll.append(np.stack([xs_l, y, z], axis=1))
            lluv.append(np.array([[j / (len(xs_l) - 1), t]
                                  for j in range(len(xs_l))]))
        ll = np.concatenate(ll)
        lstart = b.add(ll, _grid_faces(4, len(xs_l), 0), np.concatenate(lluv),
                       PART_INDEX["face_skin"], MAT_SKIN,
                       weights={"head": np.ones(len(ll))})
        b.add_group(f"lid_lower_{side}", lstart, len(ll))

        # Lash line.
        lash_rows = 3
        dv, duv = [], []
        for t in np.linspace(0.0, 1.0, lash_rows):
            z = (zt_l - 0.0015) + t * (0.0010 + 0.0022 * root_l)
            y = eye_surface(xs_l, z, -0.0021)
            dv.append(np.stack([xs_l, y, z], axis=1))
            duv.append(np.array([[j / (len(xs_l) - 1), t]
                                 for j in range(len(xs_l))]))
        dv = np.concatenate(dv)
        dstart = b.add(dv, _grid_faces(lash_rows, len(xs_l), 0), np.concatenate(duv),
                       PART_INDEX["face_skin"], MAT_LASH,
                       weights={"head": np.ones(len(dv))})
        b.add_group(f"lash_{side}", dstart, len(dv),
                    np.repeat(np.linspace(0.0, 1.0, lash_rows), len(xs_l)))

        # Blink curtain: a rectangular skin patch folded just above the eye.
        # A rectangular span covers the inner/outer corners that an almond
        # curtain leaves exposed as a sclera sliver.
        xs_c = np.linspace(ec[0] - EYE_OPEN_A * 1.15, ec[0] + EYE_OPEN_A * 1.15, 37)
        zt_c = ec[2] + EYE_OPEN_B_UP + 0.0020
        zb_c = ec[2] - EYE_OPEN_B_DOWN - 0.0020
        crow = 8
        cv, cuv = [], []
        for t in np.linspace(0.0, 1.0, crow):
            z = (zt_c - 0.0008) + t * 0.0008
            y = eye_surface(xs_c, z, -0.0060)
            cv.append(np.stack([xs_c, y, np.full_like(xs_c, z)], axis=1))
            cuv.append(np.array([[j / (len(xs_c) - 1), t]
                                 for j in range(len(xs_c))]))
        cv = np.concatenate(cv)
        cstart = b.add(cv, _grid_faces(crow, len(xs_c), 0), np.concatenate(cuv),
                       PART_INDEX["face_skin"], MAT_SKIN,
                       weights={"head": np.ones(len(cv))})
        b.add_group(f"lid_upper_{side}", cstart, len(cv),
                    np.repeat(np.linspace(0.0, 1.0, crow), len(xs_c)))

    # --- mouth: dark oval + teeth + tongue -----------------------------
    mouth_w = 0.0250
    mouth_xs = np.linspace(-mouth_w, mouth_w, 33)
    root_m = np.sqrt(np.maximum(1.0 - (mouth_xs / mouth_w) ** 2, 0.0))
    corner_lift = 0.0016 * (mouth_xs / mouth_w) ** 2
    z_mt = MOUTH_Z + 0.0006 + 0.0006 * root_m + corner_lift
    z_mb = MOUTH_Z - 0.0006 - 0.0006 * root_m + corner_lift
    mrows = 7
    mt = np.linspace(0.0, 1.0, mrows)
    mv, muv = [], []
    for s in mt:
        z = z_mt + s * (z_mb - z_mt)
        y = _face_y_at(head_verts, mouth_xs, z) - 0.0008
        mv.append(np.stack([mouth_xs, y, z], axis=1))
        muv.append(np.array([[j / (len(mouth_xs) - 1), s]
                             for j in range(len(mouth_xs))]))
    mv = np.concatenate(mv)
    muv = np.concatenate(muv)
    mf = _grid_faces(mrows, len(mouth_xs), 0)
    mstart = b.add(mv, mf, muv, PART_INDEX["mouth_inner"], MAT_MOUTH,
                   weights={"head": np.ones(len(mv))})
    b.add_group("mouth_line", mstart, len(mv), np.repeat(mt, len(mouth_xs)))

    # Upper/lower teeth: white strips, hidden at rest, expand with jaw.
    for upper in (True, False):
        txs = np.linspace(-0.016, 0.016, 23)
        troot = np.sqrt(np.maximum(1.0 - (txs / 0.019) ** 2, 0.0))
        tv, tuv = [], []
        for s in np.linspace(0.0, 1.0, 3):
            # Collapsed and deep behind the lip surface at rest; the jaw shape
            # brings the strips forward and expands them into the opening.
            z = MOUTH_Z - (0.0012 if upper else 0.0014) + 0.00015 * s
            y = _face_y_at(head_verts, txs, z) + 0.0030
            tv.append(np.stack([txs, y, np.full_like(txs, z)], axis=1))
            tuv.append(np.array([[j / (len(txs) - 1), s] for j in range(len(txs))]))
        tv = np.concatenate(tv)
        tuv = np.concatenate(tuv)
        tf = _grid_faces(3, len(txs), 0)
        tstart = b.add(tv, tf, tuv, PART_INDEX["teeth"], MAT_TEETH,
                       weights={"head": 1.0, "jaw": 0.0})
        b.add_group("teeth_upper" if upper else "teeth_lower", tstart, len(tv),
                    np.repeat(np.linspace(0.0, 1.0, 3), len(txs)))

    # Tongue: red oval low in the mouth.
    gv, gf, guv, _ = _uv_sphere([0, 0, 0], [1, 1, 1], 20, 12)
    gv = np.array([0.0, -0.078, MOUTH_Z - 0.0012]) + gv * np.array([0.009, 0.004, 0.0022])
    gstart = b.add(gv, gf, guv, PART_INDEX["tongue"], MAT_TONGUE,
                   weights={"head": 0.2, "jaw": 0.8})
    b.add_group("tongue", gstart, len(gv))

    # --- eyebrows -------------------------------------------------------
    for side, sx in (("L", 1.0), ("R", -1.0)):
        pts = []
        for k in range(15):
            u = 0.15 + 0.70 * k / 14
            x = sx * (0.020 + 0.052 * u)
            z = BROW_Z + 0.0060 * np.sin(np.pi * u) - 0.004 * u
            y = float(_face_y_at(head_verts, np.array([x]), np.array([z]))[0]) - 0.0014
            pts.append((x, y, z))
        pts = np.asarray(pts)
        rows = [pts + np.array([0.0, -0.0008, -0.0011]),
                pts + np.array([0.0, -0.0008, 0.0011])]
        bv = np.concatenate(rows)
        bf = _grid_faces(2, len(pts), 0)
        buv = np.array([[j / (len(pts) - 1), i] for i in range(2) for j in range(len(pts))])
        bstart = b.add(bv, bf, buv, PART_INDEX[f"brow_{side}"], MAT_BROW,
                       weights={"head": np.ones(len(bv))})
        b.add_group(f"brow_{side}", bstart, len(bv))

    # --- ears -----------------------------------------------------------
    for side, sx in (("L", 1.0), ("R", -1.0)):
        ec = np.array([sx * 0.098, 0.004, 1.528])
        ev, ef, euv, ed = _uv_sphere([0, 0, 0], [1, 1, 1], 28, 20)
        ev = ec + ed * np.array([0.0080, 0.0150, 0.0240])
        top = smoothstep(0.004, 0.024, ev[:, 2] - ec[2])
        ev[:, 0] = ec[0] + (ev[:, 0] - ec[0]) * (1.0 - 0.50 * top)
        # Slight backward slant.
        ev[:, 1] += 0.004 * (ev[:, 2] - ec[2]) / 0.024
        estart = b.add(ev, ef, euv, PART_INDEX[f"ear_base_{side}"], MAT_SKIN,
                       weights={"head": np.ones(len(ev))})
        b.add_group(f"ear_{side}", estart, len(ev))

    mesh = b.finish(sum(len(v) for v in b.verts))
    total = np.zeros(mesh.num_verts)
    for w in mesh.weights.values():
        total += w
    bad = total <= 1e-9
    if bad.any():
        raise RuntimeError(f"{int(bad.sum())} vertices have no bone weight")
    for name in mesh.weights:
        mesh.weights[name] = mesh.weights[name] / total

    # Auxiliary shells (eyes/lids/brows/mouth/teeth/tongue/ears/collar) use a
    # flat UV cell.  The base has no textures; this keeps UV parity with a
    # rasterizer exact and reserves real atlas packing for the texture phase.
    keep = np.zeros(mesh.num_verts, dtype=bool)
    for name in ("head_shell", "neck"):
        keep[mesh.groups[name]] = True
    mesh.uvs[~keep] = np.array([0.5, 0.5], dtype=np.float64)
    return mesh


# ---------------------------------------------------------------------------
# Blendshapes
# ---------------------------------------------------------------------------
def _blink_target(mesh: MeshData, side: str) -> np.ndarray:
    verts = mesh.verts.copy()
    sx = 1.0 if side == "L" else -1.0
    ec = np.array([sx * EYE_CENTER_X, EYE_CENTER_Y, EYE_CENTER_Z])
    lid_r = EYE_RADII * 1.01

    idx = mesh.groups[f"lid_upper_{side}"]
    t = mesh.group_t[f"lid_upper_{side}"]
    x = verts[idx, 0]
    z_bot = ec[2] - EYE_OPEN_B_DOWN - 0.0020
    z_top = ec[2] + EYE_OPEN_B_UP + 0.0020
    z = z_bot + t * (z_top - z_bot)
    base = _face_y_at(mesh.verts, x, z)
    dome = np.clip(1.0 - ((x - ec[0]) / EYE_OPEN_A) ** 2
                   - ((z - ec[2]) / max(EYE_OPEN_B_UP, EYE_OPEN_B_DOWN)) ** 2,
                   0.0, 1.0)
    y = base - 0.0060 - 0.0028 * dome
    verts[idx] = np.stack([x, y, z], axis=1)

    idx = mesh.groups[f"lash_{side}"]
    t = mesh.group_t[f"lash_{side}"]
    x = verts[idx, 0]
    xr = np.clip((x - ec[0]) / EYE_OPEN_A, -1.0, 1.0)
    root = np.sqrt(np.maximum(1.0 - xr * xr, 0.0))
    z = (ec[2] - EYE_OPEN_B_DOWN * root) - 0.0008 + t * 0.0026
    y = _ellipsoid_y(x, z, ec, EYE_RADII * 1.01, offset=0.0028)
    verts[idx] = np.stack([x, y, z], axis=1)

    # Recess the whole eye shell on blink so no sclera/iris sliver can remain
    # at the inner corner behind the skin curtain.
    eye_w = mesh.weights[f"eye.{side}"]
    eye_idx = np.flatnonzero(eye_w > 0.5)
    verts[eye_idx, 1] += 0.0150
    verts[eye_idx, 2] -= 0.0015
    return verts


def _jaw_target(mesh: MeshData) -> np.ndarray:
    verts = mesh.verts.copy()
    idx = mesh.groups["head_shell"]
    w = _jaw_weight(verts[idx, 0], verts[idx, 1], verts[idx, 2])
    _rotate_jaw(verts, idx, w)

    # Mouth line: top stays on the upper lip, bottom drops into an oval.
    idx = mesh.groups["mouth_line"]
    t = mesh.group_t["mouth_line"]
    x = verts[idx, 0]
    root = np.sqrt(np.maximum(1.0 - (x / 0.0220) ** 2, 0.0))
    lift = 0.0016 * (x / 0.0250) ** 2
    z_top = (MOUTH_Z + 0.0006 + 0.0006 * root) + 0.0010 * root + lift
    z_bot = (MOUTH_Z - 0.0006 - 0.0006 * root) - 0.0200 * root + lift
    z = z_top + t * (z_bot - z_top)
    y0 = float(_face_y_at(mesh.verts, np.array([0.0]), np.array([MOUTH_Z]))[0])
    y = y0 - 0.0009 + 0.0010 * (x / 0.0220) ** 2
    verts[idx] = np.stack([x, y, z], axis=1)

    for name, upper in (("teeth_upper", True), ("teeth_lower", False)):
        idx = mesh.groups[name]
        t = mesh.group_t[name]
        x = verts[idx, 0]
        root = np.sqrt(np.maximum(1.0 - (x / 0.019) ** 2, 0.0))
        if upper:
            z = (MOUTH_Z - 0.0016) - t * (0.0004 + 0.0030 * root)
        else:
            z = (MOUTH_Z - 0.0018) - t * (0.0004 + 0.0070 * root)
        y0 = float(_face_y_at(mesh.verts, np.array([0.0]), np.array([MOUTH_Z]))[0])
        y = y0 - 0.0013 + 0.0010 * (x / 0.019) ** 2
        verts[idx] = np.stack([x, y, z], axis=1)

    idx = mesh.groups["tongue"]
    _rotate_jaw(verts, idx, np.full(len(idx), 0.7))
    y0 = float(_face_y_at(mesh.verts, np.array([0.0]), np.array([MOUTH_Z]))[0])
    verts[idx, 1] = y0 - 0.0016
    return verts


def _rotate_jaw(verts: np.ndarray, idx: np.ndarray, weight: np.ndarray) -> None:
    p = verts[idx] - JAW_PIVOT
    ang = JAW_ANGLE * weight
    c, s = np.cos(ang), np.sin(ang)
    y = p[:, 1] * c - p[:, 2] * s
    z = p[:, 1] * s + p[:, 2] * c
    p[:, 1] = y
    p[:, 2] = z
    verts[idx] = p + JAW_PIVOT


def compute_blendshapes(mesh: MeshData) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name, side in (("blink_l", "L"), ("blink_r", "R")):
        target = _blink_target(mesh, side)
        out[name] = (target - mesh.verts).astype(np.float32)
    target = _jaw_target(mesh)
    out["jaw_open"] = (target - mesh.verts).astype(np.float32)
    mouth_idx = mesh.groups["mouth_line"]
    out["smile"] = _smile_delta(mesh.verts, mouth_idx).astype(np.float32)
    for name in ANIME_BLENDSHAPES:
        if not np.isfinite(out[name]).all():
            raise RuntimeError(f"non-finite delta in {name}")
    return out


def blink_open_ratio(mesh: MeshData, delta: np.ndarray, side: str) -> float:
    idx = mesh.groups[f"lid_upper_{side}"]
    t = mesh.group_t[f"lid_upper_{side}"]
    free = idx[t < 0.01]
    return float(np.mean(delta[free, 2]))


__all__ = [
    "ANIME_BLENDSHAPES",
    "MATERIALS",
    "MeshData",
    "build_anime_head",
    "compute_blendshapes",
    "blink_open_ratio",
]
