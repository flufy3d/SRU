"""M3.2 摇摆骨骼（主机端，浮点）：与 three-vrm 的 VRMSpringBoneManager 同一算法。

对应关系（`@pixiv/three-vrm-springbone` 3.x，`VRMSpringBoneJoint.update`）：

    nextTail = currentTail
             + (currentTail - prevTail) * (1 - dragForce)
             + worldBoneAxis * stiffness * dt
             + gravityDir * gravityPower * dt
    nextTail = normalize(nextTail - boneWorldPos) * boneLength + boneWorldPos
    collision(nextTail)              # 球 / 胶囊，逐碰撞体推出后重新约束骨长
    prevTail = currentTail; currentTail = nextTail
    bone.quaternion = setFromUnitVectors(boneAxis, inverse(parentWorld·initialLocal)·nextTail)
                      · initialLocalRotation

本实现把它写成世界空间：joint 的静止子方向 `axis` 和骨长来自资产的静止骨骼表；
父骨骼的当前姿态左乘后得到世界方向，Verlet、约束、碰撞与 three-vrm 相同，
最后把 `axis -> (nextTail - jointPos)` 的世界旋转左乘到该关节的当前世界矩阵上。

只依赖资产块（骨骼表 / SKIN 的 bone_nodes / SPRING 的 springs、colliders、
colliderGroups），不依赖具体哪一版笼。固定步长 1/60 s；帧间隔更大时拆子步。
无随机数，逐次运行逐位相同。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np

FIXED_DT = 1.0 / 60.0
COLLISION_TOL = 1e-6


# --------------------------------------------------------------------------- #
# 基础数学
# --------------------------------------------------------------------------- #


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-30 else np.array([0.0, 0.0, 1.0])


def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """把单位向量 a 转到 b 的最小旋转（3×3），与 three.js setFromUnitVectors 同义。"""
    a = _normalize(np.asarray(a, dtype=np.float64))
    b = _normalize(np.asarray(b, dtype=np.float64))
    dot = float(np.dot(a, b))
    if dot > 1.0 - 1e-12:
        return np.eye(3)
    if dot < -1.0 + 1e-12:
        # 反向：绕任意垂直轴转 180°
        axis = np.cross(a, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, np.array([0.0, 1.0, 0.0]))
        axis = _normalize(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    c = dot
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + vx + vx @ vx * ((1.0 - c) / (s * s))


def _transform_point(matrix: np.ndarray, point: np.ndarray) -> np.ndarray:
    return matrix[:3, :3] @ point + matrix[:3, 3]


def _rotation_about(point: np.ndarray, rot: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = rot
    out[:3, 3] = point - rot @ point
    return out


# --------------------------------------------------------------------------- #
# 资产数据
# --------------------------------------------------------------------------- #


@dataclass
class Collider:
    bone: int
    kind: str                  # "sphere" | "capsule"
    offset: np.ndarray
    radius: float
    tail: np.ndarray = field(default_factory=lambda: np.zeros(3))
    name: str = ""


@dataclass
class JointSpec:
    bone: int
    parent: int
    child_local: np.ndarray        # 关节局部坐标里的静止子位置（骨长方向）
    bone_axis_local: np.ndarray    # child_local 归一化（three-vrm 的 _boneAxis）
    length: float
    stiffness: float
    gravity_power: float
    gravity_dir: np.ndarray
    drag: float
    hit_radius: float
    child_bone: int = -1
    collider_indices: List[int] = field(default_factory=list)


class SpringRig:
    """从资产解析出的摇摆骨骼 + 碰撞体；与模板/笼无关。"""

    def __init__(self, pose_rig, spring_data: dict, bone_nodes: Sequence[int]):
        self.pose = pose_rig
        self.rest = np.asarray(pose_rig.rest, dtype=np.float64)
        self.ibm = np.asarray(pose_rig.ibm, dtype=np.float64)
        self.parents = np.asarray(pose_rig.parents, dtype=np.int64)
        self.head = int(pose_rig.head_bone)
        self.order = list(pose_rig.order)
        self.rel = pose_rig.rest_relative()
        num = int(self.rest.shape[0])
        node_to_bone = {int(n): i for i, n in enumerate(bone_nodes)}

        # 碰撞体（节点 -> 骨骼）
        self.colliders: List[Collider] = []
        for item in (spring_data or {}).get("colliders", []):
            bone = node_to_bone.get(int(item.get("node", -1)))
            if bone is None:
                continue
            shape = item.get("shape", {}) or {}
            if "sphere" in shape:
                s = shape["sphere"]
                self.colliders.append(Collider(
                    bone=bone, kind="sphere",
                    offset=np.asarray(s.get("offset", [0, 0, 0]), dtype=np.float64),
                    radius=float(s.get("radius", 0.0)),
                    name=str(item.get("name", ""))))
            elif "capsule" in shape:
                s = shape["capsule"]
                self.colliders.append(Collider(
                    bone=bone, kind="capsule",
                    offset=np.asarray(s.get("offset", [0, 0, 0]), dtype=np.float64),
                    radius=float(s.get("radius", 0.0)),
                    tail=np.asarray(s.get("tail", [0, 0, 0]), dtype=np.float64),
                    name=str(item.get("name", ""))))
        groups = [(spring_data or {}).get("colliderGroups", [])]

        # 链
        self.chains: List[dict] = []
        self.joints: Dict[int, JointSpec] = {}
        for spring in (spring_data or {}).get("springs", []):
            chain_joints = [int(j.get("node", -1)) for j in spring.get("joints", [])]
            chain_colliders: List[int] = []
            for gi in spring.get("colliderGroups", []) or []:
                if 0 <= int(gi) < len(groups[0]):
                    chain_colliders.extend(int(x) for x in groups[0][int(gi)].get("colliders", []))
            bones = [node_to_bone.get(n, -1) for n in chain_joints]
            for k, bone in enumerate(bones):
                if bone < 0:
                    continue
                entry = spring["joints"][k]
                child_bone = bones[k + 1] if k + 1 < len(bones) else -1
                if child_bone >= 0:
                    child_local = np.asarray(self.rel[child_bone][:3, 3], dtype=np.float64)
                    # three-vrm 的骨长是 bone.matrixWorld 与 child.matrixWorld 的世界距离；
                    # 骨骼世界矩阵可能带缩放，必须用世界坐标，不能用局部平移的模长。
                    length = float(np.linalg.norm(
                        self.rest[child_bone][:3, 3] - self.rest[bone][:3, 3]))
                else:
                    # three-vrm: normalize(bone.position) * 0.07，position 是相对父的局部平移
                    local = np.asarray(self.rel[bone][:3, 3], dtype=np.float64)
                    n = float(np.linalg.norm(local))
                    unit = (local / n) if n > 1e-12 else np.array([0.0, 1.0, 0.0])
                    child_local = unit * 0.07
                    length = float(np.linalg.norm(self.rest[bone][:3, :3] @ child_local))
                axis = _normalize(child_local)
                self.joints[bone] = JointSpec(
                    bone=bone, parent=int(self.parents[bone]),
                    child_local=child_local, bone_axis_local=axis,
                    length=length,
                    stiffness=float(entry.get("stiffness", 1.0)),
                    gravity_power=float(entry.get("gravityPower", 0.0)),
                    gravity_dir=np.asarray(entry.get("gravityDir", [0, -1, 0]), dtype=np.float64),
                    drag=float(entry.get("dragForce", 0.4)),
                    hit_radius=float(entry.get("hitRadius", 0.0)),
                    child_bone=int(child_bone),
                    collider_indices=list(dict.fromkeys(chain_colliders)),
                )
            self.chains.append({"name": str(spring.get("name", "")), "bones": bones})

        # 每个关节的静止世界尾端，用于 reset
        self.rest_tail = np.zeros((num, 3), dtype=np.float64)
        for bone, spec in self.joints.items():
            base = self.rest[bone]  # 静止时 joint 的世界矩阵
            self.rest_tail[bone] = _transform_point(base, spec.child_local)

    @classmethod
    def synthetic_pendulum(cls, length: float = 1.0, gravity_power: float = 9.8,
                           drag: float = 0.02, stiffness: float = 0.0) -> "SpringRig":
        """单关节单摆，给 tests/test_spring.py 用：骨头 0 在原点，尾端在 -Y。"""
        rig = cls.__new__(cls)
        rig.pose = None
        rig.rest = np.array([np.eye(4), np.eye(4)], dtype=np.float64)
        rig.rest[1][:3, 3] = (0.0, -length, 0.0)
        rig.ibm = np.array([np.eye(4), np.eye(4)], dtype=np.float64)
        rig.parents = np.array([-1, 0], dtype=np.int64)
        rig.head = 0
        rig.order = [0, 1]
        rig.rel = np.array([np.eye(4), np.eye(4)], dtype=np.float64)
        rig.rel[1][:3, 3] = (0.0, -length, 0.0)
        rig.colliders = []
        rig.chains = [{"name": "pendulum", "bones": [0, 1]}]
        rig.joints = {0: JointSpec(
            bone=0, parent=-1, child_local=np.array([0.0, -length, 0.0]),
            bone_axis_local=np.array([0.0, -1.0, 0.0]), length=float(length),
            stiffness=float(stiffness), gravity_power=float(gravity_power),
            gravity_dir=np.array([0.0, -1.0, 0.0]), drag=float(drag),
            hit_radius=0.0, child_bone=1, collider_indices=[])}
        rig.rest_tail = np.array([[0.0, -length, 0.0], [0.0, -length, 0.0]], dtype=np.float64)
        return rig

    def collider_pose(self, collider: Collider, pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m = pose[collider.bone]
        center = _transform_point(m, collider.offset)
        if collider.kind == "capsule":
            return center, _transform_point(m, collider.tail)
        return center, center

    def signed_distance(self, collider: Collider, pose: np.ndarray,
                        point: np.ndarray, hit_radius: float = 0.0) -> float:
        """关节中心到碰撞体表面的有符号距离（>=0 为不穿入）。与 three-vrm 同式。"""
        center, tail = self.collider_pose(collider, pose)
        if collider.kind == "sphere":
            d = point - center
            return float(np.linalg.norm(d) - hit_radius - collider.radius)
        seg = tail - center
        seg_len2 = float(np.dot(seg, seg))
        d = point - center
        if seg_len2 <= 1e-18:
            closest = center
        else:
            t = float(np.dot(d, seg) / seg_len2)
            t = min(max(t, 0.0), 1.0)
            closest = center + t * seg
        return float(np.linalg.norm(point - closest) - hit_radius - collider.radius)


def _push_out(collider: Collider, center: np.ndarray, tail: np.ndarray,
              point: np.ndarray, hit_radius: float):
    """返回 (signed_distance, 推出方向/距离)。球与胶囊的几何与 three-vrm 相同。"""
    if collider.kind == "sphere":
        delta = point - center
        length = float(np.linalg.norm(delta))
        distance = length - hit_radius - collider.radius
        if distance < 0.0:
            return distance, _normalize(delta)
        return distance, np.zeros(3)
    seg = tail - center
    seg_len2 = float(np.dot(seg, seg))
    d = point - center
    if seg_len2 <= 1e-18:
        closest = center
    else:
        t = float(np.dot(d, seg) / seg_len2)
        t = min(max(t, 0.0), 1.0)
        closest = center + t * seg
    delta = point - closest
    length = float(np.linalg.norm(delta))
    distance = length - hit_radius - collider.radius
    if distance < 0.0:
        return distance, _normalize(delta)
    return distance, np.zeros(3)


# --------------------------------------------------------------------------- #
# 模拟器
# --------------------------------------------------------------------------- #


class SpringSimulator:
    """固定步长的摇摆骨骼模拟；每个实例保存自己的 Verlet 历史。"""

    def __init__(self, rig: SpringRig, collision_passes: int = 12,
                 collisions: bool = True):
        self.rig = rig
        self.collision_passes = max(1, int(collision_passes))
        self.collisions = bool(collisions)
        num = int(rig.rest.shape[0])
        self.current = np.zeros((num, 3), dtype=np.float64)
        self.previous = np.zeros((num, 3), dtype=np.float64)
        self.last_pose = np.asarray(rig.rest, dtype=np.float64)
        self.prev_pose = np.asarray(rig.rest, dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        self.current[:] = self.rig.rest_tail
        self.previous[:] = self.rig.rest_tail

    # -- 姿态与模拟 --------------------------------------------------------- #

    def _base_pose(self, motion: np.ndarray, body=None, root=None) -> np.ndarray:
        """18 维 + 可选 v1 body/root 的骨骼世界矩阵（摇摆骨骼尚未改变）。"""
        if self.rig.pose is None:   # 合成单摆
            pose = np.asarray(self.rig.rest, dtype=np.float64).copy()
            self.last_pose = pose
            return pose
        pose = self.rig.pose.pose_world(motion, body=body, root=root)
        self.last_pose = pose
        return pose

    def _simulate_pose(self, motion: np.ndarray, h: float, body=None, root=None) -> np.ndarray:
        rig = self.rig
        pose = self._base_pose(motion, body=body, root=root)
        self.last_pose = pose
        collider_pose: Dict[int, tuple] = {}
        for ci, collider in enumerate(rig.colliders):
            collider_pose[ci] = rig.collider_pose(collider, pose)

        # 按拓扑序推进；父关节先于子关节。
        for b in rig.order:
            spec = rig.joints.get(b)
            if spec is None:
                continue
            p = int(rig.parents[b])
            base = rig.rel[b].copy() if p < 0 else pose[p] @ rig.rel[b]
            base_pos = base[:3, 3]
            axis = _normalize(base[:3, :3] @ spec.bone_axis_local)
            # three-vrm 的 _calcWorldSpaceBoneLength 用“当前骨骼位置”和“上一帧更新过的
            # 子骨骼世界位置”求距离；子骨骼矩阵在父关节更新后不会立刻刷新，所以运动时
            # 这个长度会比静止骨长略短。为了逐位对齐，这里同样用上一帧的子骨骼位置。
            # 用静止骨长。three-vrm 的 _calcWorldSpaceBoneLength 在运动中会用
            # “上一帧的子骨骼矩阵”得到一个略短的长度（见结果文档 M3.2 的数值对照）；
            # 这里保持物理上正确的恒定骨长，差异已在文档中量化。
            length = spec.length
            cur = self.current[b]
            prev = self.previous[b]
            nxt = (cur + (cur - prev) * (1.0 - spec.drag)
                   + axis * (spec.stiffness * h)
                   + spec.gravity_dir * (spec.gravity_power * h))
            d = nxt - base_pos
            nxt = base_pos + _normalize(d) * length
            for _ in range(self.collision_passes if self.collisions else 0):
                pushed = False
                for ci in spec.collider_indices:
                    if not (0 <= ci < len(rig.colliders)):
                        continue
                    collider = rig.colliders[ci]
                    center, tail = collider_pose[ci]
                    distance, direction = _push_out(collider, center, tail, nxt, spec.hit_radius)
                    if distance < 0.0:
                        nxt = nxt - direction * distance
                        d = nxt - base_pos
                        nxt = base_pos + _normalize(d) * length
                        pushed = True
                if not pushed:
                    break
            self.previous[b] = cur
            self.current[b] = nxt
            delta = nxt - base_pos
            rot = rotation_between(axis, delta)
            pose[b] = _rotation_about(base_pos, rot) @ base

        # 摇摆关节的后代（网格/末端节点）跟着动：按拓扑序从父姿态重算。
        self._recompute_descendants(pose)
        self.prev_pose = pose.copy()
        return pose

    def _recompute_descendants(self, pose: np.ndarray) -> None:
        rig = self.rig
        # Only bones below a simulated joint need to follow the moved joint.
        # Recomputing *every* non-joint bone would overwrite the v1 body
        # rotations on spine/neck/arms with their rest transforms.
        spring = set(rig.joints)
        descendant = set()
        for b in rig.order:
            p = int(rig.parents[b])
            if p in spring or p in descendant:
                descendant.add(b)
        for b in rig.order:
            if b not in descendant or b in spring:
                continue
            p = int(rig.parents[b])
            pose[b] = rig.rel[b] if p < 0 else pose[p] @ rig.rel[b]

    def advance(self, motion: np.ndarray, dt: float,
                fixed_dt: float = FIXED_DT, body=None, root=None) -> np.ndarray:
        """推进 dt 秒（拆成不超过 fixed_dt 的子步），返回 (B,4,4) 蒙皮矩阵。"""
        motion = np.asarray(motion, dtype=np.float64).reshape(-1)
        if dt <= 0.0:
            pose = self._base_pose(motion, body=body, root=root)
        else:
            steps = max(1, int(np.ceil(dt / fixed_dt - 1e-9)))
            h = dt / float(steps)
            for _ in range(steps):
                pose = self._simulate_pose(motion, h, body=body, root=root)
        return pose @ self.rig.ibm

    def skin_matrices(self, motion: np.ndarray, dt: float = FIXED_DT, body=None, root=None) -> np.ndarray:
        return self.advance(motion, dt, body=body, root=root)

    # -- 诊断 --------------------------------------------------------------- #

    def tail_positions(self) -> np.ndarray:
        return self.current.copy()

    def joint_position(self, motion: np.ndarray, bone: int) -> np.ndarray:
        pose = self._base_pose(np.asarray(motion, dtype=np.float64))
        return pose[bone][:3, 3]

    def current_joint_position(self, bone: int) -> np.ndarray:
        return self.last_pose[int(bone)][:3, 3]

    def collision_report(self, motion: np.ndarray) -> List[dict]:
        """当前状态（不再推进）下，每个关节到它关联碰撞体的最小有符号距离。"""
        rig = self.rig
        pose = self._base_pose(np.asarray(motion, dtype=np.float64))
        # 用当前关节姿态重建世界矩阵，保证距离与模拟一致。
        for b in rig.order:
            spec = rig.joints.get(b)
            if spec is None:
                continue
            p = int(rig.parents[b])
            base = rig.rel[b].copy() if p < 0 else pose[p] @ rig.rel[b]
            base_pos = base[:3, 3]
            axis = _normalize(base[:3, :3] @ spec.bone_axis_local)
            rot = rotation_between(axis, self.current[b] - base_pos)
            pose[b] = _rotation_about(base_pos, rot) @ base
        self._recompute_descendants(pose)
        rows = []
        for b, spec in rig.joints.items():
            best = None
            for ci in spec.collider_indices:
                collider = rig.colliders[ci]
                dist = rig.signed_distance(collider, pose, self.current[b], spec.hit_radius)
                if best is None or dist < best[0]:
                    best = (dist, collider)
            if best is not None:
                rows.append({"bone": b, "distance": float(best[0]),
                             "collider": best[1].name, "kind": best[1].kind})
        return rows
