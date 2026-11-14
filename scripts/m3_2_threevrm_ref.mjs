/**
 * M3.2：用 three-vrm 的 VRMSpringBoneManager 跑同一段运动，导出关节尾端轨迹。
 *
 *   python scripts/m3_2_threevrm_input.py
 *   node scripts/m3_2_threevrm_ref.mjs
 *
 * 输入 tmp/m3_2_threevrm_input.json（骨骼静止世界矩阵、父表、VRMC_springBone
 * 参数、90 帧 18 维运动）；输出 tmp/m3_2_threevrm_tracks.json。
 *
 * 只模拟 VRM schema 里列出的主链关节（167 个），与 sru/spring.py 的口径一致；
 * three-vrm 的 loader 会对每条根遍历整棵子树（本模型多 10 个分叉节点），本脚本
 * 不用 GLTFLoader，所以不受影响。
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as THREE from '../vrm-viewer/node_modules/three/build/three.module.js';
import {
  VRMSpringBoneCollider,
  VRMSpringBoneColliderShapeCapsule,
  VRMSpringBoneColliderShapeSphere,
  VRMSpringBoneJoint,
  VRMSpringBoneManager,
} from '../vrm-viewer/node_modules/@pixiv/three-vrm-springbone/lib/three-vrm-springbone.module.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const INPUT = path.join(HERE, '..', 'tmp', 'm3_2_threevrm_input.json');
const OUTPUT = process.env.M3_2_OUT
  ? path.resolve(process.env.M3_2_OUT)
  : path.join(HERE, '..', 'tmp', 'm3_2_threevrm_tracks.json');
const data = JSON.parse(fs.readFileSync(INPUT, 'utf8'));

const numBones = data.bones.rest.length;
const bones = [];
const restWorld = [];
for (let i = 0; i < numBones; i += 1) {
  bones.push(new THREE.Bone());
  bones[i].name = data.bones.names[i];
  restWorld.push(new THREE.Matrix4().fromArray(data.bones.rest[i].flat()).transpose());
}
for (let i = 0; i < numBones; i += 1) {
  const p = data.bones.parents[i];
  const world = restWorld[i];
  const local = p >= 0
    ? new THREE.Matrix4().copy(restWorld[p]).invert().multiply(world)
    : world.clone();
  const pos = new THREE.Vector3();
  const quat = new THREE.Quaternion();
  const scale = new THREE.Vector3();
  local.decompose(pos, quat, scale);
  bones[i].position.copy(pos);
  bones[i].quaternion.copy(quat);
  bones[i].scale.copy(scale);
  if (p >= 0) bones[p].add(bones[i]);
}
const scene = new THREE.Scene();
const restQ = [];
const restParentQ = [];
const restParentQInv = [];
for (let i = 0; i < numBones; i += 1) {
  const q = new THREE.Quaternion();
  restWorld[i].decompose(new THREE.Vector3(), q, new THREE.Vector3());
  restQ.push(q.clone());
}
for (let i = 0; i < numBones; i += 1) {
  const p = data.bones.parents[i];
  const pq = p >= 0 ? restQ[p].clone() : new THREE.Quaternion();
  restParentQ.push(pq);
  restParentQInv.push(pq.clone().invert());
}
for (const b of bones) if (b.parent === null) scene.add(b);

// 碰撞体：作为骨骼节点的子对象，位置 = VRM 的 offset；shape.offset = 0，
// capsule 的 tail 换到“碰撞体局部”坐标（tail - offset）。
const colliderObjects = [];
const colliderGroups = data.colliderGroups.map((g) => ({ colliders: [] }));
for (const c of data.colliders) {
  let shape;
  if (c.type === 'sphere') {
    shape = new VRMSpringBoneColliderShapeSphere({ radius: c.radius, offset: new THREE.Vector3() });
  } else {
    const tailLocal = new THREE.Vector3(
      c.tail[0] - c.offset[0], c.tail[1] - c.offset[1], c.tail[2] - c.offset[2]);
    shape = new VRMSpringBoneColliderShapeCapsule({
      radius: c.radius,
      offset: new THREE.Vector3(),
      tail: tailLocal,
    });
  }
  const collider = new VRMSpringBoneCollider(shape);
  collider.position.set(c.offset[0], c.offset[1], c.offset[2]);
  bones[c.bone].add(collider);
  colliderObjects.push(collider);
  colliderGroups[data.colliderGroups.findIndex((g) => g.name === c.name)]?.colliders.push(collider);
}
// 每个碰撞体属于哪个组由 colliderGroups 的 colliders 索引决定；上面按名字找组不可靠，
// 重新按索引挂。
for (const g of colliderGroups) g.colliders = [];
for (let gi = 0; gi < data.colliderGroups.length; gi += 1) {
  for (const ci of data.colliderGroups[gi].colliders) {
    colliderGroups[gi].colliders.push(colliderObjects[ci]);
  }
}

const NO_COLLISION = process.env.M3_2_NO_COLLISION === '1';
const LEN_PROBE = [];
const _origCalc = VRMSpringBoneJoint.prototype._calcWorldSpaceBoneLength;
VRMSpringBoneJoint.prototype._calcWorldSpaceBoneLength = function patched() {
  _origCalc.call(this);
  if (this.bone.name && this.bone.name.endsWith('_02') && process.env.M3_2_PROBE === '1') {
    const bp = new THREE.Vector3(); this.bone.getWorldPosition(bp);
    const cp = new THREE.Vector3(); this.child.getWorldPosition(cp);
    LEN_PROBE.push({ name: this.bone.name, childName: this.child?.name, parentName: this.child?.parent?.name, bone: bp.toArray(), child: cp.toArray(), childPos: this.child?.position?.toArray(), boneQ: this.bone.quaternion.toArray(), childQ: this.child?.quaternion?.toArray(), len: this._worldSpaceBoneLength });
  }
};
const manager = new VRMSpringBoneManager();
const jointBones = [];
const joints = [];
for (const spring of data.springs) {
  for (let k = 0; k < spring.joints.length; k += 1) {
    const entry = spring.joints[k];
    const bone = bones[entry.bone];
    const child = k + 1 < spring.joints.length ? bones[spring.joints[k + 1].bone] : null;
    const groups = NO_COLLISION ? [] : spring.colliderGroups.map((gi) => colliderGroups[gi]).filter(Boolean);
    const joint = new VRMSpringBoneJoint(bone, child, {
      stiffness: entry.stiffness,
      gravityPower: entry.gravityPower,
      gravityDir: new THREE.Vector3(...entry.gravityDir),
      dragForce: entry.dragForce,
      hitRadius: entry.hitRadius,
    }, groups);
    manager.addJoint(joint);
    jointBones.push(entry.bone);
    joints.push(joint);
  }
}

const DEG = Math.PI / 180;
const AXIS_X = new THREE.Vector3(1, 0, 0);
const AXIS_Y = new THREE.Vector3(0, 1, 0);
const AXIS_Z = new THREE.Vector3(0, 0, 1);
const head = bones[data.bones.head];
const headRestLocal = head.quaternion.clone();
const qY = new THREE.Quaternion();
const qX = new THREE.Quaternion();
const qZ = new THREE.Quaternion();
const q = new THREE.Quaternion();

function setHead(motion, roll = 0) {
  qY.setFromAxisAngle(AXIS_Y, -motion[0] * 30 * DEG);
  qX.setFromAxisAngle(AXIS_X, -motion[1] * 20 * DEG);
  qZ.setFromAxisAngle(AXIS_Z, roll * 20 * DEG);
  q.copy(restParentQInv[data.bones.head]).multiply(qY).multiply(qX).multiply(qZ)
    .multiply(restParentQ[data.bones.head]).multiply(headRestLocal);
  head.quaternion.copy(q);
  head.updateMatrix();
  scene.updateMatrixWorld(true);
}

function zeroMotion() { return new Array(18).fill(0); }

// 与 sru/spring.py 相同：先 180 帧中性预热，再跑 90 帧片段。
scene.updateMatrixWorld(true);
manager.setInitState();
for (let i = 0; i < 180; i += 1) {
  setHead(zeroMotion());
  manager.update(data.dt);
}

const warmup = { tails: [], positions: [] };
for (const joint of joints) {
  const pos = new THREE.Vector3();
  joint.bone.getWorldPosition(pos);
  warmup.tails.push([joint._currentTail.x, joint._currentTail.y, joint._currentTail.z]);
  warmup.positions.push([pos.x, pos.y, pos.z]);
}
const frames = [];
for (let f = 0; f < data.motions.length; f += 1) {
  setHead(data.motions[f]);
  manager.update(data.dt);
  const tails = [];
  const prevs = [];
  const positions = [];
  const matrices = [];
  const lengths = [];
  for (const joint of joints) {
    const tail = joint._currentTail;
    const pos = new THREE.Vector3();
    joint.bone.getWorldPosition(pos);
    tails.push([tail.x, tail.y, tail.z]);
    prevs.push([joint._prevTail.x, joint._prevTail.y, joint._prevTail.z]);
    positions.push([pos.x, pos.y, pos.z]);
    matrices.push(joint.bone.matrixWorld.clone().transpose().toArray());
    lengths.push(joint._worldSpaceBoneLength);
  }
  const headM = new THREE.Matrix4().copy(head.matrixWorld);
  frames.push({ tails, prevs, positions, matrices, lengths, head: headM.elements.slice(), probe: LEN_PROBE.slice() });
}
fs.writeFileSync(OUTPUT, JSON.stringify({
  bones: jointBones, warmup, frames, dt: data.dt,
}), 'utf8');
console.log(`wrote ${OUTPUT}: ${frames.length} frames, ${jointBones.length} joints`);
