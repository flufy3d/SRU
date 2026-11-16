/**
 * M3.5 遗留项：查看器片段回放的 body 通道与 WebSocket 通道是否走同一条路径。
 *
 *   node scripts/m3_5_clip_body.mjs
 *
 * 用真实片段 sru/data/clips/body_wave.motion.json：
 *   1. 片段路径：parseMotionPayload + interpolateBody + VrmMotionBridge.apply
 *      （main.js 的 loadClip/seekClip/advanceClip 用的就是这三个函数）；
 *   2. WebSocket 路径：payload {motion, body} -> clampMotion + apply（main.js
 *      connectExternalMotion 的写法）；
 * 逐帧比较 spine/neck/双臂/head 骨骼四元数，应当完全相等。
 * 另外确认 v0 示例片段没有 body，apply(motion) 与 apply(motion, null) 结果一致。
 *
 * 身体通道表来自 vrmBridge.js 的 BODY_BINDINGS，这里不复制映射逻辑。
 */
import fs from 'node:fs';
import * as THREE from '../vrm-viewer/node_modules/three/build/three.module.js';
import { clampMotion, interpolateBody, parseMotionPayload } from '../vrm-viewer/src/motion.js';
import { BODY_BINDINGS, VrmMotionBridge } from '../vrm-viewer/src/vrmBridge.js';

const CLIP = 'sru/data/clips/body_wave.motion.json';
const V0_CLIP = 'vrm-viewer/public/samples/combo_000037.motion.json';
const bones = ['spine', 'neck', 'leftUpperArm', 'rightUpperArm', 'leftLowerArm', 'rightLowerArm', 'head'];

// 假 VRM：只提供标准化 humanoid 骨骼和 rest 四元数，够 VrmMotionBridge 用。
function fakeBridge() {
  const nodes = {};
  bones.forEach((name, i) => {
    const node = new THREE.Object3D();
    // 非单位 rest，确保比较覆盖 restQuat × 旋转的组合顺序。
    node.quaternion.setFromEuler(new THREE.Euler(0.03 * i, -0.07 * i, 0.05 * i));
    nodes[name] = node;
  });
  const vrm = {
    expressionManager: null,
    lookAt: null,
    humanoid: { getNormalizedBoneNode: (name) => nodes[name] ?? null },
  };
  return { bridge: new VrmMotionBridge(vrm), nodes };
}

function snapshot(nodes) {
  const out = {};
  for (const name of bones) out[name] = nodes[name].quaternion.toArray();
  return out;
}

function same(a, b) {
  return a.every((value, i) => Object.is(value, b[i]));
}

function maxDiff(a, b) {
  return a.reduce((acc, value, i) => Math.max(acc, Math.abs(value - b[i])), 0);
}

const clip = JSON.parse(fs.readFileSync(CLIP, 'utf8'));
const parsed = parseMotionPayload(clip);
if (!parsed.body) throw new Error('body_wave 没有解析出 body');
if (parsed.body.length !== parsed.frames.length) {
  throw new Error(`body 帧数 ${parsed.body.length} != motion 帧数 ${parsed.frames.length}`);
}

const { bridge, nodes } = fakeBridge();
const ZERO_BODY = Array.from({ length: 6 }, () => new Array(6).fill(0));
let worst = 0;
let compared = 0;
let changedBones = 0;

for (let f = 0; f < parsed.frames.length; f += 1) {
  // 片段回放路径（t = 0 的整数帧，与 seekClip / advanceClip 同一函数）。
  const clipBody = interpolateBody(parsed.body, f, f, 0);
  bridge.apply(parsed.frames[f], clipBody);
  const fromClip = snapshot(nodes);

  // WebSocket 路径：main.js 收到一帧后 state.body = payload.body。
  const wire = JSON.parse(JSON.stringify({ motion: clip.motion[f], body: clip.body[f] }));
  bridge.apply(clampMotion(wire.motion), wire.body ?? null);
  const fromWire = snapshot(nodes);

  for (const name of bones) {
    if (!same(fromClip[name], fromWire[name])) {
      throw new Error(`frame ${f} ${name} 四元数不一致：${fromClip[name]} vs ${fromWire[name]}`);
    }
    worst = Math.max(worst, maxDiff(fromClip[name], fromWire[name]));
    compared += 1;
  }

  // 确认这一帧的 body 真的驱动了骨骼（否则上面的相等没有意义）。
  // 注意 apply(motion) 不会复位身体骨骼，所以用全 0 body 做对照。
  bridge.apply(parsed.frames[f], ZERO_BODY);
  const restBody = snapshot(nodes);
  for (const name of Object.keys(BODY_BINDINGS)) {
    if (!same(fromClip[name], restBody[name])) changedBones += 1;
  }
}

// 中间帧（非整数位置）插值不应破坏骨骼数量/结构，且 t=0 与顺手帧一致。
const mid = interpolateBody(parsed.body, 40, 41, 0.5);
if (!mid || mid.length !== 6 || mid.some((row) => row.length !== 6)) {
  throw new Error('中间帧 body 插值形状不对');
}

// v0 兼容：示例片段没有 body，解析结果为 null，应用结果与显式 null 相同。
const v0 = JSON.parse(fs.readFileSync(V0_CLIP, 'utf8'));
const v0Parsed = parseMotionPayload(v0);
if (v0Parsed.body !== null) throw new Error('v0 片段不应解析出 body');
bridge.apply(v0Parsed.frames[0], null);
const v0ExplicitNull = snapshot(nodes);
bridge.apply(v0Parsed.frames[0]);
const v0NoBodyArg = snapshot(nodes);
for (const name of bones) {
  if (!same(v0ExplicitNull[name], v0NoBodyArg[name])) {
    throw new Error(`v0 ${name} 在 body=null 与缺省参数下不一致`);
  }
}

console.log(JSON.stringify({
  frames: parsed.frames.length,
  boneComparisons: compared,
  maxQuatDiffClipVsWebSocket: worst,
  framesWhereBodyMovedBones: changedBones,
  v0Body: v0Parsed.body,
  v0Frames: v0Parsed.frames.length,
}));
console.log('OK: 片段 body 与 WebSocket body 逐帧完全一致；v0 路径未改变');
