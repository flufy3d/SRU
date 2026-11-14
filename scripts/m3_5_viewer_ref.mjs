/**
 * M3.5：用查看器的 Motion State/body 映射算每帧骨骼旋转与表情权重。
 *   node scripts/m3_5_viewer_ref.mjs
 * 输入 sru/data/clips/body_wave.motion.json；输出 tmp/m3_5_viewer_params.json。
 */
import fs from 'node:fs';
import * as THREE from '../vrm-viewer/node_modules/three/build/three.module.js';
import { parseMotionPayload, DIM_INDEX } from '../vrm-viewer/src/motion.js';
import { BODY_BINDINGS, EXPRESSION_BINDINGS, HEAD_LIMITS, GAZE_INPUT_DEG }
  from '../vrm-viewer/src/vrmBridge.js';

const clip = JSON.parse(fs.readFileSync('sru/data/clips/body_wave.motion.json', 'utf8'));
const parsed = parseMotionPayload(clip);
const bodies = clip.body || [];
const DEG = Math.PI / 180;
const AXIS = {
  x: new THREE.Vector3(1, 0, 0),
  y: new THREE.Vector3(0, 1, 0),
  z: new THREE.Vector3(0, 0, 1),
};
const ROW = { spine: 0, neck: 1, leftUpperArm: 2, rightUpperArm: 3, leftLowerArm: 2, rightLowerArm: 3 };
const names = [];
for (const binds of Object.values(EXPRESSION_BINDINGS)) for (const b of binds) names.push(b.name);
for (const n of ['lookLeft', 'lookRight', 'lookUp', 'lookDown']) names.push(n);
const uniq = [...new Set(names)].sort();
const out = { names: uniq, frames: [] };
for (let f = 0; f < parsed.frames.length; f += 1) {
  const motion = parsed.frames[f];
  const weights = {};
  for (const [dim, binds] of Object.entries(EXPRESSION_BINDINGS)) {
    const value = Math.min(Math.max(motion[DIM_INDEX[dim]] ?? 0, 0), 1);
    for (const bind of binds) {
      const w = Math.min(Math.max(value * bind.gain, 0), 1);
      if (w > (weights[bind.name] ?? 0)) weights[bind.name] = w;
    }
  }
  const gx = Math.min(Math.max(motion[DIM_INDEX.eye_gaze_x], -1), 1);
  const gy = Math.min(Math.max(motion[DIM_INDEX.eye_gaze_y], -1), 1);
  const yaw = -gx * GAZE_INPUT_DEG;
  const pitch = -gy * GAZE_INPUT_DEG;
  if (pitch < 0) { weights.lookDown = 0; weights.lookUp = Math.min(Math.max(-pitch / 90, 0), 1); }
  else { weights.lookUp = 0; weights.lookDown = Math.min(Math.max(pitch / 90, 0), 1); }
  if (yaw < 0) { weights.lookLeft = 0; weights.lookRight = Math.min(Math.max(-yaw / 90, 0), 1); }
  else { weights.lookRight = 0; weights.lookLeft = Math.min(Math.max(yaw / 90, 0), 1); }

  const body = bodies[f] || null;
  const rots = {};
  if (body) {
    for (const [boneName, channels] of Object.entries(BODY_BINDINGS)) {
      const q = new THREE.Quaternion();
      const values = body[ROW[boneName]];
      for (const [axisName, index, sign] of channels) {
        const qa = new THREE.Quaternion().setFromAxisAngle(AXIS[axisName], sign * values[index] * DEG);
        q.multiply(qa);
      }
      const m = new THREE.Matrix4().makeRotationFromQuaternion(q);
      rots[boneName] = [m.elements[0], m.elements[1], m.elements[2],
        m.elements[4], m.elements[5], m.elements[6],
        m.elements[8], m.elements[9], m.elements[10]];
    }
  }
  const q = new THREE.Quaternion();
  q.setFromAxisAngle(AXIS.y, -motion[DIM_INDEX.head_yaw] * HEAD_LIMITS.yaw_deg * DEG)
    .multiply(new THREE.Quaternion().setFromAxisAngle(AXIS.x,
      -motion[DIM_INDEX.head_pitch] * HEAD_LIMITS.pitch_deg * DEG))
    .multiply(new THREE.Quaternion().setFromAxisAngle(AXIS.z,
      motion[DIM_INDEX.head_roll] * HEAD_LIMITS.roll_deg * DEG));
  const hm = new THREE.Matrix4().makeRotationFromQuaternion(q);
  rots.head = [hm.elements[0], hm.elements[1], hm.elements[2],
    hm.elements[4], hm.elements[5], hm.elements[6],
    hm.elements[8], hm.elements[9], hm.elements[10]];
  out.frames.push({ weights: uniq.map((n) => weights[n] ?? 0), rotations: rots });
}
fs.writeFileSync('tmp/m3_5_viewer_params.json', JSON.stringify(out));
console.log('frames', out.frames.length);
