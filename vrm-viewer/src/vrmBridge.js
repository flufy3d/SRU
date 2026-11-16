/**
 * Motion State v0 -> VRM 1.0.
 *
 * The DeepSeek-chan VRM exposes the standard VRM preset expressions plus
 * "detail_*" custom expressions that isolate the mouth / brow components.
 * Using the detail expressions avoids the eye+mouth coupling of presets such
 * as "happy" and "angry", which would make single-dimension sweeps ambiguous.
 */

import * as THREE from 'three';
import { clamp, DIM_INDEX } from './motion.js';

export const EXPRESSION_BINDINGS = {
  eye_blink_l: [{ name: 'detail_blink_L', gain: 1 }],
  eye_blink_r: [{ name: 'detail_blink_R', gain: 1 }],
  brow_raise: [{ name: 'detail_brow_surprised', gain: 1 }],
  brow_furrow: [{ name: 'detail_brow_angry', gain: 1 }],
  mouth_open: [{ name: 'detail_aa', gain: 1 }],
  mouth_smile: [{ name: 'detail_happy_mouth', gain: 1 }],
  mouth_frown: [{ name: 'detail_sad_mouth', gain: 1 }],
  mouth_o: [{ name: 'detail_oh', gain: 1 }],
  mouth_u: [{ name: 'detail_ou', gain: 1 }],
  // VRM 1.0 has no mouthClose morph target. "ih" is the closest
  // closed-mouth shape in this model; keep the approximation explicit.
  mouth_close: [{ name: 'detail_ih', gain: 0.65 }],
};

// Mouth group: Motion State dims named mouth_* that have an expression target.
// Every detail_* mouth shape moves the tongue and teeth, so stacking them
// pushes the tongue through the chin. Normalize the group's total to 1
// (docs/spec/vrm-motion-bridge-v0.md §3.1.1). mouth_close is in the group
// because it maps to detail_ih (gain 0.65).
export const MOUTH_GROUP_DIMS = Object.keys(EXPRESSION_BINDINGS)
  .filter((dim) => dim.startsWith('mouth_'));
const MOUTH_GROUP_DIM_SET = new Set(MOUTH_GROUP_DIMS);


// Motion State v1 body channels (see docs/spec/motion-state-v1.md).
// Each entry: [boneName, [[axis, arrayIndex, sign], ...]]
export const BODY_BINDINGS = {
  spine: [['y', 1, 1], ['x', 0, 1], ['z', 2, 1]],
  neck: [['y', 1, 1], ['x', 0, 1], ['z', 2, 1]],
  leftUpperArm: [['z', 0, 1], ['y', 1, -1], ['x', 2, 1]],
  rightUpperArm: [['z', 0, -1], ['y', 1, 1], ['x', 2, 1]],
  leftLowerArm: [['y', 3, -1]],
  rightLowerArm: [['y', 3, 1]],
};

export const HEAD_LIMITS = {
  yaw_deg: 30,
  pitch_deg: 20,
  roll_deg: 20,
};

// VRM look-at input is in degrees; the model's range maps compress ±90°
// input to roughly ±10° of eye-bone rotation. 90 keeps the full designed range.
export const GAZE_INPUT_DEG = 90;

const DEG = Math.PI / 180;
const AXIS_X = new THREE.Vector3(1, 0, 0);
const AXIS_Y = new THREE.Vector3(0, 1, 0);
const AXIS_Z = new THREE.Vector3(0, 0, 1);

const _qYaw = new THREE.Quaternion();
const _qPitch = new THREE.Quaternion();
const _qRoll = new THREE.Quaternion();
const _q = new THREE.Quaternion();

function setWorldAxisRotation(node, restQuat, yaw, pitch, roll) {
  if (!node) return;
  _qYaw.setFromAxisAngle(AXIS_Y, yaw);
  _qPitch.setFromAxisAngle(AXIS_X, pitch);
  _qRoll.setFromAxisAngle(AXIS_Z, roll);
  _q.copy(restQuat).multiply(_qYaw).multiply(_qPitch).multiply(_qRoll);
  node.quaternion.copy(_q);
}

const BONE_ROW = {
  spine: 0, neck: 1, leftUpperArm: 2, rightUpperArm: 3, leftLowerArm: 2, rightLowerArm: 3,
};

export class VrmMotionBridge {
  constructor(vrm) {
    this.vrm = vrm;
    this.expressionManager = vrm.expressionManager ?? null;
    this.expressionNames = new Set();
    this.missingExpressions = new Set();

    for (const expression of this.expressionManager?.expressions ?? []) {
      this.expressionNames.add(expression.expressionName);
    }

    const humanoid = vrm.humanoid;
    const bone = (name) => humanoid?.getNormalizedBoneNode(name) ?? null;
    this.head = bone('head');
    this.eyeL = bone('leftEye');
    this.eyeR = bone('rightEye');
    this.leftUpperArm = bone('leftUpperArm');
    this.rightUpperArm = bone('rightUpperArm');
    this.leftLowerArm = bone('leftLowerArm');
    this.rightLowerArm = bone('rightLowerArm');
    this.bodyNodes = {
      spine: bone('spine'),
      neck: bone('neck'),
      leftUpperArm: this.leftUpperArm,
      rightUpperArm: this.rightUpperArm,
      leftLowerArm: this.leftLowerArm,
      rightLowerArm: this.rightLowerArm,
    };

    this.restQuaternions = new Map();
    for (const node of [
      this.head,
      this.leftUpperArm,
      this.rightUpperArm,
      this.leftLowerArm,
      this.rightLowerArm,
      this.bodyNodes.spine,
      this.bodyNodes.neck,
    ]) {
      if (node) this.restQuaternions.set(node, node.quaternion.clone());
    }

    this.pose = 'relaxed';
    this.setPose('relaxed');

    // The repaired VRM uses lookAt.type = "expression" with morph binds on
    // lookLeft/Right/Up/Down, so let three-vrm apply the gaze through its
    // VRMLookAtExpressionApplier (including the asset's range maps).
    // Disable target-following; we write yaw/pitch ourselves.
    this.lookAt = vrm.lookAt ?? null;
    if (this.lookAt) {
      this.lookAt.autoUpdate = false;
      this.lookAt.yaw = 0;
      this.lookAt.pitch = 0;
    }
  }

  /**
   * Viewer-only presentation pose. Motion State v0 has no body channels, so
   * the raw VRM T-pose is not useful for inspecting the face. "relaxed" puts
   * the arms down; "tpose" restores the asset's rest pose.
   */
  setPose(pose) {
    this.pose = pose === 'tpose' ? 'tpose' : 'relaxed';
    const relaxed = this.pose === 'relaxed';
    const rotateZ = (node, angle) => {
      if (!node) return;
      const rest = this.restQuaternions.get(node);
      if (!rest) return;
      _qRoll.setFromAxisAngle(AXIS_Z, angle);
      node.quaternion.copy(rest).multiply(_qRoll);
    };
    rotateZ(this.leftUpperArm, relaxed ? -1.08 : 0);
    rotateZ(this.rightUpperArm, relaxed ? 1.08 : 0);
    rotateZ(this.leftLowerArm, relaxed ? -0.12 : 0);
    rotateZ(this.rightLowerArm, relaxed ? 0.12 : 0);
  }

  get available() {
    return Boolean(this.vrm);
  }

  /**
   * Apply all 18 dimensions. `motion` must already be clamped.
   * Expressions are applied with max() so overlapping dimensions never
   * exceed 1.0, matching the old Blender bridge contract. The mouth group is
   * additionally normalized to a total of 1 (§3.1.1 of the bridge spec).
   */
  apply(motion, body = null) {
    if (!this.vrm) return;

    const m = (name) => motion[DIM_INDEX[name]] ?? 0;
    const em = this.expressionManager;

    if (em) {
      em.resetValues();
      // First pass: per-dimension weight from the table (gain + clamp), before
      // max-merging into expression targets. Sum order matches
      // sru/motion.py `_mouth_group_scale` so both sides agree bit for bit.
      const entries = [];
      for (const [dim, binds] of Object.entries(EXPRESSION_BINDINGS)) {
        const value = clamp(m(dim), 0, 1);
        for (const bind of binds) {
          entries.push({ dim, bind, weight: clamp(value * bind.gain, 0, 1) });
        }
      }
      let mouthTotal = 0;
      for (const entry of entries) {
        if (MOUTH_GROUP_DIM_SET.has(entry.dim)) mouthTotal += entry.weight;
      }
      const mouthScale = mouthTotal > 1 ? 1 / mouthTotal : 1;

      for (const { dim, bind, weight } of entries) {
        if (!this.expressionNames.has(bind.name)) {
          this.missingExpressions.add(bind.name);
          continue;
        }
        const w = MOUTH_GROUP_DIM_SET.has(dim) ? weight * mouthScale : weight;
        const previous = em.getValue(bind.name) ?? 0;
        if (w > previous) em.setValue(bind.name, w);
      }
    }

    const restHead = this.head ? this.restQuaternions.get(this.head) : null;
    if (this.head && restHead) {
      // Spec semantics: +yaw = character's right, +pitch = up, +roll = right.
      // Normalized VRM bones face +Z with +Y up, so yaw/pitch need a sign flip.
      setWorldAxisRotation(
        this.head,
        restHead,
        -m('head_yaw') * HEAD_LIMITS.yaw_deg * DEG,
        -m('head_pitch') * HEAD_LIMITS.pitch_deg * DEG,
        m('head_roll') * HEAD_LIMITS.roll_deg * DEG,
      );
    }

    if (this.lookAt) {
      // +eye_gaze_x = character's right; VRM +yaw = character's left.
      // +eye_gaze_y = up; VRM +pitch = down. The asset's range map turns this
      // ±90° input into a full look expression (iris morph).
      this.lookAt.yaw = -clamp(m('eye_gaze_x'), -1, 1) * GAZE_INPUT_DEG;
      this.lookAt.pitch = -clamp(m('eye_gaze_y'), -1, 1) * GAZE_INPUT_DEG;
    }

    if (body) this.applyBody(body);

    // three-vrm does not call expressionManager.update() until vrm.update().
  }

  applyBody(body) {
    const qTmp = new THREE.Quaternion();
    for (const [boneName, channels] of Object.entries(BODY_BINDINGS)) {
      const node = this.bodyNodes[boneName];
      if (!node) continue;
      const rest = this.restQuaternions.get(node);
      const values = body[BONE_ROW[boneName]];
      if (!values) continue;
      qTmp.copy(rest);
      for (const [axisName, index, sign] of channels) {
        const axis = axisName === 'x' ? AXIS_X : axisName === 'y' ? AXIS_Y : AXIS_Z;
        _qRoll.setFromAxisAngle(axis, sign * values[index] * DEG);
        qTmp.multiply(_qRoll);
      }
      node.quaternion.copy(qTmp);
    }
  }

  getStatus() {
    return {
      head: Boolean(this.head),
      eyes: Boolean(this.eyeL && this.eyeR),
      expressions: this.expressionNames.size,
      missing: [...this.missingExpressions],
    };
  }
}
