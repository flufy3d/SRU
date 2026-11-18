/**
 * Motion State v0 — the frozen SRU control schema.
 *
 * Keep this file in sync with sru/motion.py and
 * docs/spec/motion-state-v0.md. Field order and ranges are part of the
 * contract; changing them requires a version bump.
 */

export const MOTION_VERSION = '0.1.0';

// Motion State v1 optional body channels: 6 rows (spine / neck / left_arm /
// right_arm / left_leg / right_leg) x 6 values, degrees. See
// docs/spec/motion-state-v1.md section 3. The 18 dims stay untouched.
export const BODY_ROWS = 6;
export const BODY_COLS = 6;

export const DIM_NAMES = [
  'head_yaw',
  'head_pitch',
  'head_roll',
  'eye_blink_l',
  'eye_blink_r',
  'eye_gaze_x',
  'eye_gaze_y',
  'brow_raise',
  'brow_furrow',
  'mouth_open',
  'mouth_smile',
  'mouth_frown',
  'mouth_o',
  'mouth_u',
  'mouth_close',
  'cam_orbit_x',
  'cam_orbit_y',
  'cam_distance',
];

export const DIM_RANGES = {
  head_yaw: [-1, 1],
  head_pitch: [-1, 1],
  head_roll: [-1, 1],
  eye_blink_l: [0, 1],
  eye_blink_r: [0, 1],
  eye_gaze_x: [-1, 1],
  eye_gaze_y: [-1, 1],
  brow_raise: [0, 1],
  brow_furrow: [0, 1],
  mouth_open: [0, 1],
  mouth_smile: [0, 1],
  mouth_frown: [0, 1],
  mouth_o: [0, 1],
  mouth_u: [0, 1],
  mouth_close: [0, 1],
  cam_orbit_x: [-1, 1],
  cam_orbit_y: [-1, 1],
  cam_distance: [-1, 1],
};

export const DIM_INDEX = Object.fromEntries(DIM_NAMES.map((name, i) => [name, i]));

export const GROUPS = [
  { id: 'head', title: '头部 Head', hint: '±30° / ±20° / ±20°', dims: [0, 1, 2] },
  { id: 'eyes', title: '眼睛 Eyes', hint: 'blink / gaze', dims: [3, 4, 5, 6] },
  { id: 'brows', title: '眉毛 Brows', hint: 'raise / furrow', dims: [7, 8] },
  {
    id: 'mouth',
    title: '嘴部 Mouth',
    hint: 'open / smile / frown / O / U / close',
    dims: [9, 10, 11, 12, 13, 14],
  },
  { id: 'camera', title: '相机 Camera', hint: 'orbit ±20° / ±15° · 0.85–1.15×', dims: [15, 16, 17] },
];

export const LABELS = {
  head_yaw: ['头部左右', 'head yaw'],
  head_pitch: ['头部俯仰', 'head pitch'],
  head_roll: ['头部侧倾', 'head roll'],
  eye_blink_l: ['左眼眨眼', 'blink L'],
  eye_blink_r: ['右眼眨眼', 'blink R'],
  eye_gaze_x: ['视线左右', 'gaze X'],
  eye_gaze_y: ['视线上下', 'gaze Y'],
  brow_raise: ['挑眉', 'brow raise'],
  brow_furrow: ['皱眉', 'brow furrow'],
  mouth_open: ['张嘴', 'mouth open'],
  mouth_smile: ['微笑', 'smile'],
  mouth_frown: ['撇嘴', 'frown'],
  mouth_o: ['圆唇 O', 'mouth O'],
  mouth_u: ['噘嘴 U', 'mouth U'],
  mouth_close: ['闭唇', 'mouth close'],
  cam_orbit_x: ['镜头左右', 'camera orbit X'],
  cam_orbit_y: ['镜头上下', 'camera orbit Y'],
  cam_distance: ['镜头远近', 'camera distance'],
};

export const PRESETS = [
  { id: 'neutral', name: '中性', motion: {} },
  { id: 'smile', name: '微笑', motion: { mouth_smile: 1 } },
  { id: 'blink', name: '左眨眼', motion: { eye_blink_l: 1 } },
  { id: 'look', name: '看右', motion: { eye_gaze_x: 1 } },
  { id: 'surprise', name: '惊讶', motion: { brow_raise: 1, mouth_open: 0.8 } },
  { id: 'angry', name: '皱眉', motion: { brow_furrow: 1, mouth_frown: 0.7 } },
  { id: 'camera', name: '镜头右', motion: { cam_orbit_x: 1 } },
];

export function clamp(value, lo, hi) {
  return Math.min(Math.max(Number(value) || 0, lo), hi);
}

export function clampDim(name, value) {
  const [lo, hi] = DIM_RANGES[name];
  return clamp(value, lo, hi);
}

export function neutralMotion() {
  return new Float64Array(DIM_NAMES.length);
}

export function clampMotion(values) {
  const out = new Float64Array(DIM_NAMES.length);
  for (let i = 0; i < DIM_NAMES.length; i += 1) {
    out[i] = clampDim(DIM_NAMES[i], values?.[i] ?? 0);
  }
  return out;
}

/**
 * Accept the three useful shapes:
 *   [18 numbers]
 *   { motion: [18 numbers] }
 *   { fps: 24, motion: [[18], ...] } / { fps: 24, frames: [[18], ...] }
 * Motion State v1 payloads may also carry a parallel `body` array. It is
 * returned as `body: [[6x6], ...]`, or `null` when the payload has no body
 * (every v0 payload), so callers can leave the current body pose untouched.
 */
export function parseMotionPayload(payload) {
  let data = payload;
  if (typeof data === 'string') {
    data = JSON.parse(data);
  }
  if (!data || typeof data !== 'object') {
    throw new Error('不是有效的 JSON');
  }

  let frames;
  let fps = 24;
  let source = 'json';
  let rawBody = null;

  if (Array.isArray(data)) {
    if (Array.isArray(data[0])) {
      frames = data;
    } else {
      frames = [data];
    }
  } else {
    fps = Number(data.fps) || 24;
    source = typeof data.source === 'string' ? data.source : 'json';
    const raw = data.frames ?? data.motion;
    if (!Array.isArray(raw)) {
      throw new Error('缺少 frames / motion 数组');
    }
    frames = Array.isArray(raw[0]) ? raw : [raw];
    rawBody = data.body ?? null;
  }

  if (!frames.length) {
    throw new Error('动画为空');
  }
  const rows = frames.map((row) => {
    if (!Array.isArray(row) && !ArrayBuffer.isView(row)) {
      throw new Error('帧必须是 18 个数字的数组');
    }
    if (row.length < DIM_NAMES.length) {
      throw new Error(`帧只有 ${row.length} 维，需要 ${DIM_NAMES.length} 维`);
    }
    return Array.from(clampMotion(Array.from(row)));
  });

  return {
    fps: Math.max(1, fps),
    frames: rows,
    body: parseBodyFrames(rawBody, rows.length),
    root: parsePoseFrames(data?.root, rows.length, 'root'),
    camera: parsePoseFrames(data?.camera, rows.length, 'camera'),
    source,
  };
}

function parsePoseFrames(raw, frameCount, label) {
  if (raw === undefined || raw === null) return null;
  if (!Array.isArray(raw) || !raw.length) return null;
  const frames = raw.length === frameCount && !Array.isArray(raw[0]?.[0]) && typeof raw[0] === 'object'
    ? raw
    : (frameCount === 1 ? [raw] : null);
  if (!frames || frames.length !== frameCount) {
    throw new Error(`${label} 有 ${raw.length} 项，motion 有 ${frameCount} 帧`);
  }
  return frames.map((item) => ({ ...item }));
}

export function interpolatePose(frames, i0, i1, t) {
  if (!frames) return null;
  const a = frames[i0 % frames.length] ?? {};
  if (!(t > 0)) return { ...a };
  const b = frames[i1 % frames.length] ?? a;
  const out = {};
  for (const key of new Set([...Object.keys(a), ...Object.keys(b)])) {
    const va = a[key];
    const vb = b[key];
    if (Array.isArray(va)) {
      out[key] = va.map((value, i) => value + (((vb?.[i] ?? value) - value) * t));
    } else if (typeof va === 'number' && typeof vb === 'number') {
      out[key] = va + (vb - va) * t;
    } else {
      out[key] = va;
    }
  }
  return out;
}

function parseBodyFrames(rawBody, frameCount) {
  if (rawBody === undefined || rawBody === null) return null;
  if (!Array.isArray(rawBody)) {
    throw new Error('body 必须是逐帧数组');
  }
  // Spec: an empty body is equivalent to a missing one (v0 behavior).
  if (!rawBody.length) return null;
  // Accept the single-frame shape used by WebSocket messages:
  // {motion:[18], body:[[6],...]} -> one body frame.
  if (frameCount === 1 && rawBody.length === BODY_ROWS && Array.isArray(rawBody[0])) {
    rawBody = [rawBody];
  }
  if (rawBody.length !== frameCount) {
    throw new Error(`body 有 ${rawBody.length} 帧，motion 有 ${frameCount} 帧`);
  }
  return rawBody.map((frame, frameIndex) => {
    if (!Array.isArray(frame) || frame.length < BODY_ROWS) {
      throw new Error(`第 ${frameIndex} 帧 body 必须是 ${BODY_ROWS}×${BODY_COLS} 数组`);
    }
    return frame.map((row) => {
      if (!Array.isArray(row) || row.length < BODY_COLS) {
        throw new Error(`第 ${frameIndex} 帧 body 每行需要 ${BODY_COLS} 个数字`);
      }
      return row.slice(0, BODY_COLS).map((value) => Number(value));
    });
  });
}

/**
 * Body channels for a playback position, linearly interpolated between frames
 * exactly like the 18 dims. Values are passed through unchanged (no clamping)
 * so a clip frame and the same frame over the WebSocket take the identical
 * path into VrmMotionBridge.applyBody. Returns null when the clip has no body.
 */
export function interpolateBody(bodyFrames, i0, i1, t) {
  if (!bodyFrames) return null;
  const a = bodyFrames[i0 % bodyFrames.length];
  if (!(t > 0)) return a.map((row) => row.slice());
  const b = bodyFrames[i1 % bodyFrames.length] ?? a;
  return a.map((row, r) => row.map((value, c) => value + ((b[r]?.[c] ?? value) - value) * t));
}

export function motionToObject(motion) {
  return Object.fromEntries(DIM_NAMES.map((name, i) => [name, Number(motion[i].toFixed(4))]));
}

export function motionToArray(motion) {
  return Array.from(motion, (v) => Number(v.toFixed(4)));
}

export function formatValue(value) {
  const shown = Math.abs(value) < 0.0005 ? 0 : value;
  return `${shown >= 0 ? '+' : ''}${shown.toFixed(2)}`;
}
