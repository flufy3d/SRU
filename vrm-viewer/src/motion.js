/**
 * Motion State v0 — the frozen NRU control schema.
 *
 * Keep this file in sync with nru/motion.py and
 * docs/spec/motion-state-v0.md. Field order and ranges are part of the
 * contract; changing them requires a version bump.
 */

export const MOTION_VERSION = '0.1.0';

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

  return { fps: Math.max(1, fps), frames: rows, source };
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
