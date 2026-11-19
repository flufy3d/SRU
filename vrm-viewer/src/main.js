import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';
import {
  DIM_NAMES,
  DIM_RANGES,
  GROUPS,
  LABELS,
  MOTION_VERSION,
  PRESETS,
  clampDim,
  clampMotion,
  formatValue,
  interpolateBody,
  interpolatePose,
  motionToArray,
  motionToObject,
  neutralMotion,
  parseMotionPayload,
} from './motion.js';
import { VrmMotionBridge } from './vrmBridge.js';
import './style.css';

const DEFAULT_VRM_URL = `${import.meta.env.BASE_URL}DeepSeek-chan.vrm`;
const DEG = Math.PI / 180;

const stage = document.querySelector('#stage');
const dropOverlay = document.querySelector('#drop-overlay');
const loading = document.querySelector('#loading');
const loadingTitle = document.querySelector('#loading-title');
const loadingDetail = document.querySelector('#loading-detail');
const modelBadge = document.querySelector('#model-badge');
const fpsBadge = document.querySelector('#fps-badge');
const statusEl = document.querySelector('#status');
const controlsEl = document.querySelector('#controls');
const presetsEl = document.querySelector('#presets');
const clipPanel = document.querySelector('#clip-panel');
const clipName = document.querySelector('#clip-name');
const clipMeta = document.querySelector('#clip-meta');
const clipScrub = document.querySelector('#clip-scrub');
const playButton = document.querySelector('#play-button');
const toastEl = document.querySelector('#toast');
const jsonDialog = document.querySelector('#json-dialog');
const jsonText = document.querySelector('#json-text');
const auditDialog = document.querySelector('#audit-dialog');
const auditBody = document.querySelector('#audit-body');
const auditRun = document.querySelector('#audit-run');

const state = {
  motion: neutralMotion(),
  body: null,
  root: null,
  cameraV1: null,
  sceneRest: null,
  baseFov: 30,
  vrm: null,
  bridge: null,
  modelName: '',
  bounds: null,
  headTarget: new THREE.Vector3(0, 1.2, 0),
  baseDistance: 1,
  clip: null,
  clipPos: 0,
  playing: false,
  auditBusy: false,
  lastAudit: null,
};

const rowUi = new Map();
let toastTimer = 0;
let activeTimer = 0;
let fpsAccum = 0;
let fpsFrames = 0;
let captureActive = false;

// Capture/URL parameters are parsed once and reused below. `lightyaw` rotates the
// key directional light around world Y for the M4.1 lighting sweep; the default
// (absent/0) leaves the viewer exactly as before.
const VIEW_PARAMS = new URLSearchParams(location.search);
const LIGHT_YAW_DEG = Number(VIEW_PARAMS.get('lightyaw') || 0);
// M4.2 reference only: `?shadow=1` turns on three.js shadow mapping for the key
// light (4096² map) so the viewer can produce a shadow reference image. Absent or
// any other value leaves the renderer exactly as before (no shadow map, same
// shaders), so the default frames are byte-identical.
const SHADOW_ON = VIEW_PARAMS.get('shadow') === '1';
const SHADOW_MAP_SIZE = Number(VIEW_PARAMS.get('shadowmapsize') || 4096);
// `lightpitch` rotates the key light about the world X axis after the yaw
// (M4.2 elevation sweep); absent/0 leaves the lights untouched.
const LIGHT_PITCH_DEG = Number(VIEW_PARAMS.get('lightpitch') || 0);
// M4.2 diagnosis only (`?shadow=1&shadowvis=1`): render the key light's shadow
// visibility itself (white = lit, black = shadowed) instead of the shaded
// colour, so the reference mask is not derived from a tiny brightness
// difference. `shadowtargety` / `shadowbox` / `shadownormalbias` /
// `shadowbias` / `shadowradius` let the comparison align the reference-side
// settings to the SRU model without touching the default render.
function shadowParam(name, fallback) {
  const value = Number(VIEW_PARAMS.get(name));
  return Number.isFinite(value) && VIEW_PARAMS.has(name) ? value : fallback;
}
const SHADOW_VIS = SHADOW_ON && VIEW_PARAMS.get('shadowvis') === '1';
const SHADOW_TARGET_Y = shadowParam('shadowtargety', 0.0);
const SHADOW_BOX = shadowParam('shadowbox', 2.2);
const SHADOW_NORMAL_BIAS = shadowParam('shadownormalbias', 0.01);
const SHADOW_BIAS = shadowParam('shadowbias', -0.0004);
const SHADOW_RADIUS = shadowParam('shadowradius', 1);
// M4.2 final-image only (`?keyonly=1`, default off): hide the fill/rim/hemisphere
// lights so the key light's shadow is visible in the coloured render. The default
// path is unchanged.
const KEY_ONLY = VIEW_PARAMS.get('keyonly') === '1';

// ---------------------------------------------------------------- renderer

const renderer = new THREE.WebGLRenderer({
  antialias: true,
  alpha: true,
  preserveDrawingBuffer: true,
  powerPreference: 'high-performance',
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NoToneMapping;
// The shadow-visibility debug image is a linear 0..1 mask; skip the sRGB
// transfer so 255 * shadowMask maps directly to pixel values.
if (SHADOW_VIS) renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
renderer.setClearColor(0x000000, 0);
stage.prepend(renderer.domElement);
renderer.domElement.tabIndex = 0;
if (SHADOW_ON) {
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
}

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(30, 1, 0.01, 50);

const hemi = new THREE.HemisphereLight(0xeaf8ff, 0x2a2038, 1.7);
scene.add(hemi);

const key = new THREE.DirectionalLight(0xffffff, 2.2);
key.position.set(1.4, 2.8, 3.2);
scene.add(key);

const fill = new THREE.DirectionalLight(0x9ed8ff, 1.1);
fill.position.set(-2.6, 1.4, 2.0);
scene.add(fill);

const rim = new THREE.DirectionalLight(0xffb7e0, 1.25);
rim.position.set(0.4, 2.2, -2.8);
scene.add(rim);

if ((Number.isFinite(LIGHT_YAW_DEG) && LIGHT_YAW_DEG !== 0)
    || (Number.isFinite(LIGHT_PITCH_DEG) && LIGHT_PITCH_DEG !== 0)) {
  let { x, y, z } = key.position;
  // Only the key light is yawed/pitched: the sweep is meant to show the
  // terminator moving, and rotating all three lights at once nearly cancels out.
  if (Number.isFinite(LIGHT_YAW_DEG) && LIGHT_YAW_DEG !== 0) {
    const a = (LIGHT_YAW_DEG * Math.PI) / 180;
    const c = Math.cos(a);
    const s = Math.sin(a);
    [x, z] = [c * x + s * z, -s * x + c * z];
  }
  if (Number.isFinite(LIGHT_PITCH_DEG) && LIGHT_PITCH_DEG !== 0) {
    const a = (LIGHT_PITCH_DEG * Math.PI) / 180;
    const c = Math.cos(a);
    const s = Math.sin(a);
    [y, z] = [c * y - s * z, s * y + c * z];
  }
  key.position.set(x, y, z);
}

if (SHADOW_ON) {
  // Only the key light casts: it is the one the SRU shadow pass models. The
  // shadow camera is fitted to the character (spans y 0..1.8 m), so the target
  // is lifted to the chest and the ortho box is 2.8 m wide -> 0.68 mm/texel at
  // 4096². `normalBias` is three.js' normal offset, `bias` the constant one.
  key.castShadow = true;
  key.target.position.set(0, SHADOW_TARGET_Y, 0);
  scene.add(key.target);
  key.shadow.mapSize.set(SHADOW_MAP_SIZE, SHADOW_MAP_SIZE);
  key.shadow.camera.left = -SHADOW_BOX;
  key.shadow.camera.right = SHADOW_BOX;
  key.shadow.camera.top = SHADOW_BOX;
  key.shadow.camera.bottom = -SHADOW_BOX;
  key.shadow.camera.near = 0.5;
  key.shadow.camera.far = 20;
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.bias = SHADOW_BIAS;
  key.shadow.normalBias = SHADOW_NORMAL_BIAS;
  key.shadow.radius = SHADOW_RADIUS;
}

// `shadowvis` debug material: a plain white Lambert surface lit by the key
// light only. The capture saves the same frame with `castShadow` off as
// `<name>_0000_lit.png`; the ratio of the two (linear output) is the shadow
// visibility itself, without relying on ShadowMaterial's alpha blending.
const shadowVisMaterial = SHADOW_VIS
  ? new THREE.MeshLambertMaterial({ color: 0xffffff })
  : null;
if (SHADOW_VIS) {
  hemi.visible = false;
  fill.visible = false;
  rim.visible = false;
}
if (KEY_ONLY) {
  hemi.visible = false;
  fill.visible = false;
  rim.visible = false;
}

const clock = new THREE.Clock();

function resize() {
  const w = Math.max(1, stage.clientWidth);
  const h = Math.max(1, stage.clientHeight);
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}

new ResizeObserver(resize).observe(stage);
resize();

// ------------------------------------------------------------------- UI

function buildControls() {
  for (const group of GROUPS) {
    const section = document.createElement('div');
    section.className = 'group';
    section.innerHTML = `<div class="group-title"><span>${group.title}</span><small>${group.hint}</small></div>`;

    for (const index of group.dims) {
      const name = DIM_NAMES[index];
      const [lo, hi] = DIM_RANGES[name];
      const [zh, en] = LABELS[name];
      const row = document.createElement('div');
      row.className = 'row';
      row.dataset.dim = String(index);
      row.innerHTML = `
        <div class="row-label"><strong>${zh}</strong><code>${en}</code></div>
        <input type="range" min="${lo}" max="${hi}" step="0.01" value="0" aria-label="${name}" />
        <span class="row-value">+0.00</span>
      `;
      const input = row.querySelector('input');
      const output = row.querySelector('.row-value');
      input.addEventListener('input', () => {
        setDim(index, Number(input.value), { manual: true });
      });
      section.appendChild(row);
      rowUi.set(index, { row, input, output });
    }
    controlsEl.appendChild(section);
  }
  syncUi();
}

function buildPresets() {
  for (const preset of PRESETS) {
    const button = document.createElement('button');
    button.className = 'preset';
    button.textContent = preset.name;
    button.dataset.preset = preset.id;
    button.addEventListener('click', () => applyPreset(preset));
    presetsEl.appendChild(button);
  }
}

function sliderUnit(name, value) {
  const [lo, hi] = DIM_RANGES[name];
  return hi === lo ? 0 : (value - lo) / (hi - lo);
}

function updateRow(index) {
  const ui = rowUi.get(index);
  if (!ui) return;
  const name = DIM_NAMES[index];
  const value = state.motion[index];
  ui.input.value = String(value);
  ui.output.textContent = formatValue(value);
  ui.input.style.setProperty('--u', String(sliderUnit(name, value)));
}

function syncUi() {
  for (let i = 0; i < DIM_NAMES.length; i += 1) updateRow(i);
}

function markActive(index) {
  const ui = rowUi.get(index);
  if (!ui) return;
  for (const other of rowUi.values()) other.row.classList.remove('active');
  ui.row.classList.add('active');
  window.clearTimeout(activeTimer);
  activeTimer = window.setTimeout(() => ui.row.classList.remove('active'), 1300);
}

function setDim(index, value, { manual = false, silent = false } = {}) {
  const name = DIM_NAMES[index];
  state.motion[index] = clampDim(name, value);
  if (!silent) {
    updateRow(index);
    markActive(index);
  }
  if (manual) {
    pauseClip();
    clearPresetHighlight();
  }
}

function applyMotion(values, { silent = false, body = undefined } = {}) {
  state.motion = clampMotion(values);
  if (body !== undefined) state.body = body;
  if (!silent) syncUi();
}

function setMotionFromArray(values, options = {}) {
  applyMotion(values, options);
}

function resetMotion({ notify = true } = {}) {
  applyMotion(neutralMotion());
  // Clear a body pose that came from clip playback; a body fed over the
  // WebSocket belongs to that channel and is left alone.
  if (state.clip?.body) state.body = null;
  if (state.clip?.root) state.root = null;
  if (state.clip?.camera) state.cameraV1 = null;
  state.clipPos = 0;
  state.playing = false;
  updatePlayButton();
  if (state.clip) clipScrub.value = '0';
  clearPresetHighlight();
  if (notify) showToast('已重置为中性');
}

function applyPreset(preset) {
  pauseClip();
  applyMotion(neutralMotion());
  for (const [name, value] of Object.entries(preset.motion)) {
    state.motion[DIM_NAMES.indexOf(name)] = clampDim(name, value);
  }
  syncUi();
  for (const button of presetsEl.querySelectorAll('.preset')) {
    button.classList.toggle('active', button.dataset.preset === preset.id);
  }
  showToast(`预设：${preset.name}`);
}

function clearPresetHighlight() {
  for (const button of presetsEl.querySelectorAll('.preset')) button.classList.remove('active');
}

function updatePlayButton() {
  playButton.textContent = state.playing ? '❚❚' : '▶';
  playButton.title = state.playing ? '暂停 (空格)' : '播放 (空格)';
}

function showToast(message) {
  toastEl.textContent = message;
  toastEl.classList.add('show');
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => toastEl.classList.remove('show'), 1900);
}

function setLoading(visible, title = '正在载入 VRM…', detail = '') {
  loading.classList.toggle('hidden', !visible);
  loadingTitle.textContent = title;
  loadingDetail.textContent = detail;
}

function setStatus(text) {
  statusEl.textContent = text;
}

function setButtonsEnabled(enabled) {
  document.querySelector('#export-button').disabled = !enabled;
  document.querySelector('#audit-button').disabled = !enabled;
  document.querySelector('#pose-button').disabled = !enabled;
  updatePlayButton();
}

function togglePose() {
  if (!state.bridge) return;
  const next = state.bridge.pose === 'relaxed' ? 'tpose' : 'relaxed';
  state.bridge.setPose(next);
  document.querySelector('#pose-button').textContent = next === 'relaxed' ? '姿态：自然' : '姿态：T-pose';
  showToast(next === 'relaxed' ? '自然垂手姿态' : 'T-pose');
}

// ---------------------------------------------------------------- camera

const cameraDebug = {
  fixed: null,      // {eye:[3], target:[3], fov}
  useMotion: false, // apply the 18 camera dims around `fixed`
  baseRest: null,   // rest head world quaternion for head-orientation metrics
};

function applyV1Camera(eye, target, fov) {
  let e = new THREE.Vector3(...eye);
  let t = new THREE.Vector3(...target);
  let f = fov;
  const v1 = state.cameraV1;
  if (v1) {
    const pos = new THREE.Vector3(...(v1.position ?? [0, 0, 0]));
    const rot = v1.rotation_euler ?? [0, 0, 0];
    const m = new THREE.Matrix4().makeRotationFromEuler(
      new THREE.Euler(rot[0] * DEG, rot[1] * DEG, rot[2] * DEG, 'XYZ'),
    );
    e = t.clone().add(e.clone().sub(t).applyMatrix4(m)).add(pos);
    t = t.clone().add(pos);
    if (typeof v1.fov_deg === 'number' && v1.fov_deg > 0) f = v1.fov_deg;
  }
  return { eye: e, target: t, fov: f };
}

function updateCamera(motion = state.motion) {
  if (cameraDebug.fixed) {
    const { eye, target, fov } = cameraDebug.fixed;
    let e = new THREE.Vector3(...eye);
    let t = new THREE.Vector3(...target);
    if (cameraDebug.useMotion) {
      // Same semantics as sru.rig.motion.camera_from_motion (M3.3 camera baseline).
      const az = -motion[15] * 20 * DEG;
      const el = motion[16] * 15 * DEG;
      const radius = e.distanceTo(t);
      const baseAz = Math.atan2(e.x - t.x, e.z - t.z);
      const baseEl = Math.asin(Math.max(-1, Math.min(1, (e.y - t.y) / radius)));
      const r = radius * (1 + 0.15 * motion[17]);
      e = new THREE.Vector3(
        t.x + r * Math.cos(baseEl + el) * Math.sin(baseAz + az),
        t.y + r * Math.sin(baseEl + el),
        t.z + r * Math.cos(baseEl + el) * Math.cos(baseAz + az),
      );
    }
    const applied = applyV1Camera([e.x, e.y, e.z], [t.x, t.y, t.z], fov);
    camera.position.copy(applied.eye);
    camera.lookAt(applied.target);
    camera.fov = applied.fov;
    camera.updateProjectionMatrix();
    return;
  }
  const az = -motion[15] * 20 * DEG;
  const el = motion[16] * 15 * DEG;
  const radius = state.baseDistance * (1 + 0.15 * motion[17]);
  const t = state.headTarget;
  const eye = new THREE.Vector3(
    t.x + radius * Math.cos(el) * Math.sin(az),
    t.y + radius * Math.sin(el),
    t.z + radius * Math.cos(el) * Math.cos(az),
  );
  const applied = applyV1Camera([eye.x, eye.y, eye.z], [t.x, t.y, t.z],
    state.cameraV1 ? camera.fov : state.baseFov);
  camera.position.copy(applied.eye);
  camera.lookAt(applied.target);
  camera.fov = applied.fov;
  camera.updateProjectionMatrix();
}

function applyRoot() {
  if (!state.vrm) return;
  const rest = state.sceneRest ?? {
    position: new THREE.Vector3(),
    quaternion: new THREE.Quaternion(),
  };
  const root = state.root;
  const rq = new THREE.Quaternion();
  if (root) {
    const rot = root.rotation_euler ?? [0, 0, 0];
    rq.setFromEuler(new THREE.Euler(rot[0] * DEG, rot[1] * DEG, rot[2] * DEG, 'XYZ'));
    const pos = root.position ?? [0, 0, 0];
    state.vrm.scene.position.set(rest.position.x + pos[0], rest.position.y + pos[1], rest.position.z + pos[2]);
  } else {
    state.vrm.scene.position.copy(rest.position);
  }
  state.vrm.scene.quaternion.copy(rq).multiply(rest.quaternion);
}

function frameModel(vrm) {
  vrm.scene.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(vrm.scene);
  if (box.isEmpty()) {
    state.headTarget.set(0, 1.2, 0);
    state.baseDistance = 1;
    return;
  }
  const size = new THREE.Vector3();
  box.getSize(size);
  const height = Math.max(size.y, 0.5);
  const head = vrm.humanoid?.getNormalizedBoneNode('head');
  if (head) {
    head.getWorldPosition(state.headTarget);
    state.headTarget.y -= height * 0.1;
  } else {
    state.headTarget.set(0, box.min.y + height * 0.8, 0);
  }
  state.baseDistance = Math.max(0.35, height * 0.8);
  state.bounds = { min: box.min, max: box.max, height };
  updateCamera(neutralMotion());
}

// ------------------------------------------------------------------ load

function disposeModel() {
  if (!state.vrm) return;
  scene.remove(state.vrm.scene);
  VRMUtils.deepDispose(state.vrm.scene);
  state.vrm = null;
  state.bridge = null;
}

async function loadVrm(url, label = 'DeepSeek-chan.vrm') {
  setLoading(true, `正在载入 ${label}`, '准备中…');
  dropOverlay.classList.add('hidden');

  const loader = new GLTFLoader();
  loader.register((parser) => new VRMLoaderPlugin(parser));

  try {
    const gltf = await loader.loadAsync(url, (event) => {
      if (event.total) {
        const pct = Math.min(100, Math.round((event.loaded / event.total) * 100));
        setLoading(true, `正在载入 ${label}`, `${pct}% · ${(event.loaded / 1048576).toFixed(1)} MB`);
      } else {
        setLoading(true, `正在载入 ${label}`, `${(event.loaded / 1048576).toFixed(1)} MB`);
      }
    });

    disposeModel();
    const vrm = gltf.userData.vrm;
    if (!vrm) {
      throw new Error('这个 GLB 不含 VRM 扩展；请使用 VRM 1.0 模型。');
    }

    state.vrm = vrm;
    state.modelName = vrm.meta?.name || label;
    state.bridge = new VrmMotionBridge(vrm);
    document.querySelector('#pose-button').textContent = '姿态：自然';

    scene.add(vrm.scene);
    if (SHADOW_ON) {
      // `?shadow=1` reference mode only: the character both casts and receives
      // the key light's shadow (MToon's RE_Direct_MToon takes `receiveShadow`).
      vrm.scene.traverse((obj) => {
        if (obj.isMesh) {
          obj.castShadow = true;
          obj.receiveShadow = true;
        }
      });
    }
    state.sceneRest = {
      position: vrm.scene.position.clone(),
      quaternion: vrm.scene.quaternion.clone(),
    };
    frameModel(vrm);
    state.bridge.apply(state.motion);
    vrm.update(0);
    vrm.scene.updateMatrixWorld(true);
    if (state.bridge.head) {
      const q = new THREE.Quaternion();
      state.bridge.head.getWorldQuaternion(q);
      cameraDebug.baseRest = q;
    }

    const info = state.bridge.getStatus();
    const expCount = vrm.expressionManager?.expressions.length ?? 0;
    modelBadge.textContent = `${state.modelName} · VRM ${vrm.meta?.metaVersion || '1.0'}`;
    setStatus(
      `已载入 ${state.modelName} · 表情 ${expCount} 个 · 头/眼骨骼 ${info.head && info.eyes ? '已接线' : '缺失'}`,
    );
    if (info.missing.length) {
      setStatus(`已载入 ${state.modelName}，但缺少表情：${info.missing.join(', ')}`);
    }
    setButtonsEnabled(true);
    dropOverlay.classList.add('hidden');
    setLoading(false);
    showToast(`${state.modelName} 已载入`);

    window.__SRU_READY__ = true;
    if (new URLSearchParams(location.search).has('audit')) {
      window.setTimeout(() => runAudit({ show: true }).catch(console.error), 600);
    }
    return vrm;
  } catch (error) {
    console.error(error);
    setLoading(false);
    dropOverlay.classList.remove('hidden');
    modelBadge.textContent = '载入失败';
    setStatus(`载入失败：${error.message || error}`);
    showToast('VRM 载入失败，请检查文件或网络');
    window.__SRU_READY__ = false;
    throw error;
  }
}

async function loadVrmFile(file) {
  const url = URL.createObjectURL(file);
  try {
    await loadVrm(url, file.name);
  } finally {
    URL.revokeObjectURL(url);
  }
}

// ------------------------------------------------------------------ clip

function loadClip(payload, name = 'clip.json') {
  const parsed = parseMotionPayload(payload);
  const previousHadBody = Boolean(state.clip?.body);
  state.clip = {
    name,
    fps: parsed.fps,
    frames: parsed.frames,
    body: parsed.body,
    root: parsed.root,
    camera: parsed.camera,
    source: parsed.source,
  };
  state.clipPos = 0;
  state.playing = true;
  clipPanel.classList.remove('hidden');
  clipName.textContent = name;
  clipMeta.textContent = `${parsed.frames.length} 帧 · ${parsed.fps} fps · ${(parsed.frames.length / parsed.fps).toFixed(1)} s`;
  clipScrub.max = String(Math.max(0, parsed.frames.length - 1));
  clipScrub.value = '0';
  // Motion State v1 body uses the same application path as the WebSocket
  // channel: playback writes state.body and frame() calls
  // VrmMotionBridge.apply(motion, body). v0 clips (no body) leave the current
  // body pose untouched, exactly as before v1 support.
  if (parsed.body) {
    state.body = interpolateBody(parsed.body, 0, 0, 0);
  } else if (previousHadBody) {
    state.body = null;
  }
  state.root = parsed.root ? interpolatePose(parsed.root, 0, 0, 0) : null;
  state.cameraV1 = parsed.camera ? interpolatePose(parsed.camera, 0, 0, 0) : null;
  applyMotion(parsed.frames[0]);
  updatePlayButton();
  showToast(`片段已载入：${name}`);
}

function pauseClip() {
  if (!state.clip) return;
  state.playing = false;
  updatePlayButton();
}

function togglePlay() {
  if (!state.clip) {
    showToast('先载入一个参数片段');
    return;
  }
  state.playing = !state.playing;
  if (state.playing && state.clipPos >= state.clip.frames.length - 0.001) state.clipPos = 0;
  updatePlayButton();
}

function seekClip(frame) {
  if (!state.clip) return;
  state.playing = false;
  state.clipPos = Math.max(0, Math.min(frame, state.clip.frames.length - 1));
  const index = Math.round(state.clipPos);
  applyMotion(state.clip.frames[index]);
  if (state.clip.body) state.body = interpolateBody(state.clip.body, index, index, 0);
  if (state.clip.root) state.root = interpolatePose(state.clip.root, index, index, 0);
  if (state.clip.camera) state.cameraV1 = interpolatePose(state.clip.camera, index, index, 0);
  clipScrub.value = String(Math.round(state.clipPos));
  updatePlayButton();
}

async function loadClipFile(file) {
  const text = await file.text();
  try {
    loadClip(text, file.name);
  } catch (error) {
    showToast(`片段解析失败：${error.message}`);
  }
}

function advanceClip(dt) {
  if (!state.clip || !state.playing) return;
  const { frames, fps } = state.clip;
  state.clipPos += dt * fps;
  if (state.clipPos >= frames.length) state.clipPos %= frames.length;
  const i0 = Math.floor(state.clipPos) % frames.length;
  const i1 = (i0 + 1) % frames.length;
  const t = state.clipPos - Math.floor(state.clipPos);
  for (let i = 0; i < DIM_NAMES.length; i += 1) {
    state.motion[i] = frames[i0][i] + (frames[i1][i] - frames[i0][i]) * t;
  }
  // v1 body follows the same interpolation and the same bridge path as the
  // 18 dims; v0 clips have no bodyFrames and leave state.body untouched.
  if (state.clip.body) state.body = interpolateBody(state.clip.body, i0, i1, t);
  if (state.clip.root) state.root = interpolatePose(state.clip.root, i0, i1, t);
  if (state.clip.camera) state.cameraV1 = interpolatePose(state.clip.camera, i0, i1, t);
  syncUi();
  clipScrub.value = String(i0);
}

// -------------------------------------------------------------- pointers

let dragMode = null;
let lastPointer = { x: 0, y: 0 };

stage.addEventListener('contextmenu', (event) => event.preventDefault());

stage.addEventListener('pointerdown', (event) => {
  if (!state.vrm) return;
  if (event.button !== 0 && event.button !== 2) return;
  dragMode = event.button === 2 ? 'camera' : 'head';
  lastPointer = { x: event.clientX, y: event.clientY };
  stage.setPointerCapture(event.pointerId);
  pauseClip();
});

stage.addEventListener('pointermove', (event) => {
  if (!dragMode || !state.vrm) return;
  const rect = stage.getBoundingClientRect();
  const dx = (event.clientX - lastPointer.x) / Math.max(rect.width / 2, 1);
  const dy = (event.clientY - lastPointer.y) / Math.max(rect.height / 2, 1);
  lastPointer = { x: event.clientX, y: event.clientY };
  if (!dx && !dy) return;

  if (dragMode === 'head') {
    setDim(0, state.motion[0] - dx, { silent: true });
    setDim(1, state.motion[1] - dy, { silent: true });
    markActive(0);
  } else {
    setDim(15, state.motion[15] + dx, { silent: true });
    setDim(16, state.motion[16] - dy, { silent: true });
    markActive(15);
  }
  syncUi();
  clearPresetHighlight();
});

function endPointer(event) {
  if (!dragMode) return;
  dragMode = null;
  if (stage.hasPointerCapture?.(event.pointerId)) stage.releasePointerCapture(event.pointerId);
}

stage.addEventListener('pointerup', endPointer);
stage.addEventListener('pointercancel', endPointer);

stage.addEventListener(
  'wheel',
  (event) => {
    if (!state.vrm) return;
    event.preventDefault();
    pauseClip();
    const delta = event.deltaMode === 1 ? event.deltaY * 16 : event.deltaY;
    setDim(17, state.motion[17] + delta * 0.001, { manual: true });
    clearPresetHighlight();
  },
  { passive: false },
);

// ------------------------------------------------------------------ audit

function snapshotTo(rt, buffer) {
  renderer.setRenderTarget(rt);
  renderer.clear();
  renderer.render(scene, camera);
  renderer.readRenderTargetPixels(rt, 0, 0, rt.width, rt.height, buffer);
  return buffer.slice();
}

function diffPixels(base, now, size) {
  let sum = 0;
  let changed = 0;
  for (let p = 0; p < size * size; p += 1) {
    const o = p * 4;
    const dr = Math.abs(base[o] - now[o]);
    const dg = Math.abs(base[o + 1] - now[o + 1]);
    const db = Math.abs(base[o + 2] - now[o + 2]);
    sum += (dr + dg + db) / 3;
    if (Math.max(dr, dg, db) > 8) changed += 1;
  }
  return {
    mean: sum / (size * size),
    changed: (changed / (size * size)) * 100,
  };
}

async function runAudit({ show = true } = {}) {
  if (!state.vrm || !state.bridge) throw new Error('VRM 尚未载入');
  if (state.auditBusy) return state.lastAudit;
  const previousMotion = state.motion.slice();
  const wasPlaying = state.playing;
  state.playing = false;
  state.auditBusy = true;
  auditRun.disabled = true;
  auditRun.textContent = '验证中…';
  if (show) auditDialog.showModal();

  const size = 256;
  const rt = new THREE.WebGLRenderTarget(size, size, {
    format: THREE.RGBAFormat,
    type: THREE.UnsignedByteType,
    depthBuffer: true,
  });
  const buffer = new Uint8Array(size * size * 4);
  const oldAspect = camera.aspect;

  try {
    camera.aspect = 1;
    camera.updateProjectionMatrix();
    const applyNeutral = () => {
      applyMotion(neutralMotion(), { silent: true });
      state.bridge.apply(state.motion);
      updateCamera(state.motion);
      state.vrm.update(0);
    };
    applyNeutral();
    const base = snapshotTo(rt, buffer);

    const results = [];
    for (let i = 0; i < DIM_NAMES.length; i += 1) {
      const name = DIM_NAMES[i];
      const [, hi] = DIM_RANGES[name];
      const value = hi > 0 ? 1 : -1;
      state.motion[i] = clampDim(name, value);
      state.bridge.apply(state.motion);
      updateCamera(state.motion);
      state.vrm.update(0);
      const now = snapshotTo(rt, buffer);
      const delta = diffPixels(base, now, size);
      const pass = delta.mean > 0.02 || delta.changed > 0.05;
      results.push({ index: i, name, value, ...delta, pass });
      state.motion[i] = 0;
    }

    const passed = results.filter((r) => r.pass).length;
    state.lastAudit = { at: new Date().toISOString(), results, passed, total: results.length };
    window.__SRU_AUDIT__ = state.lastAudit;
    renderAudit(state.lastAudit);
    renderer.setRenderTarget(null);
    applyNeutral();
    return state.lastAudit;
  } finally {
    renderer.setRenderTarget(null);
    rt.dispose();
    camera.aspect = oldAspect;
    camera.updateProjectionMatrix();
    state.auditBusy = false;
    auditRun.disabled = false;
    auditRun.textContent = '重新验证';
    applyMotion(previousMotion);
    state.playing = wasPlaying;
    updatePlayButton();
    state.bridge.apply(state.motion, state.body);
    updateCamera(state.motion);
    state.vrm.update(0);
    syncUi();
  }
}

function renderAudit(audit) {
  const rows = audit.results
    .map(
      (r) => `
        <tr>
          <td>${LABELS[r.name][0]}</td>
          <td><code>${r.name}</code></td>
          <td>${r.mean.toFixed(3)}</td>
          <td>${r.changed.toFixed(2)}%</td>
          <td class="${r.pass ? 'ok' : 'fail'}">${r.pass ? 'PASS' : 'WEAK'}</td>
        </tr>`,
    )
    .join('');
  auditBody.innerHTML = `
    <p class="${audit.passed === audit.total ? 'ok' : 'fail'}" style="margin: 4px 0 10px; font-size: 12px;">
      ${audit.passed}/${audit.total} 维有可测响应 · ${audit.at.replace('T', ' ').slice(0, 19)}
    </p>
    <table class="audit-table">
      <thead><tr><th>参数</th><th>key</th><th>mean Δ</th><th>changed</th><th>结果</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
}

// ------------------------------------------------------------------ misc

function download(filename, text) {
  const blob = new Blob([text], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}

function exportMotion() {
  const payload = {
    version: MOTION_VERSION,
    type: 'motion-state-v0',
    fps: state.clip?.fps ?? 24,
    frame: state.clip ? Math.round(state.clipPos) : 0,
    motion: motionToArray(state.motion),
    named: motionToObject(state.motion),
  };
  download(`motion-state-${Date.now()}.json`, JSON.stringify(payload, null, 2));
  showToast('当前 18 维参数已导出');
}

function openJsonDialog() {
  jsonText.value = JSON.stringify(
    {
      version: MOTION_VERSION,
      type: 'motion-state-v0',
      fps: state.clip?.fps ?? 24,
      motion: motionToArray(state.motion),
      named: motionToObject(state.motion),
    },
    null,
    2,
  );
  jsonDialog.showModal();
}

function saveScreenshot() {
  if (!state.vrm) return;
  renderer.render(scene, camera);
  const anchor = document.createElement('a');
  anchor.href = renderer.domElement.toDataURL('image/png');
  anchor.download = `vrm-viewer-${Date.now()}.png`;
  anchor.click();
  showToast('截图已保存');
}

// ------------------------------------------------------------------ events

buildControls();
buildPresets();

document.querySelector('#vrm-input').addEventListener('change', (event) => {
  const file = event.target.files?.[0];
  if (file) loadVrmFile(file).catch(() => {});
  event.target.value = '';
});
document.querySelector('#clip-input').addEventListener('change', (event) => {
  const file = event.target.files?.[0];
  if (file) loadClipFile(file);
  event.target.value = '';
});
document.querySelector('#export-button').addEventListener('click', exportMotion);
document.querySelector('#reset-button').addEventListener('click', () => resetMotion());
document.querySelector('#json-button').addEventListener('click', openJsonDialog);
document.querySelector('#audit-button').addEventListener('click', () => runAudit({ show: true }));
document.querySelector('#pose-button').addEventListener('click', togglePose);
auditRun.addEventListener('click', () => runAudit({ show: false }));
playButton.addEventListener('click', togglePlay);
clipScrub.addEventListener('input', () => seekClip(Number(clipScrub.value)));

for (const button of document.querySelectorAll('[data-close]')) {
  button.addEventListener('click', () => document.querySelector(`#${button.dataset.close}`).close());
}

document.querySelector('#copy-json').addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(jsonText.value);
    showToast('已复制 JSON');
  } catch {
    jsonText.select();
    showToast('请按 Ctrl+C 复制');
  }
});

dropOverlay.addEventListener('click', () => document.querySelector('#vrm-input').click());

window.addEventListener('dragover', (event) => {
  event.preventDefault();
  document.body.style.outline = '2px dashed rgba(94, 234, 212, .35)';
  document.body.style.outlineOffset = '-6px';
});
window.addEventListener('dragleave', (event) => {
  if (event.relatedTarget === null || event.target === document.documentElement) {
    document.body.style.outline = '';
  }
});
window.addEventListener('drop', (event) => {
  event.preventDefault();
  document.body.style.outline = '';
  const file = event.dataTransfer?.files?.[0];
  if (!file) return;
  if (/\.(vrm|glb)$/i.test(file.name)) {
    loadVrmFile(file).catch(() => {});
  } else if (/\.json$/i.test(file.name)) {
    loadClipFile(file);
  } else if (/\.npz$/i.test(file.name)) {
    showToast('npz 请先转换成 JSON：python tools/export_motion_clip.py <clip> --out clip.json');
  } else {
    showToast('请拖入 .vrm 或 .json');
  }
});

window.addEventListener('keydown', (event) => {
  const tag = event.target?.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA') return;
  if (event.code === 'Space') {
    event.preventDefault();
    togglePlay();
  } else if (event.key === 'r' || event.key === 'R') {
    resetMotion();
  } else if (event.key === 's' || event.key === 'S') {
    saveScreenshot();
  } else if (event.key >= '1' && event.key <= String(PRESETS.length)) {
    applyPreset(PRESETS[Number(event.key) - 1]);
  }
});


// ------------------------------------------------ external Motion State (M3.3)
// 只加输入通道：?ws=8765 或 ?ws=ws://host:port 时连接本地 WebSocket 桥，
// 每条消息 {"motion":[18 个数]} 直接写入滑条状态；不改渲染/映射。
let externalSocket = null;
let externalFrame = 0;
let externalLastSeq = null;
let externalGaps = 0;
let externalReordered = 0;
let externalSnapCount = 0;

function externalStatus(text) {
  if (statusEl) statusEl.textContent = text;
}

function connectExternalMotion(url) {
  externalSocket = new WebSocket(url);
  externalSocket.addEventListener('open', () => {
    externalStatus(`外部 Motion State：已连接 ${url}`);
  });
  externalSocket.addEventListener('message', (event) => {
    try {
      const payload = JSON.parse(event.data);
      const values = Array.isArray(payload) ? payload : payload.motion;
      if (!Array.isArray(values) || values.length !== 18) return;
      pauseClip();
      if (payload.root) state.root = { ...payload.root };
      if (payload.camera) state.cameraV1 = { ...payload.camera };
      applyMotion(values, { body: payload.body ?? null });
      if (payload.seq !== undefined) {
        if (externalLastSeq !== null) {
          if (payload.seq > externalLastSeq + 1) externalGaps += payload.seq - externalLastSeq - 1;
          else if (payload.seq <= externalLastSeq) externalReordered += 1;
        }
        externalLastSeq = payload.seq;
      }
      externalFrame += 1;
      const params = new URLSearchParams(location.search);
      const save = params.get('save') || 'http://127.0.0.1:8898';
      if (payload.sent_ms !== undefined) {
        fetch(`${save}/latency`, {
          method: 'POST',
          body: JSON.stringify({
            seq: payload.seq, sent_ms: payload.sent_ms, recv_ms: Date.now(),
            frame: payload.frame, rx: externalFrame,
            gaps: externalGaps, reordered: externalReordered,
          }),
          mode: 'no-cors',
        }).catch(() => {});
      }
      if (params.has('snap') && externalFrame % 20 === 0) {
        window.setTimeout(() => {
          renderer.render(scene, camera);
          externalSnapCount += 1;
          const data = renderer.domElement.toDataURL('image/png');
          const bin = atob(data.split(',')[1]);
          const bytes = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
          fetch(`${save}/save?name=live_${String(externalSnapCount).padStart(2, '0')}`, {
            method: 'POST', body: new Blob([bytes], { type: 'image/png' }), mode: 'no-cors',
          }).catch(() => {});
        }, 30);
      }
      if (externalFrame % 24 === 0) {
        externalStatus(`外部 Motion State：${url} · ${externalFrame} 帧`);
      }
    } catch (error) {
      console.warn('external motion parse failed', error);
    }
  });
  externalSocket.addEventListener('close', () => {
    externalStatus(`外部 Motion State：${url} 断开，2 s 后重连`);
    window.setTimeout(() => connectExternalMotion(url), 2000);
  });
  externalSocket.addEventListener('error', () => externalSocket.close());
}

const wsParam = new URLSearchParams(location.search).get('ws');
if (wsParam) {
  const wsUrl = /^wss?:\/\//.test(wsParam) ? wsParam : `ws://127.0.0.1:${wsParam}`;
  connectExternalMotion(wsUrl);
}

// ---------------------------------------------------------------- main loop

function frame() {
  requestAnimationFrame(frame);
  if (captureActive) return;
  const dt = Math.min(clock.getDelta(), 0.1);
  advanceClip(dt);

  if (state.vrm && state.bridge) {
    applyRoot();
    state.bridge.apply(state.motion, state.body);
    updateCamera(state.motion);
    state.vrm.update(dt);
    renderer.render(scene, camera);
  }

  fpsAccum += dt;
  fpsFrames += 1;
  if (fpsAccum >= 0.5) {
    fpsBadge.textContent = `${Math.round(fpsFrames / fpsAccum)} fps`;
    fpsAccum = 0;
    fpsFrames = 0;
  }
}

frame();

// ------------------------------------------------------- offline capture (M3.3/M3.5)
// Query-driven, deterministic renderer used only for reference comparisons:
//   ?capture=1&clip=/m3/body_twist.motion.json&frames=0,10,...&cam=ex,ey,ez,tx,ty,tz,fov
//   &w=800&h=600&pose=tpose&save=http://127.0.0.1:8898&name=body_twist
// Every requested frame is rendered to a PNG and POSTed to the local saver,
// together with a JSON state (head world rotation, expression weights).
const captureParams = VIEW_PARAMS;
const CAPTURE = captureParams.has('capture');
const SAVE_URL = captureParams.get('save') || 'http://127.0.0.1:8898';

function capturePost(name, blob) {
  return fetch(`${SAVE_URL}/save?name=${encodeURIComponent(name)}`, {
    method: 'POST',
    body: blob,
    mode: 'no-cors',
  }).catch(() => {});
}

function setCaptureLayout(w, h) {
  document.body.classList.add('capture-mode');
  document.body.style.margin = '0';
  document.body.style.background = '#ebebeb';
  stage.style.position = 'fixed';
  stage.style.left = '0';
  stage.style.top = '0';
  stage.style.width = `${w}px`;
  stage.style.height = `${h}px`;
  stage.style.margin = '0';
  stage.style.padding = '0';
  stage.style.border = '0';
  stage.style.background = '#ebebeb';
  for (const el of document.querySelectorAll('header, footer, aside, .panel, #controls, #presets, #clip-panel')) {
    el.style.display = 'none';
  }
  renderer.setPixelRatio(1);
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}

function headState() {
  const head = state.bridge?.head;
  if (!head || !cameraDebug.baseRest) return null;
  state.vrm.scene.updateMatrixWorld(true);
  const qWorld = new THREE.Quaternion();
  head.getWorldQuaternion(qWorld);
  const rel = qWorld.multiply(cameraDebug.baseRest.clone().invert());
  const m = new THREE.Matrix4().makeRotationFromQuaternion(rel);
  const em = state.bridge?.expressionManager;
  const weights = {};
  for (const name of [
    'detail_blink_L', 'detail_blink_R', 'detail_brow_surprised', 'detail_brow_angry',
    'detail_aa', 'detail_happy_mouth', 'detail_sad_mouth', 'detail_oh', 'detail_ou',
    'detail_ih', 'lookLeft', 'lookRight', 'lookUp', 'lookDown',
  ]) {
    weights[name] = em?.getValue(name) ?? 0;
  }
  return {
    head_rot: [m.elements[0], m.elements[1], m.elements[2],
               m.elements[4], m.elements[5], m.elements[6],
               m.elements[8], m.elements[9], m.elements[10]],
    camera_pos: [camera.position.x, camera.position.y, camera.position.z],
    camera_target: (() => {
      const d = new THREE.Vector3();
      camera.getWorldDirection(d);
      return [camera.position.x + d.x, camera.position.y + d.y, camera.position.z + d.z];
    })(),
    camera_fov: camera.fov,
    head_pos: (() => { const p = new THREE.Vector3(); head.getWorldPosition(p); return [p.x, p.y, p.z]; })(),
    body_pos: Object.fromEntries([
      'spine', 'neck', 'leftUpperArm', 'rightUpperArm',
      'leftLowerArm', 'rightLowerArm', 'leftHand', 'rightHand',
    ].map((name) => {
      const node = state.bridge?.vrm?.humanoid?.getNormalizedBoneNode(name);
      if (!node) return [name, null];
      const p = new THREE.Vector3();
      node.getWorldPosition(p);
      return [name, [p.x, p.y, p.z]];
    })),
    eye_pos: ['leftEye', 'rightEye'].map((name) => {
      const node = state.bridge?.vrm?.humanoid?.getNormalizedBoneNode(name);
      if (!node) return null;
      const p = new THREE.Vector3();
      node.getWorldPosition(p);
      const v = p.clone().applyMatrix4(camera.matrixWorldInverse);
      const z = -v.z;
      const w = renderer.domElement.width;
      const h = renderer.domElement.height;
      const fx = camera.projectionMatrix.elements[0];
      const fy = camera.projectionMatrix.elements[5];
      return [w / 2 + fx * v.x / z * w / 2, h / 2 - fy * v.y / z * h / 2, z];
    }),
    weights,
    motion: motionToArray(state.motion),
    body: state.body,
    root: state.root,
    camera: state.cameraV1,
  };
}

function renderCaptureFrame() {
  applyRoot();
  state.bridge.apply(state.motion, state.body);
  updateCamera(state.motion);
  state.vrm.update(0);
  renderer.setRenderTarget(null);
  let color;
  let lit = null;
  if (SHADOW_VIS) {
    const oldOverride = scene.overrideMaterial;
    const oldBackground = scene.background;
    const oldClear = new THREE.Color();
    renderer.getClearColor(oldClear);
    scene.overrideMaterial = shadowVisMaterial;
    scene.background = new THREE.Color(0xffffff);
    renderer.setClearColor(0xffffff, 1);
    key.castShadow = true;
    renderer.render(scene, camera);
    color = renderer.domElement.toDataURL('image/png');
    key.castShadow = false;
    renderer.render(scene, camera);
    lit = renderer.domElement.toDataURL('image/png');
    key.castShadow = true;
    scene.overrideMaterial = oldOverride;
    scene.background = oldBackground;
    renderer.setClearColor(oldClear, 1);
  } else {
    renderer.setClearColor(0xebebeb, 1);
    renderer.render(scene, camera);
    color = renderer.domElement.toDataURL('image/png');
  }
  const oldOverride = scene.overrideMaterial;
  const oldBackground = scene.background;
  const oldClear = new THREE.Color();
  renderer.getClearColor(oldClear);
  scene.overrideMaterial = new THREE.MeshBasicMaterial({ color: 0xffffff });
  scene.background = new THREE.Color(0x000000);
  renderer.setClearColor(0x000000, 1);
  renderer.render(scene, camera);
  const mask = renderer.domElement.toDataURL('image/png');
  scene.overrideMaterial = oldOverride;
  scene.background = oldBackground;
  renderer.setClearColor(oldClear, 1);
  return { color, mask, lit };
}

function dataUrlBlob(url) {
  const [head, body] = url.split(',');
  const mime = head.match(/data:([^;]+)/)?.[1] || 'image/png';
  const bin = atob(body);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
  return new Blob([bytes], { type: mime });
}

async function runCapture() {
  captureActive = true;
  const w = Number(captureParams.get('w') || 800);
  const h = Number(captureParams.get('h') || 600);
  const name = captureParams.get('name') || 'capture';
  const frameText = captureParams.get('frames') || '0';
  const indices = frameText.split(',').map((x) => Math.max(0, Number(x) || 0));
  const cam = (captureParams.get('cam') || '').split(',').map(Number);
  setCaptureLayout(w, h);
  if (captureParams.get('pose') === 'tpose') state.bridge.setPose('tpose');
  if (cam.length >= 7) {
    cameraDebug.fixed = { eye: cam.slice(0, 3), target: cam.slice(3, 6), fov: cam[6] };
    cameraDebug.useMotion = captureParams.get('motion_camera') === '1';
  }
  const clipUrl = captureParams.get('clip');
  if (clipUrl) {
    const response = await fetch(clipUrl);
    if (!response.ok) throw new Error(`clip ${clipUrl}: ${response.status}`);
    loadClip(await response.text(), clipUrl.split('/').pop());
    pauseClip();
  }
  // Warm up spring bones exactly like the golden renderer: 120 fixed 1/60 s
  // steps on the first frame, then 1/60 substeps between clip frames.
  const useSpring = captureParams.get('spring') !== '0';
  const fps = state.clip?.fps ?? 24;
  const first = state.clip?.frames?.[0] ?? state.motion;
  applyMotion(first);
  if (state.clip?.body) state.body = interpolateBody(state.clip.body, 0, 0, 0);
  if (state.clip?.root) state.root = interpolatePose(state.clip.root, 0, 0, 0);
  if (state.clip?.camera) state.cameraV1 = interpolatePose(state.clip.camera, 0, 0, 0);
  for (let i = 0; i < 120; i += 1) {
    if (!useSpring) break;
    state.bridge.apply(state.motion, state.body);
    state.vrm.update(1 / 60);
  }
  let cursor = 0;
  const stepTo = (target) => {
    if (!useSpring) { cursor = target; return; }
    while (cursor < target) {
      const i0 = cursor;
      const i1 = i0 + 1;
      const frames = state.clip.frames;
      for (let s = 0; s < 4; s += 1) {
        const t = (s + 1) / 4;
        const a = frames[i0 % frames.length];
        const b = frames[i1 % frames.length];
        for (let d = 0; d < DIM_NAMES.length; d += 1) state.motion[d] = a[d] + (b[d] - a[d]) * t;
        if (state.clip.body) state.body = interpolateBody(state.clip.body, i0, i1, t);
        if (state.clip.root) state.root = interpolatePose(state.clip.root, i0, i1, t);
        if (state.clip.camera) state.cameraV1 = interpolatePose(state.clip.camera, i0, i1, t);
        state.bridge.apply(state.motion, state.body);
        state.vrm.update(1 / 60);
      }
      cursor += 1;
    }
  };
  for (const index of indices) {
    if (state.clip) {
      stepTo(index);
      seekClip(index);
    }
    const { color, mask, lit } = renderCaptureFrame();
    const stateJson = headState();
    await capturePost(`${name}_${String(index).padStart(4, '0')}.png`, dataUrlBlob(color));
    if (lit) {
      await capturePost(`${name}_${String(index).padStart(4, '0')}_lit.png`, dataUrlBlob(lit));
    }
    await capturePost(`${name}_${String(index).padStart(4, '0')}_mask.png`, dataUrlBlob(mask));
    await capturePost(`${name}_${String(index).padStart(4, '0')}.json`,
      new Blob([JSON.stringify({ index, fps, ...stateJson })], { type: 'application/json' }));
  }
  const done = document.createElement('div');
  done.id = 'capture-done';
  done.textContent = `CAPTURE_DONE ${name} ${indices.length} frames`;
  document.body.appendChild(done);
}


// Load the bundled model if it is present. A missing file (404) is a normal
// first-run state: show the drop zone instead of a scary error.
setLoading(true, '正在查找 DeepSeek-chan.vrm', 'public/DeepSeek-chan.vrm');
fetch(DEFAULT_VRM_URL, { method: 'HEAD' })
  .then((response) => {
    const type = response.headers.get('content-type') || '';
    if (!response.ok || type.includes('text/html')) throw new Error(`${response.status}`);
    setLoading(false);
    return loadVrm(DEFAULT_VRM_URL, 'DeepSeek-chan.vrm');
  })
  .then(() => {
    if (CAPTURE) runCapture().catch((error) => console.error('capture failed', error));
  })
  .catch(() => {
    setLoading(false);
    dropOverlay.classList.remove('hidden');
    modelBadge.textContent = '未载入模型';
    setStatus('把 DeepSeek-chan.vrm 放到 vrm-viewer/public/，或点击「载入 VRM」。');
    window.__SRU_READY__ = false;
  });

// Debug / automation hook. Kept intentionally small and stable.
window.__SRU_VIEWER__ = {
  state,
  get ready() {
    return Boolean(state.vrm);
  },
  get motion() {
    return motionToArray(state.motion);
  },
  get audit() {
    return state.lastAudit;
  },
  setMotion(values, options = {}) {
    setMotionFromArray(values, options);
    if (state.vrm) {
      state.bridge.apply(state.motion);
      state.vrm.update(0);
      updateCamera(state.motion);
    }
  },
  setDim(name, value) {
    const index = DIM_NAMES.indexOf(name);
    if (index >= 0) setDim(index, value, { manual: true });
  },
  setCamera(eye, target, fov) {
    cameraDebug.fixed = { eye, target, fov };
  },
  setRoot(root) {
    state.root = root;
  },
  setCameraV1(cameraV1) {
    state.cameraV1 = cameraV1;
  },
  get headState() {
    return headState();
  },
  reset: resetMotion,
  loadClip,
  runAudit,
  saveScreenshot,
  togglePose,
  get expressionStatus() {
    return state.bridge?.getStatus() ?? null;
  },
};
