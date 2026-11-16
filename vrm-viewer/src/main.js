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
renderer.setClearColor(0x000000, 0);
stage.prepend(renderer.domElement);
renderer.domElement.tabIndex = 0;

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

function updateCamera(motion = state.motion) {
  const az = -motion[15] * 20 * DEG;
  const el = motion[16] * 15 * DEG;
  const radius = state.baseDistance * (1 + 0.15 * motion[17]);
  const t = state.headTarget;
  camera.position.set(
    t.x + radius * Math.cos(el) * Math.sin(az),
    t.y + radius * Math.sin(el),
    t.z + radius * Math.cos(el) * Math.cos(az),
  );
  camera.lookAt(t);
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
    frameModel(vrm);
    state.bridge.apply(state.motion);
    vrm.update(0);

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
    showToast('npz 请先转换成 JSON：python scripts/export_motion_clip.py <clip> --out clip.json');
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
      applyMotion(values, { body: payload.body ?? null });
      externalFrame += 1;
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
  const dt = Math.min(clock.getDelta(), 0.1);
  advanceClip(dt);

  if (state.vrm && state.bridge) {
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
  reset: resetMotion,
  loadClip,
  runAudit,
  saveScreenshot,
  togglePose,
  get expressionStatus() {
    return state.bridge?.getStatus() ?? null;
  },
};
