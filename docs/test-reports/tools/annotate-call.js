'use strict';

const RATE = 16000;
const SCHEMA = 'webcall-labels-v1';
const GROUPS = {
  near: '干净近讲', soft: '轻声', background_after_tail: '主讲结束后播报持续', overlap: '主讲和播报重叠',
  background_open: '纯播报 · 开场', background_locked: '纯播报 · 已锁定',
  background_playback: '纯播报 · 助手播报中',
  barge_in: '主动打断助手播报', voice_hangup: '语音挂断指令',
};

function readWave(buffer) {
  const view = new DataView(buffer);
  const id = offset => String.fromCharCode(...new Uint8Array(buffer, offset, 4));
  if (view.byteLength < 12 || id(0) !== 'RIFF' || id(8) !== 'WAVE') {
    throw new Error('需要 WebCall 的 WAV 录音。');
  }
  const limit = view.getUint32(4, true) + 8;
  if (limit > view.byteLength) throw new Error('WAV 数据不完整。');
  let format;
  let payload;
  for (let offset = 12; offset + 8 <= limit;) {
    const size = view.getUint32(offset + 4, true);
    const start = offset + 8;
    if (start + size > limit) throw new Error('WAV 数据不完整。');
    if (id(offset) === 'fmt ' && size >= 16) {
      format = [view.getUint16(start, true), view.getUint16(start + 2, true),
        view.getUint32(start + 4, true), view.getUint16(start + 12, true), view.getUint16(start + 14, true)];
    } else if (id(offset) === 'data') {
      payload = { start, size };
    }
    offset = start + size + (size % 2);
  }
  if (String(format) !== '1,1,16000,2,16' || !payload || !payload.size || payload.size % 2) {
    throw new Error('需要 16 kHz 单声道 PCM16 WAV 录音。');
  }
  return { length: payload.size / 2, sample: index => view.getInt16(payload.start + 2 * index, true) };
}

function background(group) {
  return ['background_open', 'background_locked', 'background_playback'].includes(group);
}

function labelDocument(regions, audioSha256, length) {
  if (!Array.isArray(regions) || !/^[0-9a-f]{64}$/u.test(audioSha256)) {
    throw new Error('无法绑定标注与原始录音。');
  }
  const ordered = [...regions].sort((a, b) => a.start_sample - b.start_sample);
  let previous = 0;
  for (const row of ordered) {
    const { start_sample: start, end_sample: end, tail_sample: tail, group } = row;
    if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || start >= end || end > length) {
      throw new Error('标注超出录音范围或起止顺序有误。');
    }
    if (start < previous) throw new Error('标注区间不能重叠。');
    if (!Object.hasOwn(GROUPS, group)) throw new Error('请选择场景。');
    if (background(group) ? tail !== null : !Number.isInteger(tail) || tail < start || tail >= end) {
      throw new Error('主讲尾音须落在对应区间内，纯播报须留空。');
    }
    previous = end;
  }
  return { schema: SCHEMA, audio_sha256: audioSha256, regions: ordered };
}

function initialize() {
  const byId = id => document.getElementById(id);
  const audio = byId('audio');
  const canvas = byId('wave');
  const ctx = canvas.getContext('2d');
  const group = byId('group');
  const status = byId('status');
  const zoom = byId('zoom');
  const annotation = byId('annotation');
  const table = byId('regions');
  const labels = byId('labels');
  const download = byId('export');
  const fields = ['start', 'tail', 'end'];
  let recording;
  let url;
  let opened = 0;
  let regions = [];
  let windowStart = 0;

  const sec = sample => (sample / RATE).toFixed(3);
  const message = text => { status.textContent = text; };
  const currentSample = () => Math.round(audio.currentTime * RATE);
  const viewEnd = () => Math.min(recording.wave.length, windowStart + Number(zoom.value) * RATE);

  for (const [key, label] of Object.entries(GROUPS)) group.add(new Option(label, key));
  annotation.disabled = true;
  labels.disabled = true;
  download.disabled = true;

  function refresh() {
    table.replaceChildren();
    for (const [index, row] of regions.entries()) {
      const item = table.insertRow();
      for (const value of [GROUPS[row.group], sec(row.start_sample),
        row.tail_sample === null ? '—' : sec(row.tail_sample), sec(row.end_sample)]) {
        item.insertCell().textContent = value;
      }
      const controls = item.insertCell();
      const seek = document.createElement('button');
      seek.textContent = '定位';
      seek.onclick = () => { audio.currentTime = row.start_sample / RATE; follow(); };
      const remove = document.createElement('button');
      remove.textContent = '移除';
      remove.onclick = () => { regions.splice(index, 1); refresh(); };
      controls.append(seek, remove);
    }
    download.disabled = !regions.length;
    draw();
  }

  function draw() {
    const bounds = canvas.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.max(1, Math.round(bounds.width * dpr));
    canvas.height = Math.max(1, Math.round(bounds.height * dpr));
    if (!recording) return;
    const { width, height } = canvas;
    const end = viewEnd();
    const span = end - windowStart;
    const wave = recording.wave;
    const xOf = sample => (sample - windowStart) * width / span;
    const colors = getComputedStyle(canvas);
    ctx.fillStyle = colors.getPropertyValue('--selection');
    for (const row of regions) {
      const left = Math.max(windowStart, row.start_sample);
      const right = Math.min(end, row.end_sample);
      if (left < right) ctx.fillRect(xOf(left), 0, xOf(right) - xOf(left), height);
    }
    ctx.strokeStyle = colors.color;
    ctx.beginPath();
    for (let pixel = 0; pixel < width; pixel++) {
      const left = Math.min(end - 1, windowStart + Math.floor(pixel * span / width));
      const right = Math.min(end, Math.max(left + 1, windowStart + Math.floor((pixel + 1) * span / width)));
      let min = 0, max = 0;
      for (let n = left; n < right; n++) {
        const value = wave.sample(n);
        min = Math.min(min, value);
        max = Math.max(max, value);
      }
      ctx.moveTo(pixel, height * (0.5 - max / 65536));
      ctx.lineTo(pixel, height * (0.5 - min / 65536) + 1);
    }
    ctx.stroke();
    ctx.fillStyle = colors.getPropertyValue('--cursor');
    for (const x of [currentSample(), ...regions.map(row => row.tail_sample)]) {
      if (x !== null && x >= windowStart && x < end) ctx.fillRect(xOf(x), 0, 2 * dpr, height);
    }
    byId('range').textContent = `${sec(windowStart)} – ${sec(end)} 秒`;
    byId('position').textContent = `${sec(currentSample())} 秒`;
  }

  function follow() {
    if (!recording) return;
    const sample = Math.min(currentSample(), recording.wave.length - 1);
    if (sample < windowStart || sample >= viewEnd()) {
      const size = Number(zoom.value) * RATE;
      windowStart = Math.max(0, Math.min(sample - Math.floor(size / 4), recording.wave.length - size));
    }
    draw();
  }

  byId('file').onchange = async event => {
    const file = event.target.files[0];
    if (!file) return;
    const ticket = ++opened;
    try {
      const bytes = await file.arrayBuffer();
      const wave = readWave(bytes);
      const digest = await crypto.subtle.digest('SHA-256', bytes);
      const hash = Array.from(new Uint8Array(digest), value => value.toString(16).padStart(2, '0')).join('');
      if (ticket !== opened) return;
      if (url) URL.revokeObjectURL(url);
      url = URL.createObjectURL(file);
      audio.src = url;
      recording = { wave, hash, name: file.name };
      regions = [];
      windowStart = 0;
      for (const name of fields) byId(name).value = '';
      annotation.disabled = false;
      labels.disabled = false;
      labels.value = '';
      refresh();
      message(`已载入 ${file.name}，时长 ${sec(wave.length)} 秒。`);
    } catch (error) {
      if (ticket === opened) message(error.message);
    }
  };

  const updateGroup = () => {
    const disabled = background(group.value);
    byId('tail').disabled = disabled;
    byId('mark-tail').disabled = disabled;
    if (disabled) byId('tail').value = '';
  };
  group.onchange = updateGroup;
  byId('form').onsubmit = event => {
    event.preventDefault();
    const read = key => byId(key).value === '' ? NaN : Math.round(Number(byId(key).value) * RATE);
    try {
      const row = { start_sample: read('start'), tail_sample: background(group.value) ? null : read('tail'),
        end_sample: read('end'), group: group.value };
      regions = labelDocument([...regions, row], recording.hash, recording.wave.length).regions;
      for (const name of fields) byId(name).value = '';
      refresh();
      message(`已标注 ${regions.length} 个区间。`);
    } catch (error) { message(error.message); }
  };
  for (const name of fields) byId(`mark-${name}`).onclick = () => { byId(name).value = currentSample() / RATE; };

  labels.onchange = async event => {
    const file = event.target.files[0];
    if (!file) return;
    const source = recording;
    try {
      const saved = JSON.parse(await file.text());
      if (recording !== source) return;
      if (saved?.schema !== SCHEMA || saved.audio_sha256 !== source.hash) {
        throw new Error('该标注属于另一份录音或格式不匹配。');
      }
      regions = labelDocument(saved.regions, source.hash, source.wave.length).regions;
      refresh();
      message(`已导入 ${regions.length} 个区间。`);
    } catch (error) { message(error.message); }
    event.target.value = '';
  };
  download.onclick = () => {
    const documentData = labelDocument(regions, recording.hash, recording.wave.length);
    const file = new Blob([JSON.stringify(documentData, null, 2) + '\n'], { type: 'application/json' });
    const exportUrl = URL.createObjectURL(file);
    const link = document.createElement('a');
    link.href = exportUrl;
    link.download = `labels-${recording.hash.slice(0, 12)}.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(exportUrl), 0);
  };
  canvas.onclick = event => {
    if (!recording) return;
    const { left, width } = canvas.getBoundingClientRect();
    const fraction = Math.min(1, Math.max(0, (event.clientX - left) / width));
    audio.currentTime = (windowStart + fraction * (viewEnd() - windowStart)) / RATE;
    follow();
  };
  audio.ontimeupdate = follow;
  zoom.onchange = () => { windowStart = currentSample(); follow(); };
  new ResizeObserver(draw).observe(canvas);
  updateGroup();
}

if (typeof module !== 'undefined') module.exports = { readWave, labelDocument };
if (typeof document !== 'undefined') initialize();
