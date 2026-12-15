const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const callJs = fs.readFileSync(path.join(__dirname, "../src/voice_demo/web/call.js"), "utf8");
const defaults = {
  profile: "fusion", denoise: "off", min_rms: 0.006, voice_interrupt: true,
  min_pause_ms: 256, confirmation_ms: 900, pvad: false, pvad_threshold: 0.3, pvad_hold_ms: 256,
};

function browser(search = "") {
  const elements = new Map();
  const sockets = [];
  const sources = [];
  let audioContext;
  const control = (value = "") => ({
    value, disabled: false, hidden: false, handlers: {},
    querySelector: () => ({}),
    addEventListener(name, callback) { this.handlers[name] = callback; },
  });
  const element = selector => {
    if (!elements.has(selector)) elements.set(selector, control());
    return elements.get(selector);
  };
  const fields = element("#audio-fields");
  const form = element("#audio-settings");
  form.reportValidity = () => true;
  form.elements = Object.fromEntries(Object.entries(defaults).map(([name, value]) => [name, control(value)]));
  form.elements.profile.options = [{value: "fusion"}, {value: "audio-turn"}];
  fields.disabled = true;
  element("#start").disabled = true;
  let load;
  const configuration = new Promise(resolve => { load = resolve; });
  const track = {addEventListener() {}, getSettings: () => ({echoCancellation: true})};
  const context = vm.createContext({
    document: {querySelector: element},
    window: {addEventListener() {}},
    fetch: () => configuration,
    URLSearchParams,
    performance,
    setInterval: () => 1,
    setTimeout: () => 1,
    clearTimeout: () => {},
    FormData: class {
      *[Symbol.iterator]() {
        for (const [name, input] of Object.entries(form.elements)) {
          if (!fields.disabled && !input.disabled) yield [name, input.value];
        }
      }
    },
    location: {protocol: "https:", host: "webcall.test", search},
    navigator: {mediaDevices: {getUserMedia: async () => ({getAudioTracks: () => [track]})}},
    AudioContext: class {
      audioWorklet = {addModule: async () => {}};
      constructor() { audioContext = this; }
      currentTime = 1.5;
      sampleRate = 48000;
      async resume() {}
      createMediaStreamSource() { return {connect() {}}; }
      createBuffer(_, length) {
        return {duration: .001, getChannelData: () => new Float32Array(length)};
      }
      createBufferSource() {
        const source = {connect() {}, disconnect() {}, start() {}};
        sources.push(source);
        return source;
      }
      createGain() { return {connect() {}, disconnect() {}}; }
    },
    AudioWorkletNode: class { port = {close() {}}; connect() {} disconnect() {} },
    WebSocket: class {
      static OPEN = 1;
      readyState = 1;
      constructor(url) { this.url = new URL(url); sockets.push(this); }
      sends = [];
      send(data) { this.sends.push(JSON.parse(data)); }
    },
  });
  vm.runInContext(callJs, context);
  return {
    element, sockets, sources, options: form.elements,
    setAudioTime: time => { audioContext.currentTime = time; },
    click: () => element("#start").handlers.click(),
    change: () => form.handlers.input(),
    async load() {
      load({ok: true, json: async () => ({defaults, semantic: true, rnnoise: true, voice_interrupt: true, pvad: true, skim: true, segments: true})});
      await new Promise(resolve => setImmediate(resolve));
    },
  };
}

test("passes the private SkiM trial through to the call without enrollment", async () => {
  const page = browser("?skim=1");
  await page.load();
  assert.match(page.element("#status").textContent, /SkiM 无声纹试用/);
  await page.click();
  const settings = page.sockets[0].url.searchParams;
  assert.equal(settings.get("skim"), "1");
  assert.equal(settings.get("profile"), "fusion");
  assert.equal(settings.get("pvad"), "0");
  page.sockets[0].onmessage({data: JSON.stringify({type: "ready", skim: true})});
  assert.match(page.element("#status").textContent, /通话中 · SkiM/);
});

test("opens the active segmentation trial with mutually exclusive input settings", async () => {
  const page = browser("?segments=1");
  await page.load();
  assert.match(page.element("#status").textContent, /主动分句试用/);
  await page.click();
  const settings = page.sockets[0].url.searchParams;
  assert.equal(settings.get("segments"), "1");
  assert.equal(settings.get("denoise"), "off");
  assert.equal(settings.get("pvad"), "0");
  assert.equal(settings.has("skim"), false);
});

test("waits for settings before opening the call and sends each selected setting", async () => {
  const page = browser();
  await page.click();
  assert.equal(page.sockets.length, 0);
  await page.load();
  assert.equal(page.element("#start").disabled, false);
  const chosen = {
    profile: "fusion", denoise: "rnnoise", voice_interrupt: "1", min_rms: "0.012",
    min_pause_ms: "320", confirmation_ms: "960", pvad: "1", pvad_threshold: "0.45", pvad_hold_ms: "192",
  };
  for (const [name, value] of Object.entries(chosen)) page.options[name].value = value;
  page.change();
  await page.click();
  assert.equal(page.sockets[0].url.protocol, "wss:");
  assert.deepEqual(Object.fromEntries(page.sockets[0].url.searchParams), {...chosen, stream_audio: "1"});
  page.sockets[0].onmessage({data: JSON.stringify({type: "ready", voice_interrupt: true, pvad_enrollment: true})});
  assert.match(page.element("#status").textContent, /正在注册/);
  assert.match(page.element("#call-options").textContent, /语音打断已启用/);
  page.element("#skip-pvad").handlers.click();
  assert.deepEqual(page.sockets[0].sends.at(-1), {type: "pvad_skip", reason: "manual"});
  page.sockets[0].onmessage({data: JSON.stringify({type: "pvad_enrollment", state: "ready"})});
  assert.match(page.element("#status").textContent, /pVAD 已开启/);
});

test("sends off for voice interruption and skips options that do not apply", async () => {
  const page = browser();
  await page.load();
  page.options.profile.value = "audio-turn";
  page.options.voice_interrupt.value = "0";
  page.change();
  await page.click();
  const settings = page.sockets[0].url.searchParams;
  assert.equal(settings.get("voice_interrupt"), "0");
  assert.equal(settings.get("pvad"), "0");
  for (const name of ["min_pause_ms", "confirmation_ms", "pvad_threshold", "pvad_hold_ms"]) {
    assert.equal(settings.has(name), false, name);
  }
});

test("acknowledges one browser PCM receipt for each reply before any render event", async () => {
  const page = browser();
  await page.load();
  await page.click();
  const socket = page.sockets[0];
  const send = data => socket.onmessage({data: JSON.stringify(data)});
  const pcm = new ArrayBuffer(8);
  send({type: "ready", recording: true, reply_cancel: true});
  send({type: "thinking", reply_id: 1});
  send({type: "speech", reply_id: 1, rate: 24000});
  socket.onmessage({data: pcm});
  send({type: "thinking", reply_id: 2});
  send({type: "speech_start", reply_id: 2, rate: 24000});
  socket.onmessage({data: new ArrayBuffer(0)});
  socket.onmessage({data: pcm});
  socket.onmessage({data: pcm});
  assert.deepEqual(socket.sends.filter(({type}) => type === "browser_first_pcm"),
    [1, 2].map(reply_id => ({type: "browser_first_pcm", reply_id, context_frame: 72000, context_rate: 48000})));
  assert.ok(!socket.sends.some(({type}) => type === "first_render"));
});

test("timestamps playback completion at the scheduled audio end", async () => {
  const page = browser();
  await page.load();
  await page.click();
  const socket = page.sockets[0];
  const send = data => socket.onmessage({data: JSON.stringify(data)});
  send({type: "ready", recording: true, reply_cancel: true});
  send({type: "thinking", reply_id: 1});
  send({type: "speech", reply_id: 1, rate: 24000});
  socket.onmessage({data: new ArrayBuffer(8)});
  page.setAudioTime(1.8);
  page.sources[0].onended();
  send({type: "thinking", reply_id: 2});
  send({type: "speech_start", reply_id: 2, rate: 24000});
  socket.onmessage({data: new ArrayBuffer(8)});
  page.setAudioTime(2.9);
  page.sources[1].onended();
  send({type: "speech_end", reply_id: 2});
  assert.deepEqual(socket.sends.filter(event => event.type === "played"), [
    {type: "played", reply_id: 1, context_frame: 72048, context_rate: 48000},
    {type: "played", reply_id: 2, context_frame: 87168, context_rate: 48000},
  ]);
});

test("shows transcription review before sending in the segmentation trial", async () => {
  const page = browser("?segments=1");
  await page.load();
  await page.click();
  const socket = page.sockets[0];
  const send = data => socket.onmessage({data: JSON.stringify(data)});
  send({type: "ready", segments: true, manual_turn: true, reply_cancel: true});
  const button = page.element("#manual-turn");
  assert.equal(button.hidden, false);
  button.handlers.click();
  assert.equal(socket.sends.at(-1).type, "manual_turn_start");
  assert.equal(button.disabled, true);
  send({type: "manual_turn", state: "recording"});
  assert.equal(button.textContent, "检查转写");
  button.handlers.click();
  assert.equal(socket.sends.at(-1).type, "manual_turn_submit");
  send({type: "manual_turn", state: "finalizing"});
  assert.equal(button.disabled, true);
  send({type: "manual_turn", state: "review", text: "查天气", review_id: 3});
  assert.equal(page.element("#heard").textContent, "查天气");
  assert.equal(page.element("#manual-discard").hidden, false);
  assert.equal(button.textContent, "确认发送");
  button.handlers.click();
  assert.deepEqual(socket.sends.at(-1), {type: "manual_turn_confirm", review_id: 3});
  send({type: "manual_turn", state: "empty"});
  assert.equal(button.textContent, "开始手动说话");
  assert.equal(button.disabled, false);
  send({type: "thinking", reply_id: 1});
  assert.equal(button.disabled, true);
});
