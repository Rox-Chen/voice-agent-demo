const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const vm = require("node:vm");
const {test} = require("node:test");

for (const rate of [44100, 48000]) {
  test(`preserves sample count and continuity at ${rate} Hz`, () => {
    let Processor;
    const frames = [];
    const sandbox = {
      audioWorklet: {},
      currentFrame: 384,
      sampleRate: rate,
      AudioWorkletProcessor: class { port = {postMessage: data => frames.push(data)}; },
      registerProcessor: (_, processor) => { Processor = processor; }
    };
    vm.runInNewContext(readFileSync("src/voice_demo/web/capture.js", "utf8"), sandbox);
    const capture = new Processor({processorOptions: {captureClock: true}});
    const samples = new Float32Array(rate).fill(.2);
    for (let i = 0; i < samples.length; i += 128) {
      sandbox.currentFrame = 384 + i;
      capture.process([[samples.subarray(i, i + 128)]]);
    }
    assert.equal(frames.length, 31);
    assert.equal(capture.index, 128);
    assert.ok(frames.every(frame => new Int16Array(frame.pcm).every(x => x === 6553)));
    frames.forEach((frame, index) => {
      assert.ok(Math.abs(frame.contextFrame - (384 + (index + 1) * 512 * rate / 16000)) < 1e-6);
    });
  });
}

test("capture sends a plain PCM buffer to a page without clock support", () => {
  let Processor;
  const frames = [];
  vm.runInNewContext(readFileSync("src/voice_demo/web/capture.js", "utf8"), {
    currentFrame: 0,
    sampleRate: 48000,
    AudioWorkletProcessor: class { port = {postMessage: data => frames.push(data)}; },
    registerProcessor: (_, processor) => { Processor = processor; }
  });
  const capture = new Processor();
  capture.process([[new Float32Array(1536)]]);
  assert.equal(frames.length, 1);
  assert.equal(Object.prototype.toString.call(frames[0]), "[object ArrayBuffer]");
  assert.equal(frames[0].byteLength, 1024);
});

test("playback observer reports the first non-silent render frame once", () => {
  let Processor;
  const messages = [];
  const sandbox = {
    currentFrame: 1024,
    AudioWorkletProcessor: class { port = {postMessage: data => messages.push(data)}; },
    registerProcessor: (_, processor) => { Processor = processor; }
  };
  vm.runInNewContext(readFileSync("src/voice_demo/web/playback.js", "utf8"), sandbox);
  const playback = new Processor();
  const samples = new Float32Array(128);
  assert.equal(playback.process([[samples]]), true);
  assert.deepEqual(messages, []);
  sandbox.currentFrame += 128;
  samples[0] = 1e-7;
  samples[17] = -.25;
  assert.equal(playback.process([[samples]]), false);
  playback.process([[samples]]);
  assert.deepEqual(messages, [1169]);
});
