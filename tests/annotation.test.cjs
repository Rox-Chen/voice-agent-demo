const assert = require('node:assert/strict');
const test = require('node:test');

const { readWave, labelDocument } = require('../docs/test-reports/tools/annotate-call.js');

function wav(rate = 16000) {
  const bytes = Buffer.alloc(60);
  bytes.write('RIFF');
  bytes.writeUInt32LE(52, 4);
  bytes.write('WAVEJUNK', 8);
  bytes.writeUInt32LE(1, 16);
  bytes.write('fmt ', 22);
  bytes.writeUInt32LE(16, 26);
  bytes.writeUInt16LE(1, 30);
  bytes.writeUInt16LE(1, 32);
  bytes.writeUInt32LE(rate, 34);
  bytes.writeUInt32LE(2 * rate, 38);
  bytes.writeUInt16LE(2, 42);
  bytes.writeUInt16LE(16, 44);
  bytes.write('data', 46);
  bytes.writeUInt32LE(6, 50);
  bytes.writeInt16LE(-1536, 54);
  bytes.writeInt16LE(1792, 56);
  bytes.writeInt16LE(50, 58);
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
}

test('finds the actual PCM after an odd-length metadata chunk', () => {
  const input = readWave(wav());
  assert.equal(input.length, 3);
  assert.deepEqual([input.sample(0), input.sample(1), input.sample(2)], [-1536, 1792, 50]);
  assert.throws(() => readWave(wav(48000)), /16 kHz/u);
  assert.throws(() => readWave(wav().slice(0, 58)), /WAV/u);
});

test('binds sorted manual and pure-background regions to the loaded recording', () => {
  const hash = 'a'.repeat(64);
  const speech = { start_sample: 10, tail_sample: 20, end_sample: 30, group: 'overlap' };
  const background = { start_sample: 30, tail_sample: null, end_sample: 40, group: 'background_playback' };
  assert.deepEqual(labelDocument([background, speech], hash, 40), {
    schema: 'webcall-labels-v1', audio_sha256: hash, regions: [speech, background],
  });
  assert.throws(() => labelDocument([speech, { ...background, start_sample: 25 }], hash, 40), /重叠/u);
  assert.throws(() => labelDocument([{ ...speech, tail_sample: null }], hash, 40), /尾音/u);
  assert.throws(() => labelDocument([{ ...background, tail_sample: 31 }], hash, 40), /尾音/u);
  assert.throws(() => labelDocument([speech], hash, 29), /范围/u);
});

test('round-trips marked voice controls with their start and tail samples', () => {
  const hash = 'a'.repeat(64);
  const barge = { start_sample: 0, tail_sample: 4, end_sample: 10, group: 'barge_in' };
  const hangup = { start_sample: 10, tail_sample: 18, end_sample: 20, group: 'voice_hangup' };
  assert.deepEqual(labelDocument([hangup, barge], hash, 20).regions, [barge, hangup]);
  assert.throws(() => labelDocument([{ ...hangup, tail_sample: null }], hash, 20), /尾音/u);
});
