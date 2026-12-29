import assert from "node:assert/strict";
import test from "node:test";
import {BANDS, EMBEDDING_SIZE, MEL_WINDOW, resampler, wakeStream} from "../src/hands/voice/wakestream.js";

const FRAMES = 16;
const THRESHOLD = 0.5;
const ramp = (length, start = 0) => Float32Array.from({length}, (_, at) => start + at);

// Each model answers the same shape as its real counterpart, with markers that
// follow the audio from the first sample in a hop to the final score's input.
function models({score = 0.9, liveMel} = {}) {
  const calls = {mel: [], embedding: [], word: []};
  let noise = 0;
  const random = () => (noise++ % 7) / 7;
  const melspectrogram = async samples => {
    calls.mel.push(samples.slice());
    const rows = Math.floor((samples.length - 512) / 160) + 1;
    if (samples.length !== 64000 && liveMel) return liveMel(rows);
    const answer = new Float32Array(rows * BANDS);
    for (let row = 0; row < rows; row++) answer[row * BANDS] = samples[row * 160];
    return answer;
  };
  const embedding = async window => {
    calls.embedding.push(window.slice());
    const answer = new Float32Array(EMBEDDING_SIZE);
    answer[0] = window[(MEL_WINDOW - 1) * BANDS];
    return answer;
  };
  const word = async features => {
    calls.word.push(features.slice());
    return score;
  };
  const start = (overrides = {}) => wakeStream({
    melspectrogram, embedding, word, frames: FRAMES, threshold: THRESHOLD, random, ...overrides,
  });
  return {calls, start};
}

test("a fresh stream primes 41 embedding windows with four seconds of low-level noise", async () => {
  const {calls, start} = models();
  await start();

  assert.equal(calls.mel.length, 1);
  const [noise] = calls.mel;
  assert.equal(noise.length, 64000);
  assert.ok(noise.every(sample => Number.isInteger(sample) && sample >= -1000 && sample < 1000));
  assert.ok(noise.some(sample => sample !== noise[0]));
  assert.equal(calls.embedding.length, 41);
  assert.ok(calls.embedding.every(window => window.length === 76 * 32));
  assert.deepEqual(calls.word, []);
});

test("the detector buffers partial 80 ms chunks and supplies the preceding 30 ms", async () => {
  const {calls, start} = models();
  const stream = await start();

  assert.deepEqual(await stream.feed(ramp(1000)), {scores: [], heard: null});
  assert.equal(calls.mel.length, 1);
  assert.deepEqual(await stream.feed(ramp(1000, 1000)), {scores: [0], heard: null});
  assert.deepEqual(await stream.feed(ramp(560, 2000)), {scores: [0], heard: null});
  assert.deepEqual(calls.mel.slice(1), [ramp(1280), ramp(1760, 800)]);
});

test("embedding sees the last 76 rows with new bands scaled as openWakeWord expects", async () => {
  const {calls, start} = models({liveMel: rows => new Float32Array(rows * 32).fill(10)});
  const stream = await start();
  await stream.feed(ramp(1280));

  const expected = new Float32Array(76 * 32).fill(1);
  expected.fill(3, 71 * 32);
  assert.deepEqual(calls.embedding.at(-1), expected);
});

test("the word model receives the newest vectors and the first five scores are zero", async () => {
  const {calls, start} = models();
  const stream = await start({threshold: 0.95});
  const result = await stream.feed(ramp(18 * 1280));
  assert.deepEqual(result, {scores: [...Array(5).fill(0), ...Array(13).fill(0.9)], heard: null});
  assert.ok(calls.word.every(vectors => vectors.length === 16 * 96));

  const latest = calls.word.at(-1);
  const markers = Array.from({length: 16}, (_, at) => latest[at * 96]);
  // The oldest of 16 vectors after 18 chunks is from chunk index 2. Each
  // window's eighth hop starts 7 * 160 samples into the 480-sample context.
  const expected = Array.from({length: 16}, (_, at) => ((at + 2) * 1280 + 7 * 160 - 480) / 10 + 2);
  assert.deepEqual(markers, expected);
});

test("a score at the threshold discards the rest of the audio and restarts warm-up", async () => {
  const {calls, start} = models({score: THRESHOLD});
  const stream = await start();
  assert.deepEqual(await stream.feed(ramp(8 * 1280 + 700)), {
    scores: [0, 0, 0, 0, 0, THRESHOLD],
    heard: THRESHOLD,
  });
  assert.equal(calls.word.length, 6);
  assert.equal(calls.mel.at(-1).length, 64000);
  assert.equal(calls.embedding.length, 2 * 41 + 6);

  const firstAfterReset = calls.mel.length;
  assert.deepEqual(await stream.feed(ramp(5 * 1280, 10000)), {scores: [0, 0, 0, 0, 0], heard: null});
  assert.deepEqual(calls.mel[firstAfterReset], ramp(1280, 10000));
});

test("a score just below the threshold does not count as hearing the wake word", async () => {
  const {start} = models({score: 0.4999});
  const stream = await start();

  assert.deepEqual(await stream.feed(ramp(6 * 1280)), {scores: [0, 0, 0, 0, 0, 0.4999], heard: null});
});

test("a partial row from the mel model is refused before scoring", async () => {
  const {calls, start} = models({liveMel: () => new Float32Array(33)});
  const stream = await start();

  await assert.rejects(stream.feed(ramp(1280)), /33 numbers, which are not rows of 32/);
  assert.equal(calls.word.length, 0);
});

test("a word model can require up to the number of vectors produced by priming", async () => {
  const {start} = models();
  await assert.rejects(start({frames: 42}), /hears 42 vectors at a time, and a stream starts with 41/);
  const stream = await start({frames: 41});
  assert.deepEqual(await stream.feed(ramp(1280)), {scores: [0], heard: null});
});

const tone = (rate, hertz, level = 0.5) =>
  Float32Array.from({length: rate / 4}, (_, at) => level * Math.sin(2 * Math.PI * hertz * at / rate));

for (const rate of [48000, 44100, 16000]) {
  test(`a 1 kHz tone at ${rate} Hz comes out at 16 kHz at its level and phase`, () => {
    const heard = resampler(rate).push(tone(rate, 1000));
    assert.ok(heard.length > 3980 && heard.length <= 4000);
    const expected = tone(16000, 1000, 0.5 * 32768);
    const tolerance = 0.01 * 0.5 * 32768;
    assert.ok(heard.slice(40).every((sample, at) => Math.abs(sample - expected[at + 40]) < tolerance));
  });
}

test("a tone above half the output rate is filtered before resampling", () => {
  const heard = resampler(48000).push(tone(48000, 10000));
  assert.ok(heard.length > 3980);
  assert.ok(heard.slice(40).every(sample => Math.abs(sample) < 0.05 * 0.5 * 32768));
});

test("splitting the stream across arbitrary block boundaries gives the same samples", () => {
  const input = tone(44100, 700);
  const whole = resampler(44100).push(input);
  const split = resampler(44100);
  const heard = [];
  let start = 0;
  for (const count of [1, 127, 128, 1000, 7, 4096, input.length]) {
    heard.push(...split.push(input.subarray(start, start + count)));
    start += count;
  }
  assert.deepEqual(Float32Array.from(heard), whole);
});

test("resampling rounds to whole samples and clips both ends of the 16-bit range", () => {
  const heard = resampler(48000).push(tone(48000, 300, 1.5));
  assert.ok(heard.every(Number.isInteger));
  assert.equal(Math.max(...heard), 32767);
  assert.equal(Math.min(...heard), -32768);
});

test("resampling refuses a rate that cannot advance the input clock", () => {
  for (const rate of [0, -48000, NaN, Infinity, undefined]) {
    assert.throws(() => resampler(rate), /rate is a number of samples a second above zero/);
  }
});
