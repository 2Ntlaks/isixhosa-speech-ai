import test from "node:test";
import assert from "node:assert/strict";

import { gzipRatio, decodeWithLoopGuard } from "../release/web/guard.js";
import { extractSpeechChunks, runSileroVad } from "../release/web/vad.js";

const SR = 16000;
const WIN = 512;

function indexedAudio(seconds) {
  const len = Math.round(seconds * SR);
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) out[i] = i;
  return out;
}

test("gzipRatio handles empty text, normal speech, repetition loops, and missing CompressionStream", async () => {
  assert.equal(await gzipRatio(""), 0);

  const normal = "Molweni nonke, namhlanje sithetha isiXhosa eMonti.";
  const normalRatio = await gzipRatio(normal);
  assert.ok(normalRatio > 0.5 && normalRatio <= 2.4, `unexpected normal ratio: ${normalRatio}`);

  const loop = "kwa ".repeat(80);
  const loopRatio = await gzipRatio(loop);
  assert.ok(loopRatio > 2.4, `expected loop ratio > 2.4, got ${loopRatio}`);

  const orig = globalThis.CompressionStream;
  try {
    globalThis.CompressionStream = undefined;
    assert.equal(await gzipRatio(loop), 0);
  } finally {
    globalThis.CompressionStream = orig;
  }
});

test("decodeWithLoopGuard returns immediately on normal text without retrying", async () => {
  const calls = [];
  const out = await decodeWithLoopGuard(async t => {
    calls.push(t);
    return { text: "Molweni mhlobo wam." };
  });
  assert.deepEqual(calls, [0.0]);
  assert.equal(out.text, "Molweni mhlobo wam.");
});

test("decodeWithLoopGuard stops at first non-looping fallback temperature", async () => {
  const calls = [];
  const out = await decodeWithLoopGuard(async t => {
    calls.push(t);
    if (t === 0.0) return { text: "kwa ".repeat(80) };
    if (t === 0.2) return { text: "thetha ".repeat(80) };
    return { text: "Ndiyabulela kakhulu ngokusinceda namhlanje." };
  });
  assert.deepEqual(calls, [0.0, 0.2, 0.4]);
  assert.equal(out.text, "Ndiyabulela kakhulu ngokusinceda namhlanje.");
});

test("decodeWithLoopGuard picks lowest-ratio candidate when every retry loops", async () => {
  const calls = [];
  const lowest = "qwert yuiop asdfg hjklz xcvbn ".repeat(4);
  assert.ok((await gzipRatio(lowest)) > 2.4, "fixture lowest candidate must exceed 2.4");

  const out = await decodeWithLoopGuard(async t => {
    calls.push(t);
    if (t === 0.0) return "a".repeat(400);
    if (t === 0.2) return "ab".repeat(200);
    if (t === 0.4) return lowest;
    return "abcd ".repeat(80);
  });
  assert.deepEqual(calls, [0.0, 0.2, 0.4, 0.6]);
  assert.equal(out, lowest);
});

test("extractSpeechChunks returns [] on empty, all-zero, or sub-threshold audio", () => {
  assert.deepEqual(extractSpeechChunks(new Float32Array(0), []), []);
  const silence = indexedAudio(5);
  const zeros = new Float32Array(Math.ceil(silence.length / WIN));
  assert.deepEqual(extractSpeechChunks(silence, zeros), []);

  const subThresh = new Float32Array(zeros.length).fill(0.45);
  assert.deepEqual(extractSpeechChunks(silence, subThresh), []);
});

test("extractSpeechChunks rejects short blips (< 250 ms)", () => {
  const audio = indexedAudio(5);
  const probs = new Float32Array(Math.ceil(audio.length / WIN));
  for (let i = 20; i < 26; i++) probs[i] = 0.95; // 6 frames = 192 ms < 250 ms
  assert.deepEqual(extractSpeechChunks(audio, probs), []);

  const shortAudio = indexedAudio(1);
  const shortProbs = new Float32Array(Math.ceil(shortAudio.length / WIN));
  for (let i = 15; i < 21; i++) shortProbs[i] = 0.95; // 192 ms
  assert.deepEqual(extractSpeechChunks(shortAudio, shortProbs), []);
});

test("extractSpeechChunks pads speech clamped to [0, audio.length] and bridges hysteresis dips", () => {
  const audio = indexedAudio(5);
  const probs = new Float32Array(Math.ceil(audio.length / WIN));
  for (let i = 30; i < 45; i++) probs[i] = 0.9;
  for (let i = 45; i < 55; i++) probs[i] = 0.4; // between negThreshold (0.35) and threshold (0.5)
  for (let i = 55; i < 65; i++) probs[i] = 0.9;

  const chunks = extractSpeechChunks(audio, probs);
  assert.equal(chunks.length, 1);
  assert.ok(chunks[0] instanceof Float32Array);
  assert.equal(chunks[0][0], 30 * WIN - 6400);
  assert.equal(chunks[0][chunks[0].length - 1] + 1, 65 * WIN + 6400);

  const oneSec = indexedAudio(1);
  const pEdge = new Float32Array(Math.ceil(oneSec.length / WIN)).fill(0.9);
  const edgeChunks = extractSpeechChunks(oneSec, pEdge);
  assert.equal(edgeChunks.length, 1);
  assert.equal(edgeChunks[0][0], 0);
  assert.equal(edgeChunks[0].length, oneSec.length);
});

test("extractSpeechChunks bridges short pauses and drops long silences while packing <= 30 s", () => {
  // Short ~1.0 s padded pause -> bridged continuously.
  const audio = indexedAudio(10);
  const probs = new Float32Array(Math.ceil(audio.length / WIN));
  for (let i = 20; i < 60; i++) probs[i] = 0.9;
  for (let i = 110; i < 150; i++) probs[i] = 0.9;

  const chunks = extractSpeechChunks(audio, probs);
  assert.equal(chunks.length, 1);
  assert.equal(chunks[0][0], 20 * WIN - 6400);
  assert.equal(chunks[0][chunks[0].length - 1] + 1, 150 * WIN + 6400);

  // Long 10 s silence between two 3 s utterances -> drops silence and concatenates the two spans (<= 30 s).
  const gapped = indexedAudio(20);
  const gProbs = new Float32Array(Math.ceil(gapped.length / WIN));
  for (let i = 31; i < 125; i++) gProbs[i] = 0.9;   // ~3.0 s
  for (let i = 450; i < 544; i++) gProbs[i] = 0.9;  // ~3.0 s after ~10 s silence
  const packed = extractSpeechChunks(gapped, gProbs);
  assert.equal(packed.length, 1);
  assert.equal(packed[0].length, (125 - 31) * WIN + 12800 + (544 - 450) * WIN + 12800);
});

test("extractSpeechChunks splits > 30 s audio into pause-bounded <= 30 s chunks", () => {
  const audio = indexedAudio(38);
  const probs = new Float32Array(Math.ceil(audio.length / WIN));
  for (let i = 31; i < 531; i++) probs[i] = 0.9;   // 16 s burst
  for (let i = 625; i < 1125; i++) probs[i] = 0.9; // 16 s burst after ~3 s silence

  const chunks = extractSpeechChunks(audio, probs);
  assert.equal(chunks.length, 2);
  assert.ok(chunks[0].length <= 30 * SR);
  assert.ok(chunks[1].length <= 30 * SR);
  assert.equal(chunks[0][0], 31 * WIN - 6400);
  assert.equal(chunks[0][chunks[0].length - 1] + 1, 531 * WIN + 6400);
  assert.equal(chunks[1][0], 625 * WIN - 6400);
  assert.equal(chunks[1][chunks[1].length - 1] + 1, 1125 * WIN + 6400);
});

test("extractSpeechChunks splits continuous > 30 s speech at lowest-probability dip or hard limit", () => {
  const audio = indexedAudio(35);
  const dipProbs = new Float32Array(Math.ceil(audio.length / WIN)).fill(0.9);
  for (let i = 560; i <= 565; i++) dipProbs[i] = 0.1;

  const dipChunks = extractSpeechChunks(audio, dipProbs);
  assert.equal(dipChunks.length, 2);
  assert.ok(dipChunks[0].length <= 30 * SR);
  assert.ok(dipChunks[1].length <= 30 * SR);
  const midDip = Math.floor((560 + 565) / 2) * WIN;
  assert.equal(dipChunks[0][dipChunks[0].length - 1] + 1, midDip + 6400);
  assert.equal(dipChunks[1][0], midDip - 6400);

  const flatProbs = new Float32Array(Math.ceil(audio.length / WIN)).fill(0.9);
  const flatChunks = extractSpeechChunks(audio, flatProbs);
  assert.equal(flatChunks.length, 2);
  assert.ok(flatChunks[0].length <= 30 * SR);
  assert.ok(flatChunks[1].length <= 30 * SR);
});

test("runSileroVad feeds 64-sample rolling context, zero-pads tail, and threads state", async () => {
  class FakeTensor {
    constructor(type, data, dims) {
      this.type = type;
      this.data = data;
      this.dims = dims;
    }
  }

  const audio = new Float32Array(512 + 100);
  for (let i = 0; i < audio.length; i++) audio[i] = i + 1;

  const seen = [];
  const fakeModel = async ({ input, state, sr }) => {
    seen.push({
      inputDims: input.dims,
      inputData: Array.from(input.data),
      stateDims: state.dims,
      stateVal0: state.data[0],
      srType: sr.type,
      srDims: sr.dims,
      srVal: sr.data[0],
    });
    const nextStateData = new Float32Array(2 * 1 * 128).fill(seen.length);
    return {
      output: { data: new Float32Array([0.0]) },
      stateN: new FakeTensor("float32", nextStateData, [2, 1, 128]),
    };
  };

  const out = await runSileroVad(fakeModel, FakeTensor, audio);
  assert.deepEqual(out, []);
  assert.equal(seen.length, 2);

  assert.deepEqual(seen[0].inputDims, [1, 576]);
  assert.deepEqual(seen[0].stateDims, [2, 1, 128]);
  assert.equal(seen[0].stateVal0, 0);
  assert.equal(seen[0].srType, "int64");
  assert.deepEqual(seen[0].srDims, []);
  assert.equal(seen[0].srVal, 16000n);
  assert.ok(seen[0].inputData.slice(0, 64).every(v => v === 0));
  assert.equal(seen[0].inputData[64], 1);
  assert.equal(seen[0].inputData[575], 512);

  assert.equal(seen[1].stateVal0, 1);
  assert.equal(seen[1].inputData[0], 449);
  assert.equal(seen[1].inputData[63], 512);
  assert.equal(seen[1].inputData[64], 513);
  assert.equal(seen[1].inputData[163], 612);
  assert.ok(seen[1].inputData.slice(164).every(v => v === 0));
});

test("runSileroVad applies capped gain (<= 20x) only to VAD input on quiet audio, leaving returned chunks unscaled", async () => {
  class FakeTensor {
    constructor(type, data, dims) {
      this.type = type;
      this.data = data;
      this.dims = dims;
    }
  }

  async function capture(samples, probVal = 0.0) {
    const inputs = [];
    const fakeModel = async ({ input }) => {
      inputs.push(Array.from(input.data.slice(64)));
      return {
        output: { data: new Float32Array([probVal]) },
        stateN: new FakeTensor("float32", new Float32Array(2 * 1 * 128), [2, 1, 128]),
      };
    };
    const chunks = await runSileroVad(fakeModel, FakeTensor, samples);
    return { inputs, chunks };
  }

  // Quiet audio (peak = 0.01) gets 20x gain inside VAD input, but returned chunk stays at 0.01.
  const quiet = new Float32Array(512 * 12).fill(0.01);
  const quietRes = await capture(quiet, 0.9);
  assert.ok(Math.abs(quietRes.inputs[0][0] - 0.2) < 1e-6);
  assert.equal(quietRes.chunks.length, 1);
  assert.ok(Math.abs(quietRes.chunks[0][0] - 0.01) < 1e-6);

  // Near-zero audio (peak = 0) and loud audio (peak >= 0.5) are not scaled.
  const zeroRes = await capture(new Float32Array(512));
  assert.equal(zeroRes.inputs[0][0], 0);
  const loudRes = await capture(new Float32Array(512).fill(0.6));
  assert.ok(Math.abs(loudRes.inputs[0][0] - 0.6) < 1e-6);
});
