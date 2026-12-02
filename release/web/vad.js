// Client-side Silero VAD v5 + pause-aware <= 30 s chunker (mirrors src/live.py speech_pieces()).

/**
 * Segment 16 kHz mono audio using per-frame speech probabilities:
 * 1) Hysteresis state machine (threshold / negThreshold, minSpeechMs, minSilenceMs).
 * 2) Pause-aware splitting of > maxChunkS continuous speech spans at the deepest probability dip.
 * 3) Padding by speechPadMs clamped to [0, audio.length], bridging short pauses (<= 1.5 s),
 *    and packing speech spans into <= maxChunkS chunks without carrying long silence.
 * Returns Float32Array chunks, or [] when no speech is detected.
 */
export function extractSpeechChunks(audio, frameProbs, opts = {}) {
  const {
    sr = 16000,
    windowSamples = 512,
    threshold = 0.5,
    negThreshold = 0.35,
    minSpeechMs = 250,
    minSilenceMs = 500,
    speechPadMs = 400,
    maxChunkS = 30.0,
    maxBridgeSilenceS = 1.5,
  } = opts;

  if (!audio || audio.length === 0 || !frameProbs || frameProbs.length === 0) {
    return [];
  }

  const samples = audio instanceof Float32Array ? audio : new Float32Array(audio);
  const minSpeechSamples = Math.round((sr * minSpeechMs) / 1000);
  const minSilenceSamples = Math.round((sr * minSilenceMs) / 1000);
  const rawPadSamples = Math.round((sr * speechPadMs) / 1000);
  const maxChunkSamples = Math.max(1, Math.floor(sr * maxChunkS));
  const maxBridgeSamples = Math.round(sr * maxBridgeSilenceS);
  const padSamples = Math.max(0, Math.min(rawPadSamples, Math.floor((maxChunkSamples - 1) / 2)));
  const maxUnpaddedSamples = Math.max(windowSamples, maxChunkSamples - 2 * padSamples);

  const raw = [];
  let triggered = false;
  let speechStart = 0;
  let tempEnd = null;

  for (let i = 0; i < frameProbs.length; i++) {
    const p = frameProbs[i];
    const curSample = i * windowSamples;
    const endSample = Math.min((i + 1) * windowSamples, samples.length);

    if (p >= threshold) {
      tempEnd = null;
      if (!triggered) {
        triggered = true;
        speechStart = curSample;
      }
    } else if (p < negThreshold && triggered) {
      if (tempEnd === null) tempEnd = curSample;
      if (endSample - tempEnd >= minSilenceSamples) {
        if (tempEnd - speechStart >= minSpeechSamples) {
          raw.push({ start: speechStart, end: tempEnd });
        }
        triggered = false;
        tempEnd = null;
      }
    }
  }

  if (triggered) {
    const end = tempEnd !== null ? tempEnd : samples.length;
    if (end - speechStart >= minSpeechSamples) {
      raw.push({ start: speechStart, end: Math.min(end, samples.length) });
    }
  }

  if (raw.length === 0) return [];

  const splitSegs = [];
  for (const seg of raw) {
    let curStart = seg.start;
    while (seg.end - curStart > maxUnpaddedSamples) {
      const limit = curStart + maxUnpaddedSamples;
      const minFrame = Math.min(
        frameProbs.length - 1,
        Math.max(Math.floor(curStart / windowSamples) + 1, Math.ceil((curStart + minSpeechSamples) / windowSamples))
      );
      const maxFrame = Math.min(frameProbs.length - 1, Math.floor(limit / windowSamples));

      let splitSample = limit;
      if (maxFrame >= minFrame) {
        let minProb = Infinity;
        let maxProb = -Infinity;
        for (let f = minFrame; f <= maxFrame; f++) {
          const p = frameProbs[f];
          if (p < minProb) minProb = p;
          if (p > maxProb) maxProb = p;
        }
        if (minProb < threshold || maxProb - minProb > 0.15) {
          let runEnd = -1;
          for (let f = maxFrame; f >= minFrame; f--) {
            if (frameProbs[f] <= minProb + 1e-6) {
              runEnd = f;
              break;
            }
          }
          let runStart = runEnd;
          while (runStart > minFrame && frameProbs[runStart - 1] <= minProb + 1e-6) {
            runStart--;
          }
          const midFrame = Math.floor((runStart + runEnd) / 2);
          const candidate = midFrame * windowSamples;
          if (candidate > curStart && candidate <= limit) {
            splitSample = candidate;
          }
        }
      }
      if (splitSample <= curStart) splitSample = limit;
      splitSegs.push({ start: curStart, end: splitSample });
      curStart = splitSample;
    }
    if (seg.end > curStart) {
      splitSegs.push({ start: curStart, end: seg.end });
    }
  }

  const padded = splitSegs.map(s => ({
    start: Math.max(0, s.start - padSamples),
    end: Math.min(samples.length, s.end + padSamples),
  }));

  // First union overlapping spans and short pauses (<= maxBridgeSilenceS) that fit in maxChunkSamples.
  const bridged = [];
  for (const seg of padded) {
    if (!bridged.length) {
      bridged.push({ ...seg });
      continue;
    }
    const last = bridged[bridged.length - 1];
    const gap = seg.start - last.end;
    const combinedEnd = Math.max(last.end, seg.end);
    if (gap <= maxBridgeSamples && combinedEnd - last.start <= maxChunkSamples) {
      last.end = combinedEnd;
    } else {
      bridged.push({ ...seg });
    }
  }

  // Then pack non-overlapping speech spans into <= maxChunkSamples chunks, dropping long silences.
  const groups = [];
  let curGroup = [];
  let curLen = 0;
  for (const span of bridged) {
    const spanLen = span.end - span.start;
    if (curGroup.length > 0 && curLen + spanLen > maxChunkSamples) {
      groups.push(curGroup);
      curGroup = [span];
      curLen = spanLen;
    } else {
      curGroup.push(span);
      curLen += spanLen;
    }
  }
  if (curGroup.length > 0) groups.push(curGroup);

  const chunks = [];
  for (const group of groups) {
    if (group.length === 1) {
      const { start, end } = group[0];
      for (let s = start; s < end; s += maxChunkSamples) {
        chunks.push(samples.slice(s, Math.min(end, s + maxChunkSamples)));
      }
    } else {
      const total = group.reduce((sum, g) => sum + (g.end - g.start), 0);
      const joined = new Float32Array(total);
      let off = 0;
      for (const { start, end } of group) {
        joined.set(samples.subarray(start, end), off);
        off += end - start;
      }
      chunks.push(joined);
    }
  }
  return chunks;
}

/**
 * Run Silero VAD v5 (onnx-community/silero-vad) across 512-sample frames with
 * 64-sample rolling context, returning <= maxChunkS speech Float32Array chunks.
 */
export async function runSileroVad(vadModel, Tensor, audio, opts = {}) {
  const srVal = opts.sr ?? 16000;
  const windowSamples = opts.windowSamples ?? 512;
  const contextSize = opts.contextSize ?? 64;
  if (!audio || audio.length === 0) return [];

  const samples = audio instanceof Float32Array ? audio : new Float32Array(audio);
  let peak = 0;
  for (let i = 0; i < samples.length; i++) {
    const v = Math.abs(samples[i]);
    if (v > peak) peak = v;
  }
  // Quiet recordings (-35 dBFS, e.g. FLEURS) trigger Silero v5 late; gain-normalise ONLY the VAD input copy (<= 20x).
  const vadGain = peak > 1e-3 && peak < 0.5 ? Math.min(0.5 / peak, 20) : 1;

  const numFrames = Math.ceil(samples.length / windowSamples);
  const frameProbs = new Float32Array(numFrames);
  const buf = new Float32Array(contextSize + windowSamples);
  let context = new Float32Array(contextSize);
  let state = new Tensor("float32", new Float32Array(2 * 1 * 128), [2, 1, 128]);
  const sr = new Tensor("int64", BigInt64Array.from([BigInt(srVal)]), []);

  for (let i = 0; i < numFrames; i++) {
    const offset = i * windowSamples;
    const len = Math.min(windowSamples, samples.length - offset);
    buf.set(context, 0);
    if (len < windowSamples) buf.fill(0, contextSize + len);
    for (let j = 0; j < len; j++) {
      buf[contextSize + j] = samples[offset + j] * vadGain;
    }

    const input = new Tensor("float32", buf.slice(), [1, buf.length]);
    const out = await vadModel({ input, state, sr });
    frameProbs[i] = out.output.data[0];
    state = out.stateN;
    context = buf.slice(buf.length - contextSize);
  }

  return extractSpeechChunks(samples, frameProbs, { ...opts, sr: srVal, windowSamples });
}
