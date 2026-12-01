// Loop guard for browser Whisper decoding (matches src/live.py guarded()).
const encoder = new TextEncoder();

const textOf = result => (typeof result === "string" ? result : String(result?.text ?? "")).trim();

/**
 * Compute Whisper's gzip/zlib compression ratio for a transcript.
 * Subtracts the 18-byte gzip header/trailer from CompressionStream("gzip")
 * to match Python's len(bytes) / len(zlib.compress(bytes)).
 * Returns 0 if text is empty or CompressionStream is unavailable.
 */
export async function gzipRatio(text) {
  if (!text || typeof CompressionStream === "undefined") return 0;
  const bytes = encoder.encode(text);
  if (bytes.length === 0) return 0;

  const cs = new CompressionStream("gzip");
  const writer = cs.writable.getWriter();
  const reader = cs.readable.getReader();
  const writeDone = writer.write(bytes).then(() => writer.close());

  let gzipBytes = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    gzipBytes += value.byteLength;
  }
  await writeDone;

  const bodyBytes = gzipBytes - 18;
  return bodyBytes > 0 ? bytes.length / bodyBytes : 0;
}

/**
 * Decode once at temperature 0.0; if compression ratio exceeds threshold,
 * retry at fallback temperatures and return the first non-looping candidate
 * (or the candidate with the lowest compression ratio if all retries loop).
 */
export async function decodeWithLoopGuard(
  runOnce,
  { threshold = 2.4, temperatures = [0.2, 0.4, 0.6] } = {}
) {
  const first = await runOnce(0.0);
  let best = first;
  let bestRatio = await gzipRatio(textOf(first));
  if (bestRatio <= threshold) return first;

  for (const t of temperatures) {
    const candidate = await runOnce(t);
    const ratio = await gzipRatio(textOf(candidate));
    if (ratio <= threshold) return candidate;
    if (ratio < bestRatio) {
      best = candidate;
      bestRatio = ratio;
    }
  }
  return best;
}
