// Runs the model off the main thread, inside the visitor's browser (transformers.js, ONNX 8-bit; R-0039 since 2 Dec 2026, R-0040).
import { pipeline, env, AutoModel, Tensor } from "./transformers.min.js";  // served from this site so its threads may start (3.0.2)
import { decodeWithLoopGuard } from "./guard.js";
import { runSileroVad } from "./vad.js";

env.allowLocalModels = false;
env.backends.onnx.wasm.wasmPaths = new URL("./", self.location.href).href;
const MODEL = "Ntlakanipho/whisper-small-isixhosa", REVISION = "R-0039";  // pinned: browsers that cached R-0027 fetch the new files
const VAD_MODEL = "onnx-community/silero-vad", VAD_REVISION = "e71cae966052b992a7eca6b17738916ce0eca4ec";
const SR = 16000, CHUNK = 30 * SR;  // Whisper hears 30 s at a time; longer audio goes in 30 s pieces (fallback if VAD fails)
let asr = null;
let vad = null;
let loadPromise = null;

async function load() {
  if (!loadPromise) {
    loadPromise = (async () => {
      asr = await pipeline("automatic-speech-recognition", MODEL, {
        revision: REVISION,
        dtype: { encoder_model: "q8", decoder_model_merged: "q8" },
        device: "wasm",
        progress_callback: p => self.postMessage({ type: "progress", ...p }),
      });
      try {
        vad = await AutoModel.from_pretrained(VAD_MODEL, {
          revision: VAD_REVISION,
          config: { model_type: "custom" },
          dtype: "fp32",
          device: "wasm",
        });
      } catch (err) {
        console.warn("Silero VAD failed to load; falling back to fixed 30 s chunks:", err);
        vad = null;
      }
      return asr;
    })().catch(err => {
      loadPromise = null;
      throw err;
    });
  }
  return loadPromise;
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === "load") {
      await load();
      self.postMessage({ type: "ready" });
    } else if (data.type === "run") {
      await load();
      const t = performance.now();
      let pieces;
      if (vad) {
        pieces = await runSileroVad(vad, Tensor, data.audio);
        if (pieces.length === 0) {
          self.postMessage({
            type: "result",
            id: data.id,
            text: "",
            noSpeech: true,
            seconds: (performance.now() - t) / 1000,
          });
          return;
        }
        if (data.audio.length <= CHUNK) {
          pieces = [data.audio];
        }
      } else {
        pieces = [];
        for (let i = 0; i < data.audio.length; i += CHUNK) {
          pieces.push(data.audio.subarray(i, i + CHUNK));
        }
      }

      const parts = [];
      for (const piece of pieces) {
        // the model borrows Whisper's Swahili tag for isiXhosa (D-0007); it writes isiXhosa
        const out = await decodeWithLoopGuard(temp =>
          asr(
            piece,
            temp === 0
              ? { language: "sw", task: "transcribe", max_new_tokens: 225 }
              : { language: "sw", task: "transcribe", max_new_tokens: 225, do_sample: true, temperature: temp }
          )
        );
        const chunkText = (out?.text || "").trim();
        if (chunkText) parts.push(chunkText);
      }
      const text = parts.join(" ").trim();
      self.postMessage({
        type: "result",
        id: data.id,
        text,
        noSpeech: !text,
        seconds: (performance.now() - t) / 1000,
      });
    }
  } catch (e) {
    self.postMessage({ type: "error", id: data && data.id, message: String((e && e.message) || e) });
  }
};
