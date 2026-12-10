"""R-0046: Matched comparison of founder's launch take on R-0044-int8 vs Stock openai/whisper-medium."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

os.environ["CT2_USE_MKL"] = "0"
os.environ["USE_TF"] = "0"

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
import live  # noqa: E402
import studio  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

SRC = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\ntlak\Downloads\Recording thetha.m4a"
os.makedirs(os.path.join(ROOT, "data", "my_voice"), exist_ok=True)
os.makedirs(os.path.join(ROOT, "runs", "R-0046"), exist_ok=True)

dst = os.path.join(ROOT, "data", "my_voice", "launch_take.m4a")
shutil.copy2(SRC, dst)
raw = open(dst, "rb").read()
sha = hashlib.sha256(raw).hexdigest()
wav16 = os.path.join(ROOT, "data", "my_voice", "launch_take_16k.wav")
subprocess.run(
    ["ffmpeg", "-y", "-v", "error", "-i", dst, "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", wav16],
    check=True,
)

live.MODELS = os.path.join(ROOT, "data", "models")
live.CPU_THREADS = 8
live.VAD = True

t0 = time.perf_counter()
audio = live.decode(raw)
t_dec = time.perf_counter() - t0
pieces = studio.timed_speech_segments(audio, mode="segments", max_segment_s=8.0)
print(f"AUDIO: {len(audio)/16000:.2f}s | SHA256: {sha} | VAD cues: {len(pieces)}", flush=True)
for i, p in enumerate(pieces, 1):
    print(f"  cue {i}: {p['start']:.2f}s -> {p['end']:.2f}s ({p['end']-p['start']:.2f}s)", flush=True)

# 1. Thetha R-0044-int8 via exact Studio pipeline
live.model("R-0044-int8")
t1 = time.perf_counter()
res_thetha = studio.transcribe_studio(audio, "R-0044-int8", mode="segments", language="sw", max_segment_s=8.0)
res_thetha["total_seconds"] = round(time.perf_counter() - t1 + t_dec, 2)
print("\n=== THETHA R-0044-int8 (Studio) ===", flush=True)
print(f"compute={res_thetha['compute_seconds']}s total={res_thetha['total_seconds']}s fallbacks={res_thetha['fallbacks']}", flush=True)
for s in res_thetha["segments"]:
    print(f"  [{s['start']:.2f}-{s['end']:.2f}] {s['text']}", flush=True)
print("FULL:", res_thetha["text"], flush=True)

# 2. Stock Whisper Medium (CT2 int8, beam 5 + loop guard, SAME VAD cues)
print("\n=== Loading Stock openai/whisper-medium (CT2 int8) ===", flush=True)
stock = WhisperModel("medium", device="cpu", compute_type="int8", cpu_threads=8)
_, info = stock.transcribe(audio, beam_size=5, condition_on_previous_text=False, without_timestamps=True)
det_lang, det_prob = info.language, round(float(info.language_probability), 3)
print(f"Stock auto-detected language: {det_lang} (p={det_prob})", flush=True)


def run_stock(lang_code):
    segs = []
    t_s = time.perf_counter()
    for i, p in enumerate(pieces, 1):
        out_segs, _ = stock.transcribe(
            p["audio"],
            language=lang_code,
            task="transcribe",
            beam_size=5,
            best_of=5,
            temperature=[0.0, 0.2, 0.4, 0.6],
            compression_ratio_threshold=2.4,
            log_prob_threshold=None,
            no_speech_threshold=None,
            condition_on_previous_text=False,
            without_timestamps=True,
            vad_filter=False,
        )
        txt = " ".join(s.text.strip() for s in out_segs).strip()
        segs.append({"index": i, "start": p["start"], "end": p["end"], "text": txt})
    return {
        "language": lang_code,
        "compute_seconds": round(time.perf_counter() - t_s, 2),
        "segments": segs,
        "text": " ".join(s["text"] for s in segs).strip(),
    }


res_auto = run_stock(det_lang)
res_sw = run_stock("sw")

print(f"\n=== STOCK WHISPER MEDIUM (auto -> {det_lang}, p={det_prob}) ===", flush=True)
for s in res_auto["segments"]:
    print(f"  [{s['start']:.2f}-{s['end']:.2f}] {s['text']}", flush=True)
print("FULL:", res_auto["text"], flush=True)

print("\n=== STOCK WHISPER MEDIUM (forced sw control) ===", flush=True)
for s in res_sw["segments"]:
    print(f"  [{s['start']:.2f}-{s['end']:.2f}] {s['text']}", flush=True)
print("FULL:", res_sw["text"], flush=True)

out = {
    "source_file": os.path.basename(SRC),
    "sha256": sha,
    "audio_seconds": round(len(audio) / 16000, 2),
    "vad_cues": [{"start": p["start"], "end": p["end"]} for p in pieces],
    "thetha_r0044_int8": res_thetha,
    "stock_medium_auto": {**res_auto, "detected_language": det_lang, "detected_prob": det_prob},
    "stock_medium_sw": res_sw,
}
out_path = os.path.join(ROOT, "runs", "R-0046", "comparison.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print("\nSAVED", out_path, flush=True)
