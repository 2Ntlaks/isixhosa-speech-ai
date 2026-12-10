"""Prepare real data & normalized audio for the R-0044 Thetha Nguni v2 + Studio demo video (src/NguniV2.tsx).

Reads runs/R-0046/comparison.json and data/my_voice/launch_take_16k.wav:
- Trims leading silence (first 1.20 s) so voice starts cleanly at 0.51 s (total 20.26 s).
- Peak-normalizes audio only (to 0.89) -> release/video/public/nguni_v2_voice.wav.
- Computes 30 fps RMS loudness envelope + 120-bar waveform + per-word timestamps inside each VAD cue.
- Writes release/video/src/nguni_v2.json with exact verbatim R-0044-int8 & Stock Whisper Medium outputs.
"""
import json
import os
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))

TRIM_START = 1.20  # leading room silence before Cue 1 (starts at 1.71 s -> 0.51 s in trimmed clip)

comp = json.load(open(os.path.join(ROOT, "runs", "R-0046", "comparison.json"), encoding="utf-8"))
wav_path = os.path.join(ROOT, "data", "my_voice", "launch_take_16k.wav")
audio, sr = sf.read(wav_path, dtype="float32")
assert sr == 16000

trimmed = audio[int(TRIM_START * sr):]
peak_val = float(np.abs(trimmed).max()) or 1.0
loud = (trimmed * (0.89 / peak_val)).astype("float32")

os.makedirs(os.path.join(HERE, "public"), exist_ok=True)
sf.write(os.path.join(HERE, "public", "nguni_v2_voice.wav"), loud, sr, subtype="PCM_16")

# 30 fps RMS level curve for Orb & live UI meters
frame_n = sr // 30
env = [float(np.sqrt(np.mean(loud[i:i + frame_n] ** 2))) for i in range(0, len(loud), frame_n)]
env_peak = max(env) or 1.0
level = [round(min(1.0, v / env_peak) ** 0.6, 3) for v in env]

# 120-bar waveform strip
n_bars = 120
seg_n = max(1, len(loud) // n_bars)
raw_bars = [float(np.sqrt(np.mean(loud[i * seg_n:(i + 1) * seg_n] ** 2))) for i in range(n_bars)]
bar_peak = max(raw_bars) or 1.0
bars = [round(max(0.08, min(1.0, (v / bar_peak) ** 0.55)), 3) for v in raw_bars]


def word_times_in_cue(text, start_s, end_s):
    """Distribute word reveal timestamps smoothly across each Silero VAD cue weighted by word length."""
    words = text.split()
    if not words:
        return []
    weights = [max(2, len(w)) + 1.5 for w in words]
    total_w = sum(weights)
    span = max(0.2, (end_s - start_s) - 0.15)
    out = []
    acc = 0.0
    for w, wt in zip(words, weights):
        t0 = start_s + span * (acc / total_w)
        acc += wt
        t1 = start_s + span * (acc / total_w)
        out.append({"w": w, "t0": round(t0, 2), "t1": round(t1, 2)})
    return out


LANG_TAGS = ["isiXhosa", "isiZulu", "SA English"]
FOUNDER_REF = [
    "molweni ndisa testa le model",
    "sanibona ngisa testa le model",
    "hello there i am still trying to test this model",
]
EDITED_TEXTS = [
    "molweni ndisathesta le model",
    "sanibona ngisatesta le model",  # 2-letter human edit in Studio: sandibona ndisathesta -> sanibona ngisatesta
    "hello there i am still trying to test this model",
]

cues = []
for idx, (ts, ss) in enumerate(zip(comp["thetha_r0044_int8"]["segments"], comp["stock_medium_auto"]["segments"])):
    s_trim = round(max(0.0, ts["start"] - TRIM_START), 2)
    e_trim = round(max(s_trim + 0.1, ts["end"] - TRIM_START), 2)
    cues.append({
        "index": idx + 1,
        "lang": LANG_TAGS[idx],
        "orig_start": ts["start"],
        "orig_end": ts["end"],
        "start": s_trim,
        "end": e_trim,
        "thetha_raw": ts["text"],
        "thetha_edited": EDITED_TEXTS[idx],
        "founder_ref": FOUNDER_REF[idx],
        "stock_auto": ss["text"],
        "words": word_times_in_cue(ts["text"], s_trim, e_trim),
    })

out = {
    "source_file": comp["source_file"],
    "sha256": comp["sha256"],
    "orig_seconds": comp["audio_seconds"],
    "trim_start": TRIM_START,
    "voice_seconds": round(len(loud) / sr, 2),
    "studio_compute_seconds": comp["thetha_r0044_int8"]["compute_seconds"],
    "studio_total_seconds": comp["thetha_r0044_int8"]["total_seconds"],
    "stock_detected_lang": comp["stock_medium_auto"]["detected_language"],
    "stock_detected_prob": comp["stock_medium_auto"]["detected_prob"],
    "cues": cues,
    "level": level,
    "bars": bars,
}

out_path = os.path.join(HERE, "src", "nguni_v2.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print(f"Wrote {out_path} ({out['voice_seconds']}s voice, {len(cues)} cues)")
