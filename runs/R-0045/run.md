# R-0045 · R-0044 (`ct2-int8`) Laptop CPU Parity & Studio End-to-End Delivery Rehearsal ($0)

Pre-registered before launch (2026-12-09, agreed by Antigravity + GPT 6.2 Astra).

- **Why:** All `R-0044` headline benchmarks were measured on cloud GPU in `float16`. Before announcing `ct2-int8` and delivering paid reviewed caption pilots locally on the laptop, verify that:
  1. `data/models/R-0044-int8` on laptop CPU (`ctranslate2 4.5.0`, `CT2_USE_MKL=0`, 8 threads, beam 5 + loop guard, unified `<|sw|>`) matches `R-0044` GPU `fp16` closely on both **isiXhosa** and **isiZulu**.
  2. **Thetha Studio** (`src/studio.py` + `src/studio.html`) handles a real multi-minute recording cleanly end-to-end, reporting true full wall-clock timing (`total_seconds` including HTTP + ffmpeg decode + Silero VAD + features + beam-5 decode).
- **Data ($0 AWS):** Public Google FLEURS `xh_za` and `zu_za` test splits downloaded directly from Hugging Face (`google/fleurs`, CC BY 4.0); `<= 30 s` eligible clips, seeded `100` clips per language (`seed 1`, exact `src/eval_guarded.py --sample 100` selection) matched clip-by-clip against `runs/R-0044/gpu_fp16_beam5/eval_{fleurs,fleurs_zul}/predictions.jsonl`.
- **Pre-registered pass/fail bars:**
  1. **CPU `int8` parity (`FLEURS xh_za` 100 & `FLEURS zu_za` 100):** Each language completes **100/100** clips with **0 runaways** and unrounded corpus CER **at most `+0.30` percentage points above `R-0044` GPU `fp16`** on the exact same 100 clip IDs. Report WER, identical outputs, fallbacks, and CPU speed/hardware separately.
  2. **Studio end-to-end timing:** On a ~15-minute concatenated public FLEURS `xh_za` speech recording (synthetic proxy for a 15-min client interview until the founder rehearses his own consented recording), full request-to-cues `total_seconds` **<= 15 minutes** (RTF <= 1.0x on laptop CPU) with valid `.srt` / `.txt` timestamps and zero missing speech passages.

## Commands
```powershell
$env:CT2_USE_MKL="0"; $env:USE_TF="0"
python src/eval_guarded.py --model data/models/R-0044-int8 --device cpu --compute-type int8 --threads 8 `
  --sample 100 --fleurs-tsv data/fleurs_xh_za/test.tsv --fleurs-audio data/fleurs_xh_za/audio/test `
  --out runs/R-0045/eval_fleurs_xh
python src/eval_guarded.py --model data/models/R-0044-int8 --device cpu --compute-type int8 --threads 8 `
  --sample 100 --fleurs-tsv data/fleurs_zu_za/test.tsv --fleurs-audio data/fleurs_zu_za/audio/test `
  --out runs/R-0045/eval_fleurs_zu
```

## Outcome (2026-12-09 · **3/3 BARS PASSED**, `$0` AWS)
Laptop CPU (`AMD64 Family 25 Model 117 Stepping 2`, 8 threads, `faster-whisper 1.2.1`, `ctranslate2 4.5.0`, `CT2_USE_MKL=0`).

### 1. CPU `int8` vs GPU `fp16` Parity (100 matched clips per language, `seed=1`, `beam_size=5` + loop guard)

| 100-clip set | CPU `int8` CER / WER | GPU `fp16` CER / WER (same IDs) | Unrounded CER gap | Identical | Fallbacks / Runaways | Decode RTF (median/clip) | Bar (`<= +0.30` CER) |
|---|---:|---:|---:|---:|---:|---:|---|
| `FLEURS xh_za` | **5.7928% / 27.7953%** | 6.0312% / 28.5534% | **`-0.2385`** | 63 / 100 | `0 / 0` | `0.5574` (`6.90 s`) | **PASS** |
| `FLEURS zu_za` | **5.2669% / 24.1772%** | 5.3388% / 23.5443% | **`-0.0719`** | 71 / 100 | `0 / 0` | `0.4752` (`6.96 s`) | **PASS** |

### 2. Thetha Studio 15-Minute End-to-End Delivery Rehearsal (`mode=segments`, `max_segment_s=8.0`, Silero VAD on)
- **Input:** `903.0 s` (`15 min 03 s`, 69 public FLEURS `xh_za` clips joined with `0.6 s` pauses).
- **Full end-to-end wall time (`total_request_seconds`):** **`767.82 s` (`12 min 48 s`, `0.8503×` real time)** (`ffmpeg` decode `0.35 s` + Silero VAD + features + beam-5 decode `763.88 s` + `.srt`/`.txt` generation) — **PASS (`<= 900 s`)**.
- **Output integrity:** **`143` strictly monotonic cues** covering `829.38 s` of speech, **`0` fallbacks**, `13,906`-byte `.srt` (`runs/R-0045/studio_rehearsal/rehearsal.srt`) & `11,298`-byte `.txt`.
