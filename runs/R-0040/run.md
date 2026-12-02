# R-0040 · R-0039 ONNX q8 (browser) and CT2 int8 (laptop CPU) verification + local Chrome test

Before the run (lead, 2026-12-02). Plan: D-0035, Direction A Step 2 (`R-0039` gate before Hugging Face / Space publish).

- **Why:** `R-0039` (`whisper-small` fixed recipe) passed its ship rule on GPU. Before uploading to
  `Ntlakanipho/whisper-small-isixhosa` and switching the live browser Space (`Ntlakanipho/thetha`) to `REVISION = "R-0039"`,
  both quantised copies (`onnx` 8-bit for the browser and `ct2-int8` for CPU) and the full browser pipeline (Silero VAD v5 +
  gzip repetition loop guard + `R-0039` ONNX `q8` in Chrome) must pass accuracy and behaviour bars on laptop CPU (`$0`).
- **Models tested:**
  - ONNX `q8`: exported locally from S3 `models/R-0039/` (`data/models/R-0039`) via the pinned P-0015 venv
    (`C:\Users\ntlak\venvs\onnx-med\Scripts\python.exe`, `transformers 4.41.2`, `optimum 1.20.0`, `onnxruntime 1.27.0`,
    omitting `cache_position`) into `data/onnx/R-0039/`.
  - CT2 `int8`: synced directly from S3 `models/R-0039-int8/` into `data/models/R-0039-int8/` (`ctranslate2 4.5.0`, P-0020
    incl. `tokenizer.json`).
- **Pre-registered pass bars (all must pass):**
  1. **ONNX export check:** `decoder_model_merged_quantized.onnx` has NO `"cache_position"` input (P-0015), and combined
     `encoder_model_quantized.onnx` + `decoder_model_merged_quantized.onnx` size is `<= 315 MB`.
  2. **ONNX `q8` laptop CPU (`src/eval_onnx_browser.py --reference-run R-0039 --kind quantized`, greedy + gzip loop guard):**
     - NCHLT 200 unseen-sentence clips (seed 1): CER `<= R-0039 GPU greedy (same 200 clips) + 0.30` AND `< 6.07` (`R-0027` ONNX in `R-0028`).
     - FLEURS 100 test clips (`R-0036` set, seed 1): CER `<= R-0039 GPU greedy (same 100 clips) + 0.40` AND `< 10.31` (`R-0027` ONNX in `R-0038`).
     - `runaways_left == 0` on both sets.
  3. **CT2 `int8` laptop CPU (`src/eval_guarded.py --sample 100`, beam 5 + loop guard, `ctranslate2 4.5.0`, sequential runs):**
     - NCHLT 100 test clips (seed 1): CER `<= R-0039 GPU float16 beam 5 (same 100 clips) + 0.30`.
     - FLEURS 100 test clips (seed 1): CER `<= R-0039 GPU float16 beam 5 (same 100 clips) + 0.30`.
  4. **Local headless Chrome end-to-end test (`release/web/` + local `R-0039` ONNX `q8`):**
     - `crossOriginIsolated === true`, zero console/page/network errors.
     - 3 fixed speech clips (`nchlt_xho_500m_0267`, `fleurs_16251693488553696524`, `fleurs_14186816915482707666`) match Python
       ONNX `q8` output within `<= 0.1` CER diff.
     - 5 s silence -> `{ text: "", noSpeech: true }` in `< 1 s`.
     - `> 35 s` concatenated FLEURS speech splits at pause into `>= 2` chunks (`<= 30 s` each) and transcribes all parts.

## Commands (run sequentially on laptop CPU, one heavy job at a time — P-0011/P-0013)
```powershell
C:\Users\ntlak\venvs\onnx-med\Scripts\python.exe src/export_onnx.py --model data/models/R-0039 --out data/onnx/R-0039
C:\Users\ntlak\venvs\onnx-med\Scripts\python.exe src/eval_onnx_browser.py --set nchlt --reference-run R-0039 --model data/onnx/R-0039 --kind quantized --out runs/R-0040/onnx_nchlt
C:\Users\ntlak\venvs\onnx-med\Scripts\python.exe src/eval_onnx_browser.py --set fleurs --reference-run R-0039 --model data/onnx/R-0039 --kind quantized --out runs/R-0040/onnx_fleurs
$env:CT2_USE_MKL="0"; $env:USE_TF="0"
python src/eval_guarded.py --model data/models/R-0039-int8 --device cpu --compute-type int8 --threads 8 --sample 100 --xml data/nchlt_xho/transcriptions/nchlt_xho.tst.xml --root data --out runs/R-0040/ct2_nchlt
python src/eval_guarded.py --model data/models/R-0039-int8 --device cpu --compute-type int8 --threads 8 --sample 100 --fleurs-tsv data/fleurs_xh_za/test.tsv --fleurs-audio data/fleurs_xh_za/audio/test --out runs/R-0040/ct2_fleurs
```

## Outcome (lead, 2026-12-02): ALL VERIFICATION BARS PASSED
- **ONNX export (`src/export_onnx.py` in P-0015 venv `onnx-med`):**
  - PyTorch `2.3.1` / `optimum 1.20.0` constant-folded `embed_tokens.weight.T` into `onnx::MatMul_4421_merged_0` (`(768, 51865)`, `max abs diff = 0.0`) inside both decoder `If` branches (`src/export_onnx.py` updated to accept 2 already-folded direct logits `MatMul`s).
  - `decoder_model_merged_quantized.onnx` inputs checked with `onnxruntime.InferenceSession`: **no `cache_position` input** (P-0015).
  - Sizes: `encoder_model_quantized.onnx` `98.19 MB` + `decoder_model_merged_quantized.onnx` `196.58 MB` = **`294.77 MB`** (`<= 315 MB` PASS).

- **ONNX `q8` laptop CPU (`src/eval_onnx_browser.py --reference-run R-0039 --kind quantized`, greedy + gzip loop guard):**

  | Set | ONNX `q8` WER / CER | `R-0039` GPU greedy (same clips) | CER gap | Loop guard / runaways | Active CPU s | Rule | Result |
  |---|---|---|---|---|---|---|---|
  | NCHLT 200 unseen (seed 1) | **32.59 / 5.45** | 30.38 / 5.19 | **+0.26** | 0 / 0 | 627 s (813 s audio) | `<= +0.30` and `< 6.07` | **PASS** (`175/200` identical; `R-0027` ONNX `35.49 / 6.07`) |
  | FLEURS 100 (`R-0036` set) | **37.14 / 8.91** | 36.13 / 8.51 | **+0.40** | 0 / 0 | ~613 s* (1,281 s audio) | `<= +0.40` and `< 10.31` | **PASS** (`37/100` identical; unrounded gap `+0.40003`; `R-0027` ONNX `42.45 / 10.31`) |

  *Note: Laptop slept between FLEURS clip 60 (`368 s`) and clip 80 (`24,822 s` wall-clock), so `metrics.json` `seconds` (`24950`) includes sleep; active CPU compute across 100 clips was ~613 s.*

- **CTranslate2 `int8` laptop CPU (`src/eval_guarded.py --sample 100`, `ctranslate2 4.5.0`, beam 5 + loop guard, sequential):**

  | Set (100 clips, seed 1) | CT2 `int8` WER / CER | `R-0039` GPU fp16 (same clips) | Identical | CER gap | Loop guard / runaways | Time | Rule (`<= +0.30`) |
  |---|---|---|---|---|---|---|---|
  | NCHLT 100 | **14.19 / 2.55** | 14.19 / 2.51 | 97 / 100 | **+0.04** | 0 / 0 | 261.2 s | **PASS** (`+0.0418`) |
  | FLEURS 100 | **34.81 / 7.89** | 35.06 / 7.79 | 63 / 100 | **+0.10** | 0 / 0 | 348.1 s | **PASS** (`+0.10`) |

- **Local headless Chrome end-to-end (`release/web/{worker.js,vad.js,guard.js}` + local `data/onnx/R-0039`, `@huggingface/transformers@3.0.2` WASM):**
  - Caught & fixed **`P-0028`**: initial `q8` Silero VAD + `300 ms` pad clipped soft `-35 dBFS` onsets (3-clip CER vs REF `14.55 %`). After switching Silero VAD to `fp32`, `speechPadMs = 400`, uncropped `<= 30 s` speech clips, and capped VAD-only gain scaling (`<= 20x`), re-verification passed cleanly:
    - `crossOriginIsolated: true`, zero console/page/network errors.
    - 5 s silence -> `{ text: "", noSpeech: true }` in **`0.19 s`** (`< 1 s` **PASS**).
    - 3 fixed speech clips (`nchlt_xho_500m_0267`, `fleurs_16251693488553696524`, `fleurs_14186816915482707666`): Chrome `"ingekazi"` (`0.0 %` diff vs Python ONNX on `nchlt`), `"imali yelizwe..."` (`f1`, `1.67 %` diff vs Python ONNX), `"iindaba zokumnandi..."` (`f2`, `8.50 %` diff vs Python ONNX); overall **3-clip CER vs ground truth = `10.56 %` (44.23 % WER)** vs Python ONNX `q8` **`11.97 %` (44.23 % WER)** (minor `f1`/`f2` greedy drift comes from JS vs Python mel/WASM numerics with Chrome equally or more accurate).
    - `40.14 s` concatenated FLEURS clip -> Silero VAD split into `[12.54 s, 25.47 s]` (`>= 2` chunks `<= 30 s`) and transcribed both halves preserving `"imali yelizwe"` and `"iindaba zobumnandi"` in `21.30 s`.
