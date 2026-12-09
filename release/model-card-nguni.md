---
language:
- xh
- zu
- en
license: cc-by-4.0
base_model: openai/whisper-medium
pipeline_tag: automatic-speech-recognition
library_name: transformers
datasets:
- google/fleurs
- dsfsi-anv/za-african-next-voices
tags:
- whisper
- isixhosa
- isizulu
- nguni
- south-africa
- code-switching
- speech-recognition
- african-languages
- low-resource
model-index:
- name: thetha-nguni-medium
  results:
  - task:
      type: automatic-speech-recognition
    dataset:
      name: FLEURS zu_za (test)
      type: google/fleurs
      config: zu_za
      split: test
    metrics:
    - type: cer
      value: 4.93
    - type: wer
      value: 23.57
  - task:
      type: automatic-speech-recognition
    dataset:
      name: Swivuriso isiZulu (dev_test, clips 1-30 s without [?])
      type: dsfsi-anv/za-african-next-voices
      config: zul
      split: dev_test
    metrics:
    - type: cer
      value: 3.80
    - type: wer
      value: 18.25
  - task:
      type: automatic-speech-recognition
    dataset:
      name: NCHLT isiZulu Speech Corpus (test)
      type: nchlt-isizulu
      split: test
    metrics:
    - type: cer
      value: 1.61
    - type: wer
      value: 10.73
  - task:
      type: automatic-speech-recognition
    dataset:
      name: Swivuriso isiXhosa (dev_test, clips 1-30 s without [?])
      type: dsfsi-anv/za-african-next-voices
      config: xho
      split: dev_test
    metrics:
    - type: cer
      value: 2.95
    - type: wer
      value: 14.20
  - task:
      type: automatic-speech-recognition
    dataset:
      name: FLEURS xh_za (test)
      type: google/fleurs
      config: xh_za
      split: test
    metrics:
    - type: cer
      value: 5.11
    - type: wer
      value: 25.75
  - task:
      type: automatic-speech-recognition
    dataset:
      name: NCHLT isiXhosa Speech Corpus (test)
      type: nchlt-isixhosa
      split: test
    metrics:
    - type: cer
      value: 1.79
    - type: wer
      value: 10.21
  - task:
      type: automatic-speech-recognition
    dataset:
      name: NCHLT South African English Speech Corpus (test, unified <|sw|>)
      type: nchlt-english
      split: test
    metrics:
    - type: cer
      value: 0.69
    - type: wer
      value: 2.54
---

# Thetha Nguni Medium (`thetha-nguni-medium`)

One compact **769M-parameter** OpenAI `whisper-medium` fine-tune that transcribes **isiXhosa**, **isiZulu**, and **South African English** under a **single unified mode** (`language="sw"`) — no language switcher required.

This is run **R-0044 ("Thetha Nguni v2")** of the open South African speech project **Thetha**. Every experiment, dataset split, training curve, and failure is documented transparently at **https://github.com/2Ntlaks/isixhosa-speech-ai**.

- **Clean sweep over Meta Omnilingual CTC 1B v2** across every verified isiXhosa and isiZulu benchmark — at ~775 MB quantized (`ct2-int8/`), fast enough to run offline on a normal laptop CPU.
- **Positive Nguni cross-lingual transfer:** Adding 125.5 h of African Next Voices isiZulu (409 speakers) did not dilute isiXhosa — it pushed all three isiXhosa test sets (`Swivuriso xho 2.95%` CER, first `< 3%` in the project) and South African English (`0.69%` CER / `93.84%` exact) to new all-time records simultaneously.
- **Zero guard fallbacks across all 14,824 test clips** (`0 / 14,824` fallbacks, `0` runaways).

**Browser demo (isiXhosa small model):** https://ntlakanipho-thetha.static.hf.space/index.html  
**Code, Thetha Studio (`.srt`/`.vtt`/WhatsApp API) & SA Speech Scoreboard:** https://github.com/2Ntlaks/isixhosa-speech-ai

---

## Verified Benchmark Scores (`R-0044`)

Lower is better. **CER** = character error rate, **WER** = word error rate. Because isiXhosa and isiZulu are agglutinative (long words where a single wrong letter fails the whole word), CER is the primary headline alongside WER.

All Thetha scores below use the project's standard evaluator (`src/eval_guarded.py`: CTranslate2 `float16`, `beam_size=5`, Whisper repetition loop guard `compression_ratio_threshold=2.4`, unified `language="sw"`). Every comparison number cites its exact run ID in `results.md`.

| Benchmark (held-out speakers) | Clips | **Thetha Nguni v2 (`R-0044`)** CER / WER | Thetha Nguni v1 (`R-0043`) | Meta Omnilingual 1B (`R-0034`/`42`) | Stock Whisper Medium (`R-0011`/`42`) | Notes |
|---|---:|---:|---:|---:|---:|---|
| **FLEURS `zu_za` (unseen isiZulu)** | 822 | **4.93 / 23.57** | 6.39 / 30.30 | 5.22 / 28.71 | 32.33 / 120.75 | digit-free `4.71 / 23.18` (Meta `4.98 / 27.87`) |
| **NCHLT `zul` (read isiZulu)** | 2,802 | **1.61 / 10.73** | 2.10 / 14.03 | 4.59 / 32.77 | 24.73 / 141.21 | `74.59%` exact (Meta `45.68%`); unseen `3.2 / 22.6` |
| **Swivuriso `zul` (everyday isiZulu)** | 1,628 | **3.80 / 18.25** | — | — | — | **unscripted `3.1 / 15.8`**, scripted `4.2 / 19.7` |
| **Swivuriso `xho` (everyday isiXhosa)** | 2,145 | **2.95 / 14.20** | 3.19 / 14.97 | 4.74 / — | — | **unscripted `2.7 / 12.9`**, scripted `3.2 / 15.2` |
| **FLEURS `xh_za` (unseen isiXhosa)** | 1,034 | **5.11 / 25.75** | 5.41 / 27.07 | 6.31* / 35.6* | 45.86 / 142.32 | digit-free `4.86 / 25.38` (*Meta on 834 digit-free) |
| **NCHLT `xho` (read isiXhosa)** | 2,770 | **1.79 / 10.21** | 1.86 / 10.94 | 5.6† / — | 33.74 / 137.21 | `76.43%` exact; unseen **`3.9 / 24.2`** (†Meta on 511 unseen) |
| **NCHLT SA English (unified `<|sw|>`)** | 3,232 | **0.69 / 2.54** | 0.88 / 3.21 | — | — | **`93.84%` exact match** under the same `<|sw|>` tag |
| **Soapies TV CS (noisy mixed `xh+en`)** | 391 | **25.84 / 61.45** | 25.19 / 60.47 | 40.79 / — | — | research-only test set, **never trained on** |

Same light normalisation on every benchmark: drop `[bracketed]` tags, NFC, lowercase, punctuation → space (apostrophes kept), collapse whitespace.

---

## How to Use

> **Important:** Stock Whisper has no `xh` or `zu` language token, so this model repurposes Whisper's **Swahili tag (`language="sw"`)** as its unified **Nguni + South African English** mode. Always pass `language="sw"`. It writes isiXhosa, isiZulu, and South African English — not Swahili.

### 1. Hugging Face `transformers` (GPU or CPU)

```python
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="Ntlakanipho/thetha-nguni-medium")
out = asr(
    "clip.wav",
    generate_kwargs={"language": "sw", "task": "transcribe", "num_beams": 5},
)
print(out["text"])
```

### 2. Fast Offline CPU / Production (`faster-whisper`, 775 MB `ct2-int8/`)

The `ct2-int8/` subfolder holds the ready-to-run 8-bit CTranslate2 model (~775 MB instead of 3.05 GB) that powers **Thetha Studio** (`src/studio.py` for `.srt` / `.vtt` captions, REST API, and WhatsApp voice notes):

```python
from faster_whisper import WhisperModel
from huggingface_hub import snapshot_download

local_dir = snapshot_download(
    "Ntlakanipho/thetha-nguni-medium",
    allow_patterns=["ct2-int8/*"],
)
model = WhisperModel(f"{local_dir}/ct2-int8", device="cpu", compute_type="int8")
segments, _ = model.transcribe(
    "clip.wav",
    language="sw",
    beam_size=5,
    compression_ratio_threshold=2.4,
    temperature=[0.0, 0.2, 0.4, 0.6],
    condition_on_previous_text=False,
)
print(" ".join(s.text.strip() for s in segments))
```

---

## Training Details (`R-0044`)

- **Base & lineage:** `openai/whisper-medium` (769M) → `R-0035` (isiXhosa) → `R-0041` (+ SA English & stitched CS) → `R-0043` (+ NCHLT/FLEURS isiZulu) → **`R-0044`** (+ African Next Voices isiZulu).
- **Training data (`589.37 h`, `217,422` clips, `1,418` speakers, all open-licence ASR corpora):**
  - **isiXhosa (`309.7 h`):** NCHLT `xho` train (`51.2 h`) + Google FLEURS `xh_za` train (`13.0 h`) + Swivuriso `xho` (`245.4 h`, short clips + word-timed long pieces, 407 speakers).
  - **isiZulu (`204.9 h`):** NCHLT `zul` train (`52.2 h`) + Google FLEURS `zu_za` train 2× (`27.2 h`) + Swivuriso `zul` (`125.5 h`, 1–30 s clips, 409 speakers).
  - **SA English & synthetic CS (`74.8 h`):** NCHLT South African English (`5 h <|en|>` + `15 h <|sw|>`) + `20,000` RMS-matched stitched `(Nguni + English)` clips (`54.8 h`).
  - **Zero test/dev sentence leakage:** `11,970` held-out test/dev sentences (`xho + zul`) strictly excluded from training (`6,143` xho + `732` zul clips filtered out). Soapies was **never** used in training.
- **Recipe:** `5,000` steps (`batch 32 = 8 × 4`), `lr 8e-6`, `warmup 300`, cosine decay, `bf16 + tf32`, SpecAugment, checkpoint selected by mean dev CER across `Swivuriso zul + FLEURS zul + Swivuriso xho + FLEURS xho` (`checkpoint-5000`, best dev CER `4.495%`). Trained on 1× NVIDIA L40S (`g6e.2xlarge`, `5.00 GPU-h`, `~$11.21`).
- **Target text:** Lowercase, no punctuation (apostrophes kept).

---

## Honest Limitations

- **Fast, noisy TV code-switching (`Soapies`):** `25.84%` CER / `61.45%` WER — 15 CER points ahead of Meta 1B (`40.79%`), but still imperfect on rapid intra-word morphological switches (e.g. English stems with Nguni prefixes) and overlapping noisy dialogue.
- **No punctuation or capitalisation:** Output is clean lowercase text; use a lightweight post-processor if your downstream app requires punctuation.
- **30-second window:** Trained on clips `<= 30 s`. For long audio/video, run VAD chunking (as in `src/studio.py`).
- **Language scope:** Covers **isiXhosa, isiZulu, and South African English**. Other South African languages (Sesotho, Setswana, Sepedi, Afrikaans, Xitsonga, Tshivenda, isiNdebele, Siswati) have not yet been trained or evaluated.
- Not evaluated for safety-critical or high-stakes legal/medical use without human review. Do not use for speaker identification.

---

## Data Credits & Licence

- **NCHLT isiXhosa (`20.500.12185/279`), isiZulu (`20.500.12185/275`), and South African English (`20.500.12185/274`) Speech Corpora**, CSIR Meraka Institute & North-West University, distributed by SADiLaR — **CC BY 3.0**.
- **Google FLEURS** (`xh_za`, `zu_za`) ([google/fleurs](https://huggingface.co/datasets/google/fleurs)) — **CC BY 4.0**.
- **Swivuriso / South Africa African Next Voices** ([dsfsi-anv/za-african-next-voices](https://huggingface.co/datasets/dsfsi-anv/za-african-next-voices)), `xho` and `zul` splits, Data Science for Social Impact (University of Pretoria) — **CC BY 4.0**. **Important:** African Next Voices terms permit speech recognition (ASR) and **prohibit text-to-speech (TTS), voice cloning, and voice synthesis**. Respect these terms when using this model.
- **Soapies** (van der Westhuizen & Niesler, LREC 2018): evaluation-only benchmark, never used in training.
- **Base model:** [openai/whisper-medium](https://huggingface.co/openai/whisper-medium) (**MIT**).

These weights are released under **CC BY 4.0** (subject to the ASR-only / no-TTS terms of African Next Voices). Credit **"Ntlakanipho Mgaguli, Thetha / isiXhosa Speech AI"** and the datasets above.

## Citation

```bibtex
@software{mgaguli_thetha_nguni_2026,
  author = {Mgaguli, Ntlakanipho},
  title  = {Thetha Nguni Medium: Unified isiXhosa, isiZulu & South African English Speech Recognition},
  year   = {2026},
  url    = {https://github.com/2Ntlaks/isixhosa-speech-ai}
}
```
