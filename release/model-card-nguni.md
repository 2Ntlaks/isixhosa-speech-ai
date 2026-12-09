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

One compact **769M-parameter** `openai/whisper-medium` fine-tune that transcribes **isiXhosa**, **isiZulu**, and **South African English** under a **single unified mode** (`language="sw"`) — no language switcher required.

This is run **R-0044 ("Thetha Nguni v2")** of the open South African speech project **Thetha**. Every experiment, dataset split, training curve, and failure (including a missed code-switching target in `R-0041`) is documented transparently at **https://github.com/2Ntlaks/isixhosa-speech-ai**.

- **Leads Meta Omnilingual CTC 1B v2 (`bfloat16`, greedy) on all 6 benchmarks where both models were evaluated** — including **FLEURS `zu_za` (822 eligible `<= 30 s` unseen isiZulu clips): `4.93%` CER / `23.57%` WER** vs Meta 1B **`5.22%` / `28.71%`** — **5.14 WER points lower** (`95% CI: 4.12–6.26`, 5,000-resample paired bootstrap over 342 distinct sentence IDs, `seed=1`) and **0.29 CER points lower** (`95% CI: 0.05–0.54`). *(Note: this compares a 3-language Whisper specialist with beam-5 decoding against Meta's 1,600-language CTC model with its packaged greedy decoder; `Swivuriso zul` and `SA English` have no Meta 1B run.)*
- **Improved all three isiXhosa benchmarks alongside isiZulu:** `Swivuriso xho` reached **`2.95%` CER / `14.20%` WER** (first `< 3%` CER in the project) and `FLEURS xh` **`5.11%` / `25.75%`**. *(Note: `R-0044` also trained 5,000 additional steps from `R-0043` under `nguni_full` checkpoint selection; isolating the pure isiZulu transfer effect would require a matched isiXhosa-only continuation.)*
- **Zero guard retries across all 14,824 GPU `fp16` test clips** (`0 / 14,824` fallbacks, `0` runaways).

**Browser demo (`R-0039` isiXhosa small):** https://ntlakanipho-thetha.static.hf.space/index.html  
**Live SA Speech Scoreboard:** https://ntlakanipho-thetha.static.hf.space/scoreboard.html  
**Code & offline Thetha Studio (`.srt`/`.vtt`/`.txt`):** https://github.com/2Ntlaks/isixhosa-speech-ai

---

## Verified Benchmark Scores (`R-0044`, GPU `float16`)

Lower is better. **CER** = character error rate, **WER** = word error rate. Because isiXhosa and isiZulu are agglutinative (long words where a single wrong letter fails the whole word), CER is reported alongside WER.

All `R-0044` and `R-0043` scores below were measured on GPU with `src/eval_guarded.py` (**CTranslate2 `float16`**, `beam_size=5`, Whisper repetition guard `compression_ratio_threshold=2.4`, unified `language="sw"`). Meta Omnilingual CTC 1B v2 was evaluated on GPU in `bfloat16` with its packaged greedy decoder (`R-0034`, `R-0042`). **CPU `int8` parity (`R-0045`) passed on both languages** on a laptop CPU (8 threads, `ctranslate2 4.5.0`, 100 matched clips `seed=1`, `0/200` fallbacks/runaways): `FLEURS xh_za` `5.79%` CER vs GPU `fp16` `6.03%` (`-0.24` gap, `0.56×` real-time); `FLEURS zu_za` `5.27%` CER vs GPU `fp16` `5.34%` (`-0.07` gap, `0.48×` real-time). A 15-minute (`903 s`) end-to-end **Thetha Studio** rehearsal (`ffmpeg` + Silero VAD + `R-0044-int8`) finished in **`12 m 48 s` (`0.85×` RT)** with 143 valid monotonic cues. Every comparison number cites its exact run ID in `results.md`.

| Benchmark (fixed held-out test split) | Clips | **Thetha Nguni v2 (`R-0044`, fp16)** CER / WER | Thetha Nguni v1 (`R-0043`, fp16) | Meta Omnilingual 1B (`R-0034`/`42`, bf16) | Stock Whisper Medium (`R-0011`/`42`) | Split & unseen-prompt notes |
|---|---:|---:|---:|---:|---:|---|
| **FLEURS `zu_za` (isiZulu)** | 822 | **4.93 / 23.57** | 6.39 / 30.30 | 5.22 / 28.71 | 32.33 / 120.75 | 32 clips `> 30 s` excluded; no speaker IDs in loader; 100% unseen sentences; digit-free (669): `4.71 / 23.18` (Meta `4.98 / 27.87`) |
| **Swivuriso `zul` (everyday isiZulu)** | 1,628 | **3.80 / 18.25** | — | — | — | Held-out speakers (25); 1–30 s without `[?]` (1,628 of 3,025 `dev_test`); **unscripted `3.1 / 15.8`**, scripted `4.2 / 19.7` |
| **Swivuriso `xho` (everyday isiXhosa)** | 2,145 | **2.95 / 14.20** | 3.19 / 14.97 | 4.74 / 25.35 | — | Held-out speakers (24); 1–30 s without `[?]` (2,145 of 3,639 `dev_test`); **unscripted `2.7 / 12.9`**, scripted `3.2 / 15.2` |
| **FLEURS `xh_za` (isiXhosa)** | 1,034 | **5.11 / 25.75** | 5.41 / 27.07 | 6.57 / 36.05 | 45.86 / 142.32 | 7 clips `> 30 s` excluded; no speaker IDs in loader; 100% unseen sentences; digit-free (834): `4.86 / 25.38` (Meta `6.31 / 35.60`) |
| **NCHLT `zul` (read isiZulu)** | 2,802 | **1.61 / 10.73** | 2.10 / 14.03 | 4.59 / 32.77 | 24.73 / 141.21 | Held-out speakers; **161 unseen-prompt clips (157 prompts): `3.2 / 22.6`** (Meta `5.1 / 39.1`); `74.59%` exact overall |
| **NCHLT `xho` (read isiXhosa)** | 2,770 | **1.79 / 10.21** | 1.86 / 10.94 | 5.08 / 34.41 | 33.74 / 137.21 | Held-out speakers; **511 unseen-prompt clips: `3.9 / 24.2`** (Meta `5.6 / 38.4`); `76.43%` exact overall |
| **NCHLT SA English (`<\|sw\|>`)** | 3,232 | **0.69 / 2.54** | 0.88 / 3.21 | — | — | Held-out speakers (3,207/3,232 clips share NCHLT train prompts); **25 unseen-prompt clips (24 prompts): `6.7 / 21.4`** |
| **Soapies TV CS (mixed `xh+en`)** | 391 | **25.84 / 61.45** | 25.19 / 60.47 | 40.79 / 77.67 | — | Research-only stress test, **never trained on** (`R-0041` scored `25.08 / 59.49`) |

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

### 2. Fast Offline CPU (`faster-whisper`, ~775 MB `ct2-int8/`)

The `ct2-int8/` subfolder holds the 8-bit CTranslate2 export (~775 MB instead of 3.05 GB) used by **Thetha Studio** (`src/studio.py`):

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
- **Training mix (`589.37 h` effective, `217,422` clips, `1,418` speaker-label entries including dataset placeholders such as `fleurs` and `stitch` — includes 2× FLEURS `zu_za` oversampling and `54.8 h` synthetic stitched audio):**
  - **isiXhosa (`309.7 h`):** NCHLT `xho` train (`51.2 h`) + Google FLEURS `xh_za` train (`13.0 h`) + Swivuriso `xho` (`245.4 h`, 1–30 s clips + word-timed long pieces, 407 speakers).
  - **isiZulu (`204.9 h`):** NCHLT `zul` train (`52.2 h`) + Google FLEURS `zu_za` train 2× (`27.2 h`) + Swivuriso `zul` (`125.5 h`, 1–30 s clips, 409 speakers).
  - **SA English & synthetic CS (`74.8 h`):** NCHLT South African English (`5 h <|en|>` + `15 h <|sw|>`) + `20,000` RMS-matched stitched `(Nguni + English)` clips (`54.8 h`).
  - **Leakage controls:** Any Swivuriso training clip whose normalised text matched any `xho`/`zul` test or dev sentence was dropped (`6,143` xho + `732` zul clips removed). FLEURS test sentences are 100% unseen. NCHLT's official corpus splits hold out *speakers* rather than prompts, so both full-set and unseen-prompt NCHLT scores are reported above. Soapies was **never** used in training.
- **Recipe & compute:** `5,000` steps (`batch 32 = 8 × 4`), `lr 8e-6`, `warmup 300`, cosine decay, `bf16 + tf32`, SpecAugment, selected by mean dev CER across `Swivuriso zul + FLEURS zul + Swivuriso xho + FLEURS xho` (`checkpoint-5000`, best dev CER `4.495%`). `R-0044` ran on 1× NVIDIA L40S (`g6e.2xlarge`, `5.00 GPU-h`, `~$11.21`; the `D-0036` sprint `R-0041`–`R-0044` spent `~$29.33`, building on earlier fine-tunes `R-0035` and Whisper pretraining).
- **Target text:** Lowercase, no punctuation (apostrophes kept).

---

## Honest Limitations

- **Fast, noisy TV code-switching (`Soapies`):** `25.84%` CER / `61.45%` WER (slightly behind `R-0041`'s `25.08 / 59.49`, ahead of Meta 1B's `40.79 / 77.67`). Rapid intra-word morphological switches and noisy overlapping dialogue still require human review.
- **Unseen SA English prompts:** NCHLT English repeats prompts across train/test speakers; on the 25 unseen English prompts, `R-0044` scored `6.7%` CER / `21.4%` WER under `<|sw|>`.
- **CPU `int8` parity verified (`R-0045`):** 100-clip matched parity passed on both `FLEURS xh_za` (`-0.24` CER vs GPU `fp16`) and `FLEURS zu_za` (`-0.07` CER vs GPU `fp16`), `0/200` fallbacks/runaways; 15-min Studio rehearsal finished in `12 m 48 s` (`0.85×` RT) on laptop CPU.
- **No punctuation or capitalisation:** Output is lowercase text without punctuation.
- **30-second window:** Trained on clips `<= 30 s`. Long audio/video requires VAD chunking (as in `src/studio.py`).
- **Language scope:** Covers **isiXhosa, isiZulu, and South African English** only. Other South African languages have not been trained or evaluated.
- Not evaluated against commercial hosted APIs (OpenAI hosted, Deepgram, ElevenLabs, AssemblyAI) and not validated for safety-critical legal/medical use without human review. Do not use for speaker identification.

---

## Data Credits, Licence & Dataset Terms

- **NCHLT isiXhosa (`20.500.12185/279`), isiZulu (`20.500.12185/275`), and South African English (`20.500.12185/274`) Speech Corpora**, CSIR Meraka Institute & North-West University, distributed by SADiLaR — **CC BY 3.0**.
- **Google FLEURS** (`xh_za`, `zu_za`) ([google/fleurs](https://huggingface.co/datasets/google/fleurs)) — **CC BY 4.0**.
- **South Africa African Next Voices (Swivuriso)** ([dsfsi-anv/za-african-next-voices](https://huggingface.co/datasets/dsfsi-anv/za-african-next-voices)), `xho` and `zul` splits, created by the **South Africa NextVoices team** (Data Science for Social Impact, University of Pretoria) — **CC BY 4.0**.
- **Soapies** (van der Westhuizen & Niesler, LREC 2018): evaluation-only benchmark, never used in training.
- **Base model:** [openai/whisper-medium](https://huggingface.co/openai/whisper-medium) (listed as **Apache-2.0** in the pinned Hugging Face model card metadata and **MIT** in OpenAI's [openai/whisper](https://github.com/openai/whisper#license) repository; preserve applicable notices).

**Weight licence:** Released under **CC BY 4.0** — credit **"Ntlakanipho Mgaguli, Thetha / isiXhosa Speech AI"** and the datasets above.

**Upstream dataset gate (African Next Voices) & project request:** The gated African Next Voices dataset terms prohibit using the **data** to create text-to-speech (TTS), voice cloning, or other voice-generation models. In keeping with the spirit of those upstream terms, the author also asks downstream users not to use these fine-tuned weights or outputs to build TTS, voice cloning, or voice-synthesis systems.

## Citation

```bibtex
@software{mgaguli_thetha_nguni_2026,
  author = {Mgaguli, Ntlakanipho},
  title  = {Thetha Nguni Medium: Unified isiXhosa, isiZulu & South African English Speech Recognition},
  year   = {2026},
  url    = {https://github.com/2Ntlaks/isixhosa-speech-ai}
}
```
