<p align="center">
  <img src="docs/readme-hero.png" alt="Thetha: South African speech recognition for isiXhosa, isiZulu, and South African English" width="100%">
</p>

<p align="center">
  <img alt="status: active" src="https://img.shields.io/badge/status-active-059669">
  <img alt="model: whisper-medium 769M" src="https://img.shields.io/badge/model-Thetha%20Nguni%20v2%20(769M)-142a47">
  <img alt="Swivuriso xh CER: 2.95%" src="https://img.shields.io/badge/Swivuriso%20xh%20CER-2.95%25-059669">
  <img alt="FLEURS zu WER: 23.57%" src="https://img.shields.io/badge/FLEURS%20zu%20WER-23.57%25-059669">
  <img alt="licence: MIT" src="https://img.shields.io/badge/code-MIT-142a47">
  <br>
  <a href="https://ntlakanipho-thetha.static.hf.space/showcase.html"><img alt="Audio Samples" src="https://img.shields.io/badge/Audio%20Samples-Hear%20R--0044-e2732b"></a>
  <a href="https://ntlakanipho-thetha.static.hf.space/scoreboard.html"><img alt="SA Speech Scoreboard" src="https://img.shields.io/badge/SA%20Speech-Scoreboard%20(R--0044)-059669"></a>
  <a href="https://huggingface.co/Ntlakanipho/thetha-nguni-medium"><img alt="Thetha Nguni Medium on Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-thetha--nguni--medium-142a47"></a>
  <a href="https://ntlakanipho-thetha.static.hf.space/index.html"><img alt="Try the browser demo" src="https://img.shields.io/badge/Browser%20Demo-R--0039%20small-f4715f"></a>
  <a href="https://ntlaks.dev/writing/teaching-whisper-isixhosa/"><img alt="Read the story" src="https://img.shields.io/badge/Write--up-ntlaks.dev-142a47"></a>
</p>

OpenAI's Whisper supports almost a hundred languages, but **isiXhosa and isiZulu are not among them**. Ask stock Whisper to transcribe isiXhosa or isiZulu and it guesses Swahili, Yoruba, or Shona, or drifts into gibberish. This project started by teaching Whisper to transcribe **isiXhosa**, one logged experiment at a time, and grew into **Thetha Nguni v2 (`R-0044`)**: a single 769M open model that transcribes **isiXhosa, isiZulu, and South African English** under one tag without language switching, paired with **Thetha Studio**, an offline laptop tool for editable `.srt` / `.vtt` / `.txt` captions.

Built by **Ntlakanipho Mgaguli** (final-year Computer Engineering, CPUT, Cape Town). Every run, failure, and number is logged in this repository.

> [!TIP]
> - **Hear it (10 seconds, mobile friendly):** [Audio Samples (`R-0044` vs Meta 1B vs Stock Whisper)](https://ntlakanipho-thetha.static.hf.space/showcase.html)
> - **Full benchmarks:** [South African Speech Scoreboard](https://ntlakanipho-thetha.static.hf.space/scoreboard.html)
> - **Open weights (CC BY 4.0, ASR-only):** [Ntlakanipho/thetha-nguni-medium](https://huggingface.co/Ntlakanipho/thetha-nguni-medium) (full 3.06 GB + 775 MB CPU `int8`), plus isiXhosa-only [whisper-medium-isixhosa](https://huggingface.co/Ntlakanipho/whisper-medium-isixhosa) and [whisper-small-isixhosa](https://huggingface.co/Ntlakanipho/whisper-small-isixhosa)
> - **Free phone browser demo (isiXhosa `R-0039` small, ~300 MB ONNX):** [Thetha Browser Demo](https://ntlakanipho-thetha.static.hf.space/index.html)
> - **Origin write-up:** [I taught an AI to understand isiXhosa](https://ntlaks.dev/writing/teaching-whisper-isixhosa/)

---

## Run Thetha Studio locally (offline on laptop CPU)

**Thetha Studio** (`src/studio.py`) runs `Thetha Nguni v2` completely offline on a normal CPU (verified in [R-0045](runs/R-0045/run.md): a 15-minute file transcribes into 143 timed cues in 12m 48s, `0.85x` real-time). Drop in WhatsApp `.ogg`/`.opus`, `.m4a`, `.mp3`, `.wav`, or `.mp4` video, click any timestamp to play, edit words inline, toggle between **Formatted captions** (offline Nguni + SA English casing, punctuation, and prefix-hyphen restoration via `src/formatting.py`) and **Raw lowercase**, and export `.srt`, `.vtt`, or `.txt`.

Requires Python 3.12 and `ffmpeg` on `PATH`. On first launch, Studio automatically downloads the 775 MB `R-0044-int8` model from Hugging Face into `data/models/R-0044-int8/`.

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-studio.txt
CT2_USE_MKL=0 USE_TF=0 python src/studio.py
```

On Windows PowerShell:

```powershell
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-studio.txt
$env:CT2_USE_MKL="0"; $env:USE_TF="0"; python src\studio.py
```

Open `http://127.0.0.1:7861`. Nothing you record or upload leaves your computer. Pass `--no-download` if you only want to use models already in `data/models/`.

---

## Use the model in Python

```python
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="Ntlakanipho/thetha-nguni-medium")
print(asr("clip.wav", generate_kwargs={"language": "sw", "task": "transcribe"})["text"])
```

Always pass `language="sw"`: the model reuses Whisper's Swahili token as a single unified Nguni + SA English mode (`D-0007`, `D-0036`) so speakers can move between isiXhosa, isiZulu, and English without toggling languages.

---

## Verified benchmarks (`R-0044` vs Meta Omnilingual 1B & Stock Whisper)

Lower is better. **CER** counts character errors and **WER** counts word errors (isiXhosa and isiZulu are agglutinative, so one wrong letter fails a whole word; both metrics are reported). All Thetha `R-0035` to `R-0044` scores use GPU `fp16`, `beam_size=5`, and Whisper's gzip repetition loop guard (`0 / 14,824` fallbacks in `R-0044`). Meta Omnilingual CTC 1B v2 uses GPU `bf16` with its default greedy decoder (`R-0034`, `R-0042`).

### Unified Nguni & SA English (`CER % / WER %`)

| Model | Run | FLEURS `zu_za`<br><sub>822 unseen clips</sub> | NCHLT `zul`<br><sub>2,802 clips</sub> | Swivuriso `zul`<br><sub>1,628 clips</sub> | Swivuriso `xho`<br><sub>2,145 clips</sub> | FLEURS `xh_za`<br><sub>1,034 unseen clips</sub> | NCHLT `xho`<br><sub>2,770 clips</sub> | SA English (`<\|sw\|>`)<br><sub>3,232 clips</sub> | Soapies TV<br><sub>391 mixed clips</sub> |
|---|---|---|---|---|---|---|---|---|---|
| **Thetha Nguni v2 (769M)** | **[R-0044](runs/R-0044/run.md)** | **4.93 / 23.57** | **1.61 / 10.73** | **3.80 / 18.25** | **2.95 / 14.20** | **5.11 / 25.75** | **1.79 / 10.21** | **0.69 / 2.54** | 25.84 / 61.45 |
| Thetha Nguni v1 (769M) | [R-0043](runs/R-0043/run.md) | 6.39 / 30.30 | 2.10 / 14.03 | - | 3.19 / 14.97 | 5.41 / 27.07 | 1.86 / 10.94 | 0.88 / 3.21 | 25.19 / 60.47 |
| Thetha Bilingual (xh+en) | [R-0041](runs/R-0041/run.md) | 8.77 / 41.41\* | 5.16 / 32.94\* | - | 3.13 / 14.65 | 5.26 / 26.10 | 1.79 / 10.51 | 1.04 / 3.82 | **25.08 / 59.49** |
| Thetha Medium (xh) | [R-0035](runs/R-0035/run.md) | - | - | - | 3.24 / 15.04 | 5.21 / 26.06 | 1.92 / 11.11 | - | 25.98 / 60.84 |
| Thetha Small (browser) | [R-0039](runs/R-0039/run.md) | - | - | - | 4.11 / 18.79 | 6.99 / 32.14 | 2.56 / 15.55 | - | 32.30 / 70.80 |
| Meta Omnilingual CTC 1B v2 | [R-0034](runs/R-0034/run.md) / [R-0042](runs/R-0042/run.md) | 5.22 / 28.71 | 4.59 / 32.77 | - | 4.74 / 25.35 | 6.57 / 36.05 | 5.08 / 34.41 | - | 40.79 / 77.67 |
| Stock Whisper Medium (`<\|sw\|>`) | [R-0011](runs/R-0011/run.md) / [R-0042](runs/R-0042/run.md) | 32.33 / 120.75 | 24.73 / 141.21 | - | - | 45.86 / 142.32 | 33.74 / 137.21 | - | - |

<sub>\*`R-0041` isiZulu scores were zero-shot (0 seconds of isiZulu training data, measured in <a href="runs/R-0042/run.md">R-0042</a>). On FLEURS <code>zu_za</code> (822 eligible &le;30 s clips; 32 longer clips excluded), <code>R-0044</code> beats Meta 1B by <strong>5.14 WER points</strong> (95% CI: 4.12 to 6.26) and <strong>0.29 CER points</strong> (95% CI: 0.05 to 0.54) in a 5,000-resample paired bootstrap over 342 sentence IDs (seed 1). Laptop CPU <code>int8</code> parity was verified in <a href="runs/R-0045/run.md">R-0045</a> (within 0.24 CER of GPU fp16 on 100-clip FLEURS samples). Every run, including failures, is recorded in <a href="results.md">results.md</a>.</sub>

> [!IMPORTANT]
> **Reading these numbers honestly**
> - **NCHLT holds out speakers while repeating prompts.** On unseen prompts only, `R-0044` scores `3.2 / 22.6` on isiZulu (161 clips, Meta 1B `5.1 / 39.1`), `3.9 / 24.2` on isiXhosa (511 clips, Meta 1B `5.6 / 38.4`), and `6.7 / 21.4` on SA English (25 clips).
> - **FLEURS sentences are unseen**, though training includes FLEURS `train` splits (no speaker IDs in the loader; clips >30 s are excluded). Digit-free FLEURS `xh_za` (834 clips): `R-0044` `4.86 / 25.38` vs Meta 1B `6.31 / 35.60`.
> - **Swivuriso (`dev_test`)** holds out speakers and sentences from the same recording project (1 to 30 s clips without `[?]`). Unscripted slices: `2.7 / 12.9` (`xho`) and `3.1 / 15.8` (`zul`).
> - **Fast broadcast code-switching is still the real wall.** On Soapies TV (`391` unseen clips, never trained on), `R-0044` scores `25.84%` CER / `61.45%` WER (vs Meta 1B `40.79% / 77.67%`). Synthetic stitching helped English recognition but does not replace consented natural code-switched speech.

---

## Hear the difference

Real unseen Google FLEURS test sentences (full interactive audio comparison at [showcase.html](https://ntlakanipho-thetha.static.hf.space/showcase.html)):

| | What each model wrote |
|---|---|
| **Said (isiXhosa)** | **abahambi abaya kumazwe abiza irhafu eninzi banokonga imali eninzi ngamanye amaxesha ingakumbi kwiimveliso ezifana notywala okanye icuba** |
| Stock Whisper Medium | Aba ambi abaya kumazu adiza ihafu enins. Bano konga ima adeninsi ngamanya matrasha ingaupumbibim viedi sozi fana nitu al |
| Meta Omnilingual 1B | abahambi abaya komazwe abiza irhafu eninzi banokonga imali eninzi ngamanye amaxesha ingaphombi kwiimveliso ezifana notywala okanye icubo |
| **Thetha Nguni v2 (`R-0044`)** | abahambi abaya kumazwe abiza irhafu eninzi banokonga imali eninzi ngamanye amaxesha ingakumbi kwiimveliso ezifana netywala okanye icuba |
| **Said (isiZulu)** | **abantu bedolobha lase-vatican bacishe babe ngu-800 izwe elizimele elincane kunalo wonke emhlabeni nezwe elinabantu abancane kunabo bonke** |
| Stock Whisper Medium | Aba ntubeto lo pala separatishen. Baka shababemu 800. Izu eilizimaili, ili nganekuna lo wongke mtabene, ili nganekuna wo |
| Meta Omnilingual 1B | abantu bedolobha lasevatishang bacesha babengu-800 izwe elizimayele elincane kunalo wonke emhlabeni nezwe elinabantu abancane kunabo bonke |
| **Thetha Nguni v2 (`R-0044`)** | abantu bedolobha lasevatican bacishe babe ngu 800 izwe elizimele elincane kunalo wonke emhlabeni nezwe elinabantu abancane kunabo bonke |

---

## The journey

<p align="center">
  <img src="docs/readme-progress.png" alt="Progression of isiXhosa FLEURS character error rate from stock Whisper to fine-tuned Thetha models" width="100%">
</p>

| Stage | What happened | Outcome |
|---|---|---|
| **1 · Baseline** | Stock Whisper on 2,770 isiXhosa clips. It guessed 52 languages and wrote 30% of outputs in non-Latin scripts. | CER 75% ([R-0001](runs/R-0001)) |
| **2 · First fine-tune** | `whisper-small` on 51 h of NCHLT read speech (~$1.85 GPU). Learned short prompts well, glued words on long sentences. | NCHLT CER 46 -> 3% ([R-0004](runs/R-0004)) |
| **3 · FLEURS + medium** | Added FLEURS `xh_za` and moved to `whisper-medium`; verified 8-bit CPU parity on laptop. | FLEURS CER 8.0% ([R-0012](runs/R-0012), [R-0013](runs/R-0013)) |
| **3b · Swivuriso + long cuts** | Added 245 h of African Next Voices isiXhosa (incl. 98.9 h cut from long recordings via `src/swivuriso_long.py`). | Small unscripted CER 11.8 -> 5.1% ([R-0019](runs/R-0019), [R-0027](runs/R-0027)) |
| **3c · Fixed recipe + browser** | Fixed step count (`9,000`), SpecAugment, natural-speech dev checkpointing, beam 5 + gzip loop guard, and client-side Silero VAD for the browser demo. | Medium FLEURS 5.21% ([R-0035](runs/R-0035)); Small 6.99% ([R-0039](runs/R-0039), [R-0040](runs/R-0040)) |
| **4 · Unified Nguni + Studio** | Added SA English + stitched speech ([R-0041](runs/R-0041/run.md)), discovered strong zero-shot isiZulu transfer ([R-0042](runs/R-0042/run.md)), then trained unified isiXhosa + isiZulu + SA English (`589.4 h`) in [R-0043](runs/R-0043/run.md) and [R-0044](runs/R-0044/run.md) (~$29.33 campaign spend), plus offline Thetha Studio (`R-0045`, `R-0046`). | Beats Meta 1B on all 6 matched sets; Swivuriso xh **2.95%** CER, FLEURS zu **23.57%** WER |

---

## How it works

<p align="center">
  <img src="docs/readme-pipeline.png" alt="Pipeline: speech corpora downloaded into S3, self-terminating AWS GPU runs mapped to exact git commits, results returned to git, 8-bit CTranslate2 model running locally in Thetha Studio" width="100%">
</p>

- **Data stays in S3, never in git.** Cloud fetchers download each corpus, verify checksums, store it in a private S3 bucket, and self-terminate.
- **Every run maps to a git commit.** `runs/R-xxxx/job.sh` runs on one self-terminating AWS GPU node under a hard time cap, evaluates on fixed held-out splits, and commits metrics/logs back to `runs/`.
- **Everything is logged.** Problems in [problems.md](problems.md), decisions in [decisions.md](decisions.md), every run in [results.md](results.md), and session notes in [JOURNAL.md](JOURNAL.md). Future ideas: [docs/ideas.png](docs/ideas.png) and [TODO.md](TODO.md).

<details>
<summary><b>Cloud runs, legacy live page, and repo layout</b></summary>

<br>

**Cloud training runs** (requires AWS CLI, S3 bucket, and EC2 instance role):

```bash
cloud/fetch_data.sh --job fetch-1 --datasets nchlt,fleurs
cloud/run_job.sh --run R-0044 --type g6e.2xlarge --market ondemand --max-hours 6
cloud/wait.sh R-0044 && cloud/collect.sh R-0044
```

**Legacy single-page live UI (`src/live.py`, port 7860):**

```powershell
$env:CT2_USE_MKL="0"; $env:USE_TF="0"; python src\live.py
```

**Repository layout:**

| Path | Contents |
|---|---|
| `src/` | Thetha Studio (`studio.py`, `studio.html`), inference/VAD engine (`live.py`), training (`train.py`), evaluators (`eval_guarded.py`, `eval_omni.py`, `eval_onnx_browser.py`), data loaders, CT2/ONNX exporters |
| `tests/` | Python unit tests (`test_studio.py`, `test_live_inference.py`, `test_evaluators.py`, `test_train_recipe.py`) and Node UI/browser guard tests (`test_studio_ui.mjs`, `test_web_guards.mjs`) |
| `cloud/` | Self-terminating AWS EC2 job & dataset fetch scripts (`run_job.sh`, `fetch_data.sh`, `wait.sh`, `collect.sh`) |
| `release/` | Live Hugging Face Space browser demo (`release/web/`), Space publisher (`publish_web.py`), `R-0044` publisher (`publish_r0044.py`), and model cards |
| `docs/` | Live Audio Samples (`showcase.html`), SA Speech Scoreboard (`scoreboard.html`), and README diagrams |
| `runs/` | Append-only experiment folders (`R-0001` through `R-0046`): scripts, logs, metrics, and configs |
| `evidence/` | Stage-by-stage HTML result summaries |
| `JOURNAL.md` · `results.md` · `problems.md` · `decisions.md` · `AGENTS.md` | Append-only project record and working rules |

</details>

---

## Data and credits

| Dataset | Used for | Licence |
|---|---|---|
| [NCHLT isiXhosa Speech Corpus](https://hdl.handle.net/20.500.12185/279), CSIR Meraka Institute & NWU, via SADiLaR | training and test (~56 h) | CC BY 3.0 |
| [NCHLT isiZulu Speech Corpus](https://hdl.handle.net/20.500.12185/275), CSIR Meraka Institute & NWU, via SADiLaR | training and test (~56 h, from R-0042) | CC BY 3.0 |
| [NCHLT English Speech Corpus](https://hdl.handle.net/20.500.12185/274), CSIR Meraka Institute & NWU, via SADiLaR | training (20 h) and test (from R-0041) | CC BY 3.0 |
| [Google FLEURS](https://huggingface.co/datasets/google/fleurs) `xh_za` & `zu_za` | training and test | CC BY 4.0 |
| [Swivuriso: South Africa African Next Voices](https://huggingface.co/datasets/dsfsi-anv/za-african-next-voices) (`xho` & `zul`), South Africa NextVoices team (DSFSI, University of Pretoria) | training and test (from R-0019 / R-0044) | CC BY 4.0, speech recognition only (no TTS or voice cloning); gated, never re-hosted here |
| [Multilingual code-switched soap opera speech](https://hdl.handle.net/20.500.12185/545), van der Westhuizen & Niesler, Stellenbosch University (LREC 2018) | **testing only**, never trained on ([D-0016](decisions.md)) | research only |

No raw audio, corpus files, or model weights are stored in this repository. Built on [OpenAI Whisper](https://github.com/openai/whisper) via Hugging Face Transformers, [CTranslate2](https://github.com/OpenNMT/CTranslate2), and Silero VAD (`faster-whisper`).

**Limitations.** Most training speech is read aloud or short (<=30 s), so fast overlapping conversation, background noise, and natural broadcast code-switching (`61.45%` WER on Soapies TV) remain the main failure modes. The model outputs lowercase text without punctuation and sometimes separates prefixes from English loanwords (`e afrika`). Weights trained on African Next Voices are for **speech recognition (ASR) only** (no TTS, voice cloning, or speaker identification).

## Licence

The code and project documents are under the [MIT License](LICENSE). Published Nguni weights are under CC BY 4.0 (ASR-only per upstream dataset terms). Quoted dataset transcripts in run outputs retain their original dataset licences.
