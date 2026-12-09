# Thetha — Proposed R100,000 Six-Week Founding Caption & Speech Data Pilot

**Proposer:** Ntlakanipho Mgaguli · Final-Year Computer Engineering, CPUT Bellville · `ntlakaniphomgaguli210@gmail.com`  
**Date:** December 2026 · **Status:** Open-weight baseline verified (`R-0044`); seeking 1 founding broadcast or civic partner  
**10-Second Showcase:** https://ntlakanipho-thetha.static.hf.space/showcase.html · **Scoreboard:** https://ntlakanipho-thetha.static.hf.space/scoreboard.html  
**Model Weights (`CC BY 4.0`):** https://huggingface.co/Ntlakanipho/thetha-nguni-medium · **Phone Demo (`R-0039`):** https://ntlakanipho-thetha.static.hf.space/index.html  
**Code, Lab Notebook & Offline Studio (`MIT`):** https://github.com/2Ntlaks/isixhosa-speech-ai

---

## 1. Verified Technical Proof (`R-0044`, "Thetha Nguni v2")

**Thetha Nguni Medium** is a single **769M-parameter** `openai/whisper-medium` fine-tune that transcribes **isiXhosa, isiZulu, and South African English under one unified mode** (`language="sw"`) without a language switcher. Its 8-bit export (`~775 MB`) runs offline on a standard laptop CPU inside **Thetha Studio** to generate VAD-timed `.srt`, `.vtt`, and `.txt` captions on local hardware.

Across 44 logged, reproducible runs, `R-0044` was achieved with **about $29.33 in AWS spend for this experimental campaign (`R-0041`–`R-0044`), building on pretrained Whisper, earlier Thetha runs, and open corpora.**

| Held-Out Benchmark (Fixed Test Split) | Clips | **Thetha Nguni v2 (`R-0044`)** CER / WER | Meta Omnilingual 1B (`R-0034`/`42`) CER / WER | Stock Whisper Medium (`R-0011`/`42`) CER / WER | Audit & Split Notes |
|---|---:|---:|---:|---:|---|
| **FLEURS `zu_za` (Unseen isiZulu)** | 822 | **4.93% / 23.57%** | 5.22% / 28.71% | 32.33% / 120.75% | Eligible `<= 30 s` clips; **5.14 WER pts lower** vs Meta 1B (`95% CI: 4.12–6.26`) & **0.29 CER pts lower** (`95% CI: 0.05–0.54`)* |
| **Swivuriso `xho` (Everyday isiXhosa)** | 2,145 | **2.95% / 14.20%** | 4.74% / 25.35% | — | 24 held-out speakers (`1–30 s`, no `[?]`); unscripted **2.7% / 12.9%** |
| **Swivuriso `zul` (Everyday isiZulu)** | 1,628 | **3.80% / 18.25%** | — | — | 25 held-out speakers (`1–30 s`, no `[?]`); unscripted **3.1% / 15.8%** |
| **FLEURS `xh_za` (Unseen isiXhosa)** | 1,034 | **5.11% / 25.75%** | 6.57% / 36.05% | 45.86% / 142.32% | Eligible `<= 30 s` clips; 100% unseen Wikipedia-style sentences |
| **Soapies TV (Mixed `xh+en` Stress Test)** | 391 | **25.84% / 61.45%** | 40.79% / 77.67% | — | **Never trained on** (`R-0041` scored `25.08% / 59.49%`); real broadcast gap |

*\*Evaluation disclosure: `R-0044` measured on GPU (`CTranslate2 float16`, `beam_size=5` + loop guard, `0 / 14,824` fallbacks; `NCHLT` read-speech scores `zul 1.61% / 10.73%`, `xho 1.79% / 10.21%`, and `SA English 0.69% / 2.54%` with unseen-prompt breakdowns are published on the Scoreboard). Meta Omnilingual CTC 1B v2 (1,600-language model) was evaluated in `bfloat16` with its packaged greedy decoder. Paired bootstrap on `FLEURS zu_za`: 5,000 resamples over 342 distinct sentence IDs (`seed=1`). Laptop CPU `int8` parity (`R-0045`) passed on both languages (`FLEURS xh` 100: `-0.24` CER gap at `0.56×` RT; `FLEURS zu` 100: `-0.07` CER gap at `0.48×` RT; `0/200` fallbacks/runaways), and a 15-minute end-to-end Studio rehearsal finished in `12 m 48 s` (`0.85×` RT) with 143 valid monotonic cues.*

---

## 2. The Funding Thesis: Why Real Broadcast & Civic Speech Needs People, Not Just GPUs

On clean, single-speaker isiXhosa and isiZulu (`Swivuriso` and `FLEURS`), character error rates are now **~3%–5%**—accurate enough for fast human caption review. **Where open speech AI still fails is real South African code-switching:** on 391 noisy, rapid isiXhosa–English **Soapies** TV clips (`R-0044`, never trained on), Thetha still records **61.45% WER / 25.84% CER** (vs Meta 1B at **77.67% WER / 40.79% CER**), and outputs lowercase text without punctuation.

Synthetic sentence stitching (`R-0041`–`R-0044`) unlocked unified three-language recognition, **but synthetic audio cannot teach intra-word Nguni–English morphology, studio crosstalk, phone call-ins, or local civic terminology.** Closing this gap requires paying local speakers and bilingual editors to review real, rights-cleared South African audio under transparent governance.

---

## 3. Proposed R100,000 Six-Week Founding Pilot *(Indicative — Subject to Costing with CPUT & Partner)*

- **Operational Scope:** **1 recurring programme** (e.g., a community radio talk/news slot or rights-cleared public committee archive) + **1 paid bilingual editor** using **Thetha Studio** offline on local hardware, supported by paid local speaker/terminology stipends where supplementary recordings are collected.
- **Three Separate Written Permissions (Never Bundled):**
  1. *Operational Captioning:* Offline transcription to produce reviewed captions/transcripts for the partner’s own publishing.
  2. *Model Training:* Optional permission to use reviewed corrections/audio for domain-adapted speech recognition.
  3. *Public Release:* Separate opt-in for any anonymised or consented benchmark/corpus excerpts released openly.
- **Cash for People & Data, Credits for Compute:** Pilot funds prioritise **paid bilingual editing, paid local contributors, consent administration, and evaluation**. GPU fine-tuning routes through **CHPC** academic allocations and/or **AWS Activate** credits so partner funding stays focused on South African labour and data quality.
- **Concrete Six-Week Deliverables:**
  1. **Publishable Reviewed Captions:** Verified `.srt`, `.vtt`, and `.txt` files delivered on the partner’s live programme schedule.
  2. **Held-Out Broadcast/Civic Benchmark:** Reproducible before-and-after WER/CER evaluation on unseen episodes from the programme.
  3. **One Core Operational Metric:** **Editor minutes per finished broadcast minute** (Thetha Studio assisted review vs. the partner’s normal manual workflow).
  4. **Scale & Grant Dossier:** Audited cost-per-hour and workflow evidence for follow-on **MDDA**, **TIA University Seed Fund**, or **SADiLaR / Masakhane** proposals.

---

## 4. Institutional Fit

- **Community Radio & MDDA (e.g., Bush Radio):** Accessible multilingual `.srt`/`.txt` web archives and searchable local journalism, structured for a station-led MDDA grant.
- **CPUT & TIA University Seed Fund:** Verified TRL-4/5 student-built open-core technology with live operational validation and clear public-good + B2B captioning utility.
- **SADiLaR & Masakhane:** Ethical, paid-contributor South African code-switching data creation and reproducible held-out evaluation.
- **Civic & Parliamentary Monitors (e.g., PMG):** Faster multilingual timestamp and quote verification on rights-cleared public hearings without sending audio to external APIs.

---

## 5. Credits, Open Licences & Upstream Safeguards

Weights (`Ntlakanipho/thetha-nguni-medium`, **CC BY 4.0**) build on `openai/whisper-medium` (Apache-2.0 / MIT) and open corpora: **NCHLT** isiXhosa (`20.500.12185/279`), isiZulu (`20.500.12185/275`), and SA English (`20.500.12185/274`) by **CSIR Meraka Institute & North-West University** via **SADiLaR** (**CC BY 3.0**); **South Africa African Next Voices (Swivuriso)** (`xho`, `zul`) by the **South Africa NextVoices team (DSFSI, University of Pretoria)** (**CC BY 4.0**); **Google FLEURS** (`xh_za`, `zu_za`, **CC BY 4.0**); and **Soapies** (van der Westhuizen & Niesler, LREC 2018, evaluation-only). **Strict ASR-Only Rule:** Per upstream African Next Voices terms and project policy, data, weights, and pilot outputs are strictly for speech-to-text transcription—**no TTS, voice cloning, voice synthesis, or speaker identification.**
