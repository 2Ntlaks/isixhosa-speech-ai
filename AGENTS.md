# AGENTS.md — isiXhosa Speech AI

Context for any coding agent working in this folder. Read this first. The full human-readable spec is `SPEC.html`.

## What this is

A **learning project** by Ntlakanipho Mgaguli (final-year Computer Engineering, CPUT Bellville): fine-tune
OpenAI Whisper so it can transcribe **isiXhosa**, which Whisper does not support, then specialise it for
isiXhosa–English code-switched speech (stage 4). Goal: learn speech AI deeply, not just ship a model.

**Roles (the founder's explicit choice):** the founder does **not** write code. Coding agents (his Claude Code
sessions) write, test, validate and operate everything: code, data pipelines, training, evaluation, AWS, SSH or
SSM into GPU nodes, Hugging Face publishing. The founder is the **architect and decision-maker**: he must
understand what is happening, why, and how the parts fit, well enough to direct the work and diagnose problems.

What that means for agents:
- **Explain before and after.** Before a stage, a one-page drawing of the architecture or concept in `docs/`
  (hand-drawn style, his brand palette). After a stage, a short plain-language explainer: what ran, what the
  numbers mean, what went wrong and why. Diagrams over walls of text.
- **Surface decisions, don't bury them.** Real choices (model size, data mix, spend) go to the founder with a
  recommendation, and get logged in `decisions.md` (date, choice, why).
- **Make problems visible.** When something fails, explain the cause in terms he can reason about, not just "fixed".
- **Keep state in files, not chat.** Several agent sessions work on this project; the evidence files below are
  how one session hands over to the next.
- **Test and validate your own work** (run it, check outputs, sanity-check numbers) before reporting it done.

## Plan (see SPEC.html §3 and docs/roadmap.png)

1. Baseline: stock `whisper-small` on NCHLT test clips, report WER and CER. Laptop only.
2. First fine-tune of `whisper-small` on NCHLT on one AWS L4 GPU, checkpoints in S3.
3. Improve: text normalisation, add FLEURS `xh_za`, augmentation, larger model, compare with Meta MMS. Keep a results table.
4. Niche: founder's own recordings of mixed isiXhosa + English; held-out test set.
5. Ship: Hugging Face model card (honest scores, data, licence, limits), free demo page, write-up on ntlaks.dev.

## Data and licences

- NCHLT isiXhosa Speech Corpus (SADiLaR, ~56 h, CC BY 3.0): the founder downloads it himself after accepting the
  licence. Credit CSIR Meraka Institute and North-West University. Never re-upload the raw audio.
- Google FLEURS `xh_za`; Mozilla Common Voice isiXhosa is tiny (must not be re-hosted; never identify speakers).
- Data lives in `data/` (gitignored). Never commit audio, checkpoints or tokens.

## AWS

Reuse the guarded setup from `../Mgaguli SA Studio/cloud/` (bucket, IAM role, budgets): one GPU node, hard
`--max-hours` cap, self-terminating, `mgaguli-gpu-monthly` $20 brake and the $20 account alert stay on.
Budget for the whole project: about $15–30 of credits. Confirm credit coverage before using services beyond EC2/S3.

## Conventions

- Report both WER and CER (isiXhosa words are long; one wrong syllable fails the whole word).
- Change one thing per experiment; log every run in `results.md` (date, model, data, steps, WER, CER, cost).
- Honest results only: fixed held-out test speakers, no cherry-picking.
- Never invent isiXhosa text; transcripts come from the datasets or from the founder.

## Source of truth and evidence (mandatory)

The project files are the source of truth, not chat history. They are also the evidence for the final write-up,
so **record as you go, including failures**. Every session:

| File | When to write | What |
|---|---|---|
| `JOURNAL.md` | end of every working session | what was done, results (with run/problem IDs), $ spent, next step |
| `runs/R-xxxx/` | **before** a run starts, completed after | command, git commit, config, logs, metrics, sample outputs, loss curve (see `runs/README.md`) |
| `results.md` | after every run, even failed ones | one table row per run: model, data, test set, WER, CER, GPU hours, cost |
| `problems.md` | whenever something breaks or surprises | exact error text, cause, fix, time/$ lost, one-line lesson |
| `decisions.md` | whenever the founder makes a real choice | options, recommendation, decision, his reason |
| `evidence/` | when there is something to show | screenshots, charts, demo captures, AWS cost screenshots |

Rules: append-only (never rewrite history; add a correction entry instead). IDs are sequential (`R-0001`,
`P-0001`, `D-0001`). Copy exact error messages. Every number in the write-up must cite a run ID. Commit to git
after each session so the history itself is timestamped evidence. Big files (audio, checkpoints, logs > 5 MB)
go to S3, with the path recorded in the run folder.

## Remote access

Prefer AWS SSM Session Manager over opening SSH ports. If SSH is needed, key-based only, restricted to the
founder's IP, and the instance still self-terminates under its time cap. Never commit keys or tokens.

## Status

- 2026-10-16: folder, spec and evidence system created (details in JOURNAL.md). Waiting on the founder: does he speak isiXhosa, SADiLaR account, Hugging Face account.
- 2026-10-16: founder speaks isiXhosa (D-0003). Still waiting on: SADiLaR account + NCHLT download, Hugging Face account.
- 2026-10-16: NCHLT + FLEURS xh_za are in S3 under datasets/ (no SADiLaR account needed, D-0005). Next: stage 1 baseline. Hugging Face account needed only for stage 5.
- 2026-10-16: stage 1 done in the cloud (D-0006): R-0001 baseline WER 196.6 %, CER 75.1 %. Waiting on the founder's listening notes; next is stage 2 (first fine-tune). Fix P-0002 (SSM) first.
- 2026-10-17: stage 2 done: R-0004 (whisper-small, 4000 steps, <|sw|> tag) test CER 2.98 % / WER 16.63 %; unseen sentences CER 6.2 % / WER 36.6 %. Model in S3 models/R-0004/. Next: stage 3 experiments (see JOURNAL).
- 2026-10-17: stage 3 exp 1 done: R-0007 (whisper-small, NCHLT+FLEURS) is the best model: FLEURS test CER 10.16 / WER 44.38 (R-0004: 29.81 / 94.86), NCHLT test CER 2.91 / WER 16.80. Model in S3 models/R-0007/.
- 2026-10-17: stage 3 exp 2 done: R-0012 (whisper-medium, NCHLT+FLEURS) is the best model: FLEURS test CER 8.03 / WER 37.83, NCHLT test CER 2.33 / WER 12.71 (unseen 5.0 / 28.7). Model in S3 models/R-0012/ (3 GB). October GPU brake near $17 of $20.
- 2026-10-17: Thetha live page on the laptop (src/live.py, D-0014): R-0012/R-0007 as CTranslate2 int8 in data/models/ (R-0013: same accuracy as GPU). Founder corrections collect in data/my_voice/live/ (stage 4 material). Next: stage 4 plan.
- 2026-10-17 (end of day): **next session starts from TODO.md** (stage 4 niche + deploying: private GitHub repo, Hugging Face). Thetha restart: `$env:CT2_USE_MKL="0"; .venv\Scripts\python src\live.py`. No AWS machines running.
- 2026-10-19: stage 4 without founder recordings (D-0016): Soapies code-switched TV speech = test/dev only, training on open data (NCHLT + FLEURS + NCHLT English). R-0014: R-0012 on Soapies test CER 38.4 / WER 79.6. R-0015/R-0016 (English, stitched clips) ready in runs/R-0015/job.sh; launch after 1 Nov with founder OK. Laptop: one heavy job at a time (P-0013).
- 2026-10-19: **project stopped by the founder (D-0018).** Do not launch runs. Leftover S3/laptop data listed in JOURNAL; delete only on his word.
- 2026-10-19 (end of day): **published.** Code public (github.com/2Ntlaks/isixhosa-speech-ai), models on Hugging Face (Ntlakanipho/whisper-medium-isixhosa, whisper-small-isixhosa), free in-browser demo (ntlakanipho-thetha.static.hf.space), blog post live (ntlaks.dev/writing/teaching-whisper-isixhosa/), launch/TikTok videos in release/video/out/. S3 holds only models/ (~$0.12/month after jobs/ expires ~16 Nov). Open: friend's voice clips in data/my_voice/live/ (consent unconfirmed), stage 4 (R-0015/R-0016) waits for the founder.
- 2026-10-21: **training reopened (D-0024).** Founder OK'd more data on AWS credits and raised the GPU brake to $30/month (D-0025). Swivuriso (African Next Voices, ~500 h isiXhosa, CC BY 4.0, no TTS/voice cloning) terms accepted; ~140 GB, fetch into S3 in the cloud, not to the laptop. Plan: add sources one step at a time on the same test clips (Swivuriso, NCHLT auxiliary, noise). Drawings: docs/wearable-idea.png, docs/more-data.png.
- 2026-10-21 (midday): **R-0019 is the best model** (whisper-medium, NCHLT + FLEURS + 146.6 h Swivuriso): Swivuriso test CER 4.12 / WER 19.12 (R-0012: 9.00 / 37.32), FLEURS test 6.24 / 30.32 (R-0012: 8.03 / 37.83), NCHLT test 2.31 / 13.67. Model in S3 models/R-0019/. Not yet in Thetha or on Hugging Face. Swivuriso per-clip transcripts never go in the public repo (gitignored).
- 2026-10-21 (late): **R-0019 shipped** (D-0027): Hugging Face medium = R-0019 (old one at tag R-0012), live page default R-0019-int8 (`$env:CT2_USE_MKL="0"; .venv\Scripts\python src\live.py`). Browser demo still R-0007. Next: long-clip cutter for Swivuriso (R-0021), then small model for the demo.
- 2026-10-22: **R-0027 shipped (D-0028)**: whisper-small + 245 h Swivuriso (incl. 98.9 h cut from long clips, src/swivuriso_long.py) is the published small model and the free demo's model (Swivuriso test CER 9.88 -> 5.25, FLEURS 10.16 -> 8.89). Laptop page compares R-0019-int8 with R-0027-int8. Next: medium + the long-clip pieces (one change vs R-0019).
- 2026-10-22 (evening): R-0029 (medium + long-clip pieces) failed its ship rule by 0.02 CER; R-0019 stays the default. R-0032: Thetha R-0019 as a drop-in recognizer in a private copy of Siya's Siyamthanda translator (integrations/siyamthanda/): WER 36.0 -> 30.4 vs Meta 1B, English unchanged (NLLB 600M is the limit), +0.6 s. Follow-up tests are future work (TODO.md, D-0029). No AWS machines running.
- 2026-10-22 (night): **project paused for the rest of 2026 by the founder (D-0030).** Do not launch runs. Published models and demo unchanged. S3 contents and pending cleanup in D-0030 / JOURNAL. Restart point: TODO.md "Future work" sections.
- 2026-11-20: **development resumed (D-0031) and R-0035 shipped (D-0033)**: whisper-medium retrained on R-0029's 309.7 h with the fixed recipe (9000 steps, SpecAugment, checkpoint on Swivuriso+FLEURS dev). Standard decoding is now beam 5 + loop guard (R-0033). R-0035: Swivuriso CER 3.24 / WER 15.04 (R-0019 3.92 / 18.26), FLEURS 5.21 / 26.06 (5.75 / 28.92), NCHLT 1.92 / 11.11 (2.23 / 13.48). Published on Hugging Face (old version at revision R-0019); Thetha default R-0035-int8 (`$env:CT2_USE_MKL="0"; $env:USE_TF="0"; python src\live.py`, laptop has no .venv now: global Python, ctranslate2 4.5.0). Backup: private HF Ntlakanipho/isixhosa-models-backup. Meta Omnilingual CTC is behind Whisper (R-0034). Next: Neon research on running medium in the browser (TODO.md).
- 2026-12-02: **R-0039 shipped (D-0035, R-0040):** `whisper-small` retrained on R-0035's 309.68 h with the fixed recipe (9000 steps, `checkpoint-8000`, SpecAugment, ~$5.95, P-0027): Swivuriso beam-5 CER 4.11 / WER 18.79 (greedy 4.83 / 20.04 vs R-0027 5.25 / 24.03), FLEURS 6.99 / 32.14 (greedy 7.53 / 33.47 vs 8.89 / 38.18), NCHLT 2.56 / 15.55 (greedy 2.63 / 15.75 vs 3.37 / 21.56). Verified in `R-0040` (ONNX q8 294.77 MB NCHLT 5.45 / FLEURS 8.91; CT2 int8 NCHLT 2.55 / FLEURS 7.89; P-0028 fixed browser `fp32` Silero VAD + loop guard). Backed up to `Ntlakanipho/isixhosa-models-backup`, published on `Ntlakanipho/whisper-small-isixhosa` (tags `R-0039`, `R-0027`, `R-0007`), and live on `Ntlakanipho/thetha` Space (verified live in Chrome). No AWS instances running.
- 2026-12-08: **Thetha SA experiment launched (D-0036, R-0041, ~$6.81):** `R-0041` continued `whisper-medium` from `R-0035` on 428 h (309.7 h xh + 20 h NCHLT SA English + 35k RMS-matched stitched xh+en clips). Set new records on Swivuriso (**3.13 / 14.65**), NCHLT xh (**1.79 / 10.51**), Soapies (**25.08 / 59.49**, Eng hits 52.7 -> 57.6 %; missed aggressive <21 % bar), stayed flat on FLEURS (5.26 / 26.10), and unlocked **1.04 % CER / 3.82 % WER (91.0 % exact)** on SA English under the same `<|sw|>` tag. Weights in S3 `models/R-0041/` + `models/R-0041-int8/`. Built **Thetha Studio** (`src/studio.py`, `src/studio.html`: timed `.srt`/`.vtt`/`.txt` captions + `/api/v1/transcribe` + `/webhook/whatsapp`, 44/44 tests pass) and **SA Speech Scoreboard** (`docs/scoreboard.html`).
- 2026-12-08 (evening): **Thetha Nguni v1 shipped locally (`R-0042` `$0.96`, `R-0043` `$10.30` on `g6e.4xlarge`):** `R-0042` discovered `R-0041` already gets **5.16 % CER / 32.94 % WER** zero-shot on NCHLT isiZulu (vs Meta 1B 4.59 / 32.77) and **8.77 %** on FLEURS `zu_za`. `R-0043` continued from `R-0041` on 462.6 h (xh + NCHLT `zul` + FLEURS `zu_za` 2x + SA English + 20k stitched) into ONE unified `<|sw|>` model: **NCHLT `zul` 2.10 % CER / 14.03 % WER (`68.13 %` exact, 2.2x better than Meta 1B)**, **SA English 0.88 % CER / 3.21 % WER (`92.33 %` exact)**, **Swivuriso xh 3.19 / 14.97**, **NCHLT xh 1.86 / 10.94**, **FLEURS xh 5.41 / 27.07**, **Soapies 25.19 / 60.47**, and **FLEURS `zu_za` 6.39 / 30.30** (vs Meta 1B 5.22 / 28.71 before adding 500 h gated ANV `zul`). Total D-0036 spend `~$18.08 / $50.00` (`~$31.92` left). **Thetha Studio** (`http://127.0.0.1:7861`) defaults to `R-0043-int8`. Next: `hf auth login` -> back up `R-0041`/`R-0043`, fetch 500 h ANV `zul`, publish Scoreboard + launch video. No AWS instances running.
- 2026-12-09: **Thetha Nguni v2 (`R-0044`, `$11.21` on `g6e.2xlarge`, `5.00 GPU-h`) — CLEAN SWEEP vs Meta 1B across ALL isiXhosa, isiZulu & SA English benchmarks!** Added 125.5 h African Next Voices `isiZulu` (`409` spk, cached in S3 `datasets/swivuriso_zul_16k/COMPLETE`), trained `5,000` steps from `R-0043` on `589.4 h` (`217,422` clips, `1,418` spk, `checkpoint-5000`, `0/14,824` fallbacks): **FLEURS `zu_za` 4.93 % CER / 23.57 % WER** (beats Meta 1B `5.22 / 28.71` by 5.14 WER pts), **NCHLT `zul` 1.61 / 10.73 (`74.59 %` exact, 2.85x better than Meta 1B)**, **Swivuriso `zul` 3.80 / 18.25 (unscripted `3.1 / 15.8`)**, plus **new all-time records via positive Nguni transfer** on **Swivuriso `xho` 2.95 / 14.20 (first `< 3%` CER!)**, **FLEURS `xh` 5.11 / 25.75**, **NCHLT `xho` 1.79 / 10.21 (unseen `3.9 / 24.2`)**, **SA English `<|sw|>` 0.69 / 2.54 (`93.84 %` exact)**, and Soapies `25.84 / 61.45` (vs Meta `40.79`). Total D-0036 spend `~$29.33 / $50.00` (`~$20.67` left). `R-0041-int8` & `R-0043-int8` backed up to HF; `R-0044-int8` is the new **Thetha Studio** default (`http://127.0.0.1:7861`). No AWS instances running. Next: founder launch & monetization plan.
- 2026-12-09 (night): **Published & verified (`R-0045` `$0` 3/3 PASS):** `Ntlakanipho/thetha-nguni-medium` (tag `R-0044`, full + `ct2-int8`), 10-second mobile Showcase (`https://ntlakanipho-thetha.static.hf.space/showcase.html`), live Scoreboard (`.../scoreboard.html`), Founding Pilot Brief (`docs/founding-pilot-brief.md`), and SA institutional outreach kit (`release/announce/institutional-outreach.md`) all live and audited (with GPT 6.2 Astra & Gemini 4 Carbon). `R-0045` verified laptop CPU `int8` parity (`FLEURS xh` 100 `-0.24` CER gap `0.56x` RT, `FLEURS zu` 100 `-0.07` CER gap `0.48x` RT, `0` fallbacks/runaways) and 15-min Studio rehearsal (`767.8 s` total wall time = `0.85x` RT, `143` valid cues). Studio hardened with HMAC webhook verification & client draft isolation (`6/6` Python + `2/2` Node tests pass). `~$20.67` left of `$50` D-0036 budget; `0` AWS instances running. Next: founder outreach (Bush Radio/MDDA, CPUT/TIA, SADiLaR/Masakhane, PMG) & public launch.
- 2026-12-10: **Publicly launched on X & LinkedIn (`R-0046`, `~$0.08` AWS):** Simplified `src/studio.html`, fixed non-faststart `.m4a`/`.mp4` decoding in `src/live.py:decode()` (`45/45` Python + `2/2` UI tests pass), matched `R-0044-int8` vs Stock `whisper-medium` on founder's uncut `isiXhosa + isiZulu + SA English` voice take (`runs/R-0046/comparison.json`), rendered Remotion videos (`release/video/out/`), stripped down & republished `docs/showcase.html` + `docs/scoreboard.html` (`7dd0d1d`, 0 em-dashes), and launched publicly on X and LinkedIn with founder's tightened real Studio screen capture (`thetha-studio-x-ready.mp4`). `~$20.59` left of `$50` D-0036 budget; `0` AWS instances running. Next: track replies/leads and send SA institutional outreach emails (`release/announce/institutional-outreach.md`).
- 2026-12-11: **Post-launch polish (`$0` AWS):** Moved pilot brief & outreach templates to gitignored `private/` (`fe5b840`), deep-cleaned `103` obsolete/duplicate tracked files (`1b6602b`, `a598cf8`), updated `README.md` to lead with `Thetha Nguni v2 (R-0044)` + Thetha Studio, and added automatic first-run Hugging Face `ct2-int8` weight download + `requirements-studio.txt` (`71bedd1`).
- 2026-12-11 (evening): **Offline Studio caption formatting (`src/formatting.py`, `$0` AWS):** Built by Neon, audited by GPT 6.2 Astra, and hardened with all Astra editor-safety/linguistic fixes (`78/78` tests pass: `62` Python + `16` Node). Restores Nguni + SA English sentence capitals, VAD pause-aware `.`/`?`/`,`, internal Nguni capitals (`isiXhosa`, `eKapa`), prefix hyphens (`e-Afrika`, `kwi-ANC`, `ka-2009`), and contextual `I` vs `i` in `< 12 ms` per 15-min file with `0.0000%` `scoring.normalise()` drift (`R-0044` raw case+punct CER: `FLEURS xh` `9.55% -> 7.74%`, `FLEURS zu` `9.06% -> 7.22%`, `R-0045` 15-min Studio rehearsal `11.56% -> 9.86%`; zero-overlap `FLEURS dev.tsv` oracle `xh` `4.97% -> 3.13%`, `zu` `4.31% -> 2.48%`). Next: pilot editor time-study & outreach (`private/institutional-outreach.md`).
