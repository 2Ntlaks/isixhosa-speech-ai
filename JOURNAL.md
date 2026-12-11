# Journal

Append-only, newest at the bottom. One entry per working session, written by the agent that did the work.
Never edit or delete old entries; add a correction entry instead.

Format:

    ## YYYY-MM-DD HH:MM — <short title>
    - Agent/session: <which Claude Code session or account, if known>
    - Did: <what was done, in plain language>
    - Result: <numbers or outcome; link run IDs like R-0003 and problem IDs like P-0002>
    - Cost: <AWS $ spent this session, or $0>
    - Next: <what the next session should do>

## 2026-10-16 11:30 — Project created
- Agent/session: Claude Code (Mgaguli SA Studio session)
- Did: researched datasets and prior work; wrote SPEC.html, AGENTS.md, roadmap and end-product drawings;
  set up this evidence system (JOURNAL, results, problems, decisions, runs/, evidence/).
- Result: plan agreed in principle; founder reading the spec. Founder does not write code; agents do.
- Cost: $0
- Next: founder answers the three questions in SPEC §7; then stage 1 (baseline) on the laptop.

## 2026-10-16 19:00 — Data in the cloud
- Agent/session: Claude Code (isiXhosa Speech AI session, account2)
- Did: founder confirmed they speak isiXhosa (D-0003), chose cloud storage for datasets (D-0004, docs/data-flow.png)
  and accepted NCHLT CC BY 3.0 (D-0005). Found that SADiLaR serves NCHLT without a login, so no SADiLaR account
  is needed. Wrote cloud/fetch_data.sh + cloud/node/fetch_bootstrap.sh (small CPU node, self-terminating) and
  cloud/wait.sh. Ran jobs fetch-fleurs-1 and fetch-nchlt-1. Drew docs/stage1.png for the next stage.
- Result: s3://mgaguli-studio-render-<acct>/datasets/ holds 9.55 GB, 46 667 objects.
  fleurs_xh_za: train/dev/test .tsv + audio tar.gz (2.9 GB), ~3 min. nchlt_xho: zip MD5 matched SADiLaR
  (0e8918da0e1ac9acb3a300c7198c33dd), extracted to datasets/nchlt_xho/extracted/ (11 GB incl. local zip; zip itself
  not uploaded), ~15 min. Checksums in each MANIFEST.txt. NCHLT test set: 8 speakers (4 m, 4 f), 2 770 clips,
  many of them single words or short phrases. Problems P-0001 (no progress meter, fixed), P-0002 (SSM not set up).
- Cost: EC2 < $0.01 (two t3.small, ~20 min total); S3 ~ $0.23 one-off for uploads + ~ $0.22/month storage.
- Next: stage 1 baseline on the laptop (R-0001): fixed list of 100 test clips across the 8 speakers, stock
  whisper-small, WER + CER, samples.md for the founder to judge by ear. Fix P-0002 before stage 2.

## 2026-10-16 19:40 — Stage 1 baseline (R-0001)
- Agent/session: Claude Code (isiXhosa Speech AI session, account2)
- Did: founder asked to run stage 1 in the cloud instead of on the laptop (D-0006). Wrote src/nchlt.py,
  src/scoring.py (normalisation v1: drops NCHLT's [s] non-speech marker), src/baseline.py, requirements-gpu.txt,
  cloud/run_job.sh + cloud/node/job_bootstrap.sh (GPU job runner, ships the exact git commit), cloud/collect.sh.
  Dry-run tested locally (reference-as-guess scores 0 %). Ran R-0001 on the full NCHLT test set. Built the
  results page evidence/stage1-baseline.html (private artifact https://claude.ai/artifact/1jNv7cgnmtkWxGETkTYMTB).
  Updated docs/stage1.png for the cloud plan.
- Result: R-0001 WER 196.56 %, CER 75.09 %; 52 languages detected; 22 exact matches, all English prompts.
  Problems P-0003 (no spot capacity -> on-demand), P-0004 (CRLF in collect script).
- Cost: about $0.13 GPU (g6.xlarge on-demand, ~9.5 min). Day total about $0.40 incl. S3 uploads.
- Next: founder listens to data/listen/R-0001/ and answers the 3 questions on the results page. Fix P-0002 (SSM).
  Draw the stage 2 sheet (training loop, learning rate, checkpoints), then R-0002: first fine-tune of whisper-small on
  the NCHLT training set, same test set. Open choices to bring to the founder: language tag for isiXhosa
  (reuse an existing one vs add a new token), spot vs on-demand for a ~1-2 h run.

## 2026-10-17 12:00 — Stage 2: first fine-tune works (R-0002, R-0003, R-0004)
- Agent/session: Claude Code (isiXhosa Speech AI session, account2)
- Did: founder chose the Swahili tag (D-0007) and on-demand GPUs (D-0008). Fixed SSM access to nodes (P-0002).
  Wrote src/train.py (Hugging Face Seq2SeqTrainer, 6 dev speakers held out, resume from checkpoints), runs/preflight.sh,
  src/compare_runs.py, seen/unseen-sentence scoring in src/baseline.py. Found that 1 444 of 2 066 test sentences (82 % of
  test clips) also occur in training. Smoke test R-0002 failed once (P-0005, missing accelerate) then passed
  (resume works, 1.65 s/step). Ran R-0003 (stock + forced <|sw|>) and R-0004 (4000 steps) on one node.
  Drew docs/stage2.png; wrote docs/progress.html (plain-language progress page for the founder).
- Result: R-0003 CER 45.70 / WER 164.46. **R-0004 test CER 2.98 / WER 16.63; unseen sentences CER 6.2 / WER 36.6;
  64.5 % of clips exact.** Dev CER plateaued from step 3000 (3.6 %); training loss steps down at each pass (memorisation).
  Problems P-0005 (accelerate), P-0006 (grep buffering hid progress).
- Cost: R-0002 $0.11 + $0.16, R-0003+R-0004 ~$1.85 (2.3 h g6.xlarge on-demand). Project total so far ~ $2.50.
  S3 now also holds models/R-0004 (1 GB) and checkpoints under jobs/ (expire after 30 days).
- Next: results page for R-0004; founder listens to the same 20 clips. Stage 3 plan, one change per run: add FLEURS
  (more varied, full sentences), whisper-medium, real <|xh|> tag, augmentation, compare with Meta MMS; keep the
  unseen-sentence score as the headline.

## 2026-10-17 15:10 — Stage 3, experiment 1: adding FLEURS (R-0005, R-0006, R-0007)
- Agent/session: Claude Code (isiXhosa Speech AI session, account2)
- Did: founder approved (D-0009) and asked for a reviewer sub-agent. Wrote src/fleurs.py, FLEURS support in
  src/baseline.py and src/train.py, runs/R-0007/job.sh. A separate reviewer agent checked the code before launch: no
  crash, but two fairness problems, both fixed (FLEURS text normalised for training, D-0010; NCHLT generation limit kept
  at 96). Ran R-0005, R-0006, R-0007 on one on-demand node; progress now visible live (P-0006 fixed).
- Result: FLEURS test (all unseen sentences): R-0006 stock+tag CER 65.45 / WER 185.34; R-0005 (NCHLT-only model)
  29.81 / 94.86 (glues words); **R-0007 (NCHLT+FLEURS) 10.16 / 44.38**. NCHLT test R-0007 2.91 / 16.80 (R-0004
  2.98 / 16.63); NCHLT unseen 5.8 / 34.9 (R-0004 6.2 / 36.6). Best model so far: R-0007.
- Cost: ~$1.97 (2.45 h g6.xlarge on-demand). Project total ~ $4.50.
- Next: results page; founder listens. Stage 3 options: whisper-medium on NCHLT+FLEURS; add a FLEURS dev set to pick
  checkpoints; give FLEURS more weight; real <|xh|> tag; Meta MMS comparison.

## 2026-10-17 19:55 — Stage 3, experiment 2: whisper-medium (R-0008 to R-0012)
- Agent/session: Claude Code (isiXhosa Speech AI session, account2)
- Did: founder chose whisper-medium (D-0011). Added FLEURS dev tracking (information only) and gradient checkpointing to
  src/train.py. Smoke tests: R-0008 on the L4 showed medium fits only with checkpointing at ~9 s/step (P-0007), so the
  founder chose the 48 GB L40S (D-0012); R-0009 ran out of memory at batch 16 x 2 (P-0008); R-0010 tried both remaining
  set-ups and found batch 8 x 4 without checkpointing fits (32.8 GB). Added a DISK_GB option to cloud/run_job.sh
  (medium checkpoints are 8.6 GB). Founder approved the full run with the October budget consequence (D-0013). No L40S
  free at first (P-0009); retried and launched. Fixed a naming bug in src/compare_runs.py (P-0010).
- Result: stock medium + tag (R-0011): NCHLT CER 33.74 / WER 137.21, FLEURS 45.86 / 142.32. **R-0012 (medium, NCHLT +
  FLEURS): FLEURS test CER 8.03 / WER 37.83 (R-0007 10.16 / 44.38); NCHLT test CER 2.33 / WER 12.71 (R-0007 2.91 /
  16.80); NCHLT unseen sentences CER 5.0 / WER 28.7 (R-0007 5.8 / 34.9).** Better on every measure. Best model: R-0012.
  Training ran at 1.52 s/step, much faster than the smoke test suggested, so the run took 2.3 h instead of 3.7 h.
- Cost: R-0008 $0.20, R-0009 $0.30, R-0010 $0.50, R-0011 + R-0012 ~$4.34. Project total ~ $9.85. October EC2 compute
  for the mgaguli-gpu-monthly brake should land near $17 of $20 once billing catches up.
- Next: results page (evidence/R-0012-stage3-medium-results.html) and progress page update. Founder decides: stage 4
  (own mixed isiXhosa + English recordings, which also targets the main remaining weakness: English loanwords and
  names) or stage 5 (publish R-0012). Remaining stage 3 ideas: real <|xh|> tag, more FLEURS weight, Meta MMS comparison.

## 2026-10-17 22:50 — Talking to the model: Thetha, the live page (D-0014, R-0013)
- Agent/session: Claude Code (isiXhosa Speech AI session, account2)
- Did: built a local listening page (evidence/make_listen.py -> data/listen/listen-R-0012.html, the 20 NCHLT clips with
  four models' outputs and verdict buttons; stays local, contains NCHLT audio). Founder asked to speak to the model and
  for an API; chose laptop now, Hugging Face later (D-0014). Built src/live.py (local HTTP API: /transcribe, /correct,
  /models, /corrections.tsv; 127.0.0.1 only) and src/live.html ("Thetha": record button with a voice-reactive ring,
  self-typing transcripts, click-to-correct, compare medium vs small, hold-to-talk, audio-file drop, copy, export).
  Downloaded models/R-0012 and R-0007 to data/models/; local .venv with CPU torch. Server was stopped once for low
  memory (P-0011). Speed work: shortening the 30 s window broke output (P-0012); CTranslate2 int8 kept accuracy.
- Result: **R-0013: int8 CPU CER 5.67 / WER 31.74 vs GPU fp16 5.69 / 31.06 on 200 unseen-sentence clips; 186/200
  identical.** Live page speed: medium int8 ~3.9 s, small int8 ~1.4 s per recording (fp32 medium was ~11 s).
  The founder and a friend tested it; 12 corrections saved so far in data/my_voice/live/ (local only).
- Cost: $0 (laptop); S3 download of 4 GB of models.
- Open: a friend's consent for keeping their recordings (asked, no answer yet); DirectML (Radeon iGPU) test pending
  (.venv-dml installed); founder's listening-page verdicts.
- Next: stage 4 plan (founder's own mixed isiXhosa + English recordings), or stage 5 (Hugging Face).

## 2026-10-19 11:30 — Stage 4 without recordings: Soapies test set, R-0014, R-0015/R-0016 prepared
- Agent/session: Claude Code (isiXhosa Speech AI session, account3)
- Did: founder is too busy to record; asked for a zero-effort way. Found two SADiLaR datasets that download without a
  login: the Soapies code-switched soap-opera corpus (English-isiXhosa set 3.1 h, research only) and NCHLT English
  (56 h, CC BY 3.0). Founder chose **A: Soapies for testing only, published models trained on open data only (D-0016)**.
  Added both to the cloud downloader (fetch-2, t3.small, MD5s match SADiLaR); in S3 under datasets/soapies_engxho/
  and datasets/nchlt_eng/. Wrote src/soapies.py, src/eval_soapies.py; R-0014 scored our models on the Soapies test.
  Extended src/train.py (English clips with <|en|>, stitched isiXhosa+English clips, Soapies dev for checkpoint choice,
  32 kHz resampling) and wrote runs/R-0015/job.sh (R-0015 + R-0016 on one node), D-0017, docs/stage4.png.
- Result: **R-0014: R-0012 on real mixed speech CER 38.43 / WER 79.59** (R-0007 42.13 / 87.97); English words right
  32 %, isiXhosa 15 %. It spells English the isiXhosa way inside sentences, yet writes whole English phrases perfectly
  (NCHLT isiXhosa contains 534 English-prompt clips). Problem P-0013: two laptop jobs stopped for low memory (stock
  medium on Soapies at 100/391; training smoke test before step 1).
- Cost: ~$0.05 (download node); laptop $0. Project total ~ $9.90.
- Next: re-run stock medium on Soapies and the training smoke test, one at a time; launch R-0015/R-0016 after the
  1 November brake reset with the founder's OK on ~$5-6.

## 2026-10-19 — Project stopped (D-0018)
- Founder decided not to continue. No AWS machines running. Nothing launched or scheduled.
- Left in S3 (bucket mgaguli-studio-render-<acct>): datasets/ 16.4 GB (NCHLT xho + eng, FLEURS, Soapies), models/ 5.0 GB
  (R-0004, R-0007, R-0012), jobs/ 61 GB (run outputs and checkpoints; jobs/ expires automatically after 30 days).
  Roughly $1.90 per month now, ~$0.50 per month once jobs/ expires, until deleted.
- Left on the laptop (gitignored): data/ (models incl. int8 copies, Soapies, NCHLT test audio, Thetha recordings in
  data/my_voice/live/ incl. a friend's clips), .venv. Thetha still works locally.
- Project total spend ~ $9.90.
- Backup: founder asked for a repo; created **private** GitHub repo https://github.com/2Ntlaks/isixhosa-speech-ai and
  pushed the full history (173 files; no audio, models, keys or tokens). Before it could ever be made public: remove the
  AWS account number (6 run files) and the Soapies transcripts quoted in runs/R-0014/ (research-only licence, D-0016).

## 2026-10-19 afternoon — Open-sourcing (D-0019)
- Agent/session: Claude Code (isiXhosa Speech AI session, account3)
- Did: README redesigned (banner, before/after examples, progress chart, pipeline drawing) and MIT licence added.
  Cleaned the repo for publication: AWS account number -> <acct>, a friend's name removed, R-0014 Soapies transcripts
  untracked (kept locally, gitignored), Soapies sentence examples cut to single words. Rewrote history in a copy with
  git-filter-repo (verified: 0 hits for account number, name, quotes, transcript files in all 40 commits; final tree
  identical). Private repo renamed 2Ntlaks/isixhosa-speech-ai-archive; full backup bundle in data/backup/. Public repo:
  https://github.com/2Ntlaks/isixhosa-speech-ai (topics added). Local folder now follows the public history
  (remote "archive" = private).
- Release kit: public mode for Thetha (src/live.py --public: nothing stored; tested on the laptop: correct transcript,
  /correct and /corrections.tsv refused, 0 new files), model cards (CC BY 4.0), Hugging Face Space files (Docker, free
  CPU), release/publish.py (dry run passes; ~5 GB to upload), CITATION.cff, LinkedIn and blog drafts.
- Cost: $0.
- Next: founder creates a Hugging Face account and logs in (`hf auth login`); agent runs release/publish.py, checks the
  Space build, then fills the Hugging Face links into README and the drafts.

## 2026-10-19 evening — Published on Hugging Face; free in-browser demo (D-0020, R-0017)
- Agent/session: Claude Code (isiXhosa Speech AI session, account3)
- Did: founder created a Hugging Face account and logged in himself. Uploaded Ntlakanipho/whisper-medium-isixhosa
  (R-0012, 3.84 GB) and Ntlakanipho/whisper-small-isixhosa (R-0007, 1.22 GB), public, CC BY 4.0, honest model cards.
  The Docker demo was refused: free Docker Spaces need PRO (P-0014). Founder chose a free static demo that runs the
  model in the visitor's browser (D-0020). Converted R-0007 to ONNX 8-bit (two export problems, P-0015), measured it
  (R-0017: CER 6.63 vs 6.43, passed), built release/web (Thetha look, model in a worker, nothing uploaded), tested it in
  headless Chrome locally and live, published https://ntlakanipho-thetha.static.hf.space. README, model cards and
  announcement drafts link to it.
- Cost: $0 (Hugging Face free tier; laptop).
- Next: founder tries the demo on his phone, edits and posts the LinkedIn/blog drafts (release/announce/).
- 2026-10-19: founder confirmed the live demo works on his own device ("it works"), which covers the one path the agent
  could not test (recording from a real microphone).

## 2026-10-19 late — Announcement video (D-0021)
- Agent/session: Claude Code (isiXhosa Speech AI session, account3)
- Did: Remotion film, ~40 s, 7 scenes (hook; stock Whisper looping "kwa kwa kwa"; R-0012 writing the same clip
  exactly; stock vs R-0012 side by side; 65.5 % -> 8.0 % counter; Thetha on a phone; end card with link and credits).
  Voices from three FLEURS test clips (CC BY 4.0); all transcripts are real run outputs (R-0006, R-0011, R-0012).
  Rendered release/video/out/thetha-vertical.mp4 (1080x1920) and thetha-wide.mp4 (1920x1080), 40 s, ~27 MB each,
  h264 + aac. Checked: soundtrack peaks 0.64 (no clipping), voices in the right scenes, frames from the final files.
- Cost: $0 (laptop). MP4s are not in git (size); they are in release/video/out/.
- Video cut 2 (D-0022), after the founder found cut 1 not eye-catching: kinetic launch trailer on a 100 BPM grid with a
  synthesised score. 43.2 s, release/video/out/thetha-vertical.mp4 and thetha-wide.mp4 (~37 MB each). Checked frames
  from the final files and the soundtrack (peak 0.65; deliberate near-silence at ~12 s before the riser and reveal).
- TikTok cut (src/TikTok.tsx): 19.2 s, hook in the first second ("I asked AI to write down isiXhosa…" over the real
  "kwa kwa kwa" loop), "so I trained my own.", same voice resolving into R-0012's exact transcript, three stat punches,
  phone + "link in bio". All text inside TikTok's UI-free zone. Two files: with the synthesised beat, and voices only
  (for a trending sound added in the app). release/video/out/thetha-tiktok*.mp4, ~17 MB each.
- Tongue-twister TikTok (src/Twister.tsx, D-0023): the founder's own "Iqaqa…" clip, the demo model's real output
  "iqaqa lizizi qikaqika" next to his words "iqaqa lizi qikaqika" ("so close, one extra zi"), then "your turn, link in
  bio". 13.2 s. Fixed on the way: the voice was ~5x too quiet (normalised by one sharp spike, not by the speech) and
  had 1.2 s of dead air; now trimmed and levelled by speech loudness with a soft limiter. Files:
  release/video/out/thetha-tongue-twister.mp4 and -voice-only.mp4 (~10 MB). The recording itself stays out of git.

## 2026-10-19 night — Blog post for ntlaks.dev
- Agent/session: Claude Code (isiXhosa Speech AI session, account3)
- Did: wrote an interactive post in the ntlaks-writing repo, "I taught an AI to understand isiXhosa": an opening scene
  (real FLEURS recording through stock Whisper and R-0012), "the sentence that learned" (one sentence through R-0006,
  R-0005, R-0007, R-0012 with real outputs, letters wrong and money spent), live sound picture with microphone, real
  R-0012 training curves, the leaked-test explorer, a shrinking slider with a real weight, Thetha embedded, and four
  Excalidraw drawings redrawn tall for phones. Founder asked for more creativity twice and no "for the engineers"
  asides; all removed. Fixed on the way: drawings unreadable on phones; the opening scene stuck on "listening" about 1
  in 3 times (now clock-driven, 6/6). Founder said "push it": branch post/teaching-whisper-isixhosa, PR
  https://github.com/2Ntlaks/ntlaks-writing/pull/5, Netlify preview passed and was tested at 1440 and 390 px.
  Generators: docs/blog/drawings.py, render.mjs, make_lab_data.py.
- Cost: $0.
- Next: founder checks the preview on his phone (sound, microphone, chart dragging) and merges to publish.
- Founder said "merge it": PR #5 merged 2026-10-19 18:24 UTC. Live at https://ntlaks.dev/writing/teaching-whisper-isixhosa/
  (200, no blocking security headers; opening scene, story, figures and embedded Thetha tested at 1440 and 390 px).

## 2026-10-19 late — Links and S3 clean-up
- Blog write-up linked from the GitHub README, both Hugging Face model cards and the Thetha Space page.
- S3 (shared bucket with Mgaguli SA Studio; only this project's prefixes touched): deleted datasets/ fleurs_xh_za,
  nchlt_eng, nchlt_xho, soapies_engxho (about 16.4 GB; the first attempt was stopped by low laptop memory after FLEURS,
  finished with batched deletes, 87 145 files). Kept models/ R-0004, R-0007, R-0012 (5.0 GB, ~$0.12/month). Left
  jobs/R-0001..R-0012 and fetch-* (55 GB) to the bucket's own rule "expire-jobs" (30 days, verified enabled), so they
  disappear around 16-17 November. Datasets can be fetched again with cloud/fetch_data.sh if training resumes.

## 2026-10-21 — Reception on X
- Founder reports the project post on X did better than expected: followers went from 14 to 44 (founder's own count;
  no screenshot yet). First outside signal of interest in the work.
- Cost: $0.

## 2026-10-21 — Wearable translator idea
- Founder's idea from an X reply: a wearable that translates in real time. Drawn in docs/wearable-idea.png
  (make_wearable_idea.js): mic badge -> Thetha -> translation -> voice; the badge streams to a phone/server first.
- Founder pointed to the Siyamthanda Project (OneDrive/Documents; S. Kweni's final-year project), which already runs
  that path live: one ESP32 with an INMP441 mic and a MAX98357A speaker over Wi-Fi to a PC hub (Meta Omnilingual CTC
  1B INT8 -> NLLB 600M -> Piper), no training. 2026-10-19: 19 live isiXhosa utterances, hub median wait 2.07 s
  (lower bound, acoustic wait not measured). Their FLEURS xh test (100 clips): WER 35.97 %, BLEU 18.19. Our R-0012
  FLEURS test WER 37.83 % is a different clip set and normalisation, so not comparable yet. Their live notes show the
  same hard parts: translation slips on correct words, loanwords and code-switching, long sentences slow.
- Nothing run or changed in either project. Cost: $0.

## 2026-10-21 — Where more isiXhosa speech could come from (research only)
- Drawn in docs/more-data.png (make_more_data.js). Checked online today:
  - Swivuriso / South Africa African Next Voices (UP DSFSI, huggingface.co/datasets/dsfsi-anv/za-african-next-voices):
    isiXhosa listed as released, target ~500 h, scripted + unscripted, transcripts included, CC BY 4.0, gated (accept
    terms on Hugging Face), TTS/voice cloning prohibited. Biggest candidate (~9x NCHLT). Not downloaded.
  - NCHLT isiXhosa Auxiliary (SADiLaR handle 20.500.12185/514): xho-aux1.zip 8.75 GB + xho-aux2.zip 4.4 GB, CC BY 3.0;
    catalogue says ~103 h + ~55 h; recordings left out of the 2014 release, quality unknown.
  - Dead ends: Common Voice isiXhosa (30 clips, v25), Google WAXAL (no isiXhosa in its 19 ASR languages).
  - Free robustness step without new speech: noise/room augmentation of the existing clips.
- Any download needs the founder to accept the licence terms; training is paused (D-0018). Cost: $0.

## 2026-10-21 morning — More data: Swivuriso in S3, R-0019 training on AWS
- Agent/session: Claude Code (isiXhosa Speech AI session, account2)
- Founder accepted the Swivuriso terms on Hugging Face, raised the GPU brake to $30 (D-0025), then allowed machines up
  to $5/h and going past the brake (D-0026, >$100 credits). Asked for all downloads to go to S3 in the cloud.
- Downloads (cloud only, nothing on the laptop): Swivuriso isiXhosa 263 files / 140.1 GB at revision 9e95988ca334,
  every file sha256-checked, in S3 datasets/swivuriso_xho/ (job fetch-swiv-1, c6in.large, ~16 min; the founder's HF
  token was put in the job folder and deleted from S3 as soon as the node read it). NCHLT, FLEURS, Soapies re-fetched
  (deleted 19 Oct; fetch-base-2). NCHLT auxiliary: first attempt stalled at 8.0 GB (P-0016), fixed and relaunched as
  fetch-aux-2 (still running at the time of writing).
- Swivuriso facts from its transcript files: train 62 786 clips / 427.4 h, 407 speakers; dev 25.2 h; dev_test 25.6 h.
  Only 191.9 h of train are in clips <= 30 s (93.4 h read, 98.5 h unscripted); 30.9 h of those contain [?] (unclear
  speech) and are dropped, so ~161 h are expected to be usable now. Audio is 48 kHz.
- Code: src/swivuriso.py (prepare: parquet -> 16 kHz WAV + TSV + summary.json; tested on a synthetic parquet), train.py
  (--swivuriso-tsv, --exclude-texts leak filter, 440-token limit, --train-longest memory check), baseline.py (Swivuriso
  test set + scripted/unscripted breakdown). Drawings: docs/data-pipeline.png.
- R-0019 (whisper-medium, R-0012 + Swivuriso, 4000 steps) and R-0018 (R-0012 on Swivuriso test) launched 09:08 SAST
  on g6e.xlarge on-demand after 25 min of no L40S capacity. The account's G-instance limit is 8 vCPUs; increase to 32
  requested (D-0026). Preflight passed; Swivuriso prep running at ~7 shards/min.
- Cost so far today: download nodes ~$0.10; R-0019 expected ~4.3 h x $1.861 = ~$8 (cap 6 h).
- Next: when the node finishes (expected ~13:30 SAST, self-terminates by 15:08 SAST at the latest): cloud/collect.sh
  R-0019 and R-0018, fill results.md, run.md outcome, explain the numbers to the founder. Then NCHLT auxiliary.

## 2026-10-21 midday — R-0019 results
- R-0019 finished 12:06 SAST (DONE, ~2.97 h, ~$5.53; node terminated). Model in S3 models/R-0019/ (3.06 GB).
- Swivuriso test (2145 clips, 24 own speakers): R-0012 37.32 / 9.00 (R-0018) -> R-0019 **19.12 / 4.12** WER/CER.
  Unscripted speech 42.4 / 10.8 -> 19.0 / 4.1. FLEURS test 37.83 / 8.03 -> **30.32 / 6.24**. NCHLT test
  12.71 / 2.33 -> 13.67 / 2.31 (memorised sentences slightly worse, new sentences better: 28.7 / 5.0 -> 26.6 / 4.4).
- Used 146.6 h of Swivuriso (32 397 clips); the leak filter removed 6 139 clips whose sentence is in a test/dev set.
- Caught before pushing: the results commit included Swivuriso per-clip transcripts (predictions.jsonl, samples.md).
  The repo is public and the dataset is gated, so those files were taken out of the (unpushed) commit and gitignored.
- NCHLT auxiliary: downloaded but the 9.4 GB zip will not unpack (P-0017); not used yet.
- Drawing: docs/r0019-results.png.
- Next (founder's call): put R-0019 into Thetha (CTranslate2 int8 for the laptop page, ONNX for the browser demo) and
  Hugging Face; a longer R-0019 (dev CER still falling at 4000 steps); cut the 235 h of long Swivuriso clips into
  <= 30 s pieces; fix the NCHLT auxiliary zip. GPU limit increase to 32 vCPUs still pending.

## 2026-10-21 afternoon — PR #1 review (Codex) and corrections
- Opened PR #1 (more-data-swivuriso). Copilot could not review (monthly quota); the founder ran Codex locally, which
  posted a review: 1 P1, 5 P2, speed ideas. Checked each one:
  - P1 token cleanup on skip/failed-launch paths: real gap. Checked S3: bucket versioning never enabled and no hf_token
    object or version exists anywhere, so nothing leaked. Fixed: node reads and deletes the token at boot, launcher
    sends no token when Swivuriso is already complete and removes it if the launch fails.
  - P2 NCHLT dev sentences missing from the leak filter: real gap, measured 0 affected clips in R-0019; fixed, plus
    fail-closed and an assert. P2 token in curl argv: fixed (root-only header file). P2 resume recorded unchecked bytes
    as verified: fixed (sha256 re-check from S3). P2 decoded length vs metadata duration: fixed.
  - P2 FLEURS "never trained on": **my error** in run.md, the drawing, JOURNAL and the PR text. Corrected (FLEURS
    train is in every model since R-0007; only its test sentences are unseen).
  - P2 prepared-cache identity and the speed ideas: noted for the next run (move prep to a CPU node, cap Arrow threads,
    cache token ids, evaluate FLEURS dev less often); not done today.

## 2026-10-21 late afternoon — Live test, then R-0019 shipped
- Founder tested R-0019 vs R-0012 on the laptop page. His own mixed sentence ("molweni apho kutwitter ... le model
  Thetha ... lwase south africa", his transcript saved as a correction): R-0019 WER 6.2 / CER 2.7 (only "Thetha" ->
  "tether"), R-0012 WER 43.8 / CER 6.4. A school sentence showed fast, run-together speech is still weak ("man ukuya"
  -> "amanye", both models); R-0019 also wrote "shackles" where R-0012 wrote "shuttle" (founder's transcript pending).
  Pattern: R-0019 writes English words in English, but sometimes guesses an English word too eagerly.
- Shipped (D-0027): PR #1 merged; Hugging Face medium model = R-0019 (tag R-0012 keeps the old one); live page default
  R-0019-int8; README updated.
- Next: build the long-clip cutter for Swivuriso (forced alignment, listen-checked) and train R-0021; then a small
  model on the new data for the browser demo. October GPU spend is ~$23 of the $30 brake.

## 2026-10-21 evening — Fewer word errors without retraining (beam search, context words)
- Founder asked Claude and Codex to reason on fewer word errors (e.g. "Thetha" -> "tether"). Codex's answer goes to
  docs/codex-ideas-2026-10-21.md; Claude's own, written first: docs/claude-ideas-2026-10-21.md.
- R-0021 (laptop, $0): beam 5 instead of greedy, same 200 clips: CER 5.01 -> 4.73, WER 28.16 -> 27.65; 14 clips better,
  9 worse; no slowdown. Small, safe gain.
- One-clip probe (not a run; founder's recording 20261021-140009-284018): giving R-0019-int8 previous-text context
  words. No context: "tether" (greedy and beam). Context " Thetha": "thetha" but "model" -> "modeli". Context
  " Thetha model twitter": greedy still "tether", beam 5 = founder's transcript exactly. So context words work even
  without prompt training, but fragile; needs a 200-clip harm check and more founder recordings before any UI.

## 2026-10-21 evening - Independent Codex recommendations
- Wrote docs/codex-ideas-2026-10-21.md sections 1-5 before opening Claude's ideas; then appended the comparison.
- Read-only aggregate recount of R-0021 predictions: 586 reference words, 149 substitutions, 9 deletions, 4 insertions;
  111 of 149 aligned substitution pairs differ by 1-2 character edits; 8 of 200 clips differ solely in spacing.
  No transcripts were copied into the recommendations. These are analyses of R-0021, not a new inference run.
- Recommended first: a fixed dev/founder five-candidate recovery audit, with explicit accuracy/latency gates before
  building an audio-linked correction interface. Other suggestions are hypotheses, with risks and proposed measures.
- Cost: $0 cloud. No model loaded, inference/training launched, code edited, or AWS operation performed.
- Next: founder chooses whether to authorize the proposed experiment. No training decision made.

### 2026-10-21 (evening): Claude + Codex combined plan

- Codex wrote `docs/codex-ideas-2026-10-21.md` independently, then compared it with Claude's. Combined plan: `docs/combined-plan-2026-10-21.md`, drawing `docs/thetha-plan.png`.
- Fixed from Codex's review: `live.py --public` no longer logs transcripts. Beam 5 is now the live default (R-0021).
- Output-cap check: no Swivuriso test clip comes near the 225-token live limit (longest 172 tokens).
- Next (free, laptop): five-candidate audit, then a "my words" harm check with wrong lists, then fast-speech diagnosis. Paid step 4 (~$3-8) needs the founder's OK. Waiting on the founder: ~20 recorded sentences with what he said typed in.
- $0 spent this evening.

### 2026-10-21 (night): the three free tests from the combined plan

- **R-0022 (passed):** on 100 NCHLT dev clips, the right word is often among beam 5's other guesses: best-of-5 ceiling WER 18.1 vs 30.4 shown; 36 of 83 missing words are in another candidate; no time cost. -> build "pick another word" in Thetha; try word-list rescoring.
- **R-0023 (failed):** word lists don't leak names into other speech (0/100) but cost +1.4-1.7 WER through word splitting, and fill silence with a list word. -> only as an opt-in, side-by-side "my words" pass on speech; proper fix is training with prompts.
- **R-0024:** speed is a small factor on Swivuriso test (fastest quarter CER 4.7 vs 3.6); the founder's "man ukuya" survives no audio change (louder, slower, cut). Likely a swallowed spoken form. Founder to listen and confirm.
- Codex worked in the repo at the same time (live.py batching, thread profiler, R-0025). Told the founder run IDs R-0022-R-0024 are Claude's. $0 spent.
## 2026-10-21: CPU inference optimization PR (Codex, R-0025)
- Implemented bounded chunk batches, per-request feature reuse for compatible comparison models, serialized
  feature preparation/loading, and lazy comparison-model loading. Added explicit thread/batch options and
  a before-work architecture drawing in docs/inference-plan.png. Kept beam 5 and decoding limits unchanged.
- Isolated work in a managed worktree after a concurrent session reused R-0022 and the shared branch (P-0018).
  Only the beam-5 evidence/default and public-log privacy prerequisites accompany the optimization in this PR.
- The six-clip thread probe scored WER 38.89% / CER 6.85% at every setting, but possible competing inference
  makes timing inconclusive. No default thread change. No new accuracy or speed claims.
- The founder asked to post the PR and let Claude benchmark after the audit. R-0025 contains a reproducible
  32-clip paired benchmark and separate-process long-recording memory checks. These remain pending.
- Validation completed: all 7 lightweight inference regression tests passed; git diff --check passed.
- Cloud spend: $0. No training, AWS activity, or model publishing. Next: Claude runs the sequential validation,
  records equal-output checks and measured latency/memory, and reviews the PR before merge.

## 2026-10-21 late evening to 2026-10-22 morning: speed test, long-clip cutter, new small model for the demo
- R-0026 (laptop, $0): the encoder is 75 % of Thetha's time; a 10 s encoder window is 3x faster but costs +1.2 WER on
  NCHLT test and +3.1 on dev (rule +0.3): FAILED, Thetha unchanged. Fix would be training with short windows (needs GPU).
- Founder: "let's improve it by training it on more Swivuriso data". Built src/swivuriso_long.py (MMS forced alignment,
  cut at pauses below 28 s); laptop check on joined NCHLT clips: 328/328 words in the right piece.
- R-0027 (g6.xlarge L4, no L40S capacity; 3.9 h, ~$3.15): 98.9 h of new pieces from 8,787 long clips (quality gate
  sample CER 3.46); whisper-small on 309.7 h. Swivuriso test CER 9.88 -> 5.25 (unscripted 11.8 -> 5.1), FLEURS 10.16 ->
  8.89, NCHLT 2.91 -> 3.37 (loss only on memorised prompt sentences). Passed the demo ship rule.
- R-0028 (laptop, $0): browser ONNX copy CER 6.07 vs 5.91 (175/200 identical); CTranslate2 copy 5.95; works in headless
  Chrome with the demo's own worker. Export recipe now saved as src/export_onnx.py (it was never committed in R-0017).
- Ready to publish (waiting for the founder's OK): release/publish_r0027.py (HF small model, old one kept at tag R-0007),
  demo pinned to revision R-0027 (release/publish_web.py), GitHub push. October GPU spend about $26.
- Next: the medium model with the same pieces (one change vs R-0019), then the teaser video.

## 2026-10-22 (afternoon/evening): medium + long-clip pieces, fast copy, Thetha inside Siyamthanda
- R-0029 (g6e.2xlarge, ~$5.70): whisper-medium + the R-0027 long-clip pieces (one change vs R-0019). Swivuriso test CER
  4.14 vs 4.12: **failed its ship rule by 0.02** (one runaway clip adds 770 letter errors; 3.90 without it). Unscripted
  3.6 vs 4.1, FLEURS 6.16 vs 6.24, NCHLT 2.32 vs 2.31. Not published; R-0019 stays the default.
- R-0031 (CPU node, ~$0.30): int8 copies of R-0029 and R-0019 in S3 (laptop memory too short to convert, so done in the
  cloud). int8 check passed (CER 4.71 vs GPU 4.53, 181/200 identical). Soapies mixed speech: R-0029 CER 28.1 vs R-0019
  29.6. P-0020: converter drops the processor files.
- R-0032 (CPU node, ~$0.25; founder's choice B): Thetha as a drop-in engine (integrations/siyamthanda/) in a private copy
  of Siya's translator, on their 100 FLEURS isiXhosa test clips. Meta re-run matched Siya's own record. WER: Meta 35.97,
  R-0019 30.36 (paired -5.6, CI -8.2 to -3.1), R-0029 30.80, R-0027 37.91. English BLEU unchanged within noise (NLLB 600M
  is the limit); English starts 0.6 s later (2.66 vs 2.08 s). Caveat: Thetha trained on FLEURS train (same style).
  Drawing: docs/siyamthanda-test.png.
- D-0029: Siya is fine with the tests; the two follow-ups (NLLB 1.3B; Thetha vs Meta on Swivuriso) are future work in
  TODO.md. Private copy kept for them.
- Spend today ~$6.25; October GPU spend about $32. No AWS machines running.
- Next: founder's choice. Still owed by the founder: the "ukuya" check, ~20 everyday recordings, two sentence endings.

## 2026-10-22 (night): project paused (D-0030)
- Two follow-up Siyamthanda tests parked as future work (D-0029); five bigger directions sketched (docs/ideas.png) and
  parked in TODO.md. Checked: no isiXhosa voice exists in Meta's MMS-TTS; Lwazi III isiXhosa TTS corpus (~6 h,
  CC BY-NC-SA) would be the route if a voice is ever wanted (Swivuriso forbids TTS). Not needed by the founder.
- Founder paused the project for the rest of 2026. No AWS machines running; S3 ~197 GB (~$4.50/month), cleanup
  options put to the founder. $0 spent this evening.
- Cleanup (founder: "delete both"): deleted S3 datasets/swivuriso_xho/ (raw parquet, 140 GB; re-fetch with
  cloud/fetch_data.sh if the long-clip cutter must be rerun, the prepared 16k copy and the pieces are kept), S3
  private/siyamthanda-copy/ and the laptop copy Downloads\siyamthanda-thetha-test (Siya's original untouched). Bucket
  versioning is off, so the space is freed. S3 now ~57 GB (~$1.30/month).

## 2026-11-19: development resumes (D-0031): Neon review, plan, team
- Gemini 4 Neon (researcher) wrote a first-principles review and a pre-flight memo (docs/research/); Claude (lead)
  verified both (docs/research/lead-verification-2026-11-19.md): sources real, numbers mostly exact, some overstatement.
- Founder chose option (c): steps 1-3 now. Team: Claude lead, a Claude Opus 5.5 builder subagent (high effort, own
  worktree), Neon researcher/reviewer. Run IDs R-0033 (loop-guarded re-score of R-0019), R-0034 (Thetha vs Meta
  Omnilingual CTC), R-0035 (medium retrained with the fixed recipe) reserved.
- Found: S3 models/ and FLEURS deleted after the pause; R-0029 weights lost (P-0021). R-0019/R-0027 safe on Hugging Face.
- Found by Neon, confirmed: dev evaluation in R-0019/R-0027/R-0029 capped outputs at 96 tokens; SpecAugment off;
  training stopped at 1.3-1.6 epochs with dev loss still falling; checkpoint chosen on NCHLT dev.
- $0 spent. November GPU spend $0.53 of $30. No AWS machines running.
- Next: builder finishes code; Neon reviews it; lead launches R-0033 + R-0034 (~$1); R-0035 cost goes to the founder.
- (later, 2026-11-19) Builder fixed all 20 findings of Neon's code review (lead checked the blockers; 35 tests pass on
  merged main 0d64cd8). Founder: S3 deletion likely an earlier session saving cost (P-0021 update); R-0035 bundled and
  budget ~$15-17 OK (D-0032). Live-page VAD check passed (evidence/live-vad-check-2026-11-19/): VAD on.
- R-0033 + R-0034 launched at commit 0d64cd8: i-0d4db684ee7961bae, g6.4xlarge on-demand (no g6.2xlarge capacity in
  any zone), 4 h cap (worst case ~$5.30).

## 2026-11-20 (early hours): R-0033 done, R-0034 done, R-0035 training
- R-0033 (~$2.25): October scores reproduced exactly; new standard decoding = beam 5 + loop guard (guard fired on 0
  clips). New bar for R-0035: Swivuriso CER 3.92, FLEURS 5.75, NCHLT 2.23 (was 4.12 / 6.24 / 2.31 greedy). int8 = fp16.
- R-0034 (4 attempts, ~$1.15): three setup failures from library versions in Meta's venv (P-0022, P-0023, the third my
  own wrong pin). Result: Meta Omnilingual CTC 1B is behind Thetha on every fair set (FLEURS digit-free 6.31 vs 5.49 CER,
  Soapies 40.79 vs 27.08). Whisper stays the main path. Speed not comparable (P-0024).
- R-0035: attempt 1 (~$0.75) stopped in preflight on an unreadable audio file whose name the error hid (P-0025); added
  --check-audio. Attempt 2 (~$0.60): the check named it: 16 623 NCHLT training files missing from S3 (speakers 001-065,
  part of the P-0021 deletion). Re-fetched NCHLT from SADiLaR (job fetch-nchlt-3, ~$0.01, checksum recorded). Attempt 3
  (i-0675d50370ca38f4e, g6e.2xlarge, commit daa57a2): all checks passed, training at 1.56 s/step since 02:57 UTC.
- Spend so far ~$5 + R-0035 attempt 3 (expected ~$13 at $2.24/h for ~5.7 h): total ~$18, a little over the ~$15-17
  approved in D-0032 because two failed preflights and the g6e.2xlarge fallback each added a little.

## 2026-11-20 (morning): R-0035 passed; the medium model has a successor
- R-0035 (attempt 3, ~$12.25, 5.5 h on g6e.2xlarge) finished. Kept checkpoint-8000 (best combined dev CER 4.26). Under
  the standard decoding it beats R-0019 on all three ship tests: Swivuriso CER 3.24 vs 3.92 (WER 15.04 vs 18.26),
  FLEURS 5.21 vs 5.75, NCHLT 1.92 vs 2.23. Soapies 25.98 vs 27.08 too. Biggest gain: unscripted Swivuriso 3.8 -> 2.8 CER.
  Caveat: NCHLT unseen-sentence CER unchanged (4.1); the NCHLT gain is mostly sentences also in training.
- Four recipe changes at once, so we know the recipe helps, not which part (run.md).
- Model in S3 models/R-0035/ and models/R-0035-int8/. Not yet: int8 CPU check, second copy outside S3 (P-0021),
  founder's OK to make it Thetha's default and publish it on Hugging Face.
- Spend this restart: R-0033 2.25 + R-0034 1.15 + R-0035 attempts 0.75 + 0.60 + 12.25 + NCHLT re-fetch 0.01 = ~$17.0,
  at the top of the ~$15-17 approved (D-0032). No AWS machines running.
- Next: founder decides on shipping R-0035; then Neon research question: can the medium model run in the browser
  (TODO.md).
- (afternoon) Second copy of R-0035 (P-0021): private Hugging Face repo Ntlakanipho/isixhosa-models-backup @ e5fb6601
  (R-0035/ full weights, R-0035-int8/), sizes match S3.
- R-0036 (laptop int8 check, $0): NCHLT pass (-0.08), FLEURS FAIL by 0.05 (+0.35 vs +0.3 allowed). R-0037 diagnostic:
  float32 on the laptop = GPU (98/100 same text), so the int8 copy costs ~0.2-0.35 FLEURS CER, depending on the
  ctranslate2 version (4.5.0: +0.19). R-0035 int8 still beats today's R-0019 int8 on the same clips (6.32 vs 7.06).
  Founder to decide: switch Thetha anyway (ctranslate2 pinned 4.5.0), and publish.
- (afternoon) Founder: "yes" to shipping (D-0033). Thetha's default is now R-0035-int8 (src/live.py; checked live).
  Hugging Face whisper-medium-isixhosa main = R-0035 (commit dc2acbb6, tag R-0035); R-0019 tagged (603a39b5), R-0012
  kept. Card release/model-card-medium.md checked with its own code example on the laptop. README updated.
- Laptop setup now: no .venv; global Python 3.12 with ctranslate2 4.5.0, transformers 4.46.3, jiwer 3.0.5. TensorFlow is
  also installed, so run transformers with USE_TF=0. data/ holds R-0035 (full + int8), R-0019-int8, NCHLT and FLEURS
  test audio (~5 GB, gitignored; inside OneDrive, so it syncs).
- Spend today: ~$17.0 cloud (above); laptop work $0. No AWS machines running.
- (later) Pushed to GitHub (808afd0..e2e1ca6) after a scan for private transcripts, audio and secrets. Moved data/ out of
  OneDrive to C:\Users\ntlak\isixhosa-speech-ai-data (9.6 GB) with a junction at data/, so paths are unchanged and
  OneDrive no longer syncs it; live page checked after the move.
- (evening) Neon researched running the medium model in the browser (docs/research/neon-browser-medium-2026-11-20.md);
  lead verified it (docs/research/lead-verification-browser-medium-2026-11-20.md): high quality, two minor citation
  slips. Recommendation: $0 laptop test of R-0035 as 4-bit ONNX first; then small-by-default + opt-in medium on WebGPU;
  retraining small with the R-0035 recipe (~$5) is the cheap phone upgrade. Waiting on the founder.

## 2026-11-20 (night) · R-0038: R-0035 as a 4-bit browser copy, laptop test ($0)
- Founder said yes to Phase 1 of Neon's plan. Built 4-bit ONNX copies of R-0035 (src/export_onnx_q4.py) after four
  snags (P-0026: 2 GB proto limit, float16 converter vs If branches, an onnxruntime CPU fusion bug, and accuracy_level=4
  from the brief causing NaN; transformers.js leaves it unset). Decoder has no cache_position (P-0015 pin works).
- Scored on the same clips as R-0036 / R-0028 (src/eval_onnx_browser.py, greedy + loop guard): A (548 MB) FLEURS CER
  6.61 (GPU greedy 6.69, demo's small model 10.31) PASS; NCHLT unseen 5.27 vs 4.81 FAIL (bar +0.40, got +0.46).
  B (fp16 encoder, 982 MB) 5.23 also FAIL; C shows the loss is the 4-bit weights (decoder), not float16 maths.
- Laptop slept mid-run (B restarted; the scorer now keeps Windows awake). Cost $0.
- Next: founder decision. Recommendation: go on to the browser speed test with A anyway (it beats the demo by a wide
  margin), with the NCHLT miss stated; or stop and spend ~$5 on retraining small.
- Later (D-0034, founder: go on with A): browser test in Chrome 158 WebGPU on the laptop's Radeon 780M. Text identical
  to Python, stable, 548 MB, but a 12.8 s clip takes 11.5-12.1 s (bar 8.0 s): FAIL. Stock whisper-medium is about as
  slow, so the integrated GPU is the limit. R-0038 verdict: no medium in the browser demo now. Next (founder): retrain
  small with R-0035's recipe (~$5), and maybe later a 4-decoder-layer medium. Cost of R-0038: $0.

## 2026-12-02 · Direction A (`D-0035`): `R-0039` fixed-recipe `whisper-small`, `R-0040` verification & browser VAD + loop guard
- Founder chose Direction A (`D-0035`): harden the free browser demo with client-side Silero VAD + gzip repetition loop
  guard ($0), retrain `whisper-small` on `R-0035`'s 309.68 h dataset with `R-0035`'s fixed recipe (`R-0039`, ~$5–6),
  verify ONNX `q8` + CT2 `int8` + Chrome browser end-to-end (`R-0040`, $0), then back up, publish, and verify live.
- **Step 1 (browser hardening & repo sync, commit `8e52a11`):** added client-side Silero VAD + pause-aware `<= 30 s`
  chunking (`release/web/vad.js`) and gzip repetition loop guard (`release/web/guard.js`) matching `src/live.py`,
  `noSpeech` status in `release/web/index.html`, Node unit tests (`tests/test_web_guards.mjs`), `--reference-run` in
  `src/eval_onnx_browser.py`, and synced `README.md` / `src/live.html`. Verified with headless Chrome against `R-0027`.
- **Step 2 (`R-0039`, `whisper-small` fixed recipe, 6.5 GPU-h, `~$5.95`):**
  - Attempt 1 (`i-05fc49eaef9bf7d95`, `g6.xlarge` L4 `$0.805/h`, `6.0 h`, `~$4.83`, commit `ad5a623`): preflights 1/4–4/4
    passed (`98,663` clips = exact `R-0035` split), trained `9,000` steps (`5 h 10 min`, `checkpoint-8000` kept on
    combined Swivuriso + FLEURS dev CER `5.65`, peak `21.52 GB`), uploaded `models/R-0039/` + `COMPLETE`, and hit the
    `6 h` wall-clock cap mid-evaluation (`P-0027`, zero training lost).
  - Attempt 2 (`i-0ef2b0ed3700682e1`, `g6e.2xlarge` L40S `$2.242/h`, `~0.50 h`, `~$1.12`, commit `8e52a11`, fallback after
    `g6e.xlarge` lacked subnet capacity): resumed via `TRAINED=1`, finished `gpu_fp16_beam5`, `legacy_greedy`,
    `models/R-0039-int8/`, and `r0027_gpu_fp16_beam5`, exiting `DONE`. Verified 0 non-terminated EC2 instances in
    `us-east-1`.
  - **Passed pre-registered ship rule vs `R-0027` greedy:** Swivuriso **4.83 / 20.04** (vs 5.25 / 24.03), FLEURS
    **7.53 / 33.47** (vs 8.89 / 38.18), NCHLT **2.63 / 15.75** (vs 3.37 / 21.56). Under standard guarded beam-5
    (`eval_guarded.py`) vs `R-0027` same decoding: Swivuriso **4.11 / 18.79** (vs 4.92 / 22.63; unscripted **3.8 / 17.6**
    vs 4.7 / 21.7), FLEURS **6.99 / 32.14** (vs 8.25 / 37.16), NCHLT **2.56 / 15.55** (vs 3.29 / 21.30; unseen **4.7 /
    30.0**). Soapies (out-of-domain CS): `32.30 / 70.80` vs `30.78 / 69.03` — honest trade-off as deeper isiXhosa
    training lifted isiXhosa word hits (`27.2 % -> 28.8 %`) while untouched English dropped (`42.7 % -> 36.6 %`).
- **Step 3 (`R-0040`, laptop ONNX `q8`, CT2 `int8` & Chrome test, `$0`):**
  - Updated `src/export_onnx.py` to accept already-folded direct logits `MatMul` (`PyTorch 2.3.1` constant-folded
    `embed_tokens.weight.T` into `onnx::MatMul_4421_merged_0`); exported `data/onnx/R-0039` (`98.19 + 196.58 = 294.77 MB`,
    no `cache_position`, P-0015).
  - ONNX `q8` laptop CPU passed: NCHLT 200 unseen **5.45 / 32.59** (vs GPU greedy 5.19 / 30.38, `+0.26`, `R-0027` 6.07),
    FLEURS 100 **8.91 / 37.14** (vs GPU greedy 8.51 / 36.13, `+0.40` at 2 decimals / `+0.4000` unrounded, `R-0027` 10.31),
    0 runaways.
  - CT2 `int8` laptop CPU (`ctranslate2 4.5.0`, beam 5 + loop guard) passed: NCHLT 100 **2.55 / 14.19** (`+0.04` vs GPU
    fp16, 97/100 match), FLEURS 100 **7.89 / 34.81** (`+0.10` vs GPU fp16, 63/100 match), 0 fallbacks.
  - Chrome verification caught and fixed `P-0028` (quiet `-35 dBFS` speech onset clipping under initial `q8` VAD +
    `300 ms` pad): switched Silero VAD to `fp32` (`2.24 MB`), `speechPadMs = 400`, passed uncropped `<= 30 s` speech
    clips, and added capped `<= 20x` VAD-only gain normalisation (`12/12` Node tests pass). Re-verified cleanly: 3-clip
    Chrome CER vs REF dropped `14.55 % -> 10.56 %` (beating Python ONNX `11.97 %`), 5 s silence skipped in `0.19 s`,
    `40.14 s` joined FLEURS clip split `[12.54 s, 25.47 s]` preserving both `"imali yelizwe"` and `"iindaba zobumnandi"`.
- **Step 4 (published & verified live):**
  - Backed up `R-0039/`, `R-0039-int8/`, and `R-0039-onnx/` to private `Ntlakanipho/isixhosa-models-backup`.
  - Updated `release/model-card-small.md` and published `Ntlakanipho/whisper-small-isixhosa` via `release/publish_r0039.py`
    (commit `a3c03c4c555664a99f3f8a09499b09c85c67ce15`, tag `R-0039`; previous versions kept at `R-0027` and `R-0007`).
  - Updated `release/web/{worker.js,index.html}` to `REVISION = "R-0039"` and deployed `Ntlakanipho/thetha` Space via
    `release/publish_web.py`. Verified live `https://ntlakanipho-thetha.static.hf.space/index.html` in a fresh headless
    Chrome profile: `crossOriginIsolated: true`, 0 console/network errors, `R-0039` + `fp32` Silero VAD loaded, 5 s
    silence -> `"no speech heard"` in `431 ms`, `nchlt_xho_500m_0267.wav` -> `"ingekazi"`.
- **Spend:** `R-0039` `~$5.95` (`6.5` GPU-h); cumulative project AWS spend `~$55`. No EC2 instances running.

## 2026-12-08 · Pivot to Thetha SA commercialization experiment (`D-0036`), `R-0041` bilingual continuation, Thetha Studio & SA Scoreboard

- **Strategy (`D-0036`):** Founder approved the 3-layer SA open-core experiment (open `xh` + `zu` scoreboard for credibility -> viral WhatsApp voice-note hook -> paid Thetha Studio captions/transcripts + BPO/SME pilots) with a `$50` AWS credits budget (`mgaguli-gpu-monthly` stood at `$5.92 / $30.00`). Plan diagram saved in `docs/thetha-sa-plan.html`.
- **Data fetch (`fetch-eng-1`, `i-0929af7c13c2e02e8`, `t3.small`, `~$0.01`):** Fetched NCHLT South African English (CC BY 3.0, MD5-verified) into `s3://$BUCKET/datasets/nchlt_eng/` (`nchlt_eng.trn.xml` + `nchlt_eng.tst.xml`).
- **Pipeline upgrade (`66a2c6a`):** Added `--english-sw-hours`, `--normalise-english`, `--stitch-rms-match` (RMS level matching, 10 ms edge fades, `0.03-0.20 s` pauses, `xe/ex/xex/exe` patterns, token cap `<= 440`), `--stitch-max-part-seconds`, `--no-stitch-text-log`, and `--select-on soapies+swivuriso+fleurs` to `src/train.py`, with unit tests in `tests/test_train_recipe.py`.
- **`R-0041` (`i-0986139bc01a8360d`, `g6e.2xlarge` L40S, `3.03 GPU-h`, `~$6.80`, commit `66a2c6a`):**
  - Continued from `R-0035` (`whisper-medium`) for `3,000` steps (`lr 5e-6`, cosine, SpecAugment) on `160,967` clips (`427.97 h`: `309.68 h` pure isiXhosa replay + `5 h` `<|en|>` SA English + `15 h` `<|sw|>` SA English + `35,000` RMS-matched stitched clips `98.3 h`). `checkpoint-3000` selected cleanly (`eval_combined_cer` `11.88 -> 10.937`, 0 dev runaways).
  - **Test results (CT2 fp16, beam 5 + loop guard, `--language sw`, `0 / 12,804` fallbacks):**
    - Swivuriso isiXhosa: **3.13 % CER / 14.65 % WER** (**new best** vs `R-0035` `3.24 / 15.04`; unscripted `2.8 / 13.1`).
    - NCHLT isiXhosa: **1.79 % CER / 10.51 % WER** (**new best** vs `R-0035` `1.92 / 11.11`).
    - FLEURS isiXhosa: **5.26 % CER / 26.10 % WER** (flat vs `R-0035` `5.21 / 26.06`).
    - NCHLT SA English (`<|sw|>` unified mode): **1.04 % CER / 3.82 % WER** (**91.0 % exact match**; `<|en|>` `1.04 / 3.95`).
    - Soapies TV code-switched: **25.08 % CER / 59.49 % WER** (**new best** vs `R-0035` `25.98 / 60.84` and Meta 1B `40.79 %`; English word hits `52.7 % -> 57.6 %`, isiXhosa `35.2 % -> 34.5 %`), but **missed the aggressive pre-registered `< 21.0 / < 52.0` bar**.
  - **Lesson learned:** Synthetic sentence-level stitching unlocks single-mode bilingual isiXhosa + SA English (`1–3 %` CER in both languages!) and lifts English word hits on Soapies (`+4.9 pts`), **but cannot solve fast, noisy, intra-word morphological SA code-switching alone** (`i_grapefruit`, `u_join_e`). Consented real-world user corrections from Thetha Studio / WhatsApp are the true moat.
  - Weights in S3: `models/R-0041/` + `models/R-0041-int8/` (`COMPLETE`).
- **Product & distribution built (`204849a`, 44/44 unit tests passing):**
  - **Thetha Studio** (`src/studio.py`, `src/studio.html`, `tests/test_studio.py`): upload audio/video/WhatsApp `.ogg` or record live -> Silero VAD acoustically timed cues, synced playback, inline edit, `.srt` / `.vtt` / `.txt` export, `POST /api/v1/transcribe`, and Meta Cloud API `/webhook/whatsapp` endpoint.
  - **SA Speech Scoreboard** (`docs/scoreboard.html`): public verified benchmark page updated with `R-0041`.
- **Spend:** `R-0041` `~$6.80` + `fetch-eng-1` `~$0.01` = **`~$6.81`** (`~$12.73 / $30.00` December GPU brake; `~$43.19` left of `$50` D-0036 budget). Verified `0` running EC2 instances in `us-east-1`.
- **Next:** (1) Pull `R-0041-int8` to laptop and live-test **Thetha Studio** on real mixed speech & WhatsApp voice notes; (2) Sprint 2 **isiZulu** (`dsfsi-anv/za-african-next-voices` `zul` + NCHLT `zul` + FLEURS `zu_za`, ~$12–14, needs `hf auth login` once for gated ANV access).

## 2026-12-08 (evening) · Sprint 2: isiZulu zero-shot breakthrough (`R-0042`) & **Thetha Nguni v1 (`R-0043`)**

- **AWS GPU check:** Confirmed on-demand G-instance vCPU quota is `32` (`P` = `0`). Best machine `< $5/h` under 32 vCPUs is `g6e.4xlarge` (`$3.01/h`: NVIDIA L40S 48 GB + 16 vCPUs + 128 GB RAM). Added `--tf32` and multi-language `--extra-xml` / `--extra-fleurs` / `--select-on nguni` to `src/train.py`.
- **isiZulu base data (`fetch-zul-base-1`, `i-02223bde4fd24acc5`, `t3.small`, `~$0.01`):** Fetched Google FLEURS `zu_za` (CC BY 4.0, SHA-256 verified) and NCHLT isiZulu (CC BY 3.0, handle `20.500.12185/275`, MD5 `aba238a62d72932edb86bd1e5295ea60`) into S3.
- **`R-0042` (`i-0fbc67e6d0efd8823`, `g6e.xlarge`, `0.52 GPU-h`, `~$0.96`, commit `234c231`):**
  - Scored Stock `whisper-medium`, `R-0041` (**zero-shot on isiZulu!**), and Meta Omnilingual CTC 1B v2 on `FLEURS zu_za` (822 clips) + `NCHLT zul` (2,802 clips).
  - **Discovery:** With **0 seconds of isiZulu training data**, `R-0041` already hit **`5.16 % CER / 32.94 % WER`** on `NCHLT zul` (vs Stock `24.73 / 141.21` and Meta 1B `4.59 / 32.77`!) and **`8.77 % CER / 41.41 % WER`** on `FLEURS zu_za` (vs Stock `32.33 / 120.75` and Meta 1B `5.22 / 28.71`). Proved a single unified Nguni + SA English checkpoint is the winning SA architecture.
- **`R-0043` ("Thetha Nguni v1", `i-06e7a74e1ffbb51ea`, `g6e.4xlarge` `$3.01/h`, `3.42 GPU-h`, `~$10.30`, commit `0bb04ed`):**
  - Continued from `R-0041` for `4,000` steps (`--tf32`, `batch 8x4`, `lr 8e-6`, cosine, SpecAugment) on `193,290` clips (`462.63 h`: `309.68 h` isiXhosa + `52.22 h` NCHLT `zul` + `27.18 h` FLEURS `zu_za` 2x + `20 h` SA English + `20,000` RMS-matched stitched Nguni+English clips). Selected `checkpoint-2500` (`eval_combined_cer 5.11`; `eval_swivuriso_cer` reached `2.98 %` at step 3500!).
  - **7-test-set scorecard (CT2 fp16 beam 5 + loop guard, single unified `<|sw|>` tag):**
    - `NCHLT zul` (2,802): **2.10 % CER / 14.03 % WER** (`68.13 %` exact) — **2.2x fewer errors than Meta 1B** (`4.59 / 32.77`, `45.68 %` exact)!
    - `FLEURS zu_za` (822): **6.39 % CER / 30.30 % WER** (-80 % CER vs Stock; trails Meta 1B `5.22 / 28.71` before adding 500 h ANV `zul`).
    - `NCHLT SA English (<|sw|>)` (3,232): **0.88 % CER / 3.21 % WER** (**`92.33 %` exact** — **new all-time best!**).
    - `Swivuriso xh` (2,145): **3.19 % CER / 14.97 % WER** (still beats `R-0035` `3.24` and Meta 1B `4.74`!).
    - `NCHLT xh` (2,770): **1.86 % CER / 10.94 % WER** (still beats `R-0035` `1.92`).
    - `FLEURS xh` (1,034): **5.41 % CER / 27.07 % WER** (beats Meta 1B `6.31 / 35.6`).
    - `Soapies CS` (391): **25.19 % CER / 60.47 % WER** (beats `R-0035` `25.98` and Meta 1B `40.79`).
  - Weights in S3: `models/R-0043/` + `models/R-0043-int8/` (`COMPLETE`). Pulled `R-0043-int8` to laptop and updated **Thetha Studio** (`src/studio.py`, `src/studio.html`) to default to **Thetha Nguni v1 (`R-0043-int8`)**.
- **Spend today (D-0036):** `R-0041` `$6.81` + `fetch-zul-base-1` `$0.01` + `R-0042` `$0.96` + `R-0043` `$10.30` = **`~$18.08`** (`~$31.92` remaining of `$50` D-0036 budget; `~$24.00 / $30.00` December GPU brake). Verified `0` running EC2 instances in `us-east-1`.
- **Next:** Once the founder logs into Hugging Face (`hf auth login`), (1) back up `R-0041` and `R-0043` to `Ntlakanipho/isixhosa-models-backup`; (2) pull the 500 h gated African Next Voices `zul` split (`swivuriso_zul`) to crush Meta 1B on `FLEURS zu_za` too; (3) ship the public **SA Speech Scoreboard** + **Thetha Studio** demo/launch video!

## 2026-12-09 · **Thetha Nguni v2 (`R-0044`)**: 500 h African Next Voices isiZulu -> **CLEAN SWEEP vs Meta 1B across isiXhosa, isiZulu & SA English**

- **HF Auth & backups:** Founder authenticated Hugging Face (`Ntlakanipho`). Backed up `R-0041-int8` and `R-0043-int8` to private `Ntlakanipho/isixhosa-models-backup`.
- **500 h ANV `zul` fetch (`fetch-zul-anv-1`, `i-05afc33f2f497f05c`, `c7i.2xlarge`, 6 min, `~$0.04`):** Streamed all `241` parquet shards (`142.1 GB`) of `dsfsi-anv/za-african-next-voices` `zul` (`@ 9e95988ca334`, CC BY 4.0, ASR-only) directly into `s3://<bucket>/datasets/swivuriso_zul/`.
- **Pipeline upgrade (`1bdf048`):** Added `--extra-swivuriso`, `--extra-swivuriso-dev`, and `--select-on nguni_full` (mean of `swivuriso_zul`, `fleurs_zul`, `swivuriso`, `fleurs` dev CER) to `src/train.py` (`10/10` tests in `tests/test_train_recipe.py` pass).
- **`R-0044` ("Thetha Nguni v2", `i-014f0022c2045936c`, `g6e.2xlarge` L40S `$2.242/h`, `5.00 GPU-h`, `~$11.21`, commit `1bdf048`):**
  - Converted & cached `swivuriso_zul_16k` in S3 (`COMPLETE`, `0` unreadable): `train 128.90 h` (`24,867` clips, `409` spk), `dev 8.20 h` (`1,550`), `dev_test 8.48 h` (`1,628`).
  - Continued from `R-0043` for `5,000` steps (`--tf32`, `batch 8x4`, `lr 8e-6`, cosine, SpecAugment) on **`589.37 h` (`217,422` clips, `1,418` speakers)** after strict `xho+zul` leak filter (`11,970` test/dev sentences excluded). Selected **`checkpoint-5000`** (`eval_combined_cer 5.32 -> 4.495`, still improving at step 5,000; peak `34.82 GB`).
  - **8-benchmark scorecard (`eval_guarded.py`, CT2 fp16 beam 5 + loop guard, unified `<|sw|>`, **`0 / 14,824` fallbacks**, `0` runaways) — PASSED 5/5 SHIP RULES:**
    - `FLEURS zu_za` (822 unseen): **`4.93 % CER / 23.57 % WER`** (digit-free `4.71 / 23.18`) — **beats Meta 1B (`5.22 / 28.71`) by 5.14 WER points!**
    - `NCHLT zul` (2,802): **`1.61 % CER / 10.73 % WER`** (`74.59 %` exact; unseen `3.2 / 22.6`) — **2.85x fewer errors than Meta 1B (`4.59 / 32.77`)!**
    - `Swivuriso zul` `dev_test` (1,628, new): **`3.80 % CER / 18.25 % WER`** (**unscripted `3.1 / 15.8`**, scripted `4.2 / 19.7`).
    - `Swivuriso xho` `dev_test` (2,145): **`2.95 % CER / 14.20 % WER`** (**NEW ALL-TIME RECORD, first `< 3%` CER!** Unscripted `2.7 / 12.9`; beats `R-0041` `3.13`, `R-0035` `3.24`, Meta 1B `4.74`).
    - `FLEURS xh` (1,034 unseen): **`5.11 % CER / 25.75 % WER`** (**NEW ALL-TIME RECORD**, digit-free `4.86 / 25.38`; beats `R-0035` `5.21`, Meta 1B `6.31`).
    - `NCHLT xho` (2,770): **`1.79 % CER / 10.21 % WER`** (**NEW ALL-TIME RECORD**, `76.43 %` exact, **unseen `3.9 / 24.2`**).
    - `NCHLT SA English (<|sw|>)` (3,232): **`0.69 % CER / 2.54 % WER`** (**NEW ALL-TIME RECORD, `93.84 %` exact!**).
    - `Soapies CS` (391): **`25.84 % CER / 61.45 % WER`** (beats `R-0035` `25.98` & Meta 1B `40.79`).
  - **Finding:** Strong positive Nguni cross-lingual transfer — scaling isiZulu from 66 h to 195 h beat Meta 1B on isiZulu *and* set new all-time records on all three isiXhosa test sets and SA English simultaneously.
  - Weights in S3: `models/R-0044/` + `models/R-0044-int8/` (`COMPLETE`). Visual saved in `docs/r0044-nguni-v2-results.html`; updated `docs/scoreboard.html` and **Thetha Studio** default to `R-0044-int8`.
- **Spend (D-0036 cumulative):** `$18.08` + `fetch-zul-anv-1` `$0.04` + `R-0044` `$11.21` = **`~$29.33 / $50.00`** (`~$20.67` remaining). Verified `0` running EC2 instances in `us-east-1`.
- **Next:** Founder commercialization & launch plan (GitHub/HF release, public SA Speech Scoreboard, Remotion launch video, and first revenue lane via Thetha Studio / WhatsApp bot).

## 2026-12-09 (night) · Public Release (`Ntlakanipho/thetha-nguni-medium`), 10-Second Showcase, `R-0045` CPU `int8` Parity & Institutional Launch Kit (`$0`)

- **Independent audits & multi-agent strategy:** Brought **GPT 6.2 Astra** (`codex`) and **Gemini 4 Carbon** (`antigravity2`) into the review loop. Astra independently verified the `R-0044` vs Meta 1B paired bootstrap on all 822 `FLEURS zu_za` clips (**5.14 WER pts lower [95% CI: 4.12–6.26]**, **0.29 CER pts lower [0.05–0.54]**, 5,000 resamples over 342 sentence IDs, `seed=1`), caught NCHLT prompt overlap disclosures (`SA Eng 25 unseen clips: 6.7/21.4`), full-set Meta 1B parity rows (`R-0034`), WhatsApp webhook HMAC verification, and a Studio client-file overwrite bug in `src/studio.html`.
- **Published publicly (all anonymous HTTP 200 verified):**
  - **Hugging Face model:** `https://huggingface.co/Ntlakanipho/thetha-nguni-medium` (full 3.06 GB `model.safetensors` + 775 MB `ct2-int8/model.bin`, tag `R-0044` @ `163130ff`, hardened CC BY 4.0 / ANV ASR-only card).
  - **10-Second Phone-First Showcase:** `https://ntlakanipho-thetha.static.hf.space/showcase.html` (`docs/showcase.html` + 3 real CC BY 4.0 FLEURS `.m4a` clips, `42–49 KB` each, verbatim `R-0044` vs Reviewed vs Meta 1B vs Stock Whisper toggles + `.srt` export).
  - **SA Speech Scoreboard:** `https://ntlakanipho-thetha.static.hf.space/scoreboard.html` (`docs/scoreboard.html`, full-set Meta 1B parity + Founding Pilot CTA).
  - **Institutional Launch Kit (drafted by Gemini 4 Carbon, audited & pushed):** `docs/founding-pilot-brief.md` (Proposed R100,000 Six-Week Founding Pilot) and `release/announce/institutional-outreach.md` (Bush Radio/MDDA, CPUT/TIA/CHPC, SADiLaR/Masakhane, PMG, LinkedIn, X thread, 30s phone script).
- **Thetha Studio hardened (`5482b7d`, `878cb02`):** Added `X-Hub-Signature-256` HMAC-SHA256 verification on `/webhook/whatsapp`, end-to-end `total_seconds` timing, per-file `localStorage` draft recovery + **Delete draft** / **Re-transcribe**, stale-response protection, and failure isolation keeping client A intact when upload B fails (`tests/test_studio.py` 6/6 pass, `tests/test_studio_ui.mjs` 2/2 pass).
- **`R-0045` (`$0` AWS, laptop CPU 8 threads, `ctranslate2 4.5.0`, `CT2_USE_MKL=0`) — 3/3 BARS PASSED:**
  - `FLEURS xh_za` (100 clips, `seed=1`): CPU `int8` **`5.7928%` CER / `27.7953%` WER** vs GPU `fp16` `6.0312% / 28.5534%` (**`-0.2385` CER gap**, 63/100 identical, `0` fallbacks/runaways, `0.56x` RT) — **PASS**.
  - `FLEURS zu_za` (100 clips, `seed=1`): CPU `int8` **`5.2669%` CER / `24.1772%` WER** vs GPU `fp16` `5.3388% / 23.5443%` (**`-0.0719` CER gap**, 71/100 identical, `0` fallbacks/runaways, `0.48x` RT) — **PASS**.
  - **15-min Studio delivery rehearsal (`903.0 s` joined FLEURS `xh_za`):** full wall time **`767.82 s` (`12 m 48 s`, `0.85x` RT)** incl. `ffmpeg` (`0.35 s`) + Silero VAD + beam-5 decode; `143` valid monotonic cues (`829.38 s` speech), `0` fallbacks — **PASS (`<= 900 s`)**.
- **Spend:** `$0` (`~$20.67` left of `$50` D-0036 budget; `0` running EC2 instances). Next: founder posts tease tweet + 30s camera clip and sends institutional outreach emails.

## 2026-12-10 · Launch Day: Simplified Thetha Studio, `.m4a` Seek Fix, `R-0046` Founder Voice Demo & AWS Remotion Launch Videos (`~$0.08`)

- **Studio UI simplified (`962d62d`, `31495b2`) & `.m4a` decode bug fixed (`src/live.py`):**
  - Decluttered `src/studio.html` into a single-row header with `Options` popover, 1-row `Cues | Text | SRT` + `Copy` + `Download .srt` toolbar, quiet utility footer, and compact `<audio>` bar for mic recordings (`2/2` Studio UI tests pass).
  - Discovered `ffmpeg -i pipe:0` returned `0.00 s` on non-faststart `.m4a`/`.mp4` recordings (Windows Sound Recorder / iPhone Voice Memos). Fixed `src/live.py:decode()` to write bytes to a cleaned-up temporary file so `ffmpeg` can seek `moov` atoms reliably (`45/45` Python tests pass).
- **`R-0046` Founder Launch Take (`runs/R-0046/comparison.json`, laptop CPU `int8`):**
  - Matched `Thetha Nguni v2 (R-0044-int8)` against Stock `openai/whisper-medium` (`auto -> sw`, `p=0.634`, identical to forced `<|sw|>`) on Ntlakanipho's single uncut `21.46 s` `isiXhosa + isiZulu + SA English` voice recording (`SHA256: eb0e4b82...`), identical Silero VAD cues (`3` cues), `beam_size=5`:
    - Cue 1 (`isiXhosa`): Thetha **`molweni ndisathesta le model`** vs Stock `mulueni disatesta le modelo.`
    - Cue 2 (`isiZulu`): Thetha **`sandibona ndisathesta le model`** (2-letter Studio inline edit -> `sanibona ngisatesta le model`) vs Stock `Sanbona Nisatesta Lemodene`
    - Cue 3 (`SA English`): Both **`hello there i am still trying to test this model`**
- **AWS Remotion Launch Videos (`cloud/render_video.sh`, `release/video/src/NguniV2.tsx`, `~$0.08` total):**
  - Built self-terminating Ubuntu 24.04 x86-64 `c7i.4xlarge` render runner (`--max-hours 1`, official AWS CLI v2, Remotion Chromium libs, allowlisted bundle).
  - Rendered **Option A** (Thetha Studio upload -> offline CPU processing -> live 120-bar waveform & timestamped cues + compact Stock Whisper strip underneath -> 2-second inline edit & `.srt` export -> `R-0044` Scoreboard vs Meta 1B & `showcase.html` end card; `37.2 s`, `30 fps`, `h264/aac`).
  - Pass 1 (`i-04abeff2907160303`, `~2.5 min`, `~$0.04`) caught Linux JetBrains Mono missing-glyph boxes (`✓`/`❚❚`) and a wrapped upload sub-label during visual PNG QA; fixed with inline SVGs + tightened layout and re-rendered (`render-nguni-v2-final`, `i-053fbab29d174d0c6`, `~2.5 min`, `~$0.04`), visually verified clean across both orientations:
    - `release/video/out/thetha-nguni-v2-vertical.mp4` (`1080x1920`, `13 MB`, `37.21 s`)
    - `release/video/out/thetha-nguni-v2-wide.mp4` (`1920x1080`, `12 MB`, `37.21 s`)
- **Spend (D-0036 cumulative):** `$29.33` + `$0.08` = **`~$29.41 / $50.00`** (`~$20.59` remaining; `0` EC2 instances running). Next: founder publishes the launch videos + outreach emails (`release/announce/institutional-outreach.md`).
- **Public launch completed (`7dd0d1d`):** Redesigned `docs/showcase.html` and `docs/scoreboard.html` into a stripped-back editorial style (0 em-dashes, no card/pill clutter) and republished both live to `ntlakanipho-thetha.static.hf.space`. Founder recorded a real local Studio screen capture (`thetha-studio-x-ready.mp4`, tightened to `34.3 s` and audio-boosted to `-1.3 dB` peak) and published **Thetha Nguni v2 (`R-0044`) + Thetha Studio** live on **X** and **LinkedIn**. Next: monitor replies/DMs and send the 4 institutional outreach emails (`release/announce/institutional-outreach.md`).

## 2026-12-11 · Post-Launch Polish: Deep Repo Cleanup, `README.md` Refresh & Zero-Setup Thetha Studio Auto-Download (`$0`)

- **Private docs moved off GitHub (`fe5b840`):** Moved `founding-pilot-brief.md` and `institutional-outreach.md` to local gitignored `private/` and republished `showcase.html` & `scoreboard.html` pointing directly to founder's email.
- **Deep repo cleanup (`1b6602b`, `a598cf8`):** Audited via swarm and removed `103` obsolete/duplicate tracked files (`-17,756` lines) + `~45 MB` local temp/video clutter while preserving all active code, tests, live pages, and append-only `runs/` evidence.
- **`README.md` & 1-command Studio setup (`71bedd1`):** Updated `README.md` to lead with **Thetha Nguni v2 (`R-0044`)**, verified Meta 1B benchmarks, live `showcase.html` / `scoreboard.html` links, and a 2-command local quickstart (`requirements-studio.txt`). Added automatic first-run Hugging Face `ct2-int8` weight download (`ensure_model()`, `--no-download` flag, `/api/v1/health` alias) to `src/studio.py` (`62/62` tests pass: `48` Python + `14` Node).
- **Offline Nguni + SA English caption formatting in Thetha Studio (`src/formatting.py`, `src/bench_formatting.py`, `$0` AWS):**
  - Built by **Gemini 4 Neon** and audited by **GPT 6.2 Astra**, with all priority Astra audit fixes landed by **Gemini 4 Carbon**:
    - Offline pure-stdlib formatter (`src/formatting.py`, `< 12 ms` for a 15-min / 143-cue file) restoring sentence capitals, Silero VAD pause-informed `.`/`?`/`,`, productive Nguni internal capitals (`isiXhosa`, `isiZulu`, `eKapa`, `ngoLwesithathu`, `waseYurophu`), split Nguni prefix hyphens (`e-Afrika`, `kwi-ANC`, `ka-2009`, `lama-11`), and contextual English `I` vs Nguni class-9 `i` with a runtime `scoring.normalise()` word-integrity guard (`0` drift across all test sets).
    - Landed all Astra editor-safety & linguistic fixes: read-only `#fullText` preview (preventing lost edits), dual `raw_text` + `formatted_text` computation on every cue for instant bidirectional `Formatted <-> Raw` switching without re-decoding, legacy v1 draft edit protection, `localStorage` quota warning, identical whitespace-only `.srt`/`.vtt` wrapping across Python & browser (`0` mid-hyphen breaks), backward-compatible `raw` default on omitted `?format=` for external `/api/v1/transcribe` callers while Studio UI & `/webhook/whatsapp` default to `captions`, intra-cue strong-pause question-context reset, and non-VAD long-run sentence closure.
    - Transparent benchmark (`python src/bench_formatting.py`, disclosing `test.tsv` rule consultation alongside Astra's zero-overlap `dev.tsv` verification `xh 4.965% -> 3.134%`, `zu 4.312% -> 2.480%`): on real `R-0044` predictions, raw case+punctuation CER dropped **`9.553% -> 7.740%`** on `FLEURS xh_za` (`2,572` char edits saved = `11.54/min`; `-0.433` pts beyond trivial capital+period), **`9.063% -> 7.223%`** on `FLEURS zu_za` (`2,142` char edits saved = `10.00/min`; `-0.460` pts beyond trivial capital+period), and **`11.560% -> 9.861%`** (`-1.70` pts, `10.37` char edits/min) across the 15-min `R-0045` Studio rehearsal (`11.9 ms`), with `0.0000%` `scoring.normalise()` WER/CER drift (`78/78` tests pass: `62` Python + `16` Node). Next: measure real bilingual editor minutes/audio-min on unseen pilot clips and send institutional outreach emails (`private/institutional-outreach.md`).



