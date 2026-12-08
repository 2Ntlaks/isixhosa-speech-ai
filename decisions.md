# Decisions

Real choices, made by the founder (or proposed by an agent and approved). Append-only.

Format:

    ## D-0001 · YYYY-MM-DD · <the question>
    - Options: <A / B / C, one line each>
    - Recommendation: <agent's pick and why>
    - Decision: <what the founder chose>
    - Why: <his reason>

## D-0001 · 2026-10-16 · Which AI project should the AWS credits go to?
- Options: AI study partner for Tutoring / load-shedding energy monitor / render farm as a service /
  GPT from scratch / Gaussian-splat CPUT / fine-tune Whisper for isiXhosa
- Recommendation: GPT from scratch, then Whisper isiXhosa (learning path)
- Decision: fine-tune Whisper for isiXhosa
- Why: founder's goal is "learn something hard" in AI/ML; this one is interesting to him.

## D-0002 · 2026-10-16 · Who writes the code?
- Decision: agents (founder's Claude Code sessions) write, test, validate and operate everything, including server access.
  The founder is architect and decision-maker and must understand the system.
- Why: founder's explicit choice; understanding over typing.

## D-0003 · 2026-10-16 · Does the founder speak isiXhosa? (SPEC §10, question 1)
- Answer: yes.
- Consequences: stage 4 uses the founder's own mixed isiXhosa/English recordings; the founder checks
  transcripts and judges model errors by ear (e.g. "wrong click", "wrong word boundary", "dialect spelling").
  Agents still never invent isiXhosa text; the founder is the source for any text not in the datasets.

## D-0004 · 2026-10-16 · Where do the datasets live?
- Options: A) download to the laptop / B) download in the cloud straight into the private S3 bucket
- Recommendation: B. Laptop C: has 70 GB free (86 % used); datasets are ~8 GB of archives. Training nodes read
  S3 in the same region for free. The laptop only pulls the ~100 stage-1 test clips plus whisper-small (~1 GB).
- Decision: B (founder agreed 2026-10-16).
- Why: save local disk. Drawing: docs/data-flow.png.
- Note: S3 bucket mgaguli-studio-render-<acct> (us-east-1), prefix datasets/ (the 30-day auto-delete only covers jobs/).

## D-0005 · 2026-10-16 · Accept the NCHLT isiXhosa Speech Corpus licence (CC BY 3.0)
- Finding: SADiLaR serves the corpus (nchlt.speech.corpus.xho.zip, 5.01 GB, MD5 0e8918da0e1ac9acb3a300c7198c33dd,
  handle 20.500.12185/279) without a login, so no SADiLaR account is needed; the cloud downloader fetches it directly.
- Decision: the founder accepts the CC BY 3.0 terms: credit CSIR Meraka Institute and North-West University (via SADiLaR)
  in the model card and write-up, no implied endorsement, never re-upload the raw audio.
- Why: required before downloading; founder's own acceptance per AGENTS.md.

## D-0006 · 2026-10-16 · Where and how to run the stage 1 baseline
- Options: A) laptop, 100 test clips (original plan) / B) cloud GPU, full NCHLT test set (2 770 clips)
- Recommendation: B. Data is already in S3 (D-0004), the full test set gives a more trustworthy number than 100 clips,
  and it rehearses the GPU node setup stage 2 needs. Cost well under $1. Language: let Whisper auto-detect per clip
  (shows what happens today, and records which language it mistakes isiXhosa for).
- Decision: B, auto-detect. Founder: "you can do it in the cloud and report results here... I trust you".
- Why: keep the laptop free; founder will read results on a results page.

## D-0007 · 2026-10-17 · Language tag for isiXhosa in the first fine-tune
- Options: A) reuse Swahili's tag (<|sw|>) / B) add a new <|xh|> token (resize embeddings, new token starts untrained)
- Recommendation: A. Simple, common practice; in R-0001 Whisper's own top guess was Swahili (876 of 2770 clips)
  and those clips were closest (CER 40.3 %). B is a clean stage 3 experiment.
- Decision: A, borrow Swahili's tag.
- Why: founder chose the recommended option. The model card must say the model emits <|sw|> for isiXhosa.

## D-0008 · 2026-10-17 · Spot or on-demand GPU for the first fine-tune
- Options: A) spot first, on-demand fallback (~$1-3) / B) on-demand only (~$0.80/h, ~$2-3)
- Recommendation: A (cheaper; checkpoints every 500 steps make interruptions survivable).
- Decision: B, on-demand only.
- Why: founder prefers never being interrupted for a few dollars more (and spot had no capacity on 2026-10-16, P-0003).
  Checkpoints still go to S3 every 500 steps.

Note 2026-10-17 (finding, not a decision): 1 444 of the 2 066 distinct NCHLT test sentences also occur in the training
split (read by other speakers). From R-0002 on, every evaluation also reports WER/CER on the test clips whose
sentence never occurs in training ("unseen text"), so memorised prompts can't inflate the headline.

## D-0009 · 2026-10-17 · Stage 3, experiment 1: add FLEURS (R-0005, R-0006, R-0007)
- Options: next stage 3 step: A) add FLEURS train data / B) bigger model (whisper-medium) / C) real <|xh|> tag /
  D) augmentation / E) compare with Meta MMS
- Recommendation: A first. R-0004 plateaued from step 3000 and is weak on unseen sentences (6.2 % vs 2.2 % CER);
  varied data targets exactly that. FLEURS test (350 sentences, none in any training data) also becomes a second,
  harder exam. Same recipe as R-0004, one change. ~2.7 h on one on-demand node, about $2.20.
- Decision: A. Founder: "yes do what you have to do", and asked for a reviewer sub-agent to check the code before launch.
- Why: founder agreed with the recommendation; independent review before paid compute.

## D-0010 · 2026-10-17 · How FLEURS text is written for training (agent default, founder may override)
- Finding (reviewer agent): FLEURS's "normalised" transcripts keep hyphens after prefixes before loanwords, names and
  numbers (i-australia, kwi-intanethi, ka-2009; 2 901 hyphens in train), digits and some punctuation. NCHLT text has none.
- Options: A) train on the exact scoring form: hyphen -> space, punctuation removed (scoring.normalise) / B) join the
  hyphenated parts (i-australia -> iaustralia) / C) keep hyphens as written.
- Choice: A. Training targets then match exactly what is scored on both test sets; such words are rare in NCHLT
  (48 joined-form and 300 split-form occurrences across NCHLT train+test), so NCHLT comparability is barely affected.
- Open for the founder: standard isiXhosa orthography writes the hyphen (e-Afrika). If the shipped model should write
  hyphens, that is a later change to both training text and scoring, as its own experiment.

## D-0011 · 2026-10-17 · Stage 3, experiment 2: whisper-medium
- Options: A) whisper-medium on NCHLT + FLEURS (one change vs R-0007: model size) / B) move on to stage 4 or 5 with R-0007
- Recommendation: A, then stage 4. Larger models usually give the biggest single gain; English words inside isiXhosa are
  the main remaining weakness, which stage 4 targets.
- Decision: A. Founder: "yes go with whisper-medium".
- Plan: smoke test R-0008 (~$0.40) to measure memory and speed; the real full-run time and cost go to the founder
  before it starts. Same data, steps (4000 x 32 clips), learning rate (1e-5) and checkpoint rule as R-0007. FLEURS dev
  is added as an information-only second dev check (selection stays on NCHLT dev, so it is not a second change).

## D-0012 · 2026-10-17 · How to train whisper-medium
- Finding (R-0008): on the 24 GB L4, medium fits only with gradient checkpointing, ~9 s/step: ~10 h, ~$8.50, over the 6 h cap.
- Options: A) NVIDIA L40S 48 GB (g6e.xlarge, $1.861/h): no checkpointing, est. ~3x faster, ~3 h, ~$6, after a ~$0.50 smoke
  test / B) L4 overnight, ~10 h, ~$8.50, cap raised to 11 h / C) skip medium, go to stage 4 or 5 with R-0007.
- Recommendation: A. Decision: A (founder).
- Note: the mgaguli-gpu-monthly brake ($20, EC2 compute before credits) showed $7.61 on 2026-10-17 with billing lag;
  after this experiment the month will be near $16-18. Further GPU work this month may need the founder to raise it.

## D-0013 · 2026-10-17 · Run the full whisper-medium experiment (R-0011, R-0012)
- Plan put to the founder with the measured R-0010 numbers: L40S, batch 8 x 4, ~2.7 s/step, ~3.7 h incl. stock-medium
  baselines (R-0011) and both test sets, about $7 (6 h cap, worst case ~$11), 200 GB disk.
- Options: A) run it now / B) keep October's GPU allowance spare and move to stage 4 or 5 with R-0007.
- Recommendation: A. Decision: A. Founder: "tell me when it's done".
- Budget consequence (told to the founder before approval): mgaguli-gpu-monthly counted $7.61 (lagged) + ~$5 of today's
  runs not yet counted + ~$7 ≈ $19-20 for October, at the $20 brake. The brake blocks new launches, not a running job;
  further October GPU runs need the founder to raise it. Project total after this run ≈ $12.70 of the $15-30 budget.

## D-0014 · 2026-10-17 · Where the "talk to the model" API runs
- Founder wants to speak and see the model transcribe live, and asked for an API.
- Options: A) on the laptop: local API + recording page (src/live.py), CPU, free, private / B) Hugging Face Space: from any
  device incl. phone, free but slow on the free CPU tier, needs the founder's HF account / C) AWS always-on GPU API:
  fast, ~$0.80/h while on, breaks the $20 monthly brake; services beyond EC2/S3 need a credits check.
- Recommendation: A now, B later (same code, and it is the stage 5 demo). Decision: "Laptop now, HF later" (founder).
- Notes: the server listens on 127.0.0.1 only. Recordings and the founder's corrections are kept (if the page's "keep"
  box is ticked) in data/my_voice/live/ (gitignored, never uploaded); corrections are the founder's own transcripts,
  usable as stage 4 test material. Local disk: ~4 GB for the two models in data/models/ plus ~1 GB for .venv.

## D-0015 · 2026-10-17 · isiXhosa -> English translation: train Whisper to do it, later
- Finding: R-0012 ignores Whisper's <|translate|> task and still writes isiXhosa (checked on 3 NCHLT clips); fine-tuning
  only ever showed it the transcribe task.
- Options: A) two steps on the laptop: transcript -> Meta NLLB-200 text translation (non-commercial licence) /
  A2) same with Helsinki opus-mt-xh-en (CC BY 4.0, weaker) / B) fine-tune Whisper itself for speech -> English
  (translate task) / C) Claude API as translator (text leaves the laptop; credits check).
- Recommendation: A now, B later. Decision: B, later. Founder: "we will train it later to do that".
- Plan notes for B: FLEURS reads the same FLoRes sentences in every language, so xh_za audio pairs with the official
  en_us text by sentence id (~3.4k training clips, 13 h): training data and an honest test (BLEU/chrF on FLEURS test).
  Train translate and transcribe together so transcription doesn't get worse; one change per run; GPU run ~$4.
  Not before stage 4 has started.

## D-0016 · 2026-10-19 · Stage 4 without the founder recording: which data, and how Soapies may be used
- Founder: too busy to record ~50 test clips plus training clips; this is a prototype to see if delegation works. "find
  a way for now"; if it shows promise he will record a few himself later.
- Finding: two SADiLaR datasets download without a login (checked 2026-10-19 via the repository API):
  1) Corpus of multilingual code-switched soap opera speech ("Soapies", Stellenbosch University, van der Westhuizen &
     Niesler, handle 20.500.12185/545): English-isiXhosa balanced set 3.14 h (balanced_engxho.zip, 338 MB), real
     code-switched speech from Generations and Rhythm City, verbatim XML transcripts, official dev/test utterance ids.
     Licence: "Research only"; the audio is cut from broadcast TV shows.
  2) NCHLT English Speech Corpus (handle 20.500.12185/274): ~56 h South African English read speech, CC BY 3.0.
- Options for Soapies: A) test (and dev) only; any published model is trained only on openly licensed data (NCHLT,
  FLEURS, NCHLT English, and clips stitched from those) / B) also train on the Soapies train part, model kept private
  forever / both.
- Recommendation: A. Decision: **A** (founder, 2026-10-19).
- Consequences: Soapies lives only in the private S3 bucket (datasets/soapies_engxho/) and on the laptop for scoring;
  never re-hosted, never in a Hugging Face repo or Space, never used for training. Cite van der Westhuizen & Niesler
  (LREC 2018) wherever a Soapies score appears. NCHLT English: credit CSIR Meraka / North-West University like NCHLT.
  The founder's own recordings stay optional, as a final check later.

## D-0017 · 2026-10-19 · Stage 4 training recipe (agent default under D-0016, founder may override)
- Finding (R-0014): on real code-switched speech R-0012 gets CER 38.4 / WER 79.6; only 32 % of English words and 15 %
  of isiXhosa words come out right. It writes English words with isiXhosa spelling; fast acted TV speech also hurts.
- Choice: two runs on one node, continuing from R-0012 (cheaper than retraining; stage 4 specialises the stage 3 model),
  2000 steps, lr 5e-6: R-0015 adds 10 h NCHLT English (<|en|> tag); R-0016 adds 8000 stitched isiXhosa+English clips
  on top (one change). Checkpoint chosen on Soapies dev (dev use, allowed by D-0016). Scored on Soapies test (headline),
  NCHLT and FLEURS test (must not get much worse).
- Why two runs: the founder wants to learn what works; the pair shows separately what English alone and stitching add.
- Spend: ~$5-6, after the 1 November brake reset. The founder delegated the next steps ("move on to next thing, I
  trust your judgment", 2026-10-19) but has not yet seen this recipe; the launch waits for his OK on the spend.

## D-0018 · 2026-10-19 · Stop the project
- Founder: "I think let's not move forward with this project anymore" (after the stage 4 kickoff report).
- State at stop: best model R-0012 (whisper-medium; FLEURS CER 8.03, NCHLT CER 2.33, Soapies mixed speech CER 38.43).
  R-0015/R-0016 prepared but never launched; no GPU money committed. Laptop checks from P-0013 not re-run.
- Supersedes D-0017's launch plan. Leftover storage in S3 and on the laptop: see JOURNAL 2026-10-19 (stop); deleting it
  waits for the founder's word.

## D-0019 · 2026-10-19 · Open-source the project
- Founder: "can you think of a way I can publish this and make it opensource?", then "do it" to the agent's plan.
- Plan: 1) public GitHub repo with cleaned history (private repo kept as isixhosa-speech-ai-archive); 2) R-0012 + its
  int8 copy on Hugging Face with an honest model card, weights under CC BY 4.0 (code MIT); 3) free Hugging Face Space
  running Thetha (medium default, small as an option; no recordings stored); 4) write-up + post drafts, CITATION.cff.
- Cleaning rules for anything public: no AWS account number (replaced by <acct>); no third-person names (a friend's
  recordings); no whole Soapies utterances (research-only): R-0014 model outputs and samples stay local and
  gitignored; single-word examples (stubborn -> istabhunga) are kept, as a paper would quote them.
- Founder effort: create a Hugging Face account and log in himself (`hf auth login`); never paste tokens in chat.

## D-0020 · 2026-10-19 · Online demo: in the visitor's browser, free
- Finding (P-0014): Hugging Face Docker/Gradio Spaces on free CPU now need PRO ($9/month); static Spaces are free.
- Options: A) static Space running the small model in the browser (transformers.js, ONNX, 8-bit), $0, audio never
  leaves the device, ~250 MB first download / B) PRO at $9/month for Thetha as built / C) no online demo.
- Recommendation: A. Decision: **A** (founder, 2026-10-19).
- Conditions: convert R-0007 to ONNX, measure accuracy against the original before publishing (new run), test the page
  in a real browser. Medium stays available as a download for people with their own machine.

## D-0021 · 2026-10-19 · Announcement video (agent's choices; founder: "choose best one, I trust you... go wild")
- Made with Remotion (release/video/), ~40 s, two shapes: vertical 1080x1920 (phones, LinkedIn) and wide 1920x1080.
- Voices: three Google FLEURS xh_za test clips (CC BY 4.0, credited on screen), not the Thetha recordings: those mix
  the founder's and a friend's voice and the friend never confirmed consent (TODO). Every transcript shown is a real
  output from a run record (R-0006, R-0011, R-0012), checked by release/video/prepare.py.
- Sound: no music track (licences); a quiet low drone, key ticks and whooshes synthesised in prepare.py.
- Rendered on the laptop, $0. Outputs (MP4) and audio are kept out of git.

## D-0022 · 2026-10-19 · Announcement video, cut 2 (founder: "I don't really like it... try again", wants eye-catching)
- Cut 1 (D-0021) was calm and explanatory. Cut 2 is a launch trailer on a 100 BPM beat grid: cold open on the click
  letters c · q · x; a reel of Whisper's languages (real Whisper languages, native names) landing on isiXhosa, struck
  out; stock Whisper's real "kwa kwa kwa" loop flooding the screen; "So I taught it." / INTRODUCING / Thetha reveal
  ("isiXhosa for speak"); scrambled letters resolving into R-0012's exact transcript in time with the voice; a lyric-
  style word-by-word clip; 65 % -> 8 %; a phone tilting in; end card.
- Score synthesised in release/video/sound.py (kick, hats, bass, pad, riser, impact, click-like transients), no samples.
- Same rules as D-0021: FLEURS voices only, every transcript from a run record.

## D-0023 · 2026-10-19 · Founder's own voice in a public TikTok video
- Founder chose data/my_voice/live/20261017-204419-076808.wav (4.4 s, start of the "Iqaqa…" tongue twister) and
  confirmed: "yes it's my voice". His own transcript: "Iqaqa liziqikaqika" / "Iqaqa lizi qikaqika".
- The demo model (R-0007, also what Thetha wrote live on 17 Oct) wrote "iqaqa lizizi qikaqika": "iqaqa" and
  "qikaqika" exact, one extra "zi". R-0012 wrote "iqaqa liziqiqaqiqa". The video shows the demo model's real output
  next to his words, framed as "so close". The friend's clips stay unused.

## D-0024 · 2026-10-21 · More training data, paid with AWS credits
- Context: founder asked how to make Thetha more robust and whether all new datasets can be combined. Options: (a) add
  sources one step at a time on the same test clips (Swivuriso, then NCHLT auxiliary, then noise augmentation);
  (b) one big run with everything. Agent recommended (a): shows what each source bought, keeps one change per run.
- Founder: "we have aws credits for that" -> OK to spend credits on the data expansion; this reopens training after
  D-0018. Step-wise plan (a) is the default unless he says otherwise.
- Checked 2026-10-21: account budget "My Monthly Cost Budget" shows $0.00 actual (credits cover it); the GPU brake
  mgaguli-gpu-monthly counts $17.13 of $20 for October (forecast $21.16), so a GPU run before 1 Nov would hit it.
- Waiting on the founder: (1) accept the Swivuriso terms on Hugging Face (account Ntlakanipho; download returned
  403 GatedRepoError today); (2) wait for the 1 Nov brake reset, or raise the brake.
- Swivuriso isiXhosa is ~140 GB of parquet (train/dev/dev_test): too big for the laptop; fetch in the cloud into S3.

## D-0025 · 2026-10-21 · GPU brake raised from $20 to $30 a month
- Founder: "done......move up limit to $30" (Swivuriso terms accepted; download access confirmed the same day).
- Changed: budget mgaguli-gpu-monthly limit 20.0 -> 30.0 USD (EC2 compute, before credits). Its action is unchanged:
  at 100 % of the limit it applies mgaguli-deny-gpu-launch to ntlak-admin, so new GPU launches stop at $30, not $20.
  Alerts at 50 %, 80 % and forecast 100 % now fire at $15, $24 and $30. October at change time: $17.13 used,
  so ~$12.87 of GPU room is left this month.
- Supersedes the "$20 brake" in AGENTS.md; the $20 account alert (My Monthly Cost Budget) is unchanged.

## D-0026 · 2026-10-21 · GPU machines up to $5/h; going past the $30 brake is acceptable
- Context: no g6e.xlarge (L40S) capacity at 08:44-09:08 SAST. Founder: "take even if it's expensive one but should be
  <= $5/h", then "even if it exceeds $30 brake for now... i have more than $100 credits".
- Agent's reading: any single-GPU L40S size up to g6e.8xlarge ($4.53/h) may be used, cheapest first; if October GPU
  spend passes $30 the brake blocks new GPU launches until 1 Nov (a running job is not stopped) and that is accepted.
- Found: the account's G-instance limit is 8 vCPUs (on-demand and spot), so only g6e.xlarge/2xlarge can launch.
  Requested an increase to 32 (Service Quotas request d37a6c470b4040c594055f851720da095yVcec32, PENDING).
- Outcome: a retry loop got g6e.xlarge on-demand ($1.861/h) at 09:08 SAST for R-0019.

## D-0027 · 2026-10-21 · R-0019 becomes the published medium model and Thetha's default
- Options: keep R-0012 public until stage 3b is complete, or ship R-0019 now. Agent recommended shipping now (better on
  FLEURS, Swivuriso and NCHLT unseen sentences; same size; 8-bit copy checked in R-0020).
- Founder: "do it" (after a live test where R-0019 got 1 word wrong of 16 on his own mixed sentence, R-0012 7).
- Done: PR #1 merged; Hugging Face Ntlakanipho/whisper-medium-isixhosa updated to R-0019 (commit 603a39b5f7, weights and
  ct2-int8, new card crediting Swivuriso and its no-TTS/voice-cloning terms); the previous version kept as tag R-0012.
  src/live.py defaults to R-0019-int8,R-0007-int8; README updated (status active, R-0019 results, honest notes).
- Not changed: the in-browser demo still runs the small model R-0007 (a small model on the new data is a later run).

## D-0028 · 2026-10-22 · R-0027 becomes the published small model and the free demo's model
- Context: the founder promised improvements on X and chose to wait for the free demo's update before announcing it;
  he asked to "improve it by training it on more Swivuriso data" (R-0027, long-clip pieces).
- Options: keep R-0007 in the demo, or ship R-0027. Agent recommended shipping: it met the pre-set ship rule (better on
  FLEURS 10.16 -> 8.89 and Swivuriso test 9.88 -> 5.25 CER; NCHLT CER +0.46, within the +0.5 limit, only on memorised
  prompt sentences), and its browser and CTranslate2 copies were checked (R-0028).
- Founder: "yes publish all three" (Hugging Face model, demo, GitHub).
- Done: Ntlakanipho/whisper-small-isixhosa = R-0027 (commit 24d2a1e1ed; weights, ct2-int8/, onnx/, new card crediting
  Swivuriso and its terms), previous version kept as tag R-0007; demo Space worker.js pinned to revision R-0027 so cached
  browsers fetch the new files; GitHub main pushed. Live check passed (R-0028).

## D-0029 · 2026-10-22 · Siya is fine with the tests; the two follow-up tests become future work
- Context: R-0032 tested Thetha inside a private copy of Siya's Siyamthanda translator. Agent recommended telling Siya
  before any more runs on their code, then two cloud tests (~$0.50): NLLB 1.3B, and Thetha vs Meta on Swivuriso test.
- Founder: "yes Siya is fine", then "label this as future work if there's time".
- Done: both tests written up under "Future work" in TODO.md. The private copy (S3 private/siyamthanda-copy/, laptop
  Downloads\siyamthanda-thetha-test) is kept for them, to be deleted when they are done or dropped. Nothing shared,
  published or switched: R-0019 stays Thetha's default; R-0029 stays unpublished (it failed its ship rule).

## D-0030 · 2026-10-22 · Project paused for the rest of 2026
- Context: after R-0032 the agent offered bigger directions (docs/ideas.png) and an English-voice add-on; the founder said
  they are not achievable now and the voice is not needed.
- Founder: "for this year this is where I am pausing with this project".
- State at pause: published models R-0019 (medium) and R-0027 (small, free demo) unchanged; no AWS machines running.
  S3 holds ~197 GB (~$4.50/month): datasets 182 GB (raw Swivuriso parquet 140 GB, prepared 16k copy 20.6 GB, long-clip
  pieces 11.4 GB, NCHLT 6.5, FLEURS 3.1, Soapies 0.4), models 13.9 GB, private Siyamthanda copy 0.74 GB. Deleting
  anything waits for the founder's word. Do not launch runs until he reopens the project.

## D-0031 · 2026-11-19 · Development resumes now: steps 1-3 of the Neon review plan
- Context: Neon (Gemini 4 Neon) wrote a first-principles review (docs/research/neon-first-principles-review-2026-11-19.md),
  checked by Claude (26/26 sources real; repo claims confirmed; six claims overstated, listed in the session notes).
  Options put to the founder: (a) stay paused, paperwork only; (b) step 1 only; (c) steps 1-3, ~$10-13 of credits.
- Founder: "c) please ... development resume now not in 2027". Supersedes the pause in D-0030.
- Team (founder's choice): Claude = lead (plan, AWS launches, verification, records); a Claude Opus 5.5 subagent at high
  effort = builder (code + tests, no cloud spend); Neon = researcher and independent reviewer before money is spent.
- Plan: R-0033 loop-guarded re-score of R-0019 (R-0029 can no longer be rescued, see P-0021); R-0034 Thetha vs Meta
  Omnilingual CTC 300M/1B on Swivuriso, Soapies, FLEURS, after checking Meta's training data for test overlap;
  R-0035 medium retrained with the fixed recipe (longer training, Swivuriso+FLEURS checkpoint choice, SpecAugment).
- Run IDs R-0033 to R-0035 are reserved for this plan (P-0018). November GPU spend at decision time: $0.53 of $30.

## D-0032 · 2026-11-19 · R-0035 bundles the recipe fixes; budget raised to ~$15-17
- Options: one bundled run (~$12-13) or separate runs per fix (~$30+). Agent recommended bundled. Founder: "bundle would
  be better". R-0035 changes together: training length (9000 steps), checkpoint selection (Swivuriso + FLEURS dev,
  output cap 96 -> 225), SpecAugment. The result shows whether the recipe as a whole helps, not which part.
- Budget: builder's estimates put R-0033 + R-0034 + R-0035 at ~$15-17 (D-0031 said ~$10-13). Founder: "yes it okay".

## D-0033 · 2026-11-20 · Ship R-0035: Thetha's default and the public Hugging Face medium model
- Context: R-0035 passed its ship rule on all three tests (Swivuriso 3.24 vs 3.92, FLEURS 5.21 vs 5.75, NCHLT 1.92 vs
  2.23 CER). Its int8 check (R-0036) passed on NCHLT but missed on FLEURS by 0.05 (+0.35 vs +0.3 allowed); R-0037
  showed the int8 copy costs ~0.2-0.35 CER depending on the ctranslate2 version (4.5.0: +0.19), while R-0035 int8 still
  beats today's R-0019 int8 on the same clips (6.32 vs 7.06).
- Options: (1) switch Thetha to R-0035-int8 anyway, ctranslate2 4.5.0; (2) publish the full R-0035 model publicly, old
  one tagged R-0019. Agent recommended yes to both; the int8 rule is left as written and its miss recorded.
- Founder: "yes" (both). Second copy first (P-0021): private Hugging Face repo Ntlakanipho/isixhosa-models-backup.
- Done: src/live.py default R-0035-int8, R-0019-int8 second (checked live: 12.8 s clip in 7.1 s); Hugging Face
  whisper-medium-isixhosa = R-0035 at commit dc2acbb6 (release/publish_r0035.py, card release/model-card-medium.md), tags R-0019 (603a39b5) and
  R-0035. The free browser demo (small model, R-0027) is unchanged.

## D-0034 · 2026-11-20 · Go on to the browser test with R-0038's 4-bit copy despite its NCHLT miss
- Context: R-0038 candidate A (R-0035 q4f16, 548 MB) passed on FLEURS (CER 6.61 vs GPU greedy 6.69) but missed the
  NCHLT bar by 0.06 (5.27 vs 4.81 + 0.40); B (fp16 encoder, 982 MB) missed by 0.02. A still beats the demo's model on the
  same clips (FLEURS 6.61 vs 10.31, NCHLT 5.27 vs 6.07 from R-0028).
- Options: (1) accept the miss, browser speed test with A ($0); (2) stop medium-in-browser, retrain small (~$5);
  (3) both, small after the 1 December brake reset. Agent recommended (1); the bar is left as written and the miss recorded.
- Founder: "okay the one you recommand" (option 1).

## D-0035 · 2026-12-01 · Direction A: upgrade the public demo ($0 VAD/loop guard + ~$5 fixed-recipe whisper-small, R-0039/R-0040)
- Context: First-principles diagnosis after R-0038 showed (a) the public browser demo still runs undertrained R-0027 (old 4,000-step recipe, no VAD, no loop guard), while R-0035 medium sits behind a stale README; (b) R-0038 failed WebGPU latency and 4-bit NCHLT accuracy in the 24-layer decoder, not the encoder; (c) code-switching (Stage 4) is blocked on real conversational data and founder recording time; (d) December's $30 GPU brake just reset ($0.00 / $30.00).
- Options presented:
  - A · Best Public Demo: Step 1 ($0 browser Silero VAD + gzip loop guard + README/UI sync) + Step 2 (~$5 retrain whisper-small with R-0035's fixed recipe as R-0039, verify/ship as R-0040), optional gated ~$6 4-decoder-layer medium test later.
  - B · Real Code-Switching (Stage 4): build beam-alternative UI, record 30–50 mixed clips, continue from R-0035 (~$8–15).
  - C · Research / Open Benchmark: write up 4-domain scoreboard and/or replicate recipe on isiZulu (~$2–12).
- Recommendation: Direction A Step 1 + Step 2 first (highest impact per dollar and per hour of founder time; zero recording effort; makes what strangers try match the real work).
- Decision: Founder approved Direction A Step 1 + Step 2 ("okay do it if it's hard job spawn other agents to collaborate and do it"). Run IDs R-0039 and R-0040 reserved.
- Why: Fix the public front door and deliver an immediate upgrade for every phone and browser visitor at ~$5 before deciding on a gated 4-decoder-layer bet, code-switching, or benchmark write-up.

## D-0036 · 2026-12-08 · Pivot to the 3-layer SA commercialization experiment ("Thetha SA") with $50 AWS credits budget
- Context: Founder wants to turn the project into recognition, inbound conversations, and revenue in South Africa, and asked the agent to assess the SA market and make the call ("as long as you do right thing, you can spend $50 on aws credits... at this point, I trust your call, let's do it your way (we take this as expiriment) it can work or it can't... we will learn along the way").
- Assessment: Lelapa AI (Vulavula) already owns the funded enterprise-lab lane; Thetha's edge is open verifiable proof (beating Meta 1B on isiXhosa, R-0034/R-0035), a repeatable ~$12/language recipe across African Next Voices' 7 SA languages (`dsfsi-anv/za-african-next-voices`), and consumer/SME product speed (WhatsApp voice notes + self-serve transcription/captions + POPIA-friendly deployment). Commercial cleanliness is preserved (MIT Whisper + CC BY 3.0/4.0 data only; Soapies stays strictly dev/test-only per D-0016; no TTS/voice cloning per Swivuriso terms).
- Plan (3-layer open-core flywheel):
  1. **Sprint 1 — Code-Switching (`R-0041`):** Continue from `R-0035` (`whisper-medium`, 309.7 h) with NCHLT South African English + RMS-balanced stitched isiXhosa–English clips (NCHLT + Swivuriso + NCHLT English) so `<|sw|>` transcribes pure isiXhosa, mixed isiXhosa–English, and SA English seamlessly. Measured on all 4 test sets (Soapies code-switched headline + Swivuriso/FLEURS/NCHLT non-regression guards). Estimated cost: ~$4–6.
  2. **Sprint 2 — Go National (isiZulu + Public SA Speech Scoreboard):** Replicate `R-0035`'s recipe for isiZulu (`dsfsi-anv/za-african-next-voices` + NCHLT + FLEURS, ~$12–14) and publish a verifiable SA Speech Scoreboard (Thetha vs. Whisper vs. Meta 1B).
  3. **Sprint 3 — Product & Attention Engines:** Ship **Thetha Studio** (long audio/video -> timestamped transcript + English translation + `.srt` captions) and **Thetha WhatsApp Voice-Note Bot** (viral consumer hook + BPO/SME pilot funnel).
- Budget: Founder authorized up to $50 of AWS credits total. December `mgaguli-gpu-monthly` brake is currently $5.92 / $30.00 ($24.08 headroom without raising the brake). Run ID `R-0041` reserved for Sprint 1.
- Why: Solve the #1 real-world SA accuracy blocker (code-switching) first at low cost (~$5), then expand to isiZulu and ship revenue/attention products.
