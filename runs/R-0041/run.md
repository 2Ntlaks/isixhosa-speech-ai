# R-0041 · whisper-medium code-switching & SA English continuation (from R-0035)

Sprint 1 of D-0036 ("Thetha SA"): fix the #1 real-world South African speech gap (isiXhosa–English code-switching and South African English under Thetha's single unified `<|sw|>` mode) while keeping `R-0035`'s SOTA monolingual isiXhosa intact.

- **Why:** `R-0035` leads Meta Omnilingual 1B on pure isiXhosa (Swivuriso 3.24 % CER, FLEURS 5.21 %, NCHLT 1.92 %), but on real South African mixed speech (Soapies `engxho` test, 391 clips) it gets **60.84 % WER / 25.98 % CER** (52.7 % English words, 35.2 % isiXhosa words) because 9,000 steps of pure-isiXhosa training pushed `<|sw|>` to spell English words phonetically as isiXhosa.
- **Commercial licence hygiene (D-0016 / D-0036):** trained **only** on openly licensed commercial-safe data:
  - MIT Whisper (`R-0035` weights initialized from `openai/whisper-medium`)
  - NCHLT isiXhosa (CC BY 3.0) + FLEURS `xh_za` (CC BY 4.0) + Swivuriso isiXhosa short + long-clip pieces (CC BY 4.0, ASR-only, no TTS/voice cloning) = `309.68 h` pure isiXhosa replay (`<|sw|>`, exact `R-0035` leak filter)
  - NCHLT South African English (CC BY 3.0, SADiLaR handle `20.500.12185/274`, `--normalise-english`):
    - `5 h` pure SA English under `<|en|>` (`--english-hours 5`, preserves standard English mode)
    - `15 h` disjoint pure SA English under `<|sw|>` (`--english-sw-hours 15`, teaches unified `<|sw|>` mode to handle pure SA English turns)
    - `35,000` RMS-matched, 10 ms edge-faded stitched isiXhosa+SA English clips (`xe`, `ex`, `xex`, `exe`, `0.03-0.20 s` pauses, source parts `<= 12 s`, `<= 440` tokens, `--no-stitch-text-log`) under `<|sw|>`, drawing isiXhosa from both NCHLT and Swivuriso!
  - **Soapies (`balanced_engxho`, research-only) is NEVER trained on** — official dev set (38 speakers) is used only for checkpoint selection alongside Swivuriso + FLEURS dev; official test set (391 clips) is held out for final scoring.
- **Recipe (continuing from `s3://$BUCKET/models/R-0035/`):**
  - `3,000` steps x `32` clips (`batch 8 x 4`, fallback `4 x 8`) = `96,000` clip presentations (~0.64 passes over the ~150k pool).
  - `lr 5e-6`, `warmup 200`, `cosine` decay, `bf16`, `SpecAugment` with attention mask (`0.05/10/2` time, `0.10/8/1` freq), `generation_max_length 225`.
  - Evaluate & save every `500` steps (`save_total_limit 3`, mirrored to S3 every 5 min).
  - **Checkpoint selection (`--select-on soapies+swivuriso+fleurs`):** mean of `(eval_soapies_cer, eval_swivuriso_cer, eval_fleurs_cer)` so checkpoints optimize code-switching without sacrificing pure isiXhosa.
- **Preflight before training:**
  1. `--split-only --check-audio`: verifies every unique audio file is readable, confirms zero test/dev sentence leaks, verifies `stitched_clips == 35000`, `english_sw_train_hours >= 14.5`, and `stitched.jsonl` contains no `"text"` field.
  2. 2-step recipe check on `--train-longest 16` (`8 x 4`, fallback `4 x 8`) verifying all 4 dev sets + `eval_combined_cer` + `apply_spec_augment=True`.
  3. `int8` conversion + guarded evaluator smoke check (3 clips per set).

## Ship rule (pre-registered before launch)
Under the exact same decoding as `R-0035` (`eval_guarded.py`, CT2 float16, beam 5 + loop guard, `--language sw`), `R-0041` must pass ALL four bars:
1. **Soapies code-switched test:** CER **< 21.0 %** AND WER **< 52.0 %** (vs `R-0035` `25.98 % / 60.84 %`, i.e. at least -5 CER / -8.8 WER improvement).
2. **Swivuriso pure isiXhosa test:** CER **<= 3.54 %** (at most +0.30 above `R-0035`'s `3.24 %`).
3. **FLEURS pure isiXhosa test:** CER **<= 5.61 %** (at most +0.40 above `R-0035`'s `5.21 %`).
4. **NCHLT pure isiXhosa test:** CER **<= 2.22 %** (at most +0.30 above `R-0035`'s `1.92 %`).

Also measured (reported, not part of gate): NCHLT SA English test (`<|sw|>` and `<|en|>`), English vs isiXhosa word-hit percentages on Soapies, runaways/fallbacks, and CT2 `int8` parity.

## Command
```bash
DISK_GB=300 FALLBACK_TYPES="g6e.2xlarge" cloud/run_job.sh --run R-0041 --type g6e.xlarge --market ondemand --max-hours 5
cloud/wait.sh R-0041 && cloud/collect.sh R-0041
```

## Time & cost estimate
- `g6e.xlarge` (L40S 48 GB, `$1.861/h`): ~15 min boot + S3 sync, ~10 min preflight, ~1.7 h training (`3,000` steps @ ~2.0 s/step incl. 6 dev evals), ~20 min 4-set + English test eval & `int8` export -> **~2.5 h (~$4.70–$5.50)**.
- Stays well under December's `$30.00` GPU brake (`$5.92` used -> `$24.08` remaining) and D-0036's `$50` credits budget.
