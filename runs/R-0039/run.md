# R-0039 · whisper-small retrained on R-0035's data with the fixed recipe

Before the run (lead, 2026-12-01). Plan: D-0035, Direction A Step 2.

- **Why:** Our published small model and free browser demo (`R-0027`) were trained on 309.7 h with the old buggy recipe
  (4,000 steps / 1.3 epochs, no SpecAugment, checkpoint-3500 chosen on NCHLT read speech only, and dev evaluations capped
  at 96 tokens). Fixing those four settings on `whisper-medium` (`R-0029` -> `R-0035`) cut error across every domain.
  This run trains `openai/whisper-small` on the exact same 309.68 h dataset with `R-0035`'s exact fixed recipe so phone
  and browser visitors get the full benefit at the same ~295 MB download size.
- **Data (exact R-0029 / R-0035 split):** NCHLT train minus the same 6 dev speakers, FLEURS train <= 30 s, Swivuriso
  train 1–30 s without `[?]` plus the 20,563 long-clip pieces (98.9 h), excluding all NCHLT/FLEURS/Swivuriso dev and
  test sentences (6,139 dropped). Expected in `data_split.json`: 98,663 training clips, 309.68 h, 603 speakers.
- **Model:** `openai/whisper-small` at pinned revision `973afd24965f72e36ca33b3055d56a652f456b4d`, language tag `sw`
  (D-0007).
- **Recipe (`src/train.py`, matching `R-0035`):**
  - `9000` steps x 32 clips (`16 x 2`, falling back to `8 x 4` if preflight memory check fails) = ~2.92 epochs; `lr 1e-5`,
    `warmup 500`, linear decay.
  - Evaluation and checkpoint every `1000` steps; `3` checkpoints kept locally and mirrored to S3 `jobs/R-0039/checkpoints/`.
  - Best checkpoint chosen on `combined_cer = 0.5 * Swivuriso dev CER + 0.5 * FLEURS dev CER`; `generation-max-length 225`;
    `--count-runaways`; `--check-audio`.
  - SpecAugment enabled (`mask_time_prob=0.05`, `mask_time_length=10`, `mask_time_min_masks=2`, `mask_feature_prob=0.10`,
    `mask_feature_length=8`, `mask_feature_min_masks=1`) with attention masks so time masks stay inside speech.
- **Preflights (1/4–4/4 before training):** (1) `--split-only` matches `runs/R-0035/model/data_split.json`; (2) `check_specaug.py`
  on `whisper-small`; (3) 2-step `train.py` recipe smoke test on the 16 longest transcripts (`16 x 2` or `8 x 4`); (4)
  `make_ct2.py` int8 copy + `eval_guarded.py` smoke test on GPU (3 clips/set) and CPU (1 clip).
- **After training:** Upload logs/metadata (`out/model/`, `train.log`) then `models/R-0039/` + `COMPLETE` to S3, then score:
  1. `R-0039` standard decoding (`eval_guarded.py`: CT2 fp16, beam 5 + loop guard) on all 4 sets (`nchlt`, `fleurs`,
     `swivuriso`, `soapies`).
  2. `R-0039` legacy greedy (`src/baseline.py`, `transformers` greedy fp16) on `nchlt`, `fleurs`, `swivuriso` for direct
     comparison against `R-0027` and browser greedy decoding.
  3. Convert and upload `models/R-0039-int8/` + `COMPLETE`.
  4. Apples-to-apples guarded beam-5 scoring of `R-0027` (`Ntlakanipho/whisper-small-isixhosa` @
     `24d2a1e1edacb383e32b775f7dfc020a85816158`) on all 4 sets (non-fatal if Hub fetch fails).

## Ship rule (set before the run)
1. **Data identity:** `data_split.json` matches `runs/R-0035/model/data_split.json` on all clip, hour, speaker, and
   leak-filter fields (`98,663` clips, `309.68` h, `6,139` leaked sentences dropped).
2. **Legacy greedy comparison (`src/baseline.py`, matching `R-0027`'s recorded scores and browser greedy decoding):**
   - Swivuriso `dev_test` CER `< 5.25` (beats `R-0027`'s `5.25`), AND
   - FLEURS test CER `< 8.89` (beats `R-0027`'s `8.89`), AND
   - NCHLT test CER `<= 3.87` (at most `+0.50` above `R-0027`'s `3.37`).
   Strict improvement (`<`) at two decimals on both Swivuriso and FLEURS, and all three conditions must hold.
   Reported for comparison only (not part of the ship gate): `gpu_fp16_beam5`, `r0027_gpu_fp16_beam5`, and `soapies`.
   If `R-0039` passes, export to ONNX `q8` + CT2 `int8` and verify in `R-0040` before publishing.

## Command
```bash
DISK_GB=200 FALLBACK_TYPES="g6e.2xlarge g6.xlarge" cloud/run_job.sh --run R-0039 --type g6e.xlarge --market ondemand --max-hours 6
cloud/wait.sh R-0039 && cloud/collect.sh R-0039
```

## Time and cost estimate
- `openai/whisper-small` (244M params) on L40S (`g6e.xlarge`, `$1.861/h`) at batch `16 x 2` is ~2.5–3x faster per step than
  `whisper-medium` (`R-0035`: 1.57 s/step on `g6e.2xlarge`). Expected: ~1.3–1.8 h training + ~25 min boot/data/preflight +
  ~25 min evaluations = **~2.2–2.7 h**, **~$4.10–$5.05** (or **~5.5–6.2 h / ~$4.40–$5.00** if fallback `g6.xlarge` L4 `$0.805/h` runs,
  possibly needing one ~$0.40 `TRAINED=1` resume if capped at 6 h, well within December's $30.00 GPU brake).

## Outcome (lead, 2026-12-02): PASSED the ship rule on all three tests
- **Attempt 1:** `i-05fc49eaef9bf7d95`, `g6.xlarge` (L4, `$0.805/h`), on-demand, commit `ad5a623`. Up `19:43:42 UTC` (2026-12-01), preflights 1/4–4/4 all passed at `--batch-size 16 --grad-accum 2`, trained all `9000` steps in `5 h 10 min` (`18600.9 s`, `2.07 s/step` avg incl. evals, peak GPU memory `21.52 GB`), uploaded `models/R-0039/COMPLETE` and `jobs/R-0039/out/{model/,train.log}`, completed `gpu_fp16_beam5` on NCHLT/FLEURS/Soapies (Swivuriso finished in `node.log` at `18.82 / 4.12` just before shutting down), and hit the `6 h` self-termination cap at `01:43:42 UTC` during `legacy_greedy` NCHLT scoring (`P-0027`, zero training lost). Cost: `6.0 h` (`~$4.83`).
- **Attempt 2 (`TRAINED=1` resume):** `i-0ef2b0ed3700682e1`, `g6e.2xlarge` (L40S, `$2.242/h`, fallback after `g6e.xlarge` lacked capacity in 6 subnets), on-demand, commit `8e52a11`. Launched `05:57:45 UTC`, up `05:58:42 UTC`, resumed scoring (`gpu_fp16_beam5` Swivuriso, all 3 `legacy_greedy` sets, `models/R-0039-int8/`, and all 4 `r0027_gpu_fp16_beam5` baselines), exited `DONE` at `06:24:01 UTC` (`~0.45 h` active / `~0.50 h` billed, `~$1.12`). **Combined:** `~6.5 GPU-h`, **`~$5.95`**.
- **Data split verification:** `runs/R-0039/model/data_split.json` matches `runs/R-0035/model/data_split.json` identically (`98,663` training clips, `309.68 h`, `603` speakers, `6,139` leaked sentences excluded, `dev_files_dropped: {}`).

**Dev evaluations during training (`combined = 0.5 * Swivuriso dev CER + 0.5 * FLEURS dev CER`, `generation_max_length=225`):**

| Step | FLEURS dev loss | FLEURS dev CER | Swivuriso dev CER | NCHLT dev CER | Combined dev CER |
|---|---|---|---|---|---|
| 1000 | 0.663 | 13.88 (2 runaways) | 8.65 | 5.79 | 11.265 |
| 2000 | 0.548 | 9.46 | 6.11 | 4.93 | 7.785 |
| 3000 | 0.494 | 9.93 (1 runaway) | 5.80 | 4.35 | 7.865 |
| 4000 | 0.477 | 7.49 | 4.87 | 3.86 | 6.180 |
| 5000 | 0.467 | 7.44 | 4.77 | 3.78 | 6.105 |
| 6000 | 0.450 | 7.20 | 4.42 | 3.54 | 5.810 |
| 7000 | 0.450 | 7.08 | 4.34 | 3.40 | 5.710 |
| **8000 (kept)** | 0.446 | 6.95 | 4.35 | 3.37 | **5.650** |
| 9000 | 0.443 | 7.06 | 4.25 | 3.30 | 5.655 |

**Ship rule check (legacy `src/baseline.py` transformers greedy vs `R-0027`'s recorded scores):**

| Test set | `R-0039` greedy WER / CER | `R-0027` recorded WER / CER | Rule | Result |
|---|---|---|---|---|
| Swivuriso `dev_test`, 2,145 clips | **20.04 / 4.83** | 24.03 / 5.25 | CER `< 5.25` | **PASS** (-0.42 CER, -3.99 WER) |
| FLEURS test, 1,034 clips | **33.47 / 7.53** | 38.18 / 8.89 | CER `< 8.89` | **PASS** (-1.36 CER, -4.71 WER) |
| NCHLT test, 2,770 clips | **15.75 / 2.63** | 21.56 / 3.37 | CER `<= 3.87` | **PASS** (-0.74 CER, -5.81 WER) |

**Standard decoding (`eval_guarded.py`, CT2 float16, beam 5 + loop guard) vs `R-0027` under the same decoding:**

| Test set | `R-0039` beam-5 WER / CER | `R-0027` beam-5 WER / CER | Fallbacks (`R-0039` / `R-0027`) | Notes |
|---|---|---|---|---|
| Swivuriso `dev_test`, 2,145 | **18.79 / 4.11** | 22.63 / 4.92 | 0 / 0 | scripted `19.7 / 4.3`, **unscripted `17.6 / 3.8`** (`R-0027` `21.7 / 4.7`); L4 attempt 1 gave `18.82 / 4.12` before timeout |
| FLEURS test, 1,034 | **32.14 / 6.99** | 37.16 / 8.25 | 1 (0 exhausted) / 2 (1 exhausted) | no-digit `31.72 / 6.62`, digit `33.64 / 8.40` |
| NCHLT test, 2,770 | **15.55 / 2.56** | 21.30 / 3.29 | 0 / 0 | unseen `30.0 / 4.7` (`R-0027` `32.2 / 5.0`), seen `12.2 / 2.0` (`18.8 / 2.9`) |
| Soapies test, 391 (out-of-domain CS) | 70.80 / 32.30 | **69.03 / 30.78** | 0 / 1 | honest trade-off: isiXhosa words heard `27.2% -> 28.8%`, untouched English `42.7% -> 36.6%` (`R-0039` specialised deeper on isiXhosa) |

- **Model artifacts:** S3 `models/R-0039/` (fp32 + processor) and `models/R-0039-int8/` (CT2 int8 + `tokenizer.json`, P-0020). Zero non-terminated EC2 instances confirmed in `us-east-1` after `DONE`. Next: `R-0040` laptop ONNX `q8` export/scoring + CT2 `int8` verification + headless Chrome test.
