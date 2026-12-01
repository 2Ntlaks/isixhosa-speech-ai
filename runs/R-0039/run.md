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
