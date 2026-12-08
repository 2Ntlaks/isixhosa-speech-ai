# R-0043 · Thetha Nguni v1: Unified isiXhosa + isiZulu + SA English (`whisper-medium`, from R-0041)

Sprint 2 (D-0036): train a single unified **Nguni + South African English** speech recognition model (`isiXhosa + isiZulu + SA English` under one `<|sw|>` tag) on **`g6e.4xlarge` (`$3.01/h` < `$5/h`, NVIDIA L40S 48 GB + 16 vCPUs + 128 GB RAM + `--tf32`)**, building directly on `R-0042`'s finding that `R-0041` already achieves `5.16 %` CER zero-shot on NCHLT isiZulu and `8.77 %` CER zero-shot on FLEURS isiZulu.

- **Commercial licence hygiene:** 100 % open CC BY 3.0 / 4.0 + MIT Whisper only. Soapies remains dev/test-only (`D-0016`), never trained on. No TTS or voice cloning (Swivuriso terms).
- **Training data (~500+ h across 3 SA languages under unified `<|sw|>`):**
  - **isiXhosa replay (`309.68 h`):** NCHLT `xho` + FLEURS `xh_za` + Swivuriso `xho` (exact leak filter).
  - **isiZulu (`~78 h` effective):** NCHLT `zul` train (`~56 h`, CC BY 3.0) + FLEURS `zu_za` train repeated `2x` (`~22 h`, CC BY 4.0).
  - **SA English + Nguni code-switching:** NCHLT SA English (`5 h` `<|en|>` + `15 h` `<|sw|>` disjoint) + `20,000` RMS-matched stitched `(xh/zu) + en` clips (`xe/ex/xex/exe`, `<= 12 s` per part, `--no-stitch-text-log`).
- **Recipe:** Continue from `s3://$BUCKET/models/R-0041/`, `4,000` steps (`batch 8 x 4`, fallback `4 x 8`), `lr 8e-6`, `warmup 300`, `cosine`, `bf16` + `--tf32`, `--num-workers 8`, `SpecAugment` with attention mask, `generation_max_length 225`, eval every `500` steps on 5 dev sets (`nchlt`, `fleurs`, `fleurs_zul`, `swivuriso`, `soapies`). Checkpoint chosen by `--select-on nguni` = mean(`fleurs_zul`, `swivuriso`, `fleurs`) CER.

## Ship rule (pre-registered before launch)
Under exact `eval_guarded.py` (CT2 float16, beam 5 + loop guard, single unified `<|sw|>` tag), `R-0043` must pass ALL bars:
1. **Beat Meta Omnilingual 1B on FLEURS `zu_za` (822 unseen clips):** CER **< 5.22 %** AND WER **< 28.71 %** (vs Meta 1B `5.22 / 28.71`, `R-0042`).
2. **Beat Meta Omnilingual 1B on NCHLT `zul` (2,802 clips):** CER **< 4.59 %** AND WER **< 32.77 %** (vs Meta 1B `4.59 / 32.77`, `R-0042`).
3. **Preserve isiXhosa SOTA vs `R-0041`:** Swivuriso CER **<= 3.50 %** (`3.13`), FLEURS xh CER **<= 5.60 %** (`5.26`), NCHLT xh CER **<= 2.20 %** (`1.79`).
4. **Preserve unified SA English:** NCHLT SA English (`<|sw|>`) CER **<= 1.50 %** (`1.04`).

## Command
```bash
DISK_GB=320 FALLBACK_TYPES="g6e.2xlarge g6e.xlarge" cloud/run_job.sh --run R-0043 --type g6e.4xlarge --market ondemand --max-hours 6
cloud/wait.sh R-0043 && cloud/collect.sh R-0043
```

## Time & cost estimate
- `g6e.4xlarge` (`$3.01/h`, 16 vCPUs + L40S 48 GB + `--tf32`): ~15 min sync, ~10 min preflight, ~2.2 h training (`4,000` steps), ~25 min 7-set eval + `int8` export -> **~3.0 h (~$8.50–$9.50)**.
- Stays under `$30.00` December GPU brake (`~$13.70` spent -> `~$22–$23` after `R-0043`) and well inside D-0036's `$50` credits budget.
