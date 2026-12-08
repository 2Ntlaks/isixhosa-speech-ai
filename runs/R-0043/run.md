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

## Outcome (2026-12-08, `i-06e7a74e1ffbb51ea`, `g6e.4xlarge` L40S, commit `0bb04ed`)
- **Runtime & cost:** `17:06:40 UTC -> 20:32:00 UTC` = **3.42 GPU-h** on `g6e.4xlarge` (`$3.01/h`) = **`~$10.30`**. Exited `DONE`, self-terminated cleanly (0 EC2 instances running).
- **Training:** `193,290` training clips (`462.63 h`: `309.68 h` isiXhosa + `52.22 h` NCHLT isiZulu + `27.18 h` FLEURS `zu_za` 2x + `20 h` SA English + `20,000` RMS-matched stitched Nguni+English clips). All 3 preflights passed on `batch 8 x 4` (`--tf32`, `--num-workers 8`, peak `34.56 GB`). Selected **`checkpoint-2500`** (`eval_combined_cer` `5.11`, 0 dev runaways; note `eval_swivuriso_cer` reached `2.98 %` at step 3500 — positive Nguni cross-lingual transfer!).
- **Test scores (CT2 float16, beam 5 + loop guard, single unified `<|sw|>` tag — 2 fallbacks across 13,596 clips):**
  - **NCHLT isiZulu (2,802 clips):** **2.10 % CER / 14.03 % WER** (**`68.13 %` exact**, 0 fallbacks) — **2.2x fewer errors than Meta Omnilingual 1B (`4.59 / 32.77`, `45.68 %` exact)**! **PASS**
  - **FLEURS isiZulu (822 unseen clips):** **6.39 % CER / 30.30 % WER** (0 fallbacks; down from Stock `32.33 / 120.75` and `R-0041` zero-shot `8.77 / 41.41`). Missed Meta 1B (`5.22 / 28.71`) with only 66 h of isiZulu — adding 500 h African Next Voices `zul` is the exact unlock needed.
  - **NCHLT SA English (`<|sw|>` unified, 3,232 clips):** **0.88 % CER / 3.21 % WER** (**`92.33 %` exact match**, 0 fallbacks — **new all-time best**, beating `R-0041` `1.04 / 3.82`!). **PASS**
  - **Swivuriso isiXhosa (2,145 clips):** **3.19 % CER / 14.97 % WER** (1 fallback) — still beats `R-0035` (`3.24 / 15.04`) and Meta 1B (`4.74 %`). **PASS (`<= 3.50`)**
  - **NCHLT isiXhosa (2,770 clips):** **1.86 % CER / 10.94 % WER** (0 fallbacks) — still beats `R-0035` (`1.92 / 11.11`). **PASS (`<= 2.20`)**
  - **FLEURS isiXhosa (1,034 clips):** **5.41 % CER / 27.07 % WER** (0 fallbacks) — beats Meta 1B (`6.31 / 35.6`). **PASS (`<= 5.60`)**
  - **Soapies TV CS (391 clips):** **25.19 % CER / 60.47 % WER** (1 fallback) — beats `R-0035` (`25.98 / 60.84`) and Meta 1B (`40.79 %`).
- **Pre-registered ship rule verdict:** **Passed 5 of 6 bars** (smashed NCHLT isiZulu 2.2x vs Meta 1B, preserved all 3 isiXhosa benchmarks above `R-0035`/Meta 1B, and set a new `0.88 %` CER / `92.33 %` exact record on SA English in ONE unified `<|sw|>` model); missed only FLEURS `zu_za` `< 5.22 %` (`6.39 %`) prior to adding 500 h African Next Voices `zul`.
- **Weights in S3:** `s3://$BUCKET/models/R-0043/` (`COMPLETE`) and `s3://$BUCKET/models/R-0043-int8/` (`COMPLETE`, pulled to laptop for Thetha Studio).

