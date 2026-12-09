# R-0044 · Thetha Nguni v2: Adding 500 h African Next Voices isiZulu (`swivuriso_zul_16k`) to `R-0043`

Sprint 2 finale (D-0036): add **African Next Voices isiZulu** (`dsfsi-anv/za-african-next-voices` `zul`, CC BY 4.0, ASR-only, no TTS/voice cloning) to **Thetha Nguni v1 (`R-0043`)** so one unified 769M `<|sw|>` model beats Meta Omnilingual CTC 1B on **EVERY single isiXhosa AND isiZulu benchmark** while keeping ~1% CER South African English.

- **Why:** `R-0043` already crushed Meta 1B by 2.2x on `NCHLT zul` (`2.10%` vs `4.59%`) and beat Meta 1B on every isiXhosa benchmark (`Swivuriso 3.19%`, `FLEURS xh 5.41%`, `Soapies 25.19%`) + hit `0.88% CER / 92.3% exact` on SA English — trailing Meta 1B *only* on unseen `FLEURS zu_za` (`6.39%` vs `5.22%`) because it had only 66 h of isiZulu data. Adding Swivuriso `zul` (`~150 h` everyday scripted & unscripted isiZulu, 1–30 s clips, zero test/dev sentence leaks) mirrors the exact jump that dropped isiXhosa FLEURS from `8.03% -> 5.21%`.
- **Preparation (cached in S3):** `src/swivuriso.py prepare --source s3://$BUCKET/datasets/swivuriso_zul/zul/ --out data/swivuriso_zul_16k --workers 14`, synced to `s3://$BUCKET/datasets/swivuriso_zul_16k/` + `COMPLETE` (never repeated on resume/future runs).
- **Training mix (~620+ h total, unified `<|sw|>`):**
  - isiXhosa (`309.7 h`): NCHLT `xho` + FLEURS `xh_za` + Swivuriso `xho` (short + long-clip pieces).
  - isiZulu (`~230+ h`): NCHLT `zul` (`52.2 h`) + FLEURS `zu_za` 2x (`27.2 h`) + **Swivuriso `zul` 16k (`~150+ h`, strict leak filter against all `xho` and `zul` test/dev sets!)**.
  - SA English + Nguni code-switching: NCHLT SA English (`5 h <|en|>` + `15 h <|sw|>`) + `20,000` RMS-matched stitched `(xh/zu) + en` clips (`--no-stitch-text-log`).
- **Recipe:** Continue from `s3://$BUCKET/models/R-0043/`, `5,000` steps (`batch 8 x 4`, `--tf32`, `--num-workers 8`), `lr 8e-6`, `warmup 300`, `cosine`, `SpecAugment`, `generation_max_length 225`, eval every `500` steps on 6 dev sets (`nchlt`, `fleurs`, `fleurs_zul`, `swivuriso`, `swivuriso_zul`, `soapies`). Checkpoint selected by `--select-on nguni_full` = mean(`swivuriso_zul`, `fleurs_zul`, `swivuriso`, `fleurs`) CER.

## Ship rule (pre-registered before launch)
Under exact `eval_guarded.py` (CT2 float16, beam 5 + loop guard, single unified `<|sw|>` tag):
1. **Beat Meta 1B on FLEURS `zu_za` (822 unseen):** CER **< 5.22 %** AND WER **< 28.71 %** (vs Meta 1B `5.22 / 28.71`, `R-0043` `6.39 / 30.30`).
2. **Crush Meta 1B on NCHLT `zul` (2,802):** CER **<= 2.30 %** (vs Meta 1B `4.59 %`, `R-0043` `2.10 %`).
3. **Preserve isiXhosa SOTA:** Swivuriso `xho` **<= 3.40 %**, FLEURS `xh` **<= 5.55 %**, NCHLT `xho` **<= 2.10 %**.
4. **Preserve unified SA English:** NCHLT SA English (`<|sw|>`) **<= 1.25 %**.
5. Report new benchmark: **Swivuriso `zul` `dev_test`** (everyday scripted + unscripted isiZulu).

## Command
```bash
DISK_GB=350 FALLBACK_TYPES="g6e.2xlarge g6e.xlarge" cloud/run_job.sh --run R-0044 --type g6e.4xlarge --market ondemand --max-hours 6
cloud/wait.sh R-0044 && cloud/collect.sh R-0044
```

## Time & cost estimate
- `g6e.4xlarge` (`$3.01/h` < `$5/h`, 16 vCPUs + 128 GB RAM + L40S 48 GB): ~20 min Swivuriso `zul` 16k prep (cached in S3) + ~15 min sync/preflight + ~2.7 h training (`5,000` steps) + ~35 min 8-set eval & `int8` export -> **~3.7–4.0 h (~$11–$12)**.
- Full `COMPLETE`-gated resume: if the 6 h cap ever triggers, relaunching skips prep and/or training cleanly.
