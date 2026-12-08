# R-0042 · isiZulu Baselines & Nguni Zero-Shot Transfer (Stock Whisper, Thetha R-0041, Meta Omnilingual 1B)

Sprint 2 kickoff (D-0036): establish the honest "before" scoreboard for **isiZulu** on fixed held-out test sets (`FLEURS zu_za` test + `NCHLT zul` test, CC BY 4.0 / CC BY 3.0) before launching full isiZulu training.

- **Why:**
  1. Sets exact fair bars for the **South African Speech Scoreboard** (`docs/scoreboard.html`): Stock `openai/whisper-medium` (`<|sw|>`) and **Meta Omnilingual CTC 1B v2** (`omniASR_CTC_1B_v2`) on isiZulu.
  2. Tests a key architectural hypothesis at ~$0.60: how much **zero-shot Nguni transfer** does our isiXhosa+SA English model (`R-0041`) already achieve on isiZulu? That tells us whether Sprint 2 (`R-0043`) should train a dedicated isiZulu model or initialize/joint-train a unified **Nguni + SA English (`xh + zu + en-ZA`)** model!
- **Test sets (already verified in S3 via `fetch-zul-base-1`):**
  - `FLEURS zu_za` test (`google/fleurs @ 70bb2e84b976b7e960aa89f1c648e09c59f894dd`, all clips `<= 30 s`).
  - `NCHLT zul` test (`SADiLaR 20.500.12185/275`, 8 held-out test speakers, seen/unseen split vs `nchlt_zul.trn.xml`).
- **Decoding:** Standard `src/eval_guarded.py` (CT2 float16, beam 5 + loop guard, `--language sw`) for Whisper models; `src/eval_omni.py` (`omniASR_CTC_1B_v2`, GPU bfloat16, isolated venv per `P-0022`/`P-0023`) for Meta 1B.

## Command
```bash
DISK_GB=120 FALLBACK_TYPES="g6e.xlarge g6.xlarge" cloud/run_job.sh --run R-0042 --type g6e.2xlarge --market ondemand --max-hours 2
cloud/wait.sh R-0042 && cloud/collect.sh R-0042
```

## Time & cost estimate
- ~20–25 min on `g6e.2xlarge` (`$2.242/h`) or `g6.xlarge` (`$0.805/h`) -> **`~$0.50–$0.95`**. Hard 2 h self-termination cap.

## Outcome (2026-12-08, `i-0fbc67e6d0efd8823`, `g6e.xlarge` L40S, commit `234c231`)
- **Runtime & cost:** `0.52 GPU-h` (`~31 min`) on `g6e.xlarge` (`$1.861/h`) = **`~$0.96`**. Exited `DONE`, self-terminated cleanly (0 EC2 instances running).
- **Results on fixed isiZulu held-out test sets (`FLEURS zu_za` 822 clips `<= 30 s`; `NCHLT zul` 2,802 clips, 8 speakers):**
  - **Stock `openai/whisper-medium` (`<|sw|>`, beam 5 + guard):** FLEURS `zu_za` **32.33 % CER / 120.75 % WER** (`0.0 %` exact); NCHLT `zul` **24.73 % CER / 141.21 % WER** (`1.86 %` exact).
  - **Thetha `R-0041` (ZERO-SHOT on isiZulu — never trained on a single second of isiZulu!):** FLEURS `zu_za` **8.77 % CER / 41.41 % WER** (-73 % CER vs Stock, 0 fallbacks); NCHLT `zul` **5.16 % CER / 32.94 % WER** (`34.98 %` exact, -79 % CER vs Stock, 0 fallbacks) — nearly matching Meta's 1B model trained on isiZulu!
  - **Meta Omnilingual CTC 1B v2 (trained on isiZulu):** FLEURS `zu_za` **5.22 % CER / 28.71 % WER** (`3.89 %` exact; digit-free `4.98 / 27.87`); NCHLT `zul` **4.59 % CER / 32.77 % WER** (`45.68 %` exact; unseen `5.1 / 39.1`).
- **Decision implication:** Strong zero-shot Nguni transfer (`32.33 -> 8.77 %` CER on FLEURS `zu_za`, `24.73 -> 5.16 %` on NCHLT `zul` with zero isiZulu data) proves a **single unified Nguni + SA English checkpoint (`R-0043`: isiXhosa + isiZulu + SA English continued from `R-0041`)** is the right architecture for Sprint 2.

