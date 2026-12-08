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
