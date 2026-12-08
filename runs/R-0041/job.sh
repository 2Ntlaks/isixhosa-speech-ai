#!/bin/bash
# R-0041 on one GPU node (L40S 48 GB, g6e.xlarge; g6e.2xlarge fallback):
# Sprint 1 (D-0036): continue from R-0035 (whisper-medium, 309.7 h isiXhosa) with NCHLT SA English (CC BY 3.0)
# + 35,000 RMS-matched stitched isiXhosa+SA English clips so <|sw|> handles pure isiXhosa, mixed code-switching,
# and pure SA English in one unified mode. Soapies (research-only) is dev/test ONLY, never trained on (D-0016).
#   DISK_GB=300 FALLBACK_TYPES="g6e.2xlarge" cloud/run_job.sh --run R-0041 --type g6e.xlarge --market ondemand --max-hours 5
set -euo pipefail
export AWS_DEFAULT_REGION=us-east-1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | head -2
quiet() { grep --line-buffered -vE "^\s*$"; }
source cloud/node/test_data.sh
export CT2_USE_MKL=0
MODELS="s3://$BUCKET/models"; CKS3="s3://$BUCKET/jobs/R-0041/checkpoints"
mkdir -p out/model model/checkpoints

echo "=== $(date -u +%T) software"
setup_ct2
BASE=init/R-0035
if aws s3 ls "$MODELS/R-0041/COMPLETE" >/dev/null 2>&1; then TRAINED=1; else TRAINED=0; fi

echo "=== $(date -u +%T) data"
if [ $TRAINED = 0 ]; then
  aws s3 ls "$MODELS/R-0035/COMPLETE" >/dev/null || { echo "R-0035 model missing in S3"; exit 1; }
  aws s3 ls "s3://$BUCKET/datasets/nchlt_eng/COMPLETE" >/dev/null || { echo "nchlt_eng missing in S3"; exit 1; }
  aws s3 sync "$MODELS/R-0035/" "$BASE/" --only-show-errors --exclude COMPLETE
  get_fleurs train dev test
fi
get_test_sets
aws s3 sync "s3://$BUCKET/datasets/nchlt_eng/extracted/nchlt_eng/transcriptions/" data/nchlt_eng/transcriptions/ --only-show-errors
if [ $TRAINED = 0 ]; then
  aws s3 sync "s3://$BUCKET/datasets/nchlt_xho/extracted/nchlt_xho/" data/nchlt_xho/ --only-show-errors
  aws s3 sync "s3://$BUCKET/datasets/nchlt_eng/extracted/nchlt_eng/" data/nchlt_eng/ --only-show-errors
  aws s3 ls "s3://$BUCKET/datasets/swivuriso_xho_16k/COMPLETE" >/dev/null || { echo "prepared Swivuriso copy missing in S3"; exit 1; }
  aws s3 sync "s3://$BUCKET/datasets/swivuriso_xho_16k/" $S/ --only-show-errors
  aws s3 sync "s3://$BUCKET/datasets/swivuriso_xho_long/" data/swiv_long/ --only-show-errors
  cp $S/summary.json out/swivuriso_summary.json
  echo "audio: $(find data -name '*.wav' | wc -l) wav files"; df -h / | tail -1
  python - <<'PY'
import csv
csv.field_size_limit(10 ** 8)
FIELDS = ["id", "speaker", "type", "domain", "duration", "file", "text", "raw"]
short = list(csv.DictReader(open("data/swivuriso_16k/train.tsv", encoding="utf-8", newline=""), delimiter="\t"))
pieces = list(csv.DictReader(open("data/swiv_long/pieces.tsv", encoding="utf-8", newline=""), delimiter="\t"))
rows = short + [{**{k: p[k] for k in FIELDS if k in p}, "file": "../swiv_long/" + p["file"], "raw": p["text"]} for p in pieces]
with open("data/swiv_all_train.tsv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, FIELDS, delimiter="\t", extrasaction="ignore"); w.writeheader(); w.writerows(rows)
print(f"Swivuriso training rows: {len(short)} short clips + {len(pieces)} long-clip pieces")
PY
  python - <<'PY'
import sys
sys.path.insert(0, "src")
import fleurs, nchlt, swivuriso
from scoring import normalise
T, F, S = "data/nchlt_xho/transcriptions", "data/fleurs_xh_za", "data/swivuriso_16k"
texts = {normalise(c["text"]) for c in nchlt.load_split(f"{T}/nchlt_xho.tst.xml", "data")}
for s in ("dev", "test"):
    texts |= {normalise(c["text"]) for c in fleurs.load_split(f"{F}/{s}.tsv", "")}
for s in ("dev", "dev_test"):
    texts |= {c["text"] for c in swivuriso.load_split(f"{S}/{s}.tsv", S)}
open("data/test_texts.txt", "w", encoding="utf-8").write("\n".join(sorted(t for t in texts if t)) + "\n")
print(f"{len(texts)} test/dev sentences kept out of training")
PY
else
  # Sync only NCHLT English test speakers if we skipped full training sync
  if [ -f data/nchlt_eng/transcriptions/nchlt_eng.tst.xml ]; then
    for spk in $(python -c "import sys; sys.path.insert(0, 'src'); import nchlt; print(' '.join(sorted({c['path'].split('/')[-2] for c in nchlt.load_split('data/nchlt_eng/transcriptions/nchlt_eng.tst.xml', 'data')})))"); do
      aws s3 sync "s3://$BUCKET/datasets/nchlt_eng/extracted/nchlt_eng/audio/$spk/" "data/nchlt_eng/audio/$spk/" --only-show-errors
    done
  fi
fi

RECIPE="--xml $T/nchlt_xho.trn.xml --root data --fleurs-tsv $F/train.tsv --fleurs-audio $F/audio/train
  --fleurs-dev-tsv $F/dev.tsv --fleurs-dev-audio $F/audio/dev --fleurs-dev-clips 0
  --swivuriso-tsv data/swiv_all_train.tsv --swivuriso-audio $S --exclude-texts data/test_texts.txt
  --swivuriso-dev-tsv $S/dev.tsv --swivuriso-dev-audio $S --swivuriso-dev-per-speaker 22 --swivuriso-dev-max-tokens 220
  --soapies-root data/soapies_engxho
  --english-xml data/nchlt_eng/transcriptions/nchlt_eng.trn.xml --english-hours 5 --english-sw-hours 15
  --normalise-english --stitch 35000 --stitch-rms-match --stitch-max-part-seconds 12 --no-stitch-text-log
  --model $BASE --language sw --lr 5e-6 --warmup 200 --lr-scheduler cosine --generation-max-length 225
  --select-on soapies+swivuriso+fleurs --count-runaways --save-total-limit 3 --check-audio
  --spec-augment --mask-time-prob 0.05 --mask-time-length 10 --mask-time-min-masks 2
  --mask-feature-prob 0.10 --mask-feature-length 8 --mask-feature-min-masks 1"

logged() {
  local name=$1; shift
  "$@" > out/$name.log 2>&1 && return 0
  echo "!!! $name failed; last 40 lines of out/$name.log:"; tail -n 40 out/$name.log; return 1
}

if [ $TRAINED = 0 ]; then
  echo "=== $(date -u +%T) preflight 1/3: split, leak filter, stitch count, no raw text in stitched.jsonl, audio check"
  logged split_check python src/train.py $RECIPE --split-only --out /tmp/split
  python - <<'PY'
import json
d = json.load(open("/tmp/split/data_split.json"))
assert d["swivuriso_train_clips"] == 52960, f"Swivuriso count changed: {d['swivuriso_train_clips']}"
assert d["stitched_clips"] == 35000, f"expected 35000 stitched clips, got {d['stitched_clips']}"
assert d["english_train_hours"] >= 4.5, f"expected >= 4.5h <|en|> English, got {d['english_train_hours']}"
assert d["english_sw_train_hours"] >= 14.5, f"expected >= 14.5h <|sw|> English, got {d['english_sw_train_hours']}"
assert d["soapies_dev_clips_scored"] > 100, f"Soapies dev too small: {d['soapies_dev_clips_scored']}"
first = json.loads(open("/tmp/split/stitched.jsonl", encoding="utf-8").readline())
assert "text" not in first, "stitched.jsonl must not contain raw Swivuriso text"
print("split preflight OK:", {k: d[k] for k in ("train_clips", "train_hours", "english_train_hours",
      "english_sw_train_hours", "stitched_clips", "stitched_hours", "soapies_dev_clips_scored")})
PY

  echo "=== $(date -u +%T) preflight 2/3: full recipe, batch 8 x 4, 16 longest transcripts, 2 steps, all 4 dev sets"
  BATCH="--batch-size 8 --grad-accum 4"
  PRE="--train-longest 16 --max-steps 2 --eval-every 2 --warmup 1 --dev-clips 8 --fleurs-dev-clips 8 --swivuriso-dev-per-speaker 1"
  if ! logged recipe_check python src/train.py $RECIPE $BATCH $PRE --out /tmp/pre; then
    echo "=== batch 8 x 4 failed (above): trying 4 x 8 (same 32 clips per step)"
    rm -rf /tmp/pre; BATCH="--batch-size 4 --grad-accum 8"
    logged recipe_check_4x8 python src/train.py $RECIPE $BATCH $PRE --out /tmp/pre
  fi
  python - <<'PY'
import json
h = json.load(open("/tmp/pre/log_history.json"))
keys = {k for x in h for k in x}
need = {"eval_nchlt_cer", "eval_fleurs_cer", "eval_swivuriso_cer", "eval_soapies_cer", "eval_combined_cer"}
assert need <= keys, f"missing in the log: {need - keys}"
c = json.load(open("/tmp/pre/final/config.json"))
assert c["apply_spec_augment"] and c["mask_feature_prob"] == 0.1, "SpecAugment not saved in model config"
print("recipe preflight OK:", sorted(need))
PY

  echo "=== $(date -u +%T) preflight 3/3: int8 copy + guarded evaluator smoke check (3 clips per set)"
  logged int8_check python src/make_ct2.py convert --model /tmp/pre/final --out /tmp/pre-int8 --quantization int8
  for set in nchlt fleurs swivuriso soapies; do
    logged guard_check_$set python src/eval_guarded.py --model /tmp/pre/final --cache /tmp/pre-ct2 --quantization float16 \
      --device cuda --compute-type float16 --limit 3 ${SET_ARGS[$set]} --out /tmp/pre-eval/$set
  done
  CUDA_VISIBLE_DEVICES="" logged guard_check_int8 python src/eval_guarded.py --model /tmp/pre-int8 --device cpu \
    --compute-type int8 --limit 1 ${SET_ARGS[nchlt]} --out /tmp/pre-eval/int8
  rm -rf /tmp/pre /tmp/pre-int8 /tmp/pre-ct2 /tmp/pre-eval /tmp/split
  echo "$BATCH" > out/batch.txt
  echo "=== $(date -u +%T) preflight passed ($BATCH)"

  aws s3 sync "$CKS3/" model/checkpoints/ --only-show-errors
  mirror() {
    local d n
    for d in model/checkpoints/checkpoint-*; do
      [ -f "$d/trainer_state.json" ] && [ ! -f "$d/.in_s3" ] || continue
      n=$(basename $d)
      aws s3 sync "$d" "$CKS3/$n/" --exclude trainer_state.json --exclude .in_s3 --only-show-errors || return 1
      aws s3 cp "$d/trainer_state.json" "$CKS3/$n/" --only-show-errors || return 1
      touch "$d/.in_s3"
    done
    for n in $(aws s3 ls "$CKS3/" | awk '{print $2}' | tr -d /); do
      [ -d "model/checkpoints/$n" ] || aws s3 rm "$CKS3/$n/" --recursive --only-show-errors || return 1
    done
  }
  ( while sleep 300; do mirror || echo "--- $(date -u +%T) checkpoint mirror failed; retrying in 5 min"; done ) & MIRROR=$!

  echo "=== $(date -u +%T) R-0041: continue from R-0035, 3000 steps ($BATCH), eval every 500"
  python src/train.py $RECIPE $BATCH --out model --max-steps 3000 --eval-every 500 --dev-clips 600 2>&1 \
    | quiet | tee -a out/train.log
  kill $MIRROR 2>/dev/null || true
  mirror || echo "--- final checkpoint mirror failed (model upload below does not depend on it)"
  cp model/log_history.json model/data_split.json out/model/
  aws s3 sync out/model "s3://$BUCKET/jobs/R-0041/out/model/" --only-show-errors
  aws s3 cp out/train.log "s3://$BUCKET/jobs/R-0041/out/train.log" --only-show-errors
  aws s3 sync model/final "$MODELS/R-0041/" --only-show-errors
  date -u +%FT%TZ | aws s3 cp - "$MODELS/R-0041/COMPLETE"
  FINAL=model/final
else
  echo "=== $(date -u +%T) R-0041 already trained (S3 models/R-0041/COMPLETE): evaluations only"
  aws s3 sync "$MODELS/R-0041/" model/final/ --only-show-errors --exclude COMPLETE
  FINAL=model/final
fi
FP16=$(python src/make_ct2.py convert --model $FINAL --out models/R-0041-fp16 --quantization float16 | tail -n 1)

[ -f out/gpu_fp16_beam5/eval_nchlt/metrics.json ] || aws s3 sync "s3://$BUCKET/jobs/R-0041/out/" out/ --only-show-errors \
  --exclude "*" --include "gpu_fp16_beam5/*" --include "gpu_fp16_beam5.*.log"
G="python src/eval_guarded.py --model $FP16 --device cuda --compute-type float16"
guarded() {
  local pids=() logs=() set fail=0 p f mon
  for set in nchlt fleurs swivuriso soapies; do
    [ -f out/gpu_fp16_beam$1/eval_$set/metrics.json ] && { echo "$set: already scored"; continue; }
    $G --beam-size $1 ${SET_ARGS[$set]} $SEEN --label "R-0041 CT2 float16, beam $1 + loop guard" \
      --out out/gpu_fp16_beam$1/eval_$set > out/gpu_fp16_beam$1.$set.log 2>&1 & pids+=($!)
    logs+=(out/gpu_fp16_beam$1.$set.log)
  done
  [ ${#pids[@]} -gt 0 ] || return 0
  ( while sleep 60; do echo "--- $(date -u +%T) GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | head -n 1) |$(
      for f in "${logs[@]}"; do echo -n " $(basename $f .log): $(grep -o '[0-9]*/[0-9]* clips' $f | tail -n 1)"; done)"; done ) &
  mon=$!
  for p in "${pids[@]}"; do wait $p || fail=1; done
  kill $mon 2>/dev/null || true
  for f in "${logs[@]}"; do if grep -q "^{" $f; then grep "^{" $f; else echo "!!! $f:"; tail -n 30 $f; fi; done
  return $fail
}

echo "=== $(date -u +%T) R-0041 scoring 1/2: loop guard, beam 5, four isiXhosa+CS sets"
guarded 5

# Optional SA English test set scoring (proves unified <|sw|> mode handles pure SA English too!)
if [ -f data/nchlt_eng/transcriptions/nchlt_eng.tst.xml ]; then
  echo "=== $(date -u +%T) R-0041 scoring 2/2: NCHLT SA English test (<|sw|> and <|en|>, beam 5 + loop guard)"
  for lang in sw en; do
    [ -f out/gpu_fp16_beam5/eval_nchlt_eng_$lang/metrics.json ] && continue
    $G --beam-size 5 --language $lang --xml data/nchlt_eng/transcriptions/nchlt_eng.tst.xml --root data \
      --train-xml data/nchlt_eng/transcriptions/nchlt_eng.trn.xml \
      --label "R-0041 CT2 float16, beam 5 + loop guard (<|$lang|>)" \
      --out out/gpu_fp16_beam5/eval_nchlt_eng_$lang 2>&1 | quiet | tee out/gpu_fp16_beam5.nchlt_eng_$lang.log
  done
fi

echo "=== $(date -u +%T) int8 copy with processor files and tokenizer.json (P-0020) -> S3 models/R-0041-int8/"
if ! aws s3 ls "$MODELS/R-0041-int8/COMPLETE" >/dev/null 2>&1; then
  python src/make_ct2.py convert --model $FINAL --out models/R-0041-int8 --quantization int8 | tail -n 1
  aws s3 sync models/R-0041-int8/ "$MODELS/R-0041-int8/" --only-show-errors
  date -u +%FT%TZ | aws s3 cp - "$MODELS/R-0041-int8/COMPLETE"
fi
echo "=== $(date -u +%T) R-0041 done"
