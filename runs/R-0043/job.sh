#!/bin/bash
# R-0043: Thetha Nguni v1 — unified isiXhosa + isiZulu + SA English (whisper-medium, continued from R-0041).
# Runs on g6e.4xlarge ($3.01/h < $5/h, 16 vCPU + 128 GB RAM + NVIDIA L40S 48 GB + --tf32).
#   DISK_GB=320 FALLBACK_TYPES="g6e.2xlarge g6e.xlarge" cloud/run_job.sh --run R-0043 --type g6e.4xlarge --market ondemand --max-hours 6
set -euo pipefail
export AWS_DEFAULT_REGION=us-east-1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | head -2
quiet() { grep --line-buffered -vE "^\s*$"; }
source cloud/node/test_data.sh
export CT2_USE_MKL=0
MODELS="s3://$BUCKET/models"; CKS3="s3://$BUCKET/jobs/R-0043/checkpoints"
mkdir -p out/model model/checkpoints

echo "=== $(date -u +%T) software"
setup_ct2
BASE=init/R-0041
if aws s3 ls "$MODELS/R-0043/COMPLETE" >/dev/null 2>&1; then TRAINED=1; else TRAINED=0; fi

echo "=== $(date -u +%T) data"
FZ=data/fleurs_zu_za
TZ=data/nchlt_zul/transcriptions
mkdir -p $FZ/audio $TZ

if [ $TRAINED = 0 ]; then
  aws s3 ls "$MODELS/R-0041/COMPLETE" >/dev/null || { echo "R-0041 missing in S3"; exit 1; }
  aws s3 ls "s3://$BUCKET/datasets/nchlt_eng/COMPLETE" >/dev/null || { echo "nchlt_eng missing in S3"; exit 1; }
  aws s3 ls "s3://$BUCKET/datasets/nchlt_zul/COMPLETE" >/dev/null || { echo "nchlt_zul missing in S3"; exit 1; }
  aws s3 ls "s3://$BUCKET/datasets/fleurs_zu_za/COMPLETE" >/dev/null || { echo "fleurs_zu_za missing in S3"; exit 1; }
  aws s3 sync "$MODELS/R-0041/" "$BASE/" --only-show-errors --exclude COMPLETE
  get_fleurs train dev test
fi
get_test_sets
# FLEURS zu_za (train/dev/test when training, test always)
aws s3 cp "s3://$BUCKET/datasets/fleurs_zu_za/train.tsv" $FZ/ --only-show-errors
aws s3 cp "s3://$BUCKET/datasets/fleurs_zu_za/dev.tsv" $FZ/ --only-show-errors
aws s3 cp "s3://$BUCKET/datasets/fleurs_zu_za/test.tsv" $FZ/ --only-show-errors
aws s3 cp "s3://$BUCKET/datasets/fleurs_zu_za/audio/test.tar.gz" $FZ/audio/ --only-show-errors
tar xzf $FZ/audio/test.tar.gz -C $FZ/audio/
# NCHLT English + NCHLT isiZulu transcriptions always
aws s3 sync "s3://$BUCKET/datasets/nchlt_eng/extracted/nchlt_eng/transcriptions/" data/nchlt_eng/transcriptions/ --only-show-errors
aws s3 sync "s3://$BUCKET/datasets/nchlt_zul/extracted/transcriptions/" $TZ/ --only-show-errors

if [ $TRAINED = 0 ]; then
  for s in train dev; do
    aws s3 cp "s3://$BUCKET/datasets/fleurs_zu_za/audio/$s.tar.gz" $FZ/audio/ --only-show-errors
    tar xzf $FZ/audio/$s.tar.gz -C $FZ/audio/
  done
  # Parallel S3 syncs on 16 vCPUs to cut startup time sharply
  aws s3 sync "s3://$BUCKET/datasets/nchlt_xho/extracted/nchlt_xho/" data/nchlt_xho/ --only-show-errors &
  aws s3 sync "s3://$BUCKET/datasets/nchlt_zul/extracted/" data/nchlt_zul/ --only-show-errors &
  aws s3 sync "s3://$BUCKET/datasets/nchlt_eng/extracted/nchlt_eng/" data/nchlt_eng/ --only-show-errors &
  aws s3 sync "s3://$BUCKET/datasets/swivuriso_xho_16k/" $S/ --only-show-errors &
  aws s3 sync "s3://$BUCKET/datasets/swivuriso_xho_long/" data/swiv_long/ --only-show-errors &
  wait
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
TZ, FZ = "data/nchlt_zul/transcriptions", "data/fleurs_zu_za"
texts = {normalise(c["text"]) for c in nchlt.load_split(f"{T}/nchlt_xho.tst.xml", "data")}
texts |= {normalise(c["text"]) for c in nchlt.load_split(f"{TZ}/nchlt_zul.tst.xml", "data")}
for base in (F, FZ):
    for s in ("dev", "test"):
        texts |= {normalise(c["text"]) for c in fleurs.load_split(f"{base}/{s}.tsv", "")}
for s in ("dev", "dev_test"):
    texts |= {c["text"] for c in swivuriso.load_split(f"{S}/{s}.tsv", S)}
open("data/test_texts.txt", "w", encoding="utf-8").write("\n".join(sorted(t for t in texts if t)) + "\n")
print(f"{len(texts)} test/dev sentences kept out of training")
PY
else
  for spk in $(python -c "import sys; sys.path.insert(0, 'src'); import nchlt; print(' '.join(sorted({c['path'].split('/')[-2] for c in nchlt.load_split('data/nchlt_eng/transcriptions/nchlt_eng.tst.xml', 'data')})))"); do
    aws s3 sync "s3://$BUCKET/datasets/nchlt_eng/extracted/nchlt_eng/audio/$spk/" "data/nchlt_eng/audio/$spk/" --only-show-errors
  done
  for spk in $(python -c "import sys; sys.path.insert(0, 'src'); import nchlt; print(' '.join(sorted({c['path'].split('/')[-2] for c in nchlt.load_split('$TZ/nchlt_zul.tst.xml', 'data')})))"); do
    aws s3 sync "s3://$BUCKET/datasets/nchlt_zul/extracted/audio/$spk/" "data/nchlt_zul/audio/$spk/" --only-show-errors
  done
fi

RECIPE="--xml $T/nchlt_xho.trn.xml --root data --fleurs-tsv $F/train.tsv --fleurs-audio $F/audio/train
  --fleurs-dev-tsv $F/dev.tsv --fleurs-dev-audio $F/audio/dev --fleurs-dev-clips 0
  --swivuriso-tsv data/swiv_all_train.tsv --swivuriso-audio $S --exclude-texts data/test_texts.txt
  --swivuriso-dev-tsv $S/dev.tsv --swivuriso-dev-audio $S --swivuriso-dev-per-speaker 22 --swivuriso-dev-max-tokens 220
  --extra-xml $TZ/nchlt_zul.trn.xml --extra-fleurs $FZ/train.tsv:$FZ/audio/train --extra-fleurs-repeat 2
  --extra-fleurs-dev $FZ/dev.tsv:$FZ/audio/dev
  --soapies-root data/soapies_engxho
  --english-xml data/nchlt_eng/transcriptions/nchlt_eng.trn.xml --english-hours 5 --english-sw-hours 15
  --normalise-english --stitch 20000 --stitch-rms-match --stitch-max-part-seconds 12 --no-stitch-text-log
  --model $BASE --language sw --lr 8e-6 --warmup 300 --lr-scheduler cosine --generation-max-length 225
  --select-on nguni --count-runaways --save-total-limit 3 --check-audio --tf32 --num-workers 8
  --spec-augment --mask-time-prob 0.05 --mask-time-length 10 --mask-time-min-masks 2
  --mask-feature-prob 0.10 --mask-feature-length 8 --mask-feature-min-masks 1"

logged() {
  local name=$1; shift
  "$@" > out/$name.log 2>&1 && return 0
  echo "!!! $name failed; last 40 lines of out/$name.log:"; tail -n 40 out/$name.log; return 1
}

if [ $TRAINED = 0 ]; then
  echo "=== $(date -u +%T) preflight 1/3: split, leak filter, isiZulu + isiXhosa + SA English audio check"
  logged split_check python src/train.py $RECIPE --split-only --out /tmp/split
  python - <<'PY'
import json
d = json.load(open("/tmp/split/data_split.json"))
assert d["extra_xml_train_clips"] > 30000, f"expected >30k NCHLT zul train clips, got {d.get('extra_xml_train_clips')}"
assert d["extra_fleurs_train_clips"] > 4000, f"expected >4k FLEURS zul (2x) clips, got {d.get('extra_fleurs_train_clips')}"
assert d["fleurs_zul_dev_clips_scored"] > 200, f"expected >200 FLEURS zul dev clips, got {d.get('fleurs_zul_dev_clips_scored')}"
assert d["stitched_clips"] == 20000, f"expected 20000 stitched clips, got {d['stitched_clips']}"
first = json.loads(open("/tmp/split/stitched.jsonl", encoding="utf-8").readline())
assert "text" not in first, "stitched.jsonl must not contain raw text"
print("split preflight OK:", {k: d[k] for k in ("train_clips", "train_hours", "extra_xml_train_hours",
      "extra_fleurs_train_hours", "fleurs_zul_dev_clips_scored", "english_sw_train_hours", "stitched_clips")})
PY

  echo "=== $(date -u +%T) preflight 2/3: full recipe, batch 8 x 4, 16 longest transcripts, 2 steps, all 5 dev sets"
  BATCH="--batch-size 8 --grad-accum 4"
  PRE="--train-longest 16 --max-steps 2 --eval-every 2 --warmup 1 --dev-clips 8 --fleurs-dev-clips 8 --swivuriso-dev-per-speaker 1"
  if ! logged recipe_check python src/train.py $RECIPE $BATCH $PRE --out /tmp/pre; then
    echo "=== batch 8 x 4 failed: trying 4 x 8"
    rm -rf /tmp/pre; BATCH="--batch-size 4 --grad-accum 8"
    logged recipe_check_4x8 python src/train.py $RECIPE $BATCH $PRE --out /tmp/pre
  fi
  python - <<'PY'
import json
h = json.load(open("/tmp/pre/log_history.json"))
keys = {k for x in h for k in x}
need = {"eval_nchlt_cer", "eval_fleurs_cer", "eval_fleurs_zul_cer", "eval_swivuriso_cer", "eval_soapies_cer", "eval_combined_cer"}
assert need <= keys, f"missing in log: {need - keys}"
print("recipe preflight OK:", sorted(need))
PY

  echo "=== $(date -u +%T) preflight 3/3: int8 copy + guarded evaluator smoke check"
  logged int8_check python src/make_ct2.py convert --model /tmp/pre/final --out /tmp/pre-int8 --quantization int8
  logged guard_check_zul python src/eval_guarded.py --model /tmp/pre/final --cache /tmp/pre-ct2 --quantization float16 \
    --device cuda --compute-type float16 --limit 3 --fleurs-tsv $FZ/test.tsv --fleurs-audio $FZ/audio/test --out /tmp/pre-eval/zul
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

  echo "=== $(date -u +%T) R-0043: Thetha Nguni v1, 4000 steps ($BATCH, --tf32), eval every 500"
  python src/train.py $RECIPE $BATCH --out model --max-steps 4000 --eval-every 500 --dev-clips 600 2>&1 \
    | quiet | tee -a out/train.log
  kill $MIRROR 2>/dev/null || true
  mirror || echo "--- final checkpoint mirror failed"
  cp model/log_history.json model/data_split.json out/model/
  aws s3 sync out/model "s3://$BUCKET/jobs/R-0043/out/model/" --only-show-errors
  aws s3 cp out/train.log "s3://$BUCKET/jobs/R-0043/out/train.log" --only-show-errors
  aws s3 sync model/final "$MODELS/R-0043/" --only-show-errors
  date -u +%FT%TZ | aws s3 cp - "$MODELS/R-0043/COMPLETE"
  FINAL=model/final
else
  echo "=== $(date -u +%T) R-0043 already trained (S3 models/R-0043/COMPLETE): evaluations only"
  aws s3 sync "$MODELS/R-0043/" model/final/ --only-show-errors --exclude COMPLETE
  FINAL=model/final
fi

FP16=$(python src/make_ct2.py convert --model $FINAL --out models/R-0043-fp16 --quantization float16 | tail -n 1)
[ -f out/gpu_fp16_beam5/eval_fleurs_zul/metrics.json ] || aws s3 sync "s3://$BUCKET/jobs/R-0043/out/" out/ --only-show-errors \
  --exclude "*" --include "gpu_fp16_beam5/*" --include "gpu_fp16_beam5.*.log"
G="python src/eval_guarded.py --model $FP16 --device cuda --compute-type float16 --beam-size 5 --language sw"

echo "=== $(date -u +%T) R-0043 scoring 1/2: isiZulu (FLEURS zu_za + NCHLT zul) + SA English (<|sw|>)"
[ -f out/gpu_fp16_beam5/eval_fleurs_zul/metrics.json ] || \
  $G --fleurs-tsv $FZ/test.tsv --fleurs-audio $FZ/audio/test --train-fleurs-tsv $FZ/train.tsv \
    --label "R-0043 Nguni v1 CT2 float16, beam 5 + guard" --out out/gpu_fp16_beam5/eval_fleurs_zul 2>&1 | quiet | tee out/gpu_fp16_beam5.fleurs_zul.log
[ -f out/gpu_fp16_beam5/eval_nchlt_zul/metrics.json ] || \
  $G --xml $TZ/nchlt_zul.tst.xml --root data --train-xml $TZ/nchlt_zul.trn.xml \
    --label "R-0043 Nguni v1 CT2 float16, beam 5 + guard" --out out/gpu_fp16_beam5/eval_nchlt_zul 2>&1 | quiet | tee out/gpu_fp16_beam5.nchlt_zul.log
[ -f out/gpu_fp16_beam5/eval_nchlt_eng_sw/metrics.json ] || \
  $G --xml data/nchlt_eng/transcriptions/nchlt_eng.tst.xml --root data --train-xml data/nchlt_eng/transcriptions/nchlt_eng.trn.xml \
    --label "R-0043 Nguni v1 CT2 float16, beam 5 + guard (<|sw|>)" --out out/gpu_fp16_beam5/eval_nchlt_eng_sw 2>&1 | quiet | tee out/gpu_fp16_beam5.nchlt_eng_sw.log

echo "=== $(date -u +%T) R-0043 scoring 2/2: isiXhosa (Swivuriso, FLEURS, NCHLT) + Soapies CS"
pids=(); logs=()
for set in nchlt fleurs swivuriso soapies; do
  [ -f out/gpu_fp16_beam5/eval_$set/metrics.json ] && { echo "$set: already scored"; continue; }
  $G ${SET_ARGS[$set]} $SEEN --label "R-0043 Nguni v1 CT2 float16, beam 5 + guard" \
    --out out/gpu_fp16_beam5/eval_$set > out/gpu_fp16_beam5.$set.log 2>&1 & pids+=($!)
  logs+=(out/gpu_fp16_beam5.$set.log)
done
if [ ${#pids[@]} -gt 0 ]; then
  ( while sleep 60; do echo "--- $(date -u +%T) GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | head -n 1) |$(
      for f in "${logs[@]}"; do echo -n " $(basename $f .log): $(grep -o '[0-9]*/[0-9]* clips' $f | tail -n 1)"; done)"; done ) & mon=$!
  fail=0; for p in "${pids[@]}"; do wait $p || fail=1; done; kill $mon 2>/dev/null || true
  for f in "${logs[@]}"; do if grep -q "^{" $f; then grep "^{" $f; else echo "!!! $f:"; tail -n 30 $f; fi; done
  [ $fail -eq 0 ]
fi

echo "=== $(date -u +%T) int8 copy -> S3 models/R-0043-int8/"
if ! aws s3 ls "$MODELS/R-0043-int8/COMPLETE" >/dev/null 2>&1; then
  python src/make_ct2.py convert --model $FINAL --out models/R-0043-int8 --quantization int8 | tail -n 1
  aws s3 sync models/R-0043-int8/ "$MODELS/R-0043-int8/" --only-show-errors
  date -u +%FT%TZ | aws s3 cp - "$MODELS/R-0043-int8/COMPLETE"
fi
echo "=== $(date -u +%T) R-0043 done"
