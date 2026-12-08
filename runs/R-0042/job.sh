#!/bin/bash
# R-0042: isiZulu baselines & Nguni zero-shot transfer benchmark on FLEURS zu_za + NCHLT zul test sets.
# Scores: (1) Stock openai/whisper-medium (<|sw|>), (2) Thetha R-0041 zero-shot (<|sw|>), (3) Meta Omnilingual CTC 1B v2.
#   DISK_GB=120 FALLBACK_TYPES="g6e.xlarge g6.xlarge" cloud/run_job.sh --run R-0042 --type g6e.2xlarge --market ondemand --max-hours 2
set -euo pipefail
export AWS_DEFAULT_REGION=us-east-1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | head -2
source cloud/node/test_data.sh
export CT2_USE_MKL=0
BASE_REV=abdf7c39ab9d0397620ccaea8974cc764cd0953e
OMNI_COMMIT=81f51e224ce9e74b02cc2a3eaf21b2d91d743455

echo "=== $(date -u +%T) software"
setup_ct2

echo "=== $(date -u +%T) isiZulu test data from S3"
aws s3 ls "s3://$BUCKET/datasets/fleurs_zu_za/COMPLETE" >/dev/null || { echo "fleurs_zu_za missing in S3"; exit 1; }
aws s3 ls "s3://$BUCKET/datasets/nchlt_zul/COMPLETE" >/dev/null || { echo "nchlt_zul missing in S3"; exit 1; }
aws s3 ls "s3://$BUCKET/models/R-0041/COMPLETE" >/dev/null || { echo "R-0041 missing in S3"; exit 1; }

FZ=data/fleurs_zu_za
TZ=data/nchlt_zul/transcriptions
mkdir -p $FZ/audio $TZ
aws s3 cp "s3://$BUCKET/datasets/fleurs_zu_za/train.tsv" $FZ/ --only-show-errors
aws s3 cp "s3://$BUCKET/datasets/fleurs_zu_za/test.tsv" $FZ/ --only-show-errors
aws s3 cp "s3://$BUCKET/datasets/fleurs_zu_za/audio/test.tar.gz" $FZ/audio/ --only-show-errors
tar xzf $FZ/audio/test.tar.gz -C $FZ/audio/

aws s3 sync "s3://$BUCKET/datasets/nchlt_zul/extracted/transcriptions/" $TZ/ --only-show-errors
for spk in $(python -c "import sys; sys.path.insert(0, 'src'); import nchlt; print(' '.join(sorted({c['path'].split('/')[-2] for c in nchlt.load_split('$TZ/nchlt_zul.tst.xml', 'data')})))"); do
  aws s3 sync "s3://$BUCKET/datasets/nchlt_zul/extracted/audio/$spk/" "data/nchlt_zul/audio/$spk/" --only-show-errors
done
echo "NCHLT zul test wavs: $(find data/nchlt_zul/audio -name '*.wav' | wc -l); FLEURS zu_za test: $(ls $FZ/audio/test | wc -l)"

Z_NCHLT="--xml $TZ/nchlt_zul.tst.xml --root data --train-xml $TZ/nchlt_zul.trn.xml"
Z_FLEURS="--fleurs-tsv $FZ/test.tsv --fleurs-audio $FZ/audio/test --train-fleurs-tsv $FZ/train.tsv"

echo "=== $(date -u +%T) download stock whisper-medium + R-0041"
timeout 1800 python -c "from huggingface_hub import snapshot_download as d; d('openai/whisper-medium', revision='$BASE_REV', local_dir='models/stock-medium', allow_patterns=['*.json', '*.txt', 'model.safetensors'])" >/dev/null
aws s3 sync "s3://$BUCKET/models/R-0041/" models/R-0041/ --only-show-errors --exclude COMPLETE

STOCK_FP16=$(python src/make_ct2.py convert --model models/stock-medium --out models/stock-medium-fp16 --quantization float16 | tail -n 1)
R0041_FP16=$(python src/make_ct2.py convert --model models/R-0041 --out models/R-0041-fp16 --quantization float16 | tail -n 1)

echo "=== $(date -u +%T) 1/3 Stock whisper-medium (<|sw|>, beam 5 + loop guard)"
python src/eval_guarded.py --model "$STOCK_FP16" --device cuda --compute-type float16 --beam-size 5 --language sw \
  $Z_FLEURS --label "Stock whisper-medium (<|sw|>, beam 5 + guard)" --out out/stock_medium/eval_fleurs_zul
python src/eval_guarded.py --model "$STOCK_FP16" --device cuda --compute-type float16 --beam-size 5 --language sw \
  $Z_NCHLT --label "Stock whisper-medium (<|sw|>, beam 5 + guard)" --out out/stock_medium/eval_nchlt_zul

echo "=== $(date -u +%T) 2/3 Thetha R-0041 zero-shot Nguni transfer (<|sw|>, beam 5 + loop guard)"
python src/eval_guarded.py --model "$R0041_FP16" --device cuda --compute-type float16 --beam-size 5 --language sw \
  $Z_FLEURS --label "Thetha R-0041 zero-shot on isiZulu (<|sw|>, beam 5 + guard)" --out out/r0041_zeroshot/eval_fleurs_zul
python src/eval_guarded.py --model "$R0041_FP16" --device cuda --compute-type float16 --beam-size 5 --language sw \
  $Z_NCHLT --label "Thetha R-0041 zero-shot on isiZulu (<|sw|>, beam 5 + guard)" --out out/r0041_zeroshot/eval_nchlt_zul

echo "=== $(date -u +%T) 3/3 Meta Omnilingual CTC 1B v2 on isiZulu (isolated venv)"
(
  unset LD_LIBRARY_PATH VIRTUAL_ENV PYTHONPATH PYTHONHOME
  PATH=$(echo "$PATH" | tr ':' '\n' | grep -v "/\.venv/" | paste -sd: -)
  apt-get update -qq && apt-get install -y -qq libsndfile1 >/dev/null || true
  uv venv -q -p 3.12 /opt/omni-venv
  env VIRTUAL_ENV=/opt/omni-venv uv pip install -q \
    "omnilingual-asr @ git+https://github.com/facebookresearch/omnilingual-asr@$OMNI_COMMIT" \
    jiwer==3.0.5 soundfile scipy torch==2.8.0 torchaudio==2.8.0 pyarrow==20.0.0
  OPY=/opt/omni-venv/bin/python
  $OPY -c "from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline; print('omni import OK')"
  $OPY src/eval_omni.py --model-card omniASR_CTC_1B_v2 --device cuda --batch-size 4 --progress-every 200 \
    $Z_FLEURS --out out/meta_1b/eval_fleurs_zul
  $OPY src/eval_omni.py --model-card omniASR_CTC_1B_v2 --device cuda --batch-size 4 --progress-every 400 \
    $Z_NCHLT --out out/meta_1b/eval_nchlt_zul
) || echo "!!! Meta 1B section failed (Whisper baselines still saved)"

echo "=== $(date -u +%T) R-0042 done"
