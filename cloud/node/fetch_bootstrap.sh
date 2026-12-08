#!/bin/bash
# Runs once at boot on the download machine (EC2 user-data, Amazon Linux 2023). Placeholders filled by cloud/fetch_data.sh.
BUCKET="__BUCKET__"; JOB="__JOB__"; MAXMIN="__MAXMIN__"; DATASETS="__DATASETS__"
LOG=/var/log/xhosa-fetch.log
exec > >(tee -a "$LOG") 2>&1
S3="s3://$BUCKET/jobs/$JOB"; DS="s3://$BUCKET/datasets"
shutdown -h +"$MAXMIN"                       # hard cost cap, whatever happens below
log_up() { aws s3 cp "$LOG" "$S3/node.log" --only-show-errors || true; }
finish() { echo "$1" | aws s3 cp - "$S3/$1" || true; log_up; shutdown -h now; exit 0; }
echo "=== $(date -u +%T) node up"
# Hugging Face token hand-off (gated datasets, PR #1 review): read once and deleted from S3 first thing, before any
# dataset can be skipped or fail. Kept only as a root-only header file, so it never appears in a process's arguments.
umask 077
if aws s3 cp "$S3/hf_token" /root/.hf_token --only-show-errors 2>/dev/null; then
  printf 'Authorization: Bearer %s\n' "$(cat /root/.hf_token)" > /root/.hf_header; rm -f /root/.hf_token
  aws s3 rm "$S3/hf_token" --only-show-errors || { echo "!!! could not delete the token from S3"; finish FAILED; }
  echo "=== token read and deleted from S3"
fi
trap 'rm -f /root/.hf_header' EXIT
dnf install -yq unzip >/dev/null || finish FAILED
W=/data; mkdir -p "$W" && cd "$W"
( while sleep 60; do log_up; done ) &

get() {  # url file -> downloads with resume and retries, then adds a manifest line
  echo "--- $(date -u +%T) $2"
  ( while sleep 60; do echo "--- $(date -u +%T) $2: $(du -h "$2" 2>/dev/null | cut -f1) so far"; done ) & local meter=$!
  local rc=1 try; for try in 1 2 3 4 5 6; do   # a stalled transfer (<10 kB/s for 2 min) aborts and resumes
    curl -fL --retry 5 --retry-delay 10 --speed-limit 10000 --speed-time 120 -C - -sS -o "$2" "$1" && { rc=0; break; }
    echo "--- $(date -u +%T) $2: stalled or failed (try $try), resuming"; sleep 10; done
  kill $meter; [ $rc -eq 0 ] || return 1
  printf "%s  %s  %s  %s\n" "$(stat -c %s "$2")" "$(sha256sum "$2" | cut -d' ' -f1)" "$2" "$1" >> MANIFEST.txt
}
done_already() { aws s3 ls "$DS/$1/COMPLETE" >/dev/null 2>&1 && echo "=== $1 already complete in S3, skipping"; }
publish() {  # name: upload the folder, then mark it complete
  { echo "# $1 · fetched $(date -u +%F) by job $JOB"; echo "# bytes  sha256  file  source"; cat MANIFEST.txt; } > M && mv M MANIFEST.txt
  aws s3 sync . "$DS/$1/" --only-show-errors --exclude "*.zip" || return 1   # zip itself: checksum kept in the manifest
  date -u +%FT%TZ | aws s3 cp - "$DS/$1/COMPLETE"
  echo "=== $(date -u +%T) $1 uploaded: $(du -sh . | cut -f1), $(find . -type f | wc -l) files"
}

fleurs() {  # Google FLEURS isiXhosa (xh_za), CC BY 4.0, public on Hugging Face
  done_already fleurs_xh_za && return 0
  mkdir -p "$W/fleurs_xh_za/audio" && cd "$W/fleurs_xh_za" && : > MANIFEST.txt
  local H=https://huggingface.co/datasets/google/fleurs/resolve/main/data/xh_za
  for s in train dev test; do
    get "$H/$s.tsv" "$s.tsv" && get "$H/audio/$s.tar.gz" "audio/$s.tar.gz" || return 1
    gzip -t "audio/$s.tar.gz" || { echo "corrupt archive audio/$s.tar.gz"; return 1; }
  done
  publish fleurs_xh_za
}

nchlt() {  # NCHLT isiXhosa Speech Corpus, CC BY 3.0, SADiLaR handle 20.500.12185/279
  done_already nchlt_xho && return 0
  mkdir -p "$W/nchlt_xho" && cd "$W/nchlt_xho" && : > MANIFEST.txt
  get https://repo.sadilar.org/server/api/core/bitstreams/9e5423b8-1482-4e58-a588-1062bd7914e8/content \
      nchlt.speech.corpus.xho.zip || return 1
  local md5; md5=$(md5sum nchlt.speech.corpus.xho.zip | cut -d' ' -f1)
  [ "$md5" = 0e8918da0e1ac9acb3a300c7198c33dd ] || { echo "MD5 mismatch: $md5 (SADiLaR lists 0e8918da...)"; return 1; }
  echo "MD5 matches SADiLaR's published checksum"
  unzip -q nchlt.speech.corpus.xho.zip -d extracted || return 1
  find extracted -maxdepth 3 | head -20
  publish nchlt_xho
}

md5ok() {  # file expected_md5
  local m; m=$(md5sum "$1" | cut -d' ' -f1)
  [ "$m" = "$2" ] || { echo "MD5 mismatch for $1: $m (SADiLaR lists $2)"; return 1; }
  echo "MD5 of $1 matches SADiLaR's published checksum"
}

nchlt_eng() {  # NCHLT English Speech Corpus, CC BY 3.0, SADiLaR handle 20.500.12185/274 (stage 4, D-0016)
  done_already nchlt_eng && return 0
  mkdir -p "$W/nchlt_eng" && cd "$W/nchlt_eng" && : > MANIFEST.txt
  get https://repo.sadilar.org/server/api/core/bitstreams/b18e11bc-7b45-4685-a584-1cead35fe347/content \
      nchlt.speech.corpus.eng_1.zip || return 1
  md5ok nchlt.speech.corpus.eng_1.zip fafafce8ff4700f9491bd1bf123a419f || return 1
  unzip -q nchlt.speech.corpus.eng_1.zip -d extracted || return 1
  find extracted -maxdepth 3 | head -20
  publish nchlt_eng
}

soapies() {  # Soap opera code-switched speech, English-isiXhosa set, RESEARCH ONLY, handle 20.500.12185/545.
  # Test/dev use only, never training a published model, never re-hosted (D-0016).
  done_already soapies_engxho && return 0
  mkdir -p "$W/soapies_engxho" && cd "$W/soapies_engxho" && : > MANIFEST.txt
  local B=https://repo.sadilar.org/server/api/core/bitstreams
  get $B/3320889f-5587-4da1-8340-7947b237fd54/content balanced_engxho.zip || return 1
  get $B/0940a339-fadc-4246-bed2-3806f3322c76/content balanced_engxho.xml || return 1
  get $B/60c781ad-2cd5-4003-bc78-76f1c960a6fa/content soapies_dev_and_test_set_utterance_ids.zip || return 1
  get $B/2db1e48b-6f8f-4aff-b35f-b0718c6f5740/content README_data.txt || return 1
  get $B/06253570-ccbd-4240-ac23-e7a2b5c37ec8/content license.txt || return 1
  md5ok balanced_engxho.zip ba6d3ca27a169f32f42bcb55b7e99005 || return 1
  md5ok balanced_engxho.xml d6fd7c59880ae411304d20f266e9a977 || return 1
  md5ok soapies_dev_and_test_set_utterance_ids.zip df8b9fdd4a2e1c4680face3847ad752f || return 1
  unzip -q balanced_engxho.zip -d extracted && unzip -q soapies_dev_and_test_set_utterance_ids.zip -d ids || return 1
  find extracted ids -maxdepth 3 | head -20
  publish soapies_engxho
}

nchlt_aux() {  # NCHLT isiXhosa Auxiliary Speech Corpus, CC BY 3.0, SADiLaR handle 20.500.12185/514 (D-0024).
  # Recordings from the NCHLT campaign left out of the 2014 release; quality unknown until checked.
  done_already nchlt_aux_xho && return 0
  mkdir -p "$W/nchlt_aux_xho" && cd "$W/nchlt_aux_xho" && : > MANIFEST.txt
  local B=https://repo.sadilar.org/server/api/core/bitstreams
  get $B/d731e8a0-c531-4937-acd6-9dc566cc4854/content xho-aux1.zip || return 1
  md5ok xho-aux1.zip 09fa14f3e39bbffa6fee4bf200c8dca5 || return 1
  unzip -q xho-aux1.zip -d extracted/aux1 && rm xho-aux1.zip || return 1   # disk: the zip goes before aux2 arrives
  get $B/aebb8868-bced-46d9-ad06-8a459c376b92/content xho-aux2.zip || return 1
  md5ok xho-aux2.zip 133f9c2b48312fab5561f7b7d6a3cbc7 || return 1
  unzip -q xho-aux2.zip -d extracted/aux2 && rm xho-aux2.zip || return 1
  find extracted -maxdepth 3 | head -20
  publish nchlt_aux_xho
}

swivuriso_lang() {  # swivuriso_lang <xho|zul>
  local LANG=$1 NAME="swivuriso_$1"
  done_already $NAME && return 0
  mkdir -p "$W/$NAME/tmp" && cd "$W/$NAME" && : > MANIFEST.txt
  [ -s /root/.hf_header ] || { echo "no Hugging Face token was handed over"; return 1; }
  aws s3 cp "$S3/files.tsv" files.tsv --only-show-errors && aws s3 cp "$S3/revision.txt" revision.txt --only-show-errors \
    || return 1
  aws s3 ls "$DS/$NAME/" --recursive | awk '{print $3"\t"$4}' > have.tsv
  export REV; REV=$(cat revision.txt); export BUCKET NAME W TOTAL; TOTAL=$(wc -l < files.tsv)
  one() {
    local p=$1 size=$2 sha=$3 key="datasets/$NAME/$1" tmp
    if grep -qxF "$size"$'	'"$key" have.tsv; then
      if [ "$sha" = - ]; then echo "$size  -  $p  (already in S3, size only)" >> MANIFEST.txt; return 0; fi
      if [ "$(aws s3 cp "s3://$BUCKET/$key" - | sha256sum | cut -d' ' -f1)" = "$sha" ]; then
        echo "$size  $sha  $p  (already in S3, sha256 re-checked)" >> MANIFEST.txt; return 0; fi
      echo "--- $p in S3 does not match its sha256; downloading again"
    fi
    tmp=$(mktemp -p "$W/$NAME/tmp")
    for try in 1 2 3; do
      curl -fsSL --retry 5 --retry-delay 10 -H @/root/.hf_header -o "$tmp" \
        "https://huggingface.co/datasets/dsfsi-anv/za-african-next-voices/resolve/$REV/$p" \
        && [ "$(stat -c %s "$tmp")" = "$size" ] && { [ "$sha" = - ] || [ "$(sha256sum "$tmp" | cut -d' ' -f1)" = "$sha" ]; } \
        && break
      echo "retry $try: $p"; sleep 10
      [ $try = 3 ] && { rm -f "$tmp"; echo "!!! FAILED $p"; return 1; }
    done
    aws s3 cp "$tmp" "s3://$BUCKET/$key" --only-show-errors || { rm -f "$tmp"; echo "!!! upload FAILED $p"; return 1; }
    rm -f "$tmp"
    echo "$size  $sha  $p  https://huggingface.co/datasets/dsfsi-anv/za-african-next-voices/resolve/$REV/$p" >> MANIFEST.txt
    echo "--- $(date -u +%T) $(wc -l < MANIFEST.txt)/$TOTAL $p"
  }
  export -f one
  tr '\t' ' ' < files.tsv | xargs -P 8 -L 1 bash -c 'one "$@"' _ ; local rc=$?
  rm -f /root/.hf_header
  local n; n=$(wc -l < MANIFEST.txt)
  [ $rc -eq 0 ] && [ "$n" -eq "$TOTAL" ] || { echo "only $n of $TOTAL files verified (xargs rc $rc)"; return 1; }
  { echo "# $NAME · fetched $(date -u +%F) by job $JOB · dsfsi-anv/za-african-next-voices @ $REV"
    echo "# CC BY 4.0, credit the South Africa NextVoices team; ASR only, no TTS or voice cloning"
    echo "# bytes  sha256  file  source"; sort -k3 MANIFEST.txt; } > M && mv M MANIFEST.txt
  aws s3 cp MANIFEST.txt "$DS/$NAME/MANIFEST.txt" --only-show-errors || return 1
  date -u +%FT%TZ | aws s3 cp - "$DS/$NAME/COMPLETE"
  echo "=== $(date -u +%T) $NAME uploaded: $n files"
}

swivuriso() { swivuriso_lang xho; }
swivuriso_zul() { swivuriso_lang zul; }

fleurs_zul() {  # Google FLEURS isiZulu (zu_za), CC BY 4.0, pinned revision 70bb2e84b976b7e960aa89f1c648e09c59f894dd
  done_already fleurs_zu_za && return 0
  mkdir -p "$W/fleurs_zu_za/audio" && cd "$W/fleurs_zu_za" && : > MANIFEST.txt
  local H=https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/zu_za
  declare -A SHA=(
    [train]=18e147fdb60301359a14d59edea622bd446231f9106b26a6046cbcb200c40e07
    [dev]=9feb8c31c2ac0f64ed81ec8df0d4ca7b20a44d49c2c37fd3d98e4442c4fbf863
    [test]=f860d003e672943ccf2c3d4e6e8a000f46f0b410ea0eb937d9bd6b3512877744
  )
  for s in train dev test; do
    get "$H/$s.tsv" "$s.tsv" && get "$H/audio/$s.tar.gz" "audio/$s.tar.gz" || return 1
    echo "${SHA[$s]}  audio/$s.tar.gz" | sha256sum -c --quiet || { echo "SHA256 mismatch on $s.tar.gz"; return 1; }
    gzip -t "audio/$s.tar.gz" || { echo "corrupt archive audio/$s.tar.gz"; return 1; }
  done
  publish fleurs_zu_za
}

nchlt_zul() {  # NCHLT isiZulu Speech Corpus, CC BY 3.0, SADiLaR handle 20.500.12185/275
  done_already nchlt_zul && return 0
  mkdir -p "$W/nchlt_zul" && cd "$W/nchlt_zul" && : > MANIFEST.txt
  get https://repo.sadilar.org/server/api/core/bitstreams/5c4d5c3f-b0af-4c9a-81ed-f62601666020/content \
      nchlt.speech.corpus.zul.zip || return 1
  md5ok nchlt.speech.corpus.zul.zip aba238a62d72932edb86bd1e5295ea60 || return 1
  unzip -q nchlt.speech.corpus.zul.zip -d extracted || return 1
  find extracted -maxdepth 3 | head -20
  publish nchlt_zul
}

STATUS=DONE
IFS=',' read -ra LIST <<< "$DATASETS"
for d in "${LIST[@]}"; do
  echo "=== $(date -u +%T) dataset: $d"
  case "$d" in fleurs|nchlt|nchlt_eng|soapies|nchlt_aux|swivuriso|fleurs_zul|nchlt_zul|swivuriso_zul) "$d" || { echo "=== $d FAILED"; STATUS=FAILED; } ;;
    *) echo "unknown dataset $d"; STATUS=FAILED ;; esac
  cd "$W"
done
echo "=== $(date -u +%T) all done ($STATUS)"
finish "$STATUS"
