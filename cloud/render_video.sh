#!/usr/bin/env bash
# Fast, self-terminating AWS Ubuntu 24.04 CPU Remotion render job (< $0.20, hard 1h cap).
#   cloud/render_video.sh --job render-nguni-v2 [--type c7i.4xlarge] [--concurrency 8]
set -euo pipefail
export AWS_DEFAULT_REGION=us-east-1
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
JOB="render-nguni-v2"; TYPE="c7i.4xlarge"; CONC=8; MAXH=1
while [ $# -gt 0 ]; do case "$1" in
  --job) JOB=$2;; --type) TYPE=$2;; --concurrency) CONC=$2;; --max-hours) MAXH=$2;;
  *) echo "unknown arg $1"; exit 1;; esac; shift 2; done
[ "$MAXH" -le 1 ] || { echo "--max-hours capped at 1 for video renders"; exit 1; }

# One-node guard
LIVE=$(aws ec2 describe-instances --filters "Name=tag:project,Values=isixhosa-speech" \
  "Name=instance-state-name,Values=pending,running" --query 'Reservations[*].Instances[*].InstanceId' --output text)
[ -z "$LIVE" ] || { echo "refusing to launch: node already running ($LIVE)"; exit 1; }

ACCT=$(aws sts get-caller-identity --query Account --output text)
BUCKET="mgaguli-studio-render-$ACCT"
S3="s3://$BUCKET/jobs/$JOB"
TMP="$(mktemp -d)"
P() { cygpath -m "$1" 2>/dev/null || echo "$1"; }
trap 'rm -rf "$TMP"' EXIT

aws s3 rm "$S3/DONE" --only-show-errors 2>/dev/null || true
aws s3 rm "$S3/FAILED" --only-show-errors 2>/dev/null || true

# Allowlisted minimal render bundle only (no models, no credentials, no unrelated recordings)
mkdir -p "$TMP/bundle/public"
cp "$ROOT/release/video/package.json" "$ROOT/release/video/package-lock.json" "$ROOT/release/video/tsconfig.json" "$TMP/bundle/"
cp -r "$ROOT/release/video/src" "$TMP/bundle/src"
for f in nguni_v2_voice.wav music_nguni_v2.wav tick.wav glitch.wav key0.wav key1.wav key2.wav key3.wav key_back.wav key_space.wav; do
  [ -f "$ROOT/release/video/public/$f" ] && cp "$ROOT/release/video/public/$f" "$TMP/bundle/public/"
done
tar -czf "$TMP/video_bundle.tar.gz" -C "$TMP/bundle" .
aws s3 cp "$(P "$TMP/video_bundle.tar.gz")" "$S3/video_bundle.tar.gz" --only-show-errors

cat > "$TMP/userdata.sh" <<EOF
#!/bin/bash
set -uo pipefail
BUCKET="$BUCKET"; JOB="$JOB"; S3="s3://$BUCKET/jobs/$JOB"; CONC="$CONC"
LOG=/var/log/thetha-render.log
exec > >(tee -a "\$LOG") 2>&1
shutdown -h +$((MAXH * 60))
log_up() { command -v aws >/dev/null 2>&1 && aws s3 cp "\$LOG" "\$S3/node.log" --only-show-errors || true; }
finish() { command -v aws >/dev/null 2>&1 && { echo "\$1" | aws s3 cp - "\$S3/\$1" || true; log_up; }; shutdown -h now; exit 0; }
echo "=== \$(date -u +%T) Ubuntu 24.04 Remotion render node up ($TYPE, concurrency=\$CONC)"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq || finish FAILED
apt-get install -y -qq curl unzip ca-certificates gnupg ffmpeg \\
  libnss3 libdbus-1-3 libatk1.0-0 libatk-bridge2.0-0 libcups2 libdrm2 \\
  libxkbcommon0 libxcomposite1 libxdamage1 libxfixes3 libxrandr2 libgbm1 \\
  libasound2t64 libpango-1.0-0 libcairo2 fonts-liberation || finish FAILED

echo "=== \$(date -u +%T) Installing AWS CLI v2"
curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o /tmp/awscliv2.zip || finish FAILED
unzip -q /tmp/awscliv2.zip -d /tmp && /tmp/aws/install --update && rm -rf /tmp/aws /tmp/awscliv2.zip || finish FAILED
( while sleep 25; do log_up; done ) &
log_up

echo "=== \$(date -u +%T) Installing Node 20"
curl -fsSL https://deb.nodesource.com/setup_20.x | bash - >/dev/null 2>&1 || finish FAILED
apt-get install -y -qq nodejs >/dev/null || finish FAILED
node -v && npm -v

mkdir -p /work/video /work/out && cd /work/video
aws s3 cp "\$S3/video_bundle.tar.gz" /work/video_bundle.tar.gz --only-show-errors || finish FAILED
tar -xzf /work/video_bundle.tar.gz -C /work/video || finish FAILED

echo "=== \$(date -u +%T) npm ci + remotion browser ensure"
npm ci --include=optional --no-audit --no-fund || finish FAILED
npx remotion browser ensure || finish FAILED
npx tsc --noEmit || finish FAILED

echo "=== \$(date -u +%T) Rendering NguniV2Vertical (1080x1920)"
npx remotion render NguniV2Vertical /work/out/thetha-nguni-v2-vertical.mp4 \\
  --codec=h264 --pixel-format=yuv420p --audio-codec=aac --concurrency="\$CONC" --log=error || finish FAILED

echo "=== \$(date -u +%T) Rendering NguniV2Wide (1920x1080)"
npx remotion render NguniV2Wide /work/out/thetha-nguni-v2-wide.mp4 \\
  --codec=h264 --pixel-format=yuv420p --audio-codec=aac --concurrency="\$CONC" --log=error || finish FAILED

echo "=== \$(date -u +%T) Verifying outputs with ffprobe + extracting check frames"
for f in /work/out/thetha-nguni-v2-vertical.mp4 /work/out/thetha-nguni-v2-wide.mp4; do
  ls -lh "\$f"
  ffprobe -v error -show_entries format=duration,size -show_entries stream=codec_type,codec_name,width,height,r_frame_rate,pix_fmt,sample_rate -of default=nw=1 "\$f" || finish FAILED
done
for ts in 00:00:01.5 00:00:04.5 00:00:11.0 00:00:17.5 00:00:24.5 00:00:28.5 00:00:30.8 00:00:33.5 00:00:36.0; do
  tag="\${ts//:/_}"
  ffmpeg -y -v error -ss "\$ts" -i /work/out/thetha-nguni-v2-vertical.mp4 -frames:v 1 "/work/out/check_v_\${tag}.png"
  ffmpeg -y -v error -ss "\$ts" -i /work/out/thetha-nguni-v2-wide.mp4 -frames:v 1 "/work/out/check_w_\${tag}.png"
done

echo "=== \$(date -u +%T) Uploading finished MP4s + check frames to S3"
aws s3 sync /work/out/ "\$S3/out/" --only-show-errors || finish FAILED
echo "=== \$(date -u +%T) Render complete"
finish DONE
EOF
sed -i 's/\r$//' "$TMP/userdata.sh"

AMI=$(aws ec2 describe-images --owners 099720109477 \
  --filters "Name=name,Values=ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-*" "Name=state,Values=available" \
  --query 'reverse(sort_by(Images,&CreationDate))[0].ImageId' --output text)
[ -n "$AMI" ] && [ "$AMI" != "None" ] || { echo "could not resolve Ubuntu 24.04 AMI"; exit 1; }

SUBNETS=$(aws ec2 describe-subnets --filters Name=default-for-az,Values=true --query 'Subnets[].SubnetId' --output text)
ID=""
for SN in $SUBNETS; do
  echo "== trying $TYPE in $SN"
  ID=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$TYPE" --subnet-id "$SN" \
    --iam-instance-profile Name=mgaguli-render-node --user-data "file://$(P "$TMP/userdata.sh")" \
    --instance-initiated-shutdown-behavior terminate \
    --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":20,"VolumeType":"gp3","DeleteOnTermination":true}}]' \
    --metadata-options HttpTokens=required,HttpEndpoint=enabled \
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=xhosa-$JOB},{Key=project,Value=isixhosa-speech}]" \
    --query 'Instances[0].InstanceId' --output text 2>"$TMP/err") && break
  grep -qE "InsufficientInstanceCapacity|Unsupported" "$TMP/err" || { cat "$TMP/err"; exit 1; }
  ID=""
done
[ -n "$ID" ] || { echo "no $TYPE capacity across default subnets"; exit 1; }
echo "$ID" > "$TMP/id"
aws s3 cp "$(P "$TMP/id")" "$S3/instance-id" --only-show-errors
echo "== launched $ID ($TYPE, Ubuntu 24.04 AMI $AMI, job $JOB, concurrency $CONC), hard cap ${MAXH}h"
echo "== follow with: cloud/wait.sh $JOB 15"
