#!/bin/bash
# start_eval.sh <tag> <checkpoint> <char> [worker base] [extra eval_candidate flags, e.g. --vs-script]: score a checkpoint in its own container (slot "ev", its own game trees).
set -e
tag=$1; ck=$2; ch=$3; wb=${4:-0}; extra=${5:-}
cd /nfs/datas/soku-ai
[ -d slots/ev ] || bash make_slot.sh ev >/dev/null
cp -r python scripts slots/ev/ 2>/dev/null || true
docker rm -f soku-ev-$tag >/dev/null 2>&1 || true
docker run -d --name soku-ev-$tag --cpus 8 --cpu-shares 2 --user $(id -u):$(id -g) \
  -e HOME=/tmp/home -e WINEPREFIX=/tmp/home/wine \
  -v /nfs/datas/soku-ai/slots/ev:/soku-ai -v /nfs/datas/soku-ai/data:/soku-ai/data soku-wine:local \
  bash -c 'mkdir -p /tmp/home; printf "pcm.!default { type null }\nctl.!default { type null }\n" > /tmp/home/.asoundrc; Xvfb :99 -screen 0 640x480x16 -nolisten tcp >/dev/null 2>&1 & sleep 1; wineboot -i >/dev/null 2>&1; wineserver -w; cd /soku-ai && exec python -u scripts/eval_candidate.py --checkpoint '"$ck"' --char '"$ch"' --out data/eval_'"$tag"' --worker-base '"$wb $extra"
