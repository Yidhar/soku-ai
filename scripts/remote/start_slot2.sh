#!/bin/bash
# start_slot2.sh <slot name> <comma separated character ids> [cpus]
set -e
s=$1; chars=$2; cpus=${3:-30}
docker rm -f soku-$s >/dev/null 2>&1 || true
docker run -d --name soku-$s --cpus $cpus --cpu-shares 2 --user $(id -u):$(id -g) \
  -e HOME=/tmp/home -e WINEPREFIX=/tmp/home/wine -e SLOT=$s \
  -v /nfs/datas/soku-ai/slots/$s:/soku-ai -v /nfs/datas/soku-ai/data:/soku-ai/data soku-wine:local \
  bash -c 'mkdir -p /tmp/home; printf "pcm.!default { type null }\nctl.!default { type null }\n" > /tmp/home/.asoundrc; Xvfb :99 -screen 0 640x480x16 -nolisten tcp >/dev/null 2>&1 & sleep 1; wineboot -i >/dev/null 2>&1; wineserver -w; cd /soku-ai && exec python -u ${DRIVER:-h200_stage2.py} '"$chars"
