#!/bin/bash
# One-time setup of a GCP training machine after the project files were uploaded to /nfs/datas/soku-ai.
# usage: bash gcp_setup.sh <jobs json already uploaded under scripts/remote/> <slots...>
set -e
cd /nfs/datas/soku-ai
jobs=$1; shift
cp scripts/remote/run_ppo.py scripts/remote/h200_jobs.py scripts/remote/h200_stage2.py scripts/remote/h200_slot.py scripts/remote/make_slot.sh scripts/remote/start_slot_jobs.sh .
chmod +x make_slot.sh start_slot_jobs.sh
cp "scripts/remote/$jobs" data/h200_jobs.json
# The Windows trees now carry a bridge build that was only verified on Windows; under Wine keep the previous one.
[ -f soku_bridge.linux.dll ] && cp soku_bridge.linux.dll runtime_headless/modules/soku_bridge/soku_bridge.dll
docker image inspect soku-wine:local >/dev/null 2>&1 || docker build -q -t soku-wine:local -f scripts/remote/Dockerfile scripts/remote
for s in "$@"; do bash make_slot.sh $s; done
for s in "$@"; do ./start_slot_jobs.sh $s 16; done
sleep 60
tail -4 data/h200_jobs.log
docker ps --format "{{.Names}} {{.Status}}"
