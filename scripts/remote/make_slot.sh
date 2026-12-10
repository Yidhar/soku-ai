#!/bin/bash
# make_slot.sh <slot name>: a private copy of the code and 24 game trees (big files hard-linked to the master tree).
set -e
cd /nfs/datas/soku-ai
s=slots/$1
mkdir -p $s
cp -r python scripts $s/ 2>/dev/null || true
cp run_ppo.py h200_slot.py h200_jobs.py h200_stage2.py $s/
for i in $(seq 0 $(( ${SLOT_TREES:-24} - 1 ))); do
  d=$s/runtime_headless; [ $i -gt 0 ] && d=$s/runtime_headless_worker$i
  [ -d $d ] && continue
  cp -al runtime_headless $d
  for f in $d/profile/*.pf $d/*.ini $d/*.json $d/config123.dat $d/score123.dat $d/rl_last_match.log $d/.soku-headless $d/modules/soku_bridge/soku_bridge.ini; do
    [ -f "$f" ] && cp --remove-destination "runtime_headless/${f#$d/}" "$f"
  done
  rm -f $d/.rl-worker.lock $d/currentModule.txt
done
ls -d $s/runtime_headless* | wc -l
