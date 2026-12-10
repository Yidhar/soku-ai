#!/bin/bash
# Stops this machine when nothing has been running in Docker for 20 minutes, so an idle spot VM does not keep
# costing money. (A stopped VM is billed only for its disk.)  Started once per boot with nohup.
idle=0
while true; do
  sleep 300
  if [ "$(docker ps -q 2>/dev/null | wc -l)" -eq 0 ]; then idle=$((idle+1)); else idle=0; fi
  echo "$(date -u +%H:%M) containers=$(docker ps -q 2>/dev/null | wc -l) idle_checks=$idle" >> /tmp/idle_guard.log
  if [ $idle -ge 4 ]; then echo "$(date -u) idle for 20 min: shutting down" >> /nfs/datas/soku-ai/idle_guard_shutdown.log; sudo shutdown -h now; fi
done
