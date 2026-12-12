#!/bin/bash
# One VM of the v13 population league (docs/v13_league_population.md). Run once after the project files are on the VM
# (same upload as gcp_setup.sh: /nfs/datas/soku-ai with runtime_headless, python/, scripts/, tools/, data/ decks):
#   bash scripts/remote/league_vm.sh <host: vm1..vmN> gs://<bucket>/league
# It builds the Wine image, makes 128 game trees (worker ids 0..127), starts the host-side bucket mirror and one
# container per learner of this host (+ the coordinator on the coordinator host). Containers restart on their own after
# a spot preemption / reboot (--restart unless-stopped, docker enabled at boot); every learner resumes its latest.pt.
set -e
host=$1
# the bucket: run_v13_league.DEFAULT_REMOTE unless given
remote=${2:-$(cd /nfs/datas/soku-ai && python3 -c "import importlib.util as u;s=u.spec_from_file_location('l','scripts/run_v13_league.py');m=u.module_from_spec(s);s.loader.exec_module(m);print(m.DEFAULT_REMOTE)")}
cd /nfs/datas/soku-ai
[ -f soku_bridge.linux.dll ] && cp soku_bridge.linux.dll runtime_headless/modules/soku_bridge/soku_bridge.dll
docker image inspect soku-wine:local >/dev/null 2>&1 || docker build -q -t soku-wine:local -f scripts/remote/Dockerfile scripts/remote
for i in $(seq 1 127); do
  d=runtime_headless_worker$i
  [ -d $d ] && continue
  cp -al runtime_headless $d
  for f in $d/profile/*.pf $d/*.ini $d/*.json $d/config123.dat $d/score123.dat $d/rl_last_match.log $d/.soku-headless $d/modules/soku_bridge/soku_bridge.ini; do
    [ -f "$f" ] && cp --remove-destination "runtime_headless/${f#$d/}" "$f"
  done
  rm -f $d/.rl-worker.lock $d/currentModule.txt
done
mkdir -p /nfs/datas/league /nfs/datas/work
# the bucket mirror (host side: gcloud lives here, not in the image); first pull brings config.json and the anchor
python3 scripts/run_v13_league.py sync --store /nfs/datas/league --remote "$remote" --host "$host" --once
{ crontab -l 2>/dev/null | grep -v 'run_v13_league.py sync' || true; \
  echo "@reboot cd /nfs/datas/soku-ai && nohup python3 scripts/run_v13_league.py sync --store /nfs/datas/league --remote $remote --host $host >> /nfs/datas/work/sync_$host.log 2>&1 &"; } | crontab -
pgrep -f "run_v13_league.py sync" >/dev/null || nohup python3 scripts/run_v13_league.py sync --store /nfs/datas/league \
  --remote "$remote" --host "$host" >> /nfs/datas/work/sync_$host.log 2>&1 &
roles=$(python3 - "$host" <<'PY'
import json, sys
cfg = json.load(open("/nfs/datas/league/config.json"))
names = list(cfg["placement"][sys.argv[1]])
if sys.argv[1] == cfg["coordinator_host"]:
    names.append("coordinator")
print(" ".join(names))
PY
)
for r in $roles; do
  docker rm -f lg-$r >/dev/null 2>&1 || true
  if [ "$r" = coordinator ]; then cmd="coordinator --store /data/league --work /data/work"
  else cmd="learner --store /data/league --work /data/work --name $r"; fi
  docker run -d --name lg-$r --restart unless-stopped --user $(id -u):$(id -g) \
    -e HOME=/tmp/home -e WINEPREFIX=/tmp/home/wine -e SOKU_AI_ROOT=/soku-ai \
    -v /nfs/datas/soku-ai:/soku-ai -v /nfs/datas/league:/data/league -v /nfs/datas/work:/data/work soku-wine:local \
    bash -c 'mkdir -p /tmp/home; printf "pcm.!default { type null }\nctl.!default { type null }\n" > /tmp/home/.asoundrc; rm -f /tmp/.X99-lock /tmp/.X11-unix/X99; Xvfb :99 -screen 0 640x480x16 -nolisten tcp >/dev/null 2>&1 & sleep 1; wineboot -i >/dev/null 2>&1; wineserver -w; cd /soku-ai && exec python -u scripts/run_v13_league.py '"$cmd"
done
docker ps --format "{{.Names}} {{.Status}}"
