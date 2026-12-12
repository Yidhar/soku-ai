"""v13 population league (docs/v13_league_population.md; user decisions 2026-12-12).

AlphaStar-style persistent population, every learner its own train_ppo run resuming its own latest.pt:
  Mains        main_utsuho (--p1-char 18), main_youmu (5), main_universal (the other 18 characters); opponents of
               every character from the pool (PFSP per (opponent, character), v3 anchor quota 0.15, mirror
               opponents thinned by --mirror-keep);
  main exploiters  mx_pressure / mx_zoning / mx_hybrid / mx_special (5 characters each), targets = the newest Utsuho
               and Youmu Main snapshots (each match draws one); frozen into the pool at >= 55 % (40 BO3) and
               restarted from the anchor;
  league exploiters lx_1 / lx_2 (all characters) against the whole pool (PFSP); frozen when they beat a pool sample
               on average, never reset (unless they collapse).
Pool = the v3 anchor + the Mains' snapshots (newest pool_per_lineage per Main) + frozen exploiters: no rule / scripted
AI, no older models (train_ppo refuses them for v13). Styles only through existing knobs (reward profile = taken
weight, KL strength, entropy): no new reward terms.

Shared state: a store directory, optionally mirrored to a same-region bucket (--remote gs://...): config.json,
pool.json, targets.json, control/<learner>.json (coordinator) and published/<learner>.json + snapshots/<learner>/
(each learner). One coordinator (on the coordinator VM) evaluates and decides; any VM can be preempted and resumes
with the same command.

  python scripts/run_v13_league.py init --store /data/league --remote gs://B/league --anchor final_calibrated_v3.pt       --vms 6 [--legacy-pool ... --diag-blocks ...] -- --deck-pool <pro decks> --pool-p1 1 --pool-p2 1 --bf16 auto
  python scripts/run_v13_league.py learner --store /data/league --remote gs://B/league --work /data/work --name X
  python scripts/run_v13_league.py coordinator --store /data/league --remote gs://B/league --work /data/work
  python scripts/run_v13_league.py plan --store /data/league
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = "league_state.json"
ALL_CHARS = tuple(range(20))
# the league store's bucket (asia-south2, same region as the VMs) - the one place it is written down
DEFAULT_REMOTE = "gs://soku-league-v13-as2/league"
ANCHOR_ELO = 1500.0


# ----------------------------------------------------------------------------------------------- Bradley-Terry
def bradley_terry(games, anchor, anchor_elo=ANCHOR_ELO, iters=400, prior=1e-3):
    """Elo ratings from (a, b, score_a) games (score 1 / 0.5 / 0), `anchor` held at anchor_elo. A weak Gaussian
    prior towards the anchor's rating keeps players with all-win / all-loss records finite."""
    players = sorted({p for g in games for p in g[:2]} | {anchor})
    idx = {p: i for i, p in enumerate(players)}
    r = [0.0] * len(players)              # natural-log strength units
    for _ in range(iters):
        grad = [-prior * x for x in r]
        hess = [prior] * len(players)
        for a, b, s in games:
            i, j = idx[a], idx[b]
            p = 1.0 / (1.0 + math.exp(r[j] - r[i]))
            grad[i] += s - p
            grad[j] -= s - p
            w = p * (1 - p)
            hess[i] += w
            hess[j] += w
        step = 0.0
        for k in range(len(players)):
            if players[k] == anchor:
                continue
            d = grad[k] / hess[k]
            r[k] += d
            step = max(step, abs(d))
        r = [x - r[idx[anchor]] for x in r]
        if step < 1e-7:
            break
    scale = 400.0 / math.log(10.0)
    return {p: anchor_elo + scale * r[idx[p]] for p in players}


def wilson_lcb(wins, n, z=1.0):
    if n <= 0:
        return 0.0
    p = wins / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    rad = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - rad) / den


# ------------------------------------------------------------------------------------------------- side effects
class Runner:
    """The league's side effects: train_ppo runs, evaluation games, the offline diag. Tests swap in a fake."""

    def __init__(self, cfg, out):
        self.cfg, self.out = cfg, out

    def _env(self):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "python") + os.pathsep + env.get("PYTHONPATH", "")
        env.setdefault("SOKU_AI_ROOT", str(Path(self.cfg["data_root"])))
        return env

    def _popen_kw(self):
        kw = dict(env=self._env(), cwd=self.cfg["data_root"])
        if os.name == "nt" and self.cfg.get("below_normal"):
            kw["creationflags"] = 0x00004000          # BELOW_NORMAL_PRIORITY_CLASS
        return kw

    def train(self, args, log):
        """One train_ppo invocation; returns its exit code (2 = early stop on sustained collapse)."""
        # Linux: workers must be spawned once torch has threads (scripts/remote/run_ppo.py)
        launcher = ["-m", "soku_ai.train_ppo"] if os.name == "nt" else [str(ROOT / "scripts/remote/run_ppo.py")]
        cmd = [sys.executable, *launcher, *map(str, args)]
        with open(log, "a", encoding="utf8") as f:
            print(f"# {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}", file=f, flush=True)
            return subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, **self._popen_kw())

    def evalq_settings(self):
        """control/evalq.json of the league store (dict(enabled, chunk, lease_s, remote)) or None: the shared
        evaluation queue (soku_ai.evalq) is used while it says enabled."""
        try:
            d = json.loads((Path(self.store_root) / "control" / "evalq.json").read_text())
        except (OSError, ValueError):
            return None
        return d if d.get("enabled") else None

    def games(self, ckpt, jobs, *, script_com=False, difficulty=3):
        """Play BO3 jobs (index, kind, char, rival, opts) -> list of rows (soku_ai.evaluation.evaluate_jobs)."""
        if not jobs:
            return []
        q = self.evalq_settings() if self.store_root is not None else None
        if q:
            return self.queued_games(q, ckpt, jobs, script_com=script_com, difficulty=difficulty)
        tmp = self.out / "_jobs.json"
        res = self.out / "_rows.json"
        tmp.write_text(json.dumps(dict(ckpt=str(ckpt), jobs=jobs, script_com=script_com, difficulty=difficulty,
                                       workers=self.cfg["eval_workers"], base=self.cfg["eval_worker_base"],
                                       seed=random.randrange(1 << 30))), encoding="utf8")
        code = ("import json,sys; from soku_ai.evaluation import evaluate_jobs; a=json.load(open(sys.argv[1]));"
                "rows=evaluate_jobs(a['ckpt'],[tuple(j) for j in a['jobs']],worker_ids=list(range(a['base'],"
                "a['base']+a['workers'])),difficulty=a['difficulty'],seed=a['seed'],script_com=a['script_com']);"
                "json.dump(rows,open(sys.argv[2],'w'))")
        with open(self.out / "eval.log", "a", encoding="utf8") as f:
            rc = subprocess.call([sys.executable, "-c", code, str(tmp), str(res)], stdout=f, stderr=subprocess.STDOUT,
                                 **self._popen_kw())
        if rc:
            raise RuntimeError(f"evaluation failed (exit {rc}), see {self.out / 'eval.log'}")
        return json.loads(res.read_text(encoding="utf8"))

    store_root = None                      # the league store's local root (set by the coordinator): path encoding

    def _enc(self, path):
        """A checkpoint path -> 'league:<rel>' when it lies in the store (any evaluator can fetch it), else None."""
        try:
            rel = Path(path).resolve().relative_to(Path(self.store_root).resolve())
        except ValueError:
            return None
        return "league:" + rel.as_posix()

    def _dec(self, s):
        return str(Path(self.store_root) / s[len("league:"):]) if isinstance(s, str) and s.startswith("league:") else s

    def queued_games(self, qs, ckpt, jobs, *, script_com, difficulty):
        """The same evaluate_jobs call, split into chunks of the shared evaluation queue (soku_ai.evalq): the
        coordinator plays chunks itself (eval_workers / chunk at a time) while other evaluators claim the rest.
        Rows come back in chunk order with the same `target` strings as a local call."""
        import socket
        sys.path.insert(0, str(ROOT / "python"))
        from soku_ai import evalq
        size = int(qs.get("chunk", 4))
        bucket, prefix = evalq.split_remote(qs.get("remote", DEFAULT_REMOTE.rstrip("/") + "/evalq"))
        queue = evalq.Queue(evalq.GCS(bucket), prefix, f"coord@{socket.gethostname()}", int(qs.get("lease_s", 300)))
        batch, seed0, t0 = evalq.new_batch_id(), random.randrange(1 << 30), time.time()
        chunks = []
        for i, part in enumerate(evalq.chunk_jobs(jobs, size)):
            enc_ck = self._enc(ckpt)
            enc_jobs = [list(j[:3]) + [self._enc(j[3]) if j[3] else None] + list(j[4:]) for j in part]
            local_only = enc_ck is None or any(j[3] and e[3] is None for j, e in zip(part, enc_jobs))
            chunks.append(dict(ckpt=enc_ck if not local_only else str(ckpt),
                               jobs=enc_jobs if not local_only else [list(j) for j in part],
                               script_com=script_com, difficulty=difficulty, seed=seed0 + i, local_only=local_only))
        queue.publish(batch, chunks)
        Path(self.out).mkdir(parents=True, exist_ok=True)
        slots = max(1, int(self.cfg["eval_workers"]) // size)
        base = int(self.cfg["eval_worker_base"])
        free = [list(range(base + k * size, base + (k + 1) * size)) for k in range(slots)]
        running, results, last_poll = {}, {}, 0.0
        try:
            while len(results) < len(chunks):
                for i, run in list(running.items()):
                    if run["proc"].poll() is None:
                        if time.time() - run["renewed"] > 60:            # keep the lease while the chunk runs
                            g = queue.renew(run["lease"], run["gen"])
                            run.update(gen=g or run["gen"], renewed=time.time())
                        continue
                    del running[i]
                    free.append(run["wids"])
                    run["log"].close()
                    if run["proc"].returncode:
                        raise RuntimeError(f"evaluation chunk {i} failed (exit {run['proc'].returncode}), see eval.log")
                    rows = json.loads(run["rf"].read_text(encoding="utf8"))
                    queue.complete(run["ch"], [dict(r, target=self._enc(r["target"]) or r["target"])
                                               if r.get("target") else r for r in rows], time.time() - run["t"])
                    results[i] = rows
                if time.time() - last_poll > 5:
                    last_poll = time.time()
                    for i, r in queue.results(batch).items():
                        if i not in results and i not in running:
                            results[i] = [dict(x, target=self._dec(x.get("target"))) for x in r["rows"]]
                while free and len(results) + len(running) < len(chunks):
                    took = None
                    for name in queue.open_chunks(batch):
                        i = int(Path(name).stem)
                        if i in running or i in results:
                            continue
                        c = queue.claim(name, accept_local_only=True)
                        if c:
                            took = (i, c)
                            break
                    if took is None:
                        break
                    i, (ch, gen, lease) = took
                    wids = free.pop(0)
                    jf, rf = self.out / f"_chunk_{i}.json", self.out / f"_chunk_{i}_rows.json"
                    dec_jobs = [list(j[:3]) + [self._dec(j[3])] + list(j[4:]) for j in ch["jobs"]]
                    jf.write_text(json.dumps(dict(ckpt=self._dec(ch["ckpt"]), jobs=dec_jobs, worker_ids=wids,
                                                  difficulty=ch["difficulty"], seed=ch["seed"],
                                                  script_com=ch["script_com"])), encoding="utf8")
                    log = open(self.out / "eval.log", "a", encoding="utf8")
                    proc = subprocess.Popen([sys.executable, "-c", evalq.EVAL_CODE, str(jf), str(rf)], stdout=log,
                                            stderr=subprocess.STDOUT, **self._popen_kw())
                    running[i] = dict(proc=proc, rf=rf, lease=lease, gen=gen, wids=wids, t=time.time(),
                                      renewed=time.time(), ch=ch, log=log)
                time.sleep(2)
        finally:
            for run in running.values():
                run["proc"].kill()
                run["log"].close()
        rows = [r for i in sorted(results) for r in results[i]]
        n_local = sum(1 for r in queue.results(batch).values() if str(r.get("owner", "")).startswith("coord@"))
        print(json.dumps(dict(evalq_batch=batch, games=len(rows), chunks=len(chunks), local_chunks=n_local,
                              seconds=round(time.time() - t0, 1))), flush=True)
        queue.drop(batch)
        return rows

    def diag(self, ckpt):
        """tools/diag_v13.py on the fixed validation blocks -> its final JSON (None without --diag-blocks)."""
        if not self.cfg.get("diag_blocks"):
            return None
        cmd = [sys.executable, str(ROOT / "tools/diag_v13.py"), "--ckpt", str(ckpt), "--blocks", self.cfg["diag_blocks"],
               "--clips", str(self.cfg["diag_clips"]), "--threads", str(self.cfg["diag_threads"])]
        p = subprocess.run(cmd, capture_output=True, text=True, **self._popen_kw())
        with open(self.out / "diag.log", "a", encoding="utf8") as f:
            f.write(p.stdout[-20000:] + p.stderr[-20000:])
        if p.returncode:
            return {"error": f"diag_v13 exit {p.returncode}"}
        return last_json(p.stdout)


def last_json(text):
    dec, i, last = json.JSONDecoder(), 0, None
    while i < len(text):
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text):
            break
        try:
            last, i = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            nl = text.find("\n", i)
            i = len(text) if nl < 0 else nl + 1
    return last


# ------------------------------------------------------------------------------------------------------ metrics
def wr(rows):
    n = len(rows)
    return (sum(r["score"][0] == 2 for r in rows) / n) if n else None


def hp_diff(rows):
    vals = [r.get("avg_hp_diff") for r in rows if r.get("avg_hp_diff") is not None]
    return sum(vals) / len(vals) if vals else None


def l3_metrics(diag):
    if not diag or "new" not in diag:
        return None
    new = diag["new"]
    get = lambda *ks: _dig(new, ks)
    return dict(val_dir_nll=get("reliance", "K0", "normal", "dir_nll"),
                k2_dir_nll=get("reliance", "K2", "normal", "dir_nll"),
                typhoon_blanked_rel=get("accept", "typhoon_blanked_rel"),
                bullet_onset_dP_gg=get("accept", "bullet_onset", "true_threat", "normal", "dP_gg"),
                bullet_onset_flip=get("accept", "bullet_onset", "true_threat", "normal", "dir_flip"),
                anticipatory_dP_back=get("accept", "anticipatory", "true_threat", "normal", "dP_back"),
                crush_follow_model=get("onset", "crush_follow_model"))


def _dig(d, ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def rounds_of(rows):
    """Rounds played in these BO3 rows (the score of each game)."""
    return sum(int(r["score"][0]) + int(r["score"][1]) for r in rows if r.get("score"))


def l4_findings(rows):
    """Hard behaviour floor over this round's evaluation games (soku_ai.telemetry.collapse_findings)."""
    try:
        sys.path.insert(0, str(ROOT / "python"))
        from soku_ai.telemetry import collapse_findings
    except Exception as exc:                                      # noqa: BLE001
        return [("ERROR", f"telemetry import: {exc}")]
    if not rows:
        return []
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    comb = {}
    for k in keys:
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)]
        if vals:
            # counts add up over the games, rates average (an approximation of a merged Metrics report)
            comb[k] = sum(vals) if all(isinstance(v, int) for v in vals) else sum(vals) / len(vals)
    try:
        return [list(f) for f in collapse_findings(comb, role="main")]
    except Exception as exc:                                      # noqa: BLE001
        return [("ERROR", f"collapse_findings: {exc}")]


# ------------------------------------------------------------------------------------------- population league
GROUPS = {
    # main-exploiter character groups (docs/v13_league_population.md: pro-corpus play-style stats); style only through
    # the existing knobs (KL strength, entropy, opponents); rewards: minimal_v1 everywhere except mx_hybrid (one t125
    # kept for observation; user decision 2026-12-12 - style emerges from characters and opponents, not taken weight)
    "pressure": dict(chars=[5, 6, 10, 11, 17], reward_profile="minimal_v1", kl_coef=.025, kl_final=.015, entropy=.0005),
    "zoning": dict(chars=[3, 4, 15, 18, 19], reward_profile="minimal_v1", kl_coef=.025, kl_final=.015, entropy=.0005),
    "hybrid": dict(chars=[0, 1, 2, 8, 13], reward_profile="minimal_t125", kl_coef=.025, kl_final=.015, entropy=.001),
    "special": dict(chars=[7, 9, 12, 14, 16], reward_profile="minimal_v1", kl_coef=.02, kl_final=.01, entropy=.001),
}
SPECIALIST = {"main_utsuho": 18, "main_youmu": 5}
UNIVERSAL_CHARS = [c for c in ALL_CHARS if c not in (5, 18)]


def default_learners():
    L = [dict(name="main_utsuho", role="main", chars=[18]),
         dict(name="main_youmu", role="main", chars=[5]),
         dict(name="main_universal", role="main", chars=list(UNIVERSAL_CHARS))]
    for g, spec in GROUPS.items():
        L.append(dict(name=f"mx_{g}", role="main_exploiter", chars=list(spec["chars"]),
                      reward_profile=spec["reward_profile"], kl_coef=spec["kl_coef"], kl_final=spec["kl_final"],
                      entropy=spec["entropy"]))
    L.append(dict(name="lx_1", role="league_exploiter", chars=list(ALL_CHARS), reward_profile="minimal_v1",
                  kl_coef=.03, kl_final=.015, entropy=.0005))
    L.append(dict(name="lx_2", role="league_exploiter", chars=list(ALL_CHARS), reward_profile="minimal_v1",
                  kl_coef=.03, kl_final=.015, entropy=.001))
    return L


PLACEMENTS = {
    # VM -> learners (the coordinator runs on vm1 next to its learner and owns the evaluation workers)
    6: {"vm1": ["main_utsuho"], "vm2": ["main_youmu"], "vm3": ["main_universal"],
        "vm4": ["mx_pressure", "mx_zoning"], "vm5": ["mx_hybrid", "mx_special"], "vm6": ["lx_1", "lx_2"]},
    5: {"vm1": ["main_utsuho"], "vm2": ["main_youmu"], "vm3": ["main_universal", "lx_1"],
        "vm4": ["mx_pressure", "mx_zoning"], "vm5": ["mx_hybrid", "mx_special", "lx_2"]},
    4: {"vm1": ["main_utsuho", "lx_1"], "vm2": ["main_youmu", "lx_2"], "vm3": ["main_universal", "mx_special"],
        "vm4": ["mx_pressure", "mx_zoning", "mx_hybrid"]},
    1: {"vm1": [l["name"] for l in default_learners()]},
}


class Store:
    """The league's shared files: a local directory, mirrored to a bucket (`remote`, e.g. gs://b/league) when given.
    Every file has one writer: pool.json / targets.json / control/* / eval/* / best/* / frozen/* the coordinator,
    published/<name>.json and snapshots/<name>/* that learner."""

    def __init__(self, root, remote=None, tool=("gcloud", "storage")):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.remote = remote.rstrip("/") if remote else None
        self.tool = list(tool)

    def path(self, rel):
        return self.root / rel

    def _run(self, args):
        if self.remote is None:
            return 0
        return subprocess.call(self.tool + args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def pull(self, rel, tree=False):
        """Bring `rel` (a file, or a directory with tree=True) from the bucket; missing remote files are fine."""
        if self.remote is None:
            return
        dst = self.path(rel)
        if tree:
            dst.mkdir(parents=True, exist_ok=True)
            self._run(["rsync", "-r", f"{self.remote}/{rel}", str(dst)])
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            self._run(["cp", f"{self.remote}/{rel}", str(dst)])

    def push(self, rel):
        if self.remote is None:
            return
        self._run(["cp", str(self.path(rel)), f"{self.remote}/{rel}"])

    def read_json(self, rel, default=None):
        p = self.path(rel)
        try:
            return json.loads(p.read_text(encoding="utf8"))
        except (OSError, ValueError):
            return default

    def write_json(self, rel, obj, push=True):
        p = self.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(obj, indent=1), encoding="utf8")
        tmp.replace(p)
        if push:
            self.push(rel)

    def put_file(self, src, rel):
        p = self.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        shutil.copyfile(src, tmp)
        tmp.replace(p)
        self.push(rel)


def write_slim(src, dst):
    """A weights-only copy of a train_ppo checkpoint for the shared pool: config + model_state_dict + a small
    `training` dict (settings, global_steps, updates). `training` stays present so every reader treats it as a PPO
    policy (InferenceSpec / opponent_temperature: T = 1.0); optimizer, PFSP books and RNG states are left out."""
    import torch
    ck = torch.load(src, map_location="cpu", weights_only=False)
    tr = ck.get("training") or {}
    slim = dict(config=ck["config"], model_state_dict=ck["model_state_dict"],
                training=dict(settings=tr.get("settings", {}), global_steps=tr.get("global_steps", 0),
                              updates=tr.get("updates", 0), slim=True))
    tmp = Path(str(dst) + ".tmp")
    torch.save(slim, tmp)
    tmp.replace(dst)
    return dst


def learner_spec(cfg, name):
    for l in cfg["learners"]:
        if l["name"] == name:
            return l
    raise KeyError(name)


def entry_chars(e):
    """The characters a pool entry plays as an opponent (None = any)."""
    if e.get("fixed_char") is not None:
        return [e["fixed_char"]]
    return e.get("chars")


class Learner:
    """One persistent learner of the population: runs train_ppo block after block (resuming its own latest.pt after a
    preemption), publishes each block's checkpoint, and follows the coordinator's pool / targets / control files."""

    def __init__(self, store, name, work, runner=None, log=print):
        self.store, self.name, self.log = store, name, log
        store.pull("config.json")
        self.cfg = store.read_json("config.json")
        if self.cfg is None:
            raise FileNotFoundError(f"{store.path('config.json')}: run `init` first")
        self.spec = learner_spec(self.cfg, name)
        self.host = next((h for h, ls in self.cfg["placement"].items() if name in ls), None)
        self.work = Path(work) / name
        self.work.mkdir(parents=True, exist_ok=True)
        self.state_path = self.work / "state.json"
        try:
            self.s = json.loads(self.state_path.read_text(encoding="utf8"))
        except (OSError, ValueError):
            self.s = dict(generation=0, restarts=0, block=0, lr_scale=1.0, kl_scale=1.0, collapses=0, errors=0,
                          status="new", milestones=[])
        self.runner = runner or Runner(dict(self.cfg, eval_workers=1, eval_worker_base=0), self.work)

    # -- persistence
    def save(self):
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.s, indent=1), encoding="utf8")
        tmp.replace(self.state_path)

    def train_stats(self, n=20):
        """Round win rate (pooled) and mean HP difference over the run's last n updates: the coordinator checks an
        exploiter whose training games already beat its targets first."""
        rows = []
        try:
            with open(self.out / "metrics.jsonl", encoding="utf8") as f:
                for line in f:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass
        except OSError:
            return None
        rows = [r for r in rows[-n:] if r.get("rounds_played")]
        if not rows:
            return None
        rounds = sum(int(r["rounds_played"]) for r in rows)
        won = sum(float(r.get("round_win_rate") or 0.0) * int(r["rounds_played"]) for r in rows)
        hp = [float(r["avg_hp_diff"]) for r in rows if r.get("avg_hp_diff") is not None]
        return dict(round_wr=won / rounds, hp_diff=sum(hp) / len(hp) if hp else None, rounds=rounds, updates=len(rows))

    def publish(self):
        self.store.write_json(f"published/{self.name}.json", dict(self.s, name=self.name, role=self.spec["role"],
                                                                  chars=self.spec["chars"], t=time.time()))

    @property
    def out(self):
        return self.work / f"g{self.s['generation']}r{self.s['restarts']}"

    # -- train_ppo arguments
    def slot(self):
        """(workers, worker_base, train_threads) of this learner on its VM (learners of one VM split it)."""
        c = self.cfg
        hs = (c.get("host_slots") or {}).get(self.host)      # VM-local patch: smaller hosts (c3-highcpu-44)
        if hs and len(c["placement"].get(self.host, [])) == 1:
            return int(hs["workers"]), int(hs.get("base", 0)), int(hs["threads"])
        mates = self.cfg["placement"].get(self.host, [self.name])
        k, n = mates.index(self.name), len(mates)
        coord = self.host == c.get("coordinator_host")
        workers = max(1, (c["workers_per_vm"] - (c["eval_workers"] if coord else 0)) // n)
        threads = max(1, c["train_threads"] // n) if n > 1 else c["train_threads"]
        return workers, k * workers * 2, threads

    def args(self, pool, targets, updates):
        c, sp, s = self.cfg, self.spec, self.s
        workers, base, threads = self.slot()
        latest = self.out / "latest.pt"
        anchor = str(self.store.path(c["anchor_rel"]))
        a = ["--out-dir", self.out, "--updates", updates]
        role = sp["role"]
        if latest.exists():
            a += ["--init-from", latest]
        else:
            a += ["--init-from", anchor, "--kl-anchor", anchor, "--snapshot-every", 10 ** 6, "--eval-every", 0,
                  "--opponents", ",".join(map(str, ALL_CHARS))]
            if len(sp["chars"]) == 1:
                a += ["--p1-char", sp["chars"][0]]
            else:
                a += ["--p1-chars", ",".join(map(str, sp["chars"]))]
            a += ["--schedule", "exploiter" if role == "main_exploiter" else "league"]
            if role == "main_exploiter":
                a += ["--no-exploiter-bonus"]
        # role-aware collapse rules (telemetry.turtle_rule; user decision 2026-12-12): a main exploiter stops only for
        # real idling (passive > 0.50), KL explosion, spam or hold collapse - a guard-heavy one that wins is frozen
        # into the pool instead; Mains and league exploiters: guard rate > 0.30, passive > 0.45, pooled crushes
        a += ["--collapse-role", role]
        if role == "main_exploiter":
            a += ["--target", *[str(self.store.path(t)) for t in targets]]
        else:
            a += ["--bc-anchor-frac", c["bc_anchor_frac"] if role == "main" else c["lx_anchor_frac"],
                  "--pfsp-hard-frac", c["pfsp_hard_frac"]]
            if pool:
                a += ["--opponent-pool", *[str(self.store.path(e["path"])) for e in pool]]
            if role == "main" and len(sp["chars"]) == 1:
                a += ["--mirror-keep", c["mirror_keep"]]
        kl0 = sp.get("kl_coef", c["kl_coef"]) * s["kl_scale"]
        kl1 = sp.get("kl_final", c["kl_final"]) * s["kl_scale"]
        a += ["--com-fraction", 0, "--auto-stop", "--auto-stop-mode", "collapse_only",
              "--reward-profile", sp.get("reward_profile", c["reward_profile"]),
              *(["--gamma", sp.get("gamma", c["gamma"])] if c.get("gamma") else []),
              "--workers", workers, "--worker-base", base, "--rollout-steps", c["rollout_steps"],
              "--lr", c["lr"] * s["lr_scale"], "--kl-coef", kl0, "--kl-final", kl1,
              "--entropy-coef", sp.get("entropy", c["entropy"]), "--batch-chunks", c["batch_chunks"],
              "--train-threads", threads, "--actor-nice", c["actor_nice"]]
        return [str(x) for x in a] + list(c["train_args"])

    def pool_for_me(self, pool):
        """Mains / league exploiters: every pool entry whose file is here already (the bucket sync may lag), the
        anchor excluded (it is train_ppo's KL anchor and pool entry anyway)."""
        return [e for e in pool.get("entries", []) if e["kind"] != "anchor" and self.store.path(e["path"]).is_file()]

    # -- one block
    def step(self):
        st = self.store
        for rel in ("pool.json", "targets.json", f"control/{self.name}.json"):
            st.pull(rel)
        st.pull("frozen", tree=True)
        st.pull("snapshots", tree=True)
        ctl = st.read_json(f"control/{self.name}.json", {}) or {}
        if ctl.get("stop"):
            self.s["status"] = "stopped"
            self.save()
            self.publish()
            return False
        gen = int(ctl.get("generation", 0))
        if gen != self.s["generation"]:
            # the coordinator froze this exploiter: start over from the anchor
            if self.spec["role"] in ("main_exploiter", "league_exploiter"):
                self.new_run_overrides()
            self.s.update(generation=gen, restarts=0, block=0, lr_scale=1.0, kl_scale=1.0, collapses=0, errors=0,
                          status="restarted")
            self.save()
        pool = st.read_json("pool.json", {"entries": []}) or {"entries": []}
        targets = [t for t in (st.read_json("targets.json", {}) or {}).get("main_exploiter_targets", [])
                   if st.path(t).is_file()]
        if self.spec["role"] == "main_exploiter" and not targets:
            self.log(json.dumps(dict(learner=self.name, waiting="no Main snapshot to target yet")))
            return "wait"
        rc = self.runner.train(self.args(self.pool_for_me(pool), targets, self.cfg["block_updates"]),
                               self.work / "train.log")
        latest = self.out / "latest.pt"
        if rc == 2:
            return self._collapse()
        if rc != 0:
            self.s["errors"] += 1
            self.s["status"] = f"train_error rc={rc}"
            self.save()
            self.publish()
            return self.s["errors"] <= self.cfg["max_retries"]
        if not latest.exists():
            return True
        self.s["block"] += 1
        self.s.update(errors=0, collapses=0, status="ok")
        rel = f"snapshots/{self.name}/g{self.s['generation']}r{self.s['restarts']}_b{self.s['block']}.pt"
        # the full checkpoint (optimizer, PFSP books) stays here for rollback; the store gets the weights only
        full = self.work / "milestones" / Path(rel).name
        full.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(latest, full)
        slim = self.work / "milestones" / ("_slim_" + Path(rel).name)
        write_slim(latest, slim)
        st.put_file(slim, rel)
        slim.unlink(missing_ok=True)
        self.s["milestones"].append(dict(path=rel, full=str(full), train=self.train_stats(), generation=self.s["generation"],
                                         block=self.s["block"]))
        self.s["milestones"] = self.s["milestones"][-200:]
        self.save()
        self.publish()
        return True

    def _collapse(self):
        """Sustained collapse (train_ppo exit 2): a Main rolls back to its last published block at LR x0.5 / KL x1.5
        (two in a row: the learner stops with an alarm); an exploiter starts over from the anchor."""
        self.s["collapses"] += 1
        if self.spec["role"] == "main_exploiter" and (self.out / "latest.pt").exists():
            # its last state before the restart stays a freeze candidate: published as a milestone of this generation
            # (the coordinator checks it against the Mains like any block)
            self.s["block"] += 1
            rel = f"snapshots/{self.name}/g{self.s['generation']}r{self.s['restarts']}_b{self.s['block']}.pt"
            slim = self.work / "milestones" / ("_slim_" + Path(rel).name)
            slim.parent.mkdir(parents=True, exist_ok=True)
            write_slim(self.out / "latest.pt", slim)
            self.store.put_file(slim, rel)
            slim.unlink(missing_ok=True)
            self.s["milestones"].append(dict(path=rel, generation=self.s["generation"], block=self.s["block"],
                                             train=self.train_stats(), pre_collapse=True))
        if self.spec["role"] != "main":
            # an exploiter that collapsed once restarts with a stronger KL and an anchor quota (coordinator policy
            # 2026-12-12: lx_1, mx_zoning, mx_pressure2 turtled); every later train_ppo invocation reads it
            reason = self._collapse_reason()
            if not (self.spec["role"] == "main_exploiter" and "TURTLE" in reason):
                self.harden()
            if self.spec["role"] in ("main_exploiter", "league_exploiter"):
                self.new_run_overrides()
            self.s.update(restarts=self.s["restarts"] + 1, block=0, status="collapse_restart",
                          last_collapse=reason)
            self.save()
            self.publish()
            return True
        if self.s["collapses"] >= 2:
            self.s["status"] = "ALARM: two collapses in a row"
            self.save()
            self.publish()
            return False
        mine = [m for m in self.s["milestones"] if m["generation"] == self.s["generation"]]
        latest = self.out / "latest.pt"
        full = Path(mine[-1].get("full", "")) if mine else None
        if full is not None and full.is_file():
            shutil.copyfile(full, latest)                # the full local milestone (optimizer state included)
        elif mine:
            self.store.pull(mine[-1]["path"])
            shutil.copyfile(self.store.path(mine[-1]["path"]), latest)
        else:
            shutil.rmtree(self.out, ignore_errors=True)
        self.s["lr_scale"] *= 0.5
        self.s["kl_scale"] *= 1.5
        self.s["status"] = "rolled_back"
        self.save()
        self.publish()
        return True

    COLLAPSE_HARDENING = dict(kl_coef=0.05, kl_final=0.03, bc_anchor_frac=0.15)

    def _collapse_reason(self):
        """The early-stop reason train_ppo wrote for this run (early_stop.json), '' when unknown."""
        try:
            return str(json.loads((self.out / "early_stop.json").read_text(encoding="utf8")).get("reason", ""))
        except (OSError, ValueError):
            return ""

    EXPLOITER_NEW_RUN = dict(gamma=0.997)        # user decision 2026-12-12: from an exploiter's next run on

    def new_run_overrides(self):
        """Exploiter settings that apply from its next run (a restart from the anchor) on: written to its overrides."""
        p = self.work / "overrides.json"
        try:
            ov = json.loads(p.read_text(encoding="utf8"))
        except (OSError, ValueError):
            ov = {}
        ov.update(self.EXPLOITER_NEW_RUN)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(ov), encoding="utf8")
        tmp.replace(p)
        return ov

    def harden(self):
        """Merge COLLAPSE_HARDENING into work/<learner>/overrides.json (train_ppo.apply_overrides)."""
        p = self.work / "overrides.json"
        try:
            ov = json.loads(p.read_text(encoding="utf8"))
        except (OSError, ValueError):
            ov = {}
        ov.update(self.COLLAPSE_HARDENING)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(ov), encoding="utf8")
        tmp.replace(p)
        self.s["hardened"] = True
        return ov

    def run(self, poll=60):
        while True:
            r = self.step()
            if r is False:
                return self.s
            if r == "wait":
                time.sleep(poll)


class Coordinator:
    """Pool / targets / control of the population, and every evaluation: Main milestones (AUTO_EVAL, per character
    best), main exploiters (>= freeze_wr vs their current targets: frozen into the pool, restarted from the anchor),
    league exploiters (beat the pool on average: frozen, not reset)."""

    def __init__(self, store, work, runner=None, log=print):
        self.store, self.log = store, log
        store.pull("config.json")
        self.cfg = store.read_json("config.json")
        self.work = Path(work) / "coordinator"
        self.work.mkdir(parents=True, exist_ok=True)
        self.runner = runner or Runner(self.cfg, self.work)
        if hasattr(self.runner, "store_root"):
            self.runner.store_root = str(store.root)        # shared evaluation queue: store-relative checkpoints
        self.s = store.read_json("coordinator.json") or dict(seen={}, generation={}, best={}, elo_rounds=0,
                                                             frozen=[], unhealthy=[])
        self.rng = random.Random(self.cfg["seed"])
        self.last_gate = None

    def save(self):
        self.store.write_json("coordinator.json", self.s)

    # -- pool
    def pool(self):
        return self.store.read_json("pool.json") or dict(entries=[dict(name="anchor", path=self.cfg["anchor_rel"],
                                                                       kind="anchor", chars=None, fixed_char=None)])

    def add_entry(self, pool, **e):
        pool["entries"].append(dict(e, added=time.time()))
        # Main lineages keep their newest pool_per_lineage snapshots in the pool (all stay on disk)
        cap = self.cfg["pool_per_lineage"]
        mains = [x for x in pool["entries"] if x["kind"] == "main" and x["owner"] == e.get("owner")]
        if e["kind"] == "main" and len(mains) > cap:
            drop = {x["path"] for x in mains[:len(mains) - cap]}
            pool["entries"] = [x for x in pool["entries"] if x["path"] not in drop]

    # -- evaluation helpers
    def _jobs(self, agent_chars, rivals, n, k_values=(0, 2)):
        """n BO3 jobs: own character from agent_chars, rival = (path, chars) round robin, K alternating."""
        jobs = []
        for j in range(n):
            path, rchars = rivals[j % len(rivals)]
            tc = self.rng.choice(rchars) if rchars else self.rng.choice(ALL_CHARS)
            k = k_values[(j // len(rivals)) % len(k_values)]
            jobs.append([j, "neural", tc, str(self.store.path(path)),
                         dict(p1_char=self.rng.choice(agent_chars), target_char=tc, p1_k=k, p2_k=k)])
        return jobs

    def eval_main(self, name, spec, m, pool):
        """AUTO_EVAL of a Main milestone: L1 games / Elo vs the anchor, its own last milestones, the other Mains'
        newest and the frozen exploiters; L2 external yardsticks (specialist Mains); L3 diag; L4 collapse
        findings (per character)."""
        c = self.cfg
        own = [e for e in pool["entries"] if e["kind"] == "main" and e["owner"] == name][-c["l1_past"] - 1:-1]
        others = {}
        for e in pool["entries"]:
            if e["kind"] == "main" and e["owner"] != name:
                others[e["owner"]] = e
        frozen = [e for e in pool["entries"] if e["kind"] == "frozen_exploiter"][-c["l1_frozen"]:]
        anchor = [e for e in pool["entries"] if e["kind"] == "anchor"]
        rivals = [(e["path"], entry_chars(e), e["name"]) for e in anchor + own + list(others.values()) + frozen]
        rows = self.runner.games(self.store.path(m["path"]), self._jobs(spec["chars"], [r[:2] for r in rivals],
                                                                        c["l1_games"]))
        by_path = {str(self.store.path(p)): nm for p, _, nm in rivals}
        me = Path(m["path"]).stem
        agent = f"{name}/{me}"
        games = self.store.read_json("eval/elo_games.json", []) or []
        rnd = self.s["elo_rounds"] = self.s["elo_rounds"] + 1
        for r in rows:
            games.append([agent, by_path.get(str(r["target"]), str(r["target"])), 1.0 if r["score"][0] == 2 else 0.0,
                          int(r.get("p1_char", -1)), rnd])
        self.store.write_json("eval/elo_games.json", games)
        elo = bradley_terry([tuple(g[:3]) for g in games], "anchor")
        per_char = {}
        for ch in spec["chars"]:
            rr = [r for r in rows if r.get("p1_char") == ch]
            if rr:
                # a per-character L4 finding blocks only on >= l4_min_rounds rounds of that character (user decision
                # 2026-12-12: universal b8 was blocked by TURTLE on 5-7 games per character)
                nr = rounds_of(rr)
                enough = nr >= c.get("l4_min_rounds", 20)
                per_char[ch] = dict(n=len(rr), rounds=nr, wr=wr(rr), l4=l4_findings(rr) if enough else [])
                if not enough:
                    per_char[ch]["l4_note"] = "insufficient data"
        res = dict(name=name, milestone=m["path"], agent=agent, elo=elo.get(agent), wr_vs=None, per_char=per_char,
                   l4=l4_findings(rows))
        if len(spec["chars"]) == 1:
            res["l2"] = self.l2(m["path"], spec["chars"][0])
        res["l3"] = l3_metrics(self.runner.diag(self.store.path(m["path"]))) if c.get("diag_blocks") else None
        self.store.write_json(f"eval/{name}/{me}.json", res)
        return res

    def l2(self, rel, char):
        c, res = self.cfg, {}
        ck = self.store.path(rel)
        for k in (0, 2):
            jobs = [[j, "com", self.rng.choice(c["script_chars"]), None, dict(p1_char=char, p1_k=k)]
                    for j in range(c["l2_script_games"] // 2)]
            rows = [r for r in self.runner.games(ck, jobs, script_com=True) if not r.get("script_fallback")]
            res[f"script_k{k}"] = dict(n=len(rows), wr=wr(rows), hp_diff=hp_diff(rows))
            if c["legacy_pool"]:
                jobs = [[j, "neural", 0, c["legacy_pool"][j % len(c["legacy_pool"])], dict(p1_char=char, p1_k=k)]
                        for j in range(c["l2_legacy_games"] // 2)]
                rows = self.runner.games(ck, jobs)
                res[f"legacy_k{k}"] = dict(n=len(rows), wr=wr(rows), hp_diff=hp_diff(rows))
        jobs = [[j, "com", self.rng.choice(c["com_chars"]), None, dict(p1_char=char)] for j in range(c["l2_com_games"])]
        rows = self.runner.games(ck, jobs, difficulty=3)
        res["com"] = dict(n=len(rows), wr=wr(rows))
        parts = [v["wr"] for k, v in res.items() if k != "com" and v["wr"] is not None]
        res["l2_score"] = sum(parts) / len(parts) if parts else None
        return res

    def gates(self, spec, ev):
        """Characters of this milestone that pass the hard gates: no overall L4 collapse, L3 not distorted, no
        per-character L4 finding (those need >= l4_min_rounds rounds), L2 within l2_regress_max of the slot's best."""
        c = self.cfg
        if ev["l4"]:
            return [], "L4"
        l3 = ev.get("l3")
        if l3:
            # ABSOLUTE caps against a collapse into non-human movement (uniform 9-way direction NLL = 2.20; user
            # correction 2026-12-12: not a ratio to the anchor, which blocked every Main that got stronger)
            cap, cap2 = c.get("l3_dir_nll_max", 1.05), c.get("l3_k2_dir_nll_max", 1.10)
            if l3.get("val_dir_nll") is None or l3["val_dir_nll"] > cap:
                return [], f"L3 val_dir_nll {l3.get('val_dir_nll')} > {cap}"
            if l3.get("k2_dir_nll") is not None and l3["k2_dir_nll"] > cap2:
                return [], f"L3 k2_dir_nll {l3['k2_dir_nll']} > {cap2}"
            if l3.get("typhoon_blanked_rel") is not None and l3["typhoon_blanked_rel"] > c["l3_typhoon_max"]:
                return [], "L3 typhoon"
        out = []
        for ch in spec["chars"]:
            pc = ev["per_char"].get(ch) or ev["per_char"].get(str(ch))
            if not pc:
                continue                             # no game of this character in the evaluation
            if pc["l4"] and pc.get("rounds", 2.5 * pc.get("n", 0)) >= c.get("l4_min_rounds", 20):
                continue
            best = self.s["best"].get(str(ch)) or {}
            s2, b2 = (ev.get("l2") or {}).get("l2_score"), best.get("l2_score")
            if s2 is not None and b2 is not None and s2 < b2 - c["l2_regress_max"]:
                continue
            out.append(ch)
        return out, None

    def head_to_head(self, rel, rivals):
        """Mirror BO3 games of milestone `rel` vs each character's current best {char: best path}, K0 / K2
        alternating: h2h_screen_games (default 20) per character first, the rest of h2h_games (default 40) only for
        a character whose screen is >= h2h_screen_wr (default 0.5). All characters of a stage in one batch.
        -> {char: (win rate, games)}."""
        c = self.cfg
        total, first = c.get("h2h_games", 40), min(c.get("h2h_games", 40), c.get("h2h_screen_games", 20))

        def batch(chars, n):
            jobs = []
            for ch in chars:
                for j in self._jobs([ch], [(rivals[ch], [ch])], n):
                    jobs.append([len(jobs)] + j[1:])
            rows = self.runner.games(self.store.path(rel), jobs) if jobs else []
            by = {}
            for r in rows:
                by.setdefault(int(r.get("p1_char", -1)), []).append(r)
            return by

        rows = batch(list(rivals), first)
        more = [ch for ch in rivals if total > first and (wr(rows.get(ch, [])) or 0.0) >= c.get("h2h_screen_wr", 0.5)]
        for ch, rr in batch(more, total - first).items():
            rows.setdefault(ch, []).extend(rr)
        return {ch: (wr(rows.get(ch, [])), len(rows.get(ch, []))) for ch in rivals}

    def promote(self, name, spec, m, ev, measure_all=False):
        """Per-character best (user decision 2026-12-12): a milestone that passes the gates replaces a character's
        best only by beating it head to head (>= h2h_wr, default 0.55, in mirror games of that character) - not by
        Elo, which inflates early while the pool is small. The first healthy milestone of a character becomes its
        best. measure_all: play the head-to-head for every character even when the gates block (re-evaluation
        report). -> (characters promoted, {char: h2h result})."""
        c = self.cfg
        ok, why = self.gates(spec, ev)
        chars = list(spec["chars"]) if measure_all else ok
        rivals = {ch: self.s["best"][str(ch)]["path"] for ch in chars
                  if self.s["best"].get(str(ch)) and self.s["best"][str(ch)]["path"] != m["path"]}
        h2h = self.head_to_head(m["path"], rivals) if rivals else {}
        out = []
        for ch in ok:
            best = self.s["best"].get(str(ch))
            if best and best["path"] == m["path"]:
                continue
            w, n = h2h.get(ch, (None, 0))
            if best and (w is None or w < c.get("h2h_wr", 0.55)):
                continue
            rec = dict(char=ch, path=m["path"], owner=name, elo=ev["elo"], l2_score=(ev.get("l2") or {}).get("l2_score"),
                       h2h_wr=w, h2h_n=n, replaced=(best or {}).get("path"), t=time.time())
            self.s["best"][str(ch)] = rec
            self.store.write_json(f"best/{ch}.json", rec)
            out.append(ch)
        self.last_gate = why
        return out, {str(ch): dict(wr=w, n=n, vs=rivals[ch]) for ch, (w, n) in h2h.items()}

    def reevaluate(self, name, rel, pool):
        """Best selection again for one Main milestone (control/reeval.json): its stored evaluation (or a new one),
        the gates, the head-to-head vs every character's current best (played even where the gates block)."""
        spec = next(sp for sp in self.cfg["learners"] if sp["name"] == name)
        m = dict(path=rel)
        ev = self.store.read_json(f"eval/{name}/{Path(rel).stem}.json")
        if ev:
            ev["per_char"] = {int(k): v for k, v in ev["per_char"].items()}
        else:
            ev = self.eval_main(name, spec, m, pool)
        best, h2h = self.promote(name, spec, m, ev, measure_all=True)
        return [dict(event="main_reevaluated", learner=name, milestone=rel, best_for=best, gate=self.last_gate,
                     h2h=h2h)]

    def check_vs(self, rel, chars, rivals, n):
        rows = self.runner.games(self.store.path(rel), self._jobs(chars, rivals, n))
        return wr(rows), len(rows)

    def screened_check(self, rel, chars, rivals):
        """Main-exploiter freeze check: exploiter_screen_games (default 20) first; only a screen at >=
        exploiter_screen_wr (default 0.5) plays the rest of the exploiter_games, judged on all games together."""
        c = self.cfg
        total = c["exploiter_games"]
        first = min(total, c.get("exploiter_screen_games", 20))
        rows = self.runner.games(self.store.path(rel), self._jobs(chars, rivals, first))
        w = wr(rows)
        if total > first and w is not None and w >= c.get("exploiter_screen_wr", 0.5):
            rows = rows + self.runner.games(self.store.path(rel), self._jobs(chars, rivals, total - first))
        return wr(rows), len(rows)

    # -- one pass
    def reconcile(self):
        """Freezes a killed pass did not persist: every frozen/*.pt of the store is in the pool, and a learner's
        generation is at least the one its control file announced (the file is written right after the freeze)."""
        st, pool = self.store, self.pool()
        st.pull("frozen", tree=True)
        st.pull("control", tree=True)
        names = sorted((sp["name"] for sp in self.cfg["learners"]), key=len, reverse=True)
        specs = {sp["name"]: sp for sp in self.cfg["learners"]}
        have = {e["path"] for e in pool["entries"]}
        fixed = []
        for f in sorted(st.path("frozen").glob("*.pt"), key=lambda f: f.stat().st_mtime):
            rel = f"frozen/{f.name}"
            owner = next((n for n in names if f.stem.startswith(n + "_")), None)
            if rel in have or owner is None:
                continue
            stem = f.stem[len(owner) + 1:]
            self.add_entry(pool, name=f"{owner}/{stem}", path=rel, kind="frozen_exploiter", owner=owner,
                           fixed_char=None, chars=list(specs[owner]["chars"]))
            if rel not in self.s["frozen"]:
                self.s["frozen"].append(rel)
            fixed.append(rel)
        for n in specs:
            g = int((st.read_json(f"control/{n}.json", {}) or {}).get("generation", 0))
            if g > self.s["generation"].get(n, 0):
                self.s["generation"][n] = g
                fixed.append(f"{n}:generation={g}")
        if fixed:
            self.persist(pool, [dict(event="reconciled", items=fixed)])
        return fixed

    def persist(self, pool, events=()):
        """pool.json + targets.json, then coordinator.json, then the event log: after every evaluated item, so a
        restart never loses a freeze or a Main evaluation (each file is replaced atomically)."""
        self._publish_targets(pool)
        self.save()
        if events:
            for ev in events:
                self.log(json.dumps(ev))
            hist = self.store.read_json("eval/events.json", []) or []
            self.store.write_json("eval/events.json", (hist + list(events))[-5000:])

    PRIORITY = {"main": 0, "main_exploiter_hot": 1, "main_exploiter": 2, "league_exploiter": 3}

    def queue(self):
        """The pass's work items, most urgent first: Main milestones (newest per Main), main exploiters whose
        training games already beat the Mains (round win rate >= freeze_wr), other main exploiters, league
        exploiters; oldest first within a class."""
        st, c = self.store, self.cfg
        items, skipped = [], []
        for spec in c["learners"]:
            name = spec["name"]
            pub = st.read_json(f"published/{name}.json")
            if not pub:
                continue
            seen = self.s["seen"].get(name)
            new = [m for m in pub.get("milestones", []) if seen is None or m["path"] not in seen]
            if not new:
                continue
            m, role = new[-1], spec["role"]          # newest unseen milestone only; the older ones are passed over
            skipped.append((name, [x["path"] for x in new[:-1]]))
            if role == "main_exploiter":
                if m["generation"] != self.s["generation"].get(name, 0):
                    skipped.append((name, [m["path"]]))     # a block of a generation already frozen / restarted
                    continue
                if ((m.get("train") or {}).get("round_wr") or 0.0) >= c["freeze_wr"]:
                    role = "main_exploiter_hot"
            items.append((self.PRIORITY[role], pub.get("t", 0), name, spec, m))
        for name, paths in skipped:
            if paths:
                self.mark_seen(name, paths)
        items.sort(key=lambda x: x[:2])
        return items

    def mark_seen(self, name, paths):
        self.s["seen"].setdefault(name, []).extend(paths)
        self.s["seen"][name] = self.s["seen"][name][-400:]

    def step(self, budget=None):
        """One pass: work items one at a time in priority order, everything persisted after each; the pass ends
        once it ran longer than pass_budget_s (default 30 min) - the rest stays unseen for the next pass."""
        st, c = self.store, self.cfg
        budget = c.get("pass_budget_s", 1800) if budget is None else budget
        st.pull("published", tree=True)
        st.pull("snapshots", tree=True)
        t0 = time.time()
        pool = self.pool()
        events = []
        st.pull("control/reeval.json")
        todo = list((st.read_json("control/reeval.json", {}) or {}).get("items", []))
        if todo:                                     # re-evaluation requests: one per pass, before the queue
            it = todo.pop(0)
            pool = self.pool()
            ev = self.reevaluate(it["name"], it["milestone"], pool)
            st.write_json("control/reeval.json", dict(items=todo))
            self.persist(pool, ev)
            events += ev
        for k, (_, _, name, spec, m) in enumerate(self.queue()):
            if k and time.time() - t0 > budget:            # at least one item per pass
                events.append(dict(event="pass_budget", left_for_next=name))
                self.log(json.dumps(events[-1]))
                break
            pool = self.pool()                       # what the last item persisted
            ev = self.process(name, spec, m, pool)
            self.mark_seen(name, [m["path"]])
            self.persist(pool, ev)
            events += ev
        self.persist(pool)
        return events

    def process(self, name, spec, m, pool):
        """Evaluate one milestone; returns its events (pool / state changed in place, persisted by the caller)."""
        st, c = self.store, self.cfg
        gen = self.s["generation"].get(name, 0)
        if spec["role"] == "main":
            ev = self.eval_main(name, spec, m, pool)
            if ev["l4"]:
                self.s["unhealthy"].append(m["path"])
                return [dict(event="main_unhealthy", learner=name, milestone=m["path"], l4=ev["l4"])]
            single = len(spec["chars"]) == 1
            self.add_entry(pool, name=f"{name}/{Path(m['path']).stem}", path=m["path"], kind="main",
                           owner=name, fixed_char=spec["chars"][0] if single else None,
                           chars=None if single else list(spec["chars"]))
            best, h2h = self.promote(name, spec, m, ev)
            return [dict(event="main_milestone", learner=name, milestone=m["path"], elo=ev["elo"], best_for=best,
                         gate=self.last_gate, h2h=h2h)]
        if spec["role"] == "main_exploiter":
            targets = (st.read_json("targets.json", {}) or {}).get("main_exploiter_targets", [])
            if not targets:
                return []
            w, n = self.screened_check(m["path"], spec["chars"], [(t, None) for t in targets])
            out = [dict(event="exploiter_check", learner=name, milestone=m["path"], wr=w, games=n, train=m.get("train"))]
            if w is not None and w >= c["freeze_wr"]:
                self._freeze(pool, name, spec, m)
                self.s["generation"][name] = gen + 1
                # pool + coordinator state first, then the restart signal (reconcile() covers a crash in between)
                self.persist(pool)
                st.write_json(f"control/{name}.json", dict(generation=gen + 1))
                out.append(dict(event="exploiter_frozen", learner=name, milestone=m["path"], wr=w,
                                restart_generation=gen + 1))
            return out
        cand = [e for e in pool["entries"] if e.get("owner") != name]
        sample = [self.rng.choice(cand) for _ in range(min(c["lx_rivals"], len(cand)))]
        w, n = self.check_vs(m["path"], spec["chars"], [(e["path"], entry_chars(e)) for e in sample],
                             c["exploiter_games"])
        out = [dict(event="league_exploiter_check", learner=name, milestone=m["path"], wr=w)]
        if w is not None and w > c["lx_freeze_wr"]:
            self._freeze(pool, name, spec, m)
            out.append(dict(event="league_exploiter_frozen", learner=name, milestone=m["path"], wr=w))
        return out

    def _publish_targets(self, pool):
        # main exploiters target the newest healthy Utsuho / Youmu Main snapshots
        tg = []
        for owner in SPECIALIST:
            ms = [e for e in pool["entries"] if e["kind"] == "main" and e.get("owner") == owner]
            if ms:
                tg.append(ms[-1]["path"])
        self.store.write_json("targets.json", dict(main_exploiter_targets=tg, t=time.time()))
        self.store.write_json("pool.json", pool)

    def _freeze(self, pool, name, spec, m):
        rel = f"frozen/{name}_{Path(m['path']).stem}.pt"
        self.store.put_file(self.store.path(m["path"]), rel)
        self.add_entry(pool, name=f"{name}/{Path(m['path']).stem}", path=rel, kind="frozen_exploiter", owner=name,
                       fixed_char=None, chars=list(spec["chars"]))
        self.s["frozen"].append(rel)

    def run(self, poll=120):
        self.reconcile()
        if self.cfg.get("diag_blocks") and "anchor_l3" not in self.s:
            self.s["anchor_l3"] = l3_metrics(self.runner.diag(self.store.path(self.cfg["anchor_rel"]))) or {}
            self.save()
        while True:
            self.step()
            time.sleep(poll)


# --------------------------------------------------------------------------------------------------------- cli
def csv_ints(s):
    return [int(x) for x in s.split(",") if x != ""]


def init_config(a):
    """config.json of a new league (stored once in the store; every learner / the coordinator reads it)."""
    extra = list(a.train_args)
    if extra and extra[0] == "--":
        extra = extra[1:]
    for bad in ("--com-fraction", "--script-com", "--prioritize-com", "--schedule", "--out-dir", "--init-from",
                "--batch-chunks", "--train-threads", "--workers", "--worker-base", "--target", "--opponent-pool"):
        if bad in extra:
            raise SystemExit(f"{bad} is the league's to set")
    placement = PLACEMENTS[a.vms] if a.placement is None else json.loads(Path(a.placement).read_text())
    learners = default_learners()
    names = {l["name"] for l in learners}
    placed = [n for ls in placement.values() for n in ls]
    if sorted(placed) != sorted(names):
        raise SystemExit(f"placement must place every learner once: {sorted(names)}")
    return dict(
        anchor_rel="anchor/" + Path(a.anchor).name, learners=learners, placement=placement,
        coordinator_host="vm1", workers_per_vm=a.workers_per_vm, train_threads=a.train_threads,
        eval_workers=a.eval_workers, eval_worker_base=a.eval_worker_base, rollout_steps=a.rollout_steps,
        block_updates=a.block_updates, batch_chunks=a.batch_chunks, actor_nice=a.actor_nice, lr=a.lr,
        kl_coef=a.kl_coef, kl_final=a.kl_final, entropy=a.entropy, reward_profile=a.reward_profile,
        bc_anchor_frac=a.bc_anchor_frac, lx_anchor_frac=a.lx_anchor_frac, pfsp_hard_frac=a.pfsp_hard_frac,
        mirror_keep=a.mirror_keep, pool_per_lineage=a.pool_per_lineage, freeze_wr=a.freeze_wr,
        lx_freeze_wr=a.lx_freeze_wr, lx_rivals=a.lx_rivals, exploiter_games=a.exploiter_games, l1_games=a.l1_games,
        l1_past=a.l1_past, l1_frozen=a.l1_frozen, legacy_pool=[str(Path(p).resolve()) for p in a.legacy_pool],
        script_chars=a.script_chars, com_chars=a.com_chars, l2_script_games=a.l2_script_games,
        l2_legacy_games=a.l2_legacy_games, l2_com_games=a.l2_com_games, diag_blocks=a.diag_blocks,
        diag_clips=a.diag_clips, diag_threads=a.diag_threads, l3_dir_nll_max=a.l3_dir_nll_max,
        l3_k2_dir_nll_max=a.l3_k2_dir_nll_max, gamma=a.gamma,
        l3_typhoon_max=a.l3_typhoon_max, l2_regress_max=a.l2_regress_max, max_retries=a.max_retries,
        data_root=a.data_root, below_normal=bool(a.below_normal), seed=a.seed, train_args=extra)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init", help="write config.json + the anchor into the store (once)")
    i.add_argument("--store", type=Path, required=True)
    i.add_argument("--remote")
    i.add_argument("--anchor", required=True)
    i.add_argument("--vms", type=int, choices=sorted(PLACEMENTS), default=6)
    i.add_argument("--placement", help="JSON file {vm: [learner, ...]} instead of the --vms default")
    i.add_argument("--workers-per-vm", type=int, default=40)
    i.add_argument("--train-threads", type=int, default=8)
    i.add_argument("--eval-workers", type=int, default=8)
    i.add_argument("--eval-worker-base", type=int, default=100)
    i.add_argument("--rollout-steps", type=int, default=1024)
    i.add_argument("--block-updates", type=int, default=50)
    i.add_argument("--batch-chunks", type=int, default=16)
    i.add_argument("--actor-nice", type=int, default=10)
    i.add_argument("--lr", type=float, default=2e-5)
    i.add_argument("--kl-coef", type=float, default=.08)
    i.add_argument("--kl-final", type=float, default=.03)
    i.add_argument("--entropy", type=float, default=.0005)
    i.add_argument("--reward-profile", default="minimal_v1")
    i.add_argument("--bc-anchor-frac", type=float, default=.15)
    i.add_argument("--lx-anchor-frac", type=float, default=.05)
    i.add_argument("--pfsp-hard-frac", type=float, default=.7)
    i.add_argument("--mirror-keep", type=float, default=.25)
    i.add_argument("--pool-per-lineage", type=int, default=8)
    i.add_argument("--freeze-wr", type=float, default=.55)
    i.add_argument("--lx-freeze-wr", type=float, default=.5)
    i.add_argument("--lx-rivals", type=int, default=8)
    i.add_argument("--exploiter-games", type=int, default=40)
    i.add_argument("--l1-games", type=int, default=96)
    i.add_argument("--l1-past", type=int, default=3)
    i.add_argument("--l1-frozen", type=int, default=8)
    i.add_argument("--legacy-pool", nargs="*", default=[])
    i.add_argument("--script-chars", type=csv_ints, default=[5, 15, 18])
    i.add_argument("--com-chars", type=csv_ints, default=[15, 6, 1, 4, 18, 2, 5, 0])
    i.add_argument("--l2-script-games", type=int, default=24)
    i.add_argument("--l2-legacy-games", type=int, default=20)
    i.add_argument("--l2-com-games", type=int, default=12)
    i.add_argument("--diag-blocks")
    i.add_argument("--diag-clips", type=int, default=128)
    i.add_argument("--diag-threads", type=int, default=4)
    i.add_argument("--l3-dir-nll-max", type=float, default=1.05, help="absolute cap of the L3 validation direction NLL")
    i.add_argument("--l3-k2-dir-nll-max", type=float, default=1.10, help="absolute cap of the L3 K2 direction NLL")
    i.add_argument("--gamma", type=float, default=0.997, help="discount of every learner (Mains and exploiters)")
    i.add_argument("--l3-typhoon-max", type=float, default=-.10)
    i.add_argument("--l2-regress-max", type=float, default=.05)
    i.add_argument("--max-retries", type=int, default=3)
    i.add_argument("--data-root", default=os.environ.get("SOKU_AI_ROOT", "D:/thsoku/soku-ai"))
    i.add_argument("--below-normal", action=argparse.BooleanOptionalAction)
    i.add_argument("--seed", type=int, default=7)
    i.add_argument("train_args", nargs=argparse.REMAINDER, help="after --: extra train_ppo flags for every learner")
    for name in ("learner", "coordinator"):
        q = sub.add_parser(name)
        q.add_argument("--store", type=Path, required=True)
        q.add_argument("--remote")
        q.add_argument("--work", type=Path, required=True)
        if name == "learner":
            q.add_argument("--name", required=True)
        q.add_argument("--poll", type=float, default=60 if name == "learner" else 120)
    sy = sub.add_parser("sync", help="host-side store <-> bucket mirror of one VM (gcloud storage)")
    sy.add_argument("--store", type=Path, required=True)
    sy.add_argument("--remote", default=DEFAULT_REMOTE)
    sy.add_argument("--host", required=True)
    sy.add_argument("--interval", type=float, default=30)
    sy.add_argument("--once", action="store_true")
    pl = sub.add_parser("plan", help="print the VM placement and the launch commands")
    pl.add_argument("--store", type=Path, required=True)
    pl.add_argument("--remote")
    return p


COORD_FILES = ("pool.json", "targets.json", "coordinator.json", "config.json")
COORD_DIRS = ("control", "eval", "best", "frozen", "anchor")


def owned(cfg, host):
    """(files, dirs) of the store this VM writes: its learners' published json + snapshot dirs (+ the coordinator's)."""
    ls = cfg["placement"].get(host, [])
    files = [f"published/{n}.json" for n in ls]
    dirs = [f"snapshots/{n}" for n in ls]
    if host == cfg["coordinator_host"]:
        files += list(COORD_FILES)
        dirs += list(COORD_DIRS)
    return files, dirs


def sync_once(store, remote, cfg, host, tool=("gcloud", "storage")):
    """Push what this VM writes, pull what it needs (rsync never deletes; one writer per file). VM-local hotfix 2."""
    run = lambda args: subprocess.call(list(tool) + args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    files, dirs = owned(cfg, host)
    root = Path(store)
    coord = host == cfg["coordinator_host"]
    for d in dirs:
        if (root / d).is_dir():
            run(["rsync", "-r", str(root / d), f"{remote}/{d}"])
    for f in files:
        if (root / f).is_file():
            run(["cp", str(root / f), f"{remote}/{f}"])
    for f in COORD_FILES:
        if f not in files:
            tmp = root / (f + ".pull")              # atomic replace, never a missing file
            if run(["cp", f"{remote}/{f}", str(tmp)]) == 0 and tmp.is_file() and tmp.stat().st_size > 0:
                os.replace(tmp, root / f)
    mine = {Path(f).name for f in files}
    for d in ("snapshots", "frozen", "published", "control", "eval", "best", "anchor"):
        if d in dirs or (not coord and d in ("snapshots", "eval")):
            continue
        (root / d).mkdir(parents=True, exist_ok=True)
        ex = [f"--exclude=^({'|'.join(n.replace('.', '[.]') for n in mine)})$"] if (d == "published" and mine) else []
        ex += [f"--exclude=^{x.split('/', 1)[1]}/" for x in dirs if x.startswith(d + "/")]
        run(["rsync", "-r", *ex, f"{remote}/{d}", str(root / d)])
    if coord:
        return
    own = tuple(x + "/" for x in dirs if x.startswith("snapshots/"))
    need = set()
    for f, key in (("pool.json", None), ("targets.json", "main_exploiter_targets")):
        try:
            d = json.loads((root / f).read_text(encoding="utf8"))
        except (OSError, ValueError):
            continue
        paths = [e.get("path", "") for e in d.get("entries", [])] if key is None else list(d.get(key, []))
        need.update(x for x in paths if x.startswith("snapshots/") and not x.startswith(own))
    for rel in sorted(need):
        dst = root / rel
        if not dst.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".pull")
            if run(["cp", f"{remote}/{rel}", str(tmp)]) == 0 and tmp.is_file():
                os.replace(tmp, dst)
    seen_f = root / ".sync_need.json"
    try:
        seen = json.loads(seen_f.read_text(encoding="utf8"))
    except (OSError, ValueError):
        seen = {}
    now = time.time()
    seen.update({rel: now for rel in need})
    for pt in (root / "snapshots").glob("*/*.pt"):
        rel = pt.relative_to(root).as_posix()
        if rel.startswith(own) or rel in need:
            continue
        if now - seen.setdefault(rel, now) > 3 * 3600:
            pt.unlink(missing_ok=True)
            seen.pop(rel, None)
    seen_f.write_text(json.dumps(seen), encoding="utf8")


def plan_text(cfg, store_dir, remote):
    """Per VM: the host-side bucket mirror (with a remote) and the learner / coordinator processes (local store)."""
    lines = []
    for host, ls in cfg["placement"].items():
        lines.append(f"# {host}: {', '.join(ls)}" + ("  (+ coordinator)" if host == cfg["coordinator_host"] else ""))
        if remote:
            lines.append(f"python scripts/run_v13_league.py sync --store {store_dir} --remote {remote} --host {host}")
        for n in ls:
            lines.append(f"python scripts/run_v13_league.py learner --store {store_dir} --work /data/work --name {n}")
        if host == cfg["coordinator_host"]:
            lines.append(f"python scripts/run_v13_league.py coordinator --store {store_dir} --work /data/work")
    return "\n".join(lines)


def main(argv=None):
    a = parser().parse_args(argv)
    st = Store(a.store, a.remote)
    if a.cmd == "init":
        cfg = init_config(a)
        st.put_file(a.anchor, cfg["anchor_rel"])
        st.write_json("config.json", cfg)
        print(plan_text(cfg, a.store, a.remote))
        return 0
    if a.cmd == "plan":
        st.pull("config.json")
        print(plan_text(st.read_json("config.json"), a.store, a.remote))
        return 0
    if a.cmd == "learner":
        st.pull("config.json")
        cfg = st.read_json("config.json")
        st.pull(cfg["anchor_rel"])
        s = Learner(st, a.name, a.work).run(a.poll)
        return 0 if "ALARM" not in str(s.get("status")) else 3
    if a.cmd == "coordinator":
        Coordinator(st, a.work).run(a.poll)
    if a.cmd == "sync":
        cfg = None
        while True:
            if cfg is None:
                subprocess.call(["gcloud", "storage", "cp", f"{a.remote}/config.json", str(a.store / "config.json")],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                cfg = st.read_json("config.json")
            if cfg is not None:
                sync_once(a.store, a.remote, cfg, a.host)
            if a.once:
                return 0
            time.sleep(a.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
