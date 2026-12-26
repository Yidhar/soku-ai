"""Fill in the roster with the v10 recipe: BC specialist -> BC hard gate -> league PPO, character by character.

Two lanes share the machine:

* BC lane (idle priority): `soku_ai.train_bc` specialist fine-tuned from the universal v10 BC model, then
  `scripts/audit_bc.py --gate`, which writes the `.bc_gate.json` that `train_ppo` insists on.
* PPO lane (below-normal priority): league PPO started from the specialist, one character at a time, in the
  order given. A character's opponent pool is the fixed base pool, the `best.pt` of every v10 PPO run that has
  finished before it starts (so later characters train against earlier ones), and the human-imitation models:
  every BC specialist that has passed its gate plus the universal BC model. Those play the way the people in
  the replay corpus play, which the PPO models and the COM do not (e.g. they keep the learner in the corner).

Both lanes run below normal priority, so a game the user is playing always gets the CPU first.

A second machine can take characters off the PPO lane: list them in `<state-dir>/claimed.json`
(`{"9": "elsewhere"}`). The queue still trains their BC specialists but leaves the PPO run alone, and counts the
character as finished (so it joins later opponent pools) once a complete run directory has been copied back.

Second-stage runs can be slotted into the PPO lane through `<state-dir>/extra.json`: a list of jobs
`{"name", "char", "after_char", "init", "reward", "updates", "min_score", "extra_pool"}`. A job continues an
existing model (`init`) in a new run directory `data/<name>` once character `after_char` is done, against
everything available at that moment, and its validated snapshots go live through `auto_deploy.py` when they
pass the gate and beat `min_score` (the validation score of the model that is live now; same validation task).

Everything is resumable: run the same command again after a crash or reboot and finished steps are skipped
(`<state-dir>/bc_<id>.done`, `latest.pt` update count). Create `<state-dir>/STOP` to stop after the steps that
are currently running; delete it and rerun to continue.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from soku_ai.router import CHARACTER_NAMES  # noqa: E402

# Characters still missing a v10 PPO model, most useful opponents first: seen in live human matches, then the
# rest of the old roster, then everybody else.
DEFAULT_ORDER = (0, 6, 1, 2, 4, 8, 13, 9, 15, 3, 7, 10, 11, 12, 14, 16, 17, 19)
BASE_POOL = (
    "data/p7_r4_prodeck_18_utsuho/best.pt", "data/p7_r3_8_yukari/best.pt", "data/p7_r3_4_patchouli/best.pt",
    "data/p7_r4_prodeck_1_marisa/best.pt", "data/p7_r3_2_sakuya/best.pt", "data/p7_r3_13_iku/best.pt",
)
# v10 PPO models that exist before the queue starts (the live Utsuho and Youmu).
SEED_POOL = ("data/p10b_v10_18_utsuho_r10/best.pt", "data/p10_v10_5_youmu/best.pt")
# Imitates every character's human players; as an opponent it plays a random character from --opponents.
UNIVERSAL_BC = "data/v10_bc_all.pt"
EVAL_POOL = (
    "data/p7_r5_polish_0_reimu/best.pt", "data/p7_r4_prodeck_6_remilia/best.pt",
    "data/roster_models_backup_v8ppo_1208/char_1.pt", "data/roster_models_backup_v8ppo_1208/char_9.pt",
    "data/p9_v8_5_youmu_s2/best.pt", "data/p9_v8_18_utsuho_s2/best.pt",
)
IDLE, BELOW_NORMAL = 0x40, 0x4000  # Windows priority classes; children of such a process inherit the class


def bc_path(c):
    return ROOT / "data" / f"v10_bc_{c}_{CHARACTER_NAMES[c]}.pt"


def run_dir(c):
    return ROOT / "data" / f"p10_v10_{c}_{CHARACTER_NAMES[c]}"


def bc_cmd(c):
    return [sys.executable, "-u", "-m", "soku_ai.train_bc", "data/shards_v3", "--feature-version", "10",
            "--character", str(c), "--init-from", "data/v10_bc_all.pt", "--d", "128", "--delay", "4",
            "--delay-min", "1", "--chunk", "64", "--batch-size", "32", "--threads", "4", "--ddp-procs", "4",
            "--bf16", "--epochs", "12", "--lr", "0.0002", "--no-mirror", "--h-dropout", "0.15",
            "--h-zero-prob", "0.05", "--out", str(bc_path(c).relative_to(ROOT)).replace("\\", "/")]


def gate_cmd(c):
    return [sys.executable, "scripts/audit_bc.py", "--checkpoint",
            str(bc_path(c).relative_to(ROOT)).replace("\\", "/"), "--char", str(c), "--gate", "--threads", "6"]


ALL_CHARS = tuple(sorted(CHARACTER_NAMES))


def ppo_cmd(c, init, pool, updates, opponents=ALL_CHARS):
    rel = lambda p: str(Path(p).relative_to(ROOT)).replace("\\", "/") if Path(p).is_absolute() else str(p)
    return [sys.executable, "-u", "-m", "soku_ai.train_ppo", "--out-dir", rel(run_dir(c)), "--init-from", rel(init),
            "--kl-anchor", rel(bc_path(c)), "--p1-char", str(c), "--schedule", "league", "--com-fraction", "0.25",
            "--opponent-pool", *pool, "--eval-pool", *EVAL_POOL, "--eval-com-opponents", "15,6,1,4,18,2",
            # The COM and the universal human-imitation model play every character, not just the default eight:
            # live losses to an Alice player came after training that never once faced Alice. (A run
            # that started with the old eight switches to all twenty when it is resumed.)
            "--opponents", ",".join(str(i) for i in opponents),
            "--eval-matches", "12", "--eval-com-matches", "6", "--workers", "12", "--standby-workers",
            "--rollout-steps", "1024", "--chunk", "32", "--batch-chunks", "8", "--epochs", "2",
            "--train-threads", "12", "--lr", "3e-5", "--entropy-coef", "0.002", "--kl-coef", "0.05",
            "--kl-final", "0.025", "--anneal-steps", "4000000", "--snapshot-every", "20", "--eval-every", "40",
            "--seed", "17", "--reward-profile", "clean_v9", "--aggression-range", "0.9,1.2", "--prioritize-com",
            "--updates", str(updates), "--async-sampling", "--random-decks"]


def stage2_cmd(job, init, pool, updates, fresh):
    """Second stage for a model that already went through PPO: the recipe of the Utsuho r10 run (constant small
    KL to the BC anchor, 10% COM, short critic warm-up) with today's opponents, decks and character coverage."""
    cmd = ppo_cmd(int(job["char"]), init, pool, updates)

    def setarg(flag, value):
        cmd[cmd.index(flag) + 1] = str(value)

    setarg("--out-dir", f"data/{job['name']}")
    setarg("--com-fraction", "0.10")
    setarg("--kl-coef", "0.025")
    setarg("--kl-final", "0.025")
    setarg("--seed", job.get("seed", 23))
    setarg("--reward-profile", job["reward"])
    cmd += ["--critic-warmup", "10"]
    if fresh:
        cmd.append("--fresh")
    return cmd


def run_updates(path):
    """Updates stored in a run directory's latest.pt, or None before its first save."""
    latest = Path(path) / "latest.pt"
    if not latest.is_file():
        return None
    import torch
    return int(torch.load(latest, map_location="cpu", weights_only=False)["training"]["updates"])


def ppo_state(c):
    """(updates, opponent characters) stored in the run's latest.pt, or (None, None) before its first save."""
    latest = run_dir(c) / "latest.pt"
    if not latest.is_file():
        return None, None
    import torch
    training = torch.load(latest, map_location="cpu", weights_only=False)["training"]
    opponents = training.get("settings", {}).get("opponents")
    return int(training["updates"]), (tuple(int(i) for i in opponents) if opponents else None)


def ppo_updates(c):
    return ppo_state(c)[0]


def gate_passed(c):
    """True/False from the specialist's gate file, None when it is missing or older than the checkpoint."""
    ck, gate = bc_path(c), bc_path(c).with_suffix(".bc_gate.json")
    if not ck.is_file() or not gate.is_file() or gate.stat().st_mtime < ck.stat().st_mtime:
        return None
    return bool(json.loads(gate.read_text(encoding="utf8")).get("passed"))


class Queue:
    def __init__(self, a):
        self.a = a
        self.state_dir = a.state_dir.resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.children = set()
        self.bc_result = {c: None for c in a.chars}       # "ok" | "gate_failed" | "bc_failed" | "stopped"
        self.bc_event = {c: threading.Event() for c in a.chars}
        self.pools_path = self.state_dir / "pools.json"   # pool each PPO run was started with (kept on resume)
        self.pools = json.loads(self.pools_path.read_text(encoding="utf8")) if self.pools_path.is_file() else {}
        self.summary = {}

    def log(self, msg):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
        with self.lock:
            print(line, flush=True)
            with (self.state_dir / "queue.log").open("a", encoding="utf8") as fh:
                fh.write(line + "\n")

    def stopping(self):
        return (self.state_dir / "STOP").exists()

    def run(self, cmd, stem, priority):
        """Run one step with stdout/stderr appended to data/<stem>.log/.err; returns the exit code."""
        if self.a.dry_run:
            self.log("DRY " + " ".join(cmd))
            return 0
        # faulthandler: a worker that dies in native code leaves a Python traceback in the .err file
        env = {**os.environ, "PYTHONPATH": "python", "PYTHONFAULTHANDLER": "1"}
        with (ROOT / "data" / f"{stem}.log").open("ab") as out, (ROOT / "data" / f"{stem}.err").open("ab") as err:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=out, stderr=err, creationflags=priority)
            with self.lock:
                self.children.add(proc)
            try:
                return proc.wait()
            finally:
                with self.lock:
                    self.children.discard(proc)

    def kill_children(self):
        with self.lock:
            procs = list(self.children)
        for proc in procs:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)

    # ---- BC lane -------------------------------------------------------------------------------------------
    def bc_one(self, c):
        name = f"v10_bc_{c}_{CHARACTER_NAMES[c]}"
        done = self.state_dir / f"bc_{c}.done"
        if not done.exists():
            # A data-parallel worker occasionally dies in native code (exit 0xC0000409, nothing logged):
            # the run is cheap, so start it again instead of dropping the character.
            for attempt in range(1, self.a.retries + 2):
                if self.stopping():
                    return "stopped"
                self.log(f"[bc] {name}: training specialist (attempt {attempt})")
                t0 = time.time()
                rc = self.run(bc_cmd(c), name, IDLE)
                if rc == 0 and (self.a.dry_run or bc_path(c).is_file()):
                    break
                self.log(f"[bc] {name}: attempt {attempt} crashed, exit={rc} (see data/{name}.err)")
            else:
                self.log(f"[bc] {name}: FAILED after {self.a.retries + 1} attempts")
                return "bc_failed"
            if not self.a.dry_run:
                done.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf8")
            self.log(f"[bc] {name}: trained in {(time.time() - t0) / 60:.0f} min")
        if gate_passed(c) is None:
            rc = self.run(gate_cmd(c), name + ".audit", IDLE)
            self.log(f"[bc] {name}: gate audit exit={rc}")
        passed = True if self.a.dry_run else gate_passed(c)
        if not passed:
            self.log(f"[bc] {name}: BC GATE FAILED -> PPO for this character is skipped (see {name}.bc_gate.json)")
            return "gate_failed"
        return "ok"

    def bc_lane(self, todo):
        while True:
            with self.lock:
                c = todo.pop(0) if todo else None
            if c is None:
                return
            result = "stopped"
            try:
                if not self.stopping():
                    result = self.bc_one(c)
            except Exception as exc:  # keep the lane alive: one broken character must not block the rest
                self.log(f"[bc] char {c}: {exc!r}")
                result = "bc_failed"
            self.bc_result[c] = result
            self.bc_event[c].set()

    # ---- PPO lane ------------------------------------------------------------------------------------------
    def claimed(self):
        """Characters whose PPO another machine runs: {char id: who}. Read each time, so it can change mid-queue."""
        path = self.state_dir / "claimed.json"
        try:
            return {int(k): str(v) for k, v in json.loads(path.read_text(encoding="utf8")).items()}
        except (OSError, ValueError):
            return {}

    def run_complete(self, c):
        """True once the character's run directory holds a finished run, whoever produced it."""
        if (run_dir(c) / "early_stop.json").is_file():
            return True
        done = ppo_updates(c)
        return done is not None and done >= self.a.updates

    def finished_pool(self, upto):
        """best.pt of every complete v10 PPO run other than `upto`'s own: the seed models plus any queue
        character that is done, including ones trained on another machine and copied back."""
        pool = [p for p in SEED_POOL if (ROOT / p).is_file()]
        for c in self.a.chars:
            best = run_dir(c) / "best.pt"
            if c != upto and best.is_file() and (self.summary.get(c, {}).get("complete") or self.run_complete(c)):
                pool.append(str(best.relative_to(ROOT)).replace("\\", "/"))
        return pool

    def human_pool(self, c):
        """Human-imitation opponents available right now. The learner's own specialist is left out: train_ppo
        already puts the KL anchor in the pool."""
        pool = [UNIVERSAL_BC] if (ROOT / UNIVERSAL_BC).is_file() else []
        for k in sorted(CHARACTER_NAMES):
            if k != c and gate_passed(k):
                pool.append(str(bc_path(k).relative_to(ROOT)).replace("\\", "/"))
        return pool

    def ppo_one(self, c):
        name = f"p10_v10_{c}_{CHARACTER_NAMES[c]}"
        early = run_dir(c) / "early_stop.json"
        for attempt in range(1, self.a.retries + 2):
            done = None if self.a.dry_run else ppo_updates(c)
            if early.is_file() or (done is not None and done >= self.a.updates):
                return True
            if self.stopping():
                return False
            pool = self.pools.get(str(c))
            if pool is None:
                human = self.human_pool(c)
                pool = self.pools[str(c)] = [*BASE_POOL, *self.finished_pool(c), *human]
                self.log(f"[ppo] {name}: human-imitation opponents in the pool: "
                         + (", ".join(Path(h).stem for h in human) or "none"))
                if not self.a.dry_run:
                    self.pools_path.write_text(json.dumps(self.pools, indent=1), encoding="utf8")
            init = run_dir(c) / "latest.pt" if done is not None else bc_path(c)
            left = self.a.updates - (done or 0)
            self.log(f"[ppo] {name}: attempt {attempt}, {left} updates from {'update ' + str(done) if done else 'BC'}, "
                     f"pool={len(pool)} opponents")
            t0 = time.time()
            rc = self.run(ppo_cmd(c, init, pool, left), name, BELOW_NORMAL)
            self.log(f"[ppo] {name}: exit={rc} after {(time.time() - t0) / 60:.0f} min")
            if self.a.dry_run:
                return True
        done = ppo_updates(c)
        return early.is_file() or (done is not None and done >= self.a.updates)

    def extra_jobs(self, after):
        """Second-stage jobs waiting for character `after` (see the module docstring); read each time."""
        try:
            jobs = json.loads((self.state_dir / "extra.json").read_text(encoding="utf8"))
        except (OSError, ValueError):
            return []
        return [j for j in jobs if int(j.get("after_char", -1)) == after]

    def run_extra(self, job):
        name, c, target = job["name"], int(job["char"]), int(job.get("updates", 300))
        out = ROOT / "data" / name
        if (out / "early_stop.json").is_file() or (run_updates(out) or 0) >= target:
            return
        deploy = [sys.executable, "-u", "scripts/auto_deploy.py", "--run-dir", f"data/{name}", "--char", str(c),
                  "--interval", "30", "--require-gate"]
        if job.get("min_score") is not None:
            deploy += ["--min-score", str(job["min_score"])]
        watcher = None
        if not self.a.dry_run:
            with (ROOT / "data" / f"{name}.deploy.log").open("ab") as fh:
                watcher = subprocess.Popen(deploy, cwd=ROOT, stdout=fh, stderr=fh, env={**os.environ, "PYTHONPATH": "python"})
            with self.lock:
                self.children.add(watcher)
        try:
            for attempt in range(1, self.a.retries + 2):
                done = None if self.a.dry_run else run_updates(out)
                if (out / "early_stop.json").is_file() or (done or 0) >= target or self.stopping():
                    break
                pool = self.pools.get(name)
                if pool is None:
                    extra = [p for p in job.get("extra_pool", []) if (ROOT / p).is_file()]
                    # Second-stage models that are already finished (e.g. the new Utsuho for Youmu's run).
                    for other in self.extra_jobs(int(job["after_char"])):
                        best = ROOT / "data" / other["name"] / "best.pt"
                        done_other = (run_updates(best.parent) or 0) >= int(other.get("updates", 300))
                        if other["name"] != name and best.is_file() and done_other:
                            extra.append(f"data/{other['name']}/best.pt")
                    pool = self.pools[name] = [*BASE_POOL, *extra, *self.finished_pool(None), *self.human_pool(c)]
                    if not self.a.dry_run:
                        self.pools_path.write_text(json.dumps(self.pools, indent=1), encoding="utf8")
                init = out / "latest.pt" if done is not None else ROOT / job["init"]
                self.log(f"[stage2] {name}: attempt {attempt}, {target - (done or 0)} updates from "
                         f"{'update ' + str(done) if done else job['init']}, pool={len(pool)} opponents, "
                         f"goes live above score {job.get('min_score')}")
                t0 = time.time()
                rc = self.run(stage2_cmd(job, init, pool, target - (done or 0), fresh=done is None), name, BELOW_NORMAL)
                self.log(f"[stage2] {name}: exit={rc} after {(time.time() - t0) / 60:.0f} min")
                if self.a.dry_run:
                    break
        finally:
            if watcher is not None:
                time.sleep(45)      # let the watcher see the last validation before it is stopped
                watcher.terminate()
                with self.lock:
                    self.children.discard(watcher)
        if not self.a.dry_run:
            log = ROOT / "data" / f"{name}.deploy.log"
            lines = [ln for ln in log.read_text(encoding="utf8", errors="replace").splitlines() if "[deploy]" in ln]
            self.log(f"[stage2] {name}: " + (f"LIVE - {lines[-1][:160]}" if lines else
                                             "nothing went live (no validation passed the gate above the live score)"))

    def ppo_report(self, c):
        best = None
        for vf in run_dir(c).glob("validation_*.json"):
            val = json.loads(vf.read_text(encoding="utf8"))
            gate = val.get("best_gate") or {}
            if "score" in gate and gate.get("passed") and not val.get("alarms"):
                neu, com = val.get("neural") or {}, val.get("com_script") or val.get("com_lunatic") or {}
                cand = (float(gate["score"]), f"neural {neu.get('bo3_wins')}/{neu.get('total')} "
                                              f"com {com.get('bo3_wins')}/{com.get('total')}")
                best = max(best, cand) if best else cand
        return f"best validation {best[0]:.3f} ({best[1]})" if best else "no validation passed the gate"

    def main(self):
        chars = list(self.a.chars)
        self.log(f"[queue] start: chars={chars} updates={self.a.updates} bc_jobs={self.a.bc_jobs} pid={os.getpid()}")
        todo = list(chars)
        lanes = [threading.Thread(target=self.bc_lane, args=(todo,), daemon=True) for _ in range(self.a.bc_jobs)]
        for t in lanes:
            t.start()
        try:
            for c in chars:
                self.bc_event[c].wait()
                name = CHARACTER_NAMES[c]
                if self.bc_result[c] != "ok":
                    self.summary[c] = dict(complete=False, note=self.bc_result[c])
                    self.log(f"[ppo] {name}: skipped ({self.bc_result[c]})")
                    continue
                owner = self.claimed().get(c)
                if owner and not self.a.dry_run:
                    complete = self.run_complete(c)
                    self.summary[c] = dict(complete=complete, note=f"PPO runs on {owner}")
                    self.log(f"[ppo] {name}: left to {owner} ({'result is back' if complete else 'not back yet'})")
                    continue
                complete = self.ppo_one(c)
                note = "dry run" if self.a.dry_run else (self.ppo_report(c) if complete else "not finished")
                self.summary[c] = dict(complete=complete, note=note)
                self.log(f"[ppo] {name}: {'DONE' if complete else 'INCOMPLETE'} - {note}")
                if complete and not self.stopping():
                    for job in self.extra_jobs(c):
                        self.run_extra(job)
                if self.stopping():
                    self.log("[queue] STOP file present: not starting further PPO runs")
                    break
            for t in lanes:
                t.join()
        except KeyboardInterrupt:
            self.log("[queue] interrupted: stopping child processes")
            self.kill_children()
            raise
        self.log("[queue] finished: " + json.dumps({CHARACTER_NAMES[c]: s for c, s in self.summary.items()}))
        return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chars", type=lambda s: [int(x) for x in s.split(",")], default=list(DEFAULT_ORDER))
    p.add_argument("--updates", type=int, default=400, help="PPO updates per character")
    p.add_argument("--bc-jobs", type=int, default=1, help="BC specialists trained at the same time")
    p.add_argument("--retries", type=int, default=3, help="extra attempts after a crashed BC or PPO run")
    p.add_argument("--state-dir", type=Path, default=ROOT / "data" / "roster_queue")
    p.add_argument("--dry-run", action="store_true", help="print the commands without running anything")
    a = p.parse_args()
    if any(c not in CHARACTER_NAMES for c in a.chars) or len(set(a.chars)) != len(a.chars):
        p.error("--chars must be distinct character ids 0..19")
    return Queue(a).main()


if __name__ == "__main__":
    raise SystemExit(main())
