"""MX only: choose a specialist uniformly, then gate history on that specialist's current BO3 record.

The caller passes immutable content-addressed checkpoints (as used by rollout).
No sampler or coordinator state, training step or filesystem access in this module.
"""
import json
from pathlib import Path
import re

WINDOW = 64
GATE = .20


def specialist(src):
    p = Path(src)
    if p.parent.name not in ("main_utsuho", "main_youmu") or not re.fullmatch(r"g\d+r\d+_b\d+\.pt", p.name):
        raise ValueError(f"not a specialist milestone: {p}")
    return p.parent.name


def make_lines(current, history, anchor):
    """current/history: (original snapshot path, frozen path) pairs. Reject ambiguous aliases."""
    lines = {}
    owners, phases = {}, {}
    for source, path in current:
        line = specialist(source)
        if not path or path == anchor or path in owners or line in lines:
            raise ValueError("expected one distinct non-anchor target per specialist")
        owners[path] = line
        phases[line] = tuple(map(int, re.findall(r"\d+", Path(source).name)))
        lines[line] = dict(latest=path, history=[])
    if not lines:
        raise ValueError("MX needs a current target")
    for source, path in history:
        line = specialist(source)
        if line not in lines or path == anchor or path in owners:
            continue
        phase = tuple(map(int, re.findall(r"\d+", Path(source).name)))
        if not phase[0] or phase[0] != phases[line][0] or phase >= phases[line]:
            continue
        owners[path] = line
        lines[line]["history"].append(path)
    return lines


def _key(path):
    # All checkpoints here are immutable frozen/<sha256>.pt; match after a run directory is relocated.
    return Path(path).name


def probabilities(lines, book):
    """Exact line quota regardless of how many snapshots that specialist has.

    The gate uses only the latest opponent's completed BO3s. No observations
    starts in curriculum mode. Beta(1,1) smoothing is ONLY for historical PFSP.
    """
    weights, report = {}, {}
    for line, group in lines.items():
        current, history = group["latest"], group["history"]
        results = book.get(_key(current), ())
        wins, n = sum(results), len(results)
        half = bool(history) and (not n or wins / n <= GATE)
        quota = 1. / len(lines)
        weights[current] = quota * (.5 if half else 1.)
        if half:
            def variance(p):
                h = book.get(_key(p), ())
                estimate = (sum(h) + 1.) / (len(h) + 2.)
                return estimate * (1. - estimate)
            w = [variance(p) for p in history]
            denom = sum(w)
            weights.update({p: quota * .5 * val / denom for p, val in zip(history, w)})
        report[line] = dict(latest=_key(current), wins=wins, games=n, history_frac=.5 if half else 0.)
    # A frozen copy for each submission avoids a race with async rollout k+1.
    return (tuple(weights), tuple(weights.values())), report


def record(lines, book, episodes):
    """Add only completed BO3 results. Per-update bins are always latest vs history, never pooled."""
    kinds = {path: (line, kind) for line, group in lines.items()
             for kind, paths in (("latest", [group["latest"]]), ("history", group["history"]))
             for path in paths}
    totals = {line: dict(latest=[0, 0], history=[0, 0]) for line in lines}
    for ep in episodes:
        path = ep.get("opponent")
        if not ep.get("complete") or ep.get("win") is None or path not in kinds:
            continue
        line, kind = kinds[path]
        win = int(ep["win"])
        pair = totals[line][kind]
        pair[0] += win
        pair[1] += 1
        buf = book.setdefault(_key(path), [])
        buf.append(win)
        del buf[:-WINDOW]
    return totals


def init_book(state, lines, metrics):
    """One-time opt-in on a legacy run: seed from its own completed BO3s only.

    An interrupted write or a row ahead of the restored checkpoint cannot be
    used. Keep the last occurrence of an update rather than counting a retry.
    """
    if "mx_payoff_v1" in state:
        return state["mx_payoff_v1"]
    book = state["mx_payoff_v1"] = {}
    if not state.get("updates", 0) or not metrics.is_file():
        return book
    with metrics.open("rb") as f:
        off = max(0, f.seek(0, 2) - (8 << 20))
        f.seek(off)
        if off:
            f.readline()
        rows = {}
        for line in f:
            if not line.endswith(b"\n"):
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "episodes" in r and 0 < r.get("update", 0) <= state["updates"]:
                rows[r["update"]] = r["episodes"]
    for u in sorted(rows):
        record(lines, book, rows[u])
    return book
