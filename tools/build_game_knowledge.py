"""Build the static "game knowledge" table of the v12 model (python/soku_ai/game_knowledge_v2.npz) from the game's
own character pattern files (data/character/<name>/<name>.pat in the .dat archives; read only, the game is not
started). Runtime side and the meaning of every column: python/soku_ai/game_knowledge.py.

  python tools/build_game_knowledge.py --game-dir D:/thsoku/soku-ai/runtime_headless_worker25

Per character c (0..19):
  c{c}_pkey  int64 [P]      action << 32 | sequence << 16 | pose, sorted
  c{c}_pose  int32 [P, 13]  per pose: offset in its sequence, duration, sequence length (frames), loops,
                            attack box now, next attack start (sequence frame, cyclic for looping sequences,
                            -1 none; since game_knowledge_v2, for the startup sequences of a fighter action whose
                            first attack box is in a later sequence it is past this sequence's end, counted
                            through the sequences in between), end of the current attack run (sequence frame; NO_END: a loop that is
                            active on every frame), image (as the extension packet reports it: pat image + 85),
                            fflags, aflags (int32 bit patterns), sequence has an attack box, number of
                            sequences of the action, the action's first non-looping sequence (-1: all loop)
  c{c}_akey  int64 [A]      action ids, sorted
  c{c}_adesc float32 [A, NA] per-action descriptor (game_knowledge.ACTION_DESC_NAMES), bounded
and the per-(character, action, image) object frame tables obj_gkey / obj_ginfo / obj_code
(game_knowledge.GameKnowledge.object_frame_tables).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "python"))
import soku_pat  # noqa: E402
from build_script_ai_frames import find_patterns  # noqa: E402
from soku_ai import game_knowledge as GK  # noqa: E402


def _c(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _i32(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v & 0x80000000 else v


FIGHTER_ACTION_END = 800   # actions below are the fighter's own; 800+ are objects (their sequences are variants)


def _first_attack(seq):
    """Sequence frame of the first attack box of `seq` (None: none)."""
    o = 0
    for f in seq["frames"]:
        if f["attack"] and f["duration"] > 0:
            return o
        o += f["duration"]
    return None


def chain_next_attack(seqs, s):
    """Next attack start after the end of non-looping sequence `s`, counted from the start of `s` in its sequence
    frames, following the order the game plays an action's sequences (s + 1, s + 2, ...; a looping sequence plays
    once); None when no later sequence has an attack box or a looping sequence without one comes first (it repeats
    until something in the game's code ends it, so the wait is unknown)."""
    base = sum(f["duration"] for f in seqs[s]["frames"])
    for k in range(s + 1, len(seqs)):
        fa = _first_attack(seqs[k])
        if fa is not None:
            return base + fa
        if seqs[k]["loop"]:
            return None
        base += sum(f["duration"] for f in seqs[k]["frames"])
    return None


def sequence_rows(seq, n_seq, rep, chain_next=None):
    """Per pose of one sequence: the c{c}_pose columns. `chain_next`: the next attack start in a later sequence
    (chain_next_attack; fighter actions only), used for poses with no attack box later in this sequence."""
    frames = seq["frames"]
    offs, o = [], 0
    for f in frames:
        offs.append(o)
        o += f["duration"]
    total = o
    loop = int(bool(seq["loop"]))
    atk = [len(f["attack"]) > 0 and f["duration"] > 0 for f in frames]
    any_atk = any(atk)
    n = len(frames)
    rows = []
    for i, f in enumerate(frames):
        nxt = -1
        if not atk[i]:
            for j in range(i + 1, n):
                if atk[j]:
                    nxt = offs[j]
                    break
            if nxt < 0 and loop and any_atk:
                j = atk.index(True)
                nxt = offs[j] + total
            if nxt < 0 and not loop and chain_next is not None:
                nxt = chain_next          # past the end of this sequence (the attack is in a later one)
        run_end = -1
        if atk[i]:
            if loop and all(atk):
                run_end = GK.NO_END
            else:
                j, end, wrapped = i, None, False
                while True:
                    if not atk[j]:
                        end = offs[j] + (total if wrapped else 0)
                        break
                    j += 1
                    if j == n:
                        if not loop:
                            end = total
                            break
                        j, wrapped = 0, True
                run_end = end
        rows.append((offs[i], f["duration"], total, loop, int(atk[i]), nxt, run_end, f["image"] + GK.IMAGE_OFFSET,
                     _i32(f["fflags"]), _i32(f["aflags"]), int(any_atk), n_seq, rep))
    return rows


def action_descriptor(seqs):
    """The per-action descriptor (GK.ACTION_DESC_NAMES). Actions with an attack box in any sequence: over the whole
    sequence chain in the order the game plays it (0, 1, 2, ...; a looping sequence counted once), so startup is
    measured from the action's start and an attack box in a later sequence (startup in sequence 0, the hit in 1+)
    is seen. Actions without any attack box: the first non-looping sequence (the first one when all loop), as in
    game_knowledge_v1."""
    rep = next((s for s in seqs if not s["loop"]), seqs[0])
    if any(f["attack"] and f["duration"] > 0 for s in seqs for f in s["frames"]):
        frames = [f for s in seqs for f in s["frames"]]
    else:
        frames = [f for f in rep["frames"]]
    total = sum(f["duration"] for f in frames)
    offs, o = [], 0
    for f in frames:
        offs.append(o)
        o += f["duration"]
    atk = [i for i, f in enumerate(frames) if f["attack"] and f["duration"] > 0]
    d = dict.fromkeys(GK.ACTION_DESC_NAMES, 0.0)
    d["known"] = 1.0
    d["total"] = _c(total / 60.0, 0.0, 3.0)
    d["loops"] = float(bool(rep["loop"]))
    d["n_sequences"] = _c(len(seqs) / 8.0, 0.0, 1.0)
    if atk:
        first, last = atk[0], atk[-1]
        f0 = frames[first]
        d["has_attack"] = 1.0
        d["startup"] = _c(offs[first] / 60.0, 0.0, 2.0)
        d["active"] = _c(sum(frames[i]["duration"] for i in atk) / 30.0, 0.0, 2.0)
        d["recovery"] = _c((total - offs[last] - frames[last]["duration"]) / 60.0, 0.0, 2.0)
        d["damage"] = _c(max(frames[i]["damage"] for i in atk) / 1000.0, 0.0, 2.0)
        d["hit_stop_opp"] = _c(f0["hit_estun"] / 30.0, 0.0, 1.0)
        d["block_stop_opp"] = _c(f0["block_estun"] / 30.0, 0.0, 1.0)
        d["attack_level"] = _c(f0["attack_level"] / 4.0, 0.0, 1.0)
        d["untech"] = _c(f0["untech"] / 60.0, 0.0, 2.0)
        d["proration"] = _c(f0["proration"] / 1000.0, 0.0, 1.5)
        d["limit"] = _c(f0["limit"] / 100.0, 0.0, 1.5)
        d["spirit_damage"] = _c(max(frames[i]["spirit_damage"] for i in atk) / 1000.0, 0.0, 1.5)
        boxes = [b for i in atk for b in frames[i]["attack"]]
        d["reach_fwd"] = _c(max(b[2] for b in boxes) / 128.0, -1.0, 3.0)
        d["reach_up"] = _c(max(-b[1] for b in boxes) / 128.0, -1.0, 3.0)
        d["reach_down"] = _c(max(b[3] for b in boxes) / 128.0, -1.0, 3.0)
        af = 0
        for i in atk:
            af |= frames[i]["aflags"] & 0xFFFFFFFF
        for name, bit in GK.ACTION_AFLAG_BITS:
            d[name] = float(af >> bit & 1)
    hurt = [b for f in frames for b in f["hurt"]]
    if hurt:
        d["hurt_fwd"] = _c(max(b[2] for b in hurt) / 128.0, -1.0, 3.0)
        d["hurt_up"] = _c(max(-b[1] for b in hurt) / 128.0, -1.0, 3.0)
    if total > 0:
        for name, bits in GK.ACTION_FFLAG_SHARES:
            n = sum(f["duration"] for f in frames if any((f["fflags"] & 0xFFFFFFFF) >> b & 1 for b in bits))
            d[name] = n / total
    return [d[k] for k in GK.ACTION_DESC_NAMES]


def character_arrays(actions):
    pkey, prow, akey, adesc = [], [], [], []
    for action, seqs in sorted(actions.items()):
        if not 0 <= action < 65536 or not seqs:
            continue
        rep = next((s for s, q in enumerate(seqs) if not q["loop"]), -1)
        # Startup of a fighter attack whose first attack box is in a later sequence: the lookahead crosses into
        # the following sequences. Only before the action's first attack box: sequences after it are often
        # alternatives (landing, variants), not a guaranteed continuation.
        first_atk_seq = next((s for s, q in enumerate(seqs) if _first_attack(q) is not None), len(seqs))
        for s, seq in enumerate(seqs):
            cn = chain_next_attack(seqs, s) if (action < FIGHTER_ACTION_END and not seq["loop"]
                                                and s < first_atk_seq) else None
            for p, row in enumerate(sequence_rows(seq, len(seqs), rep, cn)):
                pkey.append(action << 32 | s << 16 | p)
                prow.append(row)
        akey.append(action)
        adesc.append(action_descriptor(seqs))
    order = np.argsort(np.array(pkey, dtype=np.int64), kind="stable")
    return (np.array(pkey, dtype=np.int64)[order], np.array(prow, dtype=np.int64)[order].astype(np.int32),
            np.array(akey, dtype=np.int64), np.array(adesc, dtype=np.float32).reshape(-1, GK.NA))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE.parent / "python" / "soku_ai" / GK.KNOWLEDGE_FILE)
    a = ap.parse_args()
    patterns = find_patterns(a.game_dir)
    missing = [c for c in range(20) if c not in patterns]
    if missing:
        raise SystemExit(f"no pattern file for characters {missing}")
    arrays = dict(version=np.array(GK.KNOWLEDGE_VERSION))
    for c in range(20):
        pkey, prow, akey, adesc = character_arrays(soku_pat.parse(patterns[c]))
        arrays.update({f"c{c}_pkey": pkey, f"c{c}_pose": prow, f"c{c}_akey": akey, f"c{c}_adesc": adesc})
        print(f"character {c:2d}: actions {len(akey):4d} poses {len(pkey):6d}")
    np.savez_compressed(a.out, **arrays)
    # per-group object frame tables (GameKnowledge.object_frame_tables), computed from the table just written
    gkey, ginfo, code = GK.GameKnowledge(a.out).object_frame_tables()
    arrays.update(obj_gkey=gkey, obj_ginfo=ginfo, obj_code=code)
    print(f"object frame tables: {len(gkey)} groups, {int((ginfo[:, 2] == 0).sum())} without a table, "
          f"{len(code)} entries")
    np.savez_compressed(a.out, **arrays)
    print(f"wrote {a.out} ({a.out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
