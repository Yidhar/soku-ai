"""Are recorded extension packets plausible? Checks them against the frames they came with.

Input: directories written by `record_games.py --opponent-script ... --script-ext --save-ext` (shards plus
ext/<shard name>). For every frame the packet is compared with what the v3 frame says about the same instant, and
its own values are followed over time:

  * hitstop counts down by one per frame until 0; the frame counter of a player goes up by one while the motion
    stays the same and starts again when the action changes; the game's time counter advances every frame;
  * the card count equals the hand of the frame, the gauge grows, a skill card leaving the hand changes the skill
    level bytes on that very frame;
  * attack boxes exist only during attacks, are non-empty and near the player; hurt boxes surround the player;
  * the object list agrees with the objects of the frame (same order, positions, box size, graze flag), ids are
    unique, and the list is never cut by the cap.

  python scripts/verify_ext_plausible.py data/recorded/ext_on_youmu data/recorded/ext_on_utsuho

Prints `ok/n` per check (with the first exception found) and plain counters. No game is started.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
from soku_ai.cards import card_cost  # noqa: E402
from soku_ai.protocol import EXT_OBJ_CAP  # noqa: E402
from soku_ai.replay_ingest import load  # noqa: E402
from script_ai_ext_compare import load_ext  # noqa: E402

EMPTY = 65535
# Counters in the order they are printed (indented ones are parts of the line above them).
ORDER = (
    "matches", "frames",
    "fight player-frames", "  hitstop > 0", "  time stop != 0", "  correction != 0", "  combo rate != 1",
    "  combo limit != 0", "  a power != 1", "  attack boxes present", "  an attack box with pointer",
    "  a hurt box with pointer",
    "hitstop steps", "  -1", "  new hit (larger)", "  unchanged", "  other",
    "action changes", "  frame counter starts again (<= 1)",
    "same motion, no hitstop / time stop: frames", "  frame counter +1", "  frame counter unchanged",
    "  frame counter lower",
    "frames in an attack action (300..799)", "  of them with an attack box",
    "card uses", "skill card uses", "  skill level bytes changed on that frame",
    "skill level bytes changed without a card use",
    "gauge steps without a card use", "  gauge grew", "  gauge fell",
    "cards held (frames x slots)", "  stored cost differs from the static table",
    "key counters: player-frames", "  agree with the keys of the frame",
    "players with an image id above 65535",
    "object records", "  active", "  having an attack box", "  having a hurt box",
    "  having an attack box with pointer", "  having an image id above 65535",
    "most objects of one player in a frame", "frames whose v3 object list is full (128)",
)
C = Counter(dict.fromkeys(ORDER, 0))
COSTS = Counter()                                 # (card, stored cost, table cost) where the two differ
FIRST = {}


def note(key, ok, example=None):
    C[key + ":n"] += 1
    C[key + ":ok"] += bool(ok)
    if not ok and example is not None and key not in FIRST:
        FIRST[key] = example


def sign(v):
    return (v > 0) - (v < 0)


def check_player(f, e, i, prev_f, prev_e):
    p, x = f.players[i], e.players[i]
    fight = f.match_state == 2
    note("card count == cards in the frame's hand", x.card_count == sum(c != EMPTY for c in p.cards))
    for k in range(5):
        if p.cards[k] == EMPTY:
            note("no card -> stored cost 65535", x.card_cost[k] == 65535, (f.seq, i, k, x.card_cost))
            continue
        C["cards held (frames x slots)"] += 1
        table = card_cost(p.character, p.cards[k])
        if x.card_cost[k] != table:
            C["  stored cost differs from the static table"] += 1
            COSTS[(p.cards[k], x.card_cost[k], table)] += 1
    if x.key_valid:
        buttons = sum((x.keys[2 + k] > 0) << k for k in range(6))
        C["key counters: player-frames"] += 1
        C["  agree with the keys of the frame"] += (sign(x.keys[0]), sign(x.keys[1]), buttons) == (p.kx, p.ky, p.buttons)
    C["players with an image id above 65535"] += (x.image >> 16) != 0
    if fight:
        C["fight player-frames"] += 1
        C["  hitstop > 0"] += x.hitstop > 0
        C["  time stop != 0"] += x.time_stop != 0
        C["  correction != 0"] += x.correction != 0
        C["  combo rate != 1"] += abs(x.combo_rate - 1) > 1e-6
        C["  combo limit != 0"] += x.combo_limit != 0
        C["  a power != 1"] += (x.attack_power, x.defense_power, x.speed_power) != (1.0, 1.0, 1.0)
        C["  attack boxes present"] += x.n_attack > 0
        C["  an attack box with pointer"] += x.attack_rot != 0
        C["  a hurt box with pointer"] += x.hurt_rot != 0
        attacking = 300 <= p.action < 800
        C["frames in an attack action (300..799)"] += attacking
        C["  of them with an attack box"] += attacking and x.n_attack > 0
        if x.n_attack > 0:
            note("attack boxes only in an action >= 300", p.action >= 300, (f.seq, i, p.action))
            boxes = [x.attack[k] for k in range(min(x.n_attack, 5)) if not x.attack_rot >> k & 1]
            if boxes:
                note("attack boxes non-empty", all(b[0] < b[2] and b[1] < b[3] for b in boxes), (f.seq, i, boxes))
                note("attack box within 400 px of the player", any(abs((b[0] + b[2]) / 2 - p.x) < 400 for b in boxes),
                     (f.seq, i, boxes, p.x))
        boxes = [x.hurt[k] for k in range(min(x.n_hurt, 5)) if not x.hurt_rot >> k & 1]
        if boxes:
            note("a hurt box within 150 px of the player's x", any(b[0] - 150 <= p.x <= b[2] + 150 for b in boxes),
                 (f.seq, i, boxes, p.x))
            note("a hurt box at the player's height (stored y = -y)",
                 any(b[1] <= -p.y + 30 and b[3] >= -p.y - 260 for b in boxes), (f.seq, i, boxes, p.y))
    if prev_f is None or f.seq != prev_f.seq + 1 or not fight:
        return
    q, y = prev_f.players[i], prev_e.players[i]
    if y.hitstop > 0:
        step = ("-1" if x.hitstop == y.hitstop - 1 else "unchanged" if x.hitstop == y.hitstop
                else "new hit (larger)" if x.hitstop > y.hitstop else "other")
        C["hitstop steps"] += 1
        C["  " + step] += 1
        if step == "other":
            FIRST.setdefault("first 'other' hitstop step (frame, player, before, after)", (f.seq, i, y.hitstop, x.hitstop))
    if q.action != p.action:
        C["action changes"] += 1
        C["  frame counter starts again (<= 1)"] += x.frame <= 1
    elif (q.sequence == p.sequence and y.hitstop == 0 and x.hitstop == 0
          and e.players[1 - i].time_stop == 0 and prev_e.players[1 - i].time_stop == 0):
        C["same motion, no hitstop / time stop: frames"] += 1
        C["  frame counter +1"] += x.frame == y.frame + 1
        C["  frame counter unchanged"] += x.frame == y.frame
        C["  frame counter lower"] += x.frame < y.frame
    n_prev, n_cur = sum(c != EMPTY for c in q.cards), sum(c != EMPTY for c in p.cards)
    used = n_prev and n_cur < n_prev and tuple(p.cards[:n_cur]) == tuple(q.cards[n_prev - n_cur:n_prev])
    gauge_prev, gauge = y.card_count * 500 + y.card_gauge, x.card_count * 500 + x.card_gauge
    if used:
        C["card uses"] += 1
        if 100 <= q.cards[0] < 200:
            C["skill card uses"] += 1
            C["  skill level bytes changed on that frame"] += x.skills != y.skills
            FIRST.setdefault("first skill card use (frame, player, card, levels before, after)",
                             (f.seq, i, q.cards[0], y.skills.hex(), x.skills.hex()))
    else:
        C["skill level bytes changed without a card use"] += x.skills != y.skills
        C["gauge steps without a card use"] += 1
        C["  gauge grew"] += gauge > gauge_prev
        C["  gauge fell"] += gauge < gauge_prev


def check_objects(f, e, i):
    objs = e.objects[i]
    C["object records"] += len(objs)
    C["  active"] += sum(o.active for o in objs)
    C["  having an attack box"] += sum(o.n_attack > 0 for o in objs)
    C["  having a hurt box"] += sum(o.n_hurt > 0 for o in objs)
    C["  having an attack box with pointer"] += sum(o.attack_rot != 0 for o in objs)
    C["  having an image id above 65535"] += sum((o.image >> 16) != 0 for o in objs)
    C["most objects of one player in a frame"] = max(C["most objects of one player in a frame"], e.object_totals[i])
    note(f"object list sent in full (cap {EXT_OBJ_CAP} per player)", e.object_totals[i] == len(objs))
    ids = [o.id for o in objs]
    note("object ids unique and not null", len(set(ids)) == len(ids) and all(ids))
    active = [o for o in objs if o.active]
    in_frame = [o for o in f.objects if o.owner == i]
    if len(f.objects) >= 128:
        C["frames whose v3 object list is full (128)"] += i == 0
        return
    same = len(active) == len(in_frame)
    note("active objects == objects of this owner in the frame (number)", same, (f.seq, i, len(active), len(in_frame)))
    if same:
        note("active objects: order, position and speed as in the frame",
             all((a.x, a.y, a.vx, a.vy) == (b.x, b.y, b.vx, b.vy) for a, b in zip(active, in_frame)))
        for a, b in zip(active, in_frame):
            note("frame's graze flag == attack flag 0x400000", bool(a.attack_flags & 0x400000) == bool(b.graze))
            if a.n_attack:
                box = a.attack[0]
                note("frame's object size == size of the first attack box",
                     (abs(box[2] - box[0]), abs(box[3] - box[1])) == (b.w, b.h), (f.seq, box, b.w, b.h))


def check(shard, ext_path):
    frames, _, _ = load(shard)
    exts = load_ext(ext_path)
    if len(frames) != len(exts):
        raise ValueError(f"{shard}: {len(frames)} frames, {len(exts)} extension packets")
    C["matches"] += 1
    C["frames"] += len(frames)
    prev_f = prev_e = None
    for f, e in zip(frames, exts):
        note("packet belongs to its frame (seq)", f.seq == e.seq)
        if prev_f is not None:
            note("frames contiguous", f.seq == prev_f.seq + 1)
            note("time counter +1 per frame", e.time - prev_e.time == 1, (f.seq, prev_e.time, e.time))
        note("time counter == frame seq", e.time == f.seq, (f.seq, e.time))
        note("loaded stage == selected stage", e.stage == e.stage2, (e.stage, e.stage2))
        for i in (0, 1):
            check_player(f, e, i, prev_f, prev_e)
            check_objects(f, e, i)
        prev_f, prev_e = f, e
    last = exts[-1]
    print(f"{shard.parent.name}/{shard.name}: {len(frames)} frames, stage {last.stage}, bgm {last.bgm}, "
          f"skill levels at the end P1 {last.players[0].skills.hex()} P2 {last.players[1].skills.hex()}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+", type=Path, help="directories written with --save-ext")
    a = p.parse_args()
    for d in a.paths:
        for ext_path in sorted((d / "ext").glob("*.npz")):
            check(d / ext_path.name, ext_path)
    if not C["matches"]:
        p.error("no ext/*.npz files below the given directories")
    print("\nchecks (ok/n):")
    for key in sorted(k[:-2] for k in C if k.endswith(":n")):
        n, ok = C[key + ":n"], C[key + ":ok"]
        print(f"  {key:66s} {ok}/{n} = {ok / n:.3%}" + (f"   first exception: {FIRST[key]}" if key in FIRST else ""))
    print("\ncounters:")
    for key in ORDER:
        print(f"  {key:66s} {C[key]}")
    for (card, stored, table), n in sorted(COSTS.items()):
        print(f"  card {card}: stored cost {stored}, static table {table}: {n} frames x slots")
    for key, value in FIRST.items():
        if key.startswith("first "):
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
