"""Build the per-object trigger rule table of the v12 model (python/soku_ai/object_triggers_v1.json, package data)
from the static disassembly notes data/object_triggers_re_v1.json and data/object_triggers_re_v2_{a,b,c,d}.json
(th123.exe 1.10a; the game was never run). Runtime side, phase semantics and the three token dims:
python/soku_ai/object_triggers.py.

  python tools/build_object_triggers.py --data-dir D:/thsoku/soku-ai/data [--check data/object_triggers_check_v1.json]

Every one of the ~270 kinds ("owner_char|object_action") gets its activation class, confidence and source. The
kinds whose class is not "immediate" (and the few immediate kinds with a code-defined box or an owner-held
window) get hand-written PHASES below: per OBJECT SEQUENCE what the object is waiting for, as read from the
disassembly notes (constants: frames, owner actions / sequences / poses, opponent distances, skill-level tables).
Sequences without a phase use the automatic one (live if the sequence's pattern has an attack box, else
"unknown, look at the attack box count"). `--check` merges the corpus cross-check (scratch tool, see the report of
the change that added this table): kinds whose rule and replay data disagree strongly and whose notes are not
high-confidence are disabled (they read as unknown: the statistics dims carry them).
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))
from soku_ai.skill_table import SKILL_SLOT_MOTION  # noqa: E402

OUT = HERE.parent / "python" / "soku_ai" / "object_triggers_v1.json"
SOURCES = (("v1", "object_triggers_re_v1.json"), ("a", "object_triggers_re_v2_a.json"),
           ("b", "object_triggers_re_v2_b.json"), ("c", "object_triggers_re_v2_c.json"),
           ("d", "object_triggers_re_v2_d.json"))


def _rng(acts):
    out = []
    for a in acts:
        lo, hi = (a, a) if isinstance(a, int) else a
        out.append([int(lo), int(hi)])
    return out


def _lv(card):
    return card % 100     # the notes write a skill card either as 1xx or as 2xx; the level byte is per skill id


def T(t=None, add=0, lv=None, card=None):
    """Timer on the object's frame counter (it restarts with every sequence): dangerous from frame t (or the
    level table lv[0..4] of skill card `card`); `add`: frames that follow in later sequences (eta only)."""
    p = dict(s="T", t=int(t or 0))
    if lv is not None:
        p.update(t_lv=list(lv), card=_lv(card))
    if add:
        p["add"] = int(add)
    return p


def I(t=None, lv=None, card=None, add=0):
    """Waits for the owner to release a button (not observable): the timeout t (or lv table) is the fallback."""
    p = T(t, add, lv, card)
    p["s"] = "I"
    return p


def O(acts, oseq=None, opose=None, ts0=False):
    """Live / triggered while the owner is in one of `acts` (and optionally its sequence / pose in a range)."""
    p = dict(s="O", acts=_rng(acts))
    if oseq is not None:
        p["oseq"] = list(oseq)
    if opose is not None:
        p["opose"] = list(opose)
    if ts0:
        p["ts0"] = 1
    return p


def A(acts, seq, pose=0, rel=False, ts0=False, add=0, win=0):
    """Released when the owner's animation in one of `acts` reaches (seq, pose); eta from the pattern timing.
    rel: an object still in this sequence while the owner is out of `acts` was released already; win: armed only
    for this many frames after the target (0: until the owner leaves `acts`)."""
    p = dict(s="A", acts=_rng(acts), seq=int(seq), pose=int(pose))
    if win:
        p["win"] = int(win)
    if rel:
        p["rel"] = 1
    if ts0:
        p["ts0"] = 1
    if add:
        p["add"] = int(add)
    return p


def P(dx=None, dy=None, arm=0, excl=None, who="opp", acts=None, t=None, lv=None, card=None, dx_lv=None):
    """Fires when `who` (the owner's opponent, or the owner) is within |dx| / |dy| of the object, from frame `arm`
    on, unless that fighter's action is in `excl` (or not in `acts`); t / lv: timeout (eta)."""
    p = dict(s="P", who=who)
    if dx is not None:
        p["dx"] = float(dx)
    if dx_lv is not None:
        p.update(dx_lv=[float(v) for v in dx_lv], card=_lv(card))
    if dy is not None:
        p["dy"] = float(dy)
    if arm:
        p["arm"] = int(arm)
    if excl:
        p["excl"] = _rng(excl)
    if acts:
        p["acts"] = _rng(acts)
    if t is not None or lv is not None:
        p["t"] = int(t or 0)
        if lv is not None:
            p.update(t_lv=list(lv), card=_lv(card))
    return p


def S(t=0):
    """Frozen until the owner's time stop counter (ExtFighter.time_stop) runs out, and at least t frames old."""
    return dict(s="S", t=int(t))


L, X, C, W = dict(s="L"), dict(s="X"), dict(s="C"), dict(s="W")
DASH_FLY = [200, 202, 211, 212, 214, 217]

# class for the v1 notes (written before the class field existed)
V1_CLASS = {"3|805": "owner_action", "4|827": "owner_animation", "8|801": "timer", "18|861": "owner_action",
            "7|820": "timer", "2|850": "timer", "7|815": "timer", "18|853": "owner_animation",
            "15|827": "opponent_proximity", "16|806": "timer", "15|810": "timer", "10|847": "owner_action"}

# Per kind: phases per object sequence; "default" = the phase of objects whose sequence cannot be told from
# (image, frame counter, flags) or whose image is not in the pattern; "own" = live sequences need the owner in
# these actions; "rand_frame" = the frame counter starts at a random value (timers on it are meaningless).
RULES = {
    # --- reimu
    "0|801": dict(phases={0: T(10)}),
    "0|810": dict(phases={0: T(10)}),
    "0|812": dict(phases={0: T(10)}),
    "0|815": dict(phases={0: T(15, add=5), 4: T(5), 2: X}),
    "0|817": dict(phases={0: P(120, 10, arm=30), 9: P(120, 10, arm=30)}),
    "0|822": dict(phases={0: T(30)}),
    "0|852": dict(phases={0: T(15)}),
    "0|857": dict(phases={3: T(15)}),
    "0|859": dict(phases={0: T(17)}),
    # --- marisa
    "1|802": dict(phases={0: C}),
    "1|820": dict(phases={0: C, 1: C, 2: T(5), 3: T(5)}),
    # --- sakuya
    "2|818": dict(phases={0: S(5)}),
    "2|850": dict(phases={0: T(7, add=90), 1: T(90)}),
    "2|853": dict(phases={8: T(30), 1: T(90)}),
    "2|861": dict(phases={1: T(25), 0: X}),
    # --- alice
    "3|801": dict(phases={7: T(4, add=2), 8: T(2)}),
    "3|805": dict(phases={8: O([560, 566, 569, 609, 659])}, default=X),
    "3|807": dict(phases={0: T(33)}),
    "3|810": dict(phases={0: T(30)}),
    "3|815": dict(phases={0: C, 6: T(120)}),
    "3|817": dict(phases={0: C, 1: P(50, 100), 7: P(100, 100)}),
    "3|820": dict(phases={0: T(18, add=9), 1: T(lv=[20, 0, 0, 0, 0], card=102, add=9), 2: T(9)}),
    "3|821": dict(phases={0: T(4)}),
    "3|822": dict(phases={0: O([550, 551]), 1: O([550, 551]), 2: O([550, 551])}),
    "3|834": dict(phases={0: T(16), 1: O([566, 569], oseq=[0, 2]), 6: O([566, 569], oseq=[0, 2])}),
    # the notes list the normals 301-309 / 408 / 418; the replays show the same kind live under the owner's B / C
    # shots and skills too, so the live sequences follow any owner attack
    "3|849": dict(phases={}, own=[(300, 699)]),
    "3|851": dict(phases={0: T(20)}),
    "3|853": dict(phases={0: C}),
    "3|857": dict(phases={1: T(10), 2: T(20), 3: T(6)}),
    # --- patchouli
    "4|815": dict(phases={4: T(30), 0: L}),
    "4|817": dict(phases={0: C, 1: C}),
    "4|822": dict(phases={0: O([(550, 554)], oseq=[1, 1])}),
    "4|825": dict(phases={0: A([560, 561], 2, 1), 2: A([560, 561], 2, 1), 5: T(10)}),
    "4|827": dict(phases={0: A([(570, 574)], 2, 0), 1: A([(570, 574)], 2, 0)}),
    "4|830": dict(phases={0: T(21)}),
    "4|848": dict(phases={5: O([307], opose=[5, 12]), 8: O([408], opose=[4, 12]), 12: O([309], oseq=[0, 1])}),
    "4|853": dict(phases={0: A([603, 613], 1, 0), 1: O([603, 613], oseq=[1, 1])}),
    "4|855": dict(phases={0: O([(500, 519)]), 1: O([(520, 539)]), 2: O([(540, 559)]), 3: O([(560, 579)]),
                          4: O([(580, 599)]), 15: T(27), 16: T(27), 17: T(27), 18: T(27), 19: T(27)}),
    # --- youmu: the half-phantom shares one image across its sequences, so the default is the idle phase
    # (verified in the handler: collisionLimit = 1 only on command 2 / 4 / 7; the pattern boxes of the other
    # states never hit). Replay onsets: 415 (j6C) at pose 4, 560 / 561 at pose 5; the charge lasts <= 14 f.
    "5|899": dict(phases={0: A([411, 415, 560, 561], 0, 4, win=14)},
                  default=A([411, 415, 560, 561], 0, 4, win=14)),
    # --- remilia
    "6|815": dict(phases={0: T(60)}),
    # --- yuyuko
    "7|812": dict(phases={0: T(90)}),
    "7|815": dict(phases={1: T(20), 2: T(20), 3: T(20)}),
    "7|820": dict(phases={0: T(10), 4: T(10), 5: O([540, 542], oseq=[1, 2])}),
    # --- yukari
    "8|801": dict(phases={0: T(5), 5: T(5), 6: T(5)}),
    "8|810": dict(phases={0: T(lv=[20, 20, 16, 16, 12], card=100)}),
    "8|812": dict(phases={0: T(40)}),
    "8|820": dict(phases={1: C, 9: C, 10: C}),
    "8|821": dict(phases={0: O([(545, 548)]), 2: T(6)}),
    "8|851": dict(phases={0: A([601], 0, 6), 1: P(50)}),
    # --- suika
    "9|801": dict(phases={0: T(30)}),
    "9|812": dict(phases={0: T(9)}),
    "9|815": dict(phases={7: I(180), 8: I(135), 9: I(90)}),
    "9|818": dict(phases={0: T(40), 3: T(40), 1: L}),
    # --- reisen
    "10|802": dict(phases={0: T(5), 4: T(5)}, own=[412]),
    "10|815": dict(phases={0: T(5), 4: T(5)}, own=[520, 521]),
    "10|825": dict(phases={0: T(28, add=6), 2: T(18, add=6), 1: T(6), 3: T(6)}),
    "10|847": dict(phases={}),
    "10|854": dict(phases={0: T(5)}, own=[604]),
    # --- aya
    "11|825": dict(phases={0: T(120)}),
    "11|855": dict(phases={0: T(8)}),
    # --- komachi
    "12|821": dict(phases={0: T(25), 2: X, 3: X}),
    "12|826": dict(phases={3: O([412])}, default=O([412])),
    "12|861": dict(phases={0: T(15), 2: X, 3: X}),
    # --- iku
    "13|817": dict(phases={5: I(lv=[180, 220, 260, 300, 340], card=106, add=45),
                           8: I(lv=[180, 220, 260, 300, 340], card=106, add=45), 6: T(45)}),
    "13|818": dict(phases={0: T(12)}),
    # --- tenshi
    "14|811": dict(phases={7: T(60)}),
    "14|817": dict(phases={1: A([530, 531], 0, 10),
                           5: P(75, 100, who="owner", acts=[(300, 699)], lv=[480, 540, 600, 660, 720], card=107)}),
    "14|820": dict(phases={1: T(10), 5: T(10)}),
    "14|822": dict(phases={0: T(6), 4: T(6), 1: T(6), 5: T(6)}),
    # --- sanae
    "15|800": dict(phases={0: A([(400, 407)], 3, 0, rel=True)}),
    "15|806": dict(phases={0: O([412, 416])}, default=O([412, 416])),
    "15|807": dict(phases={0: T(12), 3: T(5, add=12)}),
    "15|808": dict(phases={3: T(5)}),
    "15|810": dict(phases={}),
    "15|811": dict(phases={0: T(3)}),
    "15|812": dict(phases={0: W, 1: W}),
    "15|816": dict(phases={0: T(20)}),
    "15|817": dict(phases={0: C, 1: P(200)}),
    "15|820": dict(phases={0: W, 4: W, 1: T(7), 5: T(7)}),
    "15|821": dict(phases={3: T(5, add=48), 4: T(18, add=30), 0: W}),
    "15|825": dict(phases={3: T(240), 4: T(240), 5: T(240)}),
    "15|827": dict(phases={0: C, 1: C, 2: C,
                           3: P(100, excl=[(97, 99), (197, 199)], lv=[240, 300, 360, 420, 480], card=111)}),
    "15|854": dict(phases={0: T(4)}),
    # --- cirno
    "16|802": dict(phases={7: C}),
    "16|806": dict(phases={5: T(40), 1: T(40), 2: T(40), 0: X}),
    "16|808": dict(phases={0: A([412, 416], 2, 1)}),
    "16|815": dict(phases={5: A([520, 521], 1, 0), 6: A([520, 521], 1, 0)}),
    "16|820": dict(phases={5: A([(540, 544)], 2, 1, rel=True)}),
    "16|821": dict(phases={0: T(20)}),
    "16|826": dict(phases={6: T(5)}),
    "16|858": dict(phases={0: T(3)}),
    # --- meiling
    "17|802": dict(phases={0: T(4)}),
    "17|805": dict(phases={0: T(8), 3: T(8), 6: T(8), 9: T(8)}),
    "17|853": dict(phases={0: A([603], 2, 0, ts0=True)}),
    "17|1007": dict(phases={}),
    # --- utsuho
    "18|810": dict(phases={0: T(8), 4: T(8), 5: T(8)}, own=[418, 500, 501]),
    "18|815": dict(phases={7: T(30), 9: T(30)}),
    "18|821": dict(phases={0: A([(545, 549)], 2, 2), 3: C}),
    "18|822": dict(phases={1: A([(550, 554)], 2, 3)}),
    "18|825": dict(phases={1: T(30)}),
    "18|853": dict(phases={0: A([603, 653], 3, 2, rel=True), 2: A([603, 653], 3, 2, rel=True)}),
    "18|854": dict(phases={0: T(10), 5: T(10)}, own=[604]),
    # seq 2 (the fade) shares the images and timing of seq 0, so it gets the same phase (its limit is 0 anyway)
    "18|861": dict(phases={0: O(DASH_FLY), 1: O(DASH_FLY), 2: O(DASH_FLY)}),
    "18|863": dict(phases={0: T(9)}),
    # --- suwako
    "19|805": dict(phases={0: P(75), 2: T(4), 3: T(4)}),
    "19|806": dict(phases={0: T(13), 1: T(13)}, own=[412, 414]),
    "19|807": dict(phases={0: T(11)}),
    "19|810": dict(phases={0: A([500, 501], 3, 0), 3: A([500, 501], 3, 0)}),
    "19|811": dict(phases={0: P(dx_lv=[100, 100, 125, 125, 150], card=104, arm=45), 7: T(4), 8: T(4), 9: T(4)}),
    "19|821": dict(phases={0: A([(545, 548)], 3, 0), 1: A([(545, 548)], 3, 0), 4: A([(545, 548)], 2, 0),
                           5: A([(545, 548)], 2, 0)}),
    "19|825": dict(phases={9: T(20)}),
    "19|856": dict(phases={9: A([606, 656], 2, 0)}),
    "19|857": dict(phases={}, rand_frame=True),
    "19|989": dict(phases={}, own=[(300, 699)]),
    # --- immediate kinds: 1|853 is the one immediate kind of groups a / b whose init never writes a positive hit
    # limit (re-read: the handler sets 1 once scaleY >= 1.5, about 2 frames in)
    "1|853": dict(phases={0: T(2)}),
    # --- immediate kinds whose counter starts at a random value (initializeAction: frameCount = rand(360))
    "7|851": dict(phases={}, rand_frame=True),
    "7|854": dict(phases={}, rand_frame=True),
}


def _phase_out(p, char):
    p = dict(p)
    if "card" in p:
        n = len(SKILL_SLOT_MOTION.get(int(char), ())) or 4
        p["slot"] = int(p.pop("card")) % n
    return p


def load_notes(data_dir):
    notes = {}
    for src, name in SOURCES:
        raw = (Path(data_dir) / name).read_bytes().decode("utf-8", "replace")   # share a has a few stray bytes
        for k, e in json.loads(raw).items():
            if k.startswith("_"):
                continue
            if k in notes:
                raise ValueError(f"{k} in two note files")
            notes[k] = (src, e)
    return notes


def build(data_dir, check=None):
    notes = load_notes(data_dir)
    chk = json.loads(Path(check).read_text(encoding="utf-8"))["keys"] if check else {}
    table = {}
    for k in sorted(notes, key=lambda s: tuple(int(x) for x in s.split("|"))):
        src, e = notes[k]
        char = int(k.split("|")[0])
        cls = e.get("activation_class") or V1_CLASS[k]
        conf = str(e.get("confidence") or "medium").split()[0].lower()
        r = RULES.get(k, {})
        if cls != "immediate" and k not in RULES:
            raise ValueError(f"{k}: class {cls} has no hand-written phases")
        ent = dict(name=e.get("name", ""), src=src, cls=cls, conf=conf,
                   phases={str(s): _phase_out(p, char) for s, p in sorted(r.get("phases", {}).items())})
        if "default" in r:
            ent["default"] = _phase_out(r["default"], char)
        if "own" in r:
            ent["own"] = _rng(r["own"])
        if r.get("rand_frame"):
            ent["rand_frame"] = True
        c = chk.get(k)
        if c is not None:
            ent["check"] = c.get("summary", {})
            if c.get("disable"):
                ent["disabled"] = c["disable"]
        table[k] = ent
    return dict(version="object_triggers_v1",
                source="data/object_triggers_re_v1.json + data/object_triggers_re_v2_{a,b,c,d}.json "
                       "(static disassembly of th123.exe 1.10a) + hand-written phases (tools/build_object_triggers.py)",
                phase_types=dict(
                    L="live: can hurt now", X="harmless (fading, cosmetic, spent)",
                    U="automatic: live if the attack box count is > 0",
                    W="waits on something not modelled: live if the attack box count is > 0",
                    T="timer on the object's frame counter (per sequence): t or t_lv[skill level]; add = later waits",
                    I="owner button release (not observable): t is the timeout fallback",
                    O="owner in acts (and oseq / opose ranges; ts0: owner time stop over)",
                    A="owner animation in acts reaches (seq, pose); rel: owner left acts = released",
                    P="who (opp / owner) within dx / dy, frame >= arm, action not in excl (in acts); t: timeout",
                    S="owner time stop over and frame >= t", C="collision (ground, contact): not predictable"),
                table=table)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="D:/thsoku/soku-ai/data")
    ap.add_argument("--check", help="cross-check result (keys -> summary, disable)")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    t = build(a.data_dir, a.check)
    Path(a.out).write_text(json.dumps(t, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
    n = len(t["table"])
    print(json.dumps(dict(kinds=n, disabled=sum(1 for e in t["table"].values() if e.get("disabled")))))


if __name__ == "__main__":
    main()
