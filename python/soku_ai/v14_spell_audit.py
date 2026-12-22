"""Post-transition V14 diagnostics. No policy, reward, gate or collision-ownership claims.

Age zero is the cast transition. Compare two otherwise identical conservative
windows (inclusive 0..90 vs 0..N). Preserve Detector's actual counts separately:
it can credit damage from a subsequent move. An interrupted window is not a miss.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

from . import rewards as R
from . import tables_v14 as T

MAX_HORIZON = 180


def window_frames(row):
    """A bounded sensitivity check, NOT an estimated hit percentile."""
    if not row or row.get("n_casts", 0) < 30 or row.get("n_hits", 0) < 10:
        return 90
    active, delay = row.get("active_p75"), row.get("hit_delay_p50")
    if not all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in (active, delay)):
        return 90
    return min(MAX_HORIZON, max(90, math.ceil(active), math.ceil(delay + 30)))


@lru_cache(maxsize=2)
def _windows(path, mtime, size):
    raw = path.read_bytes()
    table = json.loads(raw)["cards"]
    result = {}
    for key, row in table.items():
        if key != f"{row['char']}:{row['cid']}" or not T.card_row(row["char"], row["cid"]):
            raise ValueError(f"invalid V14 spell key: {key}")
        result[key] = window_frames(row)
    return result, hashlib.sha256(raw).hexdigest()


def _kind(char, cid):
    row = T.card_row(char, cid)
    if not row or not 200 <= cid < 300:
        return "unknown"
    flags = T.CARD_SEM_V14[row]
    if flags[T.CARD_SEM_COL["is_buff_spell"]]:
        return "buff"
    if flags[T.CARD_SEM_COL["is_counter_spell"]]:
        return "counter"
    return "attack" if R._attack_spell(char, cid) else "unknown"


def _outcome(cast, horizon):
    if cast["hit_at"] is not None and cast["hit_at"] <= horizon:
        return "hit"
    if cast["guard_at"] is not None and cast["guard_at"] <= horizon:
        return "guard"
    return "no_contact" if cast["observed_through"] >= horizon else "censored"


def summarize(casts):
    """Group by character AND card. Buffs and counters have no attack denominator."""
    groups = {}
    for c in casts:
        g = groups.setdefault(f"{c['char']}:{c['card_id']}", Counter())
        g["casts"] += 1
        if c["kind"] != "attack":
            g[c["kind"]] += 1
            continue
        g["attack"] += 1
        g["fixed90_" + c["fixed90"]] += 1
        g["adaptive_" + c["adaptive"]] += 1
        g["late_hit"] += int(c["hit_at"] is not None and c["hit_at"] > 90)
        g["whiff_then_contact"] += int(c["legacy_whiff_at90"] and c["adaptive"] in ("hit", "guard"))
        g["guard_contact"] += int(c["guard_at"] is not None)
        g["guard_crush"] += int(c["crush_at"] is not None)
        g["block_cancel"] += int(c["context"] == "block_cancel")
        if c["context"] == "combo_cancel":
            g["combo"] += 1
            g["combo_" + c["adaptive"]] += 1
            if c["hit_at"] is not None:
                g["combo_" + c["chain"]] += 1
    return {k: dict(v) for k, v in groups.items()}


class SpellAudit:
    """One side of one BO3. Use the pre-action hand, not moves[] pose counters."""

    def __init__(self, envelopes, side=0):
        path = Path(envelopes).absolute()
        stat = path.stat()
        self.windows, self.digest = _windows(path, stat.st_mtime_ns, stat.st_size)
        self.side = side
        self.casts = []
        self.pending = None
        self.legacy = Counter()

    def end(self, reason):
        c = self.pending
        if c is not None:
            c.update(end=reason, fixed90=_outcome(c, 90), adaptive=_outcome(c, c["limit"]))
            self.pending = None

    def step(self, prev, cur, event):
        audit = event.audit or {}
        if audit:
            for key in ("audit_spells", "audit_spell_hits", "audit_combo_spells",
                        "audit_combo_hits", "audit_block_spells"):
                self.legacy[key] += int(audit.get(key, 0))
        i = self.side
        a, p = prev.players[i], cur.players[i]
        if cur.seq != prev.seq + 1 or a.character != p.character:
            self.end("discontinuity")
            return
        if not event.active_match or R.is_true_round_start(prev, cur):
            self.end("boundary")
            return
        b, q = prev.players[1-i], cur.players[1-i]
        if 600 <= p.action <= 689 and not 600 <= a.action <= 689:
            self.end("next_spell")
            char = int(p.character)
            front = int(a.cards[0]) if a.cards else 65535
            action_cid = int(p.action) - (450 if p.action >= 650 else 400)
            # Missing hand / mismatched animation: keep the evidence, don't guess a hit.
            kind = _kind(char, front) if front == action_cid else "unknown"
            cancel = 300 <= a.action <= 599
            context = ("combo_cancel" if cancel and 50 <= b.action <= 96 else
                       "block_cancel" if cancel and R.is_blockstun(b.action) else
                       "other_cancel" if cancel else "neutral")
            c = dict(char=char, card_id=front, action=int(p.action), action_card_id=action_cid,
                     seq=int(cur.seq), round=int(prev.current_round), kind=kind, context=context,
                     base_cost=R.card_cost(char, front) if kind != "unknown" else None,
                     weather=int(prev.weather), opponent=int(b.character), previous_action=int(a.action))
            self.casts.append(c)
            if kind == "attack":
                c.update(limit=self.windows.get(f"{char}:{front}", 90), observed_through=-1,
                         hit_at=None, guard_at=None, crush_at=None, chip_hp=0, guard_frames=0,
                         hits_before=int(a.hits), chain_break_at=None, legacy_whiff_at90=False)
                self.pending = c
        elif 300 <= p.action < 600:
            # Don't turn the next jab/projectile into a delayed spell hit.
            self.end("followup")
        c = self.pending
        if c is None:
            return
        age = c["observed_through"] + 1
        c["observed_through"] = age
        # Only a live cast of this exact age can own the Detector's expiry.
        # Replays without ExtV14 use Detector's hand-size fallback, not a PPO receipt.
        if age == 90:
            c["legacy_whiff_at90"] = bool(event.expensive_spell_whiffs)
        guard = R.is_blockstun(q.action)
        hit = event.dealt > 0 and (not guard or event.result == 1)
        forced = guard and (not R.is_blockstun(b.action) or b.action != q.action
                            or q.spirit < b.spirit or event.dealt > 0)
        if event.opp_true_crush and c["crush_at"] is None:
            c["crush_at"] = age
        if forced and not hit and c["guard_at"] is None:
            c["guard_at"] = age
        if guard and not hit and c["guard_at"] is not None:
            c["guard_frames"] += 1
            c["chip_hp"] += int(event.dealt)
        if hit:
            c["hit_at"] = age
            c["hit_action"] = int(p.action)
            c["hits_after"] = int(p.hits)
            # The HUD count can linger after recovery. Require BOTH uninterrupted
            # hitstun and a counter increase to call this a confirmed extension.
            if c["context"] == "combo_cancel":
                if c["chain_break_at"] is not None:
                    c["chain"] = "recontact"
                elif a.hits > 0 and p.hits > a.hits and R.is_in_hit_combo(b.action):
                    c["chain"] = "extended"
                else:
                    c["chain"] = "unconfirmed"
            self.end("hit")
            return
        if (c["context"] == "combo_cancel" and c["chain_break_at"] is None
                and (not R.is_in_hit_combo(q.action) or p.hits < a.hits or p.damage < a.damage)):
            c["chain_break_at"] = age
        if age >= c["limit"]:
            self.end("timeout")
        elif event.result or event.time_up or cur.match_state == 3:
            self.end("round_end")

    def finish(self):
        self.end("trace_end")
        return dict(schema="spell_audit_v1", envelopes_sha256=self.digest, side=self.side,
                    legacy=dict(self.legacy), by_card=summarize(self.casts), casts=self.casts)
