from collections import deque
from dataclasses import dataclass
from math import isfinite

from .cards import card_cost
from .weather_table import CLOUDY, MOUNTAIN_VAPOR


def hand_spent_delta(before_ext, after_ext, side):
    """Legacy +0x60C use-event delta (not a slot count)."""
    before = getattr(before_ext, "v14", None)
    after = getattr(after_ext, "v14", None)
    if before is None or after is None:
        return None
    a, b = before[side].hand_card_used, after[side].hand_card_used
    return b - a if 0 <= a <= b < 255 and b - a <= 5 else 0


def hand_slots_spent(before_ext, after_ext, side, *, uses=None):
    """Observed payment, never the price printed on a card. Gauge draws can
    replace a spent slot in the very same transition. No positive +60C edge
    means no payment, including Snow discards and a new-round counter reset.
    """
    if uses is None:
        uses = hand_spent_delta(before_ext, after_ext, side)
    if not uses or not 0 < uses <= 5:
        return 0
    if not getattr(before_ext, "players", None) or not getattr(after_ext, "players", None):
        return 0
    a = getattr(before_ext.players[side], "card_count", None)
    b = getattr(after_ext.players[side], "card_count", None)
    if a is None or b is None or not (0 <= a <= 5 and 0 <= b <= 5):
        return 0
    x = getattr(before_ext.v14[side], "deck_remaining", None)
    y = getattr(after_ext.v14[side], "deck_remaining", None)
    drawn = int(x) - int(y) if x is not None and y is not None and 0 <= y <= x <= 20 else 0
    return min(5, max(1, int(a) - int(b) + drawn))


SPELL_WHIFF_COST = .025


def spell_envelope_path():
    """A release carries its own v14.1 envelope asset. No global data dependency."""
    from pathlib import Path
    module = Path(__file__).resolve()
    path = module.with_name("spell_envelopes_v141.json")
    if not path.is_file() and len(module.parents) >= 4:
        # Local mono-workspace. Release images carry the sibling file instead.
        path = module.parents[3] / "v14_bc_models" / "v14_1" / path.name
    return path if path.is_file() else None


def spell_windows(path=None):
    from pathlib import Path
    path = Path(path) if path else spell_envelope_path()
    if not path or not path.is_file():
        return {}
    from .v14_spell_audit import _windows
    st = path.stat()
    return _windows(path.absolute(), st.st_mtime_ns, st.st_size)[0]


def payment_stats(counts, *, valid_key="card_ledger_frames"):
    """Pool raw payments over their own interval, never old event-only minutes."""
    valid = counts.get(valid_key, 0)
    if not valid or "card_slots_spent" not in counts:
        return {}
    return {k+"_per_min": 3600. * counts[k] / valid for k in ("card_use_events", "card_slots_spent")}


def front_card_payable(player, weather, prev_ext=None):
    """Actual pre-input hand cost. Payment is independent of action/cancel state."""
    hand = player.cards
    if not hand or not 0 <= int(hand[0]) < 65535:
        return False
    cid = int(hand[0])
    if weather == MOUNTAIN_VAPOR or cid == 12:
        return True
    costs = getattr(prev_ext, "card_cost", None)
    cost = int(costs[0]) if costs is not None and len(costs) else 65535
    if not 0 <= cost < 65535:
        cost = card_cost(player.character, cid)
    if weather == CLOUDY and cid >= 200 and cost > 1:
        cost -= 1
    return sum(0 <= int(c) < 65535 for c in hand) >= min(cost, 5)


# Exact mutually-exclusive SokuLib Action.hpp visual combat-state predicates
# (locked interface matching model.py v8; defined locally to avoid circular imports with env.py).
# Actions 100..114 are command-grab victim cinematics (not knockdowns; includes 101 Remilia & 113 Utsuho/Meiling).
def is_grabbed(a: int) -> bool:
    return 100 <= a <= 114


def is_hitstun_chaseable(a: int) -> bool:
    return (50 <= a < 97) or (100 <= a <= 114)


def is_knockdown(a: int) -> bool:
    return 97 <= a <= 99


def is_teching(a: int) -> bool:
    return (a in (180, 181)) or (197 <= a <= 199)


def is_in_hit_combo(a: int) -> bool:
    return 50 <= a <= 114


def is_crushed(a: int) -> bool:
    return a in (143, 145)


def is_rightblock(a: int) -> bool:
    return 150 <= a <= 158


def is_wrongblock(a: int) -> bool:
    return 159 <= a <= 166


def is_blockstun(a: int) -> bool:
    return 150 <= a <= 166


def is_border_escape(a: int) -> bool:
    return 220 <= a <= 226


def safe_spirit(s: int) -> int:
    """Normalize Wire v3 u16 spirit underflow (e.g. 65531 during air-crush 145 -> 0)."""
    return 0 if (s < 0 or s > 1000) else int(s)


def is_sentinel_object(o) -> bool:
    """Detect Soku offscreen zero-hitbox timer/sentinel helper objects (up to +-1.9e10)."""
    return o.w == 0 and o.h == 0 and (abs(o.x) > 3000.0 or abs(o.y) > 3000.0)


def is_active_frame_transition(prev, cur) -> bool:
    """True on active fight/round-start transitions (including KO frame ms 2->3).

    Legacy synthetic unit-test frames omit scene_id and match_state (both 0);
    treat those as active so existing tests stay 100% backward compatible.
    """
    if prev.scene_id == 0 and cur.scene_id == 0 and prev.match_state == 0 and cur.match_state == 0:
        return True
    return prev.match_state in (1, 2)


def is_true_round_start(prev, cur) -> bool:
    """Detect actual start of a new round (ms >=3 -> 1/2, 0 -> 1/2, or HP dead -> alive).

    Never fires on the KO frame itself (where current_round increments while ms==3 and hp==0).
    """
    if prev.match_state >= 3 and cur.match_state in (1, 2):
        return True
    if prev.match_state == 0 and cur.match_state in (1, 2):
        return True
    if any(p.hp <= 0 for p in prev.players) and all(p.hp > 0 for p in cur.players):
        return True
    if (prev.scene_id == 0 and cur.scene_id == 0 and prev.match_state == 0 and cur.match_state == 0
            and cur.current_round != prev.current_round and all(p.hp > 0 for p in cur.players)):
        return True
    return False


WEATHER_TYPHOON = 13   # SokuLib Weather.hpp; Frame.weather is the active weather


def is_defense_threat_frame(view, side: int) -> bool:
    """Strictly causal defensive threat predicate on actor's fair delayed view.

    True when the agent is blocking (150..166), facing a close opponent attack (<350px),
    or facing a live imminent enemy projectile hitbox. Intentionally excludes
    opp_is_crushed so PPO kl_threat_scale=2.0 protects defense without chaining punishes.
    Never under an active typhoon (weather 13): guarding is impossible there, so there is no defence to
    protect (on replays blocking stops when `weather` == 13, not while typhoon is only forecast).
    """
    me = view.players[side]
    if is_blockstun(me.action):
        return True
    if getattr(view, "weather", None) == WEATHER_TYPHOON:
        return False
    opp = view.players[1 - side]
    if opp.face == 0:
        return False
    ego = 1.0 if me.face >= 0 else -1.0
    opp_facing_me = 1.0 if opp.face == -int(ego) else -1.0
    dist = abs(opp.x - me.x)
    if opp.action >= 300 and dist < 350.0:
        return True
    for o in view.objects:
        if o.owner == side or o.collision != 0 or o.w <= 0 or o.h <= 0 or is_sentinel_object(o):
            continue
        odx = (o.x - me.x) * ego
        ody = o.y - me.y
        if abs(odx) < 250.0 and abs(ody) < 180.0:
            return True
        if abs(ody) < 220.0:
            o_vx_ego = o.vx * (-opp_facing_me)
            closing_spd = -(o_vx_ego - me.vx) * (1.0 if odx >= 0.0 else -1.0)
            if closing_spd > 1.0 and (abs(odx) / closing_spd) < 19.5:
                return True
    return False


@dataclass
class Event:
    move: int | None = None     # attack onset, not every animation frame
    dealt: int = 0
    taken: int = 0
    retreat: bool = False
    graze: bool = False         # opposing object enters GRAZED collision state
    counter: bool = False
    hits: int = 0
    combo_end: int = 0          # completed multi-hit combo damage
    result: int = 0
    time_up: bool = False
    distance: float = 0
    hp: int = 0
    hp_diff: int = 0
    spirit: int = 1000
    empty_fire: bool = False
    self_orb_breaks: int = 0
    opp_orb_breaks: int = 0
    match_result: int = 0
    passive: bool = False
    macro_trigger: bool = False
    active_decision: bool = True
    dry_bc_onset: bool = False
    burn_empty: bool = False
    opp_cornered: bool = False
    opp_blockstun: bool = False
    hit_gain: int = 0
    combo_hits: int = 0
    btn_a: bool = False
    btn_bc: bool = False
    bc_onset: bool = False
    self_blockstun: bool = False
    self_guard_onset: bool = False
    guard_counter: bool = False
    dir_flip: bool = False
    key_change: bool = False
    far_whiff_a: bool = False
    spell_dealt: int = 0
    # Phase 9 (v8) real-skill & dead-frame telemetry fields (all default-safe)
    active_match: bool = True
    self_guard_ep: bool = False
    self_clean_hit_ep: bool = False
    self_hitstun: bool = False
    opp_true_crush: bool = False
    self_true_crush: bool = False
    opp_be_onset: bool = False
    self_be_onset: bool = False
    opp_be_orb_breaks: int = 0
    self_be_orb_breaks: int = 0
    crush_punish_first: bool = False
    crush_punish_dmg_delta: int = 0
    crush_punish_closed: bool = False
    crush_punish_total_dmg: int = 0
    crush_punish_close: bool = False
    opening_closed: bool = False
    opening_dmg: int = 0
    opening_converted: bool = False
    opening_2hit: bool = False
    btn_a_onset: bool = False
    a_hold_gt10: bool = False
    card_cast_onset: bool = False
    card_cast_unready: bool = False
    card_cycle_onset: bool = False
    pre_max_spirit: int = 1000
    expensive_spell_whiffs: int = 0
    audit: dict | None = None
    card_slots_spent: int = 0
    expensive_spell_casts: int = 0
    spell_payment_age: int | None = None
    spell_whiff_ages: tuple = ()


def _attack_spell(char, cid):
    # Static semantics only. Range/damage being zero does NOT exclude a projectile.
    if not 200 <= cid < 300:
        return False
    from . import tables_v14 as tables
    data = tables.CARD_SEM_V14[tables.card_row(char, cid)]
    flag = tables.CARD_SEM_COL
    return (bool(data[flag["type_spell"]]) and not data[flag["is_buff_spell"]]
            and not data[flag["is_counter_spell"]])


@dataclass
class _SpellWindow:
    combo: bool
    paid: int
    age: int = 0
    guarded: bool = False
    damaged: bool = False
    cid: int = 0
    limit: int = 90
    hit: bool = False


class Detector:
    def __init__(self, side=0, *, windows=None, slot_accounting=False):
        self.side = side
        self.slot_accounting = slot_accounting or windows is not None
        self.windows = windows if windows is not None else (spell_windows() if slot_accounting else {})
        self.match_paid = False
        self._reset_round_state()

    def _reset_round_state(self):
        self.spells = []
        self.payer = self.payment_age = None
        self.whiff_ages = ()
        self.expensive_started = 0
        self.aaaa_corner = None
        self.aaaa_next = False
        self.peak_limit = 0
        self.graze_until = -1
        self.guard_until = -1
        self.combo_closed = False
        self.scored = False
        self.peak_hits = 0
        self.dry_requests = deque(maxlen=8)
        self.prev_sent_kx = 0
        self.prev_sent_btns = 0
        self.prev_sent_key = None
        self.a_hold_run = 0
        self.crush_until = -1
        self.crush_punished = False
        self.crush_combo_active = False
        self.crush_dmg = 0
        self.crush_close = False
        self.open_active = False
        self.open_dmg = 0
        self.open_peak_hits = 0

    def _audit(self, a, b, p, q, dealt, result, opened, closed, spent, boundary=False):
        """Post-transition accounting only. Windows survive rollout cuts, never a round reset."""
        d = {}
        is_skill = 500 <= p.action <= 599
        if is_skill and p.action != a.action:
            d["audit_skills"] = 1
        if p.max_spirit < 1000:
            d["audit_broken"] = 1
        if is_wrongblock(p.action):
            d["audit_wrong"] = 1
        if opened:
            self.peak_limit = 0
        if is_in_hit_combo(q.action):
            self.peak_limit = max(self.peak_limit, q.limit)
        if closed:
            if self.peak_limit >= 100 or result == 1:
                d["audit_lim100"] = 1
            self.peak_limit = 0

        guard = is_blockstun(q.action)
        hit = dealt > 0 and (not guard or result == 1)
        forced = guard and (not is_blockstun(b.action) or b.action != q.action
                            or q.spirit < b.spirit or dealt > 0)
        # A confirmed 4A string is one opportunity, not one per animation pose.
        aaaa = 320 <= p.action <= 322
        if self.aaaa_corner is not None:
            if not aaaa and 300 <= p.action < 700 and not self.aaaa_next:
                self.aaaa_next = True
                if is_skill and 320 <= a.action <= 322:
                    d["audit_aaaa_skill"] = 1
            if self.aaaa_next and hit:
                if self.aaaa_corner:
                    d["audit_corner_land"] = 1
                self.aaaa_corner = None
            elif not is_hitstun_chaseable(q.action) or result:
                self.aaaa_corner = None
        if aaaa and hit and self.aaaa_corner is None and is_hitstun_chaseable(q.action):
            self.aaaa_corner = (q.x > 1060 if p.face > 0 else q.x < 220)
            self.aaaa_next = False
            d["audit_aaaa"] = 1
            d["audit_corner_aaaa"] = int(self.aaaa_corner)

        # This is a reward outcome proxy, not the read-only attribution audit.
        # A later normal or shot NEVER ends an open spell window.
        cast = 600 <= p.action <= 689 and not 600 <= a.action <= 689
        if cast:
            self.payer = None
        if cast and a.cards and _attack_spell(a.character, int(a.cards[0])):
            cancel = 300 <= a.action <= 599
            combo = cancel and 50 <= b.action <= 96
            d["audit_spells"] = 1
            d["audit_combo_spells"] = int(combo)
            d["audit_block_spells"] = int(cancel and is_blockstun(b.action))
            cid = int(a.cards[0])
            horizon = min(180, max(90, self.windows.get(f"{a.character}:{cid}", 90)))
            self.payer = _SpellWindow(combo, 0, cid=cid, limit=horizon)
            self.spells.append(self.payer)
        if spent and self.payer is not None:
            w = self.payer
            # The original card can be charged after the first contact. Do
            # not take a later skill/system expenditure for a different card.
            if ((self.slot_accounting and w.age <= 41 and a.cards and int(a.cards[0]) == w.cid)
                    or (not self.slot_accounting and 600 <= p.action <= 689)):
                old = w.paid
                self.payment_age = w.age
                w.paid += spent
                self.expensive_started = int(old < 3 <= w.paid)
        misses = 0
        if self.spells:
            keep = []
            for w in self.spells:
                w.guarded |= forced or (self.slot_accounting and is_crushed(q.action) and not is_crushed(b.action))
                w.damaged |= bool(dealt)
                if hit and not w.hit and w is self.spells[-1]:
                    d["audit_spell_hits"] = 1
                    d["audit_combo_hits"] = int(w.combo)
                    w.hit = True
                if self.slot_accounting and (result or boundary):
                    continue
                if w.age >= w.limit:
                    if w.paid >= 3 and not w.damaged and not w.guarded:
                        misses += 1
                        self.whiff_ages += (w.age,)
                elif not result and (not w.hit or (self.slot_accounting and w.age < 41 and w.paid < 3)):
                    w.age += 1
                    keep.append(w)
            self.spells = keep
            if self.payer is not None and (not keep or keep[-1] is not self.payer):
                self.payer = None
        return d, misses

    def update(self, prev, cur, time_up=False, *, sent=None, active=True, intent=0, prev_ext=None,
               card_spent=None):
        i = self.side
        p, q = cur.players[i], cur.players[1 - i]
        a, b = prev.players[i], prev.players[1 - i]
        reset_round = is_true_round_start(prev, cur)
        active_match = is_active_frame_transition(prev, cur)

        if reset_round:
            self._reset_round_state()

        distance = abs(q.x - p.x)
        dealt = 0 if reset_round else max(0, b.hp - q.hp)
        taken = 0 if reset_round else max(0, a.hp - p.hp)
        p_sp = safe_spirit(p.spirit)
        a_sp = safe_spirit(a.spirit)

        # Collision state (not merely the ability to graze).
        grazed = lambda f: sum(max(0, o.graze_count) + int(o.collision == 6) for o in f.objects if o.owner != i)
        graze = False if reset_round else (grazed(cur) > grazed(prev))
        if graze:
            self.graze_until = cur.seq + 12
        counter = bool(dealt and cur.seq <= self.graze_until)
        if counter:
            self.graze_until = -1

        onset = (not reset_round and active_match and p.action >= 300
                 and (a.action != p.action or ((p.pose, p.sub) < (a.pose, a.sub) and p.pose == 0)))
        result = 0 if reset_round else (int(b.hp > 0 >= q.hp) - int(a.hp > 0 >= p.hp))
        scores = (cur.p1_wins, cur.p2_wins)
        old = (prev.p1_wins, prev.p2_wins)
        score = int(scores[i] > old[i]) - int(scores[1 - i] > old[1 - i])
        result = 0 if self.scored else (result or score)
        self.scored |= bool(result)

        # A final KO may precede the native score increment. Attach its BO3
        # bonus to that KO's GAE segment, not the following victory animation.
        match_result = 0
        if not self.match_paid:
            if result and old[i if result > 0 else 1 - i] == 1:
                match_result = result
            elif max(old) < 2:
                match_result = int(scores[i] >= 2) - int(scores[1 - i] >= 2)
            self.match_paid = bool(match_result)

        # The attacker's HUD counters can persist through recovery until another
        # hit initializes a new chain. Count the recovery edge only once.
        reset_combo = p.hits < a.hits or p.damage < a.damage
        recovered = is_in_hit_combo(b.action) and not is_in_hit_combo(q.action)
        closed = a.damage if (reset_combo and a.hits >= 2 and not self.combo_closed) else 0
        combo_hits = max(self.peak_hits, a.hits) if closed else 0
        self.peak_hits = p.hits if reset_combo else max(self.peak_hits, p.hits, a.hits)
        if reset_combo or (p.hits, p.damage) != (a.hits, a.damage):
            self.combo_closed = False
        if not self.combo_closed and p.hits >= 2 and (result or recovered):
            closed = p.damage
            self.combo_closed = True
            combo_hits = self.peak_hits if closed else 0
        if self.combo_closed:
            self.peak_hits = 0

        # P0 #3: On KO frame, reset_round is False, so (p.hp, q.hp) gives true post-KO HP!
        hp, opp_hp = (a.hp, b.hp) if reset_round else (p.hp, q.hp)
        breaks = lambda before, after: 0 if reset_round else max(0, before.max_spirit - after.max_spirit + 199) // 200
        backing = (p.x - a.x) * (p.x - q.x) > 0
        idle_edge = (p.x <= 70 or p.x >= 1210) and abs(p.x - a.x) < 1
        passive = bool(active_match and not reset_round
                       and (distance > 450 or p.hp > q.hp) and (backing or idle_edge)
                       and not (dealt or taken or onset or graze))

        buttons = p.buttons if sent is None else sent[2]
        prev_btns = a.buttons if sent is None else self.prev_sent_btns
        # One tap (especially a valid spell), successful spending, an attack
        # animation or a confirmed hit is not evidence of low-resource mashing.
        if a_sp >= 200 or p_sp < a_sp or onset or dealt:
            self.dry_requests.clear()
        dry = (a_sp < 200 and p_sp >= a_sp and p.action < 300
               and bool(buttons & (2 | 4 | 32)) and not dealt)
        self.dry_requests.append(dry)

        # P2 #12: align bc_onset with prev_sent_btns (consistent with btn_a_onset).
        bc_onset = bool(not reset_round and (buttons & 6) and not (prev_btns & 6))
        btn_a_onset = bool(not reset_round and (buttons & 1) and not (prev_btns & 1))
        card_cast_onset = bool(not reset_round and active_match and (buttons & 32) and not (prev_btns & 32))
        card_cycle_onset = bool(not reset_round and active_match and (buttons & 16) and not (prev_btns & 16))
        card_cast_unready = bool(card_cast_onset and not front_card_payable(a, prev.weather, prev_ext))

        unconfirmed = not dealt and p.hits == 0
        self_breaks = breaks(a, p)
        opp_breaks = breaks(b, q)

        # Fix action ranges: normal blockstun is 150..166; true crush is 143/145; BE is 220..226.
        self_blockstun = is_blockstun(p.action)
        opp_blockstun = is_blockstun(q.action)
        self_hitstun = is_in_hit_combo(p.action)
        self_guard_ep = bool(not reset_round and active_match and self_blockstun and not is_blockstun(a.action))
        self_clean_hit_ep = bool(not reset_round and active_match
                                 and is_hitstun_chaseable(p.action) and not is_in_hit_combo(a.action))
        self_guard_onset = bool(not reset_round and self_blockstun
                                and (not is_blockstun(a.action) or p_sp < a_sp)
                                and not self_breaks and p_sp >= 200)
        if self_guard_onset:
            self.guard_until = cur.seq + 40
        guard_counter = bool(dealt and cur.seq <= self.guard_until)
        if guard_counter:
            self.guard_until = -1

        opp_true_crush = bool(not reset_round and active_match and is_crushed(q.action) and not is_crushed(b.action))
        self_true_crush = bool(not reset_round and active_match and is_crushed(p.action) and not is_crushed(a.action))
        opp_be_onset = bool(not reset_round and active_match and is_border_escape(q.action) and not is_border_escape(b.action))
        self_be_onset = bool(not reset_round and active_match and is_border_escape(p.action) and not is_border_escape(a.action))
        opp_be_orb_breaks = opp_breaks if is_border_escape(q.action) else 0
        self_be_orb_breaks = self_breaks if is_border_escape(p.action) else 0

        # Guard-crush punish state machine (55f window after opp enters 143/145).
        crush_punish_first = False
        crush_punish_dmg_delta = 0
        crush_punish_closed = False
        crush_punish_total_dmg = 0
        crush_punish_close = False

        if opp_true_crush:
            if self.crush_combo_active:
                crush_punish_closed = True
                crush_punish_total_dmg = self.crush_dmg
                crush_punish_close = self.crush_close
            self.crush_until = cur.seq + 55
            self.crush_punished = False
            self.crush_combo_active = False
            self.crush_dmg = 0
            self.crush_close = (distance <= 350.0)
        elif self.crush_until >= 0 and active_match:
            if not self.crush_punished:
                if cur.seq <= self.crush_until and (dealt > 0 or is_hitstun_chaseable(q.action)):
                    crush_punish_first = True
                    self.crush_punished = True
                    self.crush_combo_active = True
                    crush_punish_dmg_delta = dealt
                    self.crush_dmg = dealt
                    crush_punish_close = self.crush_close
                    if result:
                        crush_punish_closed = True
                        crush_punish_total_dmg = self.crush_dmg
                        self.crush_combo_active = False
                        self.crush_until = -1
                elif cur.seq > self.crush_until or result:
                    self.crush_until = -1
            elif self.crush_combo_active:
                still_punishing = is_in_hit_combo(q.action) or (cur.seq <= self.crush_until and is_crushed(q.action))
                if still_punishing:
                    crush_punish_dmg_delta = dealt
                    self.crush_dmg += dealt
                if (not still_punishing) or result:
                    crush_punish_closed = True
                    crush_punish_total_dmg = self.crush_dmg
                    crush_punish_close = self.crush_close
                    self.crush_combo_active = False
                    self.crush_until = -1

        # Hit-opening & combo-conversion state machine (excludes 180/181/197..199 tech).
        opening_closed = False
        opening_dmg = 0
        opening_converted = False
        opening_2hit = False
        opp_hit_onset = bool(not reset_round and active_match
                             and is_hitstun_chaseable(q.action) and not is_in_hit_combo(b.action))
        if opp_hit_onset:
            if self.open_active:
                opening_closed = True
                opening_dmg = self.open_dmg
                opening_2hit = self.open_peak_hits >= 2
                opening_converted = opening_2hit or (opening_dmg >= 1000)
            self.open_active = True
            self.open_dmg = dealt
            self.open_peak_hits = max(p.hits, 1 if dealt > 0 else 0)
            if result:
                opening_closed = True
                opening_dmg = self.open_dmg
                opening_2hit = self.open_peak_hits >= 2
                opening_converted = opening_2hit or (opening_dmg >= 1000)
                self.open_active = False
        elif self.open_active and active_match:
            if is_in_hit_combo(q.action):
                self.open_dmg += dealt
                self.open_peak_hits = max(self.open_peak_hits, p.hits)
                if result:
                    opening_closed = True
                    opening_dmg = self.open_dmg
                    opening_2hit = self.open_peak_hits >= 2
                    opening_converted = opening_2hit or (opening_dmg >= 1000)
                    self.open_active = False
            else:
                opening_closed = True
                opening_dmg = self.open_dmg
                opening_2hit = self.open_peak_hits >= 2
                opening_converted = opening_2hit or (opening_dmg >= 1000)
                self.open_active = False

        cur_kx = p.kx if sent is None else sent[0]
        cur_ky = p.ky if sent is None else sent[1]
        cur_key = (cur_kx, cur_ky, buttons)
        dir_flip = bool(not reset_round and active_match and self.prev_sent_kx != 0 and cur_kx == -self.prev_sent_kx)
        key_change = bool(not reset_round and active_match and self.prev_sent_key is not None and cur_key != self.prev_sent_key)
        # Harmonized 350px far-whiff-A threshold (>=350 preserves test_phase8_v5 at 350px).
        far_whiff_a = bool(not reset_round and active_match and btn_a_onset and distance >= 350.0 and p.action < 200 and unconfirmed)
        spell_dealt = dealt if p.action >= 600 else 0

        if active_match and not reset_round:
            self.a_hold_run = (self.a_hold_run + 1) if (buttons & 1) else 0
            a_hold_gt10 = self.a_hold_run > 10
            self.prev_sent_kx = cur_kx
            self.prev_sent_btns = buttons
            self.prev_sent_key = cur_key
        else:
            self.a_hold_run = 0
            a_hold_gt10 = False

        audit = None
        misses = 0
        self.expensive_started = 0
        self.payment_age = None
        self.whiff_ages = ()
        if self.slot_accounting and (reset_round or not active_match):
            self.spells.clear()
            self.payer = None
        if active_match and not reset_round:
            if card_spent is None and self.slot_accounting:
                card_spent = 0
            if card_spent is None:
                # Fallback for older native frames without ExtV14.
                card_spent = max(0, sum(0 <= c < 65535 for c in a.cards)
                                 - sum(0 <= c < 65535 for c in p.cards))
            audit, misses = self._audit(a, b, p, q, dealt, result, opp_hit_onset,
                                        opening_closed, card_spent,
                                        time_up or getattr(cur, "match_state", 0) == 3 or bool(match_result))
            if self_be_onset and a.max_spirit < 1000:
                audit["audit_broken_be"] = 1
        return Event(
            p.action if onset else None, dealt, taken,
            distance > 450 and backing and not dealt, graze, counter, p.hits,
            closed, result, time_up, distance, hp, hp - opp_hp, p_sp,
            dry and sum(self.dry_requests) >= 3,
            self_breaks, opp_breaks, match_result, passive, active and intent != 0, active,
            dry_bc_onset=a_sp < 200 and unconfirmed and bc_onset,
            burn_empty=unconfirmed and p_sp < 200 <= a_sp and not opp_breaks,
            opp_cornered=q.x < 220 or q.x > 1060, opp_blockstun=opp_blockstun,
            hit_gain=max(0, p.hits - a.hits) if p.hits >= 2 else 0, combo_hits=combo_hits,
            btn_a=bool(buttons & 1), btn_bc=bool(buttons & 6), bc_onset=bc_onset,
            self_blockstun=self_blockstun, self_guard_onset=self_guard_onset,
            guard_counter=guard_counter, dir_flip=dir_flip, key_change=key_change,
            far_whiff_a=far_whiff_a, spell_dealt=spell_dealt,
            active_match=active_match, self_guard_ep=self_guard_ep,
            self_clean_hit_ep=self_clean_hit_ep, self_hitstun=self_hitstun,
            opp_true_crush=opp_true_crush, self_true_crush=self_true_crush,
            opp_be_onset=opp_be_onset, self_be_onset=self_be_onset,
            opp_be_orb_breaks=opp_be_orb_breaks, self_be_orb_breaks=self_be_orb_breaks,
            crush_punish_first=crush_punish_first,
            crush_punish_dmg_delta=crush_punish_dmg_delta,
            crush_punish_closed=crush_punish_closed,
            crush_punish_total_dmg=crush_punish_total_dmg,
            crush_punish_close=crush_punish_close,
            opening_closed=opening_closed, opening_dmg=opening_dmg,
            opening_converted=opening_converted, opening_2hit=opening_2hit,
            btn_a_onset=btn_a_onset, a_hold_gt10=a_hold_gt10,
            card_cast_onset=card_cast_onset, card_cast_unready=card_cast_unready,
            pre_max_spirit=a.max_spirit, expensive_spell_whiffs=misses, audit=audit,
            expensive_spell_casts=self.expensive_started, spell_payment_age=self.payment_age,
            spell_whiff_ages=self.whiff_ages,
            card_slots_spent=int(card_spent or 0) if self.slot_accounting and active_match and not reset_round else 0,
            card_cycle_onset=card_cycle_onset,
        )


class RLReward:
    """Per-side, per-round shaping; resource recovery and empty grazes never pay."""
    PROFILES = {
        "default": dict(taken_weight=1.25, opp_orb_bonus=.15, self_orb_penalty=.15,
                        perfect_bonus=.45, win_hp_bonus=.20, empty_fire_penalty=.0008, combo_cap=.20),
        "master":  dict(taken_weight=1.45, opp_orb_bonus=.04, self_orb_penalty=.15,
                        perfect_bonus=.65, win_hp_bonus=.30, empty_fire_penalty=.0020, combo_cap=.25),
        "perfect": dict(taken_weight=1.75, opp_orb_bonus=.04, self_orb_penalty=.18,
                        perfect_bonus=1.20, win_hp_bonus=.50, empty_fire_penalty=.0025, combo_cap=.30),
        "grandmaster": dict(taken_weight=2.00, opp_orb_bonus=.04, self_orb_penalty=.20,
                            perfect_bonus=1.60, win_hp_bonus=.65, empty_fire_penalty=.0040, combo_cap=.30),
        "human_sp": dict(taken_weight=1.15, opp_orb_bonus=.14, self_orb_penalty=.25,
                         perfect_bonus=.45, win_hp_bonus=.20, combo_cap=.55, empty_fire_penalty=.004,
                         dry_bc_penalty=.025, burn_empty_penalty=.015, graze_counter_bonus=.35,
                         close_dmg_bonus=.25, corner_dmg_bonus=.28, corner_guard_bonus=.003,
                         combo_hit_bonus=.006, ranged_raw_scale=.72),
        "anti_zoning": dict(taken_weight=1.10, opp_orb_bonus=.16, self_orb_penalty=.25,
                            perfect_bonus=.35, win_hp_bonus=.15, combo_cap=.55, empty_fire_penalty=.004,
                            dry_bc_penalty=.025, burn_empty_penalty=.015, graze_counter_bonus=.60,
                            close_dmg_bonus=.40, corner_dmg_bonus=.40, corner_guard_bonus=.004,
                            combo_hit_bonus=.008, ranged_raw_scale=.50),
        "human_v8": dict(taken_weight=1.30, opp_orb_bonus=.16, self_orb_penalty=.25,
                         perfect_bonus=.40, win_hp_bonus=.20, combo_cap=.60, empty_fire_penalty=.004,
                         dry_bc_penalty=.025, burn_empty_penalty=.015, graze_counter_bonus=.35,
                         close_dmg_bonus=.30, corner_dmg_bonus=.28, corner_guard_bonus=.003,
                         combo_hit_bonus=.008, ranged_raw_scale=.65,
                         guard_bonus=.008, guard_counter_bonus=.45, dir_flip_penalty=.0012,
                         key_change_penalty=.00015, far_whiff_a_penalty=.0025, spell_dmg_bonus=.25),
        "human_v8_rush": dict(taken_weight=1.25, opp_orb_bonus=.16, self_orb_penalty=.25,
                              perfect_bonus=.35, win_hp_bonus=.18, combo_cap=.60, empty_fire_penalty=.004,
                              dry_bc_penalty=.025, burn_empty_penalty=.015, graze_counter_bonus=.55,
                              close_dmg_bonus=.40, corner_dmg_bonus=.38, corner_guard_bonus=.004,
                              combo_hit_bonus=.009, ranged_raw_scale=.55,
                              guard_bonus=.007, guard_counter_bonus=.45, dir_flip_penalty=.0012,
                              key_change_penalty=.00015, far_whiff_a_penalty=.0025, spell_dmg_bonus=.25),
        "clean_v8": dict(clean_mode=True, taken_weight=1.05, opp_orb_bonus=.12, self_orb_penalty=.18,
                         perfect_bonus=.40, win_hp_bonus=.20, combo_cap=.30, empty_fire_penalty=0.),
        "clean_v9": dict(clean_v9_mode=True, taken_weight=1.25, perfect_bonus=.40, win_hp_bonus=.20,
                         combo_cap=.35, graze_counter_bonus=.25, guard_counter_bonus=.45,
                         opp_be_orb_bonus=.04, self_be_orb_penalty=.04,
                         opp_crush_bonus=.06, self_crush_penalty=.22,
                         crush_first_hit_bonus=.06, crush_dmg_bonus=.12, crush_dmg_mult=.50,
                         dry_bc_penalty=.010, empty_fire_penalty=.001, far_whiff_a_penalty=.0015,
                         a_hold_gt10_penalty=.004),
        # clean_v10 = clean_v9 re-balanced toward keeping HP. Recorded PPO games showed the clean_v9
        # policy does block when it is free (90%, like humans) but is almost never free: 73% of the
        # hits it takes land during its own attacks and 15% during dashes -- it trades. So: own HP
        # costs more (taken 1.25 -> 1.75), HP kept at the end of a won round is worth 3x, a clean block
        # earns a little, and being crushed is no longer punished like 3200 damage (the damage that
        # follows a crush is already paid through `taken`), which made blocking a liability.
        "clean_v10": dict(clean_v9_mode=True, taken_weight=1.75, perfect_bonus=.40, win_hp_bonus=.60,
                          combo_cap=.35, graze_counter_bonus=.25, guard_counter_bonus=.45,
                          opp_be_orb_bonus=.04, self_be_orb_penalty=.04,
                          opp_crush_bonus=.06, self_crush_penalty=.10,
                          crush_first_hit_bonus=.06, crush_dmg_bonus=.12, crush_dmg_mult=.50,
                          dry_bc_penalty=.010, empty_fire_penalty=.001, far_whiff_a_penalty=.0015,
                          a_hold_gt10_penalty=.004, guard_bonus=.006),
        # minimal_v1 = the outcome and nothing else: round result, match result, and the HP exchange
        # with dealt and taken weighted the same. No multipliers (counter hits, combos, repeats), no
        # bonus for HP kept or for blocking, no orb/crush terms, no habit penalties, no passivity tax.
        # Bad habits are left to the KL anchor on the imitation model and are only counted.
        "minimal_v14_spirit": dict(minimal_mode=True, spirit_economy=True, taken_weight=1.0,
                                   perfect_bonus=0., win_hp_bonus=0., empty_fire_penalty=0., combo_cap=0.),
        "minimal_v1": dict(minimal_mode=True, taken_weight=1.0, perfect_bonus=0., win_hp_bonus=0.,
                           empty_fire_penalty=0., combo_cap=0.),
        # The same and nothing more, except that HP lost weighs more than HP taken off the opponent.
        # Against people the symmetric version stopped turtling but traded hits freely (it attacked
        # into every reversal); this is the one knob that prices being hit, not a new term.
        "minimal_t125": dict(minimal_mode=True, taken_weight=1.25, perfect_bonus=0., win_hp_bonus=0.,
                             empty_fire_penalty=0., combo_cap=0.),
        "minimal_t150": dict(minimal_mode=True, taken_weight=1.5, perfect_bonus=0., win_hp_bonus=0.,
                             empty_fire_penalty=0., combo_cap=0.),
    }

    def __init__(self, *, taken_weight=1.25, opp_orb_bonus=.15, self_orb_penalty=.15,
                 perfect_bonus=.45, win_hp_bonus=.20, empty_fire_penalty=.0008, combo_cap=.20,
                 aggression=1., dry_bc_penalty=0., burn_empty_penalty=0., graze_counter_bonus=0.,
                 close_dmg_bonus=0., corner_dmg_bonus=0., corner_guard_bonus=0., combo_hit_bonus=0.,
                 ranged_raw_scale=1., guard_bonus=0., guard_counter_bonus=0., dir_flip_penalty=0.,
                 key_change_penalty=0., far_whiff_a_penalty=0., spell_dmg_bonus=0.,
                 clean_mode=False, clean_v9_mode=False, minimal_mode=False,
                 opp_be_orb_bonus=0., self_be_orb_penalty=0.,
                 opp_crush_bonus=0., self_crush_penalty=0.,
                 crush_first_hit_bonus=0., crush_dmg_bonus=0., crush_dmg_mult=0.,
                 a_hold_gt10_penalty=0., spirit_economy=False, full_be_cost=0.):
        if not isfinite(aggression) or aggression <= 0:
            raise ValueError("positive finite aggression required")
        self.clean_mode = bool(clean_mode)
        self.clean_v9_mode = bool(clean_v9_mode)
        self.minimal_mode = bool(minimal_mode)
        self.spirit_economy = bool(spirit_economy)
        self.full_be_cost = full_be_cost
        if spirit_economy and (not minimal_mode or taken_weight != 1.):
            raise ValueError("minimal_v14_spirit requires taken_weight=1")
        self.aggression = aggression
        self.dry_bc_penalty = dry_bc_penalty
        self.burn_empty_penalty = burn_empty_penalty
        self.graze_counter_bonus = graze_counter_bonus
        self.close_dmg_bonus = close_dmg_bonus
        self.corner_dmg_bonus = corner_dmg_bonus
        self.corner_guard_bonus = corner_guard_bonus
        self.combo_hit_bonus = combo_hit_bonus
        self.ranged_raw_scale = ranged_raw_scale
        self.guard_bonus = guard_bonus
        self.guard_counter_bonus = guard_counter_bonus
        self.dir_flip_penalty = dir_flip_penalty
        self.key_change_penalty = key_change_penalty
        self.far_whiff_a_penalty = far_whiff_a_penalty
        self.spell_dmg_bonus = spell_dmg_bonus
        self.opp_be_orb_bonus = opp_be_orb_bonus
        self.self_be_orb_penalty = self_be_orb_penalty
        self.opp_crush_bonus = opp_crush_bonus
        self.self_crush_penalty = self_crush_penalty
        self.crush_first_hit_bonus = crush_first_hit_bonus
        self.crush_dmg_bonus = crush_dmg_bonus
        self.crush_dmg_mult = crush_dmg_mult
        self.a_hold_gt10_penalty = a_hold_gt10_penalty
        self.effective_taken_weight = (
            taken_weight if (self.clean_mode or self.clean_v9_mode or self.minimal_mode)
            else taken_weight / aggression ** (.20 if guard_bonus else .30)
        )
        self.pressure_shaping = False if (self.clean_mode or self.clean_v9_mode or self.minimal_mode) else any((
            dry_bc_penalty, burn_empty_penalty, graze_counter_bonus,
            close_dmg_bonus, corner_dmg_bonus, corner_guard_bonus,
            combo_hit_bonus, ranged_raw_scale != 1., guard_bonus,
            guard_counter_bonus, dir_flip_penalty, key_change_penalty,
            far_whiff_a_penalty, spell_dmg_bonus,
        ))
        self.recent = deque(maxlen=12)
        self.passive = 0
        self._crush_paid_dmg = 0
        self.taken_weight = taken_weight
        self.opp_orb_bonus = opp_orb_bonus
        self.self_orb_penalty = self_orb_penalty
        self.perfect_bonus = perfect_bonus
        self.win_hp_bonus = win_hp_bonus
        self.empty_fire_penalty = empty_fire_penalty
        self.combo_cap = combo_cap

    @classmethod
    def factory(cls, profile="default", aggression=1., *, spirit_revision=1):
        # Revision 1 is the historical unversioned trial. The V14.1 release
        # explicitly pins v2 so replaying an earlier recipe never changes cost.
        if type(spirit_revision) is not int or spirit_revision not in (1, 2, 3) or (spirit_revision >= 2 and profile != "minimal_v14_spirit"):
            raise ValueError("invalid spirit economy revision")
        cfg = cls.PROFILES[profile]
        if profile == "minimal_v14_spirit":
            cfg = dict(cfg, full_be_cost=.015 if spirit_revision == 1 else 0.)
        def make():
            reward = cls(**cfg, aggression=aggression)
            reward.spirit_revision = spirit_revision
            return reward
        return make

    def __call__(self, e):
        if self.minimal_mode:
            if not e.active_match and not e.result and not e.match_result:
                return 0.0
            base = e.result + .5 * e.match_result + .55 * (e.dealt - self.effective_taken_weight * e.taken) / 10000
            if not self.spirit_economy:
                return base
            first = int(e.self_be_orb_breaks > 0 and e.pre_max_spirit >= 1000)
            return (base - self.full_be_cost * first - .045 * (e.self_be_orb_breaks - first)
                    - .04 * e.self_true_crush - SPELL_WHIFF_COST * e.expensive_spell_whiffs)
        if self.clean_v9_mode:
            if not e.active_match and not e.result and not e.match_result:
                return 0.0
            if e.move is not None:
                self.recent.append(e.move)
            repeat = self.recent.count(self.recent[-1]) - 1 if self.recent else 0
            if e.opp_true_crush:
                self._crush_paid_dmg = 0
            crush_dmg_reward = 0.0
            if e.crush_punish_dmg_delta > 0:
                old_cap = min(2000, self._crush_paid_dmg)
                self._crush_paid_dmg += e.crush_punish_dmg_delta
                new_cap = min(2000, self._crush_paid_dmg)
                crush_dmg_reward = self.crush_dmg_bonus * (new_cap - old_cap) / 2000.0
            mult = (
                1.0
                + self.graze_counter_bonus * bool(e.counter)
                + self.guard_counter_bonus * bool(e.guard_counter)
                + self.crush_dmg_mult * bool(e.crush_punish_dmg_delta > 0)
                + min(self.combo_cap, .03 * max(0, e.hits - 1))
            ) / (1.0 + .35 * repeat)
            self.passive = self.passive + 1 if (e.passive or e.retreat) else 0
            return (
                e.result + .5 * e.match_result
                + (e.result == 1) * (self.perfect_bonus * (e.hp == 10000) + self.win_hp_bonus * e.hp / 10000)
                + .55 * (e.dealt * mult - self.effective_taken_weight * e.taken) / 10000
                + self.opp_be_orb_bonus * e.opp_be_orb_breaks
                - self.self_be_orb_penalty * e.self_be_orb_breaks
                + self.opp_crush_bonus * e.opp_true_crush
                - self.self_crush_penalty * e.self_true_crush
                + self.crush_first_hit_bonus * e.crush_punish_first
                + crush_dmg_reward
                - self.dry_bc_penalty * e.dry_bc_onset
                - self.empty_fire_penalty * e.empty_fire
                - self.far_whiff_a_penalty * e.far_whiff_a
                - self.a_hold_gt10_penalty * e.a_hold_gt10
                + self.guard_bonus * e.self_guard_onset
                - .0002 * (self.passive >= 30)
            )
        if e.move is not None:
            self.recent.append(e.move)
        repeat = self.recent.count(self.recent[-1]) - 1 if self.recent else 0
        if self.clean_mode:
            mult = (1.0 + .15 * bool(e.counter) + .20 * bool(e.guard_counter)
                    + min(self.combo_cap, .03 * max(0, e.hits - 1))) / (1.0 + .35 * repeat)
            self.passive = self.passive + 1 if e.passive or e.retreat else 0
            return (e.result + .5 * e.match_result
                    + (e.result == 1) * (self.perfect_bonus * (e.hp == 10000) + self.win_hp_bonus * e.hp / 10000)
                    + .55 * (e.dealt * mult - self.effective_taken_weight * e.taken) / 10000
                    + self.opp_orb_bonus * e.opp_orb_breaks - self.self_orb_penalty * e.self_orb_breaks
                    - .0002 * (self.passive >= 30))
        multiplier = (1 + .15 * bool(e.counter) + min(self.combo_cap, .04 * max(0, e.hits - 1))) / (1 + .4 * repeat)
        if self.pressure_shaping:
            aggr = self.aggression
            multiplier += aggr * (self.close_dmg_bonus * (e.distance < 250)
                                  + self.corner_dmg_bonus * (e.opp_cornered and e.distance < 280)
                                  + self.graze_counter_bonus * e.counter)
            multiplier += (self.guard_counter_bonus * e.guard_counter
                           + self.spell_dmg_bonus * (e.spell_dealt > 0))
            if e.distance >= 400 and e.hits <= 1:
                multiplier *= self.ranged_raw_scale
        self.passive = self.passive + 1 if e.passive or e.retreat else 0
        reward = (e.result + .5 * e.match_result
                  + (e.result == 1) * (self.perfect_bonus * (e.hp == 10000) + self.win_hp_bonus * e.hp / 10000)
                  + .55 * (e.dealt * multiplier - self.effective_taken_weight * e.taken) / 10000
                  + self.opp_orb_bonus * e.opp_orb_breaks - self.self_orb_penalty * e.self_orb_breaks
                  - self.empty_fire_penalty * e.empty_fire - .0003 * (e.move is not None and repeat >= 3)
                  - .0002 * (self.passive >= 30))
        if not self.pressure_shaping:
            return reward
        pressure = e.opp_cornered and e.distance < 260 and e.opp_blockstun and (
            e.move is not None or e.opp_orb_breaks or e.btn_a)
        return (reward
                + self.combo_hit_bonus * aggr * min(e.hit_gain, 3) * (e.hits >= 2 and e.dealt > 0)
                + self.corner_guard_bonus * aggr * bool(pressure)
                + self.guard_bonus * e.self_guard_onset
                - self.dir_flip_penalty * e.dir_flip
                - self.key_change_penalty * e.key_change
                - self.far_whiff_a_penalty * e.far_whiff_a
                - self.dry_bc_penalty * e.dry_bc_onset - self.burn_empty_penalty * e.burn_empty)


class Reward:
    def __init__(self):
        self.recent = deque(maxlen=9)
        self.passive = 0

    def __call__(self, e):
        if e.move is not None:
            self.recent.append(e.move)
        repeat = self.recent.count(self.recent[-1]) - 1 if self.recent else 0
        self.passive = self.passive + 1 if e.retreat else 0
        multiplier = (1 + .12 * bool(e.counter) + .03 * min(max(e.hits - 1, 0), 5)) / (1 + .3 * repeat)
        return (float(e.result) + .18 * (e.dealt * multiplier - e.taken) / 10000
                - .0001 * bool(e.move is not None and repeat >= 3)
                - .0001 * (self.passive >= 20) - .1 * e.time_up)
