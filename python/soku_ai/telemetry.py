import math
from collections import Counter
from math import log2


MELEE_CHARS: frozenset[int] = frozenset({5, 6, 9, 17})   # youmu, remilia, suika, meiling
ZONER_CHARS: frozenset[int] = frozenset({3, 4, 8})       # alice, patchouli, yukari


# Raw, additive audit fields. Keep rates out of both BO3 reducers.
AUDIT_FIELDS = ("audit_broken_be", "audit_broken", "audit_wrong", "audit_skills",
                "audit_lim100", "audit_spells", "audit_spell_hits", "audit_combo_spells",
                "audit_combo_hits", "audit_block_spells", "audit_aaaa", "audit_aaaa_skill",
                "audit_corner_aaaa", "audit_corner_land")


def audit_report(counts):
    """Ratios of pooled counts; an empty window reports 0 with denominator exposed."""
    def rate(num, den):
        return counts.get(num, 0) / max(1, counts.get(den, 0))

    return dict(
        be_per_round=rate("self_border_escapes", "rounds"),
        be_while_broken_share=rate("audit_broken_be", "self_border_escapes"),
        broken_orb_time_share=rate("audit_broken", "frames"),
        wrong_block_share=rate("audit_wrong", "guard_frames"),
        true_crush_per_round=rate("self_true_crushes", "rounds"),
        skill_per_round=rate("audit_skills", "rounds"),
        lim100_rate=rate("audit_lim100", "hit_openings"),
        attack_spell_hit_rate=rate("audit_spell_hits", "audit_spells"),
        combo_cancel_spell_hit_rate=rate("audit_combo_hits", "audit_combo_spells"),
        blk_cancel_spell_count=counts.get("audit_block_spells", 0),
        aaaa_skill_cancel_rate=rate("audit_aaaa_skill", "audit_aaaa"),
        corner_aaaa_land_rate=rate("audit_corner_land", "audit_corner_aaaa"),
    )


class Metrics:
    def __init__(self):
        self.moves = Counter()
        for key in AUDIT_FIELDS:
            setattr(self, key, 0)
        self.frames = self.rounds = self.timeups = 0
        self.distance = self.grazes = self.counters = self.combo_damage = self.combos = 0
        self.empty = self.self_breaks = self.opp_breaks = self.perfect = self.wins = self.win_hp = 0
        self.triggers = self.decisions = self.hp_diff = self.finished = 0
        self.max_combo_damage = self.max_combo_hits = 0
        self.btn_a = self.btn_bc = self.bc_onsets = self.dry_bc_onsets = 0
        self.corner_frames = self.corner_close_frames = 0
        self.dmg_close = self.dmg_ranged = self.dmg_total = self.dmg_spell = 0
        self.guard_frames = self.self_guards = self.guard_counters = 0
        self.dir_flips = self.key_changes = self.far_whiff_a = 0
        # Phase 9 (v8) real-skill & anti-gaming telemetry counters
        self.self_guard_eps = self.self_clean_hit_eps = self.self_hitstun_frames = 0
        self.opp_true_crushes = self.self_true_crushes = 0
        self.opp_border_escapes = self.self_border_escapes = 0
        self.crush_hits = self.crush_combos_800 = self.crush_punish_dmg_sum = 0
        self.crush_close_total = self.crush_close_hits = 0
        self.hit_openings = self.openings_converted = self.openings_2hit = self.opening_dmg_sum = 0
        self.btn_a_onsets = self.a_hold_gt10_frames = 0
        self.card_cast_onsets = self.card_cast_unready = self.card_cycle_onsets = 0
        self.passive_frames = 0

    def add(self, e):
        # Round/result bookkeeping always runs (even on late score ticks after KO).
        if e.result:
            self.finished += 1
            self.hp_diff += e.hp_diff
            if e.result == 1:
                self.wins += 1
                self.perfect += e.hp == 10000
                self.win_hp += e.hp
        self.rounds += bool(e.result or e.time_up)
        self.timeups += e.time_up

        # P0 #3: Mask dead post-KO / fade-in frames from gameplay telemetry.
        if not getattr(e, "active_match", True):
            return

        self.frames += 1
        audit = getattr(e, "audit", None)
        if audit:
            for key, count in audit.items():
                setattr(self, key, getattr(self, key) + count)
        self.distance += e.distance
        self.max_combo_damage = max(self.max_combo_damage, e.combo_end)
        self.max_combo_hits = max(self.max_combo_hits, e.combo_hits)
        self.btn_a += e.btn_a
        self.btn_bc += e.btn_bc
        self.bc_onsets += e.bc_onset
        self.dry_bc_onsets += e.dry_bc_onset
        self.corner_frames += e.opp_cornered
        self.corner_close_frames += e.opp_cornered and e.distance < 260
        self.dmg_close += e.dealt * (e.distance < 250)
        self.dmg_ranged += e.dealt * (e.distance >= 400)
        self.dmg_total += e.dealt
        self.dmg_spell += e.spell_dealt
        self.guard_frames += e.self_blockstun
        self.self_guards += e.self_guard_onset
        self.guard_counters += e.guard_counter
        self.dir_flips += e.dir_flip
        self.key_changes += e.key_change
        self.far_whiff_a += e.far_whiff_a
        self.empty += e.spirit < 200
        self.self_breaks += e.self_orb_breaks
        self.opp_breaks += e.opp_orb_breaks
        self.triggers += e.macro_trigger
        self.decisions += e.active_decision
        if e.move is not None:
            self.moves[e.move] += 1
        self.grazes += e.graze
        self.counters += e.counter
        if e.combo_end:
            self.combos += 1
            self.combo_damage += e.combo_end

        # Phase 9 real-skill counters
        self.self_guard_eps += int(getattr(e, "self_guard_ep", False))
        self.self_clean_hit_eps += int(getattr(e, "self_clean_hit_ep", False))
        self.self_hitstun_frames += int(getattr(e, "self_hitstun", False))
        if getattr(e, "opp_true_crush", False):
            self.opp_true_crushes += 1
            if e.distance <= 350.0:
                self.crush_close_total += 1
        self.self_true_crushes += int(getattr(e, "self_true_crush", False))
        self.opp_border_escapes += int(getattr(e, "opp_be_onset", False))
        self.self_border_escapes += int(getattr(e, "self_be_onset", False))
        if getattr(e, "crush_punish_first", False):
            self.crush_hits += 1
            if getattr(e, "crush_punish_close", False):
                self.crush_close_hits += 1
        if getattr(e, "crush_punish_closed", False):
            dmg = int(getattr(e, "crush_punish_total_dmg", 0))
            self.crush_punish_dmg_sum += dmg
            if dmg >= 800:
                self.crush_combos_800 += 1
        if getattr(e, "opening_closed", False):
            self.hit_openings += 1
            self.opening_dmg_sum += int(getattr(e, "opening_dmg", 0))
            self.openings_converted += int(getattr(e, "opening_converted", False))
            self.openings_2hit += int(getattr(e, "opening_2hit", False))
        self.btn_a_onsets += int(getattr(e, "btn_a_onset", False))
        self.a_hold_gt10_frames += int(getattr(e, "a_hold_gt10", False))
        self.card_cast_onsets += int(getattr(e, "card_cast_onset", False))
        self.card_cast_unready += int(getattr(e, "card_cast_unready", False))
        self.card_cycle_onsets += int(getattr(e, "card_cycle_onset", False))
        self.passive_frames += int(e.passive)

    def merge(self, other):
        for key, value in vars(other).items():
            if key == "moves":
                self.moves.update(value)
            elif key in ("max_combo_damage", "max_combo_hits"):
                setattr(self, key, max(getattr(self, key), value))
            else:
                setattr(self, key, getattr(self, key) + value)

    def report(self, *, extended=False):
        n = sum(self.moves.values())
        base = dict(
            entropy=-sum(v / n * log2(v / n) for v in self.moves.values()),
            top3=sum(v for _, v in self.moves.most_common(3)) / max(1, n),
            distance=self.distance / max(1, self.frames),
            time_up=self.timeups / self.rounds if self.rounds else None,
            graze_counter=self.counters / self.grazes if self.grazes else None,
            combo_damage=self.combo_damage / self.combos if self.combos else None,
        )
        # Legacy consumers compare the exact 6-key base report schema.
        if not extended:
            return base
        mins = max(1.0 / 60.0, self.frames / 3600.0)
        secs = max(1.0 / 60.0, self.frames / 60.0)
        def_int = self.self_guard_eps + self.self_clean_hit_eps
        return dict(
            **base, **audit_report(vars(self)),
            max_combo_damage=self.max_combo_damage,
            max_combo_hits=self.max_combo_hits,
            bc_to_a_ratio=self.btn_bc / max(1, self.btn_a),
            dry_bc_rate=self.dry_bc_onsets / max(1, self.bc_onsets),
            corner_close_rate=self.corner_close_frames / max(1, self.corner_frames),
            ranged_dmg_share=self.dmg_ranged / max(1, self.dmg_total),
            empty_spirit_rate=self.empty / max(1, self.frames),
            self_orb_breaks=self.self_breaks,
            opp_orb_breaks=self.opp_breaks,
            perfect_rounds=self.perfect,
            avg_win_hp=self.win_hp / self.wins if self.wins else None,
            macro_trigger_rate=self.triggers / max(1, self.decisions),
            round_win_rate=self.wins / self.finished if self.finished else None,
            perfect_rate=self.perfect / self.finished if self.finished else None,
            avg_hp_diff=self.hp_diff / self.finished if self.finished else None,
            guard_rate=self.guard_frames / max(1, self.frames),
            self_guards=self.self_guards,
            guard_counters=self.guard_counters,
            dir_flips_per_sec=self.dir_flips / secs,
            key_changes_per_sec=self.key_changes / secs,
            far_whiff_a=self.far_whiff_a,
            spell_dmg_share=self.dmg_spell / max(1, self.dmg_total),
            # Phase 9 real-skill metrics
            self_guard_eps=self.self_guard_eps,
            self_clean_hit_eps=self.self_clean_hit_eps,
            defensive_interactions=def_int,
            block_vs_hit_ratio=(self.self_guard_eps / def_int) if def_int >= 5 else None,
            guard_frame_share=self.guard_frames / max(1, self.guard_frames + self.self_hitstun_frames),
            opp_true_crushes=self.opp_true_crushes,
            self_true_crushes=self.self_true_crushes,
            self_crushes_per_round=self.self_true_crushes / max(1, self.rounds),
            rounds_played=self.rounds,
            opp_border_escapes=self.opp_border_escapes,
            self_border_escapes=self.self_border_escapes,
            guard_crush_hit_rate=(self.crush_hits / self.opp_true_crushes) if self.opp_true_crushes else None,
            guard_crush_combo_rate=(self.crush_combos_800 / self.opp_true_crushes) if self.opp_true_crushes else None,
            close_crush_hit_rate=(self.crush_close_hits / self.crush_close_total) if self.crush_close_total else None,
            avg_crush_punish_dmg=(self.crush_punish_dmg_sum / self.crush_hits) if self.crush_hits else None,
            hit_openings=self.hit_openings,
            combo_conversion_rate=(self.openings_converted / self.hit_openings) if self.hit_openings else None,
            combo_2hit_rate=(self.openings_2hit / self.hit_openings) if self.hit_openings else None,
            avg_opening_dmg=(self.opening_dmg_sum / self.hit_openings) if self.hit_openings else None,
            btn_a_onsets=self.btn_a_onsets,
            far_whiff_a_per_min=self.far_whiff_a / mins,
            far_whiff_a_share=self.far_whiff_a / max(1, self.btn_a_onsets),
            a_hold_gt10f_rate=self.a_hold_gt10_frames / max(1, self.btn_a),
            card_cast_per_min=self.card_cast_onsets / mins,
            card_cycle_per_min=self.card_cycle_onsets / mins,
            unready_cast_rate=self.card_cast_unready / max(1, self.card_cast_onsets),
            passive_rate=self.passive_frames / max(1, self.frames),
        )


def hold_max_bucket_share(hold_hist) -> float | None:
    if not hold_hist:
        return None
    total = sum(hold_hist)
    return (max(hold_hist) / total) if total > 0 else None


SCORE_LCB_Z = 1.64


def wilson_lcb(wins: float, n: float, z: float = SCORE_LCB_Z) -> float:
    """One-sided Wilson lower confidence bound of a win rate (0.0 when n == 0)."""
    n = float(n)
    if n <= 0:
        return 0.0
    p = min(1.0, max(0.0, float(wins) / n))
    z2 = z * z
    centre = p + z2 / (2.0 * n)
    margin = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return max(0.0, (centre - margin) / (1.0 + z2 / n))


def _rep_win_lcb(rep: dict | None, z: float | None) -> float:
    """Win rate of a suite report, shrunk to its Wilson LCB when the match count is known."""
    if not rep:
        return 0.0
    wr = float(rep.get("bo3_win_rate", 0.0))
    if z is None or z <= 0:
        return wr
    n = rep.get("total")
    if n is None:
        return wr
    wins = rep.get("bo3_wins")
    if wins is None:
        wins = wr * float(n)
    return wilson_lcb(float(wins), float(n), z)


def compute_composite_score(neural_rep: dict | None, com_rep: dict | None, *, lcb_z: float | None = SCORE_LCB_Z) -> float:
    """Balanced composite ranking score (used ONLY among gate-passing candidates).

    Win rates enter as one-sided Wilson lower bounds (z=1.64) so a lucky 8/8 on a tiny
    suite cannot outrank a steadier candidate; pass lcb_z=None for the raw point estimate.
    """
    wr_n = _rep_win_lcb(neural_rep, lcb_z)
    wr_c = _rep_win_lcb(com_rep, lcb_z)
    hp_n = float(neural_rep.get("avg_hp_diff") or 0.0) if neural_rep else 0.0
    hp_c = float(com_rep.get("avg_hp_diff") or 0.0) if com_rep else 0.0
    # HP margin = (my HP - opponent HP) at round end, averaged over rounds, per suite in [-1, 1]. It is
    # the part of the score that still moves once the win rate is saturated (12/12, 6/6): a model that
    # wins while eating hits keeps less HP. The old formula summed both suites and clipped at 1, so it
    # pinned at the cap exactly when it was needed to tell winners apart.
    clip = lambda v: max(-1.0, min(1.0, v / 10000.0))
    if neural_rep and com_rep:
        return 0.40 * wr_n + 0.25 * wr_c + 0.35 * 0.5 * (clip(hp_n) + clip(hp_c))
    rep = neural_rep or com_rep or {}
    wr = _rep_win_lcb(rep, lcb_z)
    return 0.70 * wr + 0.30 * clip(float(rep.get("avg_hp_diff") or 0.0))


def _combine_suite_reports(neural_rep: dict | None, com_rep: dict | None) -> dict:
    """Frame-weighted merge of key telemetry fields when combined_rep is not passed directly."""
    reps = [r for r in (neural_rep, com_rep) if r]
    if len(reps) == 1:
        return dict(reps[0])
    if not reps:
        return {}
    f_tot = sum(max(1, int(r.get("frames", 0))) for r in reps)
    wavg = lambda k, default=0.0: sum(float(r.get(k) or 0.0) * max(1, int(r.get("frames", 0))) for r in reps) / f_tot
    g_eps = sum(int(r.get("self_guard_eps", 0)) for r in reps)
    h_eps = sum(int(r.get("self_clean_hit_eps", 0)) for r in reps)
    def_int = g_eps + h_eps
    crushes = sum(int(r.get("opp_true_crushes", 0)) for r in reps)
    self_crushes = sum(int(r.get("self_true_crushes", 0)) for r in reps)
    rounds = sum(int(r.get("rounds", 0)) for r in reps)
    openings = sum(int(r.get("hit_openings", 0)) for r in reps)
    conv_est = sum(float(r.get("combo_conversion_rate") or 0.0) * int(r.get("hit_openings", 0)) for r in reps)
    odmg_est = sum(float(r.get("avg_opening_dmg") or 0.0) * int(r.get("hit_openings", 0)) for r in reps)
    chits_est = sum(float(r.get("guard_crush_hit_rate") or 0.0) * int(r.get("opp_true_crushes", 0)) for r in reps)
    ccmb_est = sum(float(r.get("guard_crush_combo_rate") or 0.0) * int(r.get("opp_true_crushes", 0)) for r in reps)
    a_onsets = sum(int(r.get("btn_a_onsets", 0)) for r in reps)
    far_a = sum(int(r.get("far_whiff_a", 0)) for r in reps)
    return dict(
        frames=f_tot,
        rounds=rounds,
        guard_rate=wavg("guard_rate"),
        defensive_interactions=def_int,
        block_vs_hit_ratio=(g_eps / def_int) if def_int >= 5 else None,
        passive_rate=wavg("passive_rate"),
        self_crushes_per_round=self_crushes / max(1, rounds),
        entropy=wavg("entropy"),
        top3=wavg("top3"),
        key_changes_per_sec=wavg("key_changes_per_sec"),
        dir_flips_per_sec=wavg("dir_flips_per_sec"),
        far_whiff_a_per_min=far_a / max(1.0 / 60.0, f_tot / 3600.0),
        far_whiff_a_share=far_a / max(1, a_onsets),
        a_hold_gt10f_rate=wavg("a_hold_gt10f_rate"),
        distance=wavg("distance"),
        bc_to_a_ratio=wavg("bc_to_a_ratio"),
        hit_openings=openings,
        combo_conversion_rate=(conv_est / openings) if openings else None,
        avg_opening_dmg=(odmg_est / openings) if openings else None,
        card_cast_per_min=wavg("card_cast_per_min"),
        card_cycle_per_min=wavg("card_cycle_per_min"),
        opp_true_crushes=crushes,
        guard_crush_hit_rate=(chits_est / crushes) if crushes else None,
        guard_crush_combo_rate=(ccmb_est / crushes) if crushes else None,
    )


# Human reference (median, low, high) measured on the replay corpus; shown next to model values.
HUMAN_REFERENCE = {
    "guard_rate": (0.071, 0.048, 0.093),
    "block_vs_hit_ratio": (0.57, 0.44, 0.74),
    "guard_crush_hit_rate": (0.803, None, None),
    "guard_crush_combo_rate": (0.62, 0.55, 0.70),
    "combo_conversion_rate": (0.646, None, None),
    "far_whiff_a_per_min": (0.20, None, None),
    "key_changes_per_sec": (7.6, 6.0, 16.0),
    "dir_flips_per_sec": (0.18, None, None),
    "card_cast_per_min": (3.3, 2.0, 4.6),
    "card_cycle_per_min": (4.8, None, None),
}
_GAP_SAMPLE = {
    "guard_crush_hit_rate": "opp_true_crushes", "guard_crush_combo_rate": "opp_true_crushes",
    "combo_conversion_rate": "hit_openings", "block_vs_hit_ratio": "defensive_interactions",
}


def human_gap_report(comb: dict) -> list[dict]:
    """Model value next to the human reference for the behaviour metrics that have one. `n` is the
    event count behind small-sample rates (None = measured over all frames of the suite)."""
    out = []
    for key, (mid, lo, hi) in HUMAN_REFERENCE.items():
        val = comb.get(key)
        if val is None:
            continue
        n_key = _GAP_SAMPLE.get(key)
        out.append(dict(
            metric=key, value=float(val), human=mid, human_low=lo, human_high=hi,
            ratio=(float(val) / mid) if mid else None,
            n=int(comb.get(n_key, 0)) if n_key else None,
        ))
    return out


def probe_collapse_findings(probe_rep) -> list[tuple[str, str]]:
    """Collapse-level offline probe failures only (shared by the PPO best gate and the BC gate)."""
    out: list[tuple[str, str]] = []
    if not probe_rep:
        return out
    tb = probe_rep.get("threat_block") or {}
    if tb.get("n", 0) >= 20 and tb.get("p_clean_block", 1.0) < 0.12:
        out.append(("PROBE_NO_BLOCK", f"probe.threat_p_clean={tb.get('p_clean_block'):.3f} < 0.12"))
    sw = probe_rep.get("state_swap") or {}
    dc = probe_rep.get("dir_change") or {}
    if sw.get("n", 0) >= 40:
        # Wide on purpose. Humans keep their direction on ~3/4 of frames, so "same as the previous
        # direction" only signals a screen-blind network near the v7 failure (0.95), not at 0.7.
        blind = [
            ("same_action_rate", sw.get("same_action_rate", 0.0), ">", 0.80),
            ("stay_on_diff", sw.get("stay_on_diff", 0.0), ">", 0.65),
            ("to_new_4f", sw.get("to_new_4f", 1.0) if sw.get("to_new_4f") is not None else 1.0, "<", 0.45),
            ("tv_dir", sw.get("tv_dir", 1.0), "<", 0.12),
            ("screen_vs_memory_ratio",
             sw.get("screen_vs_memory_ratio", 9.0) if sw.get("screen_vs_memory_ratio") is not None else 9.0, "<", 0.75),
            ("copy_prev_dir_all", sw.get("copy_prev_dir_all", 0.0), ">", 0.88),
        ]
        if dc.get("n", 0) >= 40:
            blind.append(("copy_prev_prob_chg", dc.get("copy_prev_prob_chg", 0.0), ">", 0.70))
        for name, val, op, thr in blind:
            if (val > thr) if op == ">" else (val < thr):
                out.append(("SCREEN_BLIND", f"probe.{name}={float(val):.3f} {op} {thr}"))
                break
    return out


def collapse_findings(comb, com_rep=None, probe_rep=None, *, hold_hist=None, entropy_hold=None,
                      include_com=False, role=None) -> list[tuple[str, str]]:
    """The only hard failures: (alarm_class, detail) for degenerate policies. Shared by the best gate
    (blocks promotion) and `check_val_alarms` (two in a row abort training), so they cannot drift."""
    out: list[tuple[str, str]] = []
    def_int = int(comb.get("defensive_interactions", 0))
    bvh = comb.get("block_vs_hit_ratio")
    grd = float(comb.get("guard_rate", 0.0))
    if grd < 0.010:
        out.append(("GUARD_COLLAPSE", f"guard_rate={grd:.4f} < 0.010"))
    elif def_int >= 15 and (bvh is None or bvh < 0.15):
        out.append(("GUARD_COLLAPSE", f"block_vs_hit_ratio={bvh} < 0.15 (n={def_int})"))
    scpr = float(comb.get("self_crushes_per_round", 0.0))
    if role is not None:
        # role-aware TURTLE (see turtle_rule): pooled crushes per round over >= 5 rounds, passive play
        passive = float(comb.get("passive_rate", 0.0))
        if role == "main_exploiter":
            if passive > 0.50:
                out.append(("TURTLE_COLLAPSE", f"passive_rate={passive:.3f} > 0.50"))
        else:
            rounds = comb.get("rounds_played", comb.get("rounds"))
            crush = (float(comb.get("self_true_crushes", 0)) / max(5, float(rounds))) if rounds is not None else scpr
            if grd > 0.30:
                out.append(("TURTLE_COLLAPSE", f"guard_rate={grd:.4f} > 0.30"))
            elif passive > 0.45:
                out.append(("TURTLE_COLLAPSE", f"passive_rate={passive:.3f} > 0.45"))
            elif crush > 0.80 and grd >= 0.20:
                out.append(("TURTLE_COLLAPSE", f"guard crushes per round={crush:.2f} > 0.80 (pooled)"))
    elif grd > 0.24:
        out.append(("TURTLE_COLLAPSE", f"guard_rate={grd:.4f} > 0.24"))
    elif scpr > 0.80:
        out.append(("TURTLE_COLLAPSE", f"self_crushes_per_round={scpr:.2f} > 0.80"))
    ent, top3 = float(comb.get("entropy", 3.0)), float(comb.get("top3", 0.0))
    if ent < 2.00:
        out.append(("SPAM_COLLAPSE", f"entropy={ent:.2f} < 2.00"))
    elif top3 > 0.82:
        out.append(("SPAM_COLLAPSE", f"top3={top3:.3f} > 0.82"))
    hmax = hold_max_bucket_share(hold_hist)
    if hmax is not None and hmax > 0.92:
        out.append(("HOLD_COLLAPSE", f"hold_max_bucket_share={hmax:.3f} > 0.92"))
    elif entropy_hold is not None and entropy_hold < 0.35:
        out.append(("HOLD_COLLAPSE", f"entropy_hold={entropy_hold:.3f} < 0.35"))
    if include_com:
        # Gate-only collapse classes (not part of the abort alarms).
        chg = comb.get("key_changes_per_sec")
        if chg is not None and not (3.0 <= float(chg) <= 24.0):
            out.append(("INPUT_COLLAPSE", f"key_changes_per_sec={float(chg):.2f} not in [3.0, 24.0]"))
        passive = float(comb.get("passive_rate", 0.0))
        if passive > 0.50:
            out.append(("TURTLE_COLLAPSE", f"passive_rate={passive:.3f} > 0.50"))
        far = float(comb.get("far_whiff_a_per_min", 0.0))
        if far > 2.0:
            out.append(("FAR_A_SPAM", f"far_whiff_a_per_min={far:.2f} > 2.0"))
        if com_rep is not None and int(com_rep.get("total", 0) or 0) >= 4:
            com_wr = float(com_rep.get("bo3_win_rate", 0.0))
            if com_wr < 0.25:
                out.append(("COM_COLLAPSE", f"eval_com_lunatic.bo3_win_rate={com_wr:.3f} < 0.25"))
    out.extend(probe_collapse_findings(probe_rep))
    return out


def evaluate_ppo_best_gate(
    neural_rep: dict | None,
    com_rep: dict | None,
    probe_rep: dict | None = None,
    *,
    p1_char: int = 0,
    hold_hist=None,
    entropy_hold: float | None = None,
    combined_rep: dict | None = None,
    production_mode: bool = False,
) -> dict:
    """Gate for PPO best.pt promotion (and scorecard graduation).

    `reasons` (hard, block promotion) are ONLY collapse detectors: no defence, turtling, action spam,
    jitter / frozen input, hold collapse, far-A spam, losing to Lunatic COM, or a network that ignores
    the screen. They are measured on large samples with wide thresholds (`collapse_findings`).
    Everything else -- the finer behaviour bands and the offline probes, which sit within sampling
    noise of their thresholds, were calibrated on v8 rather than on humans, and differ by character --
    is reported in `advisories` and in `human_gap` (value vs human reference with its sample size)
    and never blocks: with ~40 such checks a perfectly healthy model failed most validations.

    Returns dict(passed, reasons, advisories, human_gap, score, summary).
    """
    comb = combined_rep if combined_rep is not None else _combine_suite_reports(neural_rep, com_rep)
    advisories: list[str] = []
    reasons: list[str] = []
    online_evaluated = bool(comb)
    bvh = grd = ent = top3 = chg_s = far_m = a_gt10 = conv = None
    h_max = hold_max_bucket_share(hold_hist)

    if not online_evaluated:
        reasons.append("online_eval_missing")
    else:
        # 1. Defense floor (no 0% guard collapse)
        def_int = int(comb.get("defensive_interactions", 0))
        bvh = comb.get("block_vs_hit_ratio")
        bvh_min = 0.22 if production_mode else 0.18
        if def_int >= 15 and (bvh is None or bvh < bvh_min):
            advisories.append(f"block_vs_hit_ratio={bvh} < {bvh_min:.2f} (n={def_int})")
        grd = float(comb.get("guard_rate", 0.0))
        if grd < 0.015:
            advisories.append(f"guard_rate={grd:.4f} < 0.015")

        # 2. Anti-turtle ceiling (no corner guard-farming; winning zoners naturally hit ~0.31-0.34 w/ p.hp>q.hp)
        if grd > 0.22:
            advisories.append(f"guard_rate={grd:.4f} > 0.22 (turtle)")
        passive = float(comb.get("passive_rate", 0.0))
        if passive > 0.38:
            advisories.append(f"passive_rate={passive:.3f} > 0.38")
        scpr = float(comb.get("self_crushes_per_round", 0.0))
        if scpr > 0.60:
            advisories.append(f"self_crushes_per_round={scpr:.2f} > 0.60")

        # 3. Anti-spam & fluidity (v8 smooth footsies ~1.0-1.5/s vs jittery v4 Youmu 5.16/s)
        ent_min = 2.00 if p1_char == 4 else 2.20
        ent = float(comb.get("entropy", 0.0))
        if ent < ent_min:
            advisories.append(f"entropy={ent:.2f} < {ent_min:.2f}")
        top3 = float(comb.get("top3", 1.0))
        if top3 > 0.80:
            advisories.append(f"top3={top3:.3f} > 0.80")
        chg_s = float(comb.get("key_changes_per_sec", 0.0))
        if not (4.5 <= chg_s <= 18.0):
            advisories.append(f"key_changes_per_sec={chg_s:.2f} not in [4.5, 18.0]")
        flips_s = float(comb.get("dir_flips_per_sec", 0.0))
        if flips_s > 2.20:
            advisories.append(f"dir_flips_per_sec={flips_s:.3f} > 2.20")

        # Hold head bounds (#13 empirically calibrated on human [12.1, 9.8, 9.7, 68.4]%)
        h_max = hold_max_bucket_share(hold_hist)
        if h_max is not None and h_max > 0.85:
            advisories.append(f"hold_max_bucket_share={h_max:.3f} > 0.85")
        if entropy_hold is not None and entropy_hold < 0.40:
            advisories.append(f"entropy_hold={entropy_hold:.3f} < 0.40")

        # 4. Spacing, whiff hygiene & rising-edge A hold check (P1 #9)
        far_m = float(comb.get("far_whiff_a_per_min", 0.0))
        if far_m > 1.50:
            advisories.append(f"far_whiff_a_per_min={far_m:.2f} > 1.50")
        far_sh = float(comb.get("far_whiff_a_share", 0.0))
        if far_sh > 0.08:
            advisories.append(f"far_whiff_a_share={far_sh:.3f} > 0.08")
        a_gt10 = float(comb.get("a_hold_gt10f_rate", 0.0))
        if a_gt10 > 0.05:
            advisories.append(f"a_hold_gt10f_rate={a_gt10:.3f} > 0.05")
        if p1_char in MELEE_CHARS:
            dist = float(comb.get("distance", 0.0))
            bca = float(comb.get("bc_to_a_ratio", 0.0))
            if dist > 430.0:
                advisories.append(f"melee_avg_distance={dist:.1f} > 430")
            if bca > 4.0:
                advisories.append(f"melee_bc_to_a_ratio={bca:.2f} > 4.0")

        # 5. Punish / combo conversion floor (sample floor >= 6 crushes per #13)
        conv = comb.get("combo_conversion_rate")
        if int(comb.get("hit_openings", 0)) >= 10 and (conv is None or conv < 0.35):
            advisories.append(f"combo_conversion_rate={conv} < 0.35")
        crushes = int(comb.get("opp_true_crushes", 0))
        if crushes >= 6:
            c_hit = comb.get("guard_crush_hit_rate")
            c_cmb = comb.get("guard_crush_combo_rate")
            if c_hit is None or c_hit < 0.45:
                advisories.append(f"guard_crush_hit_rate={c_hit} < 0.45 (n={crushes})")
            if c_cmb is None or c_cmb < 0.30:
                advisories.append(f"guard_crush_combo_rate={c_cmb} < 0.30 (n={crushes})")

        # 6. No Lunatic COM collapse
        if com_rep is not None:
            com_wr = float(com_rep.get("bo3_win_rate", 0.0))
            if com_wr < 0.25:
                advisories.append(f"eval_com_lunatic.bo3_win_rate={com_wr:.3f} < 0.25")

    # 7. Tier C Offline Situation Probes (including 15s State-Swap & Copy-Prev #19/#20)
    if probe_rep:
        tb = probe_rep.get("threat_block") or {}
        if tb.get("n", 0) >= 20:
            if tb.get("p_back", 0.0) < 0.22:
                advisories.append(f"probe.threat_p_back={tb.get('p_back'):.3f} < 0.22")
            if tb.get("p_clean_block", 0.0) < 0.16:
                advisories.append(f"probe.threat_p_clean={tb.get('p_clean_block'):.3f} < 0.16")
            if tb.get("threat_lift", -1.0) < 0.06:
                advisories.append(f"probe.threat_lift={tb.get('threat_lift'):.3f} < 0.06")
        af = probe_rep.get("close_far_a") or {}
        if af.get("p_far_a") is not None and af["p_far_a"] > 0.055:
            advisories.append(f"probe.p_far_a={af['p_far_a']:.4f} > 0.055")
        cr = probe_rep.get("crush_cf") or {}
        if cr.get("n", 0) >= 20:
            if cr.get("delta_p_back", 1.0) > -0.015:
                advisories.append(f"probe.crush_cf_delta_back={cr.get('delta_p_back'):.3f} > -0.015")
        crr = probe_rep.get("crush_real") or {}
        if crr.get("n", 0) >= 10:
            if crr.get("p_back", 1.0) > 0.15:
                advisories.append(f"probe.crush_real_p_back={crr.get('p_back'):.3f} > 0.15")
            if crr.get("fwd_to_back_ratio") is not None and crr["fwd_to_back_ratio"] < 1.6:
                advisories.append(f"probe.crush_real_fwd_to_back={crr['fwd_to_back_ratio']:.2f} < 1.6")
            if crr.get("cum_p_atk_15f") is not None and crr["cum_p_atk_15f"] < 0.70:
                advisories.append(f"probe.crush_real_cum_p_atk_15f={crr['cum_p_atk_15f']:.3f} < 0.70")
        sw = probe_rep.get("state_swap") or {}
        if sw.get("n", 0) >= 40:
            ind = float(sw.get("ind_same_dir", 0.0))
            if sw.get("same_action_rate", 1.0) > 0.65:
                advisories.append(f"probe.sw_same_action={sw['same_action_rate']:.3f} > 0.65")
            dir_cap = min(0.82, ind + 0.18)
            if sw.get("same_dir_rate", 1.0) > dir_cap:
                advisories.append(f"probe.sw_same_dir={sw['same_dir_rate']:.3f} > {dir_cap:.3f} (ind={ind:.3f})")
            if sw.get("stay_on_diff", 1.0) > 0.45:
                advisories.append(f"probe.sw_stay_on_diff={sw['stay_on_diff']:.3f} > 0.45")
            if sw.get("to_new_1f", 0.0) < 0.38:
                advisories.append(f"probe.sw_to_new_1f={sw['to_new_1f']:.3f} < 0.38")
            if sw.get("to_new_4f") is not None and sw["to_new_4f"] < 0.62:
                advisories.append(f"probe.sw_to_new_4f={sw['to_new_4f']:.3f} < 0.62")
            if sw.get("tv_dir", 0.0) < 0.22:
                advisories.append(f"probe.sw_tv_dir={sw['tv_dir']:.3f} < 0.22")
            if sw.get("js_dir_bits", 0.0) < 0.085:
                advisories.append(f"probe.sw_js_dir_bits={sw['js_dir_bits']:.3f} < 0.085")
            if sw.get("tv_btn", 0.0) < 0.035:
                advisories.append(f"probe.sw_tv_btn={sw['tv_btn']:.3f} < 0.035")
            if sw.get("js_btn_bits", 0.0) < 0.009:
                advisories.append(f"probe.sw_js_btn_bits={sw['js_btn_bits']:.4f} < 0.009")
            if sw.get("screen_vs_memory_ratio") is not None and sw["screen_vs_memory_ratio"] < 1.00:
                advisories.append(f"probe.screen_vs_memory={sw['screen_vs_memory_ratio']:.2f} < 1.00")
            if sw.get("copy_prev_swap", 1.0) > 0.45:
                advisories.append(f"probe.copy_prev_swap={sw['copy_prev_swap']:.3f} > 0.45")
            if sw.get("copy_prev_dir_all", 1.0) > 0.70:
                advisories.append(f"probe.copy_prev_all={sw['copy_prev_dir_all']:.3f} > 0.70")
        dc = probe_rep.get("dir_change") or {}
        if dc.get("n", 0) >= 40:
            if dc.get("copy_prev_dir_chg", 1.0) > 0.65:
                advisories.append(f"probe.copy_prev_chg={dc['copy_prev_dir_chg']:.3f} > 0.65")
            if dc.get("copy_prev_prob_chg", 1.0) > 0.52:
                advisories.append(f"probe.copy_prev_prob_chg={dc['copy_prev_prob_chg']:.3f} > 0.52")

    if online_evaluated:
        reasons.extend(
            detail for _, detail in collapse_findings(
                comb, com_rep, probe_rep, hold_hist=hold_hist, entropy_hold=entropy_hold, include_com=True
            )
        )
    score = compute_composite_score(neural_rep, com_rep)
    return dict(
        passed=len(reasons) == 0,
        online_evaluated=online_evaluated,
        reasons=reasons,
        advisories=advisories,
        human_gap=human_gap_report(comb) if online_evaluated else [],
        score=score,
        summary=dict(
            block_vs_hit_ratio=bvh,
            guard_rate=grd,
            entropy=ent,
            top3=top3,
            key_changes_per_sec=chg_s,
            far_whiff_a_per_min=far_m,
            a_hold_gt10f_rate=a_gt10,
            combo_conversion_rate=conv,
            guard_crush_hit_rate=comb.get("guard_crush_hit_rate"),
            guard_crush_combo_rate=comb.get("guard_crush_combo_rate"),
            hold_max_bucket_share=h_max,
            # Defence at a glance (per fight minute; frames are 60 Hz)
            avg_win_hp=comb.get("avg_win_hp"),
            clean_hits_taken_per_min=(comb.get("self_clean_hit_eps", 0) * 3600.0 / comb["frames"]) if comb.get("frames") else None,
            blocks_per_min=(comb.get("self_guard_eps", 0) * 3600.0 / comb["frames"]) if comb.get("frames") else None,
        ),
    )


COLLAPSE_ROLES = ("main", "main_exploiter", "league_exploiter")
# role-aware stop rules (population league, user decision 2026-12-12): a main exploiter stops only for real idling
# (TURTLE = passive) or these; Mains / league exploiters keep every critical alarm
MAIN_EXPLOITER_STOPS = frozenset({"TURTLE_COLLAPSE", "KL_EXPLOSION", "SPAM_COLLAPSE", "HOLD_COLLAPSE"})


def turtle_rule(w5, role):
    """TURTLE_COLLAPSE over the last <= 5 updates. role None: the v8-v12 rule (guard rate > 0.24 or mean
    self_crushes_per_round > 0.80). "main" / "league_exploiter": guard rate > 0.30, passive > 0.45, or guard crushes
    per round > 0.80 pooled over the window (sum of crushes / max(5, sum of rounds): one unlucky round of few is no
    collapse). "main_exploiter": only passive > 0.50 (real corner idling) - a guard-heavy exploiter is never stopped
    for guarding (it is frozen into the pool when it beats the Mains)."""
    mean = lambda k, d=0.0: sum(float(r.get(k, d) or 0.0) for r in w5) / len(w5)
    grd5, passive5 = mean("guard_rate"), mean("passive_rate")
    if role is None:
        return grd5 > 0.24 or mean("self_crushes_per_round") > 0.80
    if role == "main_exploiter":
        return passive5 > 0.50
    if role not in COLLAPSE_ROLES:
        raise ValueError(f"collapse role {role!r}")
    rounds = sum(int(r.get("rounds_played", r.get("rounds", 0)) or 0) for r in w5)
    if not rounds:               # rows from before the counter existed: rounds from crushes / crushes per round
        rounds = sum(round(float(r.get("self_true_crushes", 0) or 0) / float(r["self_crushes_per_round"]))
                     for r in w5 if float(r.get("self_crushes_per_round", 0) or 0) > 0)
    crush = sum(int(r.get("self_true_crushes", 0) or 0) for r in w5) / max(5, rounds)
    # the crush clause counts only while the learner also guards a lot (2026-12-12: league exploiters; Mains after
    # Gen 1's fresh v4b Mains were crushed ~1x per round by the strong pool while guarding < .20 - a skill gap, not a turtle)
    return grd5 > 0.30 or passive5 > 0.45 or (crush > 0.80 and grd5 >= 0.20)


def check_rollout_alarms(window_rows: list[dict], *, post_warmup: bool = True, role=None) -> dict:
    """Evaluate rolling 5u/10u PPO training metrics for live [ALARM] and [WARN] flags. role: see turtle_rule."""
    alarms: list[str] = []
    warnings: list[str] = []
    if not window_rows:
        return dict(alarms=alarms, warnings=warnings)
    w5 = window_rows[-5:]
    w10 = window_rows[-10:]
    latest = window_rows[-1]

    if len(w5) >= 3:
        g_eps = sum(int(r.get("self_guard_eps", 0)) for r in w5)
        h_eps = sum(int(r.get("self_clean_hit_eps", 0)) for r in w5)
        def_int = g_eps + h_eps
        grd5 = sum(float(r.get("guard_rate", 0.0)) for r in w5) / len(w5)
        if (def_int >= 20 and (g_eps / def_int) < 0.15) or grd5 < 0.010:
            alarms.append("GUARD_COLLAPSE")
        if turtle_rule(w5, role):
            alarms.append("TURTLE_COLLAPSE")
        ent5 = sum(float(r.get("entropy", 3.0)) for r in w5) / len(w5)
        top3_5 = sum(float(r.get("top3", 0.0)) for r in w5) / len(w5)
        ed5 = sum(float(r.get("entropy_dir", 1.0)) for r in w5) / len(w5)
        if ent5 < 2.00 or top3_5 > 0.82 or ed5 < 0.25:
            alarms.append("SPAM_COLLAPSE")
        far5 = sum(float(r.get("far_whiff_a_per_min", 0.0)) for r in w5) / len(w5)
        if far5 > 2.0:
            alarms.append("FAR_A_WHIFF")
        a10_5 = sum(float(r.get("a_hold_gt10f_rate", 0.0)) for r in w5) / len(w5)
        if a10_5 > 0.08:
            warnings.append("A_HOLD_STUCK")
        hists = [r.get("hold_hist") for r in w5 if r.get("hold_hist")]
        if hists:
            agg_h = [sum(h[k] for h in hists) for k in range(len(hists[0]))]
            hmax = hold_max_bucket_share(agg_h)
            eh5 = sum(float(r.get("entropy_hold", 1.0)) for r in w5) / len(w5)
            if (hmax is not None and hmax > 0.92) or eh5 < 0.35:
                alarms.append("HOLD_COLLAPSE")

    kl = float(latest.get("kl", 0.0) if latest.get("kl") is not None else "inf")
    kl_dir = float(latest.get("kl_dir", 0.0) or 0.0)
    if not math.isfinite(kl):
        # an anchor intent probability that underflowed to 0 where the policy has mass gives KL(intent) = inf
        # (torch sets the term to a constant inf: no gradient, no effect on training) - not an explosion: judge the
        # finite heads, flag it as a warning
        kl = sum(float(latest.get(k) or 0.0) for k in ("kl_dir", "kl_btn", "kl_hold")
                 if latest.get(k) is not None and math.isfinite(float(latest.get(k))))
        warnings.append("KL_INF_FRAMES")
    # Main exploiters deliberately diverge from BC to attack the specialists.
    # Keep KL_HIGH visible and the independent behavioral collapse checks intact.
    kl_limit, dir_limit = (2.00, 0.85) if role == "main_exploiter" else (1.00, 0.45)
    if kl > kl_limit or kl_dir > dir_limit:
        alarms.append("KL_EXPLOSION")
    elif kl > 0.55 or kl_dir > 0.25:
        warnings.append("KL_HIGH")

    if post_warmup and len(w10) >= 10:
        ev10 = sum(float(r.get("explained_variance", 0.0)) for r in w10) / len(w10)
        if ev10 < 0.05:
            alarms.append("CRITIC_DEAD")

    return dict(alarms=alarms, warnings=warnings)


def check_val_alarms(
    neural_rep: dict | None,
    com_rep: dict | None,
    probe_rep: dict | None = None,
    *,
    hold_hist=None,
    entropy_hold: float | None = None,
    combined_rep: dict | None = None,
) -> list[str]:
    """Validation-level critical alarms (used for 2-consecutive-val auto-early-stop)."""
    comb = combined_rep if combined_rep is not None else _combine_suite_reports(neural_rep, com_rep)
    alarms: list[str] = []
    for cls, _ in collapse_findings(comb, com_rep, probe_rep, hold_hist=hold_hist, entropy_hold=entropy_hold):
        if cls not in alarms:
            alarms.append(cls)
    return alarms


CRITICAL_ABORT_ALARMS = frozenset({
    "GUARD_COLLAPSE",
    "SPAM_COLLAPSE",
    "TURTLE_COLLAPSE",
    "KL_EXPLOSION",
    "HOLD_COLLAPSE",
    "PROBE_NO_BLOCK",
    "SCREEN_BLIND",
})


def should_early_stop(
    val_history: list[dict],
    rollout_history: list[dict],
    *,
    has_best: bool = False,
    best_score: float | None = None,
    mode: str = "full",
    exempt=(),
    role=None,
) -> tuple[bool, str | None]:
    """Calibrated auto-early-stop rules (#13 + #20).

    Each item in val_history is expected to have keys:
      update: int, passed: bool, score: float, alarms: list[str],
      com_win_rate: float | None, neural_win_rate: float | None, combined_hp_diff: float | None
    """
    # exempt: alarm classes that do not stop this run (population league: the main exploiters may turtle - it beat the
    # Mains, so the Mains must learn to break guard; user decision 2026-12-12)
    critical = CRITICAL_ABORT_ALARMS - frozenset(exempt or ())
    if role == "main_exploiter":
        critical &= MAIN_EXPLOITER_STOPS

    # 1. Sustained Collapse (2 consecutive validations with any critical alarm)
    if len(val_history) >= 2:
        a1 = critical.intersection(val_history[-1].get("alarms", ()))
        a2 = critical.intersection(val_history[-2].get("alarms", ()))
        if a1 and a2:
            shared = sorted(a1 & a2) or sorted(a1 | a2)
            return True, f"sustained_val_collapse:{','.join(shared)}"

    # 1b. Sustained rollout collapse (15 consecutive updates after u >= 25)
    if len(rollout_history) >= 15 and int(rollout_history[-1].get("update", 0)) >= 25:
        tail15 = rollout_history[-15:]
        if all(critical.intersection(r.get("alarms", ())) for r in tail15):
            last_a = sorted(critical.intersection(tail15[-1].get("alarms", ())))
            return True, f"sustained_rollout_collapse_15u:{','.join(last_a)}"

    if mode == "collapse_only":
        # long self-play league: progress, stagnation and regression are the league scheduler's call
        # (scripts/run_v13_league.py); only sustained collapse stops the run here
        return False, None
    if mode != "full":
        raise ValueError(f"auto-stop mode {mode!r}")

    # 2. Zero-Gate Stagnation (u >= 80 standard; u >= 60 catastrophic fast-exit)
    if val_history and not has_best:
        cur = val_history[-1]
        u = int(cur.get("update", 0))
        com_wr = cur.get("com_win_rate")
        neu_wr = cur.get("neural_win_rate")
        hp_diff = cur.get("combined_hp_diff")
        if u >= 80 and com_wr is not None and com_wr < 0.25:
            return True, f"zero_gate_stagnation:u={u},com_wr={com_wr:.3f}"
        if (u >= 60 and com_wr is not None and com_wr < 0.25
                and neu_wr is not None and neu_wr < 0.15
                and hp_diff is not None and hp_diff < -2500.0):
            return True, f"catastrophic_stagnation:u={u},com_wr={com_wr:.3f},neu_wr={neu_wr:.3f},hp={hp_diff:.0f}"

    # 3. Overcook Regression from Best: 3 consecutive vals that are each clearly weaker than best
    #    (gate failure AND >0.05 below best, or >0.20 below best regardless of gate). A style-gate
    #    failure alone, with strength holding near best, is not a regression.
    if has_best and best_score is not None and len(val_history) >= 3:
        tail3 = val_history[-3:]
        last_score = float(tail3[-1].get("score", -9.0))

        def _regressed(v):
            s = float(v.get("score", -9.0))
            return s < best_score - 0.20 or ((not v.get("passed", False)) and s < best_score - 0.05)

        if last_score < best_score and all(_regressed(v) for v in tail3):
            return True, f"overcook_regression_3vals:best={best_score:.3f},last={last_score:.3f}"

    return False, None
