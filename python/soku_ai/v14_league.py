"""V14 Archetype-Shard League, RL^2 Human-BC Persona Zoo & Closed Promotion Gates.

Architecture (v14_architecture_spec.md Module 5):
1. 4-5 Archetype Main Shards covering all 20 Soku characters (4-5 chars/shard, each training
   against the full 20-character pool with pure zero-sum minimal_v1 taken_weight=1.0).
2. Shard-Seeded Exploiters: warm-started from their matching strong Main shard (eliminating
   V13's 1500-Elo cliff), while KL ALWAYS remains strictly anchored to the human BC v14 model.
3. RL^2 Multi-Style Human-BC Persona Zoo: 5 style-clustered human BC opponent personas
   (rushdown / turtle / back_roll / reversal_heavy / card_greedy), sampled consistently per BO3
   so `h_slow` + `OpponentProfile` genuinely learn in-match adaptation.
4. Closed Promotion Gates (`evaluate_promotion_v14`):
   - Cross-cast + mirror mixed H2H (closes mirror-only loophole)
   - All-20-character same-table Bradley-Terry Elo anti-regression (no universal exemption, no -40 ratchet)
   - Universal + expanded L2 script benchmark (excludes obsolete legacy Reimu)
   - Full L3 behavioral gates (`bullet_onset`, `crush_follow`, multi-char Typhoon non-retreat)
   - Expanded L4 diagnostics (BE rate, self-crush rate, card-use / invalid-press rate, per-weather net HP)
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import random
import re
from typing import Any

ALL_CHARS: tuple[int, ...] = tuple(range(20))
ANCHOR_ELO: float = 1500.0

CHAR_NAMES: tuple[str, ...] = (
    "reimu", "marisa", "sakuya", "alice", "patchouli",
    "youmu", "remilia", "yuyuko", "yukari", "suika",
    "udonge", "aya", "komachi", "iku", "tenshi",
    "sanae", "chirno", "meirin", "utsuho", "suwako",
)

# 5 Archetype Main Shards (4 chars/shard = 20 total, disjoint, balanced by fighting-game archetype)
ARCHETYPE_SHARDS_5: dict[str, dict[str, Any]] = {
    "rushdown": dict(
        chars=(5, 6, 11, 17),       # Youmu, Remilia, Aya, Meiling
        description="High-speed melee rushdown & frame-trap pressure",
        reward_profile="minimal_v1",
        kl_coef=0.05,
        kl_final=0.025,
        entropy=0.0005,
    ),
    "zoning": dict(
        chars=(3, 4, 15, 18),       # Alice, Patchouli, Sanae, Utsuho
        description="Heavy bullet/doll/helper zoning & screen control",
        reward_profile="minimal_v1",
        kl_coef=0.05,
        kl_final=0.025,
        entropy=0.0005,
    ),
    "allround": dict(
        chars=(0, 1, 2, 10),        # Reimu, Marisa, Sakuya, Reisen
        description="Neutral footsies, mobility & hybrid offense/defense",
        reward_profile="minimal_v1",
        kl_coef=0.05,
        kl_final=0.025,
        entropy=0.0005,
    ),
    "setplay": dict(
        chars=(7, 8, 13, 19),       # Yuyuko, Yukari, Iku, Suwako
        description="Delayed setplay, trap pressure & spatial mixups",
        reward_profile="minimal_v1",
        kl_coef=0.05,
        kl_final=0.025,
        entropy=0.0006,
    ),
    "brawler": dict(
        chars=(9, 12, 14, 16),      # Suika, Komachi, Tenshi, Cirno
        description="Armor, heavy midrange pokes & high-reward trades",
        reward_profile="minimal_v1",
        kl_coef=0.05,
        kl_final=0.025,
        entropy=0.0006,
    ),
}

# 4 Archetype Main Shards (5 chars/shard = 20 total, alternative 4-shard layout)
ARCHETYPE_SHARDS_4: dict[str, dict[str, Any]] = {
    "pressure": dict(
        chars=(5, 6, 10, 11, 17),
        description="Fast melee pressure & mixup specialists",
        reward_profile="minimal_v1",
        kl_coef=0.05,
        kl_final=0.025,
        entropy=0.0005,
    ),
    "zoning": dict(
        chars=(3, 4, 15, 18, 19),
        description="Projectile & helper screen control",
        reward_profile="minimal_v1",
        kl_coef=0.05,
        kl_final=0.025,
        entropy=0.0005,
    ),
    "hybrid": dict(
        chars=(0, 1, 2, 8, 13),
        description="Hybrid footsies, spacing & mobility",
        reward_profile="minimal_v1",
        kl_coef=0.05,
        kl_final=0.025,
        entropy=0.0006,
    ),
    "special": dict(
        chars=(7, 9, 12, 14, 16),
        description="Setplay, armor & unique mechanic fighters",
        reward_profile="minimal_v1",
        kl_coef=0.05,
        kl_final=0.025,
        entropy=0.0006,
    ),
}

# Expanded L2 script roster (universal + multi-archetype, explicitly excluding obsolete legacy Reimu)
EXPANDED_L2_SCRIPT_CHARS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 10, 11, 15, 17, 18)

# 4 empirically negative-net-HP disaster weathers tracked in expanded L4 diagnostics
DISASTER_WEATHERS: dict[int, str] = {
    13: "typhoon",
    2: "cloudy",
    10: "river_mist",
    8: "sunshower",
}


def get_archetype_shards(n_shards: int = 5) -> dict[str, dict[str, Any]]:
    if n_shards == 5:
        return ARCHETYPE_SHARDS_5
    if n_shards == 4:
        return ARCHETYPE_SHARDS_4
    raise ValueError(f"V14 archetype league supports n_shards in (4, 5), got {n_shards}")


def shard_for_char(char_id: int, n_shards: int = 5) -> str:
    """Return the archetype shard key owning `char_id` in 0..19."""
    c = int(char_id)
    for name, spec in get_archetype_shards(n_shards).items():
        if c in spec["chars"]:
            return name
    raise ValueError(f"character {char_id} not covered by any V14 shard")


def default_v14_learners(n_shards: int = 5) -> list[dict[str, Any]]:
    """Build the V14 population roster: 4-5 Archetype Main Shards + matching shard-seeded Exploiters + 2 LX."""
    shards = get_archetype_shards(n_shards)
    learners: list[dict[str, Any]] = []
    for shard_name, spec in shards.items():
        learners.append(
            dict(
                name=f"main_{shard_name}",
                role="main",
                shard=shard_name,
                chars=list(spec["chars"]),
                opponents=list(ALL_CHARS),
                reward_profile="minimal_v1",
                kl_coef=spec["kl_coef"],
                kl_final=spec["kl_final"],
                entropy=spec["entropy"],
            )
        )
    for shard_name, spec in shards.items():
        learners.append(
            dict(
                name=f"mx_{shard_name}",
                role="main_exploiter",
                shard=shard_name,
                seed_shard=f"main_{shard_name}",
                chars=list(spec["chars"]),
                opponents=list(ALL_CHARS),
                reward_profile="minimal_v1",
                kl_coef=0.025,
                kl_final=0.015,
                entropy=0.0006,
            )
        )
    for idx, ent in ((1, 0.0005), (2, 0.0010)):
        learners.append(
            dict(
                name=f"lx_{idx}",
                role="league_exploiter",
                shard="all",
                seed_shard=None,  # seeded from highest-Elo Main shard (or BC if none yet)
                chars=list(ALL_CHARS),
                opponents=list(ALL_CHARS),
                reward_profile="minimal_v1",
                kl_coef=0.03,
                kl_final=0.015,
                entropy=ent,
            )
        )
    return learners


def resolve_exploiter_init_and_anchor(
    learner_spec: dict[str, Any],
    shard_checkpoints: dict[str, str],
    bc_anchor_path: str,
    *,
    shard_elos: dict[str, float] | None = None,
) -> dict[str, str]:
    """Resolve warm-start (`init_from`) and KL anchor (`kl_anchor`) for a V14 exploiter.

    - Main Exploiters (`mx_<shard>`) warm-start from their matching strong Main shard snapshot
      when available (eliminating V13's 1500-Elo cliff from raw BC), falling back to BC anchor.
    - League Exploiters (`lx_*`) warm-start from the highest-Elo Main shard when available.
    - CRITICAL INVARIANT: `kl_anchor` ALWAYS remains anchored to `bc_anchor_path` (NEVER to a PPO shard!).
    """
    role = learner_spec["role"]
    if role == "main":
        return dict(init_from=bc_anchor_path, kl_anchor=bc_anchor_path, seeded_from="bc_anchor")

    init_path = bc_anchor_path
    seeded_from = "bc_anchor"
    if role == "main_exploiter":
        seed_shard = learner_spec.get("seed_shard") or f"main_{learner_spec.get('shard', '')}"
        if seed_shard in shard_checkpoints and shard_checkpoints[seed_shard]:
            init_path = shard_checkpoints[seed_shard]
            seeded_from = seed_shard
    elif role == "league_exploiter":
        if shard_checkpoints:
            if shard_elos:
                ranked = sorted(
                    ((shard_elos.get(k, ANCHOR_ELO), k, v) for k, v in shard_checkpoints.items() if v),
                    reverse=True,
                )
            else:
                ranked = [(ANCHOR_ELO, k, v) for k, v in sorted(shard_checkpoints.items()) if v]
            if ranked:
                _, seeded_from, init_path = ranked[0]

    return dict(init_from=str(init_path), kl_anchor=str(bc_anchor_path), seeded_from=seeded_from)


# --------------------------------------------------------------------------- RL^2 Human-BC Persona Zoo

PERSONA_STYLES: tuple[str, ...] = (
    "rushdown",
    "turtle",
    "back_roll",
    "reversal_heavy",
    "card_greedy",
)


@dataclass(frozen=True)
class PersonaSpec:
    """One style-clustered human BC opponent persona for RL^2 in-match adaptation."""
    name: str
    style: str
    checkpoint_path: str
    chars: tuple[int, ...] = ALL_CHARS
    weight: float = 1.0
    cluster_metrics: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if self.style not in PERSONA_STYLES:
            raise ValueError(f"Unknown persona style {self.style!r}; expected one of {PERSONA_STYLES}")
        if self.weight < 0.0 or not math.isfinite(self.weight):
            raise ValueError(f"Invalid persona weight: {self.weight}")


def default_persona_zoo_config(root_dir: str | Path = "data/v14/personas") -> list[PersonaSpec]:
    """Canonical 5-style human-BC persona zoo driving `h_slow` + `OpponentProfile` adaptation."""
    base = Path(root_dir)
    return [
        PersonaSpec(
            name="bc_persona_rushdown",
            style="rushdown",
            checkpoint_path=str(base / "persona_rushdown.pt"),
            cluster_metrics=dict(avg_distance=210.0, dash_rate=0.14, attack_rate=0.32),
        ),
        PersonaSpec(
            name="bc_persona_turtle",
            style="turtle",
            checkpoint_path=str(base / "persona_turtle.pt"),
            cluster_metrics=dict(guard_rate=0.16, avg_distance=430.0, be_rate=1.3),
        ),
        PersonaSpec(
            name="bc_persona_back_roll",
            style="back_roll",
            checkpoint_path=str(base / "persona_back_roll.pt"),
            cluster_metrics=dict(wakeup_198_rate=0.72, air_back_tech_rate=0.68),
        ),
        PersonaSpec(
            name="bc_persona_reversal_heavy",
            style="reversal_heavy",
            checkpoint_path=str(base / "persona_reversal_heavy.pt"),
            cluster_metrics=dict(wakeup_reversal_rate=0.38, post_bs_mash_rate=0.45),
        ),
        PersonaSpec(
            name="bc_persona_card_greedy",
            style="card_greedy",
            checkpoint_path=str(base / "persona_card_greedy.pt"),
            cluster_metrics=dict(card_cast_per_min=5.2, early_upgrade_rate=0.80),
        ),
    ]


class RL2PersonaZooSampler:
    """BO3-consistent opponent sampler combining league pool, BC anchor, and RL^2 human-BC personas.

    Draws ONE consistent opponent (and persona style) per BO3 match so `h_slow` and `OpponentProfile`
    experience persistent opponent habits across rounds 1 -> 2 -> 3 and learn genuine RL^2 adaptation.
    """

    def __init__(
        self,
        personas: list[PersonaSpec],
        *,
        persona_zoo_frac: float = 0.20,
        bc_anchor_frac: float = 0.10,
        pfsp_hard_frac: float = 0.70,
        min_style_floor: float = 0.08,
        seed: int = 14,
    ):
        if not 0.0 <= persona_zoo_frac <= 1.0:
            raise ValueError("persona_zoo_frac must be in [0, 1]")
        if not 0.0 <= bc_anchor_frac <= 1.0:
            raise ValueError("bc_anchor_frac must be in [0, 1]")
        if persona_zoo_frac + bc_anchor_frac > 1.0 + 1e-9:
            raise ValueError("persona_zoo_frac + bc_anchor_frac must be <= 1.0")
        self.personas = list(personas)
        self.persona_zoo_frac = float(persona_zoo_frac)
        self.bc_anchor_frac = float(bc_anchor_frac)
        self.pfsp_hard_frac = float(pfsp_hard_frac)
        self.min_style_floor = float(min_style_floor)
        self.rng = random.Random(int(seed))
        self.persona_records: dict[str, list[int]] = {p.name: [0, 0] for p in self.personas}
        self.round_lift: dict[str, list[float]] = {p.name: [] for p in self.personas}

    def record_persona_result(
        self,
        persona_name: str,
        won: bool,
        *,
        r1_hp_diff: float | None = None,
        later_hp_diff: float | None = None,
    ):
        rec = self.persona_records.setdefault(persona_name, [0, 0])
        rec[0] += int(bool(won))
        rec[1] += 1
        if r1_hp_diff is not None and later_hp_diff is not None:
            self.round_lift.setdefault(persona_name, []).append(float(later_hp_diff - r1_hp_diff))

    def persona_weights(self) -> list[float]:
        """Adaptive PFSP weights over personas with a minimum style coverage floor."""
        if not self.personas:
            return []
        raw = []
        for p in self.personas:
            wins, games = self.persona_records.get(p.name, [0, 0])
            wr_s = (wins + 1.0) / (games + 2.0)
            hard = (1.0 - wr_s) ** 2
            even = wr_s * (1.0 - wr_s)
            score = self.pfsp_hard_frac * hard + (1.0 - self.pfsp_hard_frac) * even
            raw.append(p.weight * (self.min_style_floor + score))
        total = sum(raw)
        if total <= 0.0:
            return [1.0 / len(self.personas)] * len(self.personas)
        return [w / total for w in raw]

    def sample_match_opponent(
        self,
        pool_entries: list[dict[str, Any]],
        bc_anchor_path: str,
        *,
        p1_char: int,
        pool_records: dict[str, tuple[int, int]] | None = None,
        mirror_keep: float = 0.25,
    ) -> dict[str, Any]:
        """Draw a single BO3 opponent: persona zoo, BC anchor, or league pool entry."""
        u = self.rng.random()
        if self.personas and u < self.persona_zoo_frac:
            p = self.rng.choices(self.personas, weights=self.persona_weights(), k=1)[0]
            p2_char = self.rng.choice(p.chars) if p.chars else self.rng.choice(ALL_CHARS)
            return dict(
                source="persona_zoo",
                name=p.name,
                style=p.style,
                path=p.checkpoint_path,
                p2_char=int(p2_char),
                bo3_consistent=True,
            )

        if (not pool_entries) or (u < self.persona_zoo_frac + self.bc_anchor_frac):
            return dict(
                source="bc_anchor",
                name="anchor",
                style="human_bc",
                path=str(bc_anchor_path),
                p2_char=int(self.rng.choice(ALL_CHARS)),
                bo3_consistent=True,
            )

        # League pool PFSP draw with mirror thinning
        non_anchor = [e for e in pool_entries if e.get("kind") not in ("anchor", "bc", "bc_anchor")]
        cands = non_anchor or pool_entries
        recs = pool_records or {}
        weights = []
        for e in cands:
            w, n = recs.get(e["path"], (0, 0))
            q = (w + 1.0) / (n + 2.0)
            score = self.pfsp_hard_frac * (1.0 - q) ** 2 + (1.0 - self.pfsp_hard_frac) * q * (1.0 - q)
            weights.append(0.05 + score)

        chosen = cands[0]
        p2_char = int(self.rng.choice(ALL_CHARS))
        for _ in range(8):
            chosen = self.rng.choices(cands, weights=weights, k=1)[0]
            allowed = chosen.get("chars") or ALL_CHARS
            p2_char = int(self.rng.choice(allowed))
            if mirror_keep >= 1.0 or p2_char != int(p1_char) or self.rng.random() < mirror_keep:
                break

        return dict(
            source="league_pool",
            name=chosen.get("name", Path(chosen["path"]).stem),
            style=chosen.get("kind", "main"),
            path=chosen["path"],
            p2_char=p2_char,
            bo3_consistent=True,
        )

    def adaptation_summary(self) -> dict[str, dict[str, Any]]:
        out = {}
        for p in self.personas:
            w, n = self.persona_records.get(p.name, [0, 0])
            lifts = self.round_lift.get(p.name, [])
            out[p.name] = dict(
                style=p.style,
                wins=w,
                games=n,
                wr=(w / n) if n else None,
                mean_r1_to_later_hp_lift=(sum(lifts) / len(lifts)) if lifts else None,
            )
        return out


# --------------------------------------------------------------------------- Same-Table Bradley-Terry Elo

def bradley_terry_v14(
    games: list[tuple[str, str, float]],
    anchor: str = "anchor",
    anchor_elo: float = ANCHOR_ELO,
    iters: int = 400,
    prior: float = 1e-3,
) -> dict[str, float]:
    """Joint Bradley-Terry Elo over `(agent_a, agent_b, score_a)` on one unified table."""
    players = sorted({p for g in games for p in g[:2]} | {anchor})
    idx = {p: i for i, p in enumerate(players)}
    r = [0.0] * len(players)
    for _ in range(iters):
        grad = [-prior * x for x in r]
        hess = [prior] * len(players)
        for a, b, s in games:
            i, j = idx[a], idx[b]
            diff = max(-40.0, min(40.0, r[j] - r[i]))
            p = 1.0 / (1.0 + math.exp(diff))
            grad[i] += s - p
            grad[j] -= s - p
            w = p * (1.0 - p)
            hess[i] += w
            hess[j] += w
        step = 0.0
        for k in range(len(players)):
            if players[k] == anchor:
                continue
            d = grad[k] / hess[k]
            r[k] += d
            step = max(step, abs(d))
        anchor_r = r[idx[anchor]]
        r = [x - anchor_r for x in r]
        if step < 1e-7:
            break
    scale = 400.0 / math.log(10.0)
    return {p: anchor_elo + scale * r[idx[p]] for p in players}


# --------------------------------------------------------------------------- Closed Promotion Gates

def filter_legacy_pool_v14(legacy_pool: list[str] | tuple[str, ...]) -> list[str]:
    """Strip obsolete legacy Reimu yardsticks from L2 legacy pool.

    Excludes any legacy path referencing obsolete Reimu (`reimu`, `char_0.pt`, `char0`, `00_reimu`).
    """
    pat = re.compile(r"(?:^|[_\-/\\])(?:reimu|char_?0|00_reimu)(?:[_\-.\b]|$)", re.IGNORECASE)
    out = []
    for p in legacy_pool or ():
        name = Path(str(p)).name
        if pat.search(name):
            continue
        out.append(str(p))
    return out


def build_mixed_h2h_jobs(
    p1_char: int,
    rival_path: str,
    total_games: int = 40,
    *,
    mirror_frac: float = 0.40,
    cross_chars: tuple[int, ...] = ALL_CHARS,
    k_values: tuple[int, ...] = (0, 2),
    seed: int = 0,
    start_index: int = 0,
) -> list[list[Any]]:
    """Build mixed mirror + cross-cast BO3 H2H jobs for `p1_char` vs `rival_path`.

    Closes V13's mirror-only loophole by ensuring at least `(1 - mirror_frac)` of H2H games
    are played against diverse non-mirror characters (`p2_char != p1_char`).
    """
    if total_games <= 0:
        return []
    rng = random.Random(int(seed))
    non_mirror = [int(c) for c in cross_chars if int(c) != int(p1_char)]
    if not non_mirror:
        raise ValueError("build_mixed_h2h_jobs requires at least one cross-cast opponent character")

    n_mirror = max(1, int(round(total_games * mirror_frac)))
    n_cross = max(1, total_games - n_mirror)
    while n_mirror + n_cross > total_games:
        if n_mirror > 1:
            n_mirror -= 1
        else:
            n_cross -= 1

    # Interleave cross-cast and mirror games so sequential testing sees both from the start
    opp_chars: list[tuple[int, bool]] = []
    cross_pool = [non_mirror[i % len(non_mirror)] for i in range(n_cross)]
    rng.shuffle(cross_pool)
    im = ic = 0
    for j in range(n_mirror + n_cross):
        want_mirror = (im < n_mirror) and (ic >= n_cross or (im + 1) / n_mirror <= (ic + 1) / n_cross)
        if want_mirror:
            opp_chars.append((int(p1_char), True))
            im += 1
        else:
            opp_chars.append((cross_pool[ic], False))
            ic += 1

    jobs = []
    for idx, (tc, is_mirror) in enumerate(opp_chars):
        k = int(k_values[idx % len(k_values)])
        jobs.append([
            start_index + idx,
            "neural",
            tc,
            str(rival_path),
            dict(
                p1_char=int(p1_char),
                target_char=tc,
                p1_k=k,
                p2_k=k,
                is_mirror=is_mirror,
                tag="h2h_mirror" if is_mirror else "h2h_cross",
            ),
        ])
    return jobs


@dataclass
class PromotionGateConfigV14:
    # 1. Mixed cross-cast + mirror H2H gate
    h2h_min_wr: float = 0.55
    h2h_min_cross_cast_wr: float = 0.50
    h2h_min_mirror_wr: float = 0.45
    h2h_min_cross_cast_games: int = 8
    h2h_min_mirror_games: int = 4
    # 2. All-20-character same-table Elo anti-regression gate (NO -40 ratchet, NO universal exemption!)
    elo_max_regress: float = 0.0
    # 3. Universal + expanded L2 script benchmark (excludes legacy Reimu)
    l2_min_wr: float = 0.50
    l2_regress_max: float = 0.03
    l2_min_script_chars: int = 6
    # 4. Full L3 behavioral gates
    l3_dir_nll_max: float = 1.05
    l3_k2_dir_nll_max: float = 1.10
    l3_typhoon_blanked_rel_max: float = -0.10
    l3_typhoon_retreat_max: float = 0.12
    l3_typhoon_min_chars: int = 3
    l3_bullet_onset_min_dp_gg: float = 0.02
    l3_crush_follow_min: float = 0.35
    # 5. Expanded L4 online diagnostics
    l4_min_rounds: int = 20
    l4_min_be_per_round: float = 0.35          # prevents 7.1x BE disappearance (human 1.14/r, V13 0.16/r)
    l4_be_min_block_eps: int = 10              # only enforce BE floor when defender actually blocked
    l4_max_self_crush_per_round: float = 0.65  # prevents 2.2x-3.2x self-crush epidemic
    l4_min_card_cast_per_min: float = 0.50     # prevents silent card-use death
    l4_max_unready_cast_rate: float = 0.15     # prevents 25%-33% invalid card-press spam
    l4_weather_net_hp_floor: float = -2500.0   # blocks -4,260..-14,334/min disaster weather bleeding

    def __post_init__(self):
        if self.elo_max_regress > 15.0:
            raise ValueError(
                f"V14 forbids Elo regression ratchets (got elo_max_regress={self.elo_max_regress}); "
                "must be <= 15.0 (default 0.0)."
            )


@dataclass
class PromotionDecisionV14:
    passed: bool
    promoted_chars: list[int]
    blocked_reasons: list[str]
    gate_details: dict[str, Any]


def evaluate_mixed_h2h_v14(
    h2h_rows: list[dict[str, Any]],
    *,
    p1_char: int,
    cfg: PromotionGateConfigV14 | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Verify mixed cross-cast + mirror H2H (strictly blocks mirror-only promotions)."""
    c = cfg or PromotionGateConfigV14()
    reasons: list[str] = []
    if not h2h_rows:
        return False, ["H2H_MISSING: no head-to-head games provided"], dict(total=0)

    mirror_rows, cross_rows = [], []
    for r in h2h_rows:
        tc = r.get("target_char", r.get("p2_char"))
        is_m = r.get("is_mirror")
        if is_m is None:
            is_m = (tc is not None and int(tc) == int(p1_char))
        (mirror_rows if is_m else cross_rows).append(r)

    def _wr(rows):
        if not rows:
            return None
        wins = sum(1 for r in rows if (r.get("win") is True or (r.get("score") and r["score"][0] == 2)))
        return wins / len(rows)

    tot_wr = _wr(h2h_rows)
    mir_wr = _wr(mirror_rows)
    crs_wr = _wr(cross_rows)

    if len(cross_rows) < c.h2h_min_cross_cast_games:
        reasons.append(
            f"H2H_MIRROR_ONLY_LOOPHOLE: cross_cast_games={len(cross_rows)} < {c.h2h_min_cross_cast_games}"
        )
    if len(mirror_rows) < c.h2h_min_mirror_games:
        reasons.append(f"H2H_TOO_FEW_MIRRORS: mirror_games={len(mirror_rows)} < {c.h2h_min_mirror_games}")
    if tot_wr is None or tot_wr < c.h2h_min_wr:
        reasons.append(f"H2H_TOTAL_WR: {tot_wr} < {c.h2h_min_wr}")
    if crs_wr is None or crs_wr < c.h2h_min_cross_cast_wr:
        reasons.append(f"H2H_CROSS_CAST_FAIL: cross_cast_wr={crs_wr} < {c.h2h_min_cross_cast_wr}")
    if mir_wr is not None and mir_wr < c.h2h_min_mirror_wr:
        reasons.append(f"H2H_MIRROR_FAIL: mirror_wr={mir_wr} < {c.h2h_min_mirror_wr}")

    details = dict(
        total=len(h2h_rows),
        total_wr=tot_wr,
        mirror_games=len(mirror_rows),
        mirror_wr=mir_wr,
        cross_cast_games=len(cross_rows),
        cross_cast_wr=crs_wr,
    )
    return len(reasons) == 0, reasons, details


def evaluate_elo_gate_v14(
    candidate_agent: str,
    incumbent_agent: str | None,
    same_table_elo: dict[str, float],
    *,
    chars: list[int] | tuple[int, ...],
    per_char_elo: dict[int, dict[str, float]] | None = None,
    cfg: PromotionGateConfigV14 | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    """All-20-character same-table Elo anti-regression gate (zero exemptions, zero -40 ratchet)."""
    c = cfg or PromotionGateConfigV14()
    reasons: list[str] = []
    cand_elo = same_table_elo.get(candidate_agent)
    if cand_elo is None or not math.isfinite(cand_elo):
        return False, [f"ELO_MISSING: candidate {candidate_agent!r} absent from same-table Elo"], {}

    inc_elo = same_table_elo.get(incumbent_agent) if incumbent_agent else None
    if incumbent_agent is not None:
        if inc_elo is None or not math.isfinite(inc_elo):
            reasons.append(f"ELO_INCUMBENT_MISSING: incumbent {incumbent_agent!r} absent from same-table Elo")
        elif cand_elo < inc_elo - c.elo_max_regress:
            reasons.append(
                f"ELO_REGRESSION: cand={cand_elo:.1f} < incumbent={inc_elo:.1f} - {c.elo_max_regress:.1f}"
            )

    char_details: dict[int, dict[str, Any]] = {}
    if per_char_elo and incumbent_agent is not None:
        for ch in chars:
            table_c = per_char_elo.get(int(ch)) or per_char_elo.get(str(ch))  # type: ignore[arg-type]
            if not table_c:
                continue
            ce = table_c.get(candidate_agent)
            ie = table_c.get(incumbent_agent)
            char_details[int(ch)] = dict(cand_elo=ce, incumbent_elo=ie)
            if ce is not None and ie is not None and ce < ie - c.elo_max_regress:
                reasons.append(
                    f"ELO_CHAR_REGRESSION[char={ch}]: cand={ce:.1f} < incumbent={ie:.1f} - {c.elo_max_regress:.1f}"
                )

    return len(reasons) == 0, reasons, dict(cand_elo=cand_elo, incumbent_elo=inc_elo, per_char=char_details)


def evaluate_l2_gate_v14(
    l2_report: dict[str, Any] | None,
    *,
    incumbent_l2_score: float | None = None,
    cfg: PromotionGateConfigV14 | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Universal + expanded L2 script benchmark gate (required for ALL shards, excludes legacy Reimu)."""
    c = cfg or PromotionGateConfigV14()
    reasons: list[str] = []
    if not l2_report:
        return False, ["L2_MISSING: universal + expanded L2 script benchmark is required for every shard"], {}

    # Reject if obsolete legacy Reimu leaked into the L2 legacy pool
    used_legacy = l2_report.get("legacy_pool") or []
    filtered_legacy = filter_legacy_pool_v14(used_legacy)
    if len(filtered_legacy) < len(used_legacy):
        reasons.append("L2_OBSOLETE_LEGACY_REIMU: obsolete legacy Reimu checkpoint must be excluded from L2")

    script_chars = l2_report.get("script_chars") or []
    if len(set(int(x) for x in script_chars)) < c.l2_min_script_chars:
        reasons.append(
            f"L2_SCRIPT_POOL_TOO_SMALL: {len(set(script_chars))} chars < {c.l2_min_script_chars}"
        )

    score = l2_report.get("l2_score")
    if score is None or not math.isfinite(float(score)):
        reasons.append("L2_SCORE_MISSING")
    else:
        score = float(score)
        if score < c.l2_min_wr:
            reasons.append(f"L2_FLOOR_FAIL: l2_score={score:.3f} < {c.l2_min_wr:.3f}")
        if incumbent_l2_score is not None and score < float(incumbent_l2_score) - c.l2_regress_max:
            reasons.append(
                f"L2_REGRESSION: l2_score={score:.3f} < best={float(incumbent_l2_score):.3f} - {c.l2_regress_max:.3f}"
            )

    return len(reasons) == 0, reasons, dict(l2_score=score, n_script_chars=len(set(script_chars)))


def evaluate_l3_gate_v14(
    l3: dict[str, Any] | None,
    *,
    cfg: PromotionGateConfigV14 | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Full L3 behavioral gates: dir_nll, k2_dir_nll, bullet_onset, crush_follow, multi-char Typhoon."""
    c = cfg or PromotionGateConfigV14()
    reasons: list[str] = []
    if not l3:
        return False, ["L3_MISSING: offline behavioral diagnostics required"], {}

    nll = l3.get("val_dir_nll")
    if nll is None or float(nll) > c.l3_dir_nll_max:
        reasons.append(f"L3_VAL_DIR_NLL: {nll} > {c.l3_dir_nll_max}")

    k2 = l3.get("k2_dir_nll")
    if k2 is not None and float(k2) > c.l3_k2_dir_nll_max:
        reasons.append(f"L3_K2_DIR_NLL: {k2} > {c.l3_k2_dir_nll_max}")

    b_onset = l3.get("bullet_onset_dP_gg")
    if b_onset is None or float(b_onset) < c.l3_bullet_onset_min_dp_gg:
        reasons.append(f"L3_BULLET_ONSET: dP_gg={b_onset} < {c.l3_bullet_onset_min_dp_gg}")

    crush = l3.get("crush_follow_model")
    if crush is None or float(crush) < c.l3_crush_follow_min:
        reasons.append(f"L3_CRUSH_FOLLOW: {crush} < {c.l3_crush_follow_min}")

    typh = l3.get("typhoon_blanked_rel")
    if typh is None or float(typh) > c.l3_typhoon_blanked_rel_max:
        reasons.append(f"L3_TYPHOON_REL: {typh} > {c.l3_typhoon_blanked_rel_max}")

    # Multi-character Typhoon non-retreat gate
    typh_by_char = l3.get("typhoon_retreat_by_char")
    if not isinstance(typh_by_char, dict) or len(typh_by_char) < c.l3_typhoon_min_chars:
        reasons.append(
            f"L3_TYPHOON_MULTICHAR_MISSING: evaluated={len(typh_by_char) if isinstance(typh_by_char, dict) else 0} "
            f"< {c.l3_typhoon_min_chars} chars"
        )
    else:
        for ch, rate in typh_by_char.items():
            if rate is None or float(rate) > c.l3_typhoon_retreat_max:
                reasons.append(
                    f"L3_TYPHOON_RETREAT[char={ch}]: retreat_rate={rate} > {c.l3_typhoon_retreat_max}"
                )

    return len(reasons) == 0, reasons, dict(l3)


def evaluate_l4_gate_v14(
    l4_metrics: dict[str, Any] | None,
    *,
    cfg: PromotionGateConfigV14 | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Expanded L4 diagnostics: base collapse + BE rate + self-crush + card-use/invalid-press + per-weather net HP."""
    c = cfg or PromotionGateConfigV14()
    reasons: list[str] = []
    if not l4_metrics:
        return False, ["L4_MISSING: online telemetry diagnostics required"], {}

    # Base collapse check (guard/turtle/spam/hold) via existing telemetry when core fields exist
    from .telemetry import collapse_findings
    base_findings = collapse_findings(l4_metrics, role="main")
    for cls, detail in base_findings:
        metric = str(detail).split("=", 1)[0].strip()
        if " " not in metric and l4_metrics.get(metric) is None:
            continue
        reasons.append(f"L4_{cls}: {detail}")

    rounds = int(l4_metrics.get("rounds_played", l4_metrics.get("rounds", 0)) or 0)
    block_eps = int(l4_metrics.get("self_guard_eps", 0) or 0)

    # 1. Border Escape (BE) rate
    be_per_round = l4_metrics.get("be_per_round")
    if be_per_round is None and rounds > 0 and l4_metrics.get("self_border_escapes") is not None:
        be_per_round = float(l4_metrics["self_border_escapes"]) / rounds
    if rounds >= c.l4_min_rounds and block_eps >= c.l4_be_min_block_eps:
        if be_per_round is None or float(be_per_round) < c.l4_min_be_per_round:
            reasons.append(f"L4_BE_COLLAPSE: be_per_round={be_per_round} < {c.l4_min_be_per_round}")

    # 2. Self-crush rate
    scpr = l4_metrics.get("self_crushes_per_round")
    if scpr is None and rounds > 0 and l4_metrics.get("self_true_crushes") is not None:
        scpr = float(l4_metrics["self_true_crushes"]) / rounds
    if rounds >= c.l4_min_rounds and scpr is not None and float(scpr) > c.l4_max_self_crush_per_round:
        reasons.append(f"L4_SELF_CRUSH_HIGH: self_crushes_per_round={float(scpr):.3f} > {c.l4_max_self_crush_per_round}")

    # 3. Card-use & invalid-press rate
    card_pm = l4_metrics.get("card_cast_per_min")
    if rounds >= c.l4_min_rounds and card_pm is not None and float(card_pm) < c.l4_min_card_cast_per_min:
        reasons.append(f"L4_CARD_USE_DEAD: card_cast_per_min={float(card_pm):.3f} < {c.l4_min_card_cast_per_min}")

    unready_rate = l4_metrics.get("unready_cast_rate")
    if unready_rate is not None and float(unready_rate) > c.l4_max_unready_cast_rate:
        reasons.append(
            f"L4_INVALID_CARD_PRESS: unready_cast_rate={float(unready_rate):.3f} > {c.l4_max_unready_cast_rate}"
        )

    # 4. Per-weather net HP / min (catches typhoon / cloudy / river_mist / sunshower disasters)
    weather_hp = l4_metrics.get("weather_net_hp_per_min") or {}
    if isinstance(weather_hp, dict):
        for wkey, net_hp in weather_hp.items():
            if net_hp is not None and float(net_hp) < c.l4_weather_net_hp_floor:
                reasons.append(
                    f"L4_WEATHER_BLEED[{wkey}]: net_hp_per_min={float(net_hp):.1f} < {c.l4_weather_net_hp_floor:.1f}"
                )

    summary = dict(
        rounds=rounds,
        be_per_round=be_per_round,
        self_crushes_per_round=scpr,
        card_cast_per_min=card_pm,
        unready_cast_rate=unready_rate,
        weather_net_hp_per_min=dict(weather_hp) if isinstance(weather_hp, dict) else {},
    )
    return len(reasons) == 0, reasons, summary


def evaluate_promotion_v14(
    *,
    candidate_agent: str,
    chars: list[int] | tuple[int, ...],
    same_table_elo: dict[str, float],
    l2_report: dict[str, Any] | None,
    l3_report: dict[str, Any] | None,
    l4_report: dict[str, Any] | None,
    h2h_by_char: dict[int, list[dict[str, Any]]] | None = None,
    incumbent_by_char: dict[int, dict[str, Any]] | None = None,
    per_char_elo: dict[int, dict[str, float]] | None = None,
    cfg: PromotionGateConfigV14 | None = None,
) -> PromotionDecisionV14:
    """Closed V14 promotion gate combining ALL 5 checks across every character in `chars`.

    Zero exemptions: universal/shard Mains MUST pass L2, same-table Elo, full L3, expanded L4,
    and mixed cross-cast+mirror H2H against any existing incumbent for each character.
    """
    c = cfg or PromotionGateConfigV14()
    blocked: list[str] = []
    details: dict[str, Any] = {}

    # Global behavioral gates (L4, L3, L2) must pass first
    l4_ok, l4_reasons, l4_det = evaluate_l4_gate_v14(l4_report, cfg=c)
    details["l4"] = l4_det
    if not l4_ok:
        blocked.extend(l4_reasons)

    l3_ok, l3_reasons, l3_det = evaluate_l3_gate_v14(l3_report, cfg=c)
    details["l3"] = l3_det
    if not l3_ok:
        blocked.extend(l3_reasons)

    inc_map = incumbent_by_char or {}
    # Find strictest incumbent L2 score across the candidate's characters (if any)
    inc_l2_scores = [
        float(inc_map[int(ch)]["l2_score"])
        for ch in chars
        if int(ch) in inc_map and inc_map[int(ch)].get("l2_score") is not None
    ]
    inc_l2_ref = max(inc_l2_scores) if inc_l2_scores else None
    l2_ok, l2_reasons, l2_det = evaluate_l2_gate_v14(l2_report, incumbent_l2_score=inc_l2_ref, cfg=c)
    details["l2"] = l2_det
    if not l2_ok:
        blocked.extend(l2_reasons)

    if blocked:
        return PromotionDecisionV14(passed=False, promoted_chars=[], blocked_reasons=blocked, gate_details=details)

    # Per-character same-table Elo + mixed cross-cast/mirror H2H gates
    promoted: list[int] = []
    per_char_details: dict[int, Any] = {}
    h2h_map = h2h_by_char or {}

    for ch in [int(x) for x in chars]:
        inc = inc_map.get(ch)
        inc_agent = inc.get("agent") if inc else None

        elo_ok, elo_reasons, elo_det = evaluate_elo_gate_v14(
            candidate_agent,
            inc_agent,
            same_table_elo,
            chars=[ch],
            per_char_elo=per_char_elo,
            cfg=c,
        )
        ch_reasons = list(elo_reasons)
        h2h_det: dict[str, Any] = {}
        if inc is not None:
            rows = h2h_map.get(ch) or h2h_map.get(str(ch), [])  # type: ignore[arg-type]
            h2h_ok, h2h_reasons, h2h_det = evaluate_mixed_h2h_v14(rows, p1_char=ch, cfg=c)
            if not h2h_ok:
                ch_reasons.extend(f"[char={ch}] {r}" for r in h2h_reasons)
        else:
            h2h_ok = True

        per_char_details[ch] = dict(elo=elo_det, h2h=h2h_det, passed=(elo_ok and h2h_ok), reasons=ch_reasons)
        if elo_ok and h2h_ok:
            promoted.append(ch)
        else:
            blocked.extend(ch_reasons)

    details["per_char"] = per_char_details
    return PromotionDecisionV14(
        passed=len(promoted) > 0 and len(blocked) == 0,
        promoted_chars=promoted,
        blocked_reasons=blocked,
        gate_details=details,
    )
