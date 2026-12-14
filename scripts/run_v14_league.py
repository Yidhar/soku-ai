"""V14 Archetype-Shard Population League CLI & Coordinator.

Upgrades over run_v13_league.py:
  - 4-5 Archetype Main Shards (default 5 shards x 4 chars covering all 20 Soku characters, each
    training against all 20 characters with pure zero-sum minimal_v1 taken_weight=1.0).
  - Shard-Seeded Exploiters: warm-started from matching strong Main shard while KL stays anchored
    strictly to the human BC v14 model.
  - RL^2 Multi-Style Human-BC Persona Zoo config & opponent mix (rushdown / turtle / back_roll /
    reversal_heavy / card_greedy) to drive `h_slow` + `OpponentProfile` in-match adaptation.
  - Closed Promotion Gates (`evaluate_promotion_v14`):
    * Mixed cross-cast + mirror H2H (no mirror-only loophole)
    * All-20-character same-table Elo anti-regression (no universal exemption, no -40 ratchet)
    * Universal + expanded L2 script benchmark (excluding obsolete legacy Reimu)
    * Full L3 (`bullet_onset`, `crush_follow`, multi-char Typhoon non-retreat)
    * Expanded L4 (BE rate, self-crush rate, card-use / invalid-press rate, per-weather net HP)
  - All 3 V13 silent bugs permanently eliminated:
    * `--no-exploiter-bonus` always emitted on Block 1 AND Block 2+ resume
    * LX freeze evaluation samples strictly WITHOUT replacement and excludes weak BC anchors
    * Inter-round dead-frame NOOP fast-forward & standby task verification enabled
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from soku_ai.v14_league import (
    ALL_CHARS,
    ANCHOR_ELO,
    EXPANDED_L2_SCRIPT_CHARS,
    PromotionDecisionV14,
    PromotionGateConfigV14,
    RL2PersonaZooSampler,
    bradley_terry_v14,
    build_mixed_h2h_jobs,
    default_persona_zoo_config,
    default_v14_learners,
    evaluate_promotion_v14,
    filter_legacy_pool_v14,
    resolve_exploiter_init_and_anchor,
)


def default_v14_placements(vms: int = 6, n_shards: int = 5) -> dict[str, list[str]]:
    """Assign all V14 learners (Mains + shard-seeded MX + LX) across `vms` machines."""
    learners = [l["name"] for l in default_v14_learners(n_shards)]
    if vms <= 1:
        return {"vm1": learners}
    buckets: dict[str, list[str]] = {f"vm{i + 1}": [] for i in range(vms)}
    for i, name in enumerate(learners):
        buckets[f"vm{(i % vms) + 1}"].append(name)
    return buckets


class V14Store:
    """Atomic local JSON + checkpoint store for the V14 league."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, rel: str) -> Path:
        return self.root / rel

    def read_json(self, rel: str, default=None):
        p = self.path(rel)
        try:
            return json.loads(p.read_text(encoding="utf8"))
        except (OSError, ValueError):
            return default

    def write_json(self, rel: str, obj: Any):
        p = self.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(obj, indent=1), encoding="utf8")
        tmp.replace(p)


class V14Learner:
    """V14 learner command builder & block state machine (shard Mains, shard-seeded MX, LX)."""

    def __init__(self, store: V14Store, name: str, work: str | Path):
        self.store = store
        self.name = name
        self.cfg = store.read_json("config.json")
        if self.cfg is None:
            raise FileNotFoundError(f"{store.path('config.json')}: run `init` first")
        self.spec = next(l for l in self.cfg["learners"] if l["name"] == name)
        self.work = Path(work) / name
        self.work.mkdir(parents=True, exist_ok=True)
        self.state_path = self.work / "state.json"
        try:
            self.s = json.loads(self.state_path.read_text(encoding="utf8"))
        except (OSError, ValueError):
            self.s = dict(generation=0, restarts=0, block=0, lr_scale=1.0, kl_scale=1.0, status="new")

    @property
    def out(self) -> Path:
        return self.work / f"g{self.s['generation']}r{self.s['restarts']}"

    def args(
        self,
        pool_paths: list[str],
        targets: list[str],
        updates: int,
        *,
        shard_checkpoints: dict[str, str] | None = None,
        shard_elos: dict[str, float] | None = None,
    ) -> list[str]:
        """Build CLI args for a V14 PPO training block.

        Guarantees:
          - Pure zero-sum `minimal_v1` reward profile
          - `chunk=128` SMDP dual-horizon BPTT
          - Shard-seeded Exploiters warm-start from their strong shard while `--kl-anchor` stays BC
          - `--no-exploiter-bonus` emitted on EVERY block (Block 1 AND Block 2+ resume)
          - RL^2 persona zoo path passed when configured
        """
        c, sp, s = self.cfg, self.spec, self.s
        role = sp["role"]
        latest = self.out / "latest.pt"
        bc_anchor = str(self.store.path(c["anchor_rel"]))

        seed_info = resolve_exploiter_init_and_anchor(
            sp, shard_checkpoints or {}, bc_anchor, shard_elos=shard_elos
        )

        a: list[Any] = ["--out-dir", self.out, "--updates", int(updates)]
        if latest.exists():
            a += ["--init-from", latest, "--kl-anchor", seed_info["kl_anchor"]]
        else:
            if role != "main" and seed_info["init_from"] != bc_anchor:
                a += ["--fresh"]
            a += [
                "--init-from", seed_info["init_from"],
                "--kl-anchor", seed_info["kl_anchor"],
                "--opponents", ",".join(map(str, ALL_CHARS)),
                "--p1-chars", ",".join(map(str, sp["chars"])),
                "--schedule", "exploiter" if role == "main_exploiter" else "league",
            ]

        # Permanent fix: ALWAYS disable exploiter bonus on Block 1 AND Block 2+ resume
        if role == "main_exploiter":
            a += ["--no-exploiter-bonus"]
            if targets:
                a += ["--target", *[str(self.store.path(t)) for t in targets]]
        else:
            a += [
                "--bc-anchor-frac", c["bc_anchor_frac"] if role == "main" else c["lx_anchor_frac"],
                "--pfsp-hard-frac", c["pfsp_hard_frac"],
            ]
            if pool_paths:
                a += ["--opponent-pool", *[str(self.store.path(p)) for p in pool_paths]]

        if c.get("persona_zoo_frac", 0.0) > 0 and role == "main":
            a += ["--persona-zoo-frac", c["persona_zoo_frac"]]

        kl0 = sp.get("kl_coef", c["kl_coef"]) * s["kl_scale"]
        kl1 = sp.get("kl_final", c["kl_final"]) * s["kl_scale"]
        a += [
            "--collapse-role", role,
            "--reward-profile", "minimal_v1",
            "--chunk", c.get("chunk", 128),
            "--rollout-steps", c.get("rollout_steps", 1024),
            "--lr", c["lr"] * s["lr_scale"],
            "--kl-coef", kl0,
            "--kl-final", kl1,
            "--entropy-coef", sp.get("entropy", c["entropy"]),
            "--com-fraction", 0,
            "--auto-stop",
            "--auto-stop-mode", "collapse_only",
        ]
        return [str(x) for x in a] + list(c.get("train_args") or [])


class V14Coordinator:
    """Coordinator for the V14 Archetype-Shard League with closed promotion gates & bug-free LX sampling."""

    def __init__(self, store: V14Store, gate_cfg: PromotionGateConfigV14 | None = None):
        self.store = store
        self.cfg = store.read_json("config.json")
        if self.cfg is None:
            raise FileNotFoundError(f"{store.path('config.json')}: run `init` first")
        self.gate_cfg = gate_cfg or PromotionGateConfigV14()
        self.s = store.read_json("coordinator.json") or dict(
            best={}, shard_best={}, frozen=[], elo_games=[], generation={}
        )

    def save(self):
        self.store.write_json("coordinator.json", self.s)

    def pool(self) -> dict[str, Any]:
        return self.store.read_json("pool.json") or dict(
            entries=[
                dict(
                    name="anchor",
                    path=self.cfg["anchor_rel"],
                    kind="anchor",
                    chars=list(ALL_CHARS),
                )
            ]
        )

    def sample_lx_rivals(self, pool: dict[str, Any], lx_name: str, milestone_path: str) -> list[dict[str, Any]]:
        """Sample LX freeze-check rivals strictly WITHOUT replacement, excluding weak BC anchors."""
        cand_all = [e for e in pool.get("entries", []) if e.get("owner") != lx_name]
        cand = [
            e for e in cand_all
            if e.get("kind") not in ("anchor", "bc", "bc_anchor", "persona_bc") and e.get("name") != "anchor"
        ]
        if not cand:
            cand = cand_all
        n_pick = min(int(self.cfg.get("lx_rivals", 8)), len(cand))
        rng = random.Random(f"{self.cfg.get('seed', 14)}|lx_sample|{milestone_path}")
        return rng.sample(cand, n_pick)

    def shard_checkpoints_and_elos(self) -> tuple[dict[str, str], dict[str, float]]:
        """Latest promoted/strong checkpoint and Elo per Main shard (for shard-seeded Exploiters)."""
        ckpts = {k: v["path"] for k, v in self.s.get("shard_best", {}).items() if v.get("path")}
        elos = {k: float(v.get("elo", ANCHOR_ELO)) for k, v in self.s.get("shard_best", {}).items()}
        return ckpts, elos

    def evaluate_main_promotion(
        self,
        learner_name: str,
        milestone_path: str,
        chars: list[int],
        new_elo_games: list[tuple[str, str, float]],
        *,
        l2_report: dict[str, Any] | None,
        l3_report: dict[str, Any] | None,
        l4_report: dict[str, Any] | None,
        h2h_by_char: dict[int, list[dict[str, Any]]] | None = None,
        per_char_elo_games: dict[int, list[tuple[str, str, float]]] | None = None,
    ) -> PromotionDecisionV14:
        """Record L1 games onto the unified table, compute same-table Elo, and apply all V14 promotion gates."""
        agent = f"{learner_name}/{Path(milestone_path).stem}"
        games = [tuple(g[:3]) for g in self.s.get("elo_games", []) if g[0] != agent]
        games.extend((a, b, float(s)) for a, b, s in new_elo_games)
        self.s["elo_games"] = [list(g) for g in games]
        same_table_elo = bradley_terry_v14(games, anchor="anchor", anchor_elo=ANCHOR_ELO)

        per_char_elo: dict[int, dict[str, float]] | None = None
        if per_char_elo_games:
            per_char_elo = {
                int(ch): bradley_terry_v14(cg, anchor="anchor", anchor_elo=ANCHOR_ELO)
                for ch, cg in per_char_elo_games.items()
            }

        incumbent_by_char = {
            int(ch): self.s["best"][str(ch)]
            for ch in chars
            if str(ch) in self.s.get("best", {})
        }

        decision = evaluate_promotion_v14(
            candidate_agent=agent,
            chars=chars,
            same_table_elo=same_table_elo,
            l2_report=l2_report,
            l3_report=l3_report,
            l4_report=l4_report,
            h2h_by_char=h2h_by_char,
            incumbent_by_char=incumbent_by_char,
            per_char_elo=per_char_elo,
            cfg=self.gate_cfg,
        )

        cand_elo = same_table_elo.get(agent, ANCHOR_ELO)
        l2_score = (l2_report or {}).get("l2_score")
        for ch in decision.promoted_chars:
            rec = dict(
                char=ch,
                path=milestone_path,
                owner=learner_name,
                agent=agent,
                elo=cand_elo,
                l2_score=l2_score,
                t=time.time(),
            )
            self.s.setdefault("best", {})[str(ch)] = rec
            self.store.write_json(f"best/{ch}.json", rec)

        if decision.promoted_chars:
            self.s.setdefault("shard_best", {})[learner_name] = dict(
                path=milestone_path,
                agent=agent,
                elo=cand_elo,
                promoted_chars=list(decision.promoted_chars),
                t=time.time(),
            )
        self.save()
        return decision

    def make_h2h_jobs(self, char: int, rival_path: str, total_games: int = 40, seed: int = 14):
        return build_mixed_h2h_jobs(char, rival_path, total_games=total_games, seed=seed)


def init_v14_config(args: argparse.Namespace) -> dict[str, Any]:
    learners = default_v14_learners(args.shards)
    placement = default_v14_placements(args.vms, args.shards)
    personas = [
        dict(
            name=p.name,
            style=p.style,
            checkpoint_path=p.checkpoint_path,
            chars=list(p.chars),
            weight=p.weight,
            cluster_metrics=dict(p.cluster_metrics),
        )
        for p in default_persona_zoo_config(args.persona_dir)
    ]
    legacy_clean = filter_legacy_pool_v14(args.legacy_pool)
    return dict(
        version="v14",
        n_shards=int(args.shards),
        anchor_rel="anchor/" + Path(args.anchor).name,
        learners=learners,
        placement=placement,
        personas=personas,
        persona_zoo_frac=float(args.persona_zoo_frac),
        bc_anchor_frac=float(args.bc_anchor_frac),
        lx_anchor_frac=float(args.lx_anchor_frac),
        pfsp_hard_frac=float(args.pfsp_hard_frac),
        reward_profile="minimal_v1",
        taken_weight=1.0,
        chunk=int(args.chunk),
        rollout_steps=int(args.rollout_steps),
        lr=float(args.lr),
        kl_coef=float(args.kl_coef),
        kl_final=float(args.kl_final),
        entropy=float(args.entropy),
        lx_rivals=int(args.lx_rivals),
        l2_script_chars=list(EXPANDED_L2_SCRIPT_CHARS),
        legacy_pool=legacy_clean,
        seed=int(args.seed),
        train_args=list(args.train_args or []),
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init", help="initialize a V14 archetype-shard league config.json")
    i.add_argument("--store", type=Path, required=True)
    i.add_argument("--anchor", required=True)
    i.add_argument("--shards", type=int, choices=(4, 5), default=5)
    i.add_argument("--vms", type=int, default=6)
    i.add_argument("--persona-dir", default="data/v14/personas")
    i.add_argument("--persona-zoo-frac", type=float, default=0.20)
    i.add_argument("--bc-anchor-frac", type=float, default=0.10)
    i.add_argument("--lx-anchor-frac", type=float, default=0.05)
    i.add_argument("--pfsp-hard-frac", type=float, default=0.70)
    i.add_argument("--chunk", type=int, default=128)
    i.add_argument("--rollout-steps", type=int, default=1024)
    i.add_argument("--lr", type=float, default=2e-5)
    i.add_argument("--kl-coef", type=float, default=0.05)
    i.add_argument("--kl-final", type=float, default=0.025)
    i.add_argument("--entropy", type=float, default=0.0005)
    i.add_argument("--lx-rivals", type=int, default=8)
    i.add_argument("--legacy-pool", nargs="*", default=[])
    i.add_argument("--seed", type=int, default=14)
    i.add_argument("train_args", nargs=argparse.REMAINDER)

    pl = sub.add_parser("plan", help="print V14 archetype-shard placement and launch plan")
    pl.add_argument("--store", type=Path, required=True)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    st = V14Store(args.store)
    if args.cmd == "init":
        cfg = init_v14_config(args)
        st.write_json("config.json", cfg)
        print(json.dumps(dict(event="v14_league_initialized", shards=cfg["n_shards"], learners=len(cfg["learners"]))))
        return 0
    if args.cmd == "plan":
        cfg = st.read_json("config.json")
        if cfg is None:
            raise SystemExit(f"missing {st.path('config.json')}")
        for vm, ls in cfg["placement"].items():
            print(f"# {vm}: {', '.join(ls)}")
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
