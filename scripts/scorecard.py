"""Reproducible Graduation Benchmark Scorecard (Candidate vs v8 BC Anchor vs v4_backup Prod vs Human Band).

Mandatory gate before promoting any checkpoint into data/roster_models/.
Never hides regressions: every metric delta vs v4_backup is rendered explicitly with [REGR] tags.
"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_bc import DEFAULT_PROBES_PATH, evaluate_probes
from soku_ai.evaluation import evaluate
from soku_ai.model import checkpoint_feature_version, checkpoint_infer_elo
from soku_ai.policy import InferenceSpec, checkpoint_character, load_policy
from soku_ai.router import CHARACTER_NAMES
from soku_ai.telemetry import _combine_suite_reports, evaluate_ppo_best_gate

V4_BACKUP_DIR = Path("data/roster_models_v4_backup")
DEFAULT_V4_BASELINE = Path("data/v4_baseline_scorecard.json")
HARD_NEURAL_8_IDS = (0, 1, 2, 4, 6, 8, 13, 18)  # 0 BC sandbags, 0 weak <50% v4 models
FULL_LUNATIC_ROSTER = tuple(range(20))

HUMAN_BAND = {
    "block_vs_hit_ratio": "0.44-0.74 (0.57)",
    "guard_rate": "4.8-9.3% (7.1%)",
    "guard_crush_hit_rate": "~80.3%",
    "guard_crush_combo_rate": "~55-70%",
    "combo_conversion_rate": "~64.6%",
    "avg_opening_dmg": "~1111",
    "far_whiff_a_per_min": "~0.20/m",
    "far_whiff_a_share": "~0.5%",
    "a_hold_gt10f_rate": "< 5.0%",
    "key_changes_per_sec": "6.0-16.0 (7.6)",
    "dir_flips_per_sec": "~0.18/s",
    "card_cast_per_min": "2.0-4.6/m",
    "card_cycle_per_min": "~4.8/m",
}


def _file_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _load_v4_manifest(v4_dir: Path = V4_BACKUP_DIR) -> dict:
    p = v4_dir / "manifest.json"
    return json.loads(p.read_text(encoding="utf8")) if p.is_file() else {}


def _hard_neural_pool_paths(v4_dir: Path = V4_BACKUP_DIR) -> list[str]:
    paths = []
    for cid in HARD_NEURAL_8_IDS:
        cp = v4_dir / f"char_{cid}.pt"
        if not cp.is_file():
            raise FileNotFoundError(f"missing hard neural anchor: {cp}")
        paths.append(str(cp.resolve()))
    return paths


def _call_evaluate(checkpoint: str | Path, *, spec: InferenceSpec, p1_char: int,
                   matches: int, workers: int, seed: int,
                   difficulty: int = 3, opponents=FULL_LUNATIC_ROSTER,
                   target: str | None = None, target_char: int | None = None,
                   eval_pool: list[str] | None = None) -> dict:
    """Adaptive wrapper over soku_ai.evaluation.evaluate supporting both legacy and v8 signatures."""
    sig = inspect.signature(evaluate).parameters
    kw = dict(
        matches=matches,
        workers=workers,
        difficulty=difficulty,
        opponents=opponents,
        use_macro=spec.use_macro,
        deterministic=False,
        seed=seed,
        target=target,
        temperature=spec.temperature,
        btn_temperature=spec.btn_temperature,
        p1_char=p1_char,
        target_char=target_char,
        aggression=spec.aggression,
        eval_pool=eval_pool,
    )
    if "p1_spec" in sig:
        kw["p1_spec"] = spec
    elif "spec" in sig:
        kw["spec"] = spec
    if "btn_floor" in sig:
        kw["btn_floor"] = spec.btn_floor
    if "guard_gate" in sig:
        kw["guard_gate"] = spec.guard_gate
    if "far_a_floor" in sig:
        kw["far_a_floor"] = spec.far_a_floor
    if "prod_parity" in sig:
        kw["prod_parity"] = True
    if "allow_bc_eval" in sig:
        kw["allow_bc_eval"] = False
    return evaluate(str(checkpoint), **kw)


def _spec_for_checkpoint(ckpt_path: Path, *, manifest_entry: dict | None = None) -> tuple[dict, InferenceSpec]:
    _, _, ck = load_policy(ckpt_path)
    overrides = {}
    if manifest_entry:
        for k in ("temperature", "btn_temperature", "btn_floor", "guard_gate", "far_a_floor", "aggression", "use_macro"):
            if k in manifest_entry and manifest_entry[k] is not None:
                overrides[k] = manifest_entry[k]
    overrides.setdefault("use_macro", True)
    spec = InferenceSpec.from_checkpoint(ck, **overrides)
    return ck, spec


def _worst_matchups(eval_rep: dict | None, k: int = 3) -> list[dict]:
    if not eval_rep or not eval_rep.get("matches"):
        return []
    rows = eval_rep["matches"]
    ranked = sorted(
        rows,
        key=lambda r: (r["score"][0] - r["score"][1], float(r.get("avg_hp_diff") or 0.0)),
    )
    out = []
    for r in ranked[:k]:
        cid = int(r["opponent"])
        out.append(dict(
            opponent=cid,
            name=CHARACTER_NAMES.get(cid, str(cid)),
            score=r["score"],
            avg_hp_diff=round(float(r.get("avg_hp_diff") or 0.0), 1),
            guard_rate=round(float(r.get("guard_rate") or 0.0), 4),
            block_vs_hit_ratio=r.get("block_vs_hit_ratio"),
        ))
    return out


def compute_graduation_verdict(
    *,
    p1_char: int,
    zslun_rep: dict | None,
    neural_rep: dict | None,
    h2h_rep: dict | None,
    probe_rep: dict | None,
    v4_ref: dict | None = None,
) -> dict:
    """Un-bypassable PROMOTE / HOLD / REJECT decision with explicit regression flags."""
    gate = evaluate_ppo_best_gate(
        neural_rep, zslun_rep, probe_rep, p1_char=p1_char, production_mode=True
    )
    regressions: list[str] = []
    blockers: list[str] = [
        ("online suites skipped (--offline-only); cannot PROMOTE" if r == "online_eval_missing" else r)
        for r in gate["reasons"]
    ]

    v4_zs_wins = None
    if v4_ref:
        v4_zs = v4_ref.get("zslun") or {}
        if "bo3_wins" in v4_zs:
            v4_zs_wins = int(v4_zs["bo3_wins"])
        elif "zero_shot_lunatic_rate" in v4_ref:
            v4_zs_wins = round(float(v4_ref["zero_shot_lunatic_rate"]) * 20)

    cand_zs_wins = int(zslun_rep["bo3_wins"]) if (zslun_rep and "bo3_wins" in zslun_rep) else None
    if cand_zs_wins is not None and v4_zs_wins is not None:
        if cand_zs_wins < v4_zs_wins - 1:
            msg = f"ZSLun regression: {cand_zs_wins}/20 vs v4 {v4_zs_wins}/20 (delta={cand_zs_wins - v4_zs_wins:+d})"
            regressions.append(msg)
            blockers.append(msg)

    h2h_wr = float(h2h_rep["bo3_win_rate"]) if (h2h_rep and "bo3_win_rate" in h2h_rep) else None
    if h2h_wr is not None and h2h_wr < 0.50:
        msg = f"H2H vs v4_backup={h2h_wr:.1%} < 50.0%"
        regressions.append(msg)
        blockers.append(msg)

    # Check single-metric telemetry regressions vs v4_ref (always surfaced, never hidden)
    comb = _combine_suite_reports(neural_rep, zslun_rep)
    v4_comb = (v4_ref or {}).get("combined") or {}
    if v4_comb:
        if (comb.get("block_vs_hit_ratio") is not None and v4_comb.get("block_vs_hit_ratio") is not None
                and comb["block_vs_hit_ratio"] < v4_comb["block_vs_hit_ratio"] - 0.10):
            regressions.append(
                f"block_vs_hit_ratio dropped {v4_comb['block_vs_hit_ratio']:.3f} -> {comb['block_vs_hit_ratio']:.3f}"
            )
        if (comb.get("combo_conversion_rate") is not None and v4_comb.get("combo_conversion_rate") is not None
                and comb["combo_conversion_rate"] < v4_comb["combo_conversion_rate"] - 0.10):
            regressions.append(
                f"combo_conversion_rate dropped {v4_comb['combo_conversion_rate']:.3f} -> {comb['combo_conversion_rate']:.3f}"
            )
        if (comb.get("far_whiff_a_per_min") is not None and v4_comb.get("far_whiff_a_per_min") is not None
                and comb["far_whiff_a_per_min"] > max(1.0, v4_comb["far_whiff_a_per_min"] * 1.5)):
            regressions.append(
                f"far_whiff_a/m worsened {v4_comb['far_whiff_a_per_min']:.2f} -> {comb['far_whiff_a_per_min']:.2f}"
            )

    if len(blockers) == 0:
        verdict = "PROMOTE"
    else:
        # Critical red-line failures force REJECT; minor borderline misses give HOLD.
        critical_tokens = (
            "block_vs_hit_ratio", "guard_rate", "sw_", "copy_prev", "screen_vs_memory",
            "threat_p_", "a_hold_gt10f_rate", "entropy=", "top3=",
        )
        has_critical = any(any(tok in r for tok in critical_tokens) for r in blockers)
        severe_zs = (cand_zs_wins is not None and v4_zs_wins is not None and cand_zs_wins <= v4_zs_wins - 3)
        severe_h2h = (h2h_wr is not None and h2h_wr < 0.40)
        verdict = "REJECT" if (has_critical or severe_zs or severe_h2h or len(blockers) > 2) else "HOLD"

    return dict(
        verdict=verdict,
        passed_hard_gate=gate["passed"],
        composite_score=gate["score"],
        blockers=blockers,
        advisories=list(gate.get("advisories", [])),
        human_gap=list(gate.get("human_gap", [])),
        regressions=regressions,
    )


def _fmt(v, fmt=".3f", pct=False):
    if v is None:
        return "N/A"
    if isinstance(v, str):
        return v
    return f"{v:.1%}" if pct else format(v, fmt)


def _delta_str(cand, ref, *, higher_is_better: bool = True, fmt: str = "+.3f", pct: bool = False, tol: float = 0.02):
    if cand is None or ref is None:
        return "—"
    d = cand - ref
    s = f"{d:+.1%}" if pct else format(d, fmt)
    regr = (d < -tol) if higher_is_better else (d > tol)
    return f"**{s} [REGR]**" if regr else s


def render_markdown(card: dict) -> str:
    ch = card["p1_char"]
    cname = CHARACTER_NAMES.get(ch, str(ch))
    v = card["decision"]
    cand_c = card.get("combined") or {}
    v4_ref = card.get("v4_reference") or {}
    v4_c = v4_ref.get("combined") or {}
    bc_p = card.get("bc_anchor_probes") or {}
    cand_p = card.get("probes") or {}
    v4_p = v4_ref.get("probes") or {}

    lines = [
        f"# Graduation Scorecard: `{cname}` (char `{ch}`) — Verdict: **`{v['verdict']}`**",
        "",
        "## 1. Provenance",
        f"- **Candidate**: `{card['checkpoint']}` (`sha256={card['checkpoint_sha256'][:12]}`, `fv={card['feature_version']}`, `updates={card.get('updates')}`)",
        f"- **Inference Spec**: `{json.dumps(card['inference_spec'])}`",
        f"- **Probes**: `{card.get('probes_path')}` (`leakage_overlap={cand_p.get('leakage_overlap')}`)",
        f"- **Seed**: `{card['seed']}` | **Composite Score**: `{v['composite_score']:.4f}`",
        "",
    ]
    if v["blockers"]:
        lines.append("### Gate Blockers / Failures")
        for b in v["blockers"]:
            lines.append(f"- **FAIL**: {b}")
        lines.append("")
    if v.get("advisories"):
        lines.append("### Advisories (reported, not blocking)")
        for b in v["advisories"]:
            lines.append(f"- {b}")
        lines.append("")
    if v["regressions"]:
        lines.append("### Explicit Regressions vs `v4_backup`")
        for r in v["regressions"]:
            lines.append(f"- **[REGR]**: {r}")
        lines.append("")

    # Table 2: Strength
    zs = card.get("zslun") or {}
    neu = card.get("neural_8") or {}
    h2h = card.get("h2h_vs_v4") or {}
    v4_zs = v4_ref.get("zslun") or {}
    v4_neu = v4_ref.get("neural_8") or {}
    lines += [
        "## 2. Strength Benchmarks (0 BC Sandbags, Production Parity)",
        "| Suite | Candidate | v4_backup Prod | Δ vs v4 |",
        "|---|---:|---:|---:|",
        f"| **20-Char ZSLun BO3** | {zs.get('bo3_wins', 'N/A')}/{zs.get('total', 20)} ({_fmt(zs.get('bo3_win_rate'), pct=True)}) | "
        f"{v4_zs.get('bo3_wins', v4_ref.get('zero_shot_lunatic_bo3', 'N/A'))} ({_fmt(v4_zs.get('bo3_win_rate', v4_ref.get('zero_shot_lunatic_rate')), pct=True)}) | "
        f"{_delta_str(zs.get('bo3_win_rate'), v4_zs.get('bo3_win_rate', v4_ref.get('zero_shot_lunatic_rate')), pct=True, tol=0.05)} |",
        f"| **20-Char ZSLun HP Diff** | {_fmt(zs.get('avg_hp_diff'), '+.0f')} | {_fmt(v4_zs.get('avg_hp_diff', v4_ref.get('zero_shot_hp_diff')), '+.0f')} | "
        f"{_delta_str(zs.get('avg_hp_diff'), v4_zs.get('avg_hp_diff', v4_ref.get('zero_shot_hp_diff')), fmt='+.0f', tol=300)} |",
        f"| **8-Char Hard Neural BO3** | {neu.get('bo3_wins', 'N/A')}/{neu.get('total', 8)} ({_fmt(neu.get('bo3_win_rate'), pct=True)}) | "
        f"{v4_neu.get('bo3_wins', 'N/A')}/{v4_neu.get('total', 8)} ({_fmt(v4_neu.get('bo3_win_rate'), pct=True)}) | "
        f"{_delta_str(neu.get('bo3_win_rate'), v4_neu.get('bo3_win_rate'), pct=True, tol=0.05)} |",
        f"| **BO10 H2H Mirror vs v4** | {h2h.get('bo3_wins', 'N/A')}/{h2h.get('total', 10)} ({_fmt(h2h.get('bo3_win_rate'), pct=True)}) | 50.0% baseline | "
        f"{_delta_str(h2h.get('bo3_win_rate'), 0.50, pct=True, tol=0.001)} |",
        "",
    ]
    worst = card.get("zslun_worst3") or []
    if worst:
        lines.append("**ZSLun Worst-3 Matchups**: " + ", ".join(
            f"{w['name']}({w['opponent']}) `{w['score'][0]}:{w['score'][1]}` HP={w['avg_hp_diff']:+.0f} grd={w['guard_rate']:.3f}"
            for w in worst
        ))
        lines.append("")

    # Table 3: Real-Skill Combat Telemetry
    lines += [
        "## 3. Real-Skill Combat Telemetry (Combined ZSLun + Hard Neural)",
        "| Metric | Candidate | v4_backup Prod | Δ vs v4 | Human Band |",
        "|---|---:|---:|---:|---|",
    ]
    tele_rows = [
        ("block_vs_hit_ratio", "block_vs_hit_ratio", True, ".3f", False, 0.05),
        ("guard_rate", "guard_rate", True, ".4f", True, 0.01),
        ("guard_crush_hit_rate", "guard_crush_hit_rate", True, ".3f", True, 0.05),
        ("guard_crush_combo_rate", "guard_crush_combo_rate", True, ".3f", True, 0.05),
        ("combo_conversion_rate", "combo_conversion_rate", True, ".3f", True, 0.05),
        ("avg_opening_dmg", "avg_opening_dmg", True, ".0f", False, 100.0),
        ("far_whiff_a_per_min", "far_whiff_a_per_min", False, ".2f", False, 0.30),
        ("far_whiff_a_share", "far_whiff_a_share", False, ".3f", True, 0.02),
        ("a_hold_gt10f_rate", "a_hold_gt10f_rate", False, ".3f", True, 0.01),
        ("entropy", "entropy", True, ".2f", False, 0.30),
        ("top3", "top3", False, ".3f", False, 0.08),
        ("key_changes_per_sec", "key_changes_per_sec", False, ".2f", False, 3.0),
        ("dir_flips_per_sec", "dir_flips_per_sec", False, ".3f", False, 0.15),
        ("bc_to_a_ratio", "bc_to_a_ratio", False, ".2f", False, 2.0),
        ("distance", "distance", False, ".0f", False, 80.0),
        ("passive_rate", "passive_rate", False, ".3f", True, 0.04),
        ("self_crushes_per_round", "self_crushes_per_round", False, ".2f", False, 0.15),
        ("card_cast_per_min", "card_cast_per_min", True, ".2f", False, 0.5),
        ("card_cycle_per_min", "card_cycle_per_min", True, ".2f", False, 0.5),
    ]
    for label, key, hib, fmt, pct, tol in tele_rows:
        cv = cand_c.get(key)
        rv = v4_c.get(key)
        lines.append(
            f"| `{label}` | {_fmt(cv, fmt, pct)} | {_fmt(rv, fmt, pct)} | "
            f"{_delta_str(cv, rv, higher_is_better=hib, fmt='+'+fmt, pct=pct, tol=tol)} | {HUMAN_BAND.get(key, '—')} |"
        )
    lines.append("")

    # Table 4: Offline Situation Probes & 15s State-Swap Screen Reactivity
    lines += [
        "## 4. Offline Situation Probes & 15s State-Swap Screen-Reactivity",
        "| Probe Metric | Candidate | v8 BC Anchor | v4_backup Prod | Δ vs v4 |",
        "|---|---:|---:|---:|---:|",
    ]
    def _g(d, path):
        cur = d
        for part in path.split("."):
            if not isinstance(cur, dict):
                return None
            cur = cur.get(part)
        return cur

    probe_rows = [
        ("sw.same_action_rate", "state_swap.same_action_rate", False, ".3f"),
        ("sw.same_dir_rate", "state_swap.same_dir_rate", False, ".3f"),
        ("sw.ind_same_dir", "state_swap.ind_same_dir", False, ".3f"),
        ("sw.stay_on_diff", "state_swap.stay_on_diff", False, ".3f"),
        ("sw.to_new_1f", "state_swap.to_new_1f", True, ".3f"),
        ("sw.to_new_4f", "state_swap.to_new_4f", True, ".3f"),
        ("sw.tv_dir", "state_swap.tv_dir", True, ".3f"),
        ("sw.js_dir_bits", "state_swap.js_dir_bits", True, ".3f"),
        ("sw.tv_btn", "state_swap.tv_btn", True, ".3f"),
        ("sw.screen_vs_memory_ratio", "state_swap.screen_vs_memory_ratio", True, ".2f"),
        ("sw.copy_prev_swap", "state_swap.copy_prev_swap", False, ".3f"),
        ("dc.copy_prev_prob_chg", "dir_change.copy_prev_prob_chg", False, ".3f"),
        ("dc.onset_dir_acc", "dir_change.onset_dir_acc", True, ".3f"),
        ("tb.p_back", "threat_block.p_back", True, ".3f"),
        ("tb.p_clean_block", "threat_block.p_clean_block", True, ".3f"),
        ("tb.threat_lift", "threat_block.threat_lift", True, "+.3f"),
        ("A.close_to_far_ratio", "close_far_a.close_to_far_ratio", True, ".2f"),
        ("A.p_far_a", "close_far_a.p_far_a", False, ".4f"),
        ("crush_cf.delta_p_aggro", "crush_cf.delta_p_aggro", True, "+.3f"),
        ("crush_cf.delta_p_back", "crush_cf.delta_p_back", False, "+.3f"),
        ("card.cast_ready_ratio", "card_probe.cast_ready_ratio", True, ".2f"),
        ("bounds.max_abs_numeric", "bounds.max_abs_numeric", False, ".2f"),
        ("bounds.max_abs_obj_feat", "bounds.max_abs_obj_feat", False, ".2f"),
    ]
    for label, pth, hib, fmt in probe_rows:
        cv = _g(cand_p, pth)
        bv = _g(bc_p, pth)
        rv = _g(v4_p, pth)
        lines.append(
            f"| `{label}` | {_fmt(cv, fmt)} | {_fmt(bv, fmt)} | {_fmt(rv, fmt)} | "
            f"{_delta_str(cv, rv, higher_is_better=hib, fmt='+'+fmt.lstrip('+'), tol=0.03)} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_candidate_scorecard(
    checkpoint: Path,
    p1_char: int | None = None,
    *,
    bc_anchor: Path | None = None,
    v4_baseline_path: Path = DEFAULT_V4_BASELINE,
    v4_dir: Path = V4_BACKUP_DIR,
    probes_path: Path = DEFAULT_PROBES_PATH,
    workers: int = 12,
    h2h_matches: int = 10,
    seed: int = 7,
    out_dir: Path | None = None,
    offline_only: bool = False,
    allow_legacy_overlap: bool = False,
    temperature: float | None = None,
) -> dict:
    t0 = time.perf_counter()
    ck, spec = _spec_for_checkpoint(
        checkpoint,
        manifest_entry=(dict(temperature=temperature, btn_temperature=temperature) if temperature is not None else None),
    )
    fv = checkpoint_feature_version(ck)
    if p1_char is None:
        p1_char = checkpoint_character(ck, default=0)

    # Load v4 reference (from backfilled baseline JSON if present, else v4_backup manifest)
    v4_ref = None
    if v4_baseline_path.is_file():
        base_j = json.loads(v4_baseline_path.read_text(encoding="utf8"))
        v4_ref = base_j.get("models", {}).get(str(p1_char))
    if v4_ref is None:
        v4_man = _load_v4_manifest(v4_dir)
        v4_ref = v4_man.get("models", {}).get(str(p1_char))

    zslun_rep = neural_rep = h2h_rep = None
    if not offline_only:
        zslun_rep = _call_evaluate(
            checkpoint, spec=spec, p1_char=p1_char, matches=20, workers=workers,
            seed=seed, difficulty=3, opponents=FULL_LUNATIC_ROSTER,
        )
        neural_rep = _call_evaluate(
            checkpoint, spec=spec, p1_char=p1_char, matches=len(HARD_NEURAL_8_IDS), workers=workers,
            seed=seed, eval_pool=_hard_neural_pool_paths(v4_dir),
        )
        v4_mirror = v4_dir / f"char_{p1_char}.pt"
        if h2h_matches > 0 and v4_mirror.is_file():
            h2h_rep = _call_evaluate(
                checkpoint, spec=spec, p1_char=p1_char, matches=h2h_matches, workers=workers,
                seed=seed + 100, target=str(v4_mirror.resolve()), target_char=p1_char,
            )

    probe_rep = evaluate_probes(
        checkpoint, probes_path, char_id=p1_char, ck=ck,
        allow_legacy_overlap=(allow_legacy_overlap or fv < 8), threads=min(8, max(1, workers)),
    )
    bc_probe_rep = None
    if bc_anchor is not None and Path(bc_anchor).is_file():
        bc_probe_rep = evaluate_probes(
            bc_anchor, probes_path, char_id=p1_char, is_ppo=False,
            allow_legacy_overlap=(allow_legacy_overlap or fv < 8), threads=min(8, max(1, workers)),
        )

    combined = _combine_suite_reports(neural_rep, zslun_rep) if not offline_only else {}
    decision = compute_graduation_verdict(
        p1_char=p1_char, zslun_rep=zslun_rep, neural_rep=neural_rep,
        h2h_rep=h2h_rep, probe_rep=probe_rep, v4_ref=v4_ref,
    )

    card = dict(
        checkpoint=str(checkpoint.resolve()),
        checkpoint_sha256=_file_sha256(checkpoint),
        feature_version=fv,
        p1_char=p1_char,
        character=CHARACTER_NAMES.get(p1_char, str(p1_char)),
        updates=(ck.get("training") or {}).get("updates"),
        infer_elo=checkpoint_infer_elo(ck),
        inference_spec=dict(
            temperature=spec.temperature,
            btn_temperature=spec.btn_temperature,
            btn_floor=spec.btn_floor,
            guard_gate=spec.guard_gate,
            far_a_floor=spec.far_a_floor,
            aggression=spec.aggression,
            use_macro=spec.use_macro,
            expose_opp_cards=spec.expose_opp_cards,
        ),
        probes_path=str(probes_path),
        seed=seed,
        offline_only=offline_only,
        elapsed_seconds=round(time.perf_counter() - t0, 2),
        decision=decision,
        combined=combined,
        zslun=zslun_rep,
        zslun_worst3=_worst_matchups(zslun_rep, 3),
        neural_8=neural_rep,
        h2h_vs_v4=h2h_rep,
        probes=probe_rep,
        bc_anchor_probes=bc_probe_rep,
        v4_reference=v4_ref,
    )

    target_dir = Path(out_dir) if out_dir is not None else checkpoint.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = f"scorecard_char{p1_char}"
    (target_dir / f"{stem}.json").write_text(json.dumps(card, indent=2, allow_nan=False), encoding="utf8")
    (target_dir / f"{stem}.md").write_text(render_markdown(card), encoding="utf8")
    return card


def run_v4_baseline_backfill(
    *,
    v4_dir: Path = V4_BACKUP_DIR,
    out_path: Path = DEFAULT_V4_BASELINE,
    probes_path: Path = DEFAULT_PROBES_PATH,
    chars: tuple[int, ...] | None = None,
    workers: int = 12,
    seed: int = 7,
    offline_only: bool = False,
) -> dict:
    """One-time honest backfill of data/roster_models_v4_backup/ at exact manifest prod parity."""
    manifest = _load_v4_manifest(v4_dir)
    models_map = manifest.get("models", {})
    existing = json.loads(out_path.read_text(encoding="utf8")) if out_path.is_file() else {"models": {}}
    models_out = dict(existing.get("models", {}))

    target_keys = [str(c) for c in chars] if chars else sorted(models_map.keys(), key=int)
    for key in target_keys:
        entry = models_map.get(key)
        if not entry:
            continue
        cid = int(key)
        cp = v4_dir / entry["checkpoint"]
        if not cp.is_file():
            continue
        ck, spec = _spec_for_checkpoint(cp, manifest_entry=entry)
        zslun_rep = neural_rep = None
        if not offline_only:
            zslun_rep = _call_evaluate(
                cp, spec=spec, p1_char=cid, matches=20, workers=workers,
                seed=seed, difficulty=3, opponents=FULL_LUNATIC_ROSTER,
            )
            neural_rep = _call_evaluate(
                cp, spec=spec, p1_char=cid, matches=len(HARD_NEURAL_8_IDS), workers=workers,
                seed=seed, eval_pool=_hard_neural_pool_paths(v4_dir),
            )
        probe_rep = evaluate_probes(
            cp, probes_path, char_id=cid, ck=ck, allow_legacy_overlap=True, threads=min(8, max(1, workers))
        )
        combined = _combine_suite_reports(neural_rep, zslun_rep) if not offline_only else {}
        models_out[key] = dict(
            checkpoint=str(cp.resolve()),
            checkpoint_sha256=_file_sha256(cp),
            character=CHARACTER_NAMES.get(cid, str(cid)),
            manifest_entry=entry,
            zero_shot_lunatic_bo3=entry.get("zero_shot_lunatic_bo3"),
            zero_shot_lunatic_rate=entry.get("zero_shot_lunatic_rate"),
            zero_shot_hp_diff=entry.get("zero_shot_hp_diff"),
            combined=combined,
            zslun=zslun_rep,
            zslun_worst3=_worst_matchups(zslun_rep, 3),
            neural_8=neural_rep,
            probes=probe_rep,
        )
        print(f"[baseline-v4] char={cid}({CHARACTER_NAMES.get(cid)}) done (offline_only={offline_only})", flush=True)

    payload = dict(
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        v4_backup_dir=str(v4_dir.resolve()),
        probes_path=str(probes_path),
        offline_only=offline_only,
        models=models_out,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf8")
    return payload


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline-v4", action="store_true", help="backfill v4_backup baseline scorecard JSON")
    p.add_argument("--checkpoint", type=Path, help="candidate checkpoint to evaluate")
    p.add_argument("--p1-char", type=int, choices=range(20), default=None)
    p.add_argument("--bc-anchor", type=Path, default=None)
    p.add_argument("--v4-baseline", type=Path, default=DEFAULT_V4_BASELINE)
    p.add_argument("--v4-dir", type=Path, default=V4_BACKUP_DIR)
    p.add_argument("--probes", type=Path, default=DEFAULT_PROBES_PATH)
    p.add_argument("--chars", type=lambda s: tuple(map(int, s.split(","))), default=None)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--h2h-matches", type=int, default=10)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--offline-only", action="store_true", help="run offline probes + verdict only (no HeadlessBattleEnv)")
    p.add_argument("--allow-legacy-overlap", action="store_true")
    p.add_argument("--temperature", type=float, default=None, help="optional candidate sampling temperature override")
    a = p.parse_args(argv)

    if a.baseline_v4:
        res = run_v4_baseline_backfill(
            v4_dir=a.v4_dir, out_path=a.v4_baseline, probes_path=a.probes,
            chars=a.chars, workers=a.workers, seed=a.seed, offline_only=a.offline_only,
        )
        print(f"Wrote {a.v4_baseline} ({len(res['models'])} models)", flush=True)
        return

    if not a.checkpoint:
        p.error("--checkpoint is required unless --baseline-v4 is specified")

    card = run_candidate_scorecard(
        a.checkpoint, a.p1_char, bc_anchor=a.bc_anchor, v4_baseline_path=a.v4_baseline,
        v4_dir=a.v4_dir, probes_path=a.probes, workers=a.workers, h2h_matches=a.h2h_matches,
        seed=a.seed, out_dir=a.out_dir, offline_only=a.offline_only,
        allow_legacy_overlap=a.allow_legacy_overlap, temperature=a.temperature,
    )
    print(json.dumps(card["decision"], indent=2, allow_nan=False), flush=True)
    if card["decision"]["verdict"] == "REJECT":
        sys.exit(1)


if __name__ == "__main__":
    main()
