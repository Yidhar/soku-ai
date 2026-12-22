"""Spell attribution: compare the original Detector with the read-only second clock."""
from dataclasses import replace
import json

import pytest

from soku_ai.protocol import Fighter, Frame
from soku_ai.rewards import Detector
from soku_ai.v14_spell_audit import SpellAudit, window_frames


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "envelopes.json"
    path.write_text(json.dumps(dict(cards={
        "18:201": dict(char=18, cid=201, n_casts=492, n_hits=341,
                       active_p75=117, hit_delay_p50=103)
    })))
    return path


def start(card=201):
    return Frame(1, 0, (Fighter(character=18, action=302, cards=(card,)*5, hits=2),
                        Fighter(character=3, action=71)), match_state=2)


def tick(audit, detector, prev, *, action=601, guard=None, damage=0, gain=0, jump=1):
    a, b = prev.players
    p = replace(a, action=action, cards=(65535,)*5, hits=a.hits+gain)
    q = replace(b, action=b.action if guard is None else guard, hp=b.hp-damage)
    f = replace(prev, seq=prev.seq+jump, players=(p, q))
    event = detector.update(prev, f)
    before = vars(event).copy()
    audit.step(prev, f, event)
    assert before == vars(event)
    return f


@pytest.mark.parametrize("delay,fixed,adaptive", [
    (90, "hit", "hit"), (91, "no_contact", "hit"), (101, "no_contact", "hit"),
    (133, "no_contact", "hit"), (134, "no_contact", "no_contact"),
])
def test_two_clocks_and_legacy_whiff_unchanged(source, delay, fixed, adaptive):
    audit, det, f = SpellAudit(source), Detector(), start()
    for _ in range(delay):
        f = tick(audit, det, f)
    tick(audit, det, f, damage=367, gain=1)
    result = audit.finish()
    assert len(result["casts"]) == 1
    c = result["casts"][0]
    assert (c["card_id"], c["base_cost"], c["context"]) == (201, 5, "combo_cancel")
    assert (c["fixed90"], c["adaptive"]) == (fixed, adaptive)
    assert result["legacy"]["audit_spell_hits"] == int(delay <= 90)
    assert c["legacy_whiff_at90"] == (delay > 90)
    assert result["by_card"]["18:201"]["whiff_then_contact"] == int(90 < delay <= 133)
    if adaptive == "hit":
        assert c["chain"] == "extended" and c["hit_at"] == delay


def test_guard_chip_then_recontact_not_combo(source):
    audit, det, f = SpellAudit(source), Detector(), start()
    f = tick(audit, det, f, guard=151, damage=100)
    f = tick(audit, det, f, guard=0)
    tick(audit, det, f, guard=71, gain=1, damage=200)
    c = audit.finish()["casts"][0]
    assert (c["guard_at"], c["chip_hp"], c["guard_frames"]) == (0, 100, 1)
    assert (c["chain"], c["hit_at"]) == ("recontact", 2)


def test_late_block_not_hit(source):
    audit, det, f = SpellAudit(source), Detector(), start()
    for _ in range(101):
        f = tick(audit, det, f)
    tick(audit, det, f, guard=157, damage=39)
    c = audit.finish()["casts"][0]
    assert c["fixed90"] == "no_contact" and c["adaptive"] == "guard"
    assert c["hit_at"] is None and c["guard_at"] == 101


@pytest.mark.parametrize("action,jump,end", [(302, 1, "followup"), (601, 2, "discontinuity")])
def test_censor_unrelated_damage(source, action, jump, end):
    audit, det, f = SpellAudit(source), Detector(), start()
    f = tick(audit, det, f)
    tick(audit, det, f, action=action, jump=jump, damage=500)
    c = audit.finish()["casts"][0]
    assert c["adaptive"] == "censored" and c["end"] == end and c["hit_at"] is None


def test_round_end_and_incomplete(source):
    audit, det, f = SpellAudit(source), Detector(), start()
    f = tick(audit, det, f)
    nxt = replace(f, seq=f.seq+1, match_state=3)
    audit.step(f, nxt, det.update(f, nxt))
    c = audit.finish()["casts"][0]
    assert c["end"] == "round_end" and c["adaptive"] == "censored"


@pytest.mark.parametrize("front,action,kind", [
    (211,611,"buff"), (213,613,"buff"), (212,662,"attack"),
    (201,603,"unknown"), (65535,601,"unknown"),
])
def test_hand_and_animation_must_agree(source, front, action, kind):
    audit, det = SpellAudit(source), Detector()
    tick(audit, det, start(front), action=action)
    r = audit.finish()
    assert r["casts"][0]["kind"] == kind
    assert r["by_card"][f"18:{front}"].get("attack", 0) == int(kind == "attack")
    json.dumps(r, allow_nan=False)


def test_small_sample_fallback_and_bound():
    env = dict(n_casts=215, n_hits=108, active_p75=145, hit_delay_p50=61)
    assert window_frames(env) == 145
    assert window_frames(dict(env, n_hits=1)) == window_frames({}) == 90
    assert window_frames(dict(env, active_p75=1000)) == 180
