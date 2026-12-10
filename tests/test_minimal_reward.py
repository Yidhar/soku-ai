"""minimal_v1: the reward is the outcome and nothing else (round, match, symmetric HP exchange)."""
import dataclasses
import pytest

from soku_ai.rewards import Event, RLReward


def test_minimal_reward_is_exactly_outcome_plus_hp_exchange():
    rew = RLReward.factory("minimal_v1", aggression=1.6)()
    assert rew.minimal_mode and not rew.pressure_shaping and rew.effective_taken_weight == 1.0
    assert rew(Event(dealt=1000)) == pytest.approx(.055)
    assert rew(Event(taken=1000)) == pytest.approx(-.055)
    assert rew(Event(dealt=800, taken=800)) == pytest.approx(0.0)
    assert rew(Event(result=1, hp=10000)) == pytest.approx(1.0)            # no perfect / kept-HP bonus
    assert rew(Event(result=-1, match_result=-1)) == pytest.approx(-1.5)
    assert rew(Event(result=1, match_result=1, dealt=500, hp=3000)) == pytest.approx(1.5 + .0275)


def test_minimal_reward_ignores_every_shaping_event():
    noisy = Event(
        dealt=1200, taken=700, move=330, counter=True, guard_counter=True, hits=6, combo_end=2500, combo_hits=6,
        hit_gain=3, graze=True, retreat=True, passive=True, empty_fire=True, dry_bc_onset=True, burn_empty=True,
        far_whiff_a=True, a_hold_gt10=True, dir_flip=True, key_change=True, self_guard_onset=True,
        self_orb_breaks=1, opp_orb_breaks=1, self_be_orb_breaks=1, opp_be_orb_breaks=1, opp_true_crush=True,
        self_true_crush=True, crush_punish_first=True, crush_punish_dmg_delta=900, spell_dealt=1200,
        opp_cornered=True, opp_blockstun=True, distance=90.0, hp=4000,
    )
    rew = RLReward.factory("minimal_v1")()
    for _ in range(40):                      # repeats and long passive stretches change nothing either
        assert rew(noisy) == pytest.approx(.55 * 500 / 10000)
    plain = Event(dealt=1200, taken=700)
    assert RLReward.factory("minimal_v1")()(plain) == pytest.approx(rew(noisy))


def test_minimal_reward_differs_from_shaped_profiles_only_by_the_removed_terms():
    e = Event(dealt=1000, taken=1000)
    assert RLReward.factory("minimal_v1")()(e) == pytest.approx(0.0)
    assert RLReward.factory("clean_v9")()(e) == pytest.approx(.55 * (1000 - 1.25 * 1000) / 10000)
    assert RLReward.factory("clean_v10")()(e) == pytest.approx(.55 * (1000 - 1.75 * 1000) / 10000)
    won = dataclasses.replace(Event(), result=1, hp=10000)
    assert RLReward.factory("clean_v10")()(won) == pytest.approx(1 + .40 + .60)
    assert RLReward.factory("minimal_v1")()(won) == pytest.approx(1.0)


def test_minimal_taken_weight_variants_only_reprice_damage_taken():
    for name, wgt in (("minimal_t125", 1.25), ("minimal_t150", 1.5)):
        rew = RLReward.factory(name)()
        assert rew.minimal_mode and rew.effective_taken_weight == wgt
        assert rew(Event(dealt=1000)) == pytest.approx(.055)
        assert rew(Event(taken=1000)) == pytest.approx(-.055 * wgt)
        assert rew(Event(result=1, hp=10000, match_result=1)) == pytest.approx(1.5)
        assert rew(Event(self_guard_onset=True, far_whiff_a=True, passive=True, counter=True, hits=5)) == pytest.approx(0.0)
