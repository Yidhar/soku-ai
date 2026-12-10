"""v11: the opponent habit block (match-level running statistics of how the opponent plays).

Pure Python: nothing here starts a game. The tests marked `needs_cache` read the raw wire cache and
one replay shard; the BC smoke test writes its checkpoint under data/v11_dev/.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from soku_ai import protocol as w
from soku_ai.env import Delay
from soku_ai.model import (
    FrameTracker,
    H_AB_END,
    H_AB_JUMP,
    H_JUMP,
    H_T,
    HABIT_COUNTERS,
    HABIT_DIM,
    HABIT_FEATURE_MAX,
    HABIT_PRIORS,
    HABIT_RATE_SCALE,
    HOLD_DURATIONS_V8,
    NUM_NUMERIC_BY_VERSION,
    NUM_NUMERIC_V10,
    NUM_NUMERIC_V11,
    SokuActorCritic,
    V8_FAMILY,
    checkpoint_feature_version,
    features,
    habit_features,
    habit_step,
    upgrade_v8_family,
)
from soku_ai.wire_cache import habit_counts, habit_events, habit_features_np, habit_nominal_lag

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_CACHE_DIR = REPO_ROOT / "data" / "cache" / "shards_v3_raw"
DEV_DIR = REPO_ROOT / "data" / "v11_dev"
needs_cache = pytest.mark.skipif(not (RAW_CACHE_DIR / "manifest.json").is_file(), reason="raw wire cache not built")
NO_HABIT = (0,) * 15
H0, H1 = NUM_NUMERIC_V10, NUM_NUMERIC_V11          # the habit block is numeric[164:177]


def _f(seq, opp_act=0, opp_y=0.0, *, ms=2, wins=(0, 0), opp_face=-1, me_char=18, opp_char=5, me_act=0, rnd=0):
    me = w.Fighter(x=400.0, face=1, character=me_char, hp=9000, spirit=800, max_spirit=1000, action=me_act)
    opp = w.Fighter(x=700.0, y=opp_y, face=opp_face, character=opp_char, hp=9000, spirit=800, max_spirit=1000,
                    action=opp_act)
    return w.Frame(seq=seq, weather=0, players=(me, opp), objects=(), displayed_weather=0, weather_counter=0,
                   scene_id=5, match_state=ms, current_round=rnd, p1_wins=wins[0], p2_wins=wins[1])


def _counts(tr):
    return dict(zip(HABIT_COUNTERS, tr.habit))


# The hand-built match: (opponent action, opponent y, extra frame fields). Comments give what the
# frame adds; every frame also adds one to T unless it says otherwise.
HAND_SEQUENCE = (
    [
        (0, 0, {}),       # first frame: no previous action, so no onset
        (7, 40, {}),      # jump 1, air
        (7, 80, {}),      # same action: no onset, air
        (202, 80, {}),    # airdash 1, air
        (9, 30, {}),      # falling: no counter, air
        (0, 0, {}),
        (200, 0, {}),     # dash_f 1
        (201, 0, {}),     # dash_b 1
        (301, 0, {}),     # melee 1
        (302, 0, {}),     # melee 2 (a different id is a new onset)
        (401, 0, {}),     # bullet 1
        (505, 0, {}),     # skill 1
        (150, 0, {}),     # block 1
        (151, 0, {}),     # block 2 (still in blockstun: no ab_end)
        (0, 0, {}),       # ab_end 1
        (6, 50, {}),      # jump 2 one frame after the ab_end: ab_jump 1, air
        (8, 50, {}),      # jump 3, but that ab_end is used up, air
        (60, 20, {}),     # hit 1, air
        (152, 0, {}),     # blockstun straight out of a hit state: not a block
        (0, 0, {}),       # ab_end 2
    ]
    + [(0, 0, {})] * 30   # 30 idle frames: the after-block window (30 frames) runs out on the next one
    + [
        (7, 40, {}),      # jump 4, 31 frames after the ab_end: no ab_jump, air
        (150, 0, {}),     # block 3
        (6, 40, {}),      # blockstun left straight into a jump: ab_end 3, jump 5, ab_jump 2, air
        (70, 40, {}),     # hit 2, air
        (97, 0, {}),      # hit 3 (knocked down is a hit state)
        (197, 0, {}),     # wake_roll 1
        (0, 0, {}),
        (71, 0, {}),      # hit 4
        (98, 0, {}),      # hit 5
        (199, 0, {}),     # wake_stay 1
        (0, 0, {}),
        (97, 0, {}),      # hit 6
        (198, 0, {}),     # wake_roll 2
        (98, 0, {}),      # hit 7
        (0, 0, {}),       # 98 -> 0 is no wake-up tech
        (199, 0, {}),     # 199 that does not follow a knockdown: nothing
        (7, 40, dict(ms=1)),          # not a fight frame: nothing at all, not even T
        (7, 40, {}),                  # same action as the frame before: no onset, air
        (0, 0, dict(opp_face=0)),     # opponent not visible (delay warm-up): nothing, not even T
        (200, 0, {}),                 # previous frame unseen: no onset
        (201, 0, {}),                 # dash_b 2
    ]
)
HAND_COUNTS = dict(T=69, air=11, jump=5, airdash=1, dash_f=1, dash_b=2, melee=2, bullet=1, skill=1,
                   block=3, hit=7, wake_roll=2, wake_stay=1, ab_end=3, ab_jump=2)


def _play(tr, sequence=HAND_SEQUENCE, start=1, **kw):
    for i, (act, y, extra) in enumerate(sequence):
        tr.update(_f(start + i, act, float(y), **{**kw, **extra}), 0)
    return tr


# --- 1. Dimensions; v10 and older are untouched ---------------------------------------------------

def test_v11_dims_and_older_versions_unchanged():
    assert HABIT_DIM == 13 and NUM_NUMERIC_V11 == NUM_NUMERIC_V10 + 13 == 177
    assert V8_FAMILY == (8, 9, 10, 11) and NUM_NUMERIC_BY_VERSION[11] == 177
    tr = _play(FrameTracker())
    f = _f(len(HAND_SEQUENCE) + 1, 401)
    snap = tr.peek(f, 0)
    feats = {v: features(f, 0, "cpu", v, tracker=snap) for v in V8_FAMILY}
    assert [feats[v][0].shape[1] for v in V8_FAMILY] == [134, 144, 164, 177]
    # v11 = v10 with the 13 habit dims appended: everything else is identical.
    assert torch.equal(feats[11][0][:, :H0], feats[10][0])
    assert all(torch.equal(feats[11][i], feats[10][i]) for i in range(1, 5))
    assert torch.equal(feats[11][0][0, H0:], torch.tensor(habit_features(snap.habit), dtype=torch.float32))
    # Versions 8..10 never read the habit counters.
    blank = snap._replace(habit=NO_HABIT)
    for v in (8, 9, 10):
        assert all(torch.equal(a, b) for a, b in zip(features(f, 0, "cpu", v, tracker=blank), feats[v]))
    assert not torch.equal(features(f, 0, "cpu", 11, tracker=blank)[0], feats[11][0])
    # Without a tracker the block is the prior ("nothing observed yet").
    prior = features(f, 0, "cpu", 11)[0][0, H0:]
    assert torch.equal(prior, torch.tensor(habit_features(NO_HABIT), dtype=torch.float32)) and float(prior[0]) == 0.0
    n10, n11 = SokuActorCritic(16, 10), SokuActorCritic(16, 11)
    for enc in ("actor", "critic"):
        assert getattr(n11, enc).query[0].in_features == getattr(n10, enc).query[0].in_features + 13 == 257
    assert n11.has_hold and n11.has_enc_skip and not n11.uses_prev_action
    assert checkpoint_feature_version({"config": {"feature_version": 11}}) == 11
    with pytest.raises(ValueError):
        checkpoint_feature_version({"config": {"feature_version": 13}})   # (12 exists since model_v12)


# --- 2. Warm start from v10 -----------------------------------------------------------------------

def test_upgrade_v10_to_v11_preserves_model_outputs():
    torch.manual_seed(11)
    net10 = SokuActorCritic(32, 10).eval()
    sd10 = net10.state_dict()
    up = upgrade_v8_family({"config": {"d": 32, "feature_version": 10}, "model_state_dict": sd10}, 11)
    assert up["config"]["feature_version"] == 11 and up["config"]["upgraded_from_feature_version"] == 10
    net11 = SokuActorCritic(32, 11).eval()
    net11.load_state_dict(up["model_state_dict"])
    # The guarantee itself: every old weight is carried over bit-for-bit and the 13 new input
    # columns are exactly zero in both encoders (so the habit dims cannot change any output).
    for key, old in sd10.items():
        new = up["model_state_dict"][key]
        if key in ("actor.query.0.weight", "critic.query.0.weight"):
            assert torch.equal(new[:, :H0], old[:, :H0]) and torch.equal(new[:, H1:], old[:, H0:])
            assert new.shape[1] == old.shape[1] + 13 and not new[:, H0:H1].any()
        else:
            assert torch.equal(new, old)

    def run(net, version, dtype):
        net = net.to(dtype)
        tr, h, outs = FrameTracker(), None, []
        elo, style, aggr = torch.tensor([1900.0], dtype=dtype), torch.tensor([0]), torch.tensor([1.0], dtype=dtype)
        for i, (act, y, extra) in enumerate(HAND_SEQUENCE):
            f = _f(i + 1, act, float(y), **extra)
            tr.update(f, 0)
            x = features(f, 0, "cpu", version, tracker=tr)
            x = (x[0].to(dtype), x[1], x[2], x[3], x[4].to(dtype))
            h, feat = net.actor_step(net.encode_actor(x), elo, style, h, aggr)
            hold = net.hold_logits(feat, torch.tensor([i % 9]), torch.tensor([i % 64]))
            outs.append(torch.cat((*net.actor_heads(feat), hold, net.critic_value(h, net.encode_critic(x))), dim=1))
        return torch.cat(outs, 0), tr

    with torch.inference_mode():
        o10, _ = run(net10, 10, torch.float32)
        o11, tr = run(net11, 11, torch.float32)
        # The habit inputs are far from zero on these frames, so equality is not vacuous.
        assert float(torch.tensor(habit_features(tr.habit)).abs().sum()) > 3.0
        # Same numbers. In float32 the wider matmul sums the same terms in another SIMD order, so the
        # last bit can differ (measured 6e-7); in float64 the agreement is to 1e-13.
        assert float((o10 - o11).abs().max()) < 1e-5
        d10, _ = run(net10, 10, torch.float64)
        d11, _ = run(net11, 11, torch.float64)
        assert float((d10 - d11).abs().max()) < 1e-12
    # 8 / 9 -> 11 work too, downgrades do not.
    for old in (8, 9):
        ck = {"config": {"d": 16, "feature_version": old}, "model_state_dict": SokuActorCritic(16, old).state_dict()}
        SokuActorCritic(16, 11).load_state_dict(upgrade_v8_family(ck, 11)["model_state_dict"])
    with pytest.raises(ValueError):
        upgrade_v8_family({"config": {"d": 16, "feature_version": 11}, "model_state_dict": {}}, 10)


# --- 3. Counters and features on a hand-built sequence --------------------------------------------

def test_hand_built_sequence_gives_expected_counters_and_features():
    tr = _play(FrameTracker())
    assert _counts(tr) == HAND_COUNTS

    # The constants this version was trained against (measured priors, final divisors).
    P = dict(jump=2.47, airdash=3.98, dash_f=6.25, dash_b=0.53, melee=23.2, bullet=12.8, skill=3.86,
             air=0.549, block=0.328, wake=0.550, abj=0.039)
    assert HABIT_PRIORS == P
    assert HABIT_RATE_SCALE == dict(jump=8.0, airdash=20.0, dash_f=20.0, dash_b=2.5, melee=40.0, bullet=30.0, skill=15.0)
    m, K = 69 / 3600, 1 / 3
    expected = [
        m / 3,                                           # h0  how much has been observed (m < 3 minutes)
        (5 + P["jump"] * K) / (m + K) / 8.0,             # h1  jumps / min
        (1 + P["airdash"] * K) / (m + K) / 20.0,         # h2  air dashes / min
        (11 + P["air"] * 1200) / (11 + 58 + 1200),       # h3  share of time in the air
        (1 + P["dash_f"] * K) / (m + K) / 20.0,          # h4  forward dashes / min
        (2 + P["dash_b"] * K) / (m + K) / 2.5,           # h5  backdashes / min
        (2 + P["melee"] * K) / (m + K) / 40.0,           # h6  melee / min
        (1 + P["bullet"] * K) / (m + K) / 30.0,          # h7  bullets / min
        (1 + P["skill"] * K) / (m + K) / 15.0,           # h8  skills / min
        (3 + P["block"] * 4) / (3 + 7 + 4),              # h9  blocked share of incoming hits
        (2 + P["wake"] * 3) / (2 + 1 + 3),               # h10 wake-up roll share
        3 / 6,                                           # h11 wake-ups seen (3 of 6)
        (2 + P["abj"] * 4) / (2 + 1 + 4) / 0.2,          # h12 jump-after-block share, stretched by 1 / 0.2
    ]
    f = _f(len(HAND_SEQUENCE) + 1, 201)                  # features() reads the tracker, it never advances it
    got = features(f, 0, "cpu", 11, tracker=tr)[0][0, H0:]
    assert got.dtype == torch.float32 and got.shape[0] == 13
    for i, (g, e) in enumerate(zip(got.tolist(), expected)):
        assert g == pytest.approx(e, rel=1e-6, abs=1e-7), f"h{i}"
    assert 2.0 < expected[1] < HABIT_FEATURE_MAX and 2.0 < expected[5] < HABIT_FEATURE_MAX   # nothing was clamped
    # Nothing observed yet: every rate and share sits on its prior.
    base = habit_features(NO_HABIT)
    assert base == pytest.approx([0.0, P["jump"] / 8, P["airdash"] / 20, P["air"], P["dash_f"] / 20, P["dash_b"] / 2.5,
                                  P["melee"] / 40, P["bullet"] / 30, P["skill"] / 15, P["block"], P["wake"], 0.0,
                                  P["abj"] / 0.2])
    # Saturation: 3 observed minutes, 6 wake-ups; and the block never leaves [0, HABIT_FEATURE_MAX].
    full = list(NO_HABIT)
    full[0], full[11], full[12] = 4 * 3600, 5, 4
    assert habit_features(full)[0] == 1.0 and habit_features(full)[11] == 1.0
    wild = [1, 1] + [60000] * 13
    assert max(habit_features(wild)) == HABIT_FEATURE_MAX and min(habit_features(wild)) >= 0.0
    assert float(np.abs(habit_features_np(np.array([wild, full, list(NO_HABIT)]))).max()) == HABIT_FEATURE_MAX


def test_after_block_window_is_30_frames_and_closes_outside_the_fight():
    def jump_after(idle, **last):
        tr = FrameTracker()
        seq = [(150, 0, {}), (0, 0, {})] + [(0, 0, {})] * idle + [(7, 0, last)] + [(0, 0, {}), (6, 0, {})]
        _play(tr, seq)
        return tr.habit[H_AB_END], tr.habit[H_JUMP], tr.habit[H_AB_JUMP]

    assert jump_after(29) == (1, 2, 1)      # jump on the 30th frame after leaving blockstun: counted once
    assert jump_after(30) == (1, 2, 0)      # 31st frame: too late
    # A frame that is not a fight frame closes the window (and counts nothing itself).
    tr = _play(FrameTracker(), [(150, 0, {}), (0, 0, {}), (0, 0, dict(ms=1)), (7, 0, {})])
    assert (tr.habit[H_AB_END], tr.habit[H_JUMP], tr.habit[H_AB_JUMP], tr.habit[H_T]) == (1, 1, 0, 3)
    # habit_step is pure.
    c0 = (5,) + (0,) * 14
    c1, age = habit_step(c0, -1, 150, 6, 12.0)
    assert c0 == (5,) + (0,) * 14 and age == -1
    assert dict(zip(HABIT_COUNTERS, c1)) == dict(zip(HABIT_COUNTERS, NO_HABIT), T=6, air=1, jump=1, ab_end=1, ab_jump=1)


# --- 4. Match-level state: rounds accumulate, a new match clears ----------------------------------

def test_counters_survive_round_resets_and_clear_on_a_new_match():
    tr = _play(FrameTracker())
    n = len(HAND_SEQUENCE)
    assert _counts(tr) == HAND_COUNTS
    tr.reset()                                              # round reset (rollout / evaluation path)
    assert _counts(tr) == HAND_COUNTS
    tr.update(_f(n + 1, 0, ms=3, wins=(1, 0), rnd=1), 0)    # post-KO and round-call frames count nothing
    tr.update(_f(n + 2, 0, ms=1, wins=(1, 0), rnd=1), 0)
    assert _counts(tr) == HAND_COUNTS
    tr.update(_f(n + 3, 0, wins=(1, 0), rnd=1), 0)
    tr.update(_f(n + 4, 7, 30.0, wins=(1, 0), rnd=1), 0)
    assert _counts(tr) == dict(HAND_COUNTS, T=71, air=12, jump=6)

    # Live predictor path: a fresh tracker per round inherits the match-level state.
    nxt = FrameTracker()
    nxt.inherit_match(tr)
    assert nxt.habit == tr.habit and nxt.habit_ab_age == -1
    nxt.update(_f(n + 5, 301, wins=(1, 1), rnd=2), 0)       # first frame of a tracker: seen, but no onset
    nxt.update(_f(n + 6, 302, wins=(1, 1), rnd=2), 0)
    assert _counts(nxt) == dict(HAND_COUNTS, T=73, air=12, jump=6, melee=3)
    assert features(_f(n + 7, 302, wins=(1, 1), rnd=2), 0, "cpu", 11, tracker=nxt)[0][0, H0] == pytest.approx(73 / 10800)

    # New match: explicit, or detected in update() (win count drops, frame counter restarts, a fighter changes).
    explicit = FrameTracker()
    explicit.inherit_match(nxt)
    explicit.reset(match=True)
    assert explicit.habit == NO_HABIT
    fresh_one = dict(zip(HABIT_COUNTERS, NO_HABIT), T=1)
    for new_frame in (
        _f(n + 7, 7, wins=(0, 0)),                          # win count dropped
        _f(1, 7, wins=(1, 1), rnd=2),                       # frame counter restarted
        _f(n + 7, 7, wins=(1, 1), rnd=2, me_char=3),        # my character changed
        _f(n + 7, 7, wins=(1, 1), rnd=2, opp_char=9),       # the opponent is someone else
    ):
        t2 = FrameTracker()
        t2.inherit_match(nxt)
        t2.update(_f(n + 6, 0, wins=(1, 1), rnd=2), 0)
        assert t2.habit[H_T] == 74
        assert t2.peek(new_frame, 0).habit == tuple(fresh_one.values())
        t2.update(new_frame, 0)                             # cleared, then this frame is the first one seen
        assert _counts(t2) == fresh_one
    assert _counts(nxt) == dict(HAND_COUNTS, T=73, air=12, jump=6, melee=3)     # nothing above touched `nxt`


def test_peek_does_not_mutate():
    tr = _play(FrameTracker(), [(0, 0, {}), (301, 0, {}), (150, 0, {}), (0, 0, {})])     # after-block window open
    assert tr.habit_ab_age == 0
    before = {k: getattr(tr, k) for k in FrameTracker.__slots__}
    snap_before = tr.snapshot()
    nxt = _f(5, 6, 25.0)
    peeked = tr.peek(nxt, 0)
    want = dict(zip(HABIT_COUNTERS, NO_HABIT), T=5, air=1, jump=1, melee=1, block=1, ab_end=1, ab_jump=1)
    assert dict(zip(HABIT_COUNTERS, peeked.habit)) == want
    assert {k: getattr(tr, k) for k in FrameTracker.__slots__} == before and tr.snapshot() == snap_before
    assert tr.peek(nxt, 0) == peeked                        # and it is repeatable
    # features() on a peeked snapshot reads the peeked counters; the tracker still holds the old ones.
    x = features(nxt, 0, "cpu", 11, tracker=peeked)[0][0, H0:]
    assert torch.equal(x, torch.tensor(habit_features(peeked.habit), dtype=torch.float32))
    assert tr.habit[H_T] == 4
    assert tr.update(nxt, 0) == peeked and tr.habit == peeked.habit and tr.habit_ab_age == -1


# --- 5. The vectorized twin used by the cached BC path --------------------------------------------

def test_habit_events_matches_habit_step_on_random_streams():
    rng = np.random.default_rng(11)
    alphabet = np.array([0, 4, 5, 6, 7, 8, 9, 49, 50, 60, 96, 97, 98, 99, 100, 107, 108, 143, 149, 150, 151, 158,
                         166, 167, 180, 197, 198, 199, 200, 201, 202, 203, 204, 208, 299, 300, 399, 400, 499, 500,
                         599, 600])
    seen = np.zeros(15, dtype=np.int64)
    for _ in range(30):
        runs = rng.integers(1, 9, size=160)
        act = np.repeat(alphabet[rng.integers(0, len(alphabet), size=len(runs))], runs)
        T = len(act)
        y = np.where(rng.random(T) < 0.4, 35.0, 0.0)
        fight = rng.random(T) > 0.01                        # rare non-fight frames
        fight[rng.integers(0, T):][:40] = False             # and one longer break (a round change)
        known = rng.random(T) > 0.01                        # rare frames without a visible opponent
        prev_ok = np.concatenate(([False], known[:-1]))
        ref, counts, age = [], NO_HABIT, -1
        for t in range(T):                                  # exactly what FrameTracker._habit_next does
            if fight[t] and known[t]:
                counts, age = habit_step(counts, age, int(act[t - 1]) if prev_ok[t] else None, int(act[t]), float(y[t]))
            else:
                age = -1
            ref.append(counts)
        ev = habit_events(act, y, fight & known, prev_ok)
        got = habit_counts(ev)
        assert got.dtype == np.int32 and np.array_equal(got, np.asarray(ref))
        base = np.arange(15)
        assert np.array_equal(habit_counts(ev[5:], got[4]), got[5:]) and np.array_equal(habit_counts(ev, base), got + base)
        feats = habit_features_np(got[::17])
        want = torch.tensor([habit_features(c) for c in ref[::17]], dtype=torch.float32).numpy()
        assert feats.dtype == np.float32 and np.array_equal(feats, want)        # bit-identical twins
        seen += got[-1]
    assert (seen > 0).all(), dict(zip(HABIT_COUNTERS, seen.tolist()))             # every counter was exercised
    assert habit_events(np.zeros(0), np.zeros(0), np.zeros(0, dtype=bool)).shape == (0,)
    assert habit_nominal_lag(4, None) == 4 and habit_nominal_lag(4, 4) == 4 and habit_nominal_lag(4, 1) == 3


# --- 6. Real shard: cache vs frames ---------------------------------------------------------------

def _first_multi_round_shard(cache, max_frames=9000):
    from soku_ai.wire_cache import playable_segments_from_cache

    for sh in cache.shards[:40]:
        g0, f1 = int(sh["frame_start"]), int(sh["frame_end"])
        seq = np.asarray(cache.frame_seq[g0:f1])
        segs = playable_segments_from_cache(cache, g0, f1)
        if len(segs) >= 2 and f1 - g0 <= max_frames and (np.diff(seq) == 1).all():
            return sh, g0, f1, segs
    pytest.skip("no short gap-free multi-round shard among the first 40")


@needs_cache
def test_habit_state_from_cache_matches_tracker_over_whole_match():
    """Undelayed stream: the cache state equals the tracker on every frame of a whole match."""
    from soku_ai.replay_ingest import load
    from soku_ai.wire_cache import RawWireCache, habit_state_from_cache

    cache = RawWireCache(RAW_CACHE_DIR, mmap=True)
    sh, g0, f1, segs = _first_multi_round_shard(cache)
    frames, _, _ = load(Path(sh["path"]))
    for side in (0, 1):
        state = habit_state_from_cache(cache, g0, f1, 1 - side)         # the opponent of `side`
        assert state.shape == (len(frames), 15)
        tr = FrameTracker()
        prev_round = frames[0].current_round
        for t, f in enumerate(frames):
            if f.current_round != prev_round:
                tr.reset()
                prev_round = f.current_round
            tr.update(f, side)
            assert tr.habit == tuple(state[t].tolist()), (side, t)
        final = dict(zip(HABIT_COUNTERS, tr.habit))
        assert final["T"] > 3000 and final["melee"] > 20 and final["hit"] > 5 and final["ab_end"] > 0
        # a slice is the same thing as the full array
        assert np.array_equal(habit_state_from_cache(cache, g0, f1, 1 - side, lo=4000, hi=4100), state[4000:4100])


# What a randomized delay can cost: earlier rounds are summarized behind one nominal lag, while the
# live Delay had its own random lag trace in each of them. Measured on 24 random matches (465k
# frames, delay 4 / delay_min 1): onset counters differ by at most 1, `air` by at most 15 frames;
# the worst single feature difference was 0.081 (one jump early in a match), the mean 0.001.
RANDOM_DELAY_MAX_DIFF = 0.15
RANDOM_DELAY_MEAN_DIFF = 0.005


@needs_cache
def test_v11_real_shard_wire_cache_parity():
    """Cached BC path (prepare_v8_segment + habit_segment_from_cache + extract_v8_batch) against the
    live path (Delay + FrameTracker + features) over every round of a real match.

    The live side is driven like scripts/run_agent.py: at each round start a new Delay and a fresh
    tracker that inherits the match-level state; the old pair keeps running through the post-KO
    frames. Exact for a fixed delay and inside the first round; within the tolerance above for the
    later rounds of a randomized delay."""
    from soku_ai.replay_ingest import load
    from soku_ai.wire_cache import (
        RawWireCache,
        extract_v8_batch,
        habit_segment_from_cache,
        prepare_v8_segment,
        skill_state_from_cache,
    )

    cache = RawWireCache(RAW_CACHE_DIR, mmap=True)
    sh, g0, f1, segs = _first_multi_round_shard(cache)
    frames, _, _ = load(Path(sh["path"]))
    n_full = 700                                             # frames of round 1 compared as whole v11 vectors
    later_diffs = []
    for side in (0, 1):
        sk = [skill_state_from_cache(cache, g0, f1, s) for s in (0, 1)]
        for delay, delay_min in ((4, None), (4, 1)):
            lag = habit_nominal_lag(delay, delay_min)
            last = None
            for r, (seg_s, seg_e) in enumerate(segs):
                seed = f"v11:{side}:{seg_s}"
                seg = prepare_v8_segment(cache, g0 + seg_s, g0 + seg_e, side, delay, delay_min, seed)
                habit = habit_segment_from_cache(cache, g0, f1, side, seg, lag)
                skill = np.concatenate((sk[side][seg["g_me"] - g0], sk[1 - side][seg["g_opp"] - g0]), axis=1)
                num_v = extract_v8_batch(
                    cache, seg["g_me"], seg["g_opp"], seg["ready"], np.full(seg_e - seg_s, side, dtype=np.int64),
                    seg["tracker"], v9=True, skill=skill, habit=habit,
                )[0]
                assert num_v.shape == (seg_e - seg_s, NUM_NUMERIC_V11)

                dl = Delay(delay, side, delay_min, seed=seed, expose_opp_cards=True)
                tr = FrameTracker()
                if last is not None:
                    tr.inherit_match(last)
                live, full = [], []
                for t in range(seg_s, seg_e):
                    v = dl.push(frames[t])
                    tr.update(v, side)
                    live.append(habit_features(tr.habit))
                    if r == 0 and t - seg_s < n_full:
                        full.append(features(v, side, "cpu", 11, tracker=tr)[0])
                # The round goes on (last fight frame, KO animation) until the next one starts.
                stop = segs[r + 1][0] if r + 1 < len(segs) else len(frames)
                for t in range(seg_e, stop):
                    tr.update(dl.push(frames[t]), side)
                last = tr

                diff = (num_v[:, H0:] - torch.tensor(live, dtype=torch.float32)).abs()
                if r == 0 or delay_min is None:
                    assert float(diff.max()) < 1e-6, (side, delay, delay_min, r)
                else:
                    later_diffs.append(diff)
                if r == 0:
                    assert float((num_v[:n_full] - torch.cat(full, 0)).abs().max()) < 1e-5
                    assert float(num_v[-1, H0]) > 0.1               # about a minute of fight observed
            # By the end of the match the block is well away from its priors.
            assert float((num_v[-1, H0:] - torch.tensor(habit_features(NO_HABIT))).abs().max()) > 0.05
    later = torch.cat(later_diffs, 0)
    assert float(later.max()) < RANDOM_DELAY_MAX_DIFF and float(later.mean()) < RANDOM_DELAY_MEAN_DIFF


# --- 7. Everything that branches on the feature version accepts 11 --------------------------------

def _v11_checkpoint(path, *, d=16, char=5, ppo=False):
    torch.manual_seed(7)
    cfg = dict(wire_version=w.VERSION, feature_version=11, ego_dir=True, character=char, delay=4, delay_min=1, d=d,
               intent_loss_weights=[1.0] * 8, hold_durations=list(HOLD_DURATIONS_V8), infer_elo=2000.0)
    ck = dict(config=cfg, model_state_dict=SokuActorCritic(d, 11).state_dict())
    if ppo:
        ck["training"] = {"updates": 1, "global_steps": 100}
    torch.save(ck, path)
    return ck


def test_predictor_router_and_gates_accept_v11(tmp_path):
    from soku_ai import router as roster
    from soku_ai.model import checkpoint_hold_durations
    from soku_ai.policy import InferenceSpec, load_policy, make_predictor, read_inference_checkpoint

    ck = _v11_checkpoint(tmp_path / "char_5.pt", ppo=True)
    assert checkpoint_feature_version(read_inference_checkpoint(tmp_path / "char_5.pt")) == 11
    assert checkpoint_hold_durations(ck) == tuple(HOLD_DURATIONS_V8)
    assert InferenceSpec.from_checkpoint(ck).v8_mode
    net, _, _ = load_policy(tmp_path / "char_5.pt")          # rollout / evaluation loader
    assert net.feature_version == 11

    # Live predictor: the tracker rides in the recurrent state; h=None is a round start, and the new
    # tracker inherits the habit counters of the previous round.
    predict = make_predictor(ck)
    assert predict.feature_version == 11 and predict.v8_mode
    h = None
    for i, (act, y, extra) in enumerate(HAND_SEQUENCE[:20]):
        out, h = predict(_f(i + 1, act, float(y), me_char=5, opp_char=9, **extra), 0, h)
        assert len(out) == 4
    assert h[1].habit[H_T] == 20 and h[1].habit[H_AB_END] == 2
    out, h2 = predict(_f(21, 0, wins=(1, 0), rnd=1, me_char=5, opp_char=9), 0, None)
    assert h2[1] is not h[1] and h2[1].habit[H_T] == 21 and h2[1].habit[H_AB_JUMP] == 1
    out, h3 = predict(_f(1, 0, me_char=5, opp_char=9), 0, None)      # next match: counters start over
    assert h3[1].habit[H_T] == 1 and h3[1].habit[H_AB_END] == 0

    router = roster.RosterRouter(tmp_path)                   # scripts/run_agent.py resolves through this
    routed, info = router.resolve(5)
    assert routed.feature_version == 11 and info.is_specialist
    routed(_f(1, 0, me_char=5, opp_char=9), 0, None)

    spec = importlib.util.spec_from_file_location("audit_bc", REPO_ROOT / "scripts" / "audit_bc.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    probes = dict(leakage_overlap=0, bounds=dict(max_abs_numeric=HABIT_FEATURE_MAX, max_abs_obj_feat=5.0),
                  perturbations=dict(previous_keys=dict(max_abs_logit=0.0)),
                  threat_block=dict(n=120, p_back=0.26, p_clean_block=0.22, threat_lift=0.07, p_stay_prev=0.3, safe_p_back=0.2),
                  state_swap=dict(n=160, same_action_rate=0.45, same_dir_rate=0.48, ind_same_dir=0.35, stay_on_diff=0.2,
                                  to_new_1f=0.67, to_new_4f=0.68, tv_dir=0.43, js_dir_bits=0.25, tv_btn=0.045,
                                  js_btn_bits=0.02, screen_vs_memory_ratio=2.2, copy_prev_swap=0.40, copy_prev_dir_all=0.74),
                  dir_change=dict(n=150, copy_prev_dir_chg=0.63, copy_prev_prob_chg=0.51))
    vm = dict(onset_dir_acc=0.26, direction_acc=0.62, button_f1=0.45, soft_onset_btn_f1=0.19)
    assert audit.evaluate_bc_gate(probes, vm, p1_char=5, feature_version=11)["passed"]
    # audit_bc keeps a copy of a tracker by its slots: the habit state must be part of them.
    assert {"habit", "habit_ab_age"} <= set(FrameTracker.__slots__)


def test_rollout_sampler_feeds_v11_and_keeps_counting_across_a_round_reset(tmp_path, monkeypatch):
    """PPO rollout path with a scripted stand-in for the game: 177-wide actor / critic features whose
    habit block keeps accumulating through the KO and the round reset (tracker.reset(), not a new match)."""
    from types import SimpleNamespace

    from soku_ai import rollout
    from soku_ai.env import is_active_match_state
    from soku_ai.rewards import Event

    _v11_checkpoint(tmp_path / "learner.pt", d=16)
    _v11_checkpoint(tmp_path / "anchor.pt", d=16)
    acts = [0, 301, 301, 150, 0, 7, 302, 0, 60, 0, 0, 200, 301, 0, 6, 0, 401, 0]
    frames = [
        _f(t + 1, a, 30.0 if a in (6, 7) else 0.0, ms=3 if t == 8 else 2, wins=(int(t >= 8), 0), rnd=int(t >= 8),
           me_char=5, opp_char=15)
        for t, a in enumerate(acts)
    ]

    class ScriptedEnv:
        def __init__(self, mode, **kw):
            self.mode, self.chars, self.difficulty = mode, (5, 15), 3
            self.proc = SimpleNamespace(pid=77)
            self.idx, self.done = 0, False

        def reset(self):
            self.idx, self.done = 0, False
            return frames[0], {"critic": frames[0]}

        def step(self, cmd):
            prev = frames[self.idx]
            self.idx += 1
            cur = frames[self.idx]
            e = Event(active_decision=True, active_match=is_active_match_state(prev), result=int(self.idx == 8))
            return cur, 0.1, False, False, dict(critic=cur, events=[e], round_change=self.idx == 9,
                                                true_round_start=self.idx == 9,
                                                active_match_state=is_active_match_state(cur))

        def close(self):
            self.done = True

    monkeypatch.setattr(rollout, "HeadlessBattleEnv", ScriptedEnv)
    plan = dict(dual=False, p1_char=5, opponents=(15,), difficulty=3, aggressive=False, reward_profile="clean_v9")
    sampler = rollout.Sampler(0, str(tmp_path / "anchor.pt"), seed=5, hoist_critic_anchor=False)
    actor, critic, done = [], [], []
    for n_steps in (6, 6, 4):
        out = sampler.collect(str(tmp_path / "learner.pt"), n_steps, plan)
        assert out["actor"][0].shape == (n_steps, NUM_NUMERIC_V11) and np.isfinite(out["bootstrap"])
        actor.append(out["actor"][0])
        critic.append(out["critic"][0])
        done += list(out["done"])
    actor, critic = np.concatenate(actor), np.concatenate(critic)
    ref, want = FrameTracker(), []
    for t in range(16):
        ref.update(frames[t], 0)
        want.append(habit_features(ref.habit))
        if done[t]:
            ref.reset()                                     # what Sampler._reset_recurrent_state does
    assert any(done[:9]) and _counts(ref) == dict(zip(HABIT_COUNTERS, NO_HABIT), T=15, air=2, jump=2, dash_f=1,
                                                  melee=3, block=1, ab_end=1, ab_jump=1)
    assert np.array_equal(actor[:, H0:], np.asarray(want, dtype=np.float32))
    assert np.array_equal(critic[:, H0:], actor[:, H0:])   # no delay in this stand-in: both see the same
    assert actor[15, H0] > actor[7, H0] > 0.0               # still growing after the round reset


# --- 8. BC through the cached path ----------------------------------------------------------------

@needs_cache
def test_v11_bc_three_step_smoke(tmp_path):
    """`train_bc --feature-version 11 --character 18 --steps 3 --ddp-procs 1`, in process: warm start
    from a v10 checkpoint (upgrade_v8_family), three updates and a validation pass on the cached
    path, a checkpoint under data/v11_dev/ that the live predictor loads."""
    from soku_ai import train_bc as tb
    from soku_ai.policy import make_predictor
    from soku_ai.wire_cache import load_raw_cache

    torch.set_num_threads(2)
    # The epoch function alone, on four matches of character 18.
    rc = load_raw_cache(RAW_CACHE_DIR)
    rows, _ = tb.split(REPO_ROOT / "data" / "shards_v3", 18, 42, val_fraction=0.10, global_val_split=True, cache_dir=rc)
    torch.manual_seed(0)
    net = SokuActorCritic(32, 11)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    before = net.actor.query[0].weight.detach().clone()
    m = tb._run_epoch_v8_cached(rows[:4], net, torch.device("cpu"), 16, opt, 3, None, 7, rc, False,
                                torch.tensor([1.0] + [16.0] * 7), 4, 1, 4, 0.3, 0.15, False)
    assert m["updates"] == 3 and np.isfinite(m["loss"])
    assert float((net.actor.query[0].weight.detach() - before)[:, H0:H1].abs().max()) > 0     # habit inputs are learning

    # The whole train() entry point.
    torch.manual_seed(1)
    init = tmp_path / "v10_init.pt"
    torch.save(dict(config=dict(wire_version=w.VERSION, feature_version=10, d=32, delay=4, delay_min=1, character=-1),
                    model_state_dict=SokuActorCritic(32, 10).state_dict()), init)
    DEV_DIR.mkdir(exist_ok=True)
    out = DEV_DIR / "smoke_v11_bc.pt"
    losses = tb.train(
        str(REPO_ROOT / "data" / "shards_v3"), steps=3, out=str(out), character=18, feature_version=11,
        init_from=str(init), chunk=16, frames_per_match=64, delay=4, delay_min=1, batch_size=4, epochs=1,
        no_mirror=True, threads=2, ddp_procs=1, calibrate_intent=False, cache_dir=str(RAW_CACHE_DIR),
    )
    assert len(losses) == 1 and np.isfinite(losses[0])
    ck = torch.load(out, map_location="cpu", weights_only=True)
    assert ck["config"]["feature_version"] == 11 and ck["train_metrics"]["updates"] == 3
    assert ck["model_state_dict"]["actor.query.0.weight"].shape == (32, 257)
    assert ck["val_metrics"] is not None and np.isfinite(ck["val_metrics"]["loss"])
    predict = make_predictor(ck)
    out_a, h = predict(_f(1, 0), 0, None)
    assert predict.feature_version == 11 and len(out_a) == 4 and h[1].habit[H_T] == 1
