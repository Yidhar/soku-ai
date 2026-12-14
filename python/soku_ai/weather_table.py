"""Static weather mechanics of Touhou Hisoutensoku 1.10a (v12 rev 3 numeric tail, `weather_block`).

Weather ids are SokuLib's `Weather` enum (vendor/SokuLib/src/Weather.hpp): 0 Sunny .. 20 Twilight, 21 Clear (no
weather). What the replays show (data/shards_v3, checked 2026-12-11): while a weather is forecast `weather` is 21,
`displayed_weather` is the forecast and `weather_counter` rises (1 .. 999; forecasts can change while it rises);
when it fills, `weather` becomes the active weather and the counter counts down (from 999, 749 for Typhoon /
Sun Shower, 499 for Tempest) to 0, then both go back to 21. Under Aurora the HUD keeps showing 19 while `weather`
is the weather whose effect is applied (seen: 10, 13, 16, 18), so the effect columns below follow `weather`.

Effect columns (1 = the active weather has this mechanic). Sources: the Touhou Wiki weather page of Hisoutensoku
and the Hisouten fandom wiki (searched 2026-12-11), plus the th123_ai tool for Cloudy (its card-cost function
subtracts 1 from spell cards of cost > 1 under weather 2). Drizzle (1), Snow (7), Scorching Sun (17) and Twilight
(20) are not modelled (the sources disagree or say nothing reliable); they set only `other_effect`.
"""
import numpy as np

N_WEATHERS = 22
CLEAR = 21
AURORA = 19
CLOUDY = 2

EFFECTS = (
    "no_block",            # Typhoon: guarding is impossible (bullets can still be grazed)
    "no_hitstun",          # Typhoon: hits cause no hitstun / flinch
    "wrong_block_crush",   # Sun Shower: a wrongly blocked melee attack guard-crushes at once
    "no_ground_tech",      # Diamond Dust: no ground tech (getting up costs health)
    "counter_hit_all",     # Dust Storm: every hit is a counter hit
    "lifesteal",           # Heavy Fog: damage dealt heals the attacker
    "regen_last_hitter",   # Calm: the last player to land a hit regenerates health
    "spell_cost_minus1",   # Cloudy: spell cards of cost > 1 cost one card less
    "skill_cancel",        # Blue Sky: special moves cancel into each other
    "skills_max_level",    # Sprinkle: every skill acts at maximum level
    "melee_grazeable",     # Spring Haze: melee attacks can be grazed
    "orb_regen_bullet_up", # Hail: spirit orbs recover twice as fast, bullets are stronger
    "cheap_flight",        # Sunny: border escape free, flight costs halved
    "air_mobility",        # Tempest: aerial movement is stronger
    "distance_shift",      # River Mist: the distance between the fighters oscillates
    "hand_hidden",         # Mountain Vapor: the hand is hidden and shuffled (ends when a card is used)
    "slams",               # Monsoon: attacks cause wall / ground slams
    "other_effect",        # an active weather whose effect is not modelled above
)
_BY_WEATHER = {
    0: ("cheap_flight",),
    1: ("other_effect",),
    2: ("spell_cost_minus1",),
    3: ("skill_cancel",),
    4: ("orb_regen_bullet_up",),
    5: ("melee_grazeable",),
    6: ("lifesteal",),
    7: ("other_effect",),
    8: ("wrong_block_crush",),
    9: ("skills_max_level",),
    10: ("air_mobility",),
    11: ("hand_hidden",),
    12: ("distance_shift",),
    13: ("no_block", "no_hitstun"),
    14: ("regen_last_hitter",),
    15: ("no_ground_tech",),
    16: ("counter_hit_all",),
    17: ("other_effect",),
    18: ("slams",),
    19: ("other_effect",),     # Aurora itself (its applied effect shows as another `weather` id)
    20: ("other_effect",),
}
EFFECT_TABLE = np.zeros((N_WEATHERS + 1, len(EFFECTS)), dtype=np.float32)   # row 22: out of range ids
for _w, _names in _BY_WEATHER.items():
    for _n in _names:
        EFFECT_TABLE[_w, EFFECTS.index(_n)] = 1.0

STATE_NAMES = ("active", "forecast", "rising", "remaining", "aurora")
CARD_NAMES = ("me_front_cost", "me_front_ready", "opp_front_cost", "opp_front_ready")
WEATHER_DIM = len(STATE_NAMES) + len(EFFECTS) + len(CARD_NAMES)      # 27


def weather_block(weather, displayed, counter_feat, me_cost_feat, me_count_feat, op_cost_feat, op_count_feat,
                  opp_known):
    """float32 [N, WEATHER_DIM]: weather state, effect columns of the active weather and both fighters' front card
    cost / readiness under it. Inputs are per-row arrays taken from the feature tensors both data paths build
    (weather / displayed_weather ids of the weather tensor, numeric column 11 = clamp(counter / 1000, 0, 2), the
    ext block's front-card cost / 5 and card count / 5), so the live and the cache path agree exactly.
      state:   active (weather != 21), forecast (no weather, a forecast shown), rising = counter / 999 while
               forecast, remaining = counter / 999 while active, aurora (HUD shows Aurora, another effect applies)
      effects: EFFECT_TABLE row of the active weather (zero while none is active)
      cards:   front card cost / 5 (Cloudy: spell cards of cost > 1 cost one less), ready = a front card exists and
               its cost <= full cards; the opponent's masked by opp_known"""
    w = np.asarray(weather, dtype=np.int64).reshape(-1)
    disp = np.asarray(displayed, dtype=np.int64).reshape(-1)
    n = len(w)
    counter = np.rint(np.asarray(counter_feat, dtype=np.float64).reshape(-1) * 1000.0)
    active = (w >= 0) & (w < CLEAR)
    forecast = ~active & (disp >= 0) & (disp < CLEAR)
    out = np.zeros((n, WEATHER_DIM), dtype=np.float32)
    out[:, 0] = active
    out[:, 1] = forecast
    out[:, 2] = np.where(forecast, np.clip(counter / 999.0, 0.0, 1.0), 0.0)
    out[:, 3] = np.where(active, np.clip(counter / 999.0, 0.0, 1.0), 0.0)
    out[:, 4] = active & (disp == AURORA) & (w != AURORA)
    e0 = len(STATE_NAMES)
    out[:, e0:e0 + len(EFFECTS)] = np.where(active[:, None], EFFECT_TABLE[np.clip(w, 0, N_WEATHERS)], 0.0)
    cloudy = active & (w == CLOUDY)
    c0 = e0 + len(EFFECTS)
    known = np.asarray(opp_known, dtype=np.float64).reshape(-1)
    for k, (cf, nf, mask) in enumerate(((me_cost_feat, me_count_feat, np.ones(n)), (op_cost_feat, op_count_feat, known))):
        cost = np.rint(np.asarray(cf, dtype=np.float64).reshape(-1) * 5.0)
        count = np.rint(np.asarray(nf, dtype=np.float64).reshape(-1) * 5.0)
        has = cost > 0
        eff = np.where(cloudy & (cost > 1), cost - 1, cost)
        out[:, c0 + 2 * k] = np.where(has, np.clip(eff / 5.0, 0.0, 1.0), 0.0) * mask
        out[:, c0 + 2 * k + 1] = (has & (eff <= count)) * mask
    return out


# ---- V14 extensions (backward-compatible additions; V13 EFFECT_TABLE / EFFECTS remain untouched) --------

SPRING_HAZE = 5
SUN_SHOWER = 8
TEMPEST = 10
MOUNTAIN_VAPOR = 11
RIVER_MIST = 12
TYPHOON = 13

# Split V13's `other_effect` into 4 distinct mechanics:
#   w=1  Drizzle       -> drizzle_spell_up   (spell card damage up)
#   w=7  Snow          -> snow_gauge_drain   (taking hits drains card gauge)
#   w=17 Scorching Sun -> scorching_high_atk (attack power up at high altitude / heat)
#   w=19 Aurora / w=20 Twilight -> aurora_unknown (masked Aurora or unmodelled Twilight)
EFFECTS_V14 = EFFECTS[:-1] + (
    "drizzle_spell_up",
    "snow_gauge_drain",
    "scorching_high_atk",
    "aurora_unknown",
)

_BY_WEATHER_V14 = {
    **{k: v for k, v in _BY_WEATHER.items() if k not in (1, 7, 17, 19, 20)},
    1: ("drizzle_spell_up",),
    7: ("snow_gauge_drain",),
    17: ("scorching_high_atk",),
    19: ("aurora_unknown",),
    20: ("aurora_unknown",),
}

EFFECT_TABLE_V14 = np.zeros((N_WEATHERS + 1, len(EFFECTS_V14)), dtype=np.float32)  # row 22: out of range
for _w, _names in _BY_WEATHER_V14.items():
    for _n in _names:
        EFFECT_TABLE_V14[_w, EFFECTS_V14.index(_n)] = 1.0
_EFFECT_TABLE_V14_PY = [tuple(float(v) for v in row) for row in EFFECT_TABLE_V14.tolist()]
_ZERO_EFF_V14 = (0.0,) * len(EFFECTS_V14)

# Per-weather true max active countdown verified empirically on 24M frames of 1.10a replays:
#   Spring Haze (5) / Tempest (10): 500
#   Sun Shower (8) / River Mist (12) / Typhoon (13): 750
#   All other weathers + forecast rise: 999
WEATHER_MAX_COUNTER = np.full(N_WEATHERS + 1, 999.0, dtype=np.float32)
WEATHER_MAX_COUNTER[SPRING_HAZE] = 500.0
WEATHER_MAX_COUNTER[TEMPEST] = 500.0
WEATHER_MAX_COUNTER[SUN_SHOWER] = 750.0
WEATHER_MAX_COUNTER[RIVER_MIST] = 750.0
WEATHER_MAX_COUNTER[TYPHOON] = 750.0
_MAX_COUNTER_PY = tuple(float(v) for v in WEATHER_MAX_COUNTER.tolist())

STATE_COLS_V14 = ("active", "forecast", "displayed_differs", "remaining", "progress")
WEATHER_COLS_V14 = STATE_COLS_V14 + EFFECTS_V14 + tuple(f"forecast_{e}" for e in EFFECTS_V14)
WEATHER_DIM_V14 = len(WEATHER_COLS_V14)  # 5 + 21 + 21 = 47


def weather_features_v14(weather, displayed, counter, aurora_mask: bool = True):
    """float32 [N, WEATHER_DIM_V14]: V14 weather state + active EFFECTS_V14 + forecast EFFECTS_V14.
    `aurora_mask=True` (Actor-fair): masks active copied weather to AURORA (19) and uses AURORA's max counter
    (999) so zero hidden copied-weather signal leaks through either effects or remaining-time divisor.
    `aurora_mask=False` (CTDE Critic): exposes true active weather and its true max counter."""
    w = np.asarray(weather, dtype=np.int64).reshape(-1)
    d = np.asarray(displayed, dtype=np.int64).reshape(-1)
    c = np.asarray(counter, dtype=np.float64).reshape(-1)
    active = (w >= 0) & (w < CLEAR)
    forecast = ~active & (d >= 0) & (d < CLEAR)
    w_vis = np.where(active & (d == AURORA), AURORA, w) if aurora_mask else w
    w_clip = np.clip(w_vis, 0, N_WEATHERS)
    d_clip = np.clip(d, 0, N_WEATHERS)
    denom = WEATHER_MAX_COUNTER[w_clip].astype(np.float64)
    n_eff = len(EFFECTS_V14)
    out = np.zeros((len(w), WEATHER_DIM_V14), dtype=np.float32)
    out[:, 0] = active
    out[:, 1] = forecast
    out[:, 2] = active & (d != w_vis)
    out[:, 3] = np.where(active, np.clip(c / denom, 0.0, 1.0), 0.0)
    out[:, 4] = np.where(forecast, np.clip(c / 999.0, 0.0, 1.0), 0.0)
    out[:, 5:5 + n_eff] = np.where(active[:, None], EFFECT_TABLE_V14[w_clip], 0.0)
    out[:, 5 + n_eff:] = np.where(forecast[:, None], EFFECT_TABLE_V14[d_clip], 0.0)
    return out


def weather_features_v14_one(weather: int, displayed: int, counter: float, aurora_mask: bool = True) -> tuple[float, ...]:
    """Plain-Python scalar twin of `weather_features_v14` (exact parity for live_v14)."""
    active = 0 <= weather < CLEAR
    forecast = (not active) and (0 <= displayed < CLEAR)
    w_vis = AURORA if (aurora_mask and active and displayed == AURORA) else weather
    w_clip = 0 if w_vis < 0 else (N_WEATHERS if w_vis > N_WEATHERS else w_vis)
    d_clip = 0 if displayed < 0 else (N_WEATHERS if displayed > N_WEATHERS else displayed)
    rem = 0.0
    if active:
        r = float(counter) / _MAX_COUNTER_PY[w_clip]
        rem = 0.0 if r < 0.0 else (1.0 if r > 1.0 else r)
    prog = 0.0
    if forecast:
        p = float(counter) / 999.0
        prog = 0.0 if p < 0.0 else (1.0 if p > 1.0 else p)
    eff_a = _EFFECT_TABLE_V14_PY[w_clip] if active else _ZERO_EFF_V14
    eff_f = _EFFECT_TABLE_V14_PY[d_clip] if forecast else _ZERO_EFF_V14
    return (
        1.0 if active else 0.0,
        1.0 if forecast else 0.0,
        1.0 if (active and displayed != w_vis) else 0.0,
        rem,
        prog,
        *eff_a,
        *eff_f,
    )
