"""Weather mechanics for v13 (static table: soku_ai.weather_table, ids = SokuLib Weather enum, 21 = none).

State split (verified on replays, see weather_table): `weather` is the weather whose effect applies (21 while
none), `displayed_weather` what the HUD shows (the forecast while none is active; under Aurora it keeps showing
19 while `weather` is the copied weather), `weather_counter` rises while forecast and counts down while active.
Columns: active, forecast, displayed_differs (HUD id != applied id while active: Aurora), remaining (counter / 999
while active), progress (counter / 999 while forecast), then the effect columns of the APPLIED weather
(weather_table.EFFECTS, zero while none). `weather_features` (numpy) and `weather_features_one` agree exactly.
`front_card_cost` applies Cloudy's -1 to spell cards of cost > 1 (the th123_ai tool's rule)."""
import numpy as np

from ..weather_table import AURORA, CLEAR, CLOUDY, EFFECT_TABLE, EFFECTS, N_WEATHERS

STATE_COLS = ("active", "forecast", "displayed_differs", "remaining", "progress")
WEATHER_COLS = STATE_COLS + EFFECTS


def weather_features(weather, displayed, counter):
    """float64 [N, len(WEATHER_COLS)] from per-row weather / displayed_weather ids and the raw weather counter."""
    w = np.asarray(weather, dtype=np.int64).reshape(-1)
    d = np.asarray(displayed, dtype=np.int64).reshape(-1)
    c = np.asarray(counter, dtype=np.float64).reshape(-1)
    active = (w >= 0) & (w < CLEAR)
    forecast = ~active & (d >= 0) & (d < CLEAR)
    out = np.zeros((len(w), len(WEATHER_COLS)))
    out[:, 0] = active
    out[:, 1] = forecast
    out[:, 2] = active & (d != w)
    out[:, 3] = np.where(active, np.clip(c / 999.0, 0.0, 1.0), 0.0)
    out[:, 4] = np.where(forecast, np.clip(c / 999.0, 0.0, 1.0), 0.0)
    out[:, len(STATE_COLS):] = np.where(active[:, None], EFFECT_TABLE[np.clip(w, 0, N_WEATHERS)], 0.0)
    return out


def weather_features_one(weather, displayed, counter):
    active = 0 <= weather < CLEAR
    forecast = (not active) and 0 <= displayed < CLEAR
    c = min(max(counter / 999.0, 0.0), 1.0)
    eff = EFFECT_TABLE[min(max(weather, 0), N_WEATHERS)].tolist() if active else [0.0] * len(EFFECTS)
    return (float(active), float(forecast), float(active and displayed != weather), c if active else 0.0,
            c if forecast else 0.0, *(float(v) for v in eff))


def front_card_cost(cost, weather):
    """Cost of a card under the weather: Cloudy (2) takes one off spell cards costing more than 1."""
    cost = np.asarray(cost, dtype=np.int64)
    return np.where((np.asarray(weather) == CLOUDY) & (cost > 1), cost - 1, cost)


__all__ = ["WEATHER_COLS", "STATE_COLS", "weather_features", "weather_features_one", "front_card_cost", "AURORA"]
