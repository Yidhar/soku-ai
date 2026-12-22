"""Shared frame predicates and input durations; no policy, checkpoint or training dependency."""
import math

HOLD_DURATIONS_LEGACY = (1, 2, 3, 6)
HOLD_DURATIONS_V8 = (1, 2, 3, 4)


def is_crushed(a: int) -> bool:
    return a in (143, 145)


def is_hitstun_v9(a: int) -> bool:
    return 50 <= a < 97


def is_blockstun(a: int) -> bool:
    return 150 <= a <= 166


def is_recoverable_exit_state(a: int) -> bool:
    return (50 <= a <= 99) or (a in (100, 143, 145, 180, 181)) or (197 <= a <= 199)


def is_sentinel_object(o) -> bool:
    """Drop Soku far-offscreen zero-hitbox helper objects whose pos stores timer/sentinel bits (±1e10).
    Preserves 100% of on-screen w==0, h==0, collision==0 projectile/laser telegraphs.
    """
    return o.w == 0 and o.h == 0 and (abs(o.x) > 3000.0 or abs(o.y) > 3000.0)


def hold_lock_on(view, side, close_px):
    """True when a hold-lock controller decides every frame: the opponent (as the view shows it) is in hitstun or guard
    crush, or the fighters are closer than `close_px` (Euclidean, pixels). None disables the distance rule."""
    o = view.players[1 - side]
    if o.face == 0:
        return False
    if is_hitstun_v9(o.action) or is_crushed(o.action):
        return True
    if close_px is None:
        return False
    me = view.players[side]
    return math.hypot(o.x - me.x, o.y - me.y) < float(close_px)
