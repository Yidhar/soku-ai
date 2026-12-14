"""Auxiliary opponent-prediction task of PPO (`train_ppo --opp-pred-coef`).

An optional head on the policy's actor features (`SokuActorCritic.opp_pred`) predicts the opponent's
action class HORIZON frames ahead. The class map is the one of the offline experiment
(scripts/opp_model/common.py); it lives here so that training code never imports from scripts/.
"""
import numpy as np
from torch.nn import functional as F

N_CLASSES = 12
CLASS_NAMES = (
    "idle/walk/crouch/land", "jump/fall", "fwd dash", "backdash", "air dash/flight", "blocking",
    "hit/knockdown", "tech (wake-up/air)", "melee", "bullet", "skill", "spell/other",
)
HORIZON = 15          # label = opponent action class this many frames later (true frames)


def action_class(a: int) -> int:
    """12-way opponent action class of a Soku action id."""
    if a <= 5 or a == 10:
        return 0
    if 6 <= a <= 9:
        return 1
    if a == 200:
        return 2
    if a == 201:
        return 3
    if 202 <= a <= 215:
        return 4
    if 150 <= a <= 166:
        return 5
    if 50 <= a <= 107:
        return 6
    if a in (180, 181, 197, 198, 199):
        return 7
    if 300 <= a < 400:
        return 8
    if 400 <= a < 500:
        return 9
    if 500 <= a < 600:
        return 10
    return 11


def action_class_v14(a: int) -> int:
    """V14 12-way opponent action class (preserves legacy `action_class` bit-for-bit for V9-V13).
    Fixes: act==11 (Cirno/Reisen extra air-jump -> 1), Suwako 218/219 (dive/burrow -> 4),
    and 100..114 (all 20 chars' grab-victim animations incl. 101 Remilia & 113 Utsuho/Meiling -> 6)."""
    if a <= 5 or a == 10:
        return 0
    if (6 <= a <= 9) or a == 11:
        return 1
    if a == 200:
        return 2
    if a == 201:
        return 3
    if (202 <= a <= 215) or a in (218, 219):
        return 4
    if 150 <= a <= 166:
        return 5
    if 50 <= a <= 114:
        return 6
    if a in (180, 181, 197, 198, 199):
        return 7
    if 300 <= a < 400:
        return 8
    if 400 <= a < 500:
        return 9
    if 500 <= a < 600:
        return 10
    return 11


ACTION_CLASS_V14_LUT = np.asarray([action_class_v14(a) for a in range(1024)], dtype=np.int64)


def action_class_v14_batch(actions) -> np.ndarray:
    """Vectorized int64 V14 12-way opponent action class lookup."""
    a = np.asarray(actions, dtype=np.int64)
    return ACTION_CLASS_V14_LUT[np.clip(a, 0, len(ACTION_CLASS_V14_LUT) - 1)]


def opp_pred_tick(frame, side, episode=0):
    """What label construction keeps of one TRUE (undelayed) frame, for the player `side`:
    `(round key, fought, both players alive, opponent's action class)`. `episode` tells matches apart."""
    return (
        (episode, int(frame.p1_wins) + int(frame.p2_wins)),
        int(frame.match_state) == 2,
        all(p.hp > 0 for p in frame.players),
        action_class(int(frame.players[1 - side].action)),
    )


def opp_pred_labels(ticks, horizon=HORIZON):
    """`ticks`: `opp_pred_tick` of consecutive frames. Returns int8 `(label, cur)`, one entry per tick.

    `label[t]` is the opponent's class `horizon` frames after tick t, or -1 (masked) unless t and
    t + horizon are both fought frames of the same round and both players are alive at t; the last
    `horizon` ticks, whose future is not known yet, are masked too. `cur[t]` is the class at t.
    """
    n = len(ticks)
    cur = np.fromiter((t[3] for t in ticks), dtype=np.int8, count=n)
    label = np.full(n, -1, dtype=np.int8)
    for t in range(n - horizon):
        key, fought, alive, _ = ticks[t]
        key2, fought2, _, cls2 = ticks[t + horizon]
        if fought and alive and fought2 and key == key2:
            label[t] = cls2
    return label, cur


def opp_pred_terms(logits, label, cur):
    """Cross-entropy over the valid (`label >= 0`) rows and the counts behind the logged accuracies.
    Returns `(loss, n, hits, n_change, hits_change)`; "change" rows are those whose label differs from
    the opponent's class at t. Without a valid row the loss is a zero that still depends on `logits`.
    """
    valid = label >= 0
    n = int(valid.sum())
    if not n:
        return logits.sum() * 0, 0, 0, 0, 0
    lg, y = logits[valid], label[valid]
    hit = lg.argmax(-1) == y
    change = y != cur[valid]
    return F.cross_entropy(lg, y), n, int(hit.sum()), int(change.sum()), int((hit & change).sum())
