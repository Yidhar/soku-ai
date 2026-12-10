"""Shared constants/helpers for the offline opponent-model (test-time adaptation) experiment.

Everything here is read-only with respect to the rest of the repository.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

SHARDS = ROOT / "data" / "shards_v3"
RAW_CACHE = ROOT / "data" / "cache" / "shards_v3_raw"
BACKBONE = ROOT / "data" / "v10_bc_all.pt"
OUT = ROOT / "data" / "opp_model"
FEATS = OUT / "feats"

N_CLASSES = 12
CLASS_NAMES = (
    "idle/walk/crouch/land", "jump/fall", "fwd dash", "backdash", "air dash/flight", "blocking",
    "hit/knockdown", "tech (wake-up/air)", "melee", "bullet", "skill", "spell/other",
)
HORIZON = 15          # label = opponent action class this many frames later (true frames)
STRIDE = 2            # store every 2nd fought frame
OBS_DELAY = 3         # fixed observation delay of the fair view (frames)
N_CHARS = 20


def action_class(a: int) -> int:
    """12-way opponent action class of a Soku action id (see the experiment specification)."""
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


CLASS_LUT = np.array([action_class(a) for a in range(4096)], dtype=np.int8)


def classes_of(actions: np.ndarray) -> np.ndarray:
    return CLASS_LUT[np.clip(actions, 0, 4095)]


def lower_priority():
    """Run below every normal-priority process (the live game / agent share this machine)."""
    try:
        import psutil
        psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if os.name == "nt" else 15)
    except Exception:
        pass


def load_matches():
    return json.loads((OUT / "matches.json").read_text())


def feat_path(stem: str, side: int) -> Path:
    return FEATS / f"{stem}_s{side}.npz"


def load_unit(stem: str, side: int):
    """One (match, observer side) unit as a dict of numpy arrays (feat stays float16)."""
    with np.load(feat_path(stem, side), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ----------------------------------------------------------------------------------------------
# Predictor head, data loading and metrics (used by train.py and tta.py)
# ----------------------------------------------------------------------------------------------

def make_head(feat_dim=256, hidden=128, n_classes=N_CLASSES):
    import torch
    from torch import nn

    class Head(nn.Module):
        """Linear(F,128) [+ opponent-character embedding] -> ReLU -> FiLM -> Linear(128,12).

        The FiLM parameters (gamma, beta; zero-initialised = identity) and the output bias are the
        "opponent adapter": they stay frozen during base training and are the only thing adapted
        between rounds.
        """

        def __init__(self):
            super().__init__()
            self.register_buffer("mu", torch.zeros(feat_dim))
            self.register_buffer("sd", torch.ones(feat_dim))
            self.inp = nn.Linear(feat_dim, hidden)
            self.char = nn.Embedding(N_CHARS, hidden)
            nn.init.zeros_(self.char.weight)
            self.gamma = nn.Parameter(torch.zeros(hidden), requires_grad=False)
            self.beta = nn.Parameter(torch.zeros(hidden), requires_grad=False)
            self.out = nn.Linear(hidden, n_classes)

        def hidden(self, x, c):
            """Post-ReLU hidden activation (everything before the adapter)."""
            return torch.relu(self.inp((x - self.mu) / self.sd) + self.char(c))

        def forward(self, x, c):
            h = self.hidden(x, c)
            return self.out(h * (1.0 + self.gamma) + self.beta)

    return Head()


# Label schemes.  "base" is the 12-class scheme of the specification.  "fine" (supplementary) only
# splits class 7: air tech (180/181) stays 7, the three wake-up options get their own classes.
SCHEMES = {
    "base": CLASS_NAMES,
    "fine": CLASS_NAMES[:7] + ("air tech", ) + CLASS_NAMES[8:] + ("wake-up roll fwd", "wake-up roll back", "wake-up in place"),
}


def scheme_classes(actions: np.ndarray, scheme: str) -> np.ndarray:
    c = classes_of(actions).copy()
    if scheme == "fine":
        for k, a in enumerate((197, 198, 199)):
            c[actions == a] = N_CLASSES + k
    elif scheme != "base":
        raise ValueError(scheme)
    return c


def suffix(scheme: str) -> str:
    return "" if scheme == "base" else f"_{scheme}"


def load_units(stems, *, with_feat=True, min_samples=1, scheme="base"):
    """All (match, side) units of the given matches: list of dicts (feat float16)."""
    units = []
    for stem in stems:
        for side in (0, 1):
            p = feat_path(stem, side)
            with np.load(p, allow_pickle=False) as z:
                u = {k: z[k] for k in z.files if with_feat or k != "feat"}
            if len(u["label"]) < min_samples:
                continue
            u["stem"], u["side"] = stem, side
            if scheme != "base":
                u["label"] = scheme_classes(u["label_act"], scheme)
                u["cur"] = scheme_classes(u["cur_act"], scheme)
                u["obs"] = np.where(u["obs_act"] >= 0, scheme_classes(np.maximum(u["obs_act"], 0), scheme), -1).astype(np.int8)
            u["opp_char"], u["me_char"] = int(u["opp_char"]), int(u["me_char"])
            units.append(u)
    return units


def subset_masks(u):
    """Boolean masks of the reported sample subsets of one unit."""
    cur, lab, act = u["cur"], u["label"], u["cur_act"]
    return {
        "all": np.ones(len(lab), dtype=bool),
        "decision": lab != cur,                         # the opponent's class changes within the horizon
        "wakeup": (act == 97) | (act == 98),            # opponent currently knocked down
        "postblock": cur == 5,                          # opponent currently in blockstun
    }


SUBSETS = ("all", "decision", "wakeup", "postblock")
