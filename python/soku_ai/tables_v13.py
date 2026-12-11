"""Dense, collision-free lookup tables of the v13 model (built by tools/build_tables_v13.py; row 0 = padding).

  act_index(char, action)   1..N_ACT for a fighter's own action (< 800) of that character, else 0
  card_index(char, card)    1..N_CARD for a real card of that character's deck (system cards are shared), else 0
  CARD_SEM[row]             static card semantics (tools/build_tables_v13.SEM_NAMES)
  CARD_COST[row]            base cost (system / skill 1, except 12 "宵越しの銭" = 0)
  obj_act_index(char, act)  1..889 dense object-action rows (python/soku_ai/obj_action_index_v1.json, = model_v12)
All functions take numpy arrays (any shape) and return int64 arrays of the same shape.
"""
from pathlib import Path

import numpy as np

_Z = np.load(Path(__file__).with_name("tables_v13.npz"))
ACT_KEYS = _Z["act_keys"]
CARD_KEYS = _Z["card_keys"]
CARD_SEM = _Z["card_sem"]
CARD_SEM_NAMES = tuple(str(x) for x in _Z["card_sem_names"])
CARD_COST = _Z["card_cost"].astype(np.int64)
N_ACT = len(ACT_KEYS) + 1          # embedding rows incl. padding
N_CARD = len(CARD_KEYS) + 1
N_OBJ_ACT = 890
NO_CARD = 65535
SYS_KEY = 0xFFFF


def _lookup(keys, key):
    i = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
    return np.where(keys[i] == key, i + 1, 0)


def act_index(char, action):
    c = np.asarray(char, dtype=np.int64)
    a = np.asarray(action, dtype=np.int64)
    ok = (c >= 0) & (c < 20) & (a >= 0) & (a < 800)
    return np.where(ok, _lookup(ACT_KEYS, (np.clip(c, 0, 19) << 16) | np.clip(a, 0, 0xFFFF)), 0)


def card_index(char, card):
    c = np.asarray(char, dtype=np.int64)
    k = np.asarray(card, dtype=np.int64)
    sys_card = (k >= 0) & (k < 100)
    key = np.where(sys_card, (SYS_KEY << 16) | np.clip(k, 0, 0xFFFF), (np.clip(c, 0, 19) << 16) | np.clip(k, 0, 0xFFFF))
    ok = (k >= 0) & (k < NO_CARD) & (sys_card | ((c >= 0) & (c < 20)))
    return np.where(ok, _lookup(CARD_KEYS, key), 0)


def obj_act_index(char, action):
    from .model_v12 import obj_action_ids
    return obj_action_ids(char, action)
