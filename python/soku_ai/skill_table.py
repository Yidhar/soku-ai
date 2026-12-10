"""Engine-verified skill input table (do not edit by hand; regenerate with scripts/probe_skill_inputs.py).

SKILL_SLOT_MOTION[character][slot] is the command the 1.10a engine maps to skill slot `slot`, where a
skill action ID is 500 + 20*slot + 5*card_variant + {0: B, 1: C, 2: air B, 3: air C}. Each entry was
measured by inputting the motion in a real headless battle and reading back the action the engine
started; the four entries marked "replays" cannot be triggered from an idle ground state (Alice needs
dolls, Aya's is air-only, Suwako's depend on stance) and come from 2148 human replays instead.
Some skills ignore the B/C distinction (same action for both), so the trigger button must be read from
the recorded keys, not from the action ID.
"""

SKILL_SLOT_MOTION = {
    0: {0: "236", 1: "214", 2: "421", 3: "623"},  # reimu
    1: {0: "214", 1: "623", 2: "22", 3: "236"},  # marisa
    2: {0: "623", 1: "214", 2: "236", 3: "22"},  # sakuya
    3: {0: "236", 1: "623", 2: "214", 3: "22"},  # alice  # slot 3: replays
    4: {0: "236", 1: "22", 2: "623", 3: "214", 4: "421"},  # patchouli
    5: {0: "236", 1: "623", 2: "214", 3: "22"},  # youmu
    6: {0: "236", 1: "214", 2: "623", 3: "22"},  # remilia
    7: {0: "214", 1: "236", 2: "421", 3: "623"},  # yuyuko
    8: {0: "236", 1: "623", 2: "214", 3: "421"},  # yukari
    9: {0: "236", 1: "623", 2: "214", 3: "22"},  # suika
    10: {0: "236", 1: "214", 2: "623", 3: "22"},  # reisen
    11: {0: "236", 1: "214", 2: "22", 3: "421"},  # aya  # slot 2: replays
    12: {0: "236", 1: "623", 2: "22", 3: "214"},  # komachi
    13: {0: "236", 1: "623", 2: "22", 3: "214"},  # iku
    14: {0: "214", 1: "22", 2: "236", 3: "623"},  # tenshi
    15: {0: "236", 1: "22", 2: "623", 3: "214"},  # sanae
    16: {0: "236", 1: "214", 2: "22", 3: "623"},  # cirno
    17: {0: "214", 1: "623", 2: "22", 3: "236"},  # meiling
    18: {0: "623", 1: "236", 2: "22", 3: "214"},  # utsuho
    19: {0: "214", 1: "623", 2: "236", 3: "22"},  # suwako  # slot 0: replays  # slot 2: replays
}

# Macro intents the action space can execute (env.MOTIONS): 1=236 2=623 3=214 4=22. 421 has no macro yet.
MOTION_INTENT = {"236": 1, "623": 2, "214": 3, "22": 4}


def skill_slot(action: int):
    """Skill slot of an action ID, or None if it is not a skill action (500..599)."""
    return (action - 500) // 20 if 500 <= action < 600 else None


# v12 adds the 421 macro as intent 8 (env.MOTIONS[8]).
MOTION_INTENT_V12 = {**MOTION_INTENT, "421": 8}


def skill_intent(character: int, action: int, with_421: bool = False):
    """Macro intent (1..4, and 8 for 421 when `with_421`) the engine needs for this skill action, or None
    (not a skill / 421 below v12 / unknown)."""
    slot = skill_slot(action)
    if slot is None:
        return None
    table = MOTION_INTENT_V12 if with_421 else MOTION_INTENT
    return table.get(SKILL_SLOT_MOTION.get(int(character), {}).get(slot))
