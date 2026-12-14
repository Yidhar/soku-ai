"""Optional PE residency (V13 `carrier9_v1` + V14 `v14_all`).

A latent carrier is NOT a live attack or a positive trigger. No future information.
Preserve exact legacy PE order and truncate only EXTRA candidates.
A PB overflow remains subject to the original background capacity.

Modes:
  - off          no latent carrier admission
  - carrier9_v1  V13: 9 verified base latent carriers (untouched)
  - v14_all      V14: 9 base + 13 verified PAIRS + 7 COLLISION_ONLY + Reisen 10|847 + 6 startup carriers
                 + 16 Wave-2 verified pairs (52 char pairs) + 2 char-agnostic system traps (*|1016, *|1020)
"""
from __future__ import annotations

import numpy as np

BASE_PAIRS = frozenset((
    (0, 817), (3, 805), (3, 858), (4, 827), (8, 822), (8, 826), (8, 858),
    (12, 827), (12, 855), (13, 817),
))
PAIRS = BASE_PAIRS | {
    (3, 817), (8, 851), (15, 817), (15, 827), (19, 805), (19, 811), (9, 815),
    (12, 821), (12, 861), (10, 825), (15, 825), (16, 821), (9, 850),
}
COLLISION_ONLY = frozenset(((1, 802), (1, 820), (3, 815), (3, 853), (8, 820), (16, 802), (18, 821)))
REISEN_PHANTOM = frozenset(((10, 847),))
SHANGHAI_STARTUP = frozenset(((3, 849),))
STARTUP_CARRIERS_V14 = frozenset(((3, 849), (3, 821), (4, 815), (7, 815), (10, 815), (18, 803)))
WAVE2_CARRIERS_V14 = frozenset((
    (2, 850), (2, 860),
    (4, 857),
    (5, 800), (5, 801),
    (6, 816),
    (7, 820),
    (8, 801),
    (14, 811), (14, 815), (14, 817),
    (16, 806), (16, 808),
    (17, 802),
    (18, 863),
    (19, 816),
))
SYS_CARRIERS_V14 = frozenset((1016, 1020))  # Char-agnostic system card traps: Frozen Frog (16) & Catfish (20)
assert len(PAIRS) == 23 and not PAIRS.intersection(COLLISION_ONLY)
VERIFIED = PAIRS - {(8, 826)}
CARRIER9_PAIRS = BASE_PAIRS - {(8, 826)}
assert len(CARRIER9_PAIRS) == 9 and len(VERIFIED) == 22
V14_PAIRS = VERIFIED | COLLISION_ONLY | REISEN_PHANTOM | STARTUP_CARRIERS_V14 | WAVE2_CARRIERS_V14
assert len(V14_PAIRS) == 52

# Append-only: indices are persistent uint8 checkpoint tags, never reorder.
MODES = ("off", "carrier_v1", "wide_v1", "carrier_v2", "wide_v2", "carrier_v3", "carrier9_v1", "v14_all")
_ACTIVE_MODES = ("off", "carrier9_v1", "v14_all")


def mode(value):
    if type(value) is not str or value not in _ACTIVE_MODES:
        raise ValueError(f"invalid persistent_pe mode {value!r}; expected one of {_ACTIVE_MODES}")
    return value


def checkpoint(ck):
    cfg = (ck.get("config") or {}).get("v13") or (ck.get("config") or {}).get("v14") or ck.get("cfg") or {}
    setting = mode(cfg.get("persistent_pe", "off"))
    if (ck.get("config") or {}).get("feature_version") == 14:
        return setting
    sd = ck.get("model") or ck.get("model_state_dict") or {}
    tag = sd.get("_persistent_pe")
    if setting == "off":
        if tag is not None:
            raise ValueError("PE marker without matching mode")
    elif (cfg.get("precise_proxies") is not True or cfg.get("object_raw7") is not True or "_object_raw7" not in sd
          or tag is None or tuple(tag.shape) != (1,) or str(tag.dtype) != "torch.uint8"
          or int(tag[0]) != MODES.index(setting)):
        raise ValueError("need a tagged Raw7 model with matching PE mode")
    return setting


def mark(ck, setting):
    """Return a new dictionary, never change an old opponent or the BC anchor in place."""
    import torch
    if (checkpoint(ck) != "off" or mode(setting) == "off" or ck["config"].get("feature_version") != 13
            or "training" not in ck):
        raise ValueError("select an unmarked v13 PPO policy")
    cfg = ck["config"]
    k = "model" if "model" in ck else "model_state_dict"
    out = {
        **ck,
        k: {**ck[k], "_persistent_pe": torch.tensor([MODES.index(setting)], dtype=torch.uint8)},
        "config": {**cfg, "v13": {**cfg["v13"], "persistent_pe": setting}},
    }
    checkpoint(out)
    return out


def _carrier_match_mask(raw, char, act, image, setting, frame, ff, af, hurt):
    """Shared verified carrier signature predicate (numpy & torch compatible; no owner or `old` check)."""
    im = image & 0xFFFF
    ct, limit = raw[:, 8], raw[:, 9]
    if any(v is None for v in (frame, ff, af, hurt)):
        raise ValueError(f"{setting} needs frame, flags, attack flags and hurt count")

    # 9 verified base carriers (carrier9_v1)
    hit = (
        ((char == 0) & (act == 817) & (im == 196))
        | ((char == 3) & (act == 805) & (((im >= 304) & (im <= 309)) | ((im >= 311) & (im <= 313))))
        | ((char == 3) & (act == 858) & (im >= 314) & (im <= 316) & (limit == 0))
        | ((char == 4) & (act == 827) & (im == 402) & (limit == 1))
        | ((char == 8) & ((act == 822) | (act == 858)) & (im == 303))
        | ((char == 12) & ((act == 827) | (act == 855)) & (im == 223))
        | ((char == 13) & (act == 817) & ((im == 272) | (im == 436)))
    )
    hit = hit & (((char == 4) & (limit == 1)) | ((char != 4) & (limit == 0)))
    basic = (ff == 0) & (af == 0) & (hurt == 0)
    doll = (
        ((ff == 0) & (af == 0x42000E) & (
            (((im == 308) | (im == 309)) & ((hurt == 0) | (hurt == 1)))
            | (((im == 311) | (im == 313)) & (hurt == 1))
        ))
        | ((hurt == 1) & (
            ((ff == 0x40) & (af == 0x42000E) & (((im >= 304) & (im <= 307)) | (im == 312) | (im == 313)))
            | ((ff == 0x41) & (af == 0x42000E) & (im == 311))
            | ((ff == 0x40) & (af == 0) & ((im == 312) | (im == 313)))
        ))
    )
    signature = (
        ((char == 0) & (ff == 0x1080000) & (af == 0x42080F) & (hurt == 0))
        | ((char == 3) & (act == 805) & doll)
        | ((((char == 3) & (act == 858)) | (char == 8) | (char == 13)) & basic)
        | ((char == 4) & (ff == 0) & ((af == 0) | (af == 0x41000E)) & (hurt == 0))
        | ((char == 12) & (ff == 1) & (af == 0) & (hurt == 0))
    )
    hit = hit & signature
    if setting == "carrier9_v1":
        return (ct == 0) & hit

    # V14 `v14_all`: + 13 verified PAIRS + 7 COLLISION_ONLY + fixed Reisen 10|847 phantom clone
    zero = limit == 0
    first = limit == 1
    plain = af == 0
    blast_doll = (char == 3) & (act == 817) & first & plain & (
        (((im == 337) | (im == 338)) & (ff == 0)) | ((im >= 339) & (im <= 342) & (ff == 0x40))
    )
    mark_ = (char == 8) & (act == 851) & zero & plain & (ff == 0) & ((im == 412) | (im == 413))
    ground = (char == 15) & (act == 817) & plain & (
        ((im == 197) & (ff == 0) & first) | ((im == 414) & (ff == 1) & zero)
    )
    device = (char == 15) & (act == 827) & zero & (
        (plain & (((im >= 467) & (im <= 469) & (hurt == 2) & (ff == 0x40))
                  | ((im >= 470) & (im <= 472) & (hurt == 3) & (ff == 0x40))
                  | (((im == 414) | (im == 472)) & (hurt == 3) & (ff == 0))))
        | ((im == 473) & (ff == 0) & (hurt == 3) & (af == 0x20C0E))
    )
    frog = (char == 19) & (
        ((act == 805) & (im == 642) & zero & (ff == 0) & (af == 0x41000F))
        | ((act == 811) & (im >= 154) & (im <= 157) & zero & (ff == 1) & plain)
        | ((im >= 216) & (im <= 218) & first & (ff == 0x1000000) & (
            ((act == 805) & (af == 0x43040E)) | ((act == 811) & (af == 0x430C0E))
        ))
    )
    fire = (char == 9) & (act == 815) & ((im == 265) | (im == 218) | (im == 187)) & first & (ff == 0) & plain
    mist = (char == 12) & zero & plain & (im == 311) & (ff == 1) & (frame >= 1) & (
        ((act == 821) & (frame <= 25)) | ((act == 861) & (frame <= 15))
    )
    moon = (char == 10) & (act == 825) & zero & plain & (
        ((ff == 4) & (((im >= 368) & (im <= 370)) | ((frame < 36) & (
            (im == 371) | (im == 372) | (im == 412) | ((im >= 422) & (im <= 424))
        ))))
        | ((ff == 1) & (((im >= 530) & (im <= 532)) | ((im >= 394) & (im <= 397) & (frame < 27))))
    )
    wind = (char == 15) & (act == 825) & zero & plain & (im == 205) & (ff == 0x40)
    ice = (char == 16) & (act == 821) & zero & (im == 177) & (ff == 0) & (af == 0x400000)
    slow = (char == 9) & (act == 850) & first & plain & (im == 387) & (ff == 0) & (frame >= 1) & (frame <= 68)
    # 7 collision-activated carriers in flight before ground/wall contact (ct == 0, unboxed)
    coll = (
        ((char == 1) & ((act == 802) | (act == 820)))
        | ((char == 3) & ((act == 815) | (act == 853)))
        | ((char == 8) & (act == 820))
        | ((char == 16) & (act == 802))
        | ((char == 18) & (act == 821))
    )
    # Alice 3|849 (Shanghai melee doll): 408/418 stay in persistent_pe;
    # 301/302/304/307 melee doll windups are handled by proxy_windups / ExtObjV3 o_sequence and excluded via `~managed`
    # in extra_mask so companion dolls NEVER enter PE while Alice 408 (`managed=False`) still works.
    shanghai = (char == 3) & (act == 849) & (hurt == 0) & (
        ((ff == 0) & (af == 0x42000E) & (limit <= 1)
         & ((im == 294) | (im == 314) | (im == 315) | (im == 316)) & (frame <= 8))
        | (((ff == 0) | (ff == 0x42)) & (af == 0x404) & zero
           & ((im == 322) | (im == 323) | (im == 324) | (im == 325)) & (frame <= 20))
    )
    # Alice 3|821 (545/547 Hourai/doll melee startup): im in {197, 315, 316}, limit == 1, ff == 0, af == 0x42000E, fr <= 8.
    # Strictly excludes decorative sparks (im=196).
    alice_821 = (char == 3) & (act == 821) & first & (ff == 0) & (af == 0x42000E) & (hurt == 0) & (
        (im == 197) | (im == 315) | (im == 316)
    ) & (frame <= 8)
    # Alice 3|858 (Hourai doll) widened v14_all phases (keeps base carrier9_v1 314..316 untouched)
    alice_858_ext = (char == 3) & (act == 858) & zero & (ff == 0) & (hurt == 0) & (
        ((af == 0x42000E) & ((im == 196) | (im == 360)))
        | (plain & (im == 156))
    )
    # Patchouli 4|815 pre-eruption startup carrier: im == 387, limit == 0, ff == 0, af == 0, hurt == 0
    # (100% pure pre-attack; strictly excludes post-eruption rock debris with af == 0x830c0e).
    patchy_815 = (char == 4) & (act == 815) & (im == 387) & zero & (ff == 0) & plain & (hurt == 0)
    # Patchouli 4|857 Satellite Sunflower (cid=207) orbiting launchers: im in 751..754, limit == 0, ff == 0, af == 0, hurt == 0
    patchy_857 = (char == 4) & (act == 857) & (im >= 751) & (im <= 754) & zero & (ff == 0) & plain & (hurt == 0)
    # Yuyuko 7|815 (520/521/522/523 spirit beam): 20f startup beam (im=182) + warning line telegraph (im=184), fr <= 20.
    yuyuko_815 = (char == 7) & (act == 815) & (limit == 5) & (hurt == 0) & (frame <= 20) & (
        ((im == 182) & (ff == 0x1C00000) & (af == 0x1410C0E))
        | ((im == 184) & (ff == 0) & plain)
    )
    # Yuyuko 7|820 (540-543 orbiting spirits): im == 180, limit == 3, ff == 0, af == 0, hurt == 0
    yuyuko_820 = (char == 7) & (act == 820) & (im == 180) & (limit == 3) & (ff == 0) & plain & (hurt == 0)
    # Reisen 10|815 (520/521 mind-eye laser): 5f beam startup (im=213..217) + targeting telegraph (im=261, 263).
    reisen_815 = (char == 10) & (act == 815) & (limit == 10) & (ff == 1) & plain & (hurt == 0) & (
        (((im >= 213) & (im <= 217)) & (frame <= 5)) | (im == 261) | (im == 263)
    )
    # Utsuho 18|803 growing sunball orb startup carrier: im == 187 (max 2/frame); strictly excludes im == 188 sparkles!
    utsuho_803 = (char == 18) & (act == 803) & (im == 187) & zero & (ff == 0x1000000) & (af == 0x43000F) & (hurt == 0)
    # Utsuho 18|863 Nuclear Heat Visor (cid=213) dormant barrier ring: im in 368..376, limit == 0, ff == 0, af == 0x43140E, hurt == 0
    utsuho_863 = (char == 18) & (act == 863) & (im >= 368) & (im <= 376) & zero & (ff == 0) & (af == 0x43140E) & (hurt == 0)
    # Wave-2 verified enemy threats & own setups (100% verified on ext_corpus_v2):
    # System Card 16 Frozen Frog (*|1016, char-agnostic): unblockable trap im=31 & dormant/armed im=32..33
    sys_frog = (act == 1016) & (ff == 0) & (hurt == 0) & (
        ((im == 31) & first & (af == 0xD20010))
        | (((im == 32) | (im == 33)) & zero & (af == 0xD20004))
    )
    # System Card 20 Catfish (*|1020, char-agnostic): im=32 ground quake (excludes im=57/82 af=0 dust VFX)
    sys_catfish = (act == 1020) & (im == 32) & zero & (ff == 0) & (hurt == 0) & ((af == 0xC0040C) | (af == 0xD0040C))
    # Yukari 8|801 (90°-turn C-shot): im == 167, limit == 1, ff == 0, af == 0, hurt == 0
    yukari_801 = (char == 8) & (act == 801) & (im == 167) & first & (ff == 0) & plain & (hurt == 0)
    # Tenshi 14|817 (530 keystone), 14|815 (520-523 keystones), 14|811 (60f pillar marker)
    tenshi_ks = (char == 14) & zero & (ff == 0) & (hurt == 0) & (
        ((act == 817) & (((im == 217) & (af == 0xC20C04)) | (((im == 213) | (im == 214)) & plain)))
        | ((act == 815) & (im == 216) & plain)
        | ((act == 811) & ((im == 216) | (im == 213) | (im == 214)) & plain)
    )
    # Sakuya 2|850 (Spell 600 stopped knives) & 2|860 (Spell 610 clock/knives)
    sakuya_kn = (char == 2) & (hurt == 0) & (
        ((act == 850) & (im == 196) & first & (ff == 0) & plain)
        | ((act == 860) & zero & (
            (((im == 202) | (im == 203)) & (ff == 0) & plain)
            | ((im == 196) & (ff == 0x1C00000) & (af == 0x41100E))
        ))
    )
    # Remilia 6|816 (525-528 bat/ride): im=239..242 lim=1 af=0x41040E | im=241 lim=0 af=0x430C0E
    remilia_816 = (char == 6) & (act == 816) & (ff == 0x800000) & (hurt == 0) & (
        (((im >= 239) & (im <= 242)) & first & (af == 0x41040E))
        | ((im == 241) & zero & (af == 0x430C0E))
    )
    # Youmu 5|800 & 5|801 (B/C-shot spawners): im == 382 lim=0 | (act==801 & im==204 & lim=1)
    youmu_80x = (char == 5) & ((act == 800) | (act == 801)) & (ff == 0) & plain & (hurt == 0) & (
        ((im == 382) & zero) | ((act == 801) & (im == 204) & first)
    )
    # Meiling 17|802 (2B chi shot): im == 320, limit == 1, ff == 0x1C00000, af == 0x43000F, hurt == 0
    meiling_802 = (char == 17) & (act == 802) & (im == 320) & first & (ff == 0x1C00000) & (af == 0x43000F) & (hurt == 0)
    # Cirno 16|808 (2C thrown ice) & 16|806 (delayed ice mines)
    cirno_ice = (char == 16) & (hurt == 0) & (
        ((act == 808) & (im == 168) & first & ((ff == 0x1000000) | (ff == 0x1000040)) & (af == 0x41040F))
        | ((act == 806) & zero & (
            ((im == 161) & (ff == 1) & plain)
            | ((im == 165) & (ff == 0x1C00000) & (af == 0x41000F))
        ))
    )
    # Reisen 10|847 illusion clone & Suwako 19|816 code-box attack (both persist across ct != 0!)
    reisen_clone = (char == 10) & (act == 847)
    suwako_codebox = (char == 19) & (act == 816) & (ff == 1) & (af == 0x400C0E) & (hurt == 0)

    hit = (
        hit | blast_doll | mark_ | ground | device | frog | fire | mist | moon | wind | ice | slow | coll
        | shanghai | alice_821 | alice_858_ext | patchy_815 | patchy_857 | yuyuko_815 | yuyuko_820
        | reisen_815 | utsuho_803 | utsuho_863 | sys_frog | sys_catfish | yukari_801 | tenshi_ks
        | sakuya_kn | remilia_816 | youmu_80x | meiling_802 | cirno_ice
    )
    return ((ct == 0) & hit) | reisen_clone | suwako_codebox


def extra_mask(own, raw, char, act, image, old, setting, frame=None, ff=None, af=None, hurt=None, managed=None):
    """Same boolean algebra on numpy and torch arrays (dtype widened before call on device pipeline).
    No ID-only alias across owners; no future lookahead; managed proxy windups are never re-admitted."""
    mode(setting)
    if setting == "off":
        return old & ~old
    eligible = (~own & ~old & (raw[:, 6] != 0) & (raw[:, 7] == 0))
    if managed is not None:
        eligible = eligible & ~managed
    return eligible & _carrier_match_mask(raw, char, act, image, setting, frame, ff, af, hurt)


def own_setup_mask(own, raw, char, act, image, setting, frame=None, ff=None, af=None, hurt=None):
    """Verified own latent setup/carrier mask for PB Tier-0 prioritization (numpy & torch compatible).

    Reuses the exact verified `carrier9_v1` / `v14_all` carrier signatures on `own == True` active
    unboxed (`n_attack == 0`) objects so own setups (Alice dolls, Komachi spirits, Suwako frogs/rings,
    Reimu yin-yangs, Patchouli/Yukari/Iku/Sanae traps, etc.) never drop behind decorative particles in PB.
    """
    mode(setting)
    if setting == "off":
        return own & ~own
    eligible = own & (raw[:, 6] != 0) & (raw[:, 7] == 0)
    return eligible & _carrier_match_mask(raw, char, act, image, setting, frame, ff, af, hurt)


def _carrier_match_one(
    ct: int, limit: int, char: int, act: int, image: int, setting: str,
    frame: int = 0, ff: int = 0, af: int = 0, hurt: int = 0,
) -> bool:
    """Plain-Python scalar twin of `_carrier_match_mask`."""
    if setting == "v14_all":
        if char == 10 and act == 847:
            return True
        if char == 19 and act == 816 and ff == 1 and af == 0x400C0E and hurt == 0:
            return True
    if ct != 0:
        return False
    im = image & 0xFFFF
    # Base 9 verified carriers
    if char == 0 and act == 817 and im == 196 and limit == 0 and ff == 0x1080000 and af == 0x42080F and hurt == 0:
        return True
    if char == 3 and act == 805 and limit == 0 and (304 <= im <= 309 or 311 <= im <= 313):
        if (ff == 0 and af == 0x42000E and (((im == 308 or im == 309) and hurt in (0, 1))
                                             or ((im == 311 or im == 313) and hurt == 1))):
            return True
        if hurt == 1 and (
            (ff == 0x40 and af == 0x42000E and (304 <= im <= 307 or im in (312, 313)))
            or (ff == 0x41 and af == 0x42000E and im == 311)
            or (ff == 0x40 and af == 0 and im in (312, 313))
        ):
            return True
    if char == 3 and act == 858 and 314 <= im <= 316 and limit == 0 and ff == 0 and af == 0 and hurt == 0:
        return True
    if char == 4 and act == 827 and im == 402 and limit == 1 and ff == 0 and af in (0, 0x41000E) and hurt == 0:
        return True
    if char == 8 and act in (822, 858) and im == 303 and limit == 0 and ff == 0 and af == 0 and hurt == 0:
        return True
    if char == 12 and act in (827, 855) and im == 223 and limit == 0 and ff == 1 and af == 0 and hurt == 0:
        return True
    if char == 13 and act == 817 and im in (272, 436) and limit == 0 and ff == 0 and af == 0 and hurt == 0:
        return True
    if setting == "carrier9_v1":
        return False

    # V14 13 verified PAIRS + 7 COLLISION_ONLY + 6 startup carriers + 16 Wave-2 pairs + 2 sys traps (*|1016, *|1020)
    if act == 1016 and ff == 0 and hurt == 0:
        if (im == 31 and limit == 1 and af == 0xD20010) or (im in (32, 33) and limit == 0 and af == 0xD20004):
            return True
    if act == 1020 and im == 32 and limit == 0 and ff == 0 and hurt == 0 and af in (0xC0040C, 0xD0040C):
        return True
    if (char, act) in COLLISION_ONLY:
        return True
    if char == 3 and act == 849 and hurt == 0:
        if (ff == 0 and af == 0x42000E and limit <= 1 and im in (294, 314, 315, 316) and frame <= 8):
            return True
        if (ff in (0, 0x42) and af == 0x404 and limit == 0 and im in (322, 323, 324, 325) and frame <= 20):
            return True
    if char == 3 and act == 821 and limit == 1 and ff == 0 and af == 0x42000E and hurt == 0 and im in (197, 315, 316) and frame <= 8:
        return True
    if char == 3 and act == 858 and limit == 0 and ff == 0 and hurt == 0:
        if (af == 0x42000E and im in (196, 360)) or (af == 0 and im == 156):
            return True
    if char == 4 and act == 815 and im == 387 and limit == 0 and ff == 0 and af == 0 and hurt == 0:
        return True
    if char == 4 and act == 857 and 751 <= im <= 754 and limit == 0 and ff == 0 and af == 0 and hurt == 0:
        return True
    if char == 7 and act == 815 and limit == 5 and hurt == 0 and frame <= 20:
        if (im == 182 and ff == 0x1C00000 and af == 0x1410C0E) or (im == 184 and ff == 0 and af == 0):
            return True
    if char == 7 and act == 820 and im == 180 and limit == 3 and ff == 0 and af == 0 and hurt == 0:
        return True
    if char == 10 and act == 815 and limit == 10 and ff == 1 and af == 0 and hurt == 0:
        if ((213 <= im <= 217) and frame <= 5) or im in (261, 263):
            return True
    if char == 18 and act == 803 and im == 187 and limit == 0 and ff == 0x1000000 and af == 0x43000F and hurt == 0:
        return True
    if char == 18 and act == 863 and 368 <= im <= 376 and limit == 0 and ff == 0 and af == 0x43140E and hurt == 0:
        return True
    if char == 2 and hurt == 0:
        if act == 850 and im == 196 and limit == 1 and ff == 0 and af == 0:
            return True
        if act == 860 and limit == 0:
            if (im in (202, 203) and ff == 0 and af == 0) or (im == 196 and ff == 0x1C00000 and af == 0x41100E):
                return True
    if char == 5 and act in (800, 801) and ff == 0 and af == 0 and hurt == 0:
        if (im == 382 and limit == 0) or (act == 801 and im == 204 and limit == 1):
            return True
    if char == 6 and act == 816 and ff == 0x800000 and hurt == 0:
        if (239 <= im <= 242 and limit == 1 and af == 0x41040E) or (im == 241 and limit == 0 and af == 0x430C0E):
            return True
    if char == 8 and act == 801 and im == 167 and limit == 1 and ff == 0 and af == 0 and hurt == 0:
        return True
    if char == 14 and limit == 0 and ff == 0 and hurt == 0:
        if act == 817 and ((im == 217 and af == 0xC20C04) or (im in (213, 214) and af == 0)):
            return True
        if act == 815 and im == 216 and af == 0:
            return True
        if act == 811 and im in (216, 213, 214) and af == 0:
            return True
    if char == 16 and hurt == 0:
        if act == 808 and im == 168 and limit == 1 and ff in (0x1000000, 0x1000040) and af == 0x41040F:
            return True
        if act == 806 and limit == 0:
            if (im == 161 and ff == 1 and af == 0) or (im == 165 and ff == 0x1C00000 and af == 0x41000F):
                return True
    if char == 17 and act == 802 and im == 320 and limit == 1 and ff == 0x1C00000 and af == 0x43000F and hurt == 0:
        return True
    if char == 3 and act == 817 and limit == 1 and af == 0:
        if (im in (337, 338) and ff == 0) or (339 <= im <= 342 and ff == 0x40):
            return True
    if char == 8 and act == 851 and limit == 0 and af == 0 and ff == 0 and im in (412, 413):
        return True
    if char == 15 and act == 817 and af == 0:
        if (im == 197 and ff == 0 and limit == 1) or (im == 414 and ff == 1 and limit == 0):
            return True
    if char == 15 and act == 827 and limit == 0:
        if af == 0 and (
            (467 <= im <= 469 and hurt == 2 and ff == 0x40)
            or (470 <= im <= 472 and hurt == 3 and ff == 0x40)
            or (im in (414, 472) and hurt == 3 and ff == 0)
        ):
            return True
        if im == 473 and ff == 0 and hurt == 3 and af == 0x20C0E:
            return True
    if char == 19:
        if act == 805 and im == 642 and limit == 0 and ff == 0 and af == 0x41000F:
            return True
        if act == 811 and 154 <= im <= 157 and limit == 0 and ff == 1 and af == 0:
            return True
        if 216 <= im <= 218 and limit == 1 and ff == 0x1000000:
            if (act == 805 and af == 0x43040E) or (act == 811 and af == 0x430C0E):
                return True
    if char == 9 and act == 815 and im in (265, 218, 187) and limit == 1 and ff == 0 and af == 0:
        return True
    if char == 12 and limit == 0 and af == 0 and im == 311 and ff == 1 and frame >= 1:
        if (act == 821 and frame <= 25) or (act == 861 and frame <= 15):
            return True
    if char == 10 and act == 825 and limit == 0 and af == 0:
        if ff == 4 and (368 <= im <= 370 or (frame < 36 and (im in (371, 372, 412) or 422 <= im <= 424))):
            return True
        if ff == 1 and (530 <= im <= 532 or (394 <= im <= 397 and frame < 27)):
            return True
    if char == 15 and act == 825 and limit == 0 and af == 0 and im == 205 and ff == 0x40:
        return True
    if char == 16 and act == 821 and limit == 0 and im == 177 and ff == 0 and af == 0x400000:
        return True
    if char == 9 and act == 850 and limit == 1 and af == 0 and im == 387 and ff == 0 and 1 <= frame <= 68:
        return True
    return False


def extra_one(
    own: bool, active: int, n_attack: int, ct: int, limit: int,
    char: int, act: int, image: int, old: bool, setting: str,
    frame: int = 0, ff: int = 0, af: int = 0, hurt: int = 0, managed: bool = False,
) -> bool:
    """Plain-Python scalar twin of `extra_mask` for fast live_v14 object filtering (exact parity)."""
    if setting == "off" or own or old or managed or active == 0 or n_attack != 0:
        return False
    if setting not in _ACTIVE_MODES:
        raise ValueError(f"invalid persistent_pe mode {setting!r}")
    return _carrier_match_one(ct, limit, char, act, image, setting, frame, ff, af, hurt)


def own_setup_one(
    own: bool, active: int, n_attack: int, ct: int, limit: int,
    char: int, act: int, image: int, setting: str,
    frame: int = 0, ff: int = 0, af: int = 0, hurt: int = 0,
) -> bool:
    """Plain-Python scalar twin of `own_setup_mask` for fast live_v14 PB prioritization (exact parity)."""
    if setting not in _ACTIVE_MODES:
        raise ValueError(f"invalid persistent_pe mode {setting!r}")
    if setting == "off" or not own or active == 0 or n_attack != 0:
        return False
    return _carrier_match_one(ct, limit, char, act, image, setting, frame, ff, af, hurt)


def admit(samp, edge, old, extra, n, cap, xp=np, tier=None):
    """Return selected PE mask and stable order key. Legacy entries always win.
    When `tier` is provided, sorts by `(samp, extra, tier, edge)` so live (0) > armed_proxy (1) > forecast (2).
    Unselected extras remain eligible for the normal PB draw."""
    if xp is np:
        if tier is None and not extra.any():
            return old, edge
        idx = np.flatnonzero(old | extra)
        if not len(idx):
            return old, edge
        keys = (edge[idx], extra[idx], samp[idx]) if tier is None else (edge[idx], tier[idx], extra[idx], samp[idx])
        order = idx[np.lexsort(keys)]
        group = samp[order]
        pos = np.arange(len(order)) - np.searchsorted(group, group, side="left")
        selected = old.copy()
        rank = np.zeros_like(edge)
    else:
        if not len(samp):
            return old, edge
        idx = xp.nonzero(old | extra, as_tuple=True)[0]
        order = idx[xp.argsort(edge[idx], stable=True)]
        if tier is not None:
            order = order[xp.argsort(tier[order].long(), stable=True)]
        order = order[xp.argsort(extra[order].long(), stable=True)]
        order = order[xp.argsort(samp[order], stable=True)]
        group = samp[order]
        pos = xp.arange(len(order), device=edge.device) - xp.searchsorted(group, group, right=False)
        selected = old.clone()
        rank = xp.zeros_like(edge)
    selected[order] = old[order] | (~old[order] & (pos < cap))
    rank[order] = pos if xp is np else pos.to(edge.dtype)
    return selected, rank
