"""Attack-flag bits ([frame data]+0x50, ExtObject / ExtFighter.attack_flags) for v13, verified 2026-12-11.

Names follow SokuLib's AttackFlags (vendor/SokuLib/src/FrameData.hpp); checked on 25 matches of
data/ext_corpus_v1 (2.35M matched object frames, 31.6k fighter frames with an attack box):
  bit 22 grazable      identical to the frame object's graze flag (which the bridge reads from
                       attackFlags.grazable) on all 2.35M object frames (700k set, 1.65M clear, no disagreement);
                       set on 0.3% of fighter attack frames (fighter attacks are melee, not grazable)
  bit 1  "midHit"      blockable standing: all air normals (j5A/j6A/j2A/j8A 100%), 5A 100%, 66A 100%; 2A 29%
  bit 2  "lowHit"      blockable crouching: 2A 100%, 3A 66%, 5A 72%, every air normal 0%. Together: bit 1 only =
                       must block standing (air normals = overheads), bit 2 only = must block crouching (lows),
                       both = either guard (mids)
  bit 3  airBlockable  air normals 100%, f5A / 2A / 3A 0%
  bit 14 (unk4000)     on grounded attacks equals bit 1 (5A, f5A, 66A, 4A, 2A, 3A identical shares); 0 on air normals
  bit 15 "knockBack"   on grounded attacks equals "bit 2 and not bit 1" (2A 71% = 1 - 29%, 3A 66%, 6A 56%): the
                       low-only marker of ground attacks, not a knock-back flag
  bit 19 guardCrush    6A 14% (its charged / crush versions), 3A 1%, everything else 0: guard crush, set by the
                       charge; the "charge bit 19" of the v13 spec is this flag
  bit 4 unblockable / bit 7 grab / bit 10 crashHit / bit 20 hitsAll / bit 21 stagger: SokuLib names, kept as is
  (bit 10 is set on 83% of fighter attack frames: not rare, meaning unverified)
So the spec's "grazable 22" is confirmed; its "guard bits 1/14/15" are bits 1 and 2 for the guard direction with
14 / 15 as grounded duplicates of them; its "charge 19" is guard crush.
`attack_flag_features` (numpy) and `attack_flag_features_one` agree exactly."""
import numpy as np

FLAG_BITS = (
    ("grazable", 22),
    ("block_high", 1),
    ("block_low", 2),
    ("air_blockable", 3),
    ("unblockable", 4),
    ("grab", 7),
    ("crash", 10),
    ("guard_crush", 19),
    ("hits_all", 20),
    ("stagger", 21),
)
FLAG_COLS = tuple(n for n, _ in FLAG_BITS) + ("overhead", "low_only")


def attack_flag_features(flags):
    """float64 [E, len(FLAG_COLS)]: the named bits, then overhead (block standing only) and low_only (crouching
    only) derived from bits 1 / 2."""
    f = np.asarray(flags, dtype=np.int64).reshape(-1) & 0xFFFFFFFF
    out = np.zeros((len(f), len(FLAG_COLS)))
    for k, (_, b) in enumerate(FLAG_BITS):
        out[:, k] = (f >> b) & 1
    hi, lo = (f >> 1) & 1, (f >> 2) & 1
    out[:, -2] = (hi == 1) & (lo == 0)
    out[:, -1] = (lo == 1) & (hi == 0)
    return out


def attack_flag_features_one(flags):
    f = int(flags) & 0xFFFFFFFF
    hi, lo = f >> 1 & 1, f >> 2 & 1
    return tuple(float(f >> b & 1) for _, b in FLAG_BITS) + (float(hi and not lo), float(lo and not hi))
