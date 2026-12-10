"""Parser for the game's character pattern files (version 5 .pat): per (action, sequence, pose) frame data."""
import struct


class Reader:
    def __init__(self, data):
        self.d, self.p = data, 0

    def take(self, fmt):
        v = struct.unpack_from("<" + fmt, self.d, self.p)
        self.p += struct.calcsize("<" + fmt)
        return v if len(v) > 1 else v[0]


def parse(data):
    """-> {action id: [sequence, ...]}; sequence = dict(loop, move_lock, action_lock, frames=[frame dict])."""
    r = Reader(data)
    if r.take("B") != 5:
        raise ValueError("pattern version")
    images = r.take("H")
    r.p += 0x80 * images                                 # image file names
    actions, clones = {}, []
    r.take("I")                                          # sequence count (clones count once per cloned sequence)
    current = None
    while r.p < len(data):
        ident = r.take("i")
        if ident == -1:                                  # clone: the new id plays the same sequences as source
            target, source = r.take("ii")
            clones.append((target, source))                # the source may be defined later in the file
            current = None
            continue
        move_lock, action_lock, loop, n = r.take("HHBI")
        frames = []
        for _ in range(n):
            f = {}
            (f["image"], _unk, _tx, _ty, _tw, _th, _ox, _oy, f["duration"], group) = r.take("HHhhhhhhHB")
            if group == 2:
                r.take("HIHHhhh")
            (f["damage"], f["proration"], f["chip"], f["spirit_damage"], f["untech"], f["power"], f["limit"],
             f["hit_pstun"], f["hit_estun"], f["block_pstun"], f["block_estun"], _cg1, _cg2, _air, _ground,
             _sx, _sy, _sfx, _fx, f["attack_level"], _combo, f["fflags"], f["aflags"]) = r.take("7H4H4HhhHHHBII")
            f["collision"] = [r.take("iiii") for _ in range(r.take("B"))]
            f["hurt"] = [r.take("iiii") for _ in range(r.take("B"))]
            attack = []
            for _ in range(r.take("B")):
                box = r.take("iiii")
                if r.take("B"):
                    r.take("iiii")
                attack.append(box)
            f["attack"] = attack
            r.take("iiiiiiHhh")
            frames.append(f)
        seq = dict(loop=loop, move_lock=move_lock, action_lock=action_lock, frames=frames)
        if ident == -2:                                  # next sequence of the action being defined
            current.append(seq)
        else:                                            # a repeated id replaces the earlier definition
            current = actions[ident] = [seq]
    for target, source in clones:
        if source in actions:
            actions[target] = actions[source]
    return actions
