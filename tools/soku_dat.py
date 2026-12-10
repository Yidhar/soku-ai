"""Read-only access to the game's .dat archives (th105/th123 format). Used only to build the static
frame-data table for the script AI; nothing is written next to the game."""
import struct


class MT:
    """MT19937, as the archive's file table is XORed with its output bytes."""

    def __init__(self, seed):
        self.mt = [0] * 624
        self.mt[0] = seed & 0xFFFFFFFF
        for i in range(1, 624):
            self.mt[i] = (1812433253 * (self.mt[i - 1] ^ (self.mt[i - 1] >> 30)) + i) & 0xFFFFFFFF
        self.i = 624

    def next(self):
        if self.i >= 624:
            mt = self.mt
            for k in range(624):
                y = (mt[k] & 0x80000000) | (mt[(k + 1) % 624] & 0x7FFFFFFF)
                mt[k] = mt[(k + 397) % 624] ^ (y >> 1) ^ (0x9908B0DF if y & 1 else 0)
            self.i = 0
        y = self.mt[self.i]
        self.i += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        return y


def read_index(path):
    """-> {name: (offset, size)} with names lower-cased, '/' separated."""
    with open(path, "rb") as f:
        count, size = struct.unpack("<HI", f.read(6))
        table = bytearray(f.read(size))
    mt = MT(size + 6)
    for i in range(size):
        table[i] ^= mt.next() & 0xFF
    k, t = 0xC5, 0x83
    for i in range(size):
        table[i] ^= k
        k = (k + t) & 0xFF
        t = (t + 0x53) & 0xFF
    out, pos = {}, 0
    for _ in range(count):
        offset, length, n = struct.unpack_from("<IIB", table, pos)
        pos += 9
        name = bytes(table[pos:pos + n]).decode("cp932", "replace").replace("\\", "/").lower()
        pos += n
        out[name] = (offset, length)
    return out


def read_file(path, entry):
    offset, size = entry
    with open(path, "rb") as f:
        f.seek(offset)
        data = bytearray(f.read(size))
    key = ((offset >> 1) | 0x23) & 0xFF
    return bytes(b ^ key for b in data)
