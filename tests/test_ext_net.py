"""The netplay block of the extension packet (ExtHead.flags & EXT_NET, cpp/soku_bridge/wire.hpp ExtNet): MSVC layout,
round trip, packets without it (older bridges, local games) and malformed ones. No game."""
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tests"))
from soku_ai import protocol as w  # noqa: E402
from test_ext import sample_ext, v2_sample  # noqa: E402

FIXTURE = ROOT / "build" / "native" / "wire_fixture.exe"
if not FIXTURE.is_file():
    FIXTURE = Path(r"D:/thsoku/soku-ai/build/native/wire_fixture.exe")


def test_net_block_round_trip_and_old_packets():
    base = w.decode_ext(11, w.encode_ext(v2_sample(sample_ext(11)))[16:])   # as decoded (padded fighter tails)
    assert base.net is None and not base.flags & w.EXT_NET
    raw_old = w.encode_ext(base)
    assert w.decode_ext(11, raw_old[16:]) == base                       # no block: net None (old bridges)
    net = w.ExtNet(local_delay=2, spec_frames=6, rollback_depth=5, rollbacks=1, stall_ticks=3, giuroll=3, is_host=0)
    e = replace(base, flags=base.flags | w.EXT_NET, net=net)
    raw = w.encode_ext(e)
    assert len(raw) == len(raw_old) + 8 and raw[-8:] == bytes([2, 6, 5, 1, 3, 0, 3, 0])
    assert w.decode_ext(11, raw[16:]) == e
    # v1 object records (no EXT_OBJ_V2) with the block
    v1 = replace(w.decode_ext(12, w.encode_ext(sample_ext(12))[16:]), flags=w.EXT_NET, net=net)
    assert w.decode_ext(12, w.encode_ext(v1)[16:]) == v1
    # flag without the block, block without the flag
    with pytest.raises(ValueError):
        w.decode_ext(11, raw[16:-1])                                   # block cut short
    with pytest.raises(ValueError):
        w.decode_ext(11, raw_old[16:] + bytes(8))                      # trailing bytes, no flag
    with pytest.raises(ValueError):
        w.encode_ext(replace(base, net=net))
    assert w.EXT_MIN <= len(raw) - 16 <= w.EXT_MAX


@pytest.mark.skipif(not FIXTURE.is_file(), reason="native fixture not built")
def test_msvc_layout_with_net_block():
    got = subprocess.run([str(FIXTURE), "ext-net"], capture_output=True)
    if got.returncode == 2:
        pytest.skip("wire_fixture.exe predates the netplay block")
    plain = subprocess.run([str(FIXTURE), "ext"], capture_output=True).stdout
    raw = got.stdout
    assert w.HEADER.unpack_from(raw) == (w.MAGIC, 3, 6, len(raw) - 16, 0x12345678)
    e = w.decode_ext(0x12345678, raw[16:])
    assert e.flags == w.EXT_OBJ_V2 | w.EXT_NET
    assert e.net == w.ExtNet(local_delay=2, spec_frames=5, rollback_depth=4, rollbacks=3, stall_ticks=0x0102,
                             giuroll=3, is_host=1)
    p = w.decode_ext(0x12345678, plain[16:])
    assert p.net is None and replace(e, flags=p.flags, net=None) == p
    assert w.encode_ext(e) == raw


# ------------------------------------------------------------------------------------- confirmed snapshots
class _Stream:
    """A socket stand-in over bytes (protocol.exact reads with recv)."""
    def __init__(self, data):
        self.data, self.pos = bytes(data), 0

    def recv(self, n):
        out = self.data[self.pos:self.pos + n]
        self.pos += len(out)
        return out


def _snap(frame, seq, hp):
    st = w.Frame(seq, 0, (w.Fighter(hp=hp), w.Fighter(hp=1000)), objects=(w.Object(1, 2, 3, 4, 5, 6, 1, 1, 0, 0),))
    return w.ConfirmedFrame(frame, st, w.Ext(seq, time=frame, flags=w.EXT_OBJ_V2))


def _tick(seq, newest, confirmed_frames, c):
    f = w.Frame(seq, 0, (w.Fighter(), w.Fighter()), scene_id=13, match_state=2)
    net = w.ExtNet(local_delay=0, spec_frames=1, giuroll=3, is_host=1, confirmed_frame=c,
                   confirmed_count=len(confirmed_frames))
    e = w.Ext(seq, time=newest, flags=w.EXT_OBJ_V2 | w.EXT_NET | w.EXT_CONFIRMED, net=net)
    out = w.encode(f) + w.encode_ext(e)
    for fr in confirmed_frames:
        out += w.encode_confirmed(seq, _snap(fr, seq, fr))
    return out


def test_confirmed_block_round_trip_and_both_older_dll_formats():
    base = w.decode_ext(11, w.encode_ext(v2_sample(sample_ext(11)))[16:])
    net = w.ExtNet(local_delay=0, spec_frames=2, rollback_depth=3, rollbacks=1, stall_ticks=0, giuroll=3, is_host=1,
                   confirmed_frame=4321, confirmed_count=2)
    e = replace(base, flags=base.flags | w.EXT_NET | w.EXT_CONFIRMED, net=net)
    raw = w.encode_ext(e)
    assert raw[-13:] == bytes([0, 2, 3, 1, 0, 0, 3, 1]) + (4321).to_bytes(4, "little") + bytes([2])
    assert w.decode_ext(11, raw[16:]) == e
    # first netplay DLL (8-byte block) and older ones (no block) still decode
    first = replace(base, flags=base.flags | w.EXT_NET, net=replace(net, confirmed_frame=0, confirmed_count=0))
    assert w.decode_ext(11, w.encode_ext(first)[16:]) == first
    assert len(w.encode_ext(first)) == len(raw) - 5
    assert w.decode_ext(11, w.encode_ext(base)[16:]) == base
    no_net = bytearray(raw[16:-13])                                     # confirmed flag without the net block
    no_net[7] = base.flags | w.EXT_CONFIRMED
    with pytest.raises(ValueError):
        w.decode_ext(11, bytes(no_net))
    with pytest.raises(ValueError):
        w.encode_ext(replace(base, flags=base.flags | w.EXT_CONFIRMED))
    # a confirmed snapshot round trip
    c = _snap(1000, 9, 123)
    pk = w.encode_confirmed(9, c)
    k, seq, body = w.receive(_Stream(pk))
    assert (k, seq) == (w.CONFIRMED_KIND, 9) and w.decode_confirmed(9, body) == c and not c.truncated


def test_frame_ext_reads_the_confirmed_snapshots_and_keeps_a_history():
    hist = w.ConfirmedHistory(maxlen=5)
    stream = _Stream(_tick(1, 103, [100, 101], 101) + _tick(2, 104, [], 101) + _tick(3, 106, [102, 103, 104], 104)
                     + _tick(4, 3, [1], 1))
    f, e = w.frame_ext(stream, hist)
    assert f.seq == 1 and e.time == 103 and [c.frame for c in e.confirmed] == [100, 101]
    assert hist.confirmed == 101 and hist.get(100).state.players[0].hp == 100 and hist.get(102) is None
    f, e = w.frame_ext(stream, hist)
    assert e.confirmed == () and hist.confirmed == 101
    f, e = w.frame_ext(stream, hist)
    assert hist.confirmed == 104 and sorted(hist.frames) == [100, 101, 102, 103, 104]
    assert hist.at_most(106).frame == 104 and hist.at_most(99) is None
    f, e = w.frame_ext(stream, hist)                                   # a new match: frame numbers restart
    assert sorted(hist.frames) == [1] and hist.confirmed == 1
    assert stream.pos == len(stream.data)
    # a frame_ext without a history, an Ext without the block: nothing changes
    assert w.frame_ext(_Stream(_tick(5, 10, [9], 9)))[1].confirmed[0].frame == 9
    hist.push(w.Ext(1))
    assert hist.confirmed == 1


@pytest.mark.skipif(not FIXTURE.is_file(), reason="native fixture not built")
def test_msvc_layout_of_a_tick_with_confirmed_snapshots():
    got = subprocess.run([str(FIXTURE), "confirmed"], capture_output=True)
    if got.returncode == 2:
        pytest.skip("wire_fixture.exe predates confirmed snapshots")
    assert got.returncode == 0
    stream = _Stream(got.stdout)
    hist = w.ConfirmedHistory()
    f, e = w.frame_ext(stream, hist)
    assert stream.pos == len(stream.data) and f.seq == 0x12345678 and len(f.objects) == 1
    assert e.time == 1003 and e.flags == w.EXT_OBJ_V2 | w.EXT_NET | w.EXT_CONFIRMED and e.players[0].frame == 77
    assert e.net == w.ExtNet(local_delay=0, spec_frames=2, rollback_depth=3, rollbacks=1, stall_ticks=0, giuroll=3,
                             is_host=1, confirmed_frame=1001, confirmed_count=2)
    a, b = e.confirmed
    assert (a.frame, b.frame) == (1000, 1001) and a.ext.time == 1000 and b.ext.players[1].frame == 1001
    assert a.state.players[0].hp == 100 and b.state.players[0].hp == 101 and len(a.state.objects) == 1
    assert not a.truncated and b.truncated and b.ext.object_totals == (300, 0) and b.ext.objects == ((), ())
    assert hist.confirmed == 1001 and hist.get(1000) == a
