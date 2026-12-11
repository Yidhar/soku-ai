"""The bridge's optional extension packet (kind 6, SOKU_BRIDGE_EXT=1): wire format, client, script_ai. No game."""
import socket
import subprocess
import sys
import threading
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from soku_ai import env as E  # noqa: E402
from soku_ai import protocol as w  # noqa: E402
from soku_ai.mock_server import ExtHandler, Handler, Server, mock_ext  # noqa: E402

FIXTURE = Path(__file__).resolve().parents[1] / "build" / "native" / "wire_fixture.exe"


def sample_ext(seq=7):
    me = w.ExtFighter(
        frame=123456, image=0x00050011, frame_flags=0x25, attack_flags=0x400008, hitstop=-3, n_attack=1, n_hurt=2,
        hurt_rot=2, attack_rot=1,
        hurt=((1, 2, 3, 4), (-5, -6, 7, 8)) + ((0, 0, 0, 0),) * 3,
        attack=((10, 20, 30, 40),) + ((0, 0, 0, 0),) * 4,
        attack_rot_box=((-1, -2, -3, -4),) + ((0, 0, 0, 0),) * 4,
        time_stop=-1, correction=0x28, card_count=3, combo_rate=0.85, combo_limit=40, card_gauge=499,
        speed_power=1.5, attack_power=1.25, defense_power=0.75, card_cost=(1, 2, 3, 65535, 65535),
        skills=bytes([0, 1, 2, 3] + [255] * 12), sor_timer=-1, heal_timer=300, grimoires=2, fans=3, dolls=1.0,
        rod=4.0, dragon_star=7, drops=3, drop_timer=600, key_valid=1, tail_len=0x5C,
        keys=(-5, -2, 1, 4, 7, 10, 13, 16), tail=bytes([1]) + bytes(159))
    en = w.ExtFighter(frame=0xFFFFFFFF, image=0x80000000, hitstop=12, key_valid=2, keys=(0, 0, 77, 0, 0, 0, 0, 0))
    o0 = w.ExtObject(id=0x12345678, x=1.5, y=-2.5, vx=3.0, vy=-4.0, frame=601, image=0x00030154, frame_flags=0x400,
                     attack_flags=0x400000, action=856, hp=-3000, hitstop=2, direction=-1, n_attack=2, n_hurt=1,
                     attack_rot=2, active=1, hurt=((11, 12, 13, 14),), attack=((21, 22, 23, 24), (31, 32, 33, 34)),
                     attack_rot_box=((41, 42, 43, 44),))
    o2 = w.ExtObject(id=0x0BADF00D, x=640.0, frame=5, image=221, action=805, direction=1, n_attack=1,
                     attack=((-100, -200, 100, 0),))
    return w.Ext(seq, time=0x01020304, stage=17, stage2=18, bgm=33, players=(me, en),
                 objects=((o0, w.ExtObject()), (o2,)), object_totals=(3, 1))


def v2_sample(e):
    """sample_ext in the v2 object layout (ExtHead.flags & EXT_OBJ_V2), first object with all v2 fields set."""
    o0 = replace(e.objects[0][0], collision_type=2, collision_limit=3, prev_collision_type=6, prev_collision_limit=-1,
                 graze_counter=5, projectile_hits=-7)
    return replace(e, flags=w.EXT_OBJ_V2, objects=((o0, e.objects[0][1]), e.objects[1]))


# -------------------------------------------------------------------------------------------------- wire format
def test_sizes_and_round_trip():
    assert (w.EXT_KIND, w.EXT_FLAG, w.EXT_HEAD.size, w.EXT_PLAYER.size, w.EXT_OBJECT.size) == (6, 0x80, 16, 528, 48)
    assert w.EXT_MIN == 16 + 2 * 528
    e = sample_ext()
    raw = w.encode_ext(e)
    assert w.HEADER.unpack_from(raw) == (w.MAGIC, 3, 6, len(raw) - 16, 7)
    # head + two players + three object records + (1 + 2 + 1) boxes of the first and 1 box of the third
    assert len(raw) == 16 + w.EXT_MIN + 3 * 48 + 5 * 16
    back = w.decode_ext(7, raw[16:])
    assert back.players[1] == e.players[1] and back.objects == e.objects and back.object_totals == (3, 1)
    assert (back.time, back.stage, back.stage2, back.bgm) == (0x01020304, 17, 18, 33)
    assert w.encode_ext(back) == raw                         # floats are single precision on the wire
    # v2 object records: 8 more bytes each, the v2 fields round-trip; v1 records still decode (fields 0)
    e2 = v2_sample(e)
    raw2 = w.encode_ext(e2)
    assert w.EXT_OBJECT2.size == 56 and len(raw2) == len(raw) + 3 * 8
    back2 = w.decode_ext(7, raw2[16:])
    assert back2.objects == e2.objects and back2.flags == w.EXT_OBJ_V2 and w.encode_ext(back2) == raw2 and back2.objects[0][0].collision_limit == 3
    assert back.objects[0][0].collision_type == 0 and back.objects[0][0].projectile_hits == 0
    empty = w.Ext(1)
    assert w.decode_ext(1, w.encode_ext(empty)[16:]) == empty and len(w.encode_ext(empty)) == 16 + w.EXT_MIN


def test_round_trip_through_a_socket_next_to_a_frame():
    f = w.Frame(7, 21, (w.Fighter(), w.Fighter(face=-1)), (w.Object(1, 2, 3, 4, 5, 6, 1, 1, 0, 0),))
    e = sample_ext()
    a, b = socket.socketpair()
    with a, b:
        a.sendall(w.encode(f) + w.encode_ext(e))
        got_f, got_e = w.frame_ext(b)
        assert got_f == f and w.encode_ext(got_e) == w.encode_ext(e)
        a.sendall(w.encode(f) + w.encode_ext(replace(e, seq=8)))
        with pytest.raises(ValueError, match="extension"):
            w.frame_ext(b)                                   # the packet of another frame
    a, b = socket.socketpair()
    with a, b:
        a.sendall(w.encode(f) + w.encode(replace(f, seq=8)))
        with pytest.raises(ValueError, match="extension"):
            w.frame_ext(b)                                   # a bridge that does not send them
    a, b = socket.socketpair()
    with a, b:
        a.sendall(w.encode_ext(e))
        with pytest.raises(ValueError, match="expected frame"):
            w.frame(b)                                       # a client that did not ask for them


def test_limits():
    e = sample_ext()
    body = w.encode_ext(e)[16:]
    with pytest.raises(ValueError):
        w.decode_ext(7, body[:-1])                           # a cut box
    with pytest.raises(ValueError):
        w.decode_ext(7, body + bytes(16))                    # bytes after the last object
    with pytest.raises(ValueError):
        w.decode_ext(7, body[:w.EXT_MIN - 1])
    many = replace(e, objects=((w.ExtObject(),) * (w.EXT_OBJ_CAP + 1), ()), object_totals=(1000, 0))
    with pytest.raises(ValueError):
        w.encode_ext(many)
    full = replace(e, objects=((w.ExtObject(),) * w.EXT_OBJ_CAP, ()), object_totals=(1000, 0))
    assert w.decode_ext(7, w.encode_ext(full)[16:]).object_totals == (1000, 0)   # more in the game than were sent
    with pytest.raises(ValueError):
        w.encode_ext(replace(e, objects=((replace(e.objects[0][0], attack=()),), ())))
    for size in (w.EXT_MIN - 1, w.EXT_MAX + 1):
        a, b = socket.socketpair()
        with a, b:
            a.sendall(w.HEADER.pack(w.MAGIC, w.VERSION, w.EXT_KIND, size, 0))
            with pytest.raises(ValueError, match="bad size"):
                w.receive(b)


def test_handshake_flag():
    def hello(mode, ext):
        a, b = socket.socketpair()
        with a, b:
            a.sendall(w.packet(1, 0, w.HELLO.pack(mode, 0, w.CAP)))
            return w.handshake(b, ext) if ext is not None else w.handshake(b)

    assert hello(3, None) == (3, 0) and hello(4, False) == (4, 0)
    assert hello(3 | w.EXT_FLAG, True) == (3, 0) and hello(0 | w.EXT_FLAG, True) == (0, 0)
    with pytest.raises(ValueError, match="incompatible"):
        hello(3 | w.EXT_FLAG, None)                          # a client that knows nothing of extensions
    with pytest.raises(ValueError, match="no extension packets"):
        hello(3, True)                                       # an old DLL, or the variable did not reach the game


def test_frame_packet_is_what_it_was():
    # The v3 frame of the reference server, byte for byte (the extension lives in its own packet).
    f = w.Frame(5, 0, (w.Fighter(x=320, action=300, buttons=1), w.Fighter(x=805, face=-1, hp=9900)),
                (w.Object(785, 40, -3, 0, 8, 8, 1, 1, 1, 0),))
    raw = w.encode(f)
    assert len(raw) == 16 + 149 + 30 and w.FRAME_SIZE == 149
    assert raw[:16] == bytes.fromhex("534f4b55" "0300" "0200" "b3000000" "05000000")
    assert w.decode(5, raw[16:]) == f


@pytest.mark.skipif(not FIXTURE.is_file(), reason="native fixture not built")
def test_msvc_layout():
    got = subprocess.run([str(FIXTURE), "ext"], capture_output=True)
    if got.returncode == 2:
        pytest.skip("wire_fixture.exe predates the extension packet")
    raw = got.stdout
    assert w.HEADER.unpack_from(raw) == (w.MAGIC, 3, 6, len(raw) - 16, 0x12345678)
    e = w.decode_ext(0x12345678, raw[16:])
    want = v2_sample(sample_ext(0x12345678))
    tail = bytearray(160)
    tail[0], tail[0x46], tail[0x47], tail[0x5B] = 1, 0x34, 0x12, 0xEE
    want_me = replace(want.players[0], tail=bytes(tail))
    want_en = replace(want.players[1], combo_rate=0.0, speed_power=0.0, attack_power=0.0, defense_power=0.0,
                      card_cost=(0,) * 5, tail_len=4, tail=bytes([0, 0, 0, 9]) + bytes(156))
    assert w.encode_ext(replace(want, players=(want_me, want_en))) == raw
    assert e.players[0].keys == (-5, -2, 1, 4, 7, 10, 13, 16) and e.players[0].skills[:5] == bytes([0, 1, 2, 3, 255])
    assert e.objects[0][0].attack_rot_box == ((41, 42, 43, 44),) and e.objects[1][0].attack == ((-100, -200, 100, 0),)
    assert w.encode_ext(e) == raw


# ------------------------------------------------------------------------------------------------------ client
@contextmanager
def serving(handler):
    with Server(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_address[1]
        finally:
            server.shutdown()
            thread.join(5)


def play(port, ext, steps=6):
    env = E.SokuEnv(port, delay=0, ext=ext) if ext is not None else E.SokuEnv(port, delay=0)
    try:
        view, info = env.reset()
        out = [info]
        for k in range(steps):
            view, r, ko, trunc, info = env.step((5, k & 1, 0))
            out.append(info)
        return out
    finally:
        env.close()


def test_client_without_the_extension_is_unchanged():
    with serving(Handler) as port:
        plain = play(port, None)
        off = play(port, False)
    assert all("ext" not in info for info in plain + off)
    assert [i["critic"] for i in plain] == [i["critic"] for i in off]
    with serving(ExtHandler) as port:
        on = play(port, True)
    # The frames do not depend on the switch; the packet rides next to them.
    assert [i["critic"] for i in on] == [i["critic"] for i in plain]
    for info in on:
        f, e = info["critic"], info["ext"]
        assert e.seq == f.seq and e.time == 1000 + f.seq
        assert e == w.decode_ext(f.seq, w.encode_ext(mock_ext(f.seq, int(f.players[0].x), f.players[0].buttons))[16:])
        assert e.objects[1][0].attack == ((776 + f.seq, -44, 784 + f.seq, -36),)
    # "ext" is the packet as the (possibly delayed) view sees it, "ext_now" the raw current one (env.Delay.view_ext)
    assert set(on[-1]) - set(plain[-1]) == {"ext", "ext_now"}
    assert all(info["ext_now"] == info["ext"] for info in on)      # no delay here: the same packet


def test_client_and_bridge_must_agree():
    with serving(Handler) as port:
        with pytest.raises(ValueError, match="no extension packets"):
            play(port, True)
    with serving(ExtHandler) as port:
        with pytest.raises(ValueError, match="incompatible"):
            play(port, False)


def test_headless_env_sets_the_variable_after_the_strip(tmp_path, monkeypatch):
    """HeadlessBattleEnv(ext=True) starts the game with SOKU_BRIDGE_EXT=1; an inherited value never gets through."""
    from soku_ai import worker
    tree = tmp_path / "runtime_headless_worker7"
    (tree / "profile").mkdir(parents=True)
    (tree / ".soku-headless").write_bytes(b"soku-headless v1\n")
    (tree / "th123.exe").write_bytes(b"")
    seen = []

    class Stop(Exception):
        pass

    @contextmanager
    def no_game(args, cwd, env, startupinfo=None):
        seen.append(dict(env))
        raise Stop
        yield

    @contextmanager
    def no_lock(root):
        yield

    monkeypatch.setattr(E, "project_root", lambda: tmp_path)
    monkeypatch.setattr(worker, "owned_game", no_game)
    monkeypatch.setattr(worker, "worker_lock", no_lock)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    for inherited in (None, "1"):
        if inherited is None:
            monkeypatch.delenv("SOKU_BRIDGE_EXT", raising=False)
        else:
            monkeypatch.setenv("SOKU_BRIDGE_EXT", inherited)
        for ext in (False, True):
            kw = dict(ext=True) if ext else {}
            env = E.HeadlessBattleEnv("selfplay", worker=7, port=port, p1_char=18, p2_char=5, **kw)
            with pytest.raises(Stop):
                env.reset()
            child = seen.pop()
            assert child.get("SOKU_BRIDGE_EXT") == ("1" if ext else None)
            assert child["SOKU_BRIDGE_RL_LOCKSTEP"] == "1" and child["SOKU_BRIDGE_MATCH_MODE"] == "selfplay"
    assert E.HeadlessBattleEnv("vscom", worker=7).ext is False


# --------------------------------------------------------------------------------------------------- script_ai
lupa = pytest.importorskip("lupa")
from soku_ai import script_ai as sa  # noqa: E402

SEIRAN = 11


def frame(seq=1, me=None, en=None, side=1, objects=(), **kw):
    players = [w.Fighter(x=480.0, face=1, character=18), w.Fighter(x=800.0, face=-1, character=5)]
    if me is not None:
        players[side] = me
    if en is not None:
        players[1 - side] = en
    kw.setdefault("weather", 21)
    kw.setdefault("displayed_weather", 21)
    return w.Frame(seq, kw.pop("weather"), tuple(players), tuple(objects), **kw)


def ext_for(f, me=None, en=None, side=1, my_objects=(), enemy_objects=(), totals=None, **kw):
    players = [w.ExtFighter(), w.ExtFighter()]
    objects = [(), ()]
    players[side], players[1 - side] = me or w.ExtFighter(), en or w.ExtFighter()
    objects[side], objects[1 - side] = tuple(my_objects), tuple(enemy_objects)
    return w.Ext(f.seq, players=tuple(players), objects=tuple(objects),
                 object_totals=totals or tuple(len(o) for o in objects), **kw)


def run(tmp_path, source, frames, exts=None, side=1, **options):
    (tmp_path / "t.ai").write_bytes(source.encode("cp932"))
    printed = []
    ai = sa.ScriptAI(tmp_path / "t.ai", side, seed=1, print_sink=printed.append, **options)
    keys = [ai.step(f, None if exts is None else exts[i]) for i, f in enumerate(frames)]
    return ai, keys, printed


GLOBALS = """
function main()
    while true do
        print(my_hitstop, enemy_hitstop, my_frame, enemy_frame, my_spell, enemy_spell, my_limit, my_rate,
              my_img, my_fflags, my_aflags, my_hitarea_n, my_attackarea_n, my_timestop, my_correction,
              my_attack_power, my_defense_power, my_speed_power, stage_number, bgm_number, battle_time,
              my_obj_n, enemy_obj_n, obj_dis, obj_dis2, is_card_use)
        yield()
    end
end"""


def test_globals_are_real_with_the_packet_and_estimated_without(tmp_path):
    me = w.Fighter(x=800.0, y=0.0, face=-1, character=5, cards=(200, 65535, 65535, 65535, 65535))
    f = frame(1, me=me)
    real = w.ExtFighter(frame=37, image=0x00010154, frame_flags=0x21, attack_flags=0x402, hitstop=9, n_attack=1,
                        n_hurt=2, time_stop=-2, correction=0xA0, card_count=2, card_gauge=123, combo_rate=0.72,
                        combo_limit=45, attack_power=1.25, defense_power=0.5, speed_power=1.5,
                        card_cost=(2, 65535, 65535, 65535, 65535))
    shot = w.ExtObject(id=0x2000, x=700.0, y=50.0, n_attack=1, attack=((690, -60, 710, -40),), action=800)
    e = ext_for(f, me=real, en=w.ExtFighter(frame=0xFFFFFFFF, hitstop=-1, card_count=1, card_gauge=499),
                enemy_objects=(shot,), totals=(130, 4), time=4242, stage=0xF6, bgm=33)
    _, _, with_ext = run(tmp_path, GLOBALS, [f], [e])
    _, _, without = run(tmp_path, GLOBALS, [f])
    got = with_ext[0].split("\t")
    assert got[:7] == ["9", "-1", "37", "-1", "1123", "999", "45"]
    assert float(got[7]) == pytest.approx(0.72) and got[8] == str(0x00010154)
    assert got[9:15] == ["33", "1026", "2", "1", "-2", "-96"]          # correction is a signed byte in the tool
    assert [float(v) for v in got[15:18]] == [1.25, 0.5, 1.5]
    assert got[18:21] == ["-10", "33", "4242"]                         # stage is a signed byte as well
    # Object counts are the game's list lengths (130 enemy objects although one record came);
    # 100 = distance from x 800 to the object at 700, 90 = to the nearer edge of its attack box (690..710).
    assert got[21:26] == ["4", "130", "90", "100", "true"]
    old = without[0].split("\t")
    assert old[:7] == ["0", "0", "0", "0", "500", "0", "0"]            # one card in hand: 500, no partial gauge
    assert old[18:21] == ["0", "0", "1"] and old[21:25] == ["0", "0", "10000", "10000"]
    # An explicit stage wins over the game's; under mountain vapour the gauge reads 0 and no card is usable.
    _, _, forced = run(tmp_path, GLOBALS, [f], [e], stage_number=10, bgm_number=3)
    assert forced[0].split("\t")[18:20] == ["10", "3"]
    hidden = replace(f, weather=SEIRAN)
    _, _, vapour = run(tmp_path, GLOBALS, [hidden], [replace(e)])
    assert vapour[0].split("\t")[4:6] == ["0", "0"] and vapour[0].split("\t")[25] == "false"


def test_invalid_floats_keep_the_previous_value(tmp_path):
    fs = [frame(i) for i in (1, 2, 3)]
    rates = (0.8, float("inf"), 1e-30)                    # the tool rejects infinities, NaN and tiny non-zero values
    es = [ext_for(f, me=w.ExtFighter(combo_rate=r, attack_power=r)) for f, r in zip(fs, rates)]
    _, _, out = run(tmp_path, "function main() while true do print(my_rate, my_attack_power) yield() end end", fs, es)
    assert [float(v) for line in out for v in line.split("\t")] == pytest.approx([0.8] * 6)


def test_boxes_follow_the_tool(tmp_path):
    me = w.Fighter(x=800.0, y=100.0, face=-1, character=5)
    f = frame(1, me=me)
    real = w.ExtFighter(
        n_hurt=2, hurt_rot=2, hurt=((780, -250, 820, -100), (-20, -150, 20, 0)) + ((0, 0, 0, 0),) * 3,
        n_attack=2, attack_rot=1, attack=((1, 1, 1, 1), (700, -180, 790, -120)) + ((0, 0, 0, 0),) * 3,
        attack_rot_box=((-90, -30, 0, 40),) + ((0, 0, 0, 0),) * 4)
    obj = w.ExtObject(id=1, x=300.0, y=20.0, n_hurt=1, hurt_rot=1, hurt=((-8, -8, 8, 8),), n_attack=2, attack_rot=2,
                      attack=((290, -30, 310, -10), (9, 9, 9, 9)), attack_rot_box=((-5, -6, 7, 8),))
    e = ext_for(f, me=real, my_objects=(obj,))
    source = """
function main()
    print(get_hitarea(0, 0)); print(get_hitarea(0, 1)); print(get_hitarea(0, 2))
    print(get_attackarea(0, 0)); print(get_attackarea(0, 1)); print(get_attackarea(1, 0))
    print(get_obj_hitarea(0, 0, 0)); print(get_obj_attackarea(0, 0, 0)); print(get_obj_attackarea(0, 0, 1))
    print(get_obj_attackarea(0, 0, 2), get_obj_attackarea(0, 1, 0))
    while true do yield() end
end"""
    _, _, out = run(tmp_path, source, [f], [e])
    assert out[:3] == ["780\t250\t820\t100",              # stored in world coordinates: only y is turned over
                       "780\t250\t820\t100",              # pointer set: the position (800, 100) is added first
                       "nil"]
    assert out[3:6] == ["710\t130\t800\t60",              # pointer set: the 16 bytes behind it + position
                        "700\t180\t790\t120", "nil"]
    assert out[6:10] == ["292\t28\t308\t12", "290\t30\t310\t10", "295\t26\t307\t12", "nil\tnil"]
    _, _, raw = run(tmp_path, "function main() print(get_hitarea(0, 0)) while true do yield() end end", [f], [e],
                    box_y_up=False)
    assert raw == ["780\t-250\t820\t-100"]


def test_host_functions_read_the_packet(tmp_path):
    youmu = w.Fighter(x=800.0, face=-1, character=5, cards=(200, 105, 65535, 65535, 65535), kx=-1, buttons=1)
    patchy = w.Fighter(x=480.0, face=1, character=4)
    f = frame(1, me=youmu, en=patchy, weather=2)
    tail = bytearray(160)
    tail[0x8D6 - 0x890:0x8D8 - 0x890] = (321).to_bytes(2, "little")
    mine = w.ExtFighter(skills=bytes([0, 2, 0xFF, 4] + [0xFF] * 12), card_count=2, card_cost=(3, 1, 65535, 65535, 65535),
                        keys=(-7, 3, 12, 0, 0, 0, 0, 1), key_valid=2, sor_timer=55, heal_timer=-1, fans=5,
                        grimoires=4, dolls=2.0, rod=float("nan"), drops=3, drop_timer=90, dragon_star=40,
                        tail_len=0x5C, tail=bytes(tail), correction=0x21)
    ptail = bytearray(160)
    ptail[0:2] = (0xFFFF).to_bytes(2, "little")            # Philosopher's Stone timer -1 -> 0
    ptail[0x10:0x12] = (77).to_bytes(2, "little")          # Diamond Hardness
    theirs = w.ExtFighter(tail_len=0x18, tail=bytes(ptail), sor_timer=-1)
    ghost = w.ExtObject(id=0x00A0B0C0, x=760.0, y=30.0, vx=-1.5, vy=2.0, frame=12, image=0x70, action=0x383, hp=-5,
                        direction=-1, frame_flags=0x400, attack_flags=0x8)
    jelly = w.ExtObject(id=0x00D0E0F0, x=500.0, y=0.0, frame=101, image=0x154, action=0x358, hp=-1200)
    e = ext_for(f, me=mine, en=theirs, my_objects=(w.ExtObject(id=5, action=800), ghost), enemy_objects=(jelly,))
    source = """
function main()
    print(get_skill_lv(0, 0), get_skill_lv(0, 1), get_skill_lv(0, 2), get_skill_lv(0, 3), get_skill_lv(0, 15))
    print(get_card_cost(0, 0), get_card_cost2(0, 0), get_card_cost(0, 1), get_card_cost2(0, 1), get_card_cost(0, 2))
    print(get_key_map2(0))
    print(get_key_stat2(0, 2), get_key_stat2(0, 9), get_key_stat2(0, 10))
    print(get_special_data(0, 3), get_special_data(1, 3), get_special_data(0, 4), get_special_data(1, 9),
          get_special_data(0, 9), get_special_data(0, 17), get_special_data(0, 18), get_special_data(0, 19),
          get_special_data(0, 20), get_special_data(0, 21), get_special_data(0, 22), get_special_data(0, 23))
    print(get_special_data(1, 6), get_special_data(1, 27), get_special_data(1, 13), get_special_data(1, 14),
          get_special_data(0, 13), get_special_data(0, 28), get_special_data(0, 29), get_special_data(2, 4))
    print(get_obj_data(0, 1))
    print(get_opt_xy(0, 0)); print(get_opt_xy(0, 1), get_opt_xy(1, 0))
    print(get_correction(0, 32), get_correction(0, 2), get_fflags(0, 4), get_aflags(1, 1))
    while true do yield() end
end"""
    _, _, out = run(tmp_path, source, [f], [e])
    assert out[0] == "0\t2\t-1\t4\t-1"
    assert out[1] == "3\t2\t1\t1\t-1"                      # cloudy weather (2): costs above 1 are one lower
    assert out[2] == "0\t3\t7\t0\t12\t0\t0\t0\t0\t1"       # up, down, left, right, A, B, C, D, AB, BC
    assert out[3] == "7\t1\t-1"
    # Youmu's clone 321; -1 for Patchouli; heal timer -1 -> 0; Sword of Rapture is read from the other player;
    # control rod NaN -> 0, dolls 2, fans 5 (more than 4) -> 0, grimoires 4, drops 3 and the two timers.
    assert out[4] == "321\t-1\t0\t55\t0\t0\t2\t0\t4\t3\t90\t40"
    assert out[5] == "0\t77\t500\t1801\t-1\t-7\t-1\t-1"     # Jellyfish: 601 - 101 frames, 3001 - 1200 hp
    assert out[6].split("\t") == ["899", "760", "30", "-5", "112", "12", "-1.5", "2", str(0x00A0B0C0), "0", "0",
                                  "1024", "8"]
    assert out[7:9] == ["760\t30", "nil\tnil"]              # Youmu has one attachment (the half ghost); Patchouli none
    assert out[9] == "true\tfalse\tfalse\tfalse"

    # Without the packet the same calls fall back to the estimates (levels from seen cards, no objects, ...).
    _, _, old = run(tmp_path, source, [f])
    assert old[0] == "0\t0\t0\t0\t-1" and old[6:9] == ["nil", "nil", "nil\tnil"]
    assert old[2] == "0\t0\t1\t0\t1\t0\t0\t0\t0\t0"         # one frame of left + A, from the frame's keys


def test_data_delay_uses_the_real_frame_counter(tmp_path):
    fs = [frame(i, en=w.Fighter(x=480.0, face=1, character=18, action=300 + i)) for i in range(1, 6)]
    es = [ext_for(f, en=w.ExtFighter(frame=1000 + f.seq)) for f in fs]
    source = "function main() set_data_delay(2) while true do print(enemy_act, enemy_frame) yield() end end"
    _, _, out = run(tmp_path, source, fs, es)
    # The first frame is printed before the delay takes effect; then two blank frames, then two frames late.
    assert out == ["301\t1001", "0\t0", "0\t0", "302\t1002", "303\t1003"]


def test_packet_must_belong_to_the_frame(tmp_path):
    f = frame(3)
    (tmp_path / "t.ai").write_bytes(b"function main() while true do yield() end end")
    ai = sa.ScriptAI(tmp_path / "t.ai", 1)
    with pytest.raises(ValueError, match="extension packet"):
        ai.step(f, w.Ext(4))
    assert ai.step(f, w.Ext(3)) == (0, 0, 0) and ai.ext_frames == 1
    assert ai.step(frame(4)) == (0, 0, 0) and ai.ext_frames == 1 and ai._real is None


def test_predictor_passes_the_packet_on(tmp_path):
    (tmp_path / "p.ai").write_bytes(b"""
function main()
    while true do
        if my_hitstop > 0 then key_on(ACT_A) else key_off(ACT_A) end
        yield()
    end
end""")
    predict = sa.make_script_predictor(tmp_path / "p.ai", 1)
    f1, f2, f3 = frame(1), frame(2), frame(3)
    action, state = predict(f1, 1, None)
    assert action == (0, 0, 0, 0) and predict.ext_frames == 0
    action, state = predict(f2, 1, state, ext_for(f2, me=w.ExtFighter(hitstop=4)))
    assert action == (0, 1, 0, 0) and predict.ext_frames == 1          # the real hitstop pressed A
    action, state = predict(f3, 1, state, None)
    assert action == (0, 0, 0, 0) and predict.ext_frames == 1          # back to the estimate (no hit seen)


# ------------------------------------------------------------------------------- rollout / evaluation (script COM)
def test_rollout_and_evaluation_ask_for_the_packet_only_on_request(tmp_path, monkeypatch):
    """plan["script_ext"] / script_ext=True: the game is created with ext=True and the script gets each packet.
    Without it the environment is created and the script is called exactly as before."""
    torch = pytest.importorskip("torch")
    from soku_ai import evaluation, rollout
    from soku_ai.model import SokuActorCritic
    from test_opp_pred import D, FV, ScriptedGame, _save

    class Game(ScriptedGame):
        log = []

        def __init__(self, mode, **kw):
            super().__init__(mode, **kw)
            self.kw = dict(kw, mode=mode)
            Game.log.append(self)

        def _with_packet(self, info):
            if self.kw.get("ext"):     # like HeadlessBattleEnv: the delayed view's packet and the raw current one
                info["ext"] = info["ext_now"] = w.Ext(info["critic"].seq, time=5)
            return info

        def reset(self):
            views, info = super().reset()
            return views, self._with_packet(info)

        def step(self, cmd):
            views, reward, term, trunc, info = super().step(cmd)
            return views, reward, term, trunc, self._with_packet(info)

    calls = []

    def stub(character, seed=None, **options):
        def predict(frame, side, state, *more):
            calls.append((frame.seq, more))
            return (2, 1, 0, 0), None

        predict.errors = []
        return predict, None

    monkeypatch.setattr(sa, "script_com_predictor", stub)
    monkeypatch.setattr(rollout, "HeadlessBattleEnv", Game)
    monkeypatch.setattr(evaluation, "HeadlessBattleEnv", Game)
    torch.manual_seed(5)
    bc = _save(tmp_path / "bc.pt", SokuActorCritic(D, FV).eval())
    plan = dict(dual=False, p1_char=5, opponents=(15,), difficulty=3, aggressive=False, reward_profile="clean_v9",
                script_com=True)

    def expect(on):
        assert Game.log and calls
        for g in Game.log:
            assert g.kw["mode"] == "selfplay" and (g.kw.get("ext") is True if on else "ext" not in g.kw)
        for seq, more in calls:
            if on:
                assert len(more) == 1 and more[0].seq == seq and more[0].time == 5
            else:
                assert more == ()                            # the three-argument call of before

    for extra in ({}, {"script_ext": True}):
        Game.log, calls[:] = [], []
        s = rollout.Sampler(0, str(bc), seed=9, hoist_critic_anchor=True, anchor_fv=FV)
        s.collect(str(bc), 40, {**plan, **extra})
        s.close()
        expect(bool(extra))
    # script_ext without script_com asks for nothing: a COM match stays a COM match.
    Game.log, calls[:] = [], []
    s = rollout.Sampler(0, str(bc), seed=9, hoist_critic_anchor=True, anchor_fv=FV)
    s.collect(str(bc), 10, {**{k: v for k, v in plan.items() if k != "script_com"}, "script_ext": True})
    s.close()
    assert not calls and all(g.kw["mode"] == "vscom" and "ext" not in g.kw for g in Game.log)

    for extra in ({}, {"script_ext": True}):
        Game.log, calls[:] = [], []
        rows = evaluation.eval_worker_jobs(str(bc), 0, [(0, "com", 15, None)], 3, True, False, 7, p1_char=5,
                                           script_com=True, **extra)
        assert len(rows) == 1 and rows[0][0]["kind"] == "com_script"
        expect(bool(extra))
