"""script_ai: the th123_ai Lua engine API on top of protocol.Frame (pure Python, no game)."""
import random
import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
pytest.importorskip("lupa")
from soku_ai import script_ai as sa  # noqa: E402
from soku_ai.protocol import Fighter, Frame, Object  # noqa: E402



def _script_dir():
    """The unpacked scripts: the development checkout, or the packed archive written out to a temporary folder
    (so these tests also run where only python/soku_ai/th123ai_scripts.zip was copied)."""
    if sa.SCRIPT_DIR.is_dir():
        return sa.SCRIPT_DIR
    import tempfile
    folder = Path(tempfile.mkdtemp(prefix="th123ai_scripts_"))
    bundle = sa.ScriptBundle.shared()
    for entry, name in bundle.names.items():
        (folder / name).write_bytes(bundle.read(entry))
    return folder


SCRIPTS = _script_dir()
HAVE_TABLE = sa.FRAME_TABLE_PATH.is_file()
UP, DOWN, LEFT, RIGHT, A, B, C, D, AB, BC = range(10)


def frame(seq=1, me=None, en=None, side=1, objects=(), **kw):
    """A frame with `me` on `side`; by default P1 stands at 480 facing right, P2 at 800 facing left."""
    base = (Fighter(x=480.0, face=1, character=18), Fighter(x=800.0, face=-1, character=5))
    players = list(base)
    if me is not None:
        players[side] = me
    if en is not None:
        players[1 - side] = en
    kw.setdefault("weather", 21)
    kw.setdefault("displayed_weather", 21)
    return Frame(seq, kw.pop("weather"), tuple(players), tuple(objects), **kw)


def run(tmp_path, source, frames=1, side=1, make=frame, name="t.ai", **options):
    """Run a Lua snippet as a script; returns (ai, keys per frame, printed lines)."""
    (tmp_path / name).write_bytes(source.encode("cp932"))
    printed = []
    ai = sa.ScriptAI(tmp_path / name, side, seed=1, print_sink=printed.append, **options)
    keys = [ai.step(make(i + 1) if callable(make) else make[i]) for i in range(frames)]
    return ai, keys, printed


# ------------------------------------------------------------------------------------------ key state machine
def test_direction_releases_its_opposite(tmp_path):
    ai, keys, _ = run(tmp_path, """
function main()
    key_on(ACT_LEFT); yield()
    key_on(ACT_RIGHT); yield()            -- left goes off
    key_on(ACT_DOWN); yield()
    key_on(ACT_UP); yield()               -- down goes off
    key_off(ACT_RIGHT); yield()
    key_on(ACT_LEFT); key_off(ACT_RIGHT); yield()   -- key_off of a direction releases the opposite one as well
    while true do yield() end
end""", 6)
    assert keys == [(-1, 0, 0), (1, 0, 0), (1, 1, 0), (1, -1, 0), (0, -1, 0), (0, -1, 0)]
    assert ai.key_states() == (1, 0, 0, 0, 0, 0, 0, 0, 0, 0)


def test_diagonals_buttons_and_reset(tmp_path):
    ai, keys, printed = run(tmp_path, """
function main()
    key_on(ACT_DLEFT); key_on(ACT_A); key_on(ACT_D); yield()
    key_on(ACT_URIGHT); key_on(ACT_BC); yield()
    print(get_key_stat(ACT_UP), get_key_stat(ACT_DOWN), get_key_stat(ACT_A), get_key_stat(12))
    print(get_key_map())
    key_off(ACT_ULEFT); key_on(ACT_AB); key_on(ACT_B); key_on(ACT_C); yield()
    key_reset(); yield()
    key_on(nil); key_on(99); key_off("x"); yield()     -- invalid keys are ignored
    while true do yield() end
end""", 5)
    assert keys == [(-1, 1, 1 | 8), (1, -1, 1 | 8 | 32), (0, 0, 63), (0, 0, 0), (0, 0, 0)]
    assert printed[0].split("\t") == ["1", "0", "1", "0"]
    assert printed[1].split("\t") == ["1", "0", "0", "1", "1", "0", "0", "1", "0", "1"]


def test_key_event_takes_four_frames(tmp_path):
    _, keys, printed = run(tmp_path, """
function main()
    local t = battle_time
    key_event(ACT_A)
    print(battle_time - t)
    t = battle_time
    key_event2(ACT_D, ACT_UP)
    print(battle_time - t)
    t = battle_time
    wait(3)
    print(battle_time - t)
    while true do yield() end
end""", 12)
    assert printed == ["4", "4", "3"]
    # held for two frames, released for two (the genuine tool's presses are two frames long)
    assert keys[:4] == [(0, 0, 1), (0, 0, 1), (0, 0, 0), (0, 0, 0)]
    assert keys[4:8] == [(0, -1, 8), (0, -1, 8), (0, 0, 0), (0, 0, 0)]


def test_set_key_delay_examples_of_the_document(tmp_path):
    # "set_key_delay(0); key_on(front); set_key_delay(20); key_off(front)": walks for 1/3 second.
    _, keys, printed = run(tmp_path, """
function main()
    set_key_delay(0)
    key_on(front)
    set_key_delay(20)
    key_off(front)
    print(key_delay, get_key_stat(front))
    while true do yield() end
end""", 25)
    assert printed == ["20\t0"]
    assert keys[:20] == [(-1, 0, 0)] * 20 and keys[20:] == [(0, 0, 0)] * 5
    # "...; set_key_delay(10); key_event(ACT_A)": walks 1/6 second, then 6A (A arrives while front is held).
    _, keys, _ = run(tmp_path, """
function main()
    set_key_delay(0)
    key_on(front)
    set_key_delay(20)
    key_off(front)
    set_key_delay(10)
    key_event(ACT_A)
    while true do yield() end
end""", 25, name="t2.ai")
    assert keys[:10] == [(-1, 0, 0)] * 10
    assert keys[10:12] == [(-1, 0, 1)] * 2 and keys[12:20] == [(-1, 0, 0)] * 8 and keys[20] == (0, 0, 0)


def test_assigning_key_delay_is_set_key_delay(tmp_path):
    _, keys, _ = run(tmp_path, """
function main()
    key_delay = 2
    yield()
    key_on(ACT_A); yield()
    key_off(ACT_A)
    while true do yield() end
end""", 6)
    assert [k[2] for k in keys] == [0, 0, 0, 1, 0, 0]


def test_button_mask_drops_a_dead_key(tmp_path):
    _, keys, _ = run(tmp_path, "function main() key_on(ACT_C); key_on(ACT_A); while true do yield() end end", 1,
                     button_mask=4)
    assert keys == [(0, 0, 1)]


def test_dash_and_command(tmp_path):
    def world(seq):
        return frame(seq, me=Fighter(x=800.0, face=-1, character=5, action=200 if seq >= 7 else 0))
    _, keys, printed = run(tmp_path, """
function main()
    dash()                       -- taps front twice, returns once the dash (action 200) is seen
    print(battle_time)
    key_reset()
    command("2(2)36B")
    print(battle_time)
    while true do yield() end
end""", 16, make=world)
    assert keys[:4] == [(0, 0, 0), (-1, 0, 0), (0, 0, 0), (-1, 0, 0)]
    assert printed[0] == "7"
    # 2, wait 2, 3, 6 with B held on the last direction (front is left for P2 here)
    assert keys[6:13] == [(0, 1, 0), (0, 1, 0), (0, 1, 0), (-1, 1, 0), (-1, 0, 0), (-1, 0, 2), (-1, 0, 2)]
    assert keys[13] == (0, 0, 0)


# ----------------------------------------------------------------------------------------- yield and threads
def test_one_resume_per_frame_refreshes_the_globals(tmp_path):
    def world(seq):
        return frame(seq, me=Fighter(x=800.0 - seq, y=float(seq), face=-1, character=5, hp=10000 - seq, action=seq),
                     en=Fighter(x=480.0, face=1, character=18, spirit=1000 - seq), p1_wins=1)
    ai, _, printed = run(tmp_path, """
print("load", my_char, enemy_char)            -- the globals exist while the file is loaded
function main()
    for i = 1, 3 do
        print(battle_time, x, y, my_hp, my_act, enemy_rei, dis, front, back, my_win_count, enemy_win_count)
        yield()
    end
end""", 5, make=world)
    assert printed[0] == "load\t5\t18"
    assert printed[1].split("\t") == ["1", "799", "1", "9999", "1", "999", "319", "2", "3", "0", "1"]
    assert printed[2].split("\t")[:6] == ["2", "798", "2", "9998", "2", "998"]
    assert len(printed) == 4
    assert ai.finished and ai.frames == 4          # main() returned on the fourth resume
    assert ai.step(world(6)) == (0, 0, 0)


def test_threads_run_in_registration_order_every_frame(tmp_path):
    _, keys, printed = run(tmp_path, """
log = ""
function a(tag, n) while true do log = log .. tag .. n; yield() end end
function main()
    create_thread("a", "x", 1)            -- by name, with arguments
    create_thread(a, "y", 2)              -- by function
    for i = 1, 3 do log = log .. "m"; yield() end
    print(log)
    key_on(ACT_B)
    while true do yield() end
end""", 5)
    assert printed == ["mx1y2mx1y2mx1y2"]
    assert keys[3] == (0, 0, 2)


def test_create_thread_needs_a_defined_function(tmp_path):
    with pytest.raises(sa.ScriptError, match="create_thread"):
        run(tmp_path, 'function main() create_thread("nope") end', 1)


def test_script_error_carries_file_and_line(tmp_path):
    with pytest.raises(sa.ScriptError) as err:
        run(tmp_path, "function main()\n yield()\n local t = nil\n t.x = 1\nend", 2)
    assert "t.ai:4" in str(err.value) and "nil" in str(err.value)


def test_endless_loop_without_yield_is_stopped(tmp_path):
    with pytest.raises(sa.ScriptError, match="without yield"):
        run(tmp_path, "function main() while true do end end", 1, max_instructions=3_000_000)


# -------------------------------------------------------------------------------------------------- sandbox
def test_dangerous_library_functions_are_gone(tmp_path):
    _, _, printed = run(tmp_path, """
function main()
    local function try(name, f, ...) print(name, pcall(f, ...)) end
    try("execute", os.execute, "echo hi")
    try("popen", io.popen, "echo hi")
    try("remove", os.remove, "x")
    try("rename", os.rename, "x", "y")
    try("getenv", os.getenv, "PATH")
    try("exit", os.exit, 0)
    try("tmpname", os.tmpname)
    print(type(package.loadlib), type(package.loaders), type(package.cpath), type(dofile), type(loadfile),
          type(load), type(module), type(python), type(string.dump), type(debug.getregistry), type(debug.sethook),
          type(debug.getupvalue), type(io.stdin), type(newproxy), type(coroutine))
    print(loadstring("\\27Lua"))
    print(loadstring("return 1 + 1")())
    print(type(os.time()), type(os.clock()), type(os.date("%Y")), pcall(os.date, "%Q"))
    while true do yield() end
end""", 1)
    for line in printed[:7]:
        name, ok, message = line.split("\t")
        assert ok == "false" and "not available" in message, line
    assert set(printed[7].split("\t")) == {"nil"}
    assert printed[8].startswith("nil\t") and "binary" in printed[8]
    assert printed[9] == "2"
    assert printed[10].startswith("number\tnumber\tstring\tfalse")


def test_io_open_takes_numbers_only_and_stays_in_memory(tmp_path):
    _, _, printed = run(tmp_path, """
function main()
    print(io.open("secret.txt", "w"))
    print(io.open("../x.dat", "w"))
    print(io.open(7, "r"))                         -- not written yet
    local f = io.open(7, "w")
    f:write(12, "\\n", 3.5, "\\nabc\\n"); f:flush(); f:close()
    f = io.open(7, "a+"); f:write("tail"); f:close()
    f = io.open(7, "r")
    print(f:read("*n"), f:read("*n"), f:seek("cur"))
    print(f:read("*l"), f:read("*l"), f:read("*a"))
    print(f:seek("set", 0), f:read(2), f:read("*l"), f:seek("end"))
    f:close()
    print(pcall(f.read, f))
    print(pcall(io.open, 7, "rz"))
    local n = 0
    for line in io.lines(7) do n = n + 1 end
    print(n)
    while true do yield() end
end""", 1)
    assert printed[0].startswith("nil\t") and printed[1].startswith("nil\t") and printed[2].startswith("nil\t")
    assert printed[3] == "12\t3.5\t6"
    assert printed[4] == "\tabc\ttail"
    assert printed[5] == "0\t12\t\t15"
    assert printed[6].startswith("false")
    assert printed[7].startswith("true\tnil")                 # an invalid mode never reaches fopen
    assert printed[8] == "4"
    assert not any(p.suffix == ".dat" for p in tmp_path.rglob("*"))


def test_scratch_directory_is_the_only_place_written(tmp_path):
    work, scratch = tmp_path / "script", tmp_path / "scratch"
    work.mkdir()
    _, _, printed = run(work, """
function main()
    local f = io.open(311000851, "w"); f:write("42\\n"); f:close()
    f = io.open(311000851, "r"); print(f:read("*n")); f:close()
    print(io.open("C:/Windows/win.ini", "r"))
    while true do yield() end
end""", 1, scratch_dir=scratch)
    assert printed[0] == "42" and printed[1].startswith("nil")
    assert [p.relative_to(scratch).as_posix() for p in scratch.rglob("*") if p.is_file()] == [
        "script_data/311000851.dat"]
    assert (scratch / "script_data" / "311000851.dat").read_text() == "42\n"


def test_require_stays_inside_the_script_directory(tmp_path):
    outside = tmp_path / "outside.ai"
    outside.write_text('print("escaped")')
    work = tmp_path / "work"
    (work / "sub").mkdir(parents=True)
    (work / "lib.txt").write_text('print("lib")\nlibvalue = 5')
    (work / "sub" / "inner.ai").write_text('require("leaf.ai")')          # relative to the requiring file
    (work / "sub" / "leaf.ai").write_text('print("leaf")')
    _, _, printed = run(work, """
require("lib.txt")
require("sub/inner.ai")
print(libvalue, pcall(require, "../outside.ai"), pcall(require, "C:/Windows/win.ini"))
print(pcall(require, "missing.ai"))
function main() while true do yield() end end""", 1)
    assert printed[:2] == ["lib", "leaf"]
    assert printed[2].startswith("5\tfalse") and printed[2].count("false") == 2 and "escaped" not in printed
    assert printed[3].startswith("false")


def test_require_finds_shift_jis_names_stored_as_gbk_mojibake(tmp_path):
    name = "対霊夢ガード.ai"                               # what the script writes (Shift-JIS bytes)
    on_disk = name.encode("cp932").decode("gbk")           # how a Chinese Windows unpacked the archive
    (tmp_path / on_disk).write_bytes('print("guard file")'.encode("cp932"))
    _, _, printed = run(tmp_path, f'require("{name}")\nprint(pcall(require, "対%c2ガード.ai"))\n'
                                  'require("対%C2ガード.ai")\n'
                                  "function main() while true do yield() end end", 1,
                        make=lambda seq: frame(seq, en=Fighter(x=480.0, character=0)))
    # %c2 gives 対reimuガード.ai (missing), %C2 the Japanese name: the same file again
    assert printed[0] == "guard file" and printed[1].startswith("false") and printed[2] == "guard file"


def test_require_character_substitution(tmp_path):
    (tmp_path / "vs_utsuho_as_youmu.ai").write_text('print("matched")')
    _, _, printed = run(tmp_path, 'require("vs_%c2_as_%c1.ai")\nfunction main() while true do yield() end end', 1)
    assert printed == ["matched"]


def test_math_random_is_seeded_per_instance(tmp_path):
    src = """
function main()
    local t = {}
    for i = 1, 8 do t[i] = math.random(10) end
    print(table.concat(t, ","), math.random() < 1, math.random(3, 3), pcall(math.random, 0))
    while true do yield() end
end"""
    (tmp_path / "r.ai").write_text(src)
    out = []
    for seed in (5, 5, 6):
        printed = []
        sa.ScriptAI(tmp_path / "r.ai", 1, seed=seed, print_sink=printed.append).step(frame())
        out.append(printed[0])
    assert out[0] == out[1] != out[2]
    numbers, unit, fixed, ok, message = out[0].split("\t")
    assert all(1 <= int(n) <= 10 for n in numbers.split(",")) and unit == "true" and fixed == "3"
    assert ok == "false" and "interval is empty" in message


# ------------------------------------------------------------------------------- values derived from frames
def test_relative_keys_and_distances(tmp_path):
    def world(seq):
        me = Fighter(x=300.0, y=40.0, face=1, character=5)
        return frame(seq, me=me, en=Fighter(x=500.5, y=0.0, face=-1, character=18), side=0)
    _, keys, printed = run(tmp_path, """
function main()
    print(front, back, u_front, d_front, u_back, d_back, dis, dis_x, dis_y, dis2, is_dir_front, my_dir, enemy_dir)
    key_on(d_back); yield()
    key_on(u_front)
    while true do yield() end
end""", 2, side=0, make=world)
    assert printed[0].split("\t") == ["3", "2", "13", "11", "12", "10", "200", "200", "40", "203", "true", "1", "-1"]
    assert keys == [(-1, 1, 0), (1, -1, 0)]


def test_cards_weather_and_costs(tmp_path):
    def world(seq):
        me = Fighter(x=800.0, face=-1, character=5, cards=(203, 12, 100, 65535, 65535))
        en = Fighter(x=480.0, character=18, cards=(214, 65535, 65535, 65535, 65535))
        w = {1: (21, 21, 0), 2: (2, 2, 500), 3: (11, 11, 500), 4: (18, 19, 900), 5: (18, 19, 600)}[seq]
        return frame(seq, me=me, en=en, weather=w[0], displayed_weather=w[1], weather_counter=w[2])
    _, _, printed = run(tmp_path, """
function main()
    while true do
        print(weather, weather2, weather_time, my_card, is_card_use, my_spell, enemy_spell,
              get_card_id(0, 0), get_card_id(0, 1), get_card_id(0, 3), get_card_id(1, 0), get_card_id(0, 9),
              get_card_cost(0, 0), get_card_cost2(0, 0), get_card_cost(0, 1), get_card_cost(0, 4))
        yield()
    end
end""", 5, make=world)
    rows = [p.split("\t") for p in printed]
    # no weather: Youmu's 203 costs 5 cards, three in hand -> not usable; Card 12 (Yoi-goshi) costs 0
    assert rows[0] == ["21", "21", "0", "203", "false", "1500", "500", "203", "12", "-1", "214", "-1",
                       "5", "5", "0", "-1"]
    assert rows[1][0] == "2" and rows[1][12:14] == ["5", "4"]             # cloudy: one card cheaper
    assert rows[2][3:8] == ["-1", "false", "0", "0", "-1"] and rows[2][12] == "-1"   # mountain vapour hides hands
    assert rows[3][:2] == ["19", "19"]            # aurora: the real effect is hidden while 1000 - delay <= counter
    assert rows[4][:2] == ["18", "19"]


def test_skill_levels_follow_card_use(tmp_path):
    hands = [(100, 104, 12, 65535, 65535), (100, 104, 12, 65535, 65535), (104, 12, 65535, 65535, 65535),
             (12, 65535, 65535, 65535, 65535), (12, 65535, 65535, 65535, 65535)]

    def world(seq):
        return frame(seq, me=Fighter(x=800.0, face=-1, character=5, cards=hands[seq - 1]))
    _, _, printed = run(tmp_path, """
function main()
    while true do
        print(get_skill_lv(0, 0), get_skill_lv(0, 4), get_skill_lv(0, 8), get_skill_lv(0, 1), get_skill_lv(1, 0),
              get_skill_lv(0, 14), get_special_data(0, 10), get_special_data(0, 3), get_special_data(0, 17))
        yield()
    end
end""", 5, make=world)
    rows = [p.split("\t") for p in printed]
    assert rows[0] == ["0", "-1", "-1", "0", "0", "-1", "-1", "0", "0"]    # defaults 0, alternatives -1
    assert rows[2][:3] == ["1", "-1", "-1"]                                  # card 100 used: skill 0 at level 1
    assert rows[3][:3] == ["-1", "1", "-1"]                                  # card 104 replaces it in that slot
    assert rows[4][:4] == ["-1", "1", "-1", "0"]


def test_frame_counter_and_hitstop_from_a_hit(tmp_path):
    table = FakeTable({(5, 300, 0, 2): dict(hit=(10, 12), block=(6, 8), attack=1),
                       (5, 300, 0, 1): dict(), (5, 300, 0, 0): dict(), (18, 0, 0, 0): dict(fflags=0x40)})
    me = [(300, 0, 0, 0), (300, 0, 0, 1), (300, 0, 1, 0), (300, 0, 2, 0)] + [(300, 0, 2, 0)] * 9 + [(300, 0, 2, 1)]
    en = [(0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 2), (52, 0, 0, 0)] + [(52, 0, 0, 0)] * 11 + [(52, 0, 0, 1)]

    def world(seq):
        a, e = me[min(seq - 1, len(me) - 1)], en[min(seq - 1, len(en) - 1)]
        hit = seq >= 4
        return frame(seq, me=Fighter(x=600.0, face=-1, character=5, action=a[0], sequence=a[1], pose=a[2], sub=a[3],
                                     hits=int(hit), damage=500 * hit),
                     en=Fighter(x=520.0, character=18, action=e[0], sequence=e[1], pose=e[2], sub=e[3],
                                hp=10000 - 500 * hit, limit=40 * hit))
    _, _, printed = run(tmp_path, """
function main()
    while true do
        print(battle_time, my_frame, enemy_frame, my_hitstop, enemy_hitstop, my_limit, my_correction,
              get_correction(0, 32), my_combo, my_dam)
        yield()
    end
end""", 16, make=world, frame_table=table)
    rows = [p.split("\t") for p in printed]
    assert [r[1] for r in rows[:4]] == ["0", "1", "2", "3"]
    assert rows[2][3:5] == ["0", "0"]
    assert rows[3][3:] == ["10", "12", "40", "32", "true", "1", "500"]     # the hit frame: both freeze, counter hit
    assert [r[3] for r in rows[3:14]] == ["10", "9", "8", "7", "6", "5", "4", "3", "2", "1", "0"]
    assert [r[1] for r in rows[3:14]] == ["3"] * 10 + ["4"]                # my_frame does not run during hitstop
    assert [r[4] for r in rows[12:16]] == ["3", "2", "1", "0"]
    assert rows[15][2] == "1"


class FakeTable:
    """A frame table with a handful of poses: {(char, action, sequence, pose): dict(hit=, block=, attack=, ...)}."""

    def __init__(self, poses):
        self.rows = {}
        for key, p in poses.items():
            row = [0] * 16
            row[sa.R_DURATION], row[sa.R_FFLAGS], row[sa.R_AFLAGS] = p.get("duration", 2), p.get("fflags", 0), \
                p.get("aflags", 0)
            row[sa.R_HIT_P], row[sa.R_HIT_E] = p.get("hit", (0, 0))
            row[sa.R_BLOCK_P], row[sa.R_BLOCK_E] = p.get("block", (0, 0))
            row[sa.R_OFFSET] = 2 * key[3]
            row[sa.R_NBOX] = 1 << 8 | p.get("attack", 0)
            self.rows[key] = tuple(row)

    def row(self, *key):
        return self.rows.get(key)

    def boxes(self, char, row):
        if row is None:
            return (), ()
        return ((-30, -150, 30, -1),), ((20, -110, 90, -60),) * (row[sa.R_NBOX] & 0xFF)


def test_flags_and_boxes_come_from_the_frame_table(tmp_path):
    table = FakeTable({(5, 303, 0, 0): dict(fflags=0x22, aflags=0x28005, attack=1),
                       (18, 4, 0, 0): dict(fflags=0x31)})

    def world(seq):
        return frame(seq, me=Fighter(x=600.0, y=10.0, face=-1, character=5, action=303),
                     en=Fighter(x=500.0, face=1, character=18, action=4))
    _, _, printed = run(tmp_path, """
function main()
    print(get_fflags(0, 2), get_fflags(0, 1), get_fflags(1, 32), get_aflags(0, 32768), get_aflags(0, 16384),
          get_aflags(1, 4), my_fflags, my_aflags, enemy_fflags, my_hitarea_n, my_attackarea_n, enemy_attackarea_n)
    print(get_hitarea(0, 0))
    print(get_attackarea(0, 0))
    print(get_hitarea(1, 0))
    print(get_hitarea(1, 1), get_attackarea(1, 0))
    while true do yield() end
end""", 1, make=world, frame_table=table)
    assert printed[0].split("\t") == ["true", "false", "true", "true", "false", "false", "34", "163845", "49",
                                      "1", "1", "0"]
    # facing left the box is mirrored; top/bottom are heights above the ground (y grows upwards for scripts)
    assert printed[1] == "570\t160\t630\t11"
    assert printed[2] == "510\t120\t580\t70"
    assert printed[3] == "470\t150\t530\t1"
    assert printed[4] == "nil\tnil"


def test_objects(tmp_path):
    def world(seq):
        objs = (Object(700.0 - 10 * seq, 100.0, 10.0, 0.0, 40.0, 20.0, 0, 1, 1, 0),      # theirs, has a box
                Object(300.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0, 1, 0, 0),                      # theirs, harmless
                Object(790.0, 60.0, 0.0, 0.0, 30.0, 30.0, 1, 1, 0, 0))                    # mine
        return frame(seq, objects=objs)
    _, _, printed = run(tmp_path, """
function main()
    for i = 1, 2 do
        print(obj_dis, obj_dis2, my_obj_n, enemy_obj_n)
        print(get_obj_data(1, 0))
        print(get_obj_attackarea(1, 0, 0))
        print(get_obj_attackarea(1, 1, 0), get_obj_data(1, 2))
        yield()
    end
    while true do yield() end
end""", 2, make=world)
    assert printed[0] == "110\t110\t1\t2"
    first, second = printed[1].split("\t"), printed[5].split("\t")
    assert first[1:3] == ["690", "100"] and first[5:8] == ["0", "10", "0"] and first[9] == "1"
    assert second[5] == "1" and second[8] == first[8]              # the same object one frame older
    assert printed[2] == "670\t110\t710\t90"
    assert printed[3] == "nil\tnil"


def test_data_delay(tmp_path):
    def world(seq):
        return frame(seq, en=Fighter(x=480.0, character=18, action=seq))
    _, _, printed = run(tmp_path, """
function main()
    print(enemy_act); yield()
    set_data_delay(2)
    for i = 1, 5 do print(enemy_act, data_delay); yield() end
end""", 6, make=world)
    assert printed == ["1", "2\t2", "0\t2", "0\t2", "3\t2", "4\t2"]


# ------------------------------------------------------------------------------------------ the real scripts
class Arena:
    """A crude stand-in for the game: both fighters walk according to keys, the opponent starts random actions
    that play through their real poses, objects come and go. Enough to drive the scripts through their branches."""

    def __init__(self, chars, side, seed, table):
        self.rng = random.Random(seed)
        self.chars, self.side, self.table = chars, side, table
        self.seq = 0
        self.x = [480.0, 800.0]
        self.y = [0.0, 0.0]
        self.hp = [10000, 10000]
        self.state = [(0, 0, 0, 0), (0, 0, 0, 0)]
        self.cards = [(65535,) * 5, (65535,) * 5]
        self.keys = [(0, 0, 0), (0, 0, 0)]
        self.objects = []
        self.wins = [0, 0]

    def _advance(self, i):
        action, seq, pose, sub = self.state[i]
        row = self.table.row(self.chars[i], action, seq, pose)
        if row is None or sub + 1 < row[sa.R_DURATION]:
            return (action, seq, pose, sub + 1) if row is not None and action else (action, seq, pose, (sub + 1) % 8)
        if not row[sa.R_LAST]:
            return action, seq, pose + 1, 0
        if self.table.row(self.chars[i], action, seq + 1, 0) is not None and action >= 50:
            return action, seq + 1, 0, 0
        return 0, 0, 0, 0

    def step(self, my_keys):
        r = self.rng
        self.seq += 1
        s = self.side
        self.keys[s] = my_keys
        if r.random() < 0.05:
            self.keys[1 - s] = (r.choice((-1, 0, 1)), r.choice((0, 0, 1)), r.choice((0, 0, 1, 2, 4, 8)))
        for i in (0, 1):
            self.state[i] = self._advance(i)
            if self.state[i][0] == 0:
                self.x[i] = min(max(self.x[i] + 4 * self.keys[i][0], 40.0), 1240.0)
                if r.random() < (0.04 if i != s else 0.01):
                    pool = (300, 301, 302, 303, 304, 306, 400, 401, 402, 410, 411, 500, 520, 540, 200, 201, 208,
                            150, 151, 50, 51, 71, 97, 98, 197, 198, 199, 4, 5, 10)
                    a = r.choice(pool)
                    if self.table.row(self.chars[i], a, 0, 0) is not None:
                        self.state[i] = (a, 0, 0, 0)
                        if 50 <= a < 150:
                            self.hp[i] = max(self.hp[i] - 400, 0)
            self.y[i] = 120.0 if self.state[i][0] in (208, 71) else 0.0
        if r.random() < 0.03 and len(self.objects) < 12:
            owner = r.choice((0, 1))
            self.objects.append([self.x[owner], r.choice((40.0, 100.0, 200.0)), r.choice((6.0, 12.0)), 0.0,
                                 r.choice((0.0, 24.0, 40.0)), 24.0, owner, 1 if self.x[owner] < self.x[1 - owner] else -1])
        for o in self.objects:
            o[0] += o[2] * o[7]
        self.objects = [o for o in self.objects if 0 < o[0] < 1280]
        if r.random() < 0.01:
            i = r.choice((0, 1))
            hand = [c for c in self.cards[i] if c != 65535]
            if len(hand) < 5:
                hand.append(r.choice((0, 12, 13, 18, 100, 102, 103, 108, 200, 201)))
            self.cards[i] = tuple(hand + [65535] * (5 - len(hand)))
        elif r.random() < 0.004:
            i = r.choice((0, 1))
            self.cards[i] = self.cards[i][1:] + (65535,)
        match_state = 2
        if min(self.hp) <= 0:
            self.wins[self.hp.index(max(self.hp))] += 1
            self.hp = [10000, 10000]
            match_state = 3
        face = [1 if self.x[0] <= self.x[1] else -1, -1 if self.x[0] <= self.x[1] else 1]
        players = tuple(
            Fighter(x=self.x[i], y=self.y[i], vx=4.0 * self.keys[i][0] * face[i], face=face[i], character=self.chars[i],
                    action=self.state[i][0], sequence=self.state[i][1], pose=self.state[i][2], sub=self.state[i][3],
                    hp=self.hp[i], spirit=r.choice((1000, 600, 150)), cards=self.cards[i], kx=self.keys[i][0],
                    ky=self.keys[i][1], buttons=self.keys[i][2])
            for i in (0, 1))
        objects = tuple(Object(o[0], o[1], o[2], o[3], o[4], o[5], o[6], 1, 1, 0) for o in self.objects)
        weather = (21, 21) if self.seq % 2000 < 1200 else (1 + self.seq // 2000 % 18,) * 2
        return Frame(self.seq, weather[0], players, objects, weather[1], self.seq % 1000, 5, 2, match_state,
                     sum(self.wins), self.wins[0] % 2, self.wins[1] % 2)


def play_synthetic(script, char, frames, seed=3, enemy=18, side=1):
    table = sa.FrameTable.shared() if HAVE_TABLE else sa._NoTable()
    chars = [enemy, enemy]
    chars[side] = char
    arena = Arena(chars, side, seed, table)
    ai = sa.ScriptAI(script, side, seed=seed)
    keys, pressed = (0, 0, 0), set()
    for _ in range(frames):
        keys = ai.step(arena.step(keys))
        pressed.add(keys)
    return ai, pressed


@pytest.mark.parametrize("name, char, enemy", [("05_youmu_main.ai", 5, 18), ("18_utsuho_main.ai", 18, 5)])
def test_target_scripts_run_on_synthetic_frames(name, char, enemy):
    ai, pressed = play_synthetic(SCRIPTS / name, char, 600, enemy=enemy)
    assert ai.frames == 600 and not ai.finished
    assert len(pressed) > 4                                     # it does send inputs
    for side in (0, 1):                                         # and plays either side
        assert play_synthetic(SCRIPTS / name, char, 150, seed=9, enemy=enemy, side=side)[0].frames == 150


MAIN_SCRIPTS = sorted(p.name for p in SCRIPTS.iterdir() if p.name[:2].isdigit() and p.suffix == ".ai")
# Scripts that are broken as shipped (the same Lua error stops them in the tool).
BROKEN_SCRIPTS = {"01_marisa_main_新版厨远A.ai": "pogi_line"}       # indexes a table that is defined nowhere


@pytest.mark.parametrize("name", MAIN_SCRIPTS)
def test_every_character_script_loads_and_runs(name):
    if name in BROKEN_SCRIPTS:
        with pytest.raises(sa.ScriptError, match=BROKEN_SCRIPTS[name]):
            play_synthetic(SCRIPTS / name, int(name[:2]), 3000, seed=1, enemy=(int(name[:2]) + 7) % 20)
        return
    ai, _ = play_synthetic(SCRIPTS / name, int(name[:2]), 300, seed=1, enemy=(int(name[:2]) + 7) % 20)
    assert ai.frames == 300 and not ai.finished


def test_launcher_script_dispatches_on_the_character():
    ai, _ = play_synthetic(SCRIPTS / "all_stand_by.ai", 5, 120)
    assert ai.frames == 120
    assert sa.default_script(5).name == "05_youmu_main.ai" and sa.default_script(9).name == "09_suica_main.ai"


@pytest.mark.skipif(not sa.BUNDLE_PATH.is_file(), reason="script archive not packed")
def test_packed_archive_is_the_same_scripts():
    bundle = sa.ScriptBundle.shared()
    # Looked up by what a script writes: the Shift-JIS bytes of a name, whatever the file is called on disk.
    guard = bundle.entry("対霊夢ガード.ai".encode("cp932"))
    assert guard is not None and bundle.entry("対霊夢ガード.ai") == guard
    assert bundle.entry(b"./DEF_CLC.LUA") == bundle.entry("def_clc.lua") and bundle.entry(b"missing.ai") is None
    assert bundle.entry(b"sub/def_clc.lua") is None and bundle.entry(b"../def_clc.lua") is None
    for name in ("05_youmu_main.ai", "def_clc.lua", "function_command.txt"):
        assert bundle.read(bundle.entry(name)) == (SCRIPTS / name).read_bytes()
    assert not sa.default_script(5).is_absolute()                   # a bare name: taken from the archive
    # A script run from the archive and from the folder presses the same keys (same seed, same frames).
    runs = []
    for script in ("18_utsuho_main.ai", SCRIPTS / "18_utsuho_main.ai"):
        table = sa.FrameTable.shared() if HAVE_TABLE else sa._NoTable()
        arena, ai, keys, sent = Arena([5, 18], 1, 4, table), sa.ScriptAI(script, 1, seed=4), (0, 0, 0), []
        for _ in range(400):
            keys = ai.step(arena.step(keys))
            sent.append(keys)
        runs.append(sent)
    assert runs[0] == runs[1] and len(set(runs[0])) > 3
    with pytest.raises(FileNotFoundError):
        sa.ScriptAI("no_such_script.ai", 1)


@pytest.mark.skipif(not HAVE_TABLE, reason="frame table not built")
def test_frame_table_lookup():
    table = sa.FrameTable.shared()
    stand = table.row(5, 0, 0, 0)
    assert stand[sa.R_FFLAGS] == 0x31 and stand[sa.R_DURATION] == 6 and stand[sa.R_LOOP] == 1
    jab = [table.row(5, 300, 0, p) for p in range(7)]
    hit = next(r for r in jab if r[sa.R_NBOX] & 0xFF)
    assert hit[sa.R_AFLAGS] == 0x24006 and (hit[sa.R_HIT_P], hit[sa.R_HIT_E]) == (10, 10)
    assert [r[sa.R_OFFSET] for r in jab[:4]] == [0, 2, 4, 6] and jab[-1][sa.R_LAST] == 1
    hurt, attack = table.boxes(5, hit)
    assert len(attack) >= 1 and len(hurt) >= 1 and attack[0][0] < attack[0][2]
    assert table.row(5, 9999, 0, 0) is None and table.row(18, 412, 0, 0) is not None


# ------------------------------------------------------------------------------------------------ predictor
def test_predictor_contract(tmp_path):
    (tmp_path / "p.ai").write_text("""
n = 0
function main()
    while true do
        n = n + 1
        key_reset()
        if n % 2 == 1 then key_on(d_back); key_on(ACT_BC) end
        yield()
    end
end""")
    predict = sa.make_script_predictor(tmp_path / "p.ai", 1)
    assert (predict.delay, predict.input_delay, predict.hold_durations, predict.interruptible) == (0, 0, (1,), False)
    action, state = predict(frame(1), 1, None)
    assert action == (3, 32, 0, 0)                       # P2 faces left: back is right, so numpad 3 + card use
    action, state2 = predict(frame(2), 1, state)
    assert action == (0, 0, 0, 0) and state2 is state
    action, state3 = predict(frame(3), 1, None)          # a round start: the same script goes on
    assert state3 is state and action == (3, 32, 0, 0)
    action, state4 = predict(frame(1), 1, state3)        # the frame counter restarted: a new match, a new script
    assert state4 is not state and action == (3, 32, 0, 0)
    assert predict.errors == []


def test_predictor_error_policies(tmp_path):
    (tmp_path / "bad.ai").write_text("function main() yield(); error('boom') end")
    with pytest.raises(sa.ScriptError, match="boom"):
        p = sa.make_script_predictor(tmp_path / "bad.ai", 1)
        s = p(frame(1), 1, None)[1]
        p(frame(2), 1, s)
    for policy in ("restart", "stop"):
        p = sa.make_script_predictor(tmp_path / "bad.ai", 1, on_error=policy)
        s = None
        for seq in range(1, 6):
            action, s = p(frame(seq), 1, s)
            assert action == (0, 0, 0, 0)
        assert len(p.errors) == (2 if policy == "restart" else 1) and "boom" in p.errors[0]


def test_default_script_is_picked_from_the_first_frame():
    predict = sa.make_script_predictor(None, 1)
    predict(frame(1), 1, None)
    assert predict.ai.script.name == "05_youmu_main.ai"
    assert sorted(sa.SCRIPT_DECKS) == [5, 15, 18] and all(len(d) == 20 for d in sa.SCRIPT_DECKS.values())
    assert len(sa._GLOBALS) == len(set(sa._GLOBALS))
    assert replace(frame(1), seq=2).seq == 2
