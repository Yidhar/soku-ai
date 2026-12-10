import subprocess
from pathlib import Path
from dataclasses import replace
import socket
import pytest
from soku_ai.protocol import *

@pytest.mark.parametrize("n",[0,1,64,128])
def test_msvc_to_python(n):
    exe=Path(__file__).resolve().parents[1]/"build/native/wire_fixture.exe"
    raw=subprocess.check_output([str(exe),str(n)])
    assert HEADER.unpack_from(raw)==(MAGIC,3,2,149+30*n,0xffffffff)
    f=decode(0xffffffff,raw[16:])
    assert f.players[0].x==-12.5 and f.players[0].face==-1
    assert (f.players[1].hp,f.players[1].cards[-1],f.players[1].kx,f.players[1].buttons)==(-32768,65535,-1,63)
    assert f.objects==tuple(Object(i,-1,2,-3,4,5,1,1,1,6,9) for i in range(n))
    assert encode(f)==raw
    assert (f.displayed_weather,f.weather_counter,f.scene_id,f.sub_mode,f.match_state,
            f.current_round,f.p1_wins,f.p2_wins)==(12,996,5,2,3,1,1,0)
    assert (f.players[0].graze_timer,f.players[1].graze_frame,f.players[1].hits,f.players[1].damage)==(7,1,5,1252)
    assert (f.players[0].max_spirit,f.players[0].spirit_regen_delay,f.players[1].time_with_broken_orb,f.players[1].ground_dash_count)==(800,117,293,2)
    if n==0:
        subprocess.run([str(exe),"check-frame"],input=encode(replace(f,seq=0x12345678)),check=True)

@pytest.mark.parametrize("raw",[
    HEADER.pack(0,1,1,4,0),HEADER.pack(MAGIC,1,1,4,0),HEADER.pack(MAGIC,VERSION,2,5000,0),
    HEADER.pack(MAGIC,VERSION,3,1,0)])
def test_bad_headers(raw):
    a,b=socket.socketpair()
    with a,b:
        a.sendall(raw)
        with pytest.raises(ValueError): receive(b)
def test_payload_count_and_limits():
    f=Frame(0,0,(Fighter(),Fighter()))
    with pytest.raises(ValueError):decode(0,bytes([0,0,129,0])+encode(f)[20:])
    with pytest.raises(ValueError):encode(replace(f,objects=(Object(0,0,0,0,0,0,0,1,0,0),)*129))
