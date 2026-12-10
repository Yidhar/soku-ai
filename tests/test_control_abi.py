import subprocess
from pathlib import Path
from soku_ai.protocol import *
def test_python_control_messages_read_by_win32():
    seq=0x12345678
    wire=packet(1,seq,HELLO.pack(2,1,128))+packet(3,seq,INPUT.pack(-1,1,63))+packet(4,seq,CONTROL.pack(1))
    wire+=packet(5,seq,DUAL_INPUT.pack(-1,1,63,1,-1,17))
    exe=Path(__file__).resolve().parents[1]/"build/native/wire_fixture.exe"
    assert subprocess.check_output([str(exe),'dual'])==packet(5,seq,DUAL_INPUT.pack(-1,1,63,1,-1,17))
    subprocess.run([str(exe),"check"],input=wire,check=True)
    assert subprocess.run([str(exe),"check"],input=wire[:-1]).returncode!=0
