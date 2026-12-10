"""Offline PE32 minidump triage for an owned replay worker (stack candidates, not an unwind)."""
import argparse
from pathlib import Path
import struct

def inspect(path):
    b=path.read_bytes()
    def u32(off):return struct.unpack_from("<I",b,off)[0]
    def u64(off):return struct.unpack_from("<Q",b,off)[0]
    if b[:4]!=b"MDMP":raise ValueError("not a minidump")
    directory=u32(12)
    streams={u32(p):u32(p+8) for p in range(directory,directory+12*u32(8),12)}
    mod=streams[4];modules=[]
    for i in range(u32(mod)):
        p=mod+4+i*108
        s=u32(p+20);name=Path(b[s+4:s+4+u32(s)].decode("utf-16-le")).name
        modules.append((u64(p),u32(p+8),name))
    def location(v):
        return next((f"{n}+0x{v-a:x}" for a,l,n in modules if a<=v<a+l),None)
    exc=streams[6]
    code=u32(exc+8);addr=u64(exc+24);ctx=u32(exc+164)
    regs=struct.unpack_from("<12I",b,ctx+156)
    print(f"{path.name}: exception={code:08X} address={addr:08X} {location(addr)}, params:",
          [hex(u64(exc+40+8*i)) for i in range(min(u32(exc+32),15))])
    print("regs",dict(zip("edi esi ebx edx ecx eax ebp eip cs flags esp ss".split(),map(hex,regs))))
    print("game modules",[(hex(a),n) for a,l,n in modules if any(x in n.lower() for x in ("soku","d3d","meiling","memorypatch"))])
    threads=streams[3]
    for i in range(u32(threads)):
        p=threads+4+i*48
        if u32(p)!=u32(exc):continue
        stack=u64(p+24);size=u32(p+32);data=u32(p+36)
        start=max(0,regs[10]-stack)
        for j in range(start,min(start+512,size-3),4):
            v=u32(data+j);loc=location(v)
            if loc:print(f"  esp+{j-start:03x}: {v:08x} {loc}")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("dump",type=Path)
    inspect(p.parse_args().dump)
