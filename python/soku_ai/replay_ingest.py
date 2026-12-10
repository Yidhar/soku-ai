"""One contiguous single-episode shard; labels are the NEXT frame's executed keys."""
import argparse,socket,time,tempfile,os
from pathlib import Path
import numpy as np
from . import protocol as w

def capture(path,n=65536,port=17023,elo=1500,side=0,*,metadata=None,
            timeout=30,deadline=None,connection=None):
    """Batch metadata enables strict full-match mode; never publish a partial replay."""
    full=metadata is not None
    path=Path(path)
    if not 2<=n<=65536:raise ValueError("2..65536 frames per shard")
    packets=[]; offsets=[0];last=None;rounds=[0];previous_round=None
    with (connection or socket.create_connection(("127.0.0.1",port),timeout)) as sock:
        sock.settimeout(timeout)
        try:mode,_=w.handshake(sock)
        except TimeoutError as ex:raise TimeoutError("no battle handshake (title/load/focus)") from ex
        if mode not in (0,2) or full and mode!=0:raise ValueError("telemetry_only required")
        if mode==2:sock.sendall(w.packet(4,0,b'\x01'))
        for i in range(n):
            if mode==2 and i:
                sock.sendall(w.packet(3,last,w.INPUT.pack((i%3)-1,0,i%4)))
            if deadline:
                remaining=deadline-time.monotonic()
                if remaining<=0:raise TimeoutError("match deadline")
                sock.settimeout(min(timeout,remaining))
            try:
                kind,seq,body=w.receive(sock)
                if kind!=2:raise ValueError("expected frame")
                f=w.decode(seq,body)
            except TimeoutError as ex:raise TimeoutError(f"no frame after seq={last}") from ex
            if full and i%1800==0:
                print(f"  seq={f.seq} round={f.current_round} score={f.p1_wins}:{f.p2_wins}",flush=True)
            if full:
                if f.scene_id!=5 or f.sub_mode!=2:raise ValueError("not a local replay")
                if i==0 and (f.seq!=1 or f.p1_wins or f.p2_wins):raise ValueError("missed replay start")
                if tuple(p.character for p in f.players)!=(metadata["p1_char"],metadata["p2_char"]):
                    raise ValueError("manifest/replay character mismatch")
            if last is not None and f.seq!=last+1:raise ValueError("capture gap")
            if previous_round is not None and previous_round!=f.current_round:rounds.append(i)
            previous_round=f.current_round
            b=w.packet(2,f.seq,body);packets.append(b);offsets.append(offsets[-1]+len(b));last=f.seq
            if max(f.p1_wins,f.p2_wins)>=2:break
        else:
            if full:raise TimeoutError("frame cap before match end")
    if full and (f.p1_wins,f.p2_wins)!=(metadata["p1_rounds"],metadata["p2_rounds"]):
        raise ValueError("final score disagrees with manifest")
    meta=metadata or dict(match_id=path.stem,p1_char=f.players[0].character,p2_char=f.players[1].character,
                          p1_elo=elo,p2_elo=elo,winner="unknown",source_rep="")
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as file:
        tmp=Path(file.name)
    try:
        with tmp.open("wb") as file:
            np.savez_compressed(file,wire=np.frombuffer(b"".join(packets),dtype="u1"),
                wire_version=w.VERSION, offsets=np.array(offsets,dtype="<u4"),round_offsets=np.array([*rounds,len(packets)],dtype="<u4"),elo=elo,side=side,**meta)
        os.link(tmp,path)  # atomic publication without overwriting a shard
    finally:tmp.unlink()
    return len(packets)

def metadata(path):
    with np.load(path,allow_pickle=False) as z:
        m={k:z[k].item() for k in z.files if k not in ("wire","offsets","round_offsets")}
        if 'wire_version' not in m:  # older shards did not store it separately
            m['wire_version']=w.HEADER.unpack_from(z['wire'])[1]
        return m
def load(path):
    with np.load(path,allow_pickle=False) as z:
        data=z["wire"].tobytes();off=z["offsets"]
        frames=[]
        for a,b in zip(off,off[1:]):
            payload=data[int(a):int(b)]
            m,v,k,n,s=w.HEADER.unpack_from(payload)
            if v!=w.VERSION:raise ValueError(f'{path}: wire v{v}, expected v{w.VERSION}; re-extract the original replay')
            if (m,v,k,n)!=(w.MAGIC,w.VERSION,2,len(payload)-16):raise ValueError("bad shard")
            frames.append(w.decode(s,payload[16:]))
        return frames,int(z["elo"]),int(z["side"])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("path");p.add_argument("--frames",type=int,default=65536)
    p.add_argument("--port",type=int,default=17023);p.add_argument("--elo",type=int,required=True)
    args=p.parse_args();capture(args.path,args.frames,args.port,args.elo)
