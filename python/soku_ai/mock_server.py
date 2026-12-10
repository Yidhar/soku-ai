"""Lock-step reference server; reset is a mock capability, never a game write."""
import socketserver
from .protocol import *

def mock_ext(t,x,keys):
    """The extension packet of mock tick t (what a game started with SOKU_BRIDGE_EXT=1 sends after the frame)."""
    me=ExtFighter(frame=t,image=7,hitstop=3 if keys&1 else 0,card_count=t//500%6,card_gauge=t%500,
        n_hurt=1,hurt=((x-20,-100,x+20,0),)+((0,0,0,0),)*4,skills=bytes([0,0,0,0]+[255]*12),
        key_valid=2,tail_len=24,keys=(0,0,t if keys&1 else 0,0,0,0,0,0))
    shot=ExtObject(id=0x1000,x=780+t,y=40,vx=-3,frame=t,image=3,action=800,direction=-1,n_attack=1,active=1,
        attack=((776+t,-44,784+t,-36),))
    return Ext(t,time=1000+t,stage=3,stage2=3,bgm=5,players=(me,ExtFighter(frame=t,tail_len=24)),
        objects=((),(shot,)),object_totals=(0,1))

class Handler(socketserver.BaseRequestHandler):
    ext=False   # ExtHandler: announce extension packets in the handshake and send one after every frame
    def handle(self):
        s=self.request
        s.sendall(packet(1,0,HELLO.pack(2|(EXT_FLAG if self.ext else 0),0,CAP)))
        t=0; x=320; hp=10000
        while True:
            try: k,seq,b=receive(s)
            except (EOFError,ConnectionError): return
            if k==4 and b==b'\x01':
                t=0; x=320; hp=10000; dx=dy=keys=0
            elif k==3 and seq==t:
                dx,dy,keys=INPUT.unpack(b)
                if dx not in (-1,0,1) or dy not in (-1,0,1) or keys>63: raise ValueError("keys")
                t+=1; x+=dx*4
                if keys&1: hp=max(0,hp-100)
            else: raise ValueError("unexpected command")
            p=Fighter(x=x,vx=dx*4,action=300 if keys&1 else 0,kx=dx,ky=dy,buttons=keys)
            q=Fighter(x=800+t,face=-1,hp=hp)
            o=Object(780+t,40,-3,0,8,8,1,1,1,0)
            try:
                s.sendall(encode(Frame(t,0,(p,q),(o,))))
                if self.ext:s.sendall(encode_ext(mock_ext(t,x,keys)))
            except ConnectionError:return
class ExtHandler(Handler):
    ext=True
class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address=True
    daemon_threads=True
if __name__=="__main__":
    with Server(("127.0.0.1",17023),Handler) as server: server.serve_forever()
