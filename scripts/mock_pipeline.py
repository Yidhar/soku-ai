"""Reproducible CLI smoke, real loopback and real optimizer/checkpoint."""
from pathlib import Path
import os,subprocess,sys,threading,tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"python"))
from soku_ai.mock_server import Server,Handler
def main():
    data=ROOT/"data";data.mkdir(exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix="mock-",dir=data))
    env={**os.environ,"PYTHONPATH":str(ROOT/"python"),"OMP_NUM_THREADS":"1"}
    def run(*args):
        subprocess.run([sys.executable,*map(str,args)],env=env,check=True,cwd=ROOT)
    with Server(("127.0.0.1",0),Handler) as s:
        th=threading.Thread(target=s.serve_forever);th.start()
        try:
            port=s.server_address[1]
            run("scripts/smoke_telemetry.py","--port",port,"--every",1,"--frames",3)
            run("-m","soku_ai.replay_ingest",out/"frames.npz","--port",port,"--frames",32,"--elo",1600)
            run("-m","soku_ai.replay_ingest",out/"second.npz","--port",port,"--frames",24,"--elo",2100)
            run("-m","soku_ai.train_bc",out,"--character",0,"--epochs",1,"--out",out/"bc.pt")
            for policy in ("rule","bc"):
                run("scripts/run_agent.py","--policy",policy,"--checkpoint",out/"bc.pt","--port",port,"--frames",20)
        finally:s.shutdown();th.join()
    print("Synthetic artifacts:",out)
if __name__=="__main__":main()
