"""soku_ai.evalq: lease claim / steal / release and result merge, on an in-memory bucket."""
import json
import time

from soku_ai import evalq


class FakeGCS:
    def __init__(self):
        self.o, self.n = {}, 0

    def put(self, name, data, if_generation=None, ctype=None):
        cur = self.o.get(name)
        if if_generation is not None and (cur[1] if cur else 0) != if_generation:
            return None
        self.n += 1
        self.o[name] = (data, self.n)
        return self.n

    def put_json(self, name, obj, if_generation=None):
        return self.put(name, json.dumps(obj).encode(), if_generation)

    def get_json(self, name):
        v = self.o.get(name)
        return (json.loads(v[0]), v[1]) if v else (None, None)

    def list(self, prefix):
        return sorted(k for k in self.o if k.startswith(prefix))

    def delete(self, name):
        self.o.pop(name, None)

    def size(self, name):
        v = self.o.get(name)
        return len(v[0]) if v else None

    def upload(self, name, src):
        from pathlib import Path
        data = Path(src).read_bytes()
        if self.size(name) == len(data):
            return False
        self.put(name, data)
        return True


def test_claim_lease_steal_and_results():
    g = FakeGCS()
    pub = evalq.Queue(g, "league/evalq", "coord", lease_s=300)
    a = evalq.Queue(g, "league/evalq", "ws-a", lease_s=300)
    b = evalq.Queue(g, "league/evalq", "ws-b", lease_s=300)
    jobs = [[i, "neural", 18, "league:snapshots/x.pt", {"p1_char": 18}] for i in range(10)]
    chunks = [dict(ckpt="league:snapshots/m.pt", jobs=c, script_com=False, difficulty=3, seed=7 + i, local_only=False)
              for i, c in enumerate(evalq.chunk_jobs(jobs, 4))]
    chunks[2]["local_only"] = True
    pub.publish("B1", chunks)
    names = a.open_chunks()
    assert len(names) == 3
    ca = a.claim(names[0])
    assert ca and ca[0]["chunk"] == 0 and ca[0]["seed"] == 7
    assert b.claim(names[0]) is None                          # leased
    assert b.claim(names[2]) is None and "league/evalq/leases/B1/0002.json" not in g.o   # local_only: released
    assert pub.claim(names[2], accept_local_only=True)
    # an expired lease is stolen
    lease = names[0].replace("/jobs/", "/leases/")
    rec, gen = g.get_json(lease)
    g.o[lease] = (json.dumps(dict(rec, expires=time.time() - 1)).encode(), gen)
    cb = b.claim(names[0])
    assert cb and g.get_json(lease)[0]["owner"] == "ws-b"
    assert a.renew(lease, ca[1]) is None                      # the old owner lost it
    b.complete(cb[0], [{"index": 0, "target": "league:snapshots/x.pt"}], 1.0)
    assert names[0] not in a.open_chunks()
    res = pub.results("B1")
    assert list(res) == [0] and res[0]["owner"] == "ws-b" and res[0]["games"] == 1
    pub.drop("B1")
    assert not [k for k in g.o if "/B1/" in k]
