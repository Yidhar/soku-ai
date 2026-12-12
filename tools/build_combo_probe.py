"""Probe pack of human combo mid-frames for soku_ai.probe_v13 (the collapse monitor).

From the human corpus (data/replays/manifest.jsonl, data/shards_v3, data/ext_corpus_v1): for each character, frames
where that player is mid-combo (its combo counter >= 2 and the opponent in hit stun), at least 40 frames apart, from
as many matches as possible; each probe = the W frames up to it through LiveV13 (lag 3, K 0) packed like PPO rollouts.

  python tools/build_combo_probe.py --chars 18,5,0,1,6 --per-char 60 --out data/probes/combo_probe_v1.npz
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from soku_ai import assemble_v13 as A  # noqa: E402
from soku_ai import protocol as w  # noqa: E402
from soku_ai.live_v13 import LiveV13  # noqa: E402
from soku_ai.ppo_v13 import gru_extra, pack  # noqa: E402
from soku_ai.replay_ingest import load, metadata  # noqa: E402

DATA = Path("D:/thsoku/soku-ai/data")
LAG = 3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--chars", default="18,5,0,1,6")
    p.add_argument("--per-char", type=int, default=60)
    p.add_argument("--per-match", type=int, default=6)
    p.add_argument("--window", type=int, default=32)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", type=Path, default=DATA / "probes" / "combo_probe_v1.npz")
    a = p.parse_args()
    chars = [int(c) for c in a.chars.split(",")]
    man = [json.loads(l) for l in open(DATA / "replays" / "manifest.jsonl", encoding="utf8")]
    rng = random.Random(a.seed)
    rng.shuffle(man)
    flats, cs, ds, src = [], [], [], []
    have = {c: 0 for c in chars}
    for r in man:
        if all(have[c] >= a.per_char for c in chars):
            break
        sid = r["id"]
        s, e = DATA / "shards_v3" / f"{sid}.npz", DATA / "ext_corpus_v1" / f"{sid}.npz"
        if not (s.exists() and e.exists()):
            continue
        m = metadata(str(s))
        sides = [k for k, c in ((0, m["p1_char"]), (1, m["p2_char"])) if c in have and have[c] < a.per_char]
        if not sides:
            continue
        fr = load(str(s))[0]
        z = np.load(e)
        ext, off = z["ext"].tobytes(), z["offsets"]
        ex = [w.decode_ext(w.HEADER.unpack_from(ext[off[i]:off[i + 1]])[4], ext[off[i]:off[i + 1]][16:])
              for i in range(len(off) - 1)]
        for side in sides:
            c = (m["p1_char"], m["p2_char"])[side]
            lv, buf, last, got = LiveV13(), [], -10 ** 9, 0
            prev_state = None
            for t, (f, x) in enumerate(zip(fr, ex)):
                if f.match_state != 2:
                    lv.new_segment(); buf = []; prev_state = None
                    continue
                if prev_state is None:
                    lv.new_segment()
                prev_state = 2
                lv.push(f, x)
                xa = lv.features(side, LAG, 0, ())
                fa = pack(xa, gru_extra(f, side, xa["ext_ok"][0], 0, LAG))
                buf.append(fa[0])
                if len(buf) > a.window:
                    buf.pop(0)
                me, op = f.players[side], f.players[1 - side]
                if (len(buf) == a.window and me.hits >= 2 and 50 <= op.action < 150 and t - last >= 40
                        and t + 1 < len(fr)):
                    nxt = fr[t + 1].players[side]
                    d, _ = A.ego_key(nxt.kx, nxt.ky, nxt.buttons & 0xFF, me.face)
                    flats.append(np.stack(buf)); cs.append(c); ds.append(max(int(d), 0)); src.append(f"{sid}:{side}:{t}")
                    last, got = t, got + 1
                    have[c] += 1
                    if got >= a.per_match or have[c] >= a.per_char:
                        break
        print(json.dumps(have), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, flat=np.stack(flats).astype(np.float32), char=np.array(cs, np.int64),
                        dir=np.array(ds, np.int64), src=np.array(src), lag=LAG, window=a.window)
    print(json.dumps(dict(out=str(a.out), n=len(cs), per_char=have, mb=round(os.path.getsize(a.out) / 2 ** 20, 1))))


if __name__ == "__main__":
    main()
