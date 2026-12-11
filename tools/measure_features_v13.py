"""Measure the v13 feature functions on human ext-corpus matches.

  PYTHONPATH=python python tools/measure_features_v13.py --corpus D:/thsoku/soku-ai/data/ext_corpus_v1 --matches 25

Per matched enemy object frame (each object seen from its opponent's side): share with several attack boxes,
with a rotated box, union-box centre offset from the anchor, vx sign agreement of own-facing vs owner-facing
conversion with the real x movement; with EXT_OBJ_V2 packets: how the live rule differs from v8's
(collision == 0); radar occupancy; fighter box overlaps."""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from soku_ai import protocol as w  # noqa: E402
from soku_ai.features_v13 import geometry as G, threat as T  # noqa: E402
from soku_ai.model import is_sentinel_object  # noqa: E402
from soku_ai.model_v12 import match_ext_objects  # noqa: E402
from soku_ai.replay_ingest import load  # noqa: E402
from soku_ai.wire_cache_v12 import ext_bodies  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="D:/thsoku/soku-ai/data/ext_corpus_v1")
    ap.add_argument("--shards", default="D:/thsoku/soku-ai/data/shards_v3")
    ap.add_argument("--matches", type=int, default=25)
    a = ap.parse_args()
    C = collections.Counter()
    offs = []
    for p in sorted(Path(a.corpus).glob("*.npz"))[:a.matches]:
        sh = Path(a.shards) / f"{p.stem}.npz"
        if not sh.is_file():
            continue
        frames = load(str(sh))[0]
        bodies = ext_bodies(p)
        if len(bodies) != len(frames):
            continue
        prev = {}
        for f, b in zip(frames, bodies):
            try:
                e = w.decode_ext(f.seq, b)
            except ValueError:
                continue
            v2 = G.ext_v2(e)
            C["frames"] += 1
            objs = [o for o in f.objects if not is_sentinel_object(o)]
            cur = {}
            raws, xs, mes, egos, owns, grz = [], [], [], [], [], []
            for o, eo in zip(objs, match_ext_objects(objs, e)):
                if eo is None:
                    continue
                cur[eo.id] = o.x
                raw = G.object_geo_raw(eo, v2)
                viewer = f.players[1 - o.owner]
                ego = 1.0 if viewer.face >= 0 else -1.0
                raws.append(raw); xs.append((o.x, o.y, o.vx, o.vy)); mes.append((viewer.x, viewer.y, viewer.vx, viewer.vy))
                egos.append(ego); owns.append(False); grz.append(bool(o.graze))
                if eo.n_attack > 0:
                    C["boxed"] += 1
                    C["multi"] += eo.n_attack > 1
                    C["rot"] += eo.attack_rot != 0
                    C["v8_dead_but_boxed"] += o.collision != 0
                    cx, cy = 0.5 * (raw[0] + raw[2]), -0.5 * (raw[1] + raw[3])
                    offs.append(np.hypot(cx - o.x, cy - o.y))
                if eo.id in prev and o.vx != 0 and abs(o.x - prev[eo.id]) > 0.5:
                    real = 1 if o.x > prev[eo.id] else -1
                    C["moving"] += 1
                    C["vx_dir_ok"] += (1 if o.vx * eo.direction > 0 else -1) == real
                    C["vx_owner_ok"] += (1 if o.vx * f.players[o.owner].face > 0 else -1) == real
            prev = cur
            if not raws:
                continue
            raws = np.array(raws)
            live = T.live_threat(raws, owns)
            boxed = raws[:, 7] > 0
            C["live"] += int(live.sum())
            if v2:
                C["v2_boxed"] += int(boxed.sum())
                C["v2_boxed_not_live"] += int((boxed & ~live).sum())
                C["v2_live_after_contact"] += int((live & (raws[:, 8] > 0)).sum())
            geo = G.object_geometry(raws, xs, mes, egos)
            C["live_inside"] += int((live & (geo[:, 5] <= 0)).sum())
            C["live_eta30"] += int((live & (geo[:, 9] <= 30)).sum())
        for s in (0, 1):
            pass
    o = np.array(offs) if offs else np.zeros(1)
    n = max(C["boxed"], 1)
    out = dict(
        frames=C["frames"], boxed_object_frames=C["boxed"],
        multi_box_share=round(C["multi"] / n, 4), rotated_share=round(C["rot"] / n, 4),
        v8_collision_nonzero_while_boxed=round(C["v8_dead_but_boxed"] / n, 4),
        centre_offset_px=dict(over50=round(float((o > 50).mean()), 4), over100=round(float((o > 100).mean()), 4),
                              over200=round(float((o > 200).mean()), 4), p90=round(float(np.percentile(o, 90)), 1),
                              p99=round(float(np.percentile(o, 99)), 1)),
        vx_sign=dict(moving=C["moving"], own_facing=round(C["vx_dir_ok"] / max(C["moving"], 1), 4),
                     owner_facing=round(C["vx_owner_ok"] / max(C["moving"], 1), 4)),
        live=C["live"], live_inside_box=C["live_inside"], live_eta_le_30f=C["live_eta30"],
    )
    if C["v2_boxed"]:
        out["v2"] = dict(boxed=C["v2_boxed"], boxed_not_live=round(C["v2_boxed_not_live"] / C["v2_boxed"], 4),
                         live_after_contact=round(C["v2_live_after_contact"] / C["v2_boxed"], 4))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
