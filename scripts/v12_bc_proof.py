"""Small imitation run of a v12 model on a few dozen replays (a proof that the v12 BC path trains, not a model).

  python scripts/v12_bc_proof.py --matches 50 --val-matches 8 --updates 300 --out data_v12/proof/bc_v12_small.pt \
      --init-from data/v10_bc_all.pt          # upgraded to v12 first; omit for a model from scratch

Picks matches of the universal train / validation split that have extension-corpus files, builds their
extension sidecar if missing, measures the validation loss, trains, measures again and saves a checkpoint the
live predictor, record_games.py and train_ppo load. Run from the project root (shard paths in the cache
manifest are relative to it); PYTHONPATH must point at this copy's python/.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from soku_ai import protocol as w  # noqa: E402
from soku_ai import train_bc as tb  # noqa: E402
from soku_ai.model import HOLD_DURATIONS_V8, SokuActorCritic, net_from_checkpoint  # noqa: E402
from soku_ai.model_v12 import upgrade_to_v12  # noqa: E402
from soku_ai.wire_cache import load_raw_cache  # noqa: E402
from soku_ai.wire_cache_v12 import ExtSidecar, build_ext_sidecar  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache-dir", default="data/cache/shards_v3_raw")
    p.add_argument("--ext-dir", default="data/ext_corpus_v1")
    p.add_argument("--sidecar", default=str(ROOT / "data_v12" / "cache" / "ext_v12"))
    p.add_argument("--matches", type=int, default=50)
    p.add_argument("--val-matches", type=int, default=8)
    p.add_argument("--updates", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--init-from")
    p.add_argument("--d", type=int, default=192)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rc = load_raw_cache(a.cache_dir)
    have = {q.stem for q in Path(a.ext_dir).glob("*.npz")}
    rows, val = tb.split("data/shards_v3", -1, 42, val_fraction=0.10, global_val_split=True, cache_dir=rc)
    rng = random.Random(a.seed)
    tr = [r for r in rows if Path(r[0]).stem in have]
    va = [r for r in val if Path(r[0]).stem in have]
    rng.shuffle(tr)
    rng.shuffle(va)
    tr, va = tr[:a.matches], va[:a.val_matches]
    stems = {Path(r[0]).stem for r in tr + va}
    t0 = time.perf_counter()
    rep = build_ext_sidecar(a.cache_dir, a.ext_dir, a.sidecar, workers=4, only=stems)
    print(json.dumps(dict(train_matches=len(tr), val_matches=len(va), sidecar_built=len(rep),
                          sidecar_s=round(time.perf_counter() - t0, 1))), flush=True)
    side = ExtSidecar(a.sidecar, rc)

    if a.init_from:
        ck = torch.load(a.init_from, map_location="cpu", weights_only=True)
        ck = upgrade_to_v12(ck, d=a.d)
        ck.pop("training", None)
        net = net_from_checkpoint(ck)
        net.load_state_dict(ck["model_state_dict"])
        cfg = dict(ck["config"])
    else:
        from soku_ai.model_v12 import new_v12_inputs
        v12cfg = dict(d_ext=64, input_delay=0, hold_lock_px=220.0, ext=True, **new_v12_inputs())
        net = SokuActorCritic(a.d, 12, v12=v12cfg)
        cfg = dict(wire_version=w.VERSION, feature_version=12, ego_dir=True, character=-1, d=a.d, delay=0,
                   delay_min=0, input_delay=0, hold_durations=list(HOLD_DURATIONS_V8), infer_elo=2000.0,
                   intent_loss_weights=[1.0] + [16.0] * 4 + [1.0] + [16.0] * 3,
                   v12=v12cfg)
    weights = torch.tensor(cfg["intent_loss_weights"], dtype=torch.float32)
    dev = torch.device("cpu")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)

    def run(rows_, opt_, updates, seed):
        return tb._run_epoch_v8_cached(rows_, net, dev, a.chunk, opt_, updates, None, seed, rc, False, weights, 0, 0,
                                       a.batch_size if opt_ is not None else 8, 0.3, 0.15, False,
                                       ext_sidecar=side)

    def val_loss():
        m = run(va, None, 60, 1)
        return {k: round(m[k], 4) for k in ("loss", "unweighted_loss", "change_loss", "direction_acc", "hold_nll")}

    log = dict(val_before=val_loss())
    print(json.dumps(log), flush=True)
    curve = []
    t0 = time.perf_counter()
    done = 0
    seed = a.seed
    while done < a.updates:
        n = min(a.log_every, a.updates - done)
        m = run(tr, opt, n, seed)
        seed += 1
        done += m["updates"]
        curve.append(dict(updates=done, loss=round(m["loss"], 4), unweighted=round(m["unweighted_loss"], 4),
                          s=round(time.perf_counter() - t0, 1)))
        print(json.dumps(curve[-1]), flush=True)
    log.update(train_curve=curve, val_after=val_loss(), seconds_per_update=round((time.perf_counter() - t0) / done, 3))
    print(json.dumps({k: log[k] for k in ("val_before", "val_after", "seconds_per_update")}), flush=True)
    cfg.update(proof_train_ids=sorted(Path(r[0]).stem for r in tr))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(config=cfg, model_state_dict=net.state_dict(), proof=log), a.out)
    Path(a.out).with_suffix(".json").write_text(json.dumps(log, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
