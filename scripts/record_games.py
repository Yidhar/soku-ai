"""Play headless BO3s with a checkpoint against Lunatic COM (or another checkpoint) and keep every true frame.

The training/validation pipeline only keeps aggregate metrics; this records the frames so questions
like "what was the agent doing when it got hit" can be answered. Output: one shard per match in the
replay wire format (readable with soku_ai.replay_ingest.load) plus index.jsonl.

  python scripts/record_games.py --checkpoint data/p10_v10_18_utsuho/best.pt --char 18 \
      --opponents 15,6,1,4,18,2 --worker 24 --out data/recorded/utsuho_ppo

With --opponent-checkpoint the second player is that model instead of the COM, e.g. the universal BC model
(human imitation), which then plays the characters given by --opponents.

With --opponent-script the second player is a th123_ai Lua script run in-process (soku_ai.script_ai), e.g.

  python scripts/record_games.py --checkpoint data/roster_models/char_18.pt --char 18 --opponents 5,5,5,5,5,5 \
      --opponent-script third_party/th123ai/script/05_youmu_main.ai --worker 25 --out data/recorded/scriptai_youmu

("auto" picks the tool's own script for each opponent character.)

--script-ext starts the game with the bridge's extension packets (SOKU_BRIDGE_EXT=1) and hands them to the script:
it then reads the game's real hitstop, frame counters, flags, boxes, card gauge, skill levels, timers and objects
instead of our estimates. The shards are the same either way; --save-ext additionally writes the packets of each
match to ext/<shard name> below the output directory (for scripts/script_ai_ext_compare.py).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from soku_ai import protocol as w  # noqa: E402
from soku_ai.env import HeadlessBattleEnv, side_ext  # noqa: E402
from soku_ai.policy import (  # noqa: E402
    InferenceSpec, checkpoint_character, checkpoint_delay, checkpoint_input_delay, make_predictor,
    opponent_temperature, read_inference_checkpoint,
)


def _v12_env(ck, prefix):
    """HeadlessBattleEnv keywords a v12 checkpoint plays under (hold lock, extension packets); {} below v12."""
    from soku_ai.model import checkpoint_feature_version, checkpoint_v12
    if checkpoint_feature_version(ck) >= 13:
        # v13: extension packets, no hold lock (it applies its own delay); a delay-8 model observes with its lag process
        from soku_ai.policy import checkpoint_delay_process
        proc = checkpoint_delay_process(ck)
        return {"ext": True, **({f"{prefix}_delay_process": proc} if proc else {})}
    v12 = checkpoint_v12(ck)
    if not v12:
        return {}
    kw = {f"{prefix}_combo_frame_control": True, f"{prefix}_hold_lock_px": v12["hold_lock_px"]} if v12.get("hold_lock", True) else {}
    if v12.get("ext"):
        kw["ext"] = True
    return kw


def _decide(predict, view, side, h, info, env):
    if getattr(predict, "feature_version", 0) >= 13:
        # v13 (predict_v13, the live predictor): the TRUE frame + its packet, and this side's observation-delay state
        # (env.Delay lag / fill), exactly what scripts/run_agent.py passes
        buf = env.buffers[side]
        return predict(info["critic"], side, h, ext=info.get("ext_now"),
                       pending=tuple(env.pending_keys(side)) if getattr(predict, "input_delay", 0) else None,
                       lag=buf.lag, ready=len(buf.history) > buf.lag)
    if getattr(predict, "feature_version", 0) >= 12:
        # The packet that goes with this side's delayed view (soku_ai.env.side_ext), not the newest one.
        return predict(view, side, h, ext=side_ext(info, side),
                       pending=env.pending_keys(side) if getattr(predict, "input_delay", 0) else None)
    return predict(view, side, h)


def play_models(ck, char, opp_ck, opp, worker, temperature, deck=None, opp_deck=None, netplay_like=None,
                combo_frame_control=False, opp_temperature=None):
    """Model vs model. The opponent samples the way pool opponents do in training (BC: 0.6, PPO: 1.0)."""
    spec, ospec = InferenceSpec.from_checkpoint(ck), InferenceSpec.from_checkpoint(opp_ck)
    predict = make_predictor(ck, temperature=temperature)
    opp_predict = make_predictor(opp_ck, temperature=opponent_temperature(opp_ck) if opp_temperature is None
                                 else opp_temperature)
    frames = []
    d1, d2 = checkpoint_delay(ck), checkpoint_delay(opp_ck)
    with HeadlessBattleEnv(
        "selfplay", worker=worker, p1_char=char, p2_char=opp, p1_deck=deck, p2_deck=opp_deck,
        # netplay_like=N: the checkpoint sees the current frame and its inputs take effect N frames later
        # (what the live agent gets online); the opponent keeps the training condition.
        # Otherwise every model plays under the condition stored in its checkpoint.
        delay=0 if netplay_like is not None else d1[0], delay_min=0 if netplay_like is not None else d1[1],
        p2_delay=d2[0], p2_delay_min=d2[1],
        p1_input_delay=netplay_like if netplay_like is not None else checkpoint_input_delay(ck),
        p2_input_delay=checkpoint_input_delay(opp_ck),
        p1_combo_frame_control=combo_frame_control or "p1_combo_frame_control" in _v12_env(ck, "p1"),
        p1_expose_opp_cards=spec.expose_opp_cards, p2_expose_opp_cards=ospec.expose_opp_cards,
        p1_hold_durations=spec.hold_durations, p2_hold_durations=ospec.hold_durations,
        p1_interruptible=spec.interruptible, p2_interruptible=ospec.interruptible,
        p1_v8_macro=spec.v8_mode, p2_v8_macro=ospec.v8_mode,
        **{k: v for k, v in {**_v12_env(ck, "p1"), **_v12_env(opp_ck, "p2")}.items()
           if k != "p1_combo_frame_control"},
    ) as env:
        views, info = env.reset()
        frames.append(info["critic"])
        h = oh = None
        while True:
            act, h = _decide(predict, views[0], 0, h, info, env)
            oact, oh = _decide(opp_predict, views[1], 1, oh, info, env)
            views, _, term, trunc, info = env.step((act, oact))
            frames.append(info["critic"])
            if info.get("true_round_start"):
                h = oh = None
            if term or trunc:
                break
    return frames


def play_script(ck, char, script, opp, worker, temperature, deck=None, opp_deck=None, netplay_like=None,
                combo_frame_control=False, script_input_delay=0, script_options=None, report=None,
                script_ext=False, ext_out=None):
    """Checkpoint (P1) vs a th123_ai Lua script (P2). The tool reads live game memory, so the script gets the
    true current frame (no observation delay) and its keys go to the game as they are, one frame of raw input
    per tick. Without an explicit deck the script plays the deck its author recommends, if we know it.
    script_ext: the game also sends its extension packets and the script reads the real values from them;
    ext_out: a list that receives those packets (one per frame), for --save-ext."""
    from soku_ai.script_ai import SCRIPT_DECKS, make_script_predictor
    if script != "auto" and not Path(script).is_file() and (ROOT / script).is_file():
        script = ROOT / script                                   # a path relative to this checkout
    spec = InferenceSpec.from_checkpoint(ck)
    predict = make_predictor(ck, temperature=temperature)
    script_predict = make_script_predictor(None if script == "auto" else script, 1, on_error="restart",
                                           **(script_options or {}))
    if opp_deck is None:
        opp_deck = SCRIPT_DECKS.get(opp)
    frames = []
    d1 = checkpoint_delay(ck)
    with HeadlessBattleEnv(
        "selfplay", worker=worker, p1_char=char, p2_char=opp, p1_deck=deck, p2_deck=opp_deck,
        delay=0 if netplay_like is not None else d1[0], delay_min=0 if netplay_like is not None else d1[1],
        p2_delay=0, p2_delay_min=0,
        p1_input_delay=netplay_like if netplay_like is not None else checkpoint_input_delay(ck),
        p2_input_delay=script_input_delay, p1_combo_frame_control=combo_frame_control or "p1_combo_frame_control" in _v12_env(ck, "p1"),
        p1_expose_opp_cards=spec.expose_opp_cards, p2_expose_opp_cards=True,
        p1_hold_durations=spec.hold_durations, p2_hold_durations=script_predict.hold_durations,
        p1_interruptible=spec.interruptible, p2_interruptible=False,
        p1_v8_macro=spec.v8_mode, p2_v8_macro=True, **(dict(ext=True) if script_ext else {}),
        **{k: v for k, v in _v12_env(ck, "p1").items() if k != "p1_combo_frame_control"},
    ) as env:
        views, info = env.reset()
        frames.append(info["critic"])
        h = oh = None
        while True:
            ext = info.get("ext_now")                            # the newest packet (None without packets)
            if ext_out is not None:
                ext_out.append(ext)
            act, h = _decide(predict, views[0], 0, h, info, env)
            # A v12 learner makes the game send extension packets; the script reads them only with --script-ext,
            # so that its stage number (and with it its reaction mode) stays as in every other evaluation.
            oact, oh = script_predict(info["critic"], 1, oh, ext if script_ext else None)
            views, _, term, trunc, info = env.step((act, oact))
            frames.append(info["critic"])
            if info.get("true_round_start"):
                h = None                                         # the script keeps running across rounds
            if term or trunc:
                break
        if ext_out is not None:
            ext_out.append(info.get("ext_now"))
    if report is not None:
        report.update(script=str(script_predict.ai.script.name), script_errors=len(script_predict.errors),
                      script_finished=bool(script_predict.ai.finished))
        if script_ext:
            report["script_ext_frames"] = script_predict.ext_frames
        if script_predict.errors:
            report["script_first_error"] = script_predict.errors[0][:2000]
    return frames


def play(ck, char, opp, worker, difficulty, temperature, deck=None, opp_deck=None):
    spec = InferenceSpec.from_checkpoint(ck)
    predict = make_predictor(ck, temperature=temperature)
    frames = []
    with HeadlessBattleEnv(
        "vscom", worker=worker, p1_char=char, p2_char=opp, difficulty=difficulty, p1_deck=deck, p2_deck=opp_deck,
        delay=checkpoint_delay(ck)[0] if _v12_env(ck, "p1") else 4, delay_min=checkpoint_delay(ck)[1] if _v12_env(ck, "p1") else 1,
        p1_expose_opp_cards=spec.expose_opp_cards,
        p1_hold_durations=spec.hold_durations, p1_interruptible=spec.interruptible, p1_v8_macro=spec.v8_mode,
        **_v12_env(ck, "p1"),
    ) as env:
        view, info = env.reset()
        frames.append(info["critic"])
        h = None
        while True:
            act, h = _decide(predict, view, 0, h, info, env)
            view, _, term, trunc, info = env.step(act)
            frames.append(info["critic"])
            if info.get("true_round_start"):
                h = None
            if term or trunc:
                break
    return frames


def save(frames, path, meta):
    packets = [w.encode(f) for f in frames]
    offsets = np.cumsum([0] + [len(p) for p in packets]).astype("<u4")
    np.savez_compressed(path, wire=np.frombuffer(b"".join(packets), dtype="u1"), wire_version=w.VERSION,
                        offsets=offsets, round_offsets=np.array([len(packets)], dtype="<u4"), elo=0, side=0, **meta)


def save_ext(packets, path):
    """The extension packets of one match (one per frame of the shard), as sent: wire + offsets like a shard."""
    raw = [w.encode_ext(e) for e in packets]
    offsets = np.cumsum([0] + [len(b) for b in raw]).astype("<u4")
    np.savez_compressed(path, wire=np.frombuffer(b"".join(raw), dtype="u1"), wire_version=w.VERSION, offsets=offsets)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--char", type=int, required=True)
    p.add_argument("--opponents", default="15,6,1,4,18,2")
    p.add_argument("--difficulty", type=int, default=3)
    p.add_argument("--worker", type=int, default=24)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--deck", type=int, choices=range(4), default=None, help="deck slot (0-3) the checkpoint plays")
    p.add_argument("--opponent-deck", type=int, choices=range(4), default=None, help="deck slot of the opponent")
    p.add_argument("--opponent-deck-pool", default=None,
                   help="the opponent plays a deck drawn from this pool (scripts/build_deck_pool.py) in every match; "
                        "the draw depends only on --deck-seed and the match number, so two runs get the same decks")
    p.add_argument("--deck-seed", type=int, default=1)
    p.add_argument("--blank-habits", action="store_true",
                   help="v11 ablation: every model sees the opponent-habit inputs as if nothing had been observed")
    p.add_argument("--netplay-like", type=int, default=None, metavar="N",
                   help="model-vs-model only: the checkpoint observes without delay and its inputs land N frames late")
    p.add_argument("--combo-frame-control", action="store_true",
                   help="model-vs-model only: decide every frame while the opponent is in hitstun or guard crush")
    p.add_argument("--opponent-checkpoint", default=None,
                   help="play against this model instead of the COM; a specialist must match --opponents")
    p.add_argument("--opponent-script", default=None, metavar="PATH",
                   help="play against this th123_ai Lua script instead of the COM (\"auto\": the tool's own script "
                        "for each character of --opponents)")
    p.add_argument("--script-input-delay", type=int, default=0, metavar="N",
                   help="--opponent-script only: the script's inputs land N frames late (the real tool: 0-1)")
    p.add_argument("--script-seed", type=int, default=None, help="--opponent-script only: seed of math.random")
    p.add_argument("--script-stage", type=int, default=None,
                   help="--opponent-script only: stage_number the script sees (10 switches several scripts to "
                        "their instant-reaction mode); default 0, with --script-ext the stage of the game")
    p.add_argument("--script-ext", action="store_true",
                   help="--opponent-script only: run the game with the bridge's extension packets and give the "
                        "script the real values (hitstop, flags, boxes, card gauge, skill levels, objects, ...)")
    p.add_argument("--save-ext", action="store_true",
                   help="--script-ext only: also write each match's extension packets to <out>/ext/<shard name>")
    p.add_argument("--script-no-buttons", type=int, default=0, metavar="MASK",
                   help="--opponent-script only: button bits that never reach the game (4 = C)")
    p.add_argument("--opponent-temperature", type=float, default=None,
                   help="--opponent-checkpoint only: sampling temperature of the opponent (default: its pool value, "
                        "BC 0.6 / PPO 1.0; the live agent plays every model at 1.0)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.opponent_script and a.opponent_checkpoint:
        p.error("--opponent-script and --opponent-checkpoint exclude each other")
    if (a.netplay_like is not None or a.combo_frame_control) and not (a.opponent_checkpoint or a.opponent_script):
        p.error("--netplay-like / --combo-frame-control need --opponent-checkpoint or --opponent-script")
    if a.script_ext and not a.opponent_script:
        p.error("--script-ext needs --opponent-script")
    if a.save_ext and not a.script_ext:
        p.error("--save-ext needs --script-ext")
    torch.set_num_threads(1)
    if a.blank_habits:
        from soku_ai import model as _model
        _real_habit_features = _model.habit_features
        _model.habit_features = lambda counts: _real_habit_features(_model._NO_HABIT)
    a.out.mkdir(parents=True, exist_ok=True)
    ck = read_inference_checkpoint(Path(a.checkpoint))
    opp_ck = read_inference_checkpoint(Path(a.opponent_checkpoint)) if a.opponent_checkpoint else None
    opp_char = checkpoint_character(opp_ck, default=None) if opp_ck else None
    if opp_char is not None and any(int(x) != opp_char for x in a.opponents.split(",")):
        p.error(f"--opponent-checkpoint plays character {opp_char}; --opponents must repeat that id")
    deck_pool = None
    if a.opponent_deck_pool:
        import random as _random
        from soku_ai.env import draw_pool_deck, load_deck_pool
        deck_pool = load_deck_pool(a.opponent_deck_pool)
    for k, opp in enumerate(int(x) for x in a.opponents.split(",")):
        if deck_pool is not None:
            a.opponent_deck = draw_pool_deck(deck_pool, opp, _random.Random(a.deck_seed * 100003 + k))
        report = {}
        for attempt in range(3):
            ext_packets = [] if a.save_ext else None
            try:
                if a.opponent_script:
                    seed = None if a.script_seed is None else a.script_seed + k
                    frames = play_script(ck, a.char, a.opponent_script, opp, a.worker, a.temperature, a.deck,
                                         a.opponent_deck, a.netplay_like, a.combo_frame_control,
                                         a.script_input_delay,
                                         dict(seed=seed, stage_number=a.script_stage,
                                              button_mask=a.script_no_buttons), report,
                                         script_ext=a.script_ext, ext_out=ext_packets)
                elif opp_ck is None:
                    frames = play(ck, a.char, opp, a.worker, a.difficulty, a.temperature, a.deck, a.opponent_deck)
                else:
                    frames = play_models(ck, a.char, opp_ck, opp, a.worker, a.temperature, a.deck, a.opponent_deck,
                                         a.netplay_like, a.combo_frame_control, a.opponent_temperature)
                break
            except Exception as exc:  # noqa: BLE001 - transient launch failures
                print(f"match {k} vs {opp} attempt {attempt + 1} failed: {exc!r}", flush=True)
        else:
            continue
        last = frames[-1]
        name = f"m{k:02d}_vs{opp}.npz"
        save(frames, a.out / name, dict(match_id=f"{a.out.name}_{k}", p1_char=a.char, p2_char=opp,
                                        p1_elo=0, p2_elo=0, winner="p1" if last.p1_wins > last.p2_wins else "p2",
                                        source_rep="", p1_rounds=last.p1_wins, p2_rounds=last.p2_wins))
        if a.save_ext:
            (a.out / "ext").mkdir(exist_ok=True)
            save_ext(ext_packets, a.out / "ext" / name)
        row = dict(shard=name, opp=opp, frames=len(frames), score=[last.p1_wins, last.p2_wins], **report)
        with (a.out / "index.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(row) + "\n")
        print(row, flush=True)


if __name__ == "__main__":
    main()
