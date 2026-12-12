# v13 netplay delays: analysis and proposal (delay-8, time-varying K and D)

Status: proposal only, 2026-12-12. Nothing below is implemented except the plumbing listed in section 7.
Inputs: the user's request (random delays up to 8, robust to jitter), the correction that delays change *within*
a match, and the giuroll findings (Hagb fork 0.6.18; source in the game-side agent's scratchpad, bridge
`cpp/soku_bridge/bridge.cpp`).

## 1. What v13 has today

| quantity | training (BC `bc_v13.py`, PPO `rollout.py`) | live (`run_agent` / `predict_v13`) | model input |
|---|---|---|---|
| observation lag L (opponent staleness) | `env.Delay` random walk 2..4 (target redrawn every 15-30 frames, +-1 per frame); BC: same walk per segment (`prepare_v8_segment`) | `Delay(4, min 2)` applied by python **on top of** the frame the bridge sends | none (implicit: the opponent block is from frame t-L, self from t) |
| own input delay K | BC: one K per window, {2: .5, 0: .4, 1: .05, 3: .05}; PPO: the checkpoint's fixed K | `input_delay` / `SOKU_V13_INPUT_DELAY` (0 live) | `pend` = K one-hot (4) + 3 slots x 15; GRU `extra[16+K]` |

Layout: `assemble_v13.K_MAX = 3`, `PEND_DIM = 4 + 3*15 = 49`, `model_v13.EXTRA = 32` of which 0-8 dir, 9-14
buttons, 15 ext flag, 16-19 K one-hot, **20-31 unused** (always 0 in training). Stems are
`AlignedLinear -> LayerNorm(out) -> SiLU`: LayerNorm is on the *output*, so new input columns with zero weights are
an exact no-op. The unused extra columns 20-31 are NOT zero-weight today (never-used inputs get no gradient but
AdamW decay only shrank them to ~0.7x init), so they must be zeroed explicitly when they are given a meaning.

## 2. What netplay actually does (giuroll report)

* **Speculative frames, depth D.** Python sees one frame per tick, the newest, and it is speculative: the last D
  frames were simulated with the opponent's last known input held. When the real input arrives giuroll rolls back
  and resimulates; python sees the corrected state as a jump. D is capped at about max_rollback (6-8) +
  max(d, od) - d, so with our d = 0 at most ~8; at the cap the game stalls. Distribution unknown (never logged).
* **Own delay d (= K).** Readable every frame (netobj+0x80). Set per match (default_delay, carried over) and changed
  only by the user's +/- (one step, immediate). +1: the clock stops one tick, one input is recorded without a new
  frame (our previous action is held one extra frame). -1: two frames are simulated in one tick, python misses one
  observation, no action is lost. Inputs during network stalls are OR-merged into the next frame.
* **Planned bridge block**: localDelay, specFrames, rollbackDepthThisTick, rollbacksThisTick,
  stallTicksSinceLastPacket, giurollPresent, isHost.

So the frequently varying quantity is D, not K; K changes rarely and by one step.

## 3. The mismatch, and how much it matters

Training shows "self at t, opponent (+ his objects) at t-L, L in 2..4, always true states". Online today the agent
shows "self and opponent from a speculative frame t (D frames of the opponent's input guessed), then python's own
Delay(4, min 2) on top". Consequences online, none of which training ever produced:

1. **Hidden opponent decisions = L + D**, not L: up to 4 + 8 = 12 frames with a bad connection.
2. **Wrong opponent states.** The lagged frame t-L that python stored was itself speculative when it arrived, and
   python never gets the corrected version (only the newest frame per tick is sent). So the opponent block can show
   a move he never made (held input) instead of the attack he actually started - not just old, *false*. In
   training the lagged opponent is always true.
3. **Own state jumps.** A rollback can put *me* into hitstun / guard several frames late (the hit came from an input
   that was being guessed). Training: my own state is always the true current one.
4. Geometry: speculative positions are extrapolated (consistent with my current frame); lagged positions are old.
   Information-wise both hide the opponent's last decisions, but they are different inputs - the model only knows
   the lagged form.

Item 2 is the serious one: the model was never taught to distrust the opponent block. Items 1 and 4 are covered if
the lag process covers the online staleness; item 3 is rare and short (only when the guessed input mattered).

## 4. Proposal

### 4.1 D: make online look like training (confirmed-frame view), not training like speculation

Faithful simulation of speculation in the headless env needs save / load state in the headless runtime (rewind D
frames, resimulate with the opponent's input held, show that, restore) - giuroll does it by tracking allocations.
That is a large C++ job and it costs (1 + D) game frames per tick. Not recommended as the first step.

Recommended instead: **the bridge delivers the last *confirmed* frame** (the newest frame whose inputs are all real,
newest - specFrames) next to the speculative one. The bridge already runs inside the game during resimulation, so it
can keep a small ring of per-frame snapshots (opponent fighter + his objects + his ext packet part) keyed by frame
number, overwritten when a frame is resimulated, and send the confirmed one each tick. Python then builds features
exactly like `env.Delay`: **self from the newest frame, opponent from the confirmed frame**, i.e. lag L = D, padded
to the training floor: `L_live = max(D, 2)` (the "never 0" rule). Items 1, 2, 4 disappear (the opponent block is
always true, staleness = D within training support); item 3 remains (own hitstun can appear up to D frames late).

Training then only has to cover the distribution of D:

* `env.Delay` gets a **netplay process** in addition to the random walk: confirmed time never goes backwards, so the
  lag can grow by at most +1 per tick (packets late: the confirmed frame stays) and can drop by any amount in one
  tick (a packet arrives: rollback, the confirmed frame jumps forward). Proposed generator per match:
  base level b ~ {2: .45, 3: .3, 4: .15, 5-6: .1}, per-frame jitter (+-1, staying >= 2), bursts with probability
  ~1/240 per frame: climb +1 per tick for 2-6 ticks (cap 8), then fall back to b in one jump. The current walk
  (2..4, +-1) stays available and is mixed in (e.g. 50 / 50 per segment) so nothing already learned goes out of
  distribution. Delay's history grows to 9 frames (`n = 8`). Parameters to be refit once the bridge logs real D.
* BC uses the same generator: `compute_delay_lags` -> `g_opp = t - L_t` per frame, monotone because L_{t+1} <= L_t + 1.
  Nothing else in the label pipeline changes (labels are on my own frames).

**Explicit input: yes.** L is known live (specFrames from the bridge, plus the padding) and in training, and it
matters (at L = 8 the opponent can be mid-way through an unseen move). Feed `extra[25] = L / 8` and
`extra[26] = [L > 4]` (outside the old range). Zero-initialised GRU input columns -> `final_calibrated_v2` stays
bit-exact. A "rolled back this tick" flag (rollbacksThisTick > 0) is worth *logging* live but not feeding yet:
training cannot produce it without real speculation, so its weights would stay untrained.

If the bridge change is not possible soon, the fallback is: pad python's lag to `L = D + max(2, ...)` using the
bridge's specFrames, accept item 2, and cover it in training with a cheap noise model ("with probability p the
opponent block is the held-input continuation of an older frame") - weaker; I would not do it unless the bridge
route fails.

### 4.2 K: time-varying with giuroll semantics, 0..8

* **Process (PPO env and BC windows):** per match K0 ~ {0: .35, 1: .1, 2: .25, 3: .1, 4: .08, 5: .05, 6: .03,
  7: .02, 8: .02}; within the match, a +-1 step with probability ~1/3600 per frame (about one per minute, clamped
  to 0..8), occasionally (p ~ .1 per change) a short run of 2-3 steps in the same direction (a user pressing +/-
  repeatedly). K is not the jittery quantity, so no per-frame noise.
* **Change semantics (giuroll):** +1 = repeat the last executed key one more frame and give the player an extra
  decision without a new frame; -1 = the env executes **two** frames in one step (the two oldest pending keys),
  the player misses one observation, nothing is dropped. `env.InputDelay.set_frames` already exists with pluggable
  queue semantics ("repeat_last" matches +1); -1 needs an env step that runs two frames ("double step") - a small
  `HeadlessBattleEnv.step` change, rewards summed over both frames.
* **BC labels when K changes inside a window:** with these semantics the *executed* frame index advances by exactly
  1 per decision tick in all cases (+1: observation repeats, K+1; -1: observation skips a frame, K-1; otherwise both
  +1). So with label frames u_i = u_0 + i (consecutive, unchanged targets: the K = 0 labels of u_i) the observation
  frame is t_i = u_i - K_i (non-decreasing; a repeat on +1, a skip on -1), pending slots = world keys at
  t_i+1 .. t_i+K_i, GRU extra prev key = key executed into t_i, `face[t_i]` for the ego target. Everything already
  indexes by arrays, so this is a per-window K array instead of a scalar - a contained `bc_v13.assemble_batch`
  change. Copycat spans keep blanking `pend` slots and keep the K one-hot.
* **Layout to K <= 8 with exact compatibility:** keep the 49 old `pend` columns where they are and append
  [K one-hot 4..8 (5), slots 3..7 (75)] -> `PEND_DIM = 129` (old columns, old order, new ones zero-weight in
  `s_pend`'s first linear: K <= 3 inputs give bit-identical stems). GRU extra K one-hot becomes `extra[16..24]`
  (columns 20-24 zeroed). With 4.1 that leaves 27-31 spare. Converter `widen_v13_delay(ck)` (config `v13.k_max = 8`,
  `v13.lag_feat = True`), `FLAT_LAYOUT` follows `_G` widths, LiveV13 / assemble / ppo_v13.gru_extra take K_MAX
  from the config. Test: widened `final_calibrated_v2` == original logits on the stored reference windows
  (`ref_logits_pre_v132.npz` style) for K <= 3, L <= 4.
* **Live:** K read every frame from netobj+0x80 (bridge block), D / specFrames for L. `predict_v13`'s pending queue
  must follow the same +1 / -1 semantics as the game (on -1 the two oldest decided keys execute together).

### 4.3 PPO alone or a BC fine-tune first?

**A short BC fine-tune first.** With zero-initialised columns the model starts exactly as today, so at K = 4..8 it
sees an all-zero old K one-hot (never seen) and only the 3 oldest pending keys, and at L = 5..8 an opponent older
than anything in its data. PPO would have to learn the 5-8 frame timing shift from sparse match rewards while the
KL anchor (the same BC model, equally clueless there) pulls it back to wrong outputs - slow at best. In BC the
targets for every K and L are exact (they are index shifts of the 87k-match corpus), so ~15-25k steps from
`final_calibrated_v2` at batch 512 with the new processes (mixed 50 / 50 with the old distribution to keep the old
range sharp), then the usual exact calibration, gives a new anchor `final_calibrated_v3` that both the PPO learner
and the KL anchor use. Order of magnitude 1-2 h on one Nebius GPU at the full run's step rate. Gate before PPO:
old-range metrics within noise of v2 (diag_v13 K0 / K2 NLL, card F1), monotone and sane degradation with K and L
(dir NLL per K 0..8 and per L 2..8).

PPO then trains with the same time-varying processes; the KL anchor is evaluated on the very same per-frame
features (it reads the actor column - already the case, see section 7).

## 5. What I need from the game side before implementing

1. Can the bridge ring-buffer resimulated frames and send the confirmed frame's opponent part each tick
   (4.1)? If yes: its packet layout. If no: the fallback in 4.1.
2. A live log of specFrames / rollback depth per tick over a few real matches (LAN, domestic, overseas) to fit
   the D process.
3. Confirmation of the +1 / -1 tick semantics from the bridge's point of view (does python get a tick with the
   same frame on +1; on -1 does the bridge send the second frame only).

## 6. Order of work (after approval)

1. Bridge: confirmed-frame block + K / D fields (game-side agent).
2. `env.Delay` netplay process, BC lag generator, explicit L input; `widen_v13_delay`; K_MAX 8 layout; per-window K
   arrays in BC; env double-step and K process; tests (exact-compat, label alignment vs a simulated giuroll queue on
   a real match, like tests/test_v13_bc.py does for fixed K).
3. BC fine-tune -> `final_calibrated_v3`, gate.
4. League PPO from v3 with the time-varying processes (the league code in this tree is independent of this).

## 7. Already in the tree (2026-12-12, no behaviour change)

* v13 players read K **every frame** from the env (`HeadlessBattleEnv.input_delay_now(side)` = the pending queue's
  current length; `ppo_v13.current_input_delay`): learner (rollout, bootstrap), V13Side opponents, evaluation. The
  KL anchor reads the learner's actor column, so it always sees the same per-frame K / pending keys.
* `env.InputDelay.frames` / `set_frames(k)` with pluggable grow / shrink semantics (nothing drives it yet).
* Per-BO3 K sampling (`--v13-input-delay-probs` of the league spec) was deliberately NOT implemented.
