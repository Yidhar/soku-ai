# v13 population league (design note, 2026-12-12)

User decisions: an AlphaStar-style persistent population instead of the spec's pulse exploiters, with one Main per
primary character. Code: `scripts/run_v13_league.py` (init / learner / coordinator / sync / plan),
`scripts/remote/league_vm.sh`, train_ppo / rollout additions listed below. Tests: `tests/test_v13_league.py`.

## 1. Learners

| learner | role | own characters | opponents / targets | style knobs (existing only) |
|---|---|---|---|---|
| main_utsuho | Main | 18 | pool, every character; v3 anchor quota 0.15; mirror opponents kept with p 0.25 | minimal_t125, KL .08 -> .03 |
| main_youmu | Main | 5 | same | same |
| main_universal | Main | the other 18 | same | same |
| mx_pressure | main exploiter | 5 6 10 11 17 | newest Utsuho + Youmu Main snapshots (each match draws one) | minimal_v1, KL .025 -> .015, ent .0005 |
| mx_zoning | main exploiter | 3 4 15 18 19 | same | minimal_t150, KL .025 -> .015, ent .0005 |
| mx_hybrid | main exploiter | 0 1 2 8 13 | same | minimal_t125, KL .025 -> .015, ent .001 |
| mx_special | main exploiter | 7 9 12 14 16 | same | minimal_v1, KL .02 -> .01, ent .001 |
| lx_1 | league exploiter | all 20 | the whole pool by PFSP; anchor quota 0.15 (was 0.05) | minimal_t125, KL .05 -> .03 (was .03 -> .015) |
| lx_2 | league exploiter | all 20 | same | minimal_v1, KL .03 -> .015, ent .001 |

Every learner: init and KL anchor `final_calibrated_v3.pt`, `--com-fraction 0`, delay-8 processes on (v3 is a
delay-8 model: lag process "mix", per-frame K process), `--batch-chunks 16`, learner threads 8 (a VM shared by two
learners: 4 each), `--auto-stop-mode collapse_only`, actors at nice 10, decks from the pro deck pool every match
(train passthrough `--deck-pool ... --pool-p1 1 --pool-p2 1`). No new reward terms.

### Character groups (pro corpus, 10 matches per character, `data/v13/league_design/char_styles.json`)

| group | characters | why (melee / bullet / skill starts per min, mean distance px, time > 400 px) |
|---|---|---|
| close-range pressure | Youmu 5, Remilia 6, Reisen 10, Aya 11, Meiling 17 | melee 20.5-22.1, bullets 8.5-12.2, distance 205-254, far 13-24 %; Aya / Youmu the fastest dashers (24.5 / 25.5) |
| zoning | Alice 3, Patchouli 4, Sanae 15, Utsuho 18, Suwako 19 | the farthest players (far 21-28 %, distance 252-297), melee 11.6-18.3, skills 3-8 (Patchouli 7.9, Sanae 6.0) |
| mobile hybrid | Reimu 0, Marisa 1, Sakuya 2, Yukari 8, Iku 13 | melee 16-22 and bullets 11.6-16 both high, airborne 47-59 % |
| special mechanics | Yuyuko 7, Suika 9, Komachi 12, Tenshi 14, Cirno 16 | mechanics the others do not have (ghosts / butterflies, mist / size, distance manipulation, keystones / weather, freezing); mixed numbers (Tenshi short-range low-melee, Yuyuko far low-bullet) |

The numbers come from action-range counts (300-399 melee, 400-499 bullets, 500-599 skills), which is a coarse proxy.
The split is a proposal for the exploiters' style diversity, not a measured optimum.

## 2. Pool, PFSP and rules

* Pool = v3 anchor + each Main's newest 8 milestones (older ones stay on disk and in the Elo table) + frozen
  exploiters. Nothing else: train_ppo refuses older models and the rule AIs for v13.
* PFSP per (opponent, opponent character), 70 % hard / 30 % even; a character-agnostic opponent plays any
  character, an opponent trained on a subset (`config.characters`: exploiter groups, the universal Main) plays only
  its characters, a specialist Main snapshot plays its own.
* Mirror guard: a single-character Main keeps an opponent fixed to its own character only with probability 0.25
  (`--mirror-keep`), so the specialist Mains cannot collapse into mirror matches.
* Main exploiter: checked after every block, 40 BO3 against its current targets; at >= 55 % it is frozen into the pool
  (`frozen/`) and restarted from v3 (`control/<name>.json` generation + 1). Targets follow the newest healthy
  Utsuho / Youmu Main snapshot.
* League exploiter: after every block, 40 BO3 against a sample of 8 pool entries; > 50 % -> frozen into the pool,
  no reset. A collapse (train_ppo exit 2) restarts it from v3.
* Main collapse (exit 2): rollback to its last published block, LR x0.5 and KL x1.5; two in a row -> that learner stops
  with an ALARM status (others continue).

## 3. Evaluation and promotion (coordinator)

Per new Main milestone (AUTO_EVAL):
* L1: 96 BO3 vs the anchor, its own 3 previous milestones, the other Mains' newest, the 8 newest frozen exploiters (K 0
  / 2 alternating, its own characters); Bradley-Terry Elo over all games (anchor 1500), per-character win rates.
* L2 (specialist Mains): scripted AI (5 / 15 / 18) and the legacy yardsticks at K 0 and K 2, Lunatic COM - evaluation
  only.
* L3: `tools/diag_v13.py` on the validation blocks (when given): dir NLL <= 1.15 x the anchor's, typhoon blanked rel
  <= -0.10.
* L4: collapse findings over the L1 games, overall and per character.
* Per-character best (`best/<char>.json`): no L4 (overall / that character), L3 ok, Elo above that character's best,
  L2 within 5 % of the best's. Characters 18 / 5 come from their specialists, the other 18 from the universal Main;
  the live roster picks `best/<char>.json`.
A milestone with L4 findings is marked unhealthy: not added to the pool, never a target or best.

## 4. Machines and shared state

Default placement (6 x c3-highcpu-88 spot, one region): vm1 main_utsuho + coordinator (8 evaluation game workers,
ids 100-107), vm2 main_youmu, vm3 main_universal, vm4 mx_pressure + mx_zoning, vm5 mx_hybrid + mx_special, vm6 lx_1 +
lx_2. `--vms 5` / `--vms 4` pack more learners per VM (see `PLACEMENTS`); any placement JSON can be given. Workers:
`--workers-per-vm` (default 40) split between the VM's learners (minus the coordinator's evaluation workers), disjoint
worker-id ranges (`train_ppo --worker-base`), ids < 128 (`env.MAX_WORKERS`).

Store (`/nfs/datas/league` on each VM, mirrored to `gs://<bucket>/league` in the same region by the host-side `sync`
loop): config.json, anchor/, pool.json, targets.json, coordinator.json, control/, eval/, best/, frozen/ (written by the
coordinator only), published/<learner>.json and snapshots/<learner>/ (written by that learner only). One writer per
file, rsync never deletes; a learner uses only pool / target files already present locally.

Preemption: the containers restart with the VM (`--restart unless-stopped`); a learner resumes its own latest.pt (its
generation / block counter is in `/data/work/<learner>/state.json`); the coordinator keeps its state in
coordinator.json (no milestone is evaluated twice).

## 5. Launch (after the user's OK for billable resources)

Quota note (2026-12-12): C3 vCPU quota in us-south1 is 200 per project (two projects known: <gcp-project-a>,
<gcp-project-b>), i.e. 2 x c3-highcpu-88 per project. Six VMs need a third project or a quota raise; with the two projects:
`--vms 4`.

```bash
# bucket (once), same region as the VMs
gcloud storage buckets create gs://soku-league-v13-as2 --project <P> --location us-south1
# VMs (per VM; spot, stop on preemption)
gcloud compute instances create soku-lg-vm1 --project <P> --zone us-south1-b --machine-type c3-highcpu-88 \
  --provisioning-model SPOT --instance-termination-action STOP --image-family ubuntu-2404-lts-amd64 \
  --image-project ubuntu-os-cloud --boot-disk-size 300GB --scopes storage-rw
# files: the gcp_setup.sh upload (data/gcp_files.txt) + this dev tree's python/ scripts/ tools/ + data/deck_pool_v1.json
#        + final_calibrated_v3.pt; docker installed (as for gcp_setup.sh)
# vm1 only, once: league config + anchor into the store (container paths: /soku-ai, /data/league)
docker run --rm -v /nfs/datas/soku-ai:/soku-ai -v /nfs/datas/league:/data/league soku-wine:local \
  python scripts/run_v13_league.py init --store /data/league --anchor /soku-ai/data/v13/final_calibrated_v3.pt \
  --vms 4 --data-root /soku-ai --workers-per-vm 40 --train-threads 8 -- \
  --deck-pool /soku-ai/data/deck_pool_v1.json --pool-p1 1 --pool-p2 1 --bf16 auto --hoist-critic-anchor \
  --standby-workers --async-sampling --critic-warmup 20
gcloud storage rsync -r /nfs/datas/league gs://soku-league-v13-as2/league
# every VM (vm1 .. vmN)
bash scripts/remote/league_vm.sh vm<k>          # bucket = run_v13_league.DEFAULT_REMOTE (gs://soku-league-v13-as2/league)
# status
python3 scripts/run_v13_league.py plan --store /nfs/datas/league
docker logs --tail 20 lg-coordinator; cat /nfs/datas/league/eval/events.json | tail
```

Note: `--standby-workers` doubles the worker ids a learner takes (2 x workers): with 40 workers per VM and two learners
the ids stay below 128 (0-39, 40-79); keep `--workers-per-vm` <= 48 with standby on.

## 6. Code changes for the population

* train_ppo: `--target` takes several snapshots (each match draws one), `--mirror-keep`, `--worker-base`,
  config `characters` of an all-character / subset learner; rollout: subset opponents play their characters, mirror
  thinning.
* run_v13_league.py: Store (local / bucket), Learner (block loop, publish, rollback / restart), Coordinator (pool,
  targets, control, AUTO_EVAL, per-character best, exploiter freezing), `sync` (host-side bucket mirror), `plan`.

## 7. Changes while running (2026-12-12)

* lx_1 collapsed (sustained TURTLE_COLLAPSE, 15 updates: guard_frame_share 0.39, passive 0.27) at u 289 and again showed
  TURTLE / KL_EXPLOSION alarms after its restart from v3: its KL schedule is now .05 -> .03 and its anchor quota 0.15
  (coordinator decision; machine-local `work/lx_1/overrides.json`). lx_2 unchanged. mx_zoning (minimal_t150, taken x1.5)
  also hit TURTLE_COLLAPSE at u 162 and restarted from v3; it gets the same treatment (KL .05 -> .03, anchor quota 0.15
  - for an exploiter: 15 % of its matches against the v3 anchor, the rest against its targets; train_ppo exploiter
  schedule + `--bc-anchor-frac`), keeping minimal_t150.
* Throughput (per-machine `work/<learner>/overrides.json`, read by every train_ppo invocation): one game per actor
  process with the fused traced decision and the lean critic (`actor_group 1`), the anchor prior computed by the workers
  (`worker_anchor`), Mains pinned to 12 physical cores with 12 learner threads (`learner_cores 12`).
* User decision (2026-12-12): the three Mains train with `--batch-chunks 32` (exploiters stay at 16), 12 learner threads,
  from their next block on (learner overrides); lr / epochs / KL unchanged. Watched over the first 2-3 blocks (KL,
  approx_kl, explained variance, entropy, collapse alarms, update time / fps); a Main whose KL or alarms jump goes back
  to 16.
* Policy (2026-12-12): an exploiter that collapses (train_ppo exit 2) restarts from v3 with KL .05 -> .03 and anchor
  quota 0.15 (`Learner.harden`, written to `work/<learner>/overrides.json`, read by every later block). Applied by hand
  to lx_1, mx_zoning and mx_pressure2 (TURTLE_COLLAPSE at u 289 / 162 / 191). Turtling so far: minimal_t150 2 of 2
  exploiters, minimal_t125 1 of 2 (lx_1), minimal_v1 0 of 3. mx_pressure2 was winning (2 of 3 BO3, +919 HP) while
  flagged: guarding a lot may be a real hole of the current Mains rather than a degenerate policy.
* User decision (2026-12-12, supersedes the main-exploiter part of the policy above): the main exploiters (mx_*) are
  exempt from TURTLE_COLLAPSE (`train_ppo --collapse-exempt TURTLE_COLLAPSE`; every other collapse rule stays) - a
  turtling exploiter that beats the Mains >= 55 % is frozen into the pool so the Mains learn to break guard. mx_zoning and
  mx_pressure2 are back on KL .025 -> .015 without an anchor quota (minimal_t150 kept); `Learner.harden` no longer
  hardens a main exploiter after a turtle collapse (league exploiters, and main exploiters after other collapses, still
  get KL .05 -> .03 + anchor quota 0.15). lx_1 keeps its hardened settings. The Mains and league exploiters keep the
  TURTLE rule.
* User decision (2026-12-12, supersedes the blanket TURTLE exemption above):
  * Rewards: every exploiter on `minimal_v1` except mx_hybrid (`minimal_t125`, kept for observation). No more t150. mx_zoning,
    mx_pressure2 (t150) and lx_1 (t125) restarted from v3 as a new run (learner overrides `reward_profile`, `gamma`).
  * Gamma: exploiters 0.997 (half-life ~3.8 s) - the three restarts at once, the others from their next run (collapse
    restart or freeze: `Learner.new_run_overrides` writes `gamma` into `work/<name>/overrides.json`). Mains stay 0.995;
    0.997 for everyone is a next-phase change.
  * Role-aware collapse rules (`train_ppo --collapse-role`, `telemetry.turtle_rule`; `--collapse-exempt` still works):
    Mains and league exploiters: TURTLE at guard rate > 0.30, passive > 0.45, or guard crushes per round > 0.80 pooled
    over the window (sum of crushes / max(5, sum of rounds) - one crushed round of one is not a collapse). Main
    exploiters stop only for passive > 0.50, KL_EXPLOSION, SPAM_COLLAPSE or HOLD_COLLAPSE; never for guarding. The
    coordinator's L4 check for Mains uses the same thresholds. A run whose collapse role changed drops the alarm history
    recorded under the old rules.
  * A main exploiter's collapse restart publishes its pre-collapse latest.pt as a milestone (`pre_collapse: true`), so
    the coordinator still checks it for freezing. mx_pressure (stopped at u238 by the old rule while winning, +2367 HP)
    was resumed from its pre-collapse latest.pt instead of v3.
* Coordinator passes (2026-12-12, coordinator request): one work item at a time in priority order - newest Main
  milestone per Main, then main exploiters whose training round win rate (published with each milestone: `train`,
  last 20 updates) is >= freeze_wr, then the other main exploiters, then league exploiters. pool.json + targets.json +
  coordinator.json + the event log are persisted (atomic replace) after every item, and a freeze writes the pool and
  state before the learner's control file. A pass stops starting new items after `pass_budget_s` (default 1800 s; at
  least one item per pass); the rest stays unseen for the next pass. At start-up `Coordinator.reconcile()` re-derives
  freezes a killed pass did not persist from `frozen/*.pt` and `control/*.json`. Measured: one 40-game exploiter check
  takes ~14 min on vm1's 24 evaluation workers (load ~60 / 88 cores), so a pass covers ~2 items.
* `kl` = inf rows (KL_EXPLOSION alarms on ~10-25 % of updates of every learner since ~u80): the anchor's intent
  probability underflows to 0 where the policy has mass, torch sets that KL term to a constant inf (no gradient, no
  effect on the update). The rollout alarm now judges the finite heads (dir + btn + hold) on such rows and raises the
  warning KL_INF_FRAMES instead.
* Exact KL (user fix, 2026-12-12; supersedes "no gradient, no effect" above, which was wrong): final_calibrated_v3
  gives intents 2/3/4/8 log-probs of -135..-145 on ~0.02-0.05 % of frames (intent 8 min -144.6); fp32 exp
  underflows below ~-104 and torch's categorical KL sets the term to inf - the gradient on that class then flips sign
  (the other classes still backprop through the softmax), pushing mass INTO intents the anchor forbids. Bernoulli:
  an anchor logit > +16.6 saturates the sigmoid, KL = inf, and `kl_b6 * m0` = inf * 0 = NaN. `policy.policy_stats` now
  uses `_cat_kl_ent` / `_bern_kl_ent` (log_softmax / logsigmoid, exact and finite at +-200) and masks with
  torch.where (`_keep`) instead of multiplication. Measured before the fix (ppo diagnostic `kl_inf_*`, first block):
  main_utsuho 2 underflow frames in 10 updates, class 8 (421), anchor log-prob min -106.3; mx_pressure 0 in 17.
  KL_INF_FRAMES (warning) and the finite-head alarm logic stay; they should not fire any more.
* Override KL is a base value (2026-12-12, coordinator decision after main_youmu's SPAM rollback): `train_ppo
  apply_overrides` multiplies `kl_coef` / `kl_final` from overrides.json by the learner's `kl_scale` (work/<name>/
  state.json, raised 1.5x per rollback), like the league's own KL arguments - a KL guard or hand override can no longer
  silently undo a rollback's hardening. main_youmu: guard base 0.05 x kl_scale 1.5 = 0.075 from its next block; lr
  stays halved (lr_scale 0.5). Its SPAM_COLLAPSE (u575) was the direction head: 5-update mean entropy_dir < 0.25
  (0.31 -> 0.22 over u556-574, total entropy ~3.5, top3 ~0.43) while the anchor KL was 0.60-0.73.
* Mains reward / gamma (user decision 2026-12-12): minimal_v1 (taken weight 1.0) and gamma 0.997 for every learner
  (config defaults; running Mains via overrides, continuing from their checkpoints) with 10 critic-only updates at the
  switch (`train_ppo --critic-rewarm 10 --critic-rewarm-tag ...`, once per tag; a rollback to a milestone from before
  the switch gets its own warm-up because the tag lives in the run state). L3 gate = absolute caps val_dir_nll <= 1.05,
  k2_dir_nll <= 1.10 (not a ratio to the anchor). Best selection: head-to-head mirror games vs the character's current
  best (20-game screen, 40 at >= 50 %, promote at >= 55 %), per character for the universal Main; a per-character L4
  finding blocks only with >= 20 rounds of that character; `control/reeval.json` queues re-evaluations (one per pass).

## 8. Evaluation speed-up (user plan, 2026-12-12)

* **Inference.** v13 sides of evaluation games decide through one traced + frozen graph per decision
  (`soku_ai.eval_fast`: `batched_actor_v13.BatchedStep`, no ar_heads). `HubDecider` batches the decisions of all game
  threads of a process per net, i.e. all P1s (the candidate) and all P2s (one rival). Uniforms come from a per-game,
  per-side generator `(seed + index) * 2 + side`, so batching never changes a game. Tests (`tests/test_eval_fast.py`):
  * on recorded live states, the frozen logits / GRU state equal the eager encode_actor + actor_step + ar_heads
    (probabilities within 2e-5), at T 1.0 and 0.6;
  * actions equal the eager logits' under the same uniforms, at any batch size and net mix;
  * the sampler matches `PPOAdapterV13.act` statistically;
  * every mode builds identical environments (K / delay processes, decks, ext, difficulty);
  * fused and hub replay identical games.
  `eval_worker_jobs(v13_infer="eager" | "fused" | "hub")`; eager stays the default of the function.
* **Resident evaluators.** `soku_ai.eval_service`: P processes × T game threads, one job per thread at a time.
  Checkpoints are loaded and traced once per process (LRU by path / size / mtime). `ChunkRunner` claims chunks in
  priority order and keeps ~1.5 × workers games queued. Used by `scripts/league_evaluator.py --mode resident` (the
  default) and by the coordinator's own eval workers.
  * T = 2: one process is GIL-bound at ~1 core.
  * Measured on the 7950X, 4 BO3 on 4 trees, CPU per frame including the games:
    * old chunk subprocess (eager) 16.7 ms;
    * fused 4×1 12.5 ms;
    * hub 2×2 9.7 ms;
    * hub 1×4 8.7 ms, but its wall time is 1.6× longer.
  * On the coordinator VM the python workers are at 85-100 % of a vCPU and the Wine games at 8-40 %, so python
    dominates there too.
* **Queue version 2** (`league/evalq2`). Chunks of 4 (originally 8, still the seed grouping) may mix L1 / script / legacy / COM jobs (per-job `script_com`,
  `difficulty`, `tag`) and carry `infer`. Batch ids start `p<priority>-`, so Mains are claimed first. Stale batches are
  purged at coordinator start. Old evaluators, which ignore per-job `script_com`, keep polling `evalq`.
* **Coordinator.** Every evaluation is a generator of requests (Games / Diag / Wait).
  * On a plain runner the tasks run one after the other, as before.
  * On the queue, a pass starts every queued milestone at once.
  * L1 + all L2 form one batch, split back by tag. The L3 diag runs alongside.
  * Barriers keep the serial semantics:
    * a Main's L1 is drawn after the previous Main's L1 result is in the pool (Elo rounds in order);
    * main exploiters wait for every Main's L1 (targets);
    * league exploiters wait for the main exploiters (freezes);
    * promotions of the same characters run in order.
  * Random draws are per task (seed | milestone), so a pipelined pass gives exactly the serial pass's pool, freezes,
    bests, Elo games and events (`test_pipelined_pass_keeps_the_serial_results`).
  * `add_entry` ignores a path already in the pool.
* **Legacy yardsticks.** They are copied to `store/legacy/` and uploaded to `league/legacy/`, so no chunk is
  `local_only`. They are evaluation only and never enter `pool.json`.
* **Sequential tests** (`soku_ai.seqtest`, config `seq_design`). Default `exact` is the 20 + 20 rule curtailed: it
  stops once the old decision can no longer change. P(pass) is identical at every p, with fewer games. Exact DP,
  confirmed by 50 000-run Monte Carlo, P(pass) / E[games]:

  | p | 0.40 | 0.45 | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 |
  |---|---|---|---|---|---|---|---|
  | 20 + 20 | .034 / 24.9 | .119 / 28.2 | .288 / 31.8 | .523 / 35.0 | .751 / 37.4 | .903 / 38.9 | .973 / 39.7 |
  | exact (default) | .034 / 22.8 | .119 / 26.5 | .288 / 30.2 | .523 / 33.0 | .751 / 34.2 | .903 / 33.9 | .973 / 32.5 |
  | eps005 (needs OK) | .038 / 20.0 | .123 / 23.7 | .292 / 27.2 | .525 / 29.0 | .749 / 28.5 | .900 / 25.8 | .971 / 22.0 |

  * No table with looks every 4 from 8 and max 40 is ≤ the old P(pass) at p ≤ .50 and ≥ it at p ≥ .60, except
    curtailment (exact DP local search). By Neyman-Pearson, 20 + 20 is within ~1 point of the best any ≤ 40-game test
    can do.
  * eps005 checks from 8 games: −24 % games, each P(pass) within 0.005 of the old rule.
  * Groups (characters) stop independently. The coordinator publishes at most 8 games beyond the ordered prefix per group, bounded by the next possible decision, and withdraws
    the rest once its test decided. Games are read in job-index order, never finishing order.
* **Frequency.**
  * main_universal plays the head-to-head only for gated characters whose L1 win rate went up (vs the L1 record of
    the character's best, else the learner's previous evaluation), plus a full sweep every `h2h_full_every` (3)
    evaluations.
  * Lunatic COM is a `l2_com_spot_games` (4) game spot check every `l2_com_every` (3) evaluations. `l2_com_every 1`
    with `l2_com_spot_games 12` restores the old L2.
