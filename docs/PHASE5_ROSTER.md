# Phase 5 Report: Multi-Character Auto-Router & Grandmaster Roster (Route 1)

## 1. Architecture & Delivery Summary

Phase 5 implements **Route 1 (Per-Character Specialists + Automatic Live Character Router + Universal Fallback)** across *Touhou 12.3: Hisoutensoku*:

- **Why per-character specialists + router**: Hisoutensoku's 20 characters have incompatible `action_id` semantics and fundamentally distinct movement/danmaku kits (vampire high-speed dash/flight, elemental spell walls, gap traps, lasers, sword rushdown). Each `d=64` specialist is only **~870 KB**, executes in **~0.45 ms/frame** on single-threaded CPU, trains at **~900–1,000 FPS** on 10 headless workers with zero cross-character gradient interference, and hot-switches seamlessly in live GUI play.
- **Auto-Router (`b7c698b`)**:
  - Added [`python/soku_ai/router.py`](../python/soku_ai/router.py) (`CHARACTER_NAMES`, `RosterRouter`, `write_manifest`) and shared predictor factory in [`python/soku_ai/policy.py`](../python/soku_ai/policy.py).
  - Upgraded [`scripts/run_agent.py`](../scripts/run_agent.py) with `--model-dir`, `--loop` (reusing the persistent GUI TCP connection across consecutive BO3s per `cpp/soku_bridge/bridge.cpp`, reconnecting automatically on disconnect, resetting `Delay`/`Macro`/`h`/`Detector` whenever the fighter changes), and per-model optimal temperature resolution (`1.0 / 1.0` for PPO specialists, `0.6 / 1.0` for BC fallback, manifest or CLI override).
  - Added 14 unit & mock-server integration tests in [`tests/test_phase5_router.py`](../tests/test_phase5_router.py) (total test suite: **95 passed**).
- **Reliability fixes**:
  - `5d97f60` (`python/soku_ai/env.py`): unlink stale SokuModLoader `currentModule.txt` before headless worker boot so a prior kill can never trigger a hidden crash-recovery modal dialog.
  - `d04714c` (`python/soku_ai/evaluation.py`): account for simultaneous Double KO win-counter increments in `eval_worker`'s round/score consistency check.

## 2. Deployed Roster Bundle (`data/roster_models/`)

All models were independently evaluated on **All-20 Lunatic COM (`difficulty=3`, `opponents=0..19`, `--use-macro`, `T=1.0/1.0`, `seed=999`)**, except `fallback.pt` which uses `T=0.6/1.0` BC sampling.

| Char ID | Character | Checkpoint | Tier | Independent All-20 Lunatic (`seed=999`) | Round Win Rate | Avg HP Diff | Peak Val (All-20) | Move H / Top-3 | Avg Combo | Graze-Counter |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | **Reimu** (博丽灵梦) | `char_0.pt` | **Grandmaster** | **39/40 (97.5%)** | 79/88 (89.8%) | `+3,022` | 20/20 (100%) ×3 | `3.89 / 50.8%` | — | `7.96%` |
| `6` | **Remilia** (蕾米莉亚) | `char_6.pt` | **Grandmaster** | **19/20 (95.0%)** | 39/48 (81.2%) | `+3,154` | **20/20 (100%)** | `2.49 / 85.4%` | `905` | **`14.94%`** |
| `4` | **Patchouli** (帕秋莉) | `char_4.pt` | **Grandmaster** | **18/20 (90.0%)** | 37/43 (86.0%) | **`+4,202`** | 19/20 (95.0%) | `3.45 / 61.9%` | `781` | `2.13%` |
| `8` | **Yukari** (八云紫) | `char_8.pt` | **Grandmaster** | **17/20 (85.0%)** | 35/44 (79.5%) | `+3,208` | 18/20 (90.0%) | `3.29 / 61.7%` | `748` | `4.36%` |
| `1` | **Marisa** (雾雨魔理沙) | `char_1.pt` | **Grandmaster** | **17/20 (85.0%)** | 35/49 (71.4%) | `+1,930` | 15/20 (75.0%) | `3.31 / 65.2%` | `894` | `2.86%` |
| `2` | **Sakuya** (十六夜咲夜) | `char_2.pt` | **Master** | **14/20 (70.0%)** | 29/46 (63.0%) | `+500` | 15/20 (75.0%) | `3.47 / 56.8%` | `587` | `2.43%` |
| `15` | **Sanae** (东风谷早苗) | `char_15.pt` | **Specialist** | **13/20 (65.0%)** | 29/45 (64.4%) | `+1,217` | **16/20 (80.0%)** | `4.26 / 44.3%` | `783` | `1.17%` |
| `13` | **Iku** (永江衣玖) | `char_13.pt` | **Specialist** | **10/20 (50.0%)** | 23/48 (47.9%) | `-811` | 8/20 (40.0%) | `4.41 / 37.7%` | **`1,061`** | `2.52%` |
| `5` | **Youmu** (魂魄妖梦) | `char_5.pt` | **Specialist** | **3/20 (15.0%)** | 9/45 (20.0%) | `-2,655` | 4/20 (20.0%) | `3.50 / 54.7%` | `631` | `1.27%` |
| *any* | **All-20 Fallback** | `fallback.pt` | `bc_universal` | `1/20 (5.0%)` on Youmu | 3/42 (7.1%) | `-4,723` | — | `3.95` | — | — |

> Every specialist in `data/roster_models/` (including `char_5.pt` vs `fallback.pt`: 15% vs 5% and +2,068 HP improvement on Youmu) outperforms the universal BC fallback. All remaining 11 uncovered characters seamlessly fall back to `fallback.pt` (`roster_bc_v3.pt`, `T=0.6/1.0`).

## 3. Five-Grandmaster Cross-Character Neural Round-Robin (60 BO3 Matches)

All 5 Grandmasters (`Reimu`, `Remilia`, `Patchouli`, `Yukari`, `Marisa`) competed in a real headless lockstep selfplay Round-Robin (**10 unordered pairs × 6 BO3 = 60 BO3 matches / 286 rounds**, `T=1.0/1.0`, `--use-macro`, completed in `272.6s`; raw log in `data/phase5_grandmaster_round_robin.json`):

| Rank | Fighter | BO3 Record | BO3 Win% | Rounds | Avg HP Diff | vs Remilia | vs Patchouli | vs Reimu | vs Yukari | vs Marisa |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **Remilia (`6`)** | **22–2** | **91.7%** | 45/55 (81.8%) | **`+2,629`** | — | **5:1** | **6:0** | **5:1** | **6:0** |
| **#2** | **Patchouli (`4`)** | **16–8** | **66.7%** | 36/58 (62.1%) | `+973` | 1:5 | — | **4:2** | **5:1** | **6:0** |
| **#3** | **Reimu (`0`)** | **9–15** | **37.5%** | 25/60 (41.7%) | `-582` | 0:6 | 2:4 | — | **5:1** | 2:4 |
| **#4** | **Yukari (`8`)** | **8–16** | **33.3%** | 20/56 (35.7%) | `-1,617` | 1:5 | 1:5 | 1:5 | — | **5:1** |
| **#5** | **Marisa (`1`)** | **5–19** | **20.8%** | 17/57 (29.8%) | `-1,403` | 0:6 | 0:6 | **4:2** | 1:5 | — |

Key takeaway: **Remilia (`6`)**, trained in Wave 4's 8-character neural league against all 4 other Grandmasters, swept the PvP Round-Robin at **22–2 (91.7%)**, while **Reimu / Marisa / Yukari** formed a genuine matchup triangle (`Marisa 4:2 Reimu`, `Reimu 5:1 Yukari`, `Yukari 5:1 Marisa`).

## 4. Key RL Findings from Multi-Archetype Training

1. **Archetype-matched reward shaping (`master` vs `grandmaster`)**: `grandmaster` (`taken_weight=2.0`) excels for danmaku zoners and already-dominant all-rounders (`Reimu 97.5%`, `Patchouli 90%`, `Yukari 85%`), but over-penalizes close-range hit-trading on rushdown characters (`Marisa`, `Sakuya`, `Remilia`). Switching rushdown characters to `master` (`taken_weight=1.45`) with pure `vscom` followed by `80% All-20 COM + 20% 8-Boss Neural League` unlocked **Marisa 85%**, **Remilia 95% (20/20 peak, 22–2 PvP)**, **Sakuya 70%**, and **Sanae 65% (80% peak)**.
2. **KL release schedule**: Keeping `kl_coef` too tight (`0.0012`) on high-entropy multi-replay BC priors (`Iku`, 42 sides) suppressed direction sharpening (`ed=1.26`). Releasing KL to `0.0002 → 0.00002` doubled Iku's win rate (`25% → 50%`) while preserving `1,061` average combo damage.

## 5. Live Headless Verification & Foreground GUI Usage

Live native lockstep verification (`--model-dir data/roster_models --use-macro --verify-live --frames 120 --loop`) passed across 5 fighters:
- `char=0 (reimu)` → `SPECIALIST char_0.pt (tier=grandmaster T=1.00/1.00)`
- `char=6 (remilia)` → `SPECIALIST char_6.pt (tier=grandmaster T=1.00/1.00)`
- `char=1 (marisa)` → `SPECIALIST char_1.pt (tier=grandmaster T=1.00/1.00)`
- `char=15 (sanae)` → `SPECIALIST char_15.pt (tier=specialist T=1.00/1.00)`
- `char=11 (aya)` → `FALLBACK fallback.pt (tier=bc_universal T=0.60/1.00)`

### One-Command Foreground GUI Launch (Play Any Character Consecutively)

```powershell
# 1. Start the safe 7-mod visible GUI client
powershell -ExecutionPolicy Bypass -File D:\thsoku\soku-ai\scripts\start_game.ps1 -BCPreview

# 2. Start the persistent multi-character Auto-Router agent (stay running across character switches!)
C:\Python313\python.exe D:\thsoku\soku-ai\scripts\run_agent.py `
  --model-dir D:\thsoku\soku-ai\data\roster_models `
  --use-macro --loop --port 17023
```
