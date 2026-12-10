# Phase 7: Pure Self-Play (`0% COM`) + `d=128 / v4` + 20–60ms Visual Delay + Pro Tournament Decks

## Overview

Phase 7 replaces the Phase 5 built-in-COM RL curriculum with a **Human BC → Pure Self-Play AlphaStar League (`--com-fraction 0.0`)** pipeline trained on high-ELO human tournament decks.

### Key Architectural Upgrades (`70e4573`, `d68dff3`)
1. **0% Built-In COM in RL**: Built-in Lunatic COM has a critical exploit (`D% = 0.2%` vs human `14.6%`), which caused Phase 5 COM-trained agents to drift into dry-firing bullet spam (`BC/A` up to `8.55`, `dryBC%` up to `32%`, empty spirit `20–34%`). Phase 7 trains exclusively against neural peers (`--com-fraction 0.0`), using All-20 Lunatic COM strictly as a **zero-shot held-out benchmark**.
2. **AlphaStar Anti-Cycling & Anti-Degeneracy League**:
   - **Historical PFSP Snapshot Pool** (`--snapshot-every 15`): prevents rock-paper-scissors forgetting and latest-vs-latest degeneracy.
   - **Dedicated Offensive Anti-Zoning Exploiters** (`--schedule exploiter --reward-profile anti_zoning --aggression 1.6`): trained to hunt zoning/spirit leaks across Reimu, Remilia, Marisa, and Utsuho, then injected into the main league pool.
   - **Cross-Gen Zoner Sparring Partners**: frozen legacy `v3` COM-trained zoners included in the Stage 2/R5 opponent pool (still `0% COM`) so `v4` agents learn to graze-punish degenerate bullet spammers without imitating them (KL-anchored to Human BC `v4`).
3. **Human-Realistic 20–60ms Randomized Visual Delay**: `Delay(4, min_delay=1)` (`1..4` frames, monotonic non-reversing observation timestamps) replacing the legacy 14-frame (`233ms`) delay.
4. **`d=128` + `v4` Combat Features**: 74 numeric / 154 total observation dims (`+12` explicit Soku 1.10a combat signals: cornered, hitstun, knockdown, blockstun, attacking, card count, low spirit `<400`) + continuous policy-conditioned `aggression` input (`GRUCell(d+10, d)`). Benchmarked at `0.309 ms/frame` on Ryzen 9 7950X CPU (`>3,200 FPS/core`, 2.33 MB per checkpoint).
5. **Corner Pressure, Combo-Hit Shaping & Live `--aggression` Dial**: `human_sp` reward profile adds immediate single-onset `dry_bc_onset`, `burn_empty`, `combo_hit_bonus`, `corner_dmg_bonus`, `corner_guard_bonus`, and `graze_counter_bonus`, modulated live at inference time via `--aggression <0.5..1.8>`.
6. **High-ELO Human Tournament Decks (`scripts/apply_pro_decks.py`, `data/pro_decks_v1.json`)**: Extracted up to 4 distinct highest-ELO (`1,584–2,417 ELO`) 20-card human decks per character from `data/replays/manifest.jsonl` across all 20 characters and patched all 4 deck slots (喜/怒/哀/乐) into all 12 private `runtime_headless*` trees (verified live in `HeadlessBattleEnv("selfplay")`) and `runtime_gui_fixed/profile/*.pf` (preserving `.pf.orig` backups).

## Final Verified 10-Character Roster (`data/roster_models/`)

All 10 specialists below were trained with **0% built-in COM**, `d=128`, `v4` features, `1..4f` delay, and Pro Tournament Decks (`data/phase7_final_roster_verification.json`). Legacy Phase 5 `v3` COM models are preserved in `data/roster_models_v3_com_backup/`.

| ID | Character | Checkpoint | Zero-Shot All-20 Lunatic (20 BO3) | Avg HP Diff | vs Legacy `v3 COM` (10 BO3) | `BC/A` (PvP) | `empty%` (PvP) | `dryBC%` (PvP) | Corner `<240` (PvP) | Ranged Dmg% (PvP) | Peak Combo |
| -- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | **Patchouli** | `char_4.pt` (`r3`) | **20/20 (100.0%)** | **+4,837** | **7/10 (70%)** (`+1,516`) | `7.51` | `15.9%` | `0.7%` | `23.0%` | `49.7%` | `5,004 / 39h` |
| 6 | **Remilia** | `char_6.pt` (`r4`) | **17–20/20 (85–100%)** | **+2,745..+3,967** | **5/10 (50%)** | `3.72` | `12.2%` | `0.3%` | **60.9%** | `2.7%` | `3,011 / 20h` |
| 18 | **Utsuho** | `char_18.pt` (`r4`) | **17–18/20 (85–90%)** | **+2,939..+3,578** | **7–9/10 (70–90%)** vs `v3 Reimu` | `2.28` | **5.3%** | **0.1%** | `23.5%` | `43.8%` | **5,768 / 30h** |
| 8 | **Yukari** | `char_8.pt` (`r3`) | **14–16/20 (70–80%)** | **+1,749** | `2/10 (20%)` | `2.89` | `14.1%` | `1.1%` | `21.7%` | `52.6%` | `3,237 / 31h` |
| 13 | **Iku** | `char_13.pt` (`r3`) | **12/20 (60.0%)** | **+395** | **9/10 (90%)** (`+2,747`) | `0.74` | **5.3%** | **0.3%** | **63.2%** | `9.0%` | **3,903 / 59h** |
| 1 | **Marisa** | `char_1.pt` (`r4`) | **12/20 (60.0%)** | **+180** | `3/10 (30%)` | `0.79` | **4.1%** | **0.0%** | **52.0%** | `13.4%` | **7,360 / 34h** |
| 0 | **Reimu** | `char_0.pt` (`r5`) | **11–13/20 (55–65%)** | **+636..+1,578** | `2/10 (20%)` (`-309`) | `1.25` | `13.8%` | **0.3%** | `31.0%` | `32.3%` | `4,402 / 23h` |
| 2 | **Sakuya** | `char_2.pt` (`r3`) | **10/20 (50.0%)** | **+231** | **8/10 (80%)** (`+1,596`) | `3.72` | `12.9%` | `0.4%` | `47.9%` | `25.5%` | `3,177 / 34h` |
| 5 | **Youmu** | `char_5.pt` (`r3`) | `4–6/20 (20–30%)` | `-2,071` | **6/10 (60%)** (`+1,359`) | `0.74` | **3.2%** | **0.0%** | **50.7%** | `13.8%` | **5,303 / 23h** |
| 15 | **Sanae** | `char_15.pt` (`r3`) | `3/20 (15.0%)` | `-1,804` | `1/10 (10%)` | `1.74` | `7.7%` | **0.0%** | `35.3%` | `24.1%` | `2,514 / 19h` |
| * | **Fallback (other 10)** | `fallback.pt` (`roster_bc_v4_d128.pt`) | Human BC `v4 d=128` (`T=0.6`) | — | — | — | — | — | — | — | — |

### Live `--aggression` Dial Verification (`data/phase7_pilot_verification.json`)
Same checkpoint, changing only `--aggression` (`0.5 → 1.0 → 1.8`, 10 BO3 each vs `v4 Reimu`):
- **Marisa (`char_1.pt`)**: `dist 419 → 378 → 371px`, `corner<240 41.9% → 47.0% → 50.9%`, `ranged% 18.4% → 15.0% → 13.5%`, `avgCombo 936 → 1,012 → 1,022`, `hp_diff -1,369 → -1,495 → +356`.
- **Utsuho (`char_18.pt`)**: `win_rate 80% → 80% → 100%`, `hp_diff +3,327 → +3,460 → +3,600`, `empty% 5.6% → 5.1% → 2.2%`, `maxCombo 5,413 / 30hit` at `1.8`.

## Live GUI Launch Command

1. Launch the isolated GUI runtime: `D:\thsoku\soku-ai\runtime_gui_fixed\th123.exe` (pick any character and any of the 4 Pro Decks 喜/怒/哀/乐 under `yidhar` or `pro_ai`).
2. Attach the auto-routing Phase 7 `v4` agent (with live `--aggression` dial: `0.5` steady, `1.0` balanced, `1.5–1.8` high-pressure rushdown):

```powershell
cd D:\thsoku\soku-ai
C:\Python313\python.exe scripts\run_agent.py --model-dir data\roster_models --use-macro --loop --aggression 1.2
```
