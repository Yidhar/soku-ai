# 训练优化方案 v9（调查结论 + 可直接实施的改动清单）

目标：让单角色模型（先做灵梦）从“能赢 COM / 自家网络”变成“对人有竞争力”。
本方案只基于仓库内可核对的代码与数据；每一项都写明证据、具体改动位置、新增参数、测试和验收口径。

---

## 0. 现状基线（2026-12-08 实测）

| 项 | 数值 | 来源 |
|---|---|---|
| 当前 `p8_v7nll_0_reimu_v2/best.pt` vs 全 20 角色 Lunatic COM | BO3 **3/20（15%）**，回合 26%，血差 −1562，自碎珠 22 : 破敌 5 | `data/p8_v7nll_0_reimu_v2/eval_lunatic_t10.json` |
| 同一轮训练总量 | 194 次更新、**1.59M 帧 ≈ 100 局 BO3** | `metrics.jsonl` |
| PFSP 对手池 | ~40 个对手，每个 0–13 局（多数 ≤2 局） | `latest.pt["training"]["pool"]` |
| 端到端吞吐（8 worker，含评测） | 每轮 run_fps ≈ 505–667；采样 2.7–12.7 s、更新 2.5–3.5 s / 8192 帧 | 全部 `p8_v7nll_*` 指标 |
| 一局 BO3 | ≈ 15,400 帧 | 308,078 帧 / 20 局 |
| 人类录像 | 共 467 局；各角色 26–117 个视角（天子/琪露诺/美铃/诹访子/小町各 26） | `data/replays/manifest.jsonl` |
| 实机 GUI 输入下一帧命中率 | 403/435 ≈ 92.6% | `docs/VALIDATION.md` |
| 联机输入延迟 | giuroll `default_delay=2` | `runtime_gui_fixed/modules/giuroll/giuroll.ini` |

结论：问题分两层。
1. **策略本身（第 1 节，优先级最高）**：BC 学成了“抄上一帧按键”，几乎不读局面；动作表示和采样方式会制造复读和乱按；特征把“破防”和“普通防御”混在一起。PPO 从这个 BC 起步、又用它做 KL 锚，问题原样继承。
2. **RL 训练（第 2 节）**：信用视野太短、对手分布不对、评测不可信、训练量差两到三个数量级、部署时序与训练不一致。

不先修第 1 层，第 2 层投入再多算力也只是在一个“抄键”的策略上微调。

---

## 1. 策略本身的问题（第二轮调查，2026-12-08）

### 1.1 实测：模型在抄上一帧，几乎不看局面

方法：用人类录像逐帧“教师强制”回放（与训练同样的观测延迟和上一帧动作输入），只在训练时的决策帧上统计。脚本：`scripts/diag_copy_probe.py <ckpt> <局数> <角色>`。三种模式：正常；把“上一帧动作”输入清零（nopa）；把局面换成同一段 15 秒后的画面、但保留真实的上一帧动作（shuffled）。

| 模型 | 人类“保持不变”比例 | 模型预测“与上一帧相同” | 方向改变帧的准确率 | 改变帧上 P(旧键) / P(真键) | 局面替换后预测不变的比例 | A/B/C 按下帧召回 |
|---|---|---|---|---|---|---|
| `v7_bc_nll_0_reimu.pt`（BC，当前 PPO 的起点与锚） | 76.3% | **95.6%** | **4.8%** | 0.67 / 0.15 | **95.3%** | **0.0%** |
| 同上，清零上一帧动作 | 76.3% | 51.3% | 34.3% | 0.25 / 0.26 | — | 0.3% |
| `p8_v7nll_0_reimu_v2/best.pt`（PPO） | 75.1% | **87.0%** | 11.1% | 0.60 / 0.17 | **74.5%** | 7.4% |
| `roster_models/char_0.pt`（v4，无上一帧动作输入） | 93.7%¹ | 53.0% | 28.2% | 0.34 / 0.25 | 44.9% | 2.2% |

¹ v4 没有按住时长头，每帧都是决策帧，所以“保持”比例更高。

BC 检查点里自带的验证指标也一致（`val_metrics`）：

| 检查点 | direction_acc | onset_dir_acc（方向改变帧） | onset_btn_rec（按键按下帧） | 动作宏精确率 | 按住时长预测分布（1/2/3/6 帧） vs 真实 |
|---|---|---|---|---|---|
| `v5_bc_all.pt` | 0.924 | **0.005** | 0.001 | 0.07 | — |
| `v7_bc_all_nll.pt` | 0.728 | **0.027** | 0.023 | 0.044 | 预测 8%/0.4%/14%/**77%** vs 真实 19%/15%/23%/42% |
| `v6_bc_all.pt`（无上一帧动作） | 0.467 | 0.266 | 0.004 | 0.021 | 预测几乎全是 6 帧 |

结论：
- 有“上一帧动作”输入（v5/v7）时，模型靠抄它就能拿到大部分准确率，于是基本不用局面信息：把局面换成 15 秒后的画面，95% 的预测不变。这就是“只根据上一个输入预测下一个输入”。
- 清零这个输入后，在“该变化”的帧上准确率从 4.8% 升到 34%，说明读局面的通路是有的，只是被捷径淹没了（模仿学习里的 copycat / causal confusion 问题）。
- 按键按下的时刻几乎从不预测（召回 0–7%），按住时长严重偏向 6 帧（反应迟钝）。
- PPO 之后抄键比例只从 96% 降到 87%：KL 锚本身就是抄键的 BC，把策略往回拉。

### 1.2 实测：破防后不追击

脚本：`scripts/diag_crush_probe.py <ckpt|-> <局数>`。

| 对象 | 结果 |
|---|---|
| 人类（200 局，242 次破防） | 破防后 60 帧内打出伤害 **85%**；20 帧内按下攻击 43%；中位延迟 18 帧 |
| `v7_bc_all_nll.pt`，对手破防时（距离<300） | 平均 P(按 A/B/C) = **0.177**，低于对手普通防御时的 0.234 |
| `p8_v7nll_0_reimu_v2/best.pt` | 破防时 0.256，普通防御时 0.265，**没有区别** |

原因（代码核对）：
- **特征把破防并进了防御硬直**：`model.features()` 的 `stun()` 用 `143<=action<170` 表示“防御硬直”，而 SokuLib `Action.hpp` 中 143/145 是 `GROUND_CRUSHED`/`AIR_CRUSHED`（破防），150–166 才是防御。显式特征里“对手破防，可以白打”和“对手在防，乱打会被反”是同一个信号，只能靠 2049 维动作嵌入去区分，而全数据里破防只有约 1.2 次/局，嵌入学不出来。
- 同一处还把起身受身（197–199，有无敌）并进了“倒地”。
- `rewards.Detector` 同样用 `143<=action<170` 判断 `self_blockstun`/`opp_blockstun`：被破防会被算作“在防御”（`guard_bonus`），对手被破防会被算作“压制中”。
- 观测中对手的 `untech`（剩余硬直）被清零（`env.Delay.push`），又没有“对手进入当前状态多少帧”这类可观测的替代特征，模型很难判断连段还能不能接。

### 1.3 复读、乱按、空搓招的机制（代码核对）

- **按键标签是“按住状态”，不是“按下事件”**：`train_bc` 用下一帧的 `buttons`（按住与否）做 6 个独立 BCE；推理时每个键独立伯努利采样（`policy.act`）。某键概率在 0.5 附近时会开/关/开地抖动，每次重新按下就是一次新的普通技 → 同一招反复出（“复读”），以及人类几乎不会用的多键同按。
- **抄上一帧 + 按住偏 6 帧**：一旦出了某个键，下一次决策大概率继续同一键，放大了复读。
- **动作宏与按键各自独立采样**：`intent`（236/623/214/22/66/44）和触发键分开采样，可能出现 236 配 A 或不配键（空搓 3 帧）；BC 推理有 `bc_trigger_assist` 兜底，PPO 的 `act()` 没有。BC 宏的精确率只有 4–7%，即 93% 以上的预测宏是错的。
- **奖励里的重复惩罚只是在压症状**：`(1+0.35~0.4·repeat)` 的除数惩罚的是结果，不处理成因。

### 1.5 实测：受身 / 破防 / 格挡 / 能否继续连段，模型分不清

**录像里的事实**（80 局，`scripts/diag_state_facts.py`）

| 对手状态（SokuLib 动作 ID） | 持续帧数中位数 | 进入后 20 帧内吃到伤害 | 之后通常接 |
|---|---|---|---|
| 受击硬直 50–89 | 59 | 34% | 倒地 1092 / 空中受身 840 / 恢复 410 |
| 破防 143、145 | 33.5 | 29%（60 帧内 85%） | 受击 86/96 |
| 防御 150–157 | 29 | 7% | 恢复 / 冲刺 |
| 空防 158 | 29 | 8% | — |
| 错防 159–166 | 29 | 2% | 防御 |
| 倒地 97–98 | 41 | **0%** | 起身受身 1095/1095 |
| 起身受身 197–199 | 45 | **0%** | 恢复 / 冲刺 |
| 空中受身 180–181 | 21 | 5% | 冲刺 / 恢复 / 出招 |

- 采集字段的语义已核对：命中时攻击方的 `hits` 增加（11226 次 vs 防守方 124 次），`limit` 记在被打方（9619 vs 112），`untech` 记在被打方。所以特征里 `me.hits` = 我的连击数、`opp.limit` = 对手的 limit，没有接反。
- **`untech` 就是“还能不能继续连”的开关**：被打进硬直时对手 `untech` 全部 > 0（中位 37）；对手做空中受身的前一帧，`untech` 为 0 的占 977 次（其余多为地面恢复等情况）。

**模型的判断能力**（灵梦 25 局，只看“自己空闲、没在按攻击、距离 < 350”的帧，`scripts/diag_state_judge.py`）：

| 对手状态 | 人类出手率 | v7 BC | PPO（p8 best） |
|---|---|---|---|
| 破防 | 0.083 | 0.119 | 0.285 |
| 防御 | 0.055 | 0.115 | 0.187 |
| 受击硬直，untech > 0（可继续连） | 0.043 | 0.098 | 0.135 |
| 空中受身 | 0.032 | 0.075 | 0.152 |
| 起身受身（无敌） | 0.023 | 0.076 | **0.230** |
| 中立 | 0.022 | 0.061 | 0.153 |
| 倒地（无敌） | 0.017 | 0.071 | **0.208** |
| 受击硬直，untech = 0（对手马上能受身） | 0.005 | 0.082 | 0.147 |

关键比值（数值越大 = 越会区分这两种局面）：

| 比值 | 人类 | v7 BC | PPO |
|---|---|---|---|
| 可继续连 ÷ 对手能受身 | **8.6** | 1.2 | **0.92**（反了） |
| 破防 ÷ 倒地 | **4.9** | 1.7 | 1.4 |
| 可继续连 ÷ 起身受身 | 1.9 | 1.3 | **0.59**（反了） |

结论：BC 对各种状态几乎一视同仁；PPO 甚至在对手倒地、起身无敌时出手最多（人类的 9–12 倍），在对手马上能受身时比可继续连时还更爱出手——这就是“破防后空衔接”“对着无敌起身乱打”的来源。

**对应的 bug（代码核对）**
1. **对手 `untech` 在行动方观测里被清零**（`env.Delay.push` 里 `replace(q, ..., untech=0, ...)`）。上表证明它正是决定能否继续连段的变量，而观测里没有任何替代：没有“对手进入当前状态多少帧”，也没有“距我上一次命中多少帧”。只有 critic 能看到真值。
2. **空中受身 180–181 不在任何状态标志里**：`stun()` 只覆盖 50–96、97–105/197–199、143–169，空中受身在显式特征上和“中立跳跃”一样。
3. **破防 143/145 并进了“防御硬直”**（见 1.2）。
4. 起身受身 197–199 和倒地并在一起——两者都无敌、都不该打（20 帧内伤害 0%），合并本身没错，但标志名是“knockdown”，而空中受身（可被打 5%）又被漏掉，语义不一致。
5. 这些稀有状态只能靠 2049 维的动作 ID 嵌入去区分，而抄键捷径（1.1）让编码器几乎得不到学习信号。

### 1.4 修复方案（S 系列，先于第 2 节的 RL 改动）

**S1. 去掉“上一帧动作”输入（新特征版本 v8）**
- 基于 v7（手牌特征、按住时长头）新建 `feature_version=8`，`uses_prev_action=False`；GRU 输入不再拼 17 维上一帧动作向量。自己的运动状态通过 `me.action/pose/sequence` 等游戏状态已经可见。
- 训练与推理全链路（`train_bc.run_epoch`、`rollout`、`evaluation`、`policy.make_predictor`、`run_agent`）按版本分支，不影响旧检查点。

**S2. 动作改成“何时变 + 变成什么”（hazard 形式）**
- 头 1 `change`：每个决策帧输出“现在改变按键状态”的概率（伯努利），在所有帧上训练（改变/保持）。
- 头 2 `key`：只在人类真的改变按键的帧上训练，目标是新的（方向, 按键）组合；推理时屏蔽“与当前相同”的类。
- 头 3 `hold`：保留，但时长类别改为 `(1,2,3,4,6,8,12,16)`，只表示“这次按下后至少保持多久”，让 `change` 头决定之后何时再变。
- 这样“抄上一帧”不再能降低损失：`key` 头的目标按定义就和上一帧不同，`change` 头只能靠局面判断时机。
- PPO 的 `log_prob` / `policy_stats` / KL 相应改成 `log P(change) + [change]·log P(key)`。

**S3. 方向与按键联合成一个类别分布**
- 用数据里实际出现过的（方向 × 按键组合）建词表（预计 100–200 类，其余归“罕见”），替代“9 类方向 + 6 个独立伯努利”。消除独立采样造成的抖动和多键乱按。
- 动作宏并入同一词表：`236B/236C/623B/623C/214B/214C/22B/22C/66/44/符卡` 各为一类，从结构上消灭“空搓”和“236 配 A”。`label_intents` 已经能识别触发键，改为输出联合类别即可。

**S4. 特征修正**
- `stun()` 拆成 8 个标志（自己和对手各一组，对手按延迟后的视图）：受击硬直 50–89、倒地 97–98、被投 100–107、**破防 143–146**、防御 150–157、空防 158、错防 159–166、**空中受身 180–181**、起身受身 197–199（倒地和起身受身另加一个合并的“无敌中”标志）。
- 新增可观测的时序特征（替代被清零的对手 `untech`）：
  - 双方“进入当前动作类别已多少帧”，`min(n,90)/90`；
  - “距我上一次命中多少帧”（由 `me.hits` 的变化得出），`min(n,90)/90`；
  - 对手 `limit` 已在特征里，保留。
- 对手 `untech`：默认继续屏蔽（人看不到精确数值），但加一个分桶版本作为可选实验（`0 / 1–10 / 11–30 / >30`，`--expose-untech-bucket`），用 1.5 节的比值对比两种做法再定。
- `rewards.Detector`：`self_blockstun`/`opp_blockstun` 改为 150–166，单列 `opp_crushed`（143–146）和 `opp_invuln`（97–98、197–199）。`guard_bonus` 不再在被破防时触发。
- 特征维度变化只发生在 v8，旧检查点按版本走旧分支。

**S5. BC 训练与选模**
- 窗口采样对“破防、命中确认、被打出硬直”前后 120 帧加权过采样（目前 `windows()` 是均匀分层，稀有事件太少）。
- 选最佳检查点不再用总损失（被“保持不变”的帧主导），改用验证集上的 `change` 头 NLL + `key` 头在改变帧上的 NLL + 破防后追击率。
- 每个 BC/PPO 检查点都跑 `diag_copy_probe` 和 `diag_crush_probe`，结果写进检查点旁的 JSON。

**S6. KL 锚换成 v8 BC**：在 v8 BC 达标之前不启动新的 PPO。

**S1–S6 的验收门槛（在留出的人类对局上测）**

| 指标 | 现状（v7 BC） | 门槛 |
|---|---|---|
| 局面替换后预测不变的比例 | 95.3% | ≤ 50% |
| 模型“保持”比例 − 人类“保持”比例 | +19 个百分点 | ±5 个百分点内 |
| 改变帧上真键的概率 P(true) | 0.15 | ≥ 0.30 |
| A/B/C 按下帧召回（按 `change`×`key` 计） | 0% | ≥ 30% |
| 对手破防时 P(出手) ÷ 对手普通防御时 P(出手)（`diag_crush_probe`） | 0.76 | ≥ 2 |
| 可继续连 ÷ 对手能受身 的出手率比（`diag_state_judge`） | 1.2（PPO 0.92） | ≥ 4 |
| 破防 ÷ 倒地 的出手率比 | 1.7（PPO 1.4） | ≥ 3 |
| 对手倒地 / 起身受身时的出手率 ÷ 人类同状态出手率 | 4.2 / 3.3（PPO 12 / 10） | ≤ 2 |
| 动作宏精确率 | 4.4% | ≥ 40% |

PPO 检查点同样要过上表后四行，防止 RL 学成“对着无敌起身乱打”。

---

## 2. RL 训练改动（共 5 项，均为小改动，可一次实施）

### A. 决策级 GAE（信用分配视野从 0.3 s 提到 ~1.2 s）

**证据**
- `ppo.gae()` 按**每一帧**做 `γλ` 衰减；当前轮 `gamma=0.995, gae_lambda=0.95`，有效视野 ≈ 1/(1−0.995·0.95) ≈ 18 帧 ≈ 0.3 s。
- `active_decision_rate ≈ 0.27`：约 73% 的帧是宏/按住期间的强制帧，模型无选择，却同样消耗 λ。
- Phase 3C 报告记录过把 λ 提到 0.985 是 50%→94% 的关键之一，但 p8 系列又回到了默认 0.95。

**改动** `python/soku_ai/ppo.py`
```python
def gae(reward, value, done, bootstrap, gamma=.995, lam=.95, active=None):
    future = bootstrap
    trace = torch.zeros_like(future)
    adv = torch.empty_like(value)
    nxt_active = torch.ones_like(future, dtype=torch.bool)   # 段尾视为决策点
    for t in reversed(range(value.shape[1])):
        alive = (~done[:,t]).to(value.dtype)
        # 只在“下一帧是决策点”时衰减 λ；强制帧不衰减（SMDP 形式），γ 仍按真实时间
        lam_t = torch.where(nxt_active, torch.full_like(future, lam), torch.ones_like(future)) \
                if active is not None else lam
        trace = reward[:,t]-value[:,t] + gamma*alive*(future+lam_t*trace)
        adv[:,t], future = trace, value[:,t]
        if active is not None:
            nxt_active = active[:,t]   # 供 t-1 使用：t 是决策点才衰减
    return adv, adv+value
```
- `update()` 里把 `stack("active")` 传给 `gae(..., active=...)`（当前已 stack，只是没传）。
- `train_ppo.py` 新增 `--gae-mode {frame,decision}`，默认 `decision`；写入 `state["settings"]`，续训时不允许改变。

**推荐参数**：`--gamma 0.998 --gae-lambda 0.95 --gae-mode decision`
（γ 半衰期 ≈ 350 帧 ≈ 5.8 s；λ 按决策点衰减，0.27 决策率下 ≈ 70 帧 ≈ 1.2 s）

**测试**（`tests/test_learning.py` 新增）
1. `active` 全 True 时与旧实现逐元素相等。
2. 一段 `[决策, 强制, 强制, 决策]`、只在最后一帧给奖励：决策级 GAE 的首帧优势 = 帧级 GAE 在 λ=1 时的值（强制帧不衰减）。
3. `done` 处 trace 必须截断（复用现有用例）。

---

### B. 留出评测 + 统计置信度（不再被噪声挑“最佳”）

**证据**
- 当前 `eval_pool` 中 `32e7cc…`、`903d5a…`、`6a894d…`、`1b4e70…` **同时在训练对手池**里 → 验证不是留出。
- `eval_matches=10`：10 局胜率 95% 置信区间约 ±30 个百分点；`best.pt` 取十几次验证的最大值 → 赢家诅咒。

**改动**
1. `train_ppo._train()`：若 `set(eval_pool) & set(state["pool"])` 非空，直接 `raise ValueError("eval_pool must be disjoint from the training pool")`（按冻结后的 sha 路径比较）。
2. `evaluation.evaluate()` 结果里加 `bo3_wilson_lcb`（z=1.64，单侧 95%）：
   ```python
   def wilson_lcb(w, n, z=1.64):
       if n == 0: return 0.
       p = w/n; d = 1+z*z/n
       return (p + z*z/(2*n) - z*((p*(1-p)+z*z/(4*n))/n)**.5)/d
   ```
3. `record_validation()`：`score = [difficulty, val["bo3_wilson_lcb"], val["avg_hp_diff"]]`（按下界选 best）。
4. 新增“评测面板” `data/eval_panel/<char>/`，组成固定、永不进训练池：
   - Lunatic COM：全 20 角色各 2 局（40 局）；
   - 人类代理：`v7_bc_nll_*` / `v7_bc_all_nll.pt` 以 **T=1.0** 运行（不是 0.6），覆盖 ≥6 个角色；
   - 2–4 个**旧世代**强模型（如 `reimu_ppo_best.pt`、`roster_models` 里的冻结副本）。
   `train_ppo` 新增 `--eval-com-matches 40`，验证时顺序跑“COM 面板 + 神经面板”，分别记录，best 用两者 LCB 的较小值。
5. 默认 `--eval-matches 40 --eval-every 100`（每次评测 ≈ 60 万帧，约 3 分钟；占训练时间 ≈ 10%）。

**附带修复**：`opponent_temperature()` 对 BC 检查点固定返回 0.6（会把人类代理压成偏确定的风格）。加参数 `--human-temperature`（默认 1.0），人类代理对手与评测都用它。

**测试**：交集检查抛错；`wilson_lcb(3,20)≈0.062`、`wilson_lcb(36,40)≈0.80`；best 选择用 LCB。

---

### C. 自身动作执行延迟随机化（对齐 GUI 与联机时序）

**证据**
- 训练是锁步：动作在下一帧准确生效。
- 实机 GUI 约 7% 输入晚到；联机 giuroll 本地输入固定晚 2 帧，且 bridge 发出的是回滚前的预测画面。
- 模型从未见过“自己的键晚到”，连段/确反时机在联机里会系统性错位。

**改动** `python/soku_ai/env.py::HeadlessBattleEnv`
- 新参数 `action_delay=(0,0)`、`action_delay_weights=None`；每回合（`_round()`）对每个受控方采样 `d`，建立 `deque([(0,0,0)]*d)`。
- `step()`：`decided = macro.tick(...)`；`executed = queue.append(decided); queue.popleft()`；发送 `executed`。
- `Detector.update(..., sent=executed, active=..., intent=...)`（奖励按真实生效的键归因）。
- `info["sent"]` 保持为 **decided**（与 `run_agent.py:169` 用宏输出更新 `ActionHistory` 一致），新增 `info["executed"]`。
- `rollout.py`/`evaluation.py` 透传 `plan["action_delay"]`；`train_ppo` 新增 `--action-delay 0,3`，默认权重 `0:.4, 1:.3, 2:.2, 3:.1`（覆盖 GUI 0–1 帧和联机 2–3 帧）。
- 评测默认 `action_delay=(0,0)` 与旧结果可比；另加一组 `--action-delay 2,2` 的“联机口径”评测。

**测试**：`d=2` 时第 t 步决定的键在 t+2 帧发送；回合切换重置队列；`info["sent"]` 为决定键、`info["executed"]` 为生效键。

---

### D. 对手分布：COM + 人类代理 + 联盟按局混合，缩小 PFSP 池

**证据**
- 纯神经自博弈（`--com-fraction 0`）后，对 COM 从 Phase 4 的 97.5% 掉到 15%：联盟内部互相过拟合，泛化差。
- COM 可被利用（文档记录 COM D% 0.2% vs 人类 14.6%），纯 COM 训练会钻空子。
- 对手全部出自同一批小规模 BC，训练中**从未出现接近人类分布的对手**。
- 当前按 worker 下标固定划分 COM/自博弈（`i>=com`），粒度太粗。

**改动**
1. `train_ppo`：新增 `--opponent-mix com=0.25,human=0.25,league=0.5` 和 `--human-pool <paths…>`；`plan` 携带 `mix`、`human_pool`、`human_temperature`、`difficulty_choices=(2,3)`。删除按 worker 下标划分。
2. `rollout.Sampler.reset()`：每局按 `mix` 抽类别：
   - `com`：难度从 `difficulty_choices` 抽，角色按 COM PFSP（复用 `com_weights`）；
   - `human`：从 `human_pool` 均匀抽，T=`human_temperature`；若检查点无固定角色，从 `plan["opponents"]` 抽；
   - `league`：现有 PFSP。
3. 联盟池上限：`--pool-max 12`（主线最近 8 个快照 + exploiter + 2 个旧世代锚）；超过时淘汰“已打 ≥20 局且胜率 >85%”的最旧快照。`snapshot-every` 调为 50（避免池子被快照淹没）。
4. episodes 记录 `category`，`metrics.jsonl` 分类别统计胜率。

**测试**：固定种子下三类比例与 `mix` 在 ±5% 内；`human` 对手温度为 1.0；池上限淘汰规则。

---

### E. 奖励：以输赢为主的 `outcome_v9`

**证据**：奖励配置每阶段都换（default→master→grandmaster→human_sp→human_v8→clean_v8），带重复出招惩罚 `/(1+0.35~0.4·repeat)`、远程伤害打折、aggression 等风格项。格斗游戏里重复安全牵制常是最优解，这些项会把目标推离“赢”。

**改动** `python/soku_ai/rewards.py` 新增 profile（走 `clean_mode` 分支，但去掉 repeat 除数与连段倍率）：
```python
"outcome_v9": dict(clean_mode=True, taken_weight=1.0, opp_orb_bonus=.08, self_orb_penalty=.08,
                   perfect_bonus=0., win_hp_bonus=.20, combo_cap=0., empty_fire_penalty=0.)
```
并在 `clean_mode` 分支增加开关 `repeat_penalty=False` 时 `mult=1.0`。保留 `-.0002*(passive>=30)` 防龟缩。
风格类 profile 只用于 exploiter，不用于主线。

**测试**：同一事件序列下，`outcome_v9` 回报只随 result/血量/破珠变化，与出招重复次数无关。

---

## 3. P1 数据：把人类录像扩到 ≥3000 局

**证据**：467 局、最少的角色 26 个视角；BC v3 对 Lunatic 仅 12.5%。BC 是 KL 锚和人类代理对手的来源，数据量直接决定上限。

**步骤**（现有脚本即可，限速礼貌下载，单线程 0.8 s/请求）
```powershell
Set-Location 'D:\thsoku\soku-ai'
C:\Python313\python.exe scripts\download_replays.py --merge-existing --best-per-char 120 --recent-per-char 40 --max-pages 8 --min-best-elo 1700 --min-recent-elo 1500
C:\Python313\python.exe scripts\extract_replays.py --headless --all --resume --workers 4
$env:PYTHONPATH="$PWD\python"
C:\Python313\python.exe -m soku_ai.train_bc data\shards_v3 --feature-version 8 --out data\v8_bc_all.pt  # S1–S5 实施后；其余参数沿用 v7_bc_all_nll 的 config
C:\Python313\python.exe -m soku_ai.train_bc data\shards_v3 --feature-version 8 --character 0 --init-from data\v8_bc_all.pt --out data\v8_bc_0_reimu.pt
```
- 数据扩充可以和 S1–S5 的代码改动并行做；v8 BC 用扩充后的数据训练。
- 先跑一次 `--max-pages 1` 看服务器实际能给多少条再放量（每角色可用数可能不足 160）。
- 抽取会占用无头 worker，**与训练错开**。
- 验收：BC 在按局留出的验证集上 NLL 下降；BC@T=1.0 对 Lunatic COM 的胜率不低于 v7。

---

## 4. P2 吞吐（可选，第二批做）

- 采样与更新串行：更新 2.5–3.5 s 期间所有 worker 空等。改为双缓冲（learner 更新第 k 批时 worker 用 k−1 的权重采第 k+1 批，PPO 的 ratio/clip 天然容忍 1 步滞后），预计 +30–40% 吞吐。
- 每次 BO3 重启一个 th123 进程（`HeadlessBattleEnv.reset`），采样耗时出现 2.7 s / 12 s 双峰；可先统计启动开销占比再决定是否改成进程内续局。
- 两个训练同时跑会互抢 CPU（12.x s 的采样多出现在并行跑的时段），正式长训时只跑一个。

---

## 5. 训练配方（灵梦，第 1、2 节实施后）

**Stage A：10M 帧验证方案有效（约 5 小时，10 worker）**
```powershell
Set-Location 'D:\thsoku\soku-ai'
C:\Python313\python.exe scripts\train_ppo.py --out-dir data\p9_reimu_a --fresh `
  --init-from data\v8_bc_0_reimu.pt --kl-anchor data\v8_bc_0_reimu.pt --p1-char 0 `
  --schedule league --opponent-mix com=0.25,human=0.25,league=0.5 `
  --human-pool <v8 各角色 BC 检查点，至少 6 个角色> `
  --human-temperature 1.0 --pool-max 12 `
  --eval-pool <data\eval_panel\reimu\ 下的冻结文件> --eval-com-matches 40 --eval-matches 40 --eval-every 100 `
  --reward-profile outcome_v9 --gamma 0.998 --gae-lambda 0.95 --gae-mode decision `
  --action-delay 0,3 --workers 10 --rollout-steps 2048 --chunk 64 --batch-chunks 16 --epochs 2 `
  --lr 6e-5 --kl-coef 0.03 --kl-final 0.01 --anneal-steps 20000000 --entropy-coef 0.001 `
  --snapshot-every 50 --updates 500 --seed 2001
```
- 注意 `eval_panel` 里的文件不能出现在 `--human-pool` 或联盟池里（B.1 会强制检查）。
- 对照组：同样 10M 帧，只改回 `--gae-mode frame --gae-lambda 0.95 --opponent-mix league=1 --reward-profile clean_v8 --action-delay 0,0`，用来分离各项收益。
- 启动前提：v8 BC 已通过第 1.4 节的门槛。

**Stage A 通过条件**（不满足先排查，不进 Stage B）
- PPO 检查点仍满足第 1.4 节的诊断门槛（尤其“局面替换后预测不变 ≤ 50%”“破防后出手比 ≥ 2”），防止 RL 把策略又拉回抄键；
- COM 面板 LCB ≥ 0.50，且明显高于对照组；
- 神经面板 LCB 单调不降；explained variance 中位数 ≥ 0.4；
- 自碎珠 ≤ 破敌珠。

**Stage B：续训到 50M 帧（约 20–24 小时）**：同一 `--out-dir` 续训，`--updates` 追加；每 10M 帧从 best 派生一次 exploiter（`--schedule exploiter --target <best 冻结副本>`，3M 帧），exploiter 进入联盟池。

---

## 6. 最终验收（对人能力的代理指标 + 真人测试）

| 指标 | 门槛 |
|---|---|
| 全 20 角色 Lunatic COM，40 局 | BO3 LCB ≥ 0.75 |
| 人类代理面板（BC@T=1.0，≥6 角色，各 10 局） | BO3 LCB ≥ 0.70 |
| 旧世代强模型（`reimu_ppo_best.pt` 等） | ≥ 50% |
| 联机口径（`action_delay=2`）评测 | 与 0 延迟口径胜率差 ≤ 10 个百分点 |
| 真人测试（GUI VS / 联机，固定 3 名不同水平玩家各 5 局） | 记录胜负、录像存档，作为下一轮的主指标 |

---

## 7. 暂不做、及风险

- **观测延迟（目前对手信息只晚 1–4 帧，人的反应约 12–18 帧）**：会让打法偏“看到再反应”、不像人。v8 BC 反正要重训，可同时训一个 8–14 帧版本，用第 1.4 节的诊断指标和人类代理面板对比后再定；不和 S1–S5 绑在同一次改动里，以便分清收益来源。
- **模型容量（d=128 单 GRU）**：在数据和训练量没上来之前加大模型收益不明显，先不动。
- **风险**：决策级 GAE 会改变优势尺度（已有按 active 归一化，影响小）；对手混合会让早期训练胜率下降，属预期；动作延迟会让 Stage A 前期 COM 胜率偏低，用 0 延迟口径评测对比即可。

---

## 8. 实施顺序与工作量

| 顺序 | 内容 | 涉及文件 | 估计 |
|---|---|---|---|
| 1 | S4 特征修正 + `Detector` 防御/破防区间 | `model.py`, `rewards.py` | 小 |
| 2 | S1 去掉上一帧动作输入（v8）+ S3 联合动作词表 + S2 何时变/变成什么 | `model.py`, `train_bc.py`, `policy.py`, `ppo.py`, `rollout.py`, `evaluation.py`, `env.Macro`, `run_agent.py` | 大（核心） |
| 3 | S5 稀有事件过采样 + 按改变帧指标选模 + 诊断脚本入库并加测试 | `train_bc.py`, `scripts/diag_*.py`, `tests/` | 中 |
| 4 | P1 数据扩充（与 1–3 并行） | 现有脚本 | 下载/抽取各数小时 |
| 5 | 训练 v8 BC，过第 1.4 节门槛 | — | 数小时机时 |
| 6 | A 决策级 GAE | `ppo.py`, `train_ppo.py`, `tests/test_learning.py` | 小 |
| 7 | B 留出评测 + LCB + 人类代理温度 | `evaluation.py`, `train_ppo.py`, `policy.py`, 新 `data/eval_panel/` | 中 |
| 8 | C 动作延迟 | `env.py`, `rollout.py`, `evaluation.py`, `train_ppo.py` | 中 |
| 9 | D 对手混合 + 池上限 | `rollout.py`, `train_ppo.py` | 中 |
| 10 | E `outcome_v9` | `rewards.py` | 小 |
| 11 | 全量 pytest + Stage A 与对照组 | — | 2 × 5 小时机时 |
| 12 | Stage B 长训 + exploiter | — | ~1 天机时 |
