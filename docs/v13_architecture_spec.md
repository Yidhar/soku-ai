# Soku AI `v13`（`d = 320`）全信息从零 BC 架构与 87,451 局训练工程规格

> [!IMPORTANT]
> 本规格面向 **87,451 局全高手带 `ext v2` 录像** 的 **H200 / B300 从零 BC 底座训练**，同时兼容 **本地 `0f` 与 `giuroll` 网战 `2f` 双战场**、以及 **本地 CPU 60Hz 实机推理（目标 `< 3.0 ms/帧`）** 和后续 **GPU/CPU PPO 精调**。
> 彻底抛弃 `v12` 为兼容 `v10` 权重而保留的双流补丁，所有模块均为干净、原生从零训练设计。

---

## 1. 架构总览（`d = 320` 统一单流 + 分模态 Stem + 敌方威胁双池注意力）

```mermaid
flowchart TD
    subgraph Inputs["全信息观测输入 (Wire-v3 + Ext v2 + 静态知识表)"]
        S1["SelfStem: 我方物理/状态 + (char,act)密集表 + game_knowledge_v2 + 专属资源"]
        S2["OppStem: 对手物理/状态 + (char,act)密集表 + game_knowledge_v2 + habit12"]
        S3["RelStem: 相对几何 + 本体真实攻防框距 + 破防/连段窗 + 4扇区弹幕雷达"]
        S4["CardStem: 双方5槽紧凑卡表 + 静态卡语义 + 动态费(含昙天-1) + 卡槽进度"]
        S5["PendingStem: input_delay 模式(0f/2f) + pending_keys 队列"]
        S6["WeatherStem: 20维天气机制表 + 独立active/displayed嵌入 + 拆解进度"]
        O_EN["敌方威胁物体池: 有框 / 多段未耗尽 / 即将触发 (含真实合并框+aflags+triggers)"]
        O_OWN["己方/非威胁物体池: 己方弹幕/阵地/装饰"]
    end

    S1 & S2 & S3 & S4 & S5 --> Q_MERGE["Query 融合投影 (Linear -> LN -> SiLU, d=320)"]
    S6 --> W_FILM["Weather FiLM: 生成 (gamma_w, beta_w) 直接调制全局 Query & Trunk"]
    W_FILM --> Q_MERGE

    O_EN --> EN_SA["1层轻量 Self-Attention (128d, 4h): 弹幕间互相感知封位"]
    EN_SA --> EN_CA["敌方专属 Cross-Attention (无null抢分母, 显式has_threat门控)"]
    EN_SA --> EN_MP["敌方专属 MaxPool (含学习态 mp_empty)"]
    Q_MERGE --> EN_CA

    O_OWN --> OWN_CA["己方/背景轻量 Cross-Attention (128d, 2h)"]
    Q_MERGE --> OWN_CA

    Q_MERGE & EN_CA & EN_MP & OWN_CA --> TRUNK["2 x Pre-LN SwiGLU Residual Block (d=320, ff=640) + Weather FiLM"]
    TRUNK --> GRU["GRUCell(320 + extra, 320)"]
    TRUNK & GRU --> FUSE["Fusion Pre-LN Residual (cat[h, enc] = 640d)"]

    FUSE --> HEAD_PI["真自回归策略头: intent(9) -> dir(9) -> buttons_mlp(6) -> hold_mlp(4)"]
    FUSE --> HEAD_AUX["BC-only 辅助头 (推理期丢弃): +8f/+15f对手动作, +20f中招/破防/命中, +60f血差"]
    GRU --> CRITIC["独立轻量 Critic Encoder (d_c=256) -> Value Head"]
```

### 核心参数与算力预算（`d = 320` Actor + `d_c = 256` Critic）

| 组件 | 宽度 / 结构 | 约略参数量 | 说明 |
|---|---|---:|---|
| 全部密集嵌入表（Actor） | 见第 3 节（全带 `padding_idx=0`） | ~95k | 比 `v12 rev1` 少 57%，且 **0 冲突 / 0 废槽** |
| 6 路分模态 Stem + Query 融合 | 每路独立投影 → 合并 `320d` | ~260k | 防止高维知识表淹没天气/卡牌/雷达 |
| 物体双池编码器 | 敌方 `160d`（1L SA + CA + MP）+ 己方 `128d`（CA） | ~450k | 彻底剥离 94% 背景噪声，消灭 `null` 吸干 |
| 2 × Pre-LN SwiGLU Block | `d=320, hidden=640`（`5×64` TensorCore 对齐） | ~1.25M | 主干高阶特征交互（含 Weather FiLM） |
| GRUCell + Fusion Residual | `GRU(330→320)` + `Linear(640→640)` 残差 | ~1.05M | 强时序工作记忆，记长连段/阵地/对手习惯 |
| 真自回归策略头 | `intent(9)`, `dir(9)`, `buttons_mlp(160→6)`, `hold_mlp(160→4)` | ~240k | 状态相关方向-按键非线性交互 |
| BC-only 辅助多任务头 | 3 个轻量 2 层 MLP（仅 BC 训练挂接） | ~180k | 强迫骨干盯弹幕与判定框，PPO/实机关掉 |
| Critic（独立 Encoder `256d` + Value） | 共享嵌入设计或独立 `256d` 轻量编码器 | ~2.1M | 仅 PPO 使用，实机推理零开销 |
| **Actor 实机推理总计** | — | **~3.35M** | **CPU 单线程预计 `~2.3–2.9 ms/帧`**（60Hz 上限 16.6ms） |
| **Actor + Critic 训练总计** | — | **~5.45M** | **H200/B300 BF16 下 8.7 万局 3~4 epoch 仅需数小时** |

---

## 2. 全信息观测 Schema（消除所有已知盲区）

> [!NOTE]
> 前置依赖：[wire.hpp](file:///D:/thsoku/soku-ai/cpp/soku_bridge/wire.hpp#L31-L36) 已支持 56 字节 `ExtObj` v2（`extObjV2 = 0x01`），需同步升级 `soku-ai-v12/python/soku_ai/protocol.py` 解码器兼容 v1（48B）与 v2（56B）。

### 2.1 `WeatherStem`：彻底解决天气盲区（静态机制表 + 预报/生效拆分 + FiLM）

1. **拆分计数语义（5 维连续标量）**：
   - `is_weather_active` = `float(weather != 21)`
   - `active_remaining` = `(weather_counter / 1000.0)` if `weather != 21` else `0.0`（生效期倒计时）
   - `forecast_progress` = `(weather_counter / 1000.0)` if `weather == 21` else `0.0`（晴天期推进度）
   - `weather_imminent` = `float(weather == 21 and weather_counter >= 850)`（即将变天预警）
   - `weather_ending` = `float(weather != 21 and weather_counter <= 150)`（天气即将结束预警）
2. **独立嵌入（不混用同一张表）**：
   - `active_weather_emb`: `Embedding(24, 16)`（生效天气）
   - `displayed_weather_emb`: `Embedding(24, 12)`（预报 / 极光显示天气）
3. **确定性静态天气机制表（22 维固定特征，`weather_mechanics[active_weather]`）**：
   - **硬机制开关（直接改写最优动作）**：
     - `no_block_superarmor`（台风 13：霸体无法防御）
     - `wrong_guard_crushes`（天气雨 8：错防即破防）
     - `no_ground_tech_kd_dmg`（钻尘 15：倒地无法受身且额外扣血）
     - `skill_cancel_allowed`（苍天 3：必杀技互取消）
     - `spell_cost_minus_1`（昙天 2：符卡 -1 费，同步修正手牌 `can_cast`）
     - `hand_hidden`（晴岚 11：手牌隐藏）
     - `lifesteal`（浓雾 6：攻击吸血）
     - `aurora_random`（极光 19：未知随机天气）
   - **机动/物理/资源修正（连续或二值标志）**：
     - `air_dash_bonus`（风雨 10：+1 空中冲刺/飞翔增强；快晴 0：飞翔省灵）
     - `spirit_regen_mod`（花昙 5 灵力加速 / 雹 4 灵力快回 / 烈日 17 空中增益）
     - `card_gauge_mod`（雾雨 1 符卡增伤 / 疏雨 9 技能全 4 级 / 雪 7 击中削卡槽）
     - `knockback_or_ch_mod`（黄沙 16 康特大幅增伤 / 梅雨 18 弹地追加）
     - `field_drift_or_heal`（川雾 12 距离拉扯 / 凪 14 受击方回血）
   - **预报天气的同类机制预览（可选 8 维核心开关）**：让模型在 `forecast_progress >= 0.85` 即将进台风/钻尘/天气雨前就能提前调整站位和留卡！
4. **Weather FiLM**：`WeatherStem` 输出经投影生成 `(gamma_w, beta_w)`（初始化为 0 偏置的恒等调制 `1 + 0.1*tanh(gamma)` 或常规从零学习），**直接调制 Query 与 2 层 SwiGLU 主干**，彻底解决天气信号只占首层 0.25% 能量的问题。

---

### 2.2 弹幕与物体系统：真实几何 + 多段存活 + 属性位 + 4 扇区雷达

#### A. 每个物体 Token（敌方池 & 己方池共享特征提取，约 42 维连续 + 12 维密集 `obj_act` 嵌入）
1. **真实攻击框几何（替代物体锚点 `o.x, o.y` + 单框 `hitBoxes[0]`）**：
   - 当 `ext` 存在且 `eo.n_attack > 0`：遍历 `eo.attack[0..n_attack-1]` 并合入旋转框 `eo.attack_rot_box` 的外接世界 AABB（注意 Soku 坐标系 `y_world = -y_box`），求**联合包围盒真实中心 `(box_cx, box_cy)` 与真实 `(box_w, box_h)`**；无框时退回 `(o.x, o.y, 0, 0)`。
   - **相对我方受击框边缘的有符号最近距离 `(edge_dx_ego, edge_dy)`**（而不只是中心到中心的距离！边缘距离 `<= 0` 即意味着已经重叠命中）。
   - `has_rot_box`、`n_attack / 5.0`、`n_hurt / 5.0`。
2. **真实速度与迫近 ETA**：
   - 用 **`eo.direction`**（而非 `opp.face`）计算 `o_vx_ego = eo.vx * eo.direction * ego`，消灭 6.8% 反号 Bug；
   - `closing_speed`、`imminent_eta`（按真实框边缘距离计算，放宽垂直门槛，覆盖斜向/高空下落激光）。
3. **多段弹幕真实存活状态（用 `ExtObj` v2 彻底修掉 27.8% 误杀）**：
   - `has_active_box` = `(eo.n_attack > 0)` if `ext` else `(o.w > 0 and o.h > 0)`
   - `is_live_threat` = `(not is_own) and has_active_box and (eo.collision_limit != 0 if ext_v2 else o.collision not in (4, 8))`
   - 显式给出：`collision_type` 关键状态（未碰 / 命中 / 被防 / 被擦 / 互消）、`collision_limit / 8.0`（多段剩余可命中次数）、`eo.hp / 1000.0`、`eo.hitstop / 30.0`、`graze_counter / 8.0`、`projectile_hits / 8.0`。
4. **物体判定属性位（直接读 `eo.attack_flags` & `eo.frame_flags`）**：
   - `af_grazable`（bit 22，是否可擦弹）
   - `af_mid`（bit 1）、`af_stand_guard`（bit 14，中段须站防）、`af_crouch_guard`（bit 15，下段须蹲防）、`af_charged`（bit 19）
   - `is_unblockable_or_crush`（结合天气雨/台风等）
5. **前瞻激活信息（保留并修复编码）**：
   - `game_knowledge_v2` 物体 4 维（`resolved`, `until_attack`, `attack_ahead`, `waiting`）
   - `object_activation_v2` 3 维（`p_hit`, `dormant`, `eta`）
   - `object_triggers_v1`：**`armed` + `trigger_eta` + `trigger_kind` 改为 6 维 one-hot**（不再用单一标量 `0.0~1.0`）
   - **威胁池准入条件**：满足 `is_live_threat` **或** `dormant == 1` **或** `attack_ahead == 1` **或** `armed == 1` 的敌方物体，全部进入高优先级**敌方威胁池**！

#### B. 敌方威胁 4 扇区雷达摘要（加入 `RelStem`，32 维）
按敌方威胁物体相对我方受击框的位置划为 **4 个扇区**（**近身贴脸 `<180px`** / **前方 `dx>0`** / **头顶高空 `dy>100`** / **背后 `dx<0`**），每个扇区拆 **可擦弹** 与 **不可擦弹** 两类，记录：
- `min_edge_dist`（最近框边距离）、`max_imminent_eta`（最急 ETA）、`threat_count / 4.0`、`any_high_or_low_guard_req`（是否含强制站/蹲防弹幕）。

---

### 2.3 本体攻防框、完整 5 牌语义与角色专属资源

1. **本体真实攻防框（`RelStem` + `SelfStem` / `OppStem`，~14 维）**：
   - 从 `ExtFighter.attack` / `hurt` 计算：对手当前攻击框边缘到我受击框的 `(dx, dy)` 与是否重叠预警；我方当前攻击框前伸距离；双方受击框 `(w, h, top_y)`（准确区分站/蹲/空受击判定）。
   - `game_knowledge_v2` 的全部 120 维（双方的 32 维招式描述符 + 28 维序列实时倒计时与 flag 位，已修复多序列盲区）。
2. **完整 5 张手牌 + 静态卡牌语义表（`CardStem`）**：
   - **双方 5 槽紧凑卡牌嵌入**（`483 × 8`, `padding_idx=0`）；
   - **我方 5 张手牌逐槽特征（5 槽 × 10 维）**：是否有效、**动态真实费用**（含昙天 -1）、当前手牌数是否够放、卡类 one-hot（系统卡 / 技能卡 / 符卡）、静态功能属性（是否无敌防反 / 灵击结界 / 增伤回血气槽 / 远距离弹幕符卡 / 高伤近战收尾符卡）；
   - **双方卡槽进度**：`card_gauge / 500.0`、`card_count / 5.0`、距离下一张牌解锁剩余进度、是否满 5 张卡（`card_count == 5`）。
3. **角色专属资源 & 全量技能等级（`SelfStem` / `OppStem`）**：
   - **双方已装备技能 16 槽完整等级**（不再只取每槽 max，能明确区分当前装的是默认/B 变体/C 变体以及具体等级；开局均默认 0 级，对战中用卡后公开变更，100% 公平）；
   - **`ExtFighter` 已采集的角色专属资源（双方各 7 维）**：`grimoires`（帕秋莉）、`fans`（幽幽子）、`dolls`（爱丽丝）、`rod`（灵梦/魔理沙等）、`dragon_star`（美铃）、`drops`、`drop_timer`；
   - **连段与破防临界**：双方 `combo_rate`、`correction`、`combo_limit`、`attack/defense/speed_power`、`time_stop`、`sor_timer`、`heal_timer`、`hitstop`，以及**我方破防临界指标**（对手剩余灵力 vs 200 碎珠线、`opp.spirit < 250 and opp_blocking`）。
   - **严格屏蔽**：对手 `ExtFighter.keys[8]` 绝对不进入任何特征；极光刚触发前段可按 `19` 掩码（可配置开关）。

---

### 2.4 双兼容 `input_delay` 原生设计（本地 `0f` + 网战 `2f`）

- 模型固定配备 **`K_MAX = 3`** 个 `pending_keys` 输入槽（每槽 15 维：ego 方向 9-dim one-hot + 6 按键 bit），外加 **4 维 `input_delay` 编码**（`0 / 1 / 2 / 3` one-hot）。
- **BC 训练直接无损混训**：
  - 录像里人类任意时刻的按键都是已知的。对每条训练片段随机采样 `K ∈ {0, 2}`（建议比例：**50% `K=2` 网战 + 40% `K=0` 本地 + 10% `K=1/3` 抖动鲁棒**）；
  - 当采样 `K = 2` 时：在观测帧 `t` 把人类 `t-1, t`（即即将执行但未生效的 2 帧）的真实按键装入 `pending_keys`，监督目标对齐到 **`t + 2` 帧** 的动作决策！
  - 这样训出来的同一个模型，在本地传 `input_delay=0`、联网 `giuroll` 传 `input_delay=2` + 实时 `decided` 队列，**天生就懂 2f 提前量，无需 PPO 硬改神经反射**。

---

## 3. 全部嵌入表清理方案（0 冲突、0 废槽、全 `padding_idx=0`）

| 嵌入表 | 旧 `v12 rev1` | 新 `v13` 确定性密集表 | 改进效果 |
|---|---|---|---|
| **角色动作 `act`** | `2049 × 16`（20 角色共用，112 技能撞义，77.6% 废槽） | **`4922 × 16` (`padding_idx=0`)**<br>按 `.pat` 精确映射 `(char, action < 800)` | **0 跨角色撞义**，0 废槽，未知对手填 0 |
| **物体动作 `obj_act`** | `4096 × 8` 哈希（29.2% 冲突，87% 死行） | **`890 × 12` (`padding_idx=0`)**<br>按 `.pat` 精确映射 `(char, action >= 800)` | **0 冲突**，0 死行 |
| **物体贴图 `obj_img`** | `4096 × 8` 哈希（79.5% 冲突，纯噪声） | **彻底删除** | 砍掉 65k 噪声参数，语义由 `game_knowledge_v2` + `triggers` 提供 |
| **卡牌 `card`** | `3328 × 4`（87.8% 空槽，无 `padding_idx`） | **`483 × 8` (`padding_idx=0`)**<br>21 系统 + 243 技能 + 218 符卡 | 行数缩减 **6.9×**，维度翻倍到 `8d`，配静态卡语义表 |
| **天气 `weather`** | `32 × 4`（生效/预报混用，仅占首层 0.25% 能量） | **`active: 24 × 16` + `disp: 24 × 12`**<br>+ 22 维静态天气机制表 + **Weather FiLM** | 天气全局调制能力提升一个量级 |
| **角色 `char`** | `20 × 16` | **`21 × 16` (`padding_idx=0`)** | 未知对手填 0，干净无偏置泄漏 |

---

## 4. H200 / B300 大规模 BC 训练方案（87,451 局全高手）

### 4.1 高吞吐数据流水线（拒绝 8.7 万个小 `.npz`）
1. **一次性离线预打包为连续 Chunked Memmap**（每 1,000 局一个目录/块，约 88 个大块）：
   - 连续存储 `Wire-v3` 原始数组 + `Ext v2` 精简原始表（双方 `ext_player` + 攻防框 + 物体 `ext_obj_v2` 原始字段与合并后的真实 AABB 坐标）；
   - H200/B300 上用 **多进程 DataLoader（`num_workers = 8~16`, `pin_memory = True`, `persistent_workers = True`）** 预取，GPU 利用率拉满 `> 90%`。
2. **禁止无效镜像复制**：
   - `87,451 × 2 = 174,902` 条真实视角局，**强制 `--no-mirror`**（省一半无意义算力）；
   - 在线增强 = `input_delay ∈ {0, 1, 2, 3}` 混训 + `5%` 随机 `ext=None` dropout（保证极端断包不崩）。
3. **训练超参与稳定性（H200 / B300 BF16）**：
   - **Batch**：`batch_size = 512`（单卡 H200 显存 141GB 轻松吃下），`chunk = 64`（每步 32,768 帧），全量 1 epoch 约 `30,000 ~ 45,000` 步；
   - **优化器**：`AdamW(lr = 6e-4, weight_decay = 1e-2, betas = (0.9, 0.95))` + 线性 Warmup（2,000 步）+ Cosine Decay 到 `3e-5`，`grad_clip = 1.0`；
   - **总轮次**：**3 ~ 4 epochs**（87,451 局 × 2 视角已超过 10 亿帧，3~4 epoch 足够充分收敛且不过拟合，H200 单卡预计 **~4–8 小时**）；
   - **防 copycat 惯性**：保持 `h_dropout = 0.25`, `h_zero_prob = 0.10`，checkpoint 选优用 `change_loss + unweighted_loss`。
4. **切卡 / 符卡稀疏按键专项平衡**：
   - 对 `ChangeCard`（bit 4）与 `Spell`（bit 5）在合法可切/可放帧施加适度 `pos_weight`（如 `3.0 ~ 5.0`），并在 BC 训练结束后对 `ChangeCard`、`Spell` 和 `intent` 统一做 **训练集切面 Bias 校准**（类似现有 `calibrate_intent_bias`），使采样期望释放率精确匹配高手人类频率，彻底消灭 `change_card_f1 = 0.000`。
5. **BC 阶段挂载 3 个轻量辅助预测头（总权重 `0.10`，PPO 阶段归 0）**：
   - `aux_opp_8f` / `aux_opp_15f`（权重 `0.03 + 0.03`）：预测对手 8f / 15f 后动作大类；
   - `aux_risk_20f`（权重 `0.03`）：二分类预测未来 20f 内 `will_take_hit`、`will_be_crushed`、`will_deal_hit`（**核心梯度放大器：强迫弹幕编码器与本体攻防框学会判断真威胁**）；
   - `aux_hp_60f`（权重 `0.01`）：预测未来 60f 血量差变化（预热价值表征）。

---

## 5. 开跑 87,451 局前的「1 小时冒烟验收红线」

在 8.7 万局全部转录完成前，**先用现有 2,140 局 `ext_corpus_v1`** 跑一次完整 `v13 (d=320)` 冒烟训练（H200 上 ~15 分钟），必须全部跨过以下 **5 条硬验收线** 再启动 8.7 万局全量训练：

| 验收项 | 旧 `v10/v12` 实测现状 | `v13` 冒烟硬指标 |
|---|---|---|
| **1. 天气反事实响应** | 台风 `Δbk = -5.6%~-7.2%`；天气雨/钻尘/昙天/浓雾 `Δdir = 0.001~0.002`（几乎为 0） | 台风 `Δbk <= -12%`；天气雨/钻尘/昙天/浓雾 `Δdir` 显著提升（昙天 1 费卡释放率明显上升） |
| **2. 弹幕反事实响应** | 敌方活体弹幕注意力仅 `9%~16%`，删光贴脸 `<260px` 弹幕方向翻转仅 `10%~18%` | 敌方威胁池活跃，**删光贴脸弹幕方向翻转率 `>= 35%`**，且 `aux_risk_20f` AUC `> 0.80` |
| **3. 切卡与符卡** | 验证集 `change_card_f1 = 0.0000` | `change_card_f1 > 0.15`，`spell_btn_f1 > 0.45`，满卡可放反事实提升显著 |
| **4. 实机 0f/2f 双兼容 & CPU 耗时** | `v12` 仅 `0f`，且 `1.49 ms/帧` | `K=0` 与 `K=2` 验证集均收敛，`CPU 1-thread <= 3.0 ms/帧` |
| **5. 破防追击 & 变向首帧** | 需优于同 2,140 局基线 | `onset_dir_acc`、`onset_btn_f1`、破防 60f 追击率全面超越旧 `v12_bc_all` |

---

## 6. 建议实施步骤（分 4 步推进，零干扰当前转录进程）

1. **Step 1（协议与静态表）**：在 `soku-ai-v12` 中新增 `ExtObj v2` 解码兼容、`weather_mechanics.py`（22 维天气机制表）、`card_semantics.py`（482 张卡静态属性表）与 `(char, action)` 4,922 密集动作索引表。
2. **Step 2（`v13` 模型与缓存打包器）**：实现 `model_v13.py`（`d=320` 统一单流架构 + 敌方威胁双池注意力 + Weather FiLM + 辅助头）与 `wire_cache_v13.py`（实时/离线位等价的真实合并攻防框、4 扇区雷达、Chunked Memmap 打包与 `K ∈ {0, 2}` 混训加载器）。
3. **Step 3（反事实探针与 2,140 局冒烟）**：补齐天气/弹幕/切卡反事实探针，先在现有 2,140 局上跑通冒烟验证并确认 5 项硬指标全部过线。
4. **Step 4（87,451 局全量上 H200 / B300）**：待转录完成，一键打包 memmap，上 H200/B300 开跑全量 `v13` 通用大底座，再按需切单角色 PPO 或直接部署实机双兼容测试！

## 7. v13.1 修订（2026-12-11，Nebius 冒烟诊断后，用户批准）

冒烟诊断：模型对真人校准良好，但台风/子弹几乎不改变决策——它主要靠"复读"线索（GRU extra 里上一帧执行的键 + 自身 keyhold 计数）推断防御，天气 FiLM 退化为常数增益，子弹信息与对手历史动画冗余。修订（`model_v13.ARCH`，旧检查点按 `ARCH_LEGACY` 加载）：

| 项 | 内容 |
|---|---|
| keyhold | `s_self` / `s_opp` 不再读取 `FIGHTER_COLS` 的 `keyhold0..7`（模型侧丢列，`self` 输入正好 192 维对齐）；按住时长由 `extra[:15]` + GRU 承载 |
| 复读扰动 | 训练窗口逐帧：`extra[:15]` 以 p=0.5 置零（无方向 one-hot），以 p=0.10 换成随机合法键（均匀方向 + 同窗口随机一帧的按键组合）；验证/校准窗口干净 |
| 起始加权 | onset 帧（目标方向或按键与上一决策不同）在 intent / dir / btn 损失中权重 3（加权平均），hold 与 trigger 不加权 |
| 天气 FiLM | `film(s_weather(w) − s_weather(clear_ref))`，无 bias；`clear_ref` = 无生效天气、无预报、两个 id 均为 22（SokuLib 21 Clear + 1），晴天时 FiLM 精确为恒等，预报阶段仍调制 |
| 天气过采样 | 训练窗口按中间帧的生效天气加权：台风 13 / 晴雨 8 / 钻石星尘 15 / 曇天 2 ×3，其它生效天气 ×1.75；验证保持原分布 |
| 子弹辅助头 | 仅读敌方威胁池输出 `cat(ca, mp)`；标签 = 敌方物体攻击框首次接触我方受击框（命中/被防/擦弹都算，对手本体近战不算）的时间：{1–5, 6–12, 13–20 帧, 20 帧内无}，回合段内截断，存入标签库（`labels_v13.2`），权重 0.1 |
| h_zero | 0.10 → 0.20（不隐藏对手历史） |
| 步数 | 下一次冒烟 5,000–6,000 步（上次 20k ≈ 13.6 epoch，trigger 头过拟合） |

验收（`tools/diag_v13.py --baseline`，track F 协议，每项都给出正常输入与去除复读线索两种结果）：子弹起始防御/擦弹帧删除敌方物体后 dP(guard|graze) ≤ −0.12 且方向翻转 ≥ 20%；近身预判子集 dP(back) ≤ −0.08（去线索 ≤ −0.10）；台风 dP(back) ≤ −12%；obj_e + 雷达归因占比明显高于冒烟；另报各天气探针、卡牌/符卡 F1、风险 AUC、K0/K2、onset 指标（对 v12_bc_all 与上次冒烟），以及平均按住时长与方向变化率对比真人（检查是否变"抖"）。

## 8. v13.2 修订（2026-12-11，v13.1 冒烟诊断后，用户批准并修正）

v13.1 诊断：无标签泄漏（pending 窗口与 `env.InputDelay` 完全一致）；抖动全部来自 onset 3x 加权（等效比 2.14，校正后变化率 0.222 = 真人 0.220）；复读线索从被扰动的 `extra` 转移到从不扰动的 pending 最新槽；卡牌 F1 归零来自 onset×pos_weight 叠加（12x）与一阶校准的 Jensen 偏差；子弹信息进入威胁池（aux AUC 0.79）但策略几乎不用（ca 进入 trunk 的贡献只有 query 的 1/12）。

| 项 | v13.2 |
|---|---|
| 复读扰动 | 连续 span（几何分布，均值 12 帧，覆盖 27.5%，可从窗口前开始）；span 内 K=0 置零 `extra[:15]`，K>0 置零 `extra[:15]` 与全部 pending 键槽 `pend[4:]`（保留 K one-hot `pend[:4]`）；span 外全部干净；不再有随机合法键替换；验证/校准干净 |
| onset | 定义 = 方向变化或新按下按键（0→1），松开不算；默认不加权（`--onset-weight 1.0`），可选只加在方向损失的方向变化帧；按键/intent/hold 永不加权 |
| 卡牌 | `pos_weight` 4.0 → 2.75（按键损失不再乘 onset）；校准改为精确求解：卡牌位二分 `mean(sigmoid(z+d)) = 真人率`，intent 偏置不动点迭代使平均分布 = 真人频率 |
| 持续性偏置 | 不采用（只报告未校正的变化率，目标 0.20–0.24） |
| 威胁池 | ca / mp / bc 各自 LayerNorm 后进入 trunk；子弹头读 `cat(LN(ca), LN(mp))` |
| 门控威胁跳连 | `x = cat(proj64(cat(LN(ca), LN(mp))), stopgrad softmax(bullet))`（68 维），每个决策头（intent / dir / btn）`head_in = f + sigmoid(G x) * P x`，门初值 ≈0.5、投影小非零初始化；作为头特征尾部 `feat = cat(fusion 640, x 68)` 传递，BC、live（`LiveStep`）、PPO（`encode_actor` 在 GRU 输入之后附加、`policy_feature` 接回）一致绕过 GRU |
| 子弹过采样 | 窗口内存在"敌方物体 12 帧内接触我方受击框（标签 0/1）且对手本体不在攻击"的帧 ×2.5，与天气权重相乘，封顶 4x；验证保持原分布 |
| 标签库 | 不变（`labels_v13.2`），无需重建 |

验收（`tools/diag_v13.py --baseline <smoke> <v131>`）：在原有项目外增加 K0/K2 依赖度（最近已知决策置空、全部 pending 置空、训练扰动条件）、|K0−K2| ≤ 0.03、K0 换卡 F1 ≥ 0.15、未校正方向变化率 0.20–0.24 与按键变化率、onset 方向准确率 ≥ 0.385 / 按键 F1 ≥ 0.53、子弹探针的真实威胁子集（12 帧内真实接触）与删除全部敌方物体对照、跳连门在接触帧 vs 其它帧的平均激活、6k 步验证方向损失对比冒烟 0.512。

## 9. 设备端输入流水线（`--pipeline gpu`，2026-12-11）

冒烟 VM 上训练受 CPU 组窗口限制（14 个 worker 各 ~90%，约 10 万帧/秒，GPU 平均 ~30%）。`python/soku_ai/gpu_pipe_v13.py` 把训练列、标签库、习惯库和新的物体特征库（`tools/build_objfeat_v13.py`：每个扩展物体的触发阶段 id 与知识码，4 字节/物体）放在训练设备上；窗口采样（天气 × 子弹过采样、4 倍封顶、乘玩家权重的单一 CDF）、窗口取帧、`assemble_v13` 全部特征、复读 span、h 重置和标签查找都是批量 torch 运算，没有逐窗口 Python。验证与校准仍走 CPU `StepData`（指标不变）。

- 设备端字节：约 1.44–1.62 KB/帧 → 冒烟语料（2.41 千万帧）约 39 GB，可整体常驻 H200；8.7 万局（8.86 亿帧）约 1.4 TB，放不下 → 按块轮换：每块（1000 局）约 17 GB，按空闲显存自动决定槽位数（预留 24 GB 给训练），默认每 500 步同步换入一块。
- 正确性：同一组窗口 / span 下与 CPU `build_batch` 的所有输入和目标数组逐位一致（`tests/test_v13_gpu_pipe.py`，含轮换后）。
- 训练端：CUDA 上默认 fused AdamW；bf16 autocast 不变；`tools/bench_gpu_pipe_v13.py` 在训练机上测流水线、单独训练步、端到端吞吐、批大小与 `torch.compile`。批大小与学习率日程不变。

**无同步训练步（2026-12-11，数据流 v2）**：同一步内所有 h_zero 重置窗口共用一个切点（`--reset-cut shared`：c ~ U[8,56]，每步在主机上抽取；`grid`：{16,32,48}，用于 CUDA graphs；`independent` = v13.2 旧数据流），每个窗口仍以 20% 概率重置，其它抽样不变；GRU 由主机给出的切点分成 2 段（原来约 50 段，且每步一次 `nonzero().tolist()` 同步）。`compute_loss` 改为静态形状：各头在全部 T×B 行上计算、用浮点掩码求加权均值（与旧实现数值一致，空掩码给 0；评估仍用旧的动态版本以保留统计），one-hot 不再做范围检查同步；训练循环每 `--log-every`（默认 20）步才读回一次损失（窗口均值），GPU 流水线在旁路 CUDA stream 上与当前步重叠构建下一批。可选 `--compile-scope loss --compile-mode reduce-overhead`（整段前向+损失编译、CUDA graphs，建议配合 `--reset-cut grid`）。MHA 的 q/k/v 在 SDPA 前转为连续内存（数值不变，修复 batch 1024 编译时的步幅断言）。

**威胁跳连的数值问题（2026-12-11，用户审查 bc_v132_full）**：`skip_in(cat(LN(ca), LN(mp)))` 之后没有归一化，完整训练后跳连向量 RMS≈33（最大 101），`skip_gate` 640 个通道中 638 个饱和为 0，按键头的两个通道停在 −248 / +204（主特征 RMS 2.28），约承担 `h_btn[0]` 一半的激活；去掉跳连按键 BCE 变差 46%。推理正常，不需要重训 BC。PPO：`train_ppo.py --v13-skip-train freeze`（默认，冻结 skip_in / skip_gate / skip_proj；优化器分组不变，可续训）或 `train`。下一版架构：在 `skip_in` 之后加 LayerNorm（并可考虑限制门的初始化范围）。
