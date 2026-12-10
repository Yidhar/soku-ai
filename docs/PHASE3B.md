# Phase 3B：Reimu 锁步 KL-PPO 验收与 3C 交接

基线 `3da12c4`。本阶段交付的是能训练、能独立评测、能恢复的闭环，**不是已达成稳赢或无伤的模型**。游戏、权重、完整日志仅留在本机；可随 Git 复核的数值见 [实测记录](PHASE3B_METRICS.json)。

## 实机结果：先看战绩，再看吞吐

同一套评测脚本、固定对手顺序、P1 灵梦、Lunatic、两个无头 worker。两组都用 seed=7 的策略采样、温度 1、关闭意图宏；这里的基线不是 3A 单局温度 0.6 的演示。原生 RNG 不可设种子，两组不是相同随机数的配对实验。

|P1:P2|BC v3|四路冒烟 PPO（12,288 帧）|
|---|---:|---:|
|灵梦 / 魔理沙 / 咲夜 / 帕秋莉|2:0 / 2:1 / 0:2 / 0:2|2:1 / 1:2 / 0:2 / 0:2|
|BO3 胜 / 总局；回合胜 / 总回合|2/4；4/9|1/4；3/10|
|无伤赢回合；赢回合平均剩余 HP|0；2,384.25|0；931.00|
|平均终回合 HP 差；平均距离|-2,767.22；411.38|-2,689.00；410.14|
|实际出招熵（bit）；Top 3 占比|4.303；41.30%|4.215；40.88%|
|空灵帧；己 / 敌碎珠|5.24%；6 / 2|5.52%；5 / 1|
|擦弹反击率；平均多段连段伤害|3.68%；828.38|0.52%；790.97|
|锁步帧；整套评测耗时|43,870；39.12 s|49,435；42.16 s|

另有一次较早的三次更新试跑，其 checkpoint 在开宏的四局评测中为 **0/4**（`data/phase3b_ppo_eval.json`）。不混入上表的相同开关对照，不按短测胜率宣称提升。

**训练：** 每个 worker 独立游戏、独立 Python 进程、单线程推理；learner 为 8 线程 CPU，chunk=32、每 minibatch 8 个 chunk、2 epoch。四路为 2 COM + 2 自博弈；六路为 3 COM + 3 自博弈。表中梯度范数在裁剪前，KL 为更新中各 minibatch 的解析 KL 均值（不是旧策略/新策略的采样近似），策略/价值 loss 未合并。

|worker × T|更新|采样 s|更新 s|KL|策略 loss|价值 loss|梯度范数|
|---|---:|---:|---:|---:|---:|---:|---:|
|4 × 1024|1|15.257|0.910|0.000260|-0.001854|0.001637|1.022|
|4 × 1024|2|2.624|0.906|0.000631|-0.001505|0.001101|1.215|
|4 × 1024|3|2.623|0.970|0.001163|-0.002011|0.001375|1.144|
|6 × 1024|1|15.971|1.349|0.000982|-0.002465|0.001639|1.153|
|6 × 1024|2|2.250|1.513|0.002533|-0.002338|0.001479|1.178|

* 四路 12,288 帧 / 24.380 s = **504.0 FPS**；六路 12,288 帧 / 22.556 s = **544.8 FPS**。计时从建 sampler 池到所有 worker 关闭，含选人、Python worker 启动、IPC、采样、更新、checkpoint 写盘和回收，不含编译/部署及解释器导入。四路热更新 1,133–1,157 FPS，六路第二次 **1,623 FPS**。这不是持续百万帧吞吐承诺：换局与验证都拉新进程。
* 四路权重：`data/phase3b_verified/latest.pt`。续训到新目录 `data/phase3b_resume`，保留 12,288 起点，追加 26,624 帧，抵达 **38,912 / update 16**。实测跨局更换 PID；一个历史快照的 PFSP 记录为 **[1 胜, 1 局]**。独立两局 Lunatic 验证 0/2，生成 best；“best”只代表该训练流已经验证的版本。含验证与所有重启，续训为 262.2 FPS（两路）。
* 固定 target 的 Exploiter 实际训练 256 帧，另打一场完整的 target 自博弈验证（1/1），写出 `data/phase3b_exploiter/best.pt`。六路训练实际加载了这个 Exploiter：三路 COM 对角色 6、4、17，三路 PFSP 分别抽到 Exploiter、BC、BC。短测不证明找到了可泛化的漏洞。
* 用 `scripts/verify_battle.py` 走 **run_agent 的实际推理函数**，PPO 对 Lunatic 妖梦 0:2；原生难度回读 3、8,497 帧、5.797 s 战斗时间、5,599/5,672 个非零命令与下一帧回读完全匹配（含开场/结算段）。这是前台客户端同一策略路径的实机检查，并非打开或接管了用户现有 GUI。
* 六个带标记的私有目录均已就绪。保持原生进程级 clean-exit；没有同进程再战改造。只给显式 `learner_wait=True` 的私有锁步训练进程将读指令上限从 10 s 调到 300 s，**不是解锁/跳过任何一个 frame barrier**。评测和 3A 故障测试仍用 10 s。

## 回收与回归检查

**课程与异常路径补测：** Normal 两路实际生成 256 帧训练数据，独立两局验证为 0/2，正确维持 stage 0，没有降低阈值制造晋级。另在 worker5 的真实游戏主动抛出客户端异常，记录为 `pid=58964 exit=0 socket=None job_stack=None`。本轮结束时只读检查现存游戏进程，只剩既有 GUI（PID 118988）；未连接、未强杀它。

完整 pytest **64 passed**。旧测试未修改。新增测试区分了 socket 契约/数值梯度验证与上述真实游戏数据，覆盖 KO/换回合两次 recurrent reset、跨 worker GAE、ego 镜像、校正后的解析 KL、宏中间帧零策略梯度、含不同弹体长度的批量更新、PFSP/课程和 optimizer/前台加载兼容性。

## 对齐与奖励约定

1. Actor 从 Delay(14) 的本方公平视图编码，Critic 从同序号未延迟视图编码；不会将特权特征送入 Actor。方向/六位独立 Bernoulli 按键/意图均在 ego 空间采样及求联合 log-prob，只有交给本方 Macro 前才转成世界方向。动作不是重新从实际下发的世界按键反推。P2 有自己的视图、朝向、宏与 GRU。PPO 不额外补按键。
2. 行为、更新和冻结 BC 三头都用 `human_policy_logits`，权重只校正一次；KL 是分类方向、六个 Bernoulli 的和、分类意图的正向 KL（policy || human）。冻结锚点有独立递归历史。PPO checkpoint 保留同一 logit 参数化及权重元数据。导入的锚点、对手、固定 target 按文件 SHA-256 固化，其他 run 覆盖 latest 不会改动本轮对手。
3. 每条 worker 链独立 bootstrap。KO、原生换回合、终局或 horizon 切 trace、清空递归状态；新回合由 env 重建延迟/宏。TBPTT 以行为时 chunk 首隐态初始化，批内逐步应用 reset，绝不把两个 worker 的轨迹拼成一条。宏队列非空的帧仍观察、推进 GRU、拟合价值，但不进入策略目标、KL、熵或优势归一化。GAE γ=.995、λ=.95，clip=.2，梯度全局范数裁剪 .5。
4. `Reward` 原样保留。`RLReward` 以 ±1 回合、±0.5 BO3、胜方余血 ×.20、满血胜额外 .45 为主要结果项。确认伤害按 .55 缩放，承伤权重 1.25；擦弹后 12 帧内的命中 +15%，多段伤害加成上限 20%，无命中没有这两类奖励。12 次起手窗口衰减复读伤害；破敌珠 / 自碎珠每颗 ±.15。空灵罚的是低灵下短窗口内重复且无效的 B/C/符卡请求，不是空灵状态本身。边缘/后退消极须持续才罚。Exploiter 额外对**已命中伤害**加 .12 × dealt/10000。
5. Metrics 的 `entropy/top3` 按实际攻击动作起手数，不是网络输出熵；策略三头熵另报（nat）。空灵是全部锁步帧中 spirit<200 的比例；宏率是非零意图起手数 / 队列可决策帧；平均血差、余血取回合结果，不取重置后的血量。完美率是无伤赢回合 / 已完回合。没有分母时记录 null，不把尚未打完的 BO3 当负场。批次合计基于分子/分母，不平均各 worker 的百分比。`Metrics.report()` 保持旧接口精确兼容，3B 使用 `report(extended=True)`。

## 3C 命令（PowerShell，项目根目录）

先在对应 worker **没有运行时**编译/同步；不动原包，不给 GUI 加空渲染器。每个命令是独立执行的一行。

```powershell
$py = 'C:\Python313\python.exe'
.\scripts\build.cmd
& $py scripts/prepare_headless.py --workers 6 --sync-binaries
& $py -m pytest -q
& $py scripts/eval_lunatic.py --checkpoint data/reimu_bc_v3.pt --matches 4 --workers 2 --output data/baseline_lunatic.json
```

**先用课程建立基本胜率**。以下是这台机器的建议起点，不是经超参搜索得到的最优解。每个新目录拒绝误覆盖；本机已有的 3B 冒烟目录不要当新目录。

```powershell
& $py scripts/train_ppo.py --init-from data/reimu_bc_v3.pt --kl-anchor data/reimu_bc_v3.pt --out-dir data/3c_course --schedule vscom --difficulties 1,2,3 --opponents 0,1,2,4,5,6,15,17 --workers 6 --rollout-steps 1024 --train-threads 8 --epochs 2 --batch-chunks 8 --lr 3e-5 --kl-coef .08 --kl-final .025 --anneal-steps 3000000 --updates 500 --eval-every 50 --eval-matches 16 --promote-rate .75 --promote-streak 2 --snapshot-every 50
& $py scripts/train_ppo.py --init-from data/3c_course/latest.pt --out-dir data/3c_course --updates 250
```

首次示例预算为 3,072,000 帧；`--updates` 是**新增**次数。晋级只看同一难度连续独立验证，而非训练 rollout 的短窗口胜率；best 按难度、BO3 胜率、平均终回合血差排序。验证前先 bootstrap 并关闭训练局，不把被中止的局计为 PFSP 胜负，用原有槽位打**新的完整 BO3**。`--eval-every 0` 适用于计时，不产生 best 或晋级。checkpoints 恢复学习步数、optimizer、快照战绩、课程和 learner RNG，而非恢复游戏中途存档；保留所引用的快照目录。

**再训练固定靶的破局者，加入混合联盟**。下列命令依次执行，共享同一组 worker，不能同时占用。切换任务用 `--fresh` 表示继承权重但不继承旧任务的选模、优化器与战绩。联盟默认 COM 打 Lunatic，自博弈为灵梦镜像；PFSP 用带 Beta(1,1) 平滑的落败概率平方加保底权重，每局重新抽。

```powershell
& $py scripts/train_ppo.py --fresh --init-from data/3c_course/best.pt --target data/3c_course/best.pt --kl-anchor data/reimu_bc_v3.pt --out-dir data/3c_exploiter --schedule exploiter --workers 6 --updates 100 --eval-every 25 --eval-matches 8
& $py scripts/train_ppo.py --fresh --init-from data/3c_course/best.pt --kl-anchor data/reimu_bc_v3.pt --opponent-pool data/3c_exploiter/best.pt data/3c_course/best.pt --out-dir data/3c_league --schedule league --com-fraction .5 --workers 6 --rollout-steps 1024 --updates 500 --eval-every 50 --eval-matches 16
& $py scripts/eval_lunatic.py --checkpoint data/3c_league/best.pt --matches 40 --workers 6 --use-macro --output data/league_lunatic_macro.json
```

对 BC 也跑同样的宏开关、温度、对手和局数。额外用 `--deterministic` 测贪心，不能将该结果与随机采样混为一组。验证不只看 BO3：按角色分层复核，跟踪无伤、余血、碎珠、空灵、出招熵和 Top 3。若胜率升而出招集中或空灵明显恶化，不直接晋升为演示权重。3B 没有测得长期“稳赢”或“绝不空灵”。

**前台演示**：由用户在交互桌面启动/选局（已有会话不强退）。用 `start_game.ps1 -BCPreview` 选择隔离的 `runtime_gui_fixed`；进入本地 VS COM、P1 灵梦后只连一个客户端：

```powershell
& $py scripts/run_agent.py --policy ppo --checkpoint data/phase3b_verified/latest.pt --temperature 1 --btn-temperature 1 --use-macro --port 17023
```
