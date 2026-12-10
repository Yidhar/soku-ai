# Phase 3A 实机验收 · 2026-12-05

基线 `1c01d85`；数据、游戏副本和 PE 均为本机产物，不进入 Git。
下列对局来自隐藏桌面的真实 1.10a 子进程，不是 mock。性能口径区分了回放、轻量控制器和神经网络。
注：首达两胜就是完整 BO3，2:0 不会再打第三回合。

## 工具链、部署与数据

* MSVC 14.44 x64→x86，`scripts/build.cmd --clean`。dumpbin：两个 DLL 及 wire_fixture 为 14C / 10B PE32。
  bridge 的导出为 CheckVersion / Initialize / getPriority；null 为 SokuNullCreate9 / SokuNullEffect。
  四个标记过的无头树分别部署 bridge+null；GUI 只更新 bridge，绝不加载空渲染器。
  七项启用清单：bridge、FixMeiling236、MemoryPatch、SokuDirectXOptimizations、th123intl、WindowResizer、ReplayLabelEx。
* 4 worker 重采 20/20 局灵梦：245,871 帧 / 51.75 s = 4,751.0 FPS。
  续采其余 99/99 局：1,120,036 帧 / 248.51 s = 4,506.9 FPS。合计 **119 局、1,365,907 帧**。
  每局验证原始 SHA、双方角色、帧连续、终盘比分及进程退出码后发布至 `data/shards_v3`；未覆盖旧分片。
* 独立复核：清洁重编后由 worker2 再次播放 5873649，12,424 帧的原始 wire 与训练分片逐字节一致。
* 20 局灵梦双侧的真实极值：spirit 0..1000、maxSpirit 400..1000、spiritRegenDelay 0..140、
  timeWithBrokenOrb 0..4799、groundDashCount 0..1。5873649 / seq 3894 的 P2：spirit=800、
  maxSpirit=800、delay=0、brokenTimer=5、groundDashCount=1，随后修复计数按 10、15、20 上升。

## 原生锁步对战

相同轻量控制器，灵梦 vs 魔理沙；每局独立启动。FPS 是从首帧到终盘退出确认的单 worker
Python+桥接+原生战斗吞吐，不含拉起进程和选人。开局另列，**不把这些局算作 BC 战绩**。
难度是从持有句柄的子进程读取 008971D4 的实际 DWORD，而非回显请求参数。

|读回难度|比分（P1:P2）|steps|FPS|开局 s|P2 攻击动作切换数|
|---|---:|---:|---:|---:|---:|
|3 Lunatic|2:0|9461|7358.0|11.005|96|
|3 Lunatic|1:2|12099|6623.6|10.569|147|
|0 Easy|2:0|5893|7145.7|11.126|13|
|0 Easy|2:0|8041|7540.1|10.990|17|

攻击动作切换定义为新 action ≥300 且不同于上帧；上述对照不是固定 RNG 种子的配对实验。
四局 maxSpirit=1000、timeWithBrokenOrb=0；delay 最大分别 119、119、119、120。不能据此假称每局都有碎珠。

* **2P**：非默认角色 6 vs 1，mode=3，8481 steps、5544.8 FPS、2:0。
  在连续活动状态 (matchState 2→2) 里，7896 帧双边命令彼此不同：
  **7896/7896 两侧均与下一帧游戏 keyMap 完全一致，交换匹配 0**。
  开场 (0→0) 的 59 个样本没有一帧双侧执行；结算 (3→3) 为 137/280。
  因而“锁步”是每个 seq 均有屏障，不是声称引擎在所有过场执行了按键。
* **reset**：同一 worker 1、角色 0 vs 19，连续五局完整 2:0，PID 各不相同，steps
  5938 / 4858 / 4571 / 4666 / 5147。开局用时 10.825 / 10.660 / 10.897 / 10.707 / 10.697 s；
  FPS 7402.5 / 7419.5 / 7533.1 / 6977.6 / 5685.4。五次终盘主动关闭、五次正常退出。
  这是进程级回收验证，不是同进程无泄漏或同种子再战证明。
* **故障路径**：真实 P1=2、P2=3、Hard。不给动作 200 ms 或只给半包再等 150 ms 均无新 Frame；
  补齐才从 seq 1 到 2。重发旧 seq 返回子进程错误 76（0.021 s）；不回指令错误 74（10.021 s）。
  早停/换局有独立 CLOSE，错误路径只回收拥有的句柄。

## BC、留出验证与文件交接

最终文件为 `data/reimu_bc_v3.pt`，SHA-256
`a76c3f60f9e528ed17dcb2981899af90b5007f325b84aba0e2e9060b53ee9e15`。
`data/reimu_bc_v3_reimu_only.pt` 是未经过全角色迁移的可用对照。原始数值、分母、全局部扰动与原生自博弈运行见
[PHASE3A_METRICS.json](PHASE3A_METRICS.json)。以下均为验证集，未声称另有未参与选模的测试集。

1. 灵梦 20 个 match_id 按 seed=7 分为训练 16、验证 4，内战两侧不拆开。CPU、d=64、chunk=64、D=14、
   无重复镜像。第一轮普通权重 14 epoch（每局预算 2304 帧），尽管意图准确率 99.61%，正例召回为 0。
   继而用实际训练局动作频率平衡联合 CE，校正 623 滚动与原生动作槽歧义，8 epoch、每局 4096 帧，形成纯灵梦对照。
2. 从对照出发，全角色 115 个 match_id 训练 2 epoch、每局预算 768；**从第一步就排除相同的四个灵梦验证局**。
   选中的全角色 epoch 的 8 类真实训练标签数依次为 170534 / 37 / 13 / 31 / 29 / 202 / 139 / 105。
   随后只用灵梦训练局微调 5 epoch、每局 4096 帧，取固定验证片段 loss 最低的 epoch 2。
   20 局灵梦自身的 22 真实正例数为 0；例如 1299511/P1/seq 387 是**魔理沙**的 22 反标，不能算作灵梦会用 22 的证据。
3. 权重选择有取舍。迁移版在整份留出集的联合 loss 和 button F1 更好，且全角色阶段八类均有正样本；
   纯灵梦版的方向起手和意图正例召回更好。两份都保留，不以总体准确率掩盖稀有类问题。

|评估|实际样本|联合 loss|onset_dir_acc|button F1|intent acc|意图正例精确命中/实际正例|
|---|---:|---:|---:|---:|---:|---:|
|最终版，选模片段|15,576|2.892971|28.46%|0.219683|98.14%|7/58|
|最终版，完整留出|37,413|3.206709|26.44%|0.227336|98.20%|9/146|
|纯灵梦对照，完整留出|37,413|3.264637|29.07%|0.209474|97.27%|16/146|

完整留出上的最终版方向准确率 64.58%，button precision/recall=80.44%/13.24%。
训练头原始 argmax 的 552 个非 none 预测中，9 个在正确起手帧上匹配到正确类别（1.63%）。
因此默认直接策略；`--use-macro` 才开启宏，采样前消除意图类权重导致的先验偏移。缺少某一招的真实正例不能凭模型形状补上。

**固定历史状态的干预**：对同一留出片段先预热延迟和 GRU，再单独改变一个因素。平均绝对 logit 变化：
改双方旧键 **0**（156 对，最大也为 0）；移动对手 0.046286（156 对）；移除敌弹 0.061554（80 对）；
改变自身灵力 0.083973（156 对）。对应概率也非零。此处验证策略输出依赖观测，不证明学会最佳回灵时机。

**真实下场**：最终 BC、--use-macro 等价的采样、方向/按键温度 0.6/1.0，灵梦 vs Lunatic 魔理沙 **0:2**。
7935 steps / 5.2755 s = **1504.1 FPS**，不含 11.053 s 开局；实际选到 1 次 236 与 4 次 66 宏起手。
双方实际 maxSpirit=800..1000、spiritRegenDelay=0..119、timeWithBrokenOrb=0..4795。
这不是稳赢、无伤、对战熵或宏成功率的证明；它验证的是可用作 3B 先验的神经策略确实在线运行。

**部署核验**：clean build 后 bridge SHA-256
`e45aa5e0dd2a47ea44f03017b8463c221fc1f46ab4acb9852684d21129cd90b4`（五份一致），
null SHA-256 `701ef4c4d375a175044325e5109f5bcdf6e2d3f364072fad5704ccc4ff4b36b1`（四份一致）。
所有本轮创建的游戏进程已回收。验收前已有的 GUI PID 118988 没有被强杀；其旧 DLL 映射保留，
下次启动才加载新 DLL。因此不能断言整台机器的 th123.exe 数量为零。

## 复测

```powershell
.\scripts\build.cmd --clean
C:\Python313\python.exe scripts/prepare_headless.py --workers 4 --sync-binaries
C:\Python313\python.exe scripts/prepare_gui_preview.py --sync-binaries
C:\Python313\python.exe -m pytest -q
C:\Python313\python.exe scripts/verify_barrier.py --worker 1
C:\Python313\python.exe scripts/verify_battle.py --difficulty 3 --p2-char 1 --matches 2
C:\Python313\python.exe scripts/verify_battle.py --mode selfplay --p1-char 6 --p2-char 1
C:\Python313\python.exe scripts/verify_battle.py --difficulty 3 --p2-char 1 --checkpoint data/reimu_bc_v3.pt
C:\Python313\python.exe scripts/audit_bc.py
```

局限：原生 RNG 不由 Python 设置。10–11 秒的新进程/原生选人开销不能按战斗 FPS 摊掉。
后续 PPO 应复用整局、异步并行重置；不要把 Actor 的旧键或特权 Critic 帧塞回策略。
