# Mushin · 无心

《东方非想天则》（Touhou Hisoutensoku 1.10a）的对战 AI。先从八万多局高手录像里模仿真人，再靠自我对战变强，最后在真实游戏里和人打。

*A fighting-game AI for Touhou Hisoutensoku: imitation learning from 80k+ expert replays, then self-play PPO, playing in the real game through a native bridge. Docs are in Chinese.*

「无心」取自武道：不加思索，凭练出来的反射出手。

## 现状

| 版本 | 内部代号 | 状态 |
|---|---|---|
| **Mushin 1** | V14.1 | 模仿学习基模已发布：[Yidhar/mushin-1-base](https://huggingface.co/Yidhar/mushin-1-base)，20 个角色共用。没有经过强化学习，单独拿去对战并不强 |
| 下一代 | V15 | 开发中，在 `v15` 分支。代码和训练脚本写完了，只做过小样本试训，正式模仿学习还没跑，没有可用的权重 |

录像数据集：[soku-replays-pro](https://huggingface.co/datasets/Yidhar/soku-replays-pro)（V15 用）、[soku-replays-pro-v14](https://huggingface.co/datasets/Yidhar/soku-replays-pro-v14)（Mushin 1 用）。

## 怎么工作

```
录像 ──► 特征 ──► 模仿学习 ──► 自我对战 PPO ──► 权重
                                                 │
游戏 ──► soku_bridge.dll ──► 特征 ──► 网络 ──► 按键 ──► 游戏      每秒 60 次
```

- **桥**（`cpp/soku_bridge`）是装在游戏里的模块，每帧把双方状态、物体、天气从本机端口送出来，再把按键送回去。不识别屏幕，也不从外部读内存。
- **特征**在录像和实战里走同一套规则，保证训练时看到的和上场时看到的一样。
- **网络**是带记忆的小模型，在 CPU 上就能跟上 60 帧。

### V15 改了什么

目标是打得像人，而不是靠超人的反应。

- **看对手有延迟。** 对手的画面晚 10–14 帧才看到，每场随机抽一个值；自己的身体是即时的。打中还是被防，要等 9 帧才知道结果。
- **预判单独学。** 有一组输出专门猜对手现在和 8、16 帧后在做什么、会不会开符卡，猜的结果交给决策用。
- **搓招按真人的步骤来。** 先决定搓哪个指令，搓到最后一下再决定出 B、出 C、继续等，还是不出了。
- **20 个角色共用一个底座**，每个角色另有一份自己的小修正。上场时合并成一个角色的网络，不增加计算量。

## 快速开始

### 只想看看模型

到 [mushin-1-base](https://huggingface.co/Yidhar/mushin-1-base) 下载，页面里有独立的模型代码和冒烟测试，不需要这个仓库，也不需要游戏。

### 训练 V15 的模仿学习（Linux + GPU）

```bash
git clone -b v15 https://github.com/Yidhar/soku-ai.git && cd soku-ai
pip install torch numpy zstandard huggingface_hub

export WORK=/big/disk/v15 GPUS=0,1,2,3,4 TABLES=/path/v15_game_tables.tar.gz
bash scripts/v15_bc.sh data     # 下载录像、生成训练数据，只用 CPU
bash scripts/v15_bc.sh try      # 先跑 300 步，看速度和显存
bash scripts/v15_bc.sh train    # 5 个 epoch，每个存一份
```

每一步中断后重跑同一条命令就会接着做。硬盘、内存、用时和还没验证的地方见 [docs/v15_bc.md](https://github.com/Yidhar/soku-ai/blob/v15/docs/v15_bc.md)。`TABLES` 是从游戏里导出的数据表，没有它跑不了，见「仓库里没有的东西」。

### 让 Mushin 1 上场打（Windows）

需要游戏本体（1.10a，带 SokuModLoader 的整合包）、Visual Studio 的 x86 C++ 工具链、Python 3.13 和 `torch`、`numpy`，还要有全套数据表。其中两个表外人暂时拿不到，见「仓库里没有的东西」。

1. 改两处写死的路径：`scripts/build.cmd` 里的 Visual Studio，`scripts/prepare_runtime.py` 里的整合包 `PACK`；`scripts/start_game.ps1` 里的 Python 路径也要对得上。
2. 按[模型页](https://huggingface.co/Yidhar/mushin-1-base)的说明把权重转成 `mushin-1-base.pt`，数据表放进 `python/soku_ai/`。
3. 编译、复制一份独立的游戏目录（不会改动原来的整合包），启动：

```powershell
git submodule update --init
.\scripts\build.cmd
python scripts\prepare_runtime.py
python scripts\set_bridge_mode.py --mode agent_control --side 0
$env:SOKU_BRIDGE_EXT = "1"
.\scripts\start_game.ps1
```

4. 进 VS COM 选好角色，另开一个终端：

```powershell
$env:PYTHONPATH = "$PWD\python"
python scripts\run_agent.py --policy bc --checkpoint mushin-1-base.pt --ext --loop
```

`--loop` 打完一场接着等下一场，`Ctrl+C` 退出。每个角色用不同权重时，把 `char_0.pt` … `char_19.pt` 放进一个目录，改用 `--model-dir`。这个客户端目前只认 V14 的权重。

## 仓库里没有的东西

- **游戏本体和录像文件。** 游戏请自备，录像在上面的数据集里。
- **权重。** 在 Hugging Face 上。
- **从游戏文件导出的数据表。** 内容来自游戏本身，不放进仓库。`tools/build_*.py` 能从你自己的游戏文件导出大部分，`tables_v14_1.npz` 可以在模型页下载。`obj_action_index_v1.json` 和 `object_activation_v2.json` 还没有附生成脚本，所以外人暂时不能完整复现训练，也不能直接让它上场。

## 目录

| 目录 | 内容 |
|---|---|
| `cpp/soku_bridge` | 游戏里的桥：协议、源码、编译配置 |
| `vendor/SokuLib` | 上游依赖（子模块） |
| `python/soku_ai` | 特征、网络、训练、实战。文件名带版本号，V15 的都以 `_v15` 结尾或 `v15_` 开头 |
| `scripts` | 命令行入口：编译、准备游戏目录、抽取录像、训练、上场 |
| `tools` | 导出数据表、测速、诊断 |
| `tests` | 测试。一部分要用本机的游戏或录像缓存，没有时会跳过或失败 |
| `docs` | 文档 |

V15 的代码（在 `v15` 分支）从哪里读起：`perception_v15.py`（什么时候能看到什么）→ `v15_action.py`（怎么出招）→ `features_v15.py` → `model_v15.py` → `bc_v15.py`（训练）、`live_v15.py`（实战）。每个文件开头都有说明。

## 文档

- [V15 模仿学习：在集群上怎么跑](https://github.com/Yidhar/soku-ai/blob/v15/docs/v15_bc.md)
- [架构和线协议](docs/ARCHITECTURE.md)：桥的字段、时序。写于早期，协议部分仍可参考
- V13：[架构规格](docs/v13_architecture_spec.md)、[联机延迟](docs/v13_delay_netplay_proposal.md)、[联赛设计](docs/v13_league_population.md)
- 更早的阶段报告：[3A](docs/PHASE3A.md)、[3B](docs/PHASE3B.md)、[3C](docs/PHASE3C_REPORT.md)、[4](docs/PHASE4_REPORT.md)、[5](docs/PHASE5_ROSTER.md)、[7](docs/PHASE7_PURE_SELFPLAY.md)、[验收记录](docs/VALIDATION.md)。里面的命令和模型多半已经过时，只作记录

## 版本和分支

- 对外的名字是 **Mushin + 代数**，特征或网络换代时才加一。v10–v14 是改名前的内部代号，代码和文件名里还在用。
- `main` 是 Mushin 1（V14.1），`v15` 是正在开发的下一代，`v12`、`v13` 是旧版存档。
