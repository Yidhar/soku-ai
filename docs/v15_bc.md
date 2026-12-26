# V15 模仿学习（BC）：在集群上怎么跑

预训练用全部 20 个角色，双方都学，按录像原本的比例取样，不给任何角色加份量。20 个角色共用一个底座，每个角色另有一份自己的小修正（总参数约 1,470 万，实战时只用其中约 580 万）。

代码不依赖 Windows 或游戏本体；`scripts/v15_*.py` 里进游戏实测的部分除外。

## 1. 环境

    git clone -b v15 https://github.com/Yidhar/soku-ai.git && cd soku-ai
    pip install torch numpy
    export PYTHONPATH=python

有 8 个数据表是从游戏文件里提取的，不进仓库，要单独拷到 `python/soku_ai/`：
`tables_v13.npz`、`tables_v14.npz`、`tables_v14_1.npz`、`tables_v15.npz`、`game_knowledge_v2.npz`、
`obj_action_index_v1.json`、`object_activation_v2.json`、`object_triggers_v1.json`。

检查装好没有（要打印网络版本，不报错）：

    python -c "from soku_ai import bc_data_v15, model_v15 as M; M.ActorV15(); print(M.VERSION)"

## 2. 生成训练数据（只用 CPU）

录像在公开数据集 `Yidhar/soku-replays-pro` 的 `blocks/` 下，84 块，共 189 GB。一块约 2.5 GB，解压后约 23.5 GB，用完可以删。

    huggingface-cli download Yidhar/soku-replays-pro --repo-type dataset --include "blocks/part0_000/*" --local-dir pro
    zstd -d --rm pro/blocks/part0_000/*.npy.zst
    python -m soku_ai.bc_data_v15 out/part0_000 --jobs 16 --blocks pro/blocks/part0_000

- 每块写到 `out/` 下自己的目录，可以按块分给多个任务同时做。同一个目录不要让两个任务一起写。
- 被打断后重跑同一条命令，只补没登记的录像。
- 估计总量：82,367 场、约 17.7 亿行、约 350–400 GB。在 Ryzen 7950X 上每个进程约每秒 670 行，全部约 730 进程小时，64 个进程约 12 小时。
- 只想先试几块也可以，块与块之间没有依赖。
- `out/*/seats.jsonl` 里带 `error` 的行是失败的录像，要看一眼数量。

## 3. 训练

    python -m soku_ai.bc_v15 out runs/bc1 --device cuda --bf16 --batch 256 --chunk 128 --steps 54000 --eval-every 2000 --resume

- 第一个参数可以是单个数据目录，也可以是装着多个数据目录的上一层。
- 每次考试后存 `latest.pt`。带 `--resume` 重启会从那里接着训，录像顺序重新打乱。
- 留出对局按玩家分：约每 50 个玩家留 1 个，留出玩家的对局不进训练。
- `--batch 256 --chunk 128` 是每步 32,768 行，17.7 亿行约 54,000 步过一遍。批次、步数、学习率都没有在 GPU 上调过，先短跑再定。
- `--batch` 至少 20：每一列固定一个角色，各角色的列数按录像行数分，同一角色的录像在它的几列之间平分，一轮里每份只看一次。
- 日志里的 `nll_by_char` 是每个角色各自的损失，用来看有没有哪个角色没学好。

## 还没验证的

- 只在 Windows + CPU 上跑过。`--device cuda` 和 Linux 都没有实际跑过。
- 读数据在 7950X 上单测是每秒约 19 万行（用 2 个核），没有和 GPU 一起测过。日志里的 `waiting` 是等数据的时间占比，超过 0.1 就说明 GPU 在空等。
- 每步要按角色分 20 组算，GPU 上会不会拖慢还没测。
- 搓招冲突规则、自己身体的信息边界只对妖梦、阿空进游戏核对过，其他 18 个角色走通用规则。每个角色抽 7 份录像查过，标签可用：搓出来的必杀标对 92%–100%（蕾米莉亚 85%，漏的都是搓招途中换边）。
- 只支持一张卡。
- 还没写：连段包种子、无预搓检查、V15 接 310 题连段考场。

本机小样本试训（只有妖梦和阿空，621 份录像、3,000 步）的结论：能学、不出错，自对弈能动能打；开卡和近身预测还没到门槛，主要差在训练量和数据量。
