# V15 模仿学习（BC）：在集群上怎么跑

第一版只训妖梦（5）和阿空（18），对手不限。代码不依赖 Windows 或游戏本体；`scripts/v15_*.py` 里进游戏实测的部分除外。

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
- 估计总量：约 2.04 亿行、约 50 GB。在 Ryzen 7950X 上每个进程约每秒 650 行，全部约 87 进程小时。
- `out/*/seats.jsonl` 里带 `error` 的行是失败的录像，要看一眼数量。

## 3. 训练

    python -m soku_ai.bc_v15 out runs/bc1 --device cuda --bf16 --batch 256 --chunk 128 --steps 30000 --eval-every 1000 --resume

- 第一个参数可以是单个数据目录，也可以是装着多个数据目录的上一层。
- 每次考试后存 `latest.pt`。带 `--resume` 重启会从那里接着训，录像顺序重新打乱。
- 留出对局按玩家分：约每 50 个玩家留 1 个，留出玩家的对局不进训练。
- `--batch 256 --chunk 128` 是每步 32,768 行，2.04 亿行约 6,200 步过一遍。批次、步数、学习率都没有在 GPU 上调过，先短跑再定。

## 还没验证的

- 只在 Windows + CPU 上跑过。`--device cuda` 和 Linux 都没有实际跑过。
- 读数据的速度没有按 GPU 的需要测过。日志里的 `waiting` 是等数据的时间占比，超过 0.1 就说明 GPU 在空等。
- 只支持一张卡。
- 还没写：连段包种子、无预搓检查、V15 接 310 题连段考场。

本机小样本试训（621 份录像、3,000 步）的结论：能学、不出错，自对弈能动能打；开卡和近身预测还没到门槛，主要差在训练量和数据量。
