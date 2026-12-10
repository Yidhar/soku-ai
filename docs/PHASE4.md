# 异角色神经网络对手联赛

以下为从仓库根目录执行的 PowerShell **训练示例**，不是胜率报告。
四名 Boss 顺序训练；每次只开一个训练任务，避免抢占同一组原生 worker。

```powershell
$py = 'C:\Python313\python.exe'
$env:PYTHONPATH = 'python'
$ids = 1,2,4,8
foreach ($id in $ids) {
    $bc = "data/boss_${id}_bc.pt"
    & $py -m soku_ai.train_bc data/shards_v3 --init-from data/roster_bc_v3.pt --character $id --allow-transfer-overlap --out $bc
    if ($LASTEXITCODE -ne 0) { throw "BC failed: $id" }
    & $py -m soku_ai.train_ppo --fresh --p1-char $id --init-from $bc --kl-anchor $bc --schedule vscom --difficulties 3 --out-dir "data/boss_${id}_ppo"
    if ($LASTEXITCODE -ne 0) { throw "PPO failed: $id" }
}
$pool = @($ids | ForEach-Object { "data/boss_$($_)_ppo/best.pt" })
$pool += 'data/3c_stage5_exploiter/best.pt'
& $py -m soku_ai.train_ppo --fresh --p1-char 0 --init-from data/reimu_ppo_best.pt --kl-anchor data/reimu_bc_v3.pt --schedule league --opponent-pool @pool --out-dir data/phase4_league
```

- `--allow-transfer-overlap` 只放宽预训练与微调验证集之间的检查，不改变本次按录像划分的训练/验证集。若有交叠，BC 验证指标不是独立泛化成绩；用独立原生对局衡量 Boss 强度。
- PFSP 按冻结的**权重文件**而非角色编号记账，同角色的多个快照可独立采样。默认联赛同时保留 COM worker；要全员神经网络对打可设 `--com-fraction 0`。
- 用 `scripts/eval_lunatic.py --checkpoint ... --p1-char 0 --target data/boss_4_ppo/best.pt --matches 10 --use-macro` 独立评测灵梦对帕秋莉。省略 `--target` 即为 COM；显式传 `--opponents` 可更换 COM 阵容。
- 角色随 PPO 任务续训；切换 P1 或重用权重创建 exploiter 时，用新的输出目录及 `--fresh`。
