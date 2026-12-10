param(
    [switch]$FullReimu20,
    [int]$Epochs = 3,
    [double]$Timeout = 300
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath "$PSScriptRoot\..").Path
Set-Location -LiteralPath $root

$py = 'C:\Python313\python.exe'
$logDir = Join-Path $root 'data'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logPath = Join-Path $logDir 'live_autotest.log'

$limit = if ($FullReimu20) { 20 } else { 1 }

Start-Transcript -Path $logPath -Force | Out-Null
try {
    $workers = if ($FullReimu20) { 2 } else { 1 }
    Write-Host "=== [1/3] Preparing private headless worker(s) ===" -ForegroundColor Cyan
    & $py scripts\prepare_headless.py --workers $workers
    if ($LASTEXITCODE -ne 0) { throw "prepare_headless failed ($LASTEXITCODE)" }

    Write-Host "=== [2/3] Auto-extracting Reimu replay(s) (limit=$limit) ===" -ForegroundColor Cyan
    & $py scripts\extract_replays.py --headless --character reimu --limit $limit --resume --timeout $Timeout --workers $workers
    if ($LASTEXITCODE -ne 0) { throw "extract_replays failed ($LASTEXITCODE)" }

    Write-Host "=== [3/3] Inspecting extracted shard(s) (v2 weather/combo/graze check) ===" -ForegroundColor Cyan
    $env:PYTHONPATH = Join-Path $root 'python'
    & $py -c @'
from pathlib import Path
from soku_ai.replay_ingest import load, metadata
from soku_ai.rewards import Detector
from soku_ai.telemetry import Metrics

shards = sorted(Path("data/shards_v3").glob("*.npz"))
print(f"Total shards: {len(shards)}")
assert shards, "No shards produced!"
for p in shards[:5]:
    m = metadata(p)
    frames, elo, side = load(p)
    det = Detector(0); met = Metrics()
    max_obj = max(len(f.objects) for f in frames)
    max_hits = max(max(f.players[0].hits, f.players[1].hits) for f in frames)
    max_dmg = max(max(f.players[0].damage, f.players[1].damage) for f in frames)
    weathers = sorted({(f.weather, f.displayed_weather) for f in frames})
    for a, b in zip(frames, frames[1:]):
        met.add(det.update(a, b))
    print(f"  {p.name}: frames={len(frames)} chars=({m['p1_char']},{m['p2_char']}) "
          f"elo=({m['p1_elo']},{m['p2_elo']}) max_obj={max_obj} "
          f"max_hits={max_hits} max_dmg={max_dmg} weathers={weathers[:4]}")
    print(f"    telemetry(P1): {met.report()}")
'@
    if ($LASTEXITCODE -ne 0) { throw "shard inspection failed ($LASTEXITCODE)" }

    if ($FullReimu20) {
        Write-Host "=== [Bonus] Training real Reimu BC checkpoint (epochs=$Epochs) ===" -ForegroundColor Green
        & $py -m soku_ai.train_bc data\shards_v3 --character 0 --epochs $Epochs --chunk 32 --frames-per-match 768 --out data\reimu_bc_v3.pt
        if ($LASTEXITCODE -ne 0) { throw "train_bc failed ($LASTEXITCODE)" }
        & $py scripts\verify_live_bc.py --frames 900
        if ($LASTEXITCODE -ne 0) { throw "VS COM input readback failed ($LASTEXITCODE)" }
        Write-Host "DONE! Real Reimu BC model verified in VS COM." -ForegroundColor Green
    } else {
        Write-Host "SMOKE PASS! Run again with -FullReimu20 to extract all 20 Reimu replays & train data\reimu_bc_v3.pt." -ForegroundColor Green
    }
} finally {
    Stop-Transcript | Out-Null
    Write-Host "Full log written to: $logPath"
}
