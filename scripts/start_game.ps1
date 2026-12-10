param([switch]$BCPreview)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath "$PSScriptRoot\..").Path
$runtime = Join-Path $root 'runtime'
if ($BCPreview) {
    & 'C:\Python313\python.exe' "$PSScriptRoot\prepare_gui_preview.py"
    if ($LASTEXITCODE -ne 0) { throw 'GUI preview preparation failed' }
    $runtime = Join-Path $root 'runtime_gui_fixed'
    # ProcessStartInfo avoids changing the invoking shell or any INI.
    $si = New-Object System.Diagnostics.ProcessStartInfo
    $si.FileName = Join-Path $runtime 'th123.exe'
    $si.WorkingDirectory = $runtime
    $si.UseShellExecute = $false
    $si.EnvironmentVariables.Remove('SOKU_BATCH_REP')
    foreach ($name in 'VSCOM_SMOKE','RL_LOCKSTEP','MATCH_MODE','P1_CHAR','P2_CHAR','COM_DIFFICULTY') {
        $si.EnvironmentVariables.Remove("SOKU_BRIDGE_$name")
    }
    $si.EnvironmentVariables['SOKU_BRIDGE_MODE'] = 'agent_control'
    $si.EnvironmentVariables['SOKU_BRIDGE_SIDE'] = '0'
    $si.EnvironmentVariables['SOKU_BRIDGE_PORT'] = '17023'
    $si.EnvironmentVariables['SOKU_BRIDGE_HEADLESS'] = '0'
    $si.EnvironmentVariables['SOKU_BRIDGE_FAST_REPLAY'] = '0'
    [void][System.Diagnostics.Process]::Start($si)
    return
}
if (-not (Test-Path -LiteralPath $runtime)) {
    & 'C:\Python313\python.exe' "$PSScriptRoot\prepare_runtime.py"
    if ($LASTEXITCODE -ne 0) { throw 'Isolation setup failed' }
}
# Do not allow a junction or a partially prepared game directory.
$dir = Get-Item -LiteralPath $runtime
if ($dir.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Refusing linked runtime' }
if (!(Test-Path -LiteralPath "$runtime\.soku-isolated")) { throw 'Missing completed isolation marker' }
Start-Process -FilePath "$runtime\th123.exe" -WorkingDirectory $runtime
