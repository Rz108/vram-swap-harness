# test-watchdog-fire.ps1 - fire-path verification for vram-watchdog.ps1
# Resets state, runs one scan against the local config (trigger_mib 0, dry-run passthrough).
# Safe to run anywhere: all paths resolve relative to this script's directory.
$ErrorActionPreference = 'Stop'

$dir = $PSScriptRoot
$config = Join-Path $dir 'watchdog-config.json'
if (-not (Test-Path $config)) { $config = Join-Path $dir 'watchdog-config.example.json' }
if (-not (Test-Path $config)) { throw "No watchdog config found in $dir" }

Remove-Item (Join-Path $dir 'watchdog-state.json') -ErrorAction SilentlyContinue
# -SkipIdleGate: the invoking agent's own inference keeps in_flight=1, so the
# watchdog pre-check would always report busy. The harness DryRun path exits
# before its own idle gate, so skipping the pre-check is safe for this test.
& (Join-Path $dir 'vram-watchdog.ps1') -ScanOnce -SkipIdleGate -ConfigPath $config
Write-Host ("watchdog exit: {0}" -f $LASTEXITCODE)
Write-Host "--- state file ---"
Get-Content (Join-Path $dir 'watchdog-state.json') -ErrorAction SilentlyContinue
Write-Host "--- watchdog log tail ---"
Get-Content (Join-Path $dir 'watchdog.log') -Tail 12 -ErrorAction SilentlyContinue
