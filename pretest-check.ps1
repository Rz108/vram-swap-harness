# Pre-test check: watchdog running? locks present? ledger baseline? VRAM?
Write-Host '--- powershell processes ---'
Get-Process powershell -ErrorAction SilentlyContinue | Select-Object Id, StartTime | Format-Table -AutoSize

Write-Host '--- lock files ---'
$locks = Get-ChildItem 'D:\setup\harness\*.lock' -ErrorAction SilentlyContinue
if ($locks) {
    foreach ($l in $locks) { Write-Host ("{0}: {1}" -f $l.Name, (Get-Content $l.FullName -Raw).Trim()) }
} else { Write-Host '(none)' }

Write-Host '--- watchdog process check (vram-watchdog in cmdline) ---'
$wd = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match 'vram-watchdog' }
if ($wd) { $wd | ForEach-Object { Write-Host ("PID {0}: {1}" -f $_.ProcessId, $_.CommandLine) } } else { Write-Host '(no watchdog running)' }

Write-Host '--- harness process check ---'
$hp = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match 'harness\.ps1' }
if ($hp) { $hp | ForEach-Object { Write-Host ("PID {0}: {1}" -f $_.ProcessId, $_.CommandLine) } } else { Write-Host '(no harness running)' }

Write-Host '--- trends.jsonl baseline ---'
$t = 'D:\setup\harness\reports\trends.jsonl'
if (Test-Path $t) { Write-Host ("lines: {0}" -f @(Get-Content $t).Count) } else { Write-Host '(missing)' }

Write-Host '--- latest reports ---'
Get-ChildItem 'D:\setup\harness\reports\harness-report-*.json' -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending | Select-Object -First 3 Name, LastWriteTime | Format-Table -AutoSize

Write-Host '--- VRAM ---'
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader

Write-Host '--- dataset root env (user-level) ---'
[Environment]::GetEnvironmentVariable('VRAM_SWAP_DATASET_ROOT', 'User')
