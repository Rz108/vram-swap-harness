# probe-status.ps1 -- inspect /v1/status shape (activity/in_flight fields)
$ErrorActionPreference = 'Stop'
$base = 'http://127.0.0.1:8083'
try {
    $s = Invoke-RestMethod -Uri "$base/v1/status" -TimeoutSec 10
    Write-Host '--- /v1/status (compressed) ---'
    $s | ConvertTo-Json -Compress -Depth 6
    Write-Host '--- activity ---'
    $s.activity | ConvertTo-Json -Compress
} catch {
    Write-Host "status probe failed: $($_.Exception.Message)"
}
try {
    $m = Invoke-RestMethod -Uri "$base/api/monitor" -TimeoutSec 10
    Write-Host '--- /api/monitor ---'
    $m | ConvertTo-Json -Compress -Depth 6
} catch {
    Write-Host "monitor probe failed: $($_.Exception.Message)"
}
