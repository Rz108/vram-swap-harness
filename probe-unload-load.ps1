# Probe: does /v1/models list without a model loaded? Does /v1/chat/completions
# return a clean error while unloaded? (Determines what the watchdog can use
# as its idle probe.)
$ErrorActionPreference = 'Continue'
$base = 'http://127.0.0.1:8083'

function Invoke-Control {
    param([string]$Url)
    try {
        $r = Invoke-RestMethod -Uri $Url -Method Post -ContentType 'application/json' -Body '{}' -TimeoutSec 120
        Write-Host "  response: $($r | ConvertTo-Json -Compress)"
        return $true
    } catch {
        $resp = $_.Exception.Response
        if ($resp) {
            $code = [int]$resp.StatusCode
            $body = ''
            try { $body = (New-Object System.IO.StreamReader($resp.GetResponseStream())).ReadToEnd() } catch {}
            Write-Host "  HTTP $code : $body"
            return $code
        } else { Write-Host "  ERROR: $($_.Exception.Message)"; return -1 }
    }
}

# 1. unload
$unloaded = $false
for ($i = 1; $i -le 10; $i++) {
    $code = Invoke-Control "$base/unload"
    if ($code -eq $true) { $unloaded = $true; break }
    if ($code -eq 409) { Start-Sleep 3; continue }
    break
}
if (-not $unloaded) { Write-Host 'UNLOAD NOT CONFIRMED'; exit 1 }
Start-Sleep 5

# 2. probe endpoints while unloaded
Write-Host '--- /v1/models while unloaded:'
try {
    $m = Invoke-RestMethod -Uri "$base/v1/models" -TimeoutSec 10
    Write-Host "  models: $(($m.data | ForEach-Object { $_.id }) -join ',')"
} catch { Write-Host "  ERROR: $($_.Exception.Message)" }

Write-Host '--- /health while unloaded:'
try {
    $h = Invoke-RestMethod -Uri "$base/health" -TimeoutSec 10
    Write-Host "  health: $($h | ConvertTo-Json -Compress)"
} catch { Write-Host "  ERROR: $($_.Exception.Message)" }

Write-Host '--- /v1/chat/completions while unloaded (tiny max_tokens):'
$body = @{
    model      = 'qwen4-35b'
    messages   = @(@{ role = 'user'; content = 'ping' })
    max_tokens = 1
    stream     = $false
} | ConvertTo-Json -Depth 5
try {
    $r = Invoke-RestMethod -Uri "$base/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 180
    Write-Host "  chat OK: $($r | ConvertTo-Json -Compress -Depth 5)"
} catch {
    $resp = $_.Exception.Response
    if ($resp) {
        $code = [int]$resp.StatusCode
        $body2 = ''
        try { $body2 = (New-Object System.IO.StreamReader($resp.GetResponseStream())).ReadToEnd() } catch {}
        Write-Host "  HTTP $code : $body2"
    } else { Write-Host "  ERROR: $($_.Exception.Message)" }
}

# 3. reload
Write-Host '--- /load:'
$code = Invoke-Control "$base/load"
Write-Host "  load: $code"

Write-Host '--- /health after reload:'
$deadline = (Get-Date).AddSeconds(120)
while ((Get-Date) -lt $deadline) {
    try {
        $h = Invoke-RestMethod -Uri "$base/health" -TimeoutSec 10
        Write-Host "  health: $($h | ConvertTo-Json -Compress)"
        if ($h.loaded -and -not $h.loading) { break }
    } catch { Start-Sleep 3 }
}
