# probe-basalt.ps1 - verify Basalt control endpoints are reachable and see what they report.
# Safe while an inference turn is active: /sleep returns "busy" without changing state.
$ErrorActionPreference = 'Stop'
$base = if ($env:BASALT_BASE) { $env:BASALT_BASE } else { 'http://127.0.0.1:8083' }

function Show($label, $script) {
    try {
        $r = & $script
        Write-Host ("{0}: HTTP {1} {2}" -f $label, $r.StatusCode, $r.Content)
    } catch {
        $resp = $_.Exception.Response
        if ($resp) {
            $code = [int]$resp.StatusCode
            $body = ''
            try { $body = (New-Object System.IO.StreamReader($resp.GetResponseStream())).ReadToEnd() } catch {}
            Write-Host ("{0}: HTTP {1} {2}" -f $label, $code, $body)
        } else {
            Write-Host ("{0}: ERROR {1}" -f $label, $_.Exception.Message)
        }
    }
}

Show 'GET /v1/status' { Invoke-WebRequest -Method Get -Uri "$base/v1/status" -UseBasicParsing -TimeoutSec 10 }
Show 'GET /health'    { Invoke-WebRequest -Method Get -Uri "$base/health" -UseBasicParsing -TimeoutSec 10 }
Show 'POST /sleep'    { Invoke-WebRequest -Method Post -Uri "$base/sleep" -ContentType 'application/json' -Body '{}' -UseBasicParsing -TimeoutSec 10 }
Show 'POST /wake'     { Invoke-WebRequest -Method Post -Uri "$base/wake" -ContentType 'application/json' -Body '{}' -UseBasicParsing -TimeoutSec 10 }
