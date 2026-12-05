<#
.SYNOPSIS
    VRAM-swap harness for the Basalt local inference server (Windows).

.DESCRIPTION
    Orchestrates the full swap cycle whenever a local model is at its VRAM
    limit and a training job is needed:

        1. wait-for-idle   - poll Basalt /v1/status until activity.in_flight == 0
        2. unload          - POST /unload (JSON content-type; retries 409 busy)
        3. verify-freed    - poll nvidia-smi until process memory drops
        4. train           - run the bounded training job; kill at timeout
        5. reload          - POST /load (client timeout non-fatal; server
                             keeps loading in background)
        6. health-check    - poll GET /health until loaded && healthy for a
                             bounded budget (default 420s), 2 stable rounds
        7. report          - write JSON report + append harness-run.log

    Safety properties (preserved from the original llama-server harness):
      - training is always bounded (killed at TimeoutSec)
      - never silently reports "server back" - health must be verified
      - single-instance lock (harness.lock) prevents overlapping runs
      - finally-block always writes a report and exits non-zero on failure
      - exit code is 0 only when no step failed AND health is ok

    Cross-directory use: this script has no cwd assumptions. Invoke with
    -File from anywhere. All paths are resolved relative to $PSScriptRoot.

    Note: Basalt auto-reloads on the next inference request if one arrives
    during the training window (external_sleep is Linux-only). The harness
    monitors in-flight requests while training and records any reload event
    in the report.

    NOTE: /load is long for big models (minutes). Basalt keeps loading in
    the background even if the client times out, so a client-side timeout
    is never treated as failure: the harness polls /health until the server
    settles (loaded && ok, stable rounds) or the budget expires.

.PARAMETER TrainScript
    Python training script to run. Default: smoke-train.py (next to harness.ps1).

.PARAMETER TimeoutSec
    Max seconds the training job may run before being killed. Default 900.

.PARAMETER TrainArgs
    Extra args passed to the training script (array or string).

.PARAMETER ReportPath
    Where to write the JSON report. Default: reports\harness-report-<ts>.json
    under $PSScriptRoot.

.PARAMETER SkipTrain
    Run the swap cycle (unload/reload/health) without training.

.PARAMETER DryRun
    Inspect current state only; do not unload, train, or reload.

.PARAMETER IdleWaitSec
    Max seconds to wait for the server to become idle before unloading.
    Default 120. Pass 0 to fail fast when busy (watchdog / automated use).

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File .\harness.ps1

.EXAMPLE
    .\harness.ps1 -TrainScript detector-train.py -TrainArgs @('report.json','--epochs','5') -TimeoutSec 600
#>
[CmdletBinding()]
param(
    [string]$TrainScript = '',
    [int]$TimeoutSec = 900,
    [object]$TrainArgs = @(),
    [string]$ReportPath = '',
    [string]$BasaltBase = 'http://127.0.0.1:8083',
    [switch]$SkipTrain,
    [switch]$DryRun,
    [int]$IdleWaitSec = 120
)

$ErrorActionPreference = 'Stop'

# NOTE: do NOT use $PSScriptRoot in param defaults — with [CmdletBinding()]
# present, PS 5.1 evaluates param defaults before $PSScriptRoot is set, so
# Join-Path throws on an empty string. Resolve defaults in the body instead.
if (-not $TrainScript) { $TrainScript = Join-Path $PSScriptRoot 'smoke-train.py' }

# ---------------------------------------------------------------- config ----
$BaselineMiB    = 14400   # VRAM (MiB) at/above which the swap trigger fires
$UnloadedFloor  = 6000    # below this we consider the unload effective
$HealthPollSec  = 5       # /health polling interval
$HealthStableRounds = 2   # consecutive 'loaded && ok' rounds before trusting
$HealthBudgetSec = 420    # max wait for reload to settle (35B takes minutes)
$UnloadRetries  = 6
$UnloadBackoff  = 5
$LoadClientTimeoutSec = 120  # /load client timeout (server keeps loading)
$TrainPollSec   = 3       # training progress poll interval
$TrainMonitorPollSec = 20    # auto-reload monitor cadence during training

$stamp     = Get-Date -Format 'yyyyMMdd-HHmmss'
$ReportDir = Join-Path $PSScriptRoot 'reports'
if (-not (Test-Path $ReportDir)) { New-Item -ItemType Directory -Path $ReportDir -Force | Out-Null }
if (-not $ReportPath) { $ReportPath = Join-Path $ReportDir "harness-report-$stamp.json" }
$LogFile   = Join-Path $PSScriptRoot 'harness-run.log'

$log = New-Object System.Collections.ArrayList
function Write-Log {
    param([string]$Message, [string]$Level = 'INFO')
    $line = "[{0}] [{1}] {2}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Level, $Message
    Write-Host $line
    [void]$log.Add($line)
}

# ------------------------------------------------------------ helpers -------
function Get-VramUsedMiB {
    try {
        $out = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null
        return [int]($out | Select-Object -First 1)
    } catch { return -1 }
}

function Get-VramTotalMiB {
    try {
        $out = & nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>$null
        return [int]($out | Select-Object -First 1)
    } catch { return -1 }
}

function Get-InFlight {
    # Returns the number of in-flight inference requests, or $null if Basalt
    # is unreachable (treated as "unknown", not "idle").
    try {
        $s = Invoke-RestMethod -Uri "$BasaltBase/v1/status" -TimeoutSec 10
        if ($null -ne $s.activity -and $null -ne $s.activity.in_flight) {
            return [int]$s.activity.in_flight
        }
        return $null
    } catch { return $null }
}

function Wait-Idle {
    param([int]$MaxWaitSec = 120)
    $deadline = (Get-Date).AddSeconds($MaxWaitSec)
    while ((Get-Date) -lt $deadline) {
        $n = Get-InFlight
        if ($null -eq $n) { Write-Log 'Basalt unreachable for idle check; proceeding anyway' 'WARN'; return $true }
        if ($n -eq 0) { Write-Log 'Server idle (in_flight=0)'; return $true }
        Write-Log "Waiting for idle: $n request(s) in flight..."
        Start-Sleep -Seconds 5
    }
    Write-Log "Idle wait timed out after $MaxWaitSec s" 'ERROR'
    return $false
}

# ----------------------------------------------------------------- lock -------
# Single-instance guard: watchdog + manual invocations must not interleave
# unload/train/reload. The lock file holds the owning PID; a dead owner means
# a stale lock we may take over.
$LockFile    = Join-Path $PSScriptRoot 'harness.lock'
$LockAcquired = $false

function Test-ProcessAlive {
    param([int]$ProcessId)
    if ($ProcessId -le 0) { return $false }
    try {
        $p = Get-Process -Id $ProcessId -ErrorAction Stop
        return ($null -ne $p)
    } catch { return $false }
}

function Enter-Lock {
    # Returns $true if this instance now owns the lock.
    if (Test-Path $LockFile) {
        $ownerPid = 0
        try { $ownerPid = [int](Get-Content $LockFile -Raw).Trim() } catch {}
        if (Test-ProcessAlive $ownerPid) {
            Write-Log "Another harness instance (PID $ownerPid) holds the lock; aborting." 'ERROR'
            return $false
        }
        Write-Log "Removing stale lock (owner PID $ownerPid is dead)." 'WARN'
        Remove-Item $LockFile -Force -ErrorAction SilentlyContinue
    }
    try {
        Set-Content -Path $LockFile -Value $PID -Encoding ascii
        return $true
    } catch {
        Write-Log "Failed to create lock file: $_" 'ERROR'
        return $false
    }
}

function Exit-Lock {
    if (-not $LockAcquired) { return }
    try {
        $ownerPid = 0
        if (Test-Path $LockFile) { $ownerPid = [int](Get-Content $LockFile -Raw).Trim() }
        if ($ownerPid -eq $PID) { Remove-Item $LockFile -Force -ErrorAction SilentlyContinue }
    } catch {}
}

function Invoke-Control {
    # Basalt control endpoints are OWN_PAGE_ROUTES: they require
    # Content-Type: application/json and a (small) JSON body; missing
    # content-type => HTTP 415. Returns the parsed response or $null.
    # NOTE: a client-side timeout is NOT an error state - for /load the
    # server keeps working after the client gives up. It is logged as WARN
    # and returns $null; callers must verify the outcome via /health.
    param([string]$Uri, [string]$Method = 'POST', [int]$Retries = 1, [int]$TimeoutSec = 30)
    for ($i = 1; $i -le $Retries; $i++) {
        try {
            $resp = Invoke-RestMethod -Uri $Uri -Method $Method -ContentType 'application/json' -Body '{}' -TimeoutSec $TimeoutSec
            return $resp
        } catch {
            $status = $null
            if ($_.Exception.Response) { try { $status = [int]$_.Exception.Response.StatusCode } catch {} }
            if ($status -eq 409 -and $i -lt $Retries) {
                Write-Log "Control $Uri -> 409 busy; retry $i/$Retries after ${UnloadBackoff}s" 'WARN'
                Start-Sleep -Seconds $UnloadBackoff
                continue
            }
            $msg = "$($_.Exception.Message)"
            if ($msg -match 'timed out' -or $_.Exception.Status -eq 'Aborted' -or $_.Exception.InnerException -is [System.TimeoutException]) {
                Write-Log "Control $Uri timed out after ${TimeoutSec}s (non-fatal; server may still be working - verify via /health)" 'WARN'
            } else {
                Write-Log "Control $Uri failed: $msg" 'ERROR'
            }
            return $null
        }
    }
    return $null
}

function Wait-Reloaded {
    # After /unload the model may be auto-reloaded by an inference request
    # that arrived during the training window. Poll until unloaded again or
    # timeout; returns $true if it ended up unloaded.
    param([int]$MaxWaitSec = 120)
    $deadline = (Get-Date).AddSeconds($MaxWaitSec)
    while ((Get-Date) -lt $deadline) {
        try {
            $h = Invoke-RestMethod -Uri "$BasaltBase/health" -TimeoutSec 10
            if (-not $h.loaded) { return $true }
            Write-Log 'Model auto-reloaded during training window; unloading again...' 'WARN'
            [void](Invoke-Control -Uri "$BasaltBase/unload" -Retries 1)
            Start-Sleep -Seconds 5
        } catch { return $true }  # unreachable health => treat as gone
    }
    return $false
}

function Wait-Loaded {
    # Poll /health until the server reports loaded && ok for
    # $HealthStableRounds consecutive rounds, or the budget expires.
    # Returns $true only on a verified-healthy server. If the server
    # reports loaded=false,loading=false (i.e. /load never took effect),
    # reissue /load once before continuing to poll.
    param([int]$MaxWaitSec = $HealthBudgetSec)
    $deadline = (Get-Date).AddSeconds($MaxWaitSec)
    $stable = 0
    $round = 0
    $loadReissued = $false
    while ((Get-Date) -lt $deadline) {
        $round++
        Start-Sleep -Seconds $HealthPollSec
        try {
            $h = Invoke-RestMethod -Uri "$BasaltBase/health" -TimeoutSec 15
            if ($h.loaded -and $h.status -eq 'ok') {
                $stable++
                if ($stable -ge $HealthStableRounds) {
                    Write-Log "Health verified: loaded=$($h.loaded) loading=$($h.loading) status=$($h.status) after $round round(s)"
                    return $true
                }
                Write-Log "Health stable round $stable/$($HealthStableRounds) (loaded ok)"
            } else {
                $stable = 0
                if (-not $h.loaded -and -not $h.loading -and -not $loadReissued) {
                    $loadReissued = $true
                    Write-Log 'Server reports loaded=false,loading=false; /load may not have taken - reissuing /load once' 'WARN'
                    [void](Invoke-Control -Uri "$BasaltBase/load" -Retries 1 -TimeoutSec 30)
                }
                Write-Log "Health round $round : loaded=$($h.loaded) loading=$($h.loading) status=$($h.status)"
            }
        } catch {
            $stable = 0
            Write-Log "Health round $round unreachable: $($_.Exception.Message)" 'WARN'
        }
    }
    Write-Log "Health budget (${MaxWaitSec}s) expired without verified health" 'ERROR'
    return $false
}

# ---------------------------------------------------------------- report ----
function Write-Report {
    param([hashtable]$Result)
    $Result['updated_at'] = (Get-Date).ToString('o')
    $Result['duration_s'] = [int]((Get-Date) - $StartTime).TotalSeconds
    $json = $Result | ConvertTo-Json -Depth 6
    Set-Content -Path $ReportPath -Value $json -Encoding UTF8
    Add-Content -Path $LogFile -Value ("[{0}] REPORT: {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), ($Result | ConvertTo-Json -Compress -Depth 4)) -ErrorAction SilentlyContinue
    foreach ($line in $log) { Add-Content -Path $LogFile -Value $line -ErrorAction SilentlyContinue }
}

# ------------------------------------------------------------------ main ----
$StartTime = Get-Date
$Result = @{
    ts            = $stamp
    basalt_base   = $BasaltBase
    train_script  = $TrainScript
    skip_train    = [bool]$SkipTrain
    dry_run       = [bool]$DryRun
    steps         = [ordered]@{}
    errors        = @()
    exit_code     = 1
    health_ok     = $false
    report_path   = $ReportPath
}

Write-Log "=== harness start ==="
Write-Log "Baseline: swap trigger at $BaselineMiB MiB used; unloaded floor $UnloadedFloor MiB"

try {
    # --- step 0: preflight ---------------------------------------------------
    $vramUsed   = Get-VramUsedMiB
    $vramTotal  = Get-VramTotalMiB
    $vramFree   = if ($vramUsed -ge 0 -and $vramTotal -ge 0) { $vramTotal - $vramUsed } else { -1 }
    $health0 = $null
    try { $health0 = Invoke-RestMethod -Uri "$BasaltBase/health" -TimeoutSec 10 } catch {}
    $Result.steps.preflight = @{
        vram_used_mib  = $vramUsed
        vram_total_mib = $vramTotal
        vram_free_mib  = $vramFree
        baseline_mib   = $BaselineMiB
        at_limit       = ($vramUsed -ge $BaselineMiB)
        health         = if ($health0) { @{ loaded = $health0.loaded; loading = $health0.loading; status = $health0.status } } else { $null }
    }
    Write-Log ("Preflight: VRAM {0}/{1} MiB used ({2} MiB free); baseline {3} MiB; at_limit={4}" -f `
        $vramUsed, $vramTotal, $vramFree, $BaselineMiB, ($vramUsed -ge $BaselineMiB))

    if ($DryRun) {
        Write-Log 'DryRun: state inspected only; no swap performed.'
        $Result.exit_code = 0
        $Result.health_ok = ($null -ne $health0 -and $health0.status -eq 'ok')
        Write-Report $Result
        Write-Log "=== harness done (dry-run) exit=$($Result.exit_code) ==="
        exit $Result.exit_code
    }

    # --- lock: single instance -------------------------------------------------
    $LockAcquired = Enter-Lock
    if (-not $LockAcquired) { throw 'Another harness instance holds the lock; aborting.' }
    $Result.steps.lock = @{ acquired = $true; pid = $PID }

    # --- step 1: wait for idle ------------------------------------------------
    $idle = Wait-Idle -MaxWaitSec $IdleWaitSec
    $Result.steps.wait_idle = @{ ok = $idle; max_wait_sec = $IdleWaitSec }
    if (-not $idle) { throw 'Server never became idle; aborting swap (model left loaded).' }

    # --- step 2: unload --------------------------------------------------------
    $unloadResp = Invoke-Control -Uri "$BasaltBase/unload" -Retries $UnloadRetries
    $unloaded = ($null -ne $unloadResp -and $unloadResp.status -eq 'unloaded')
    $Result.steps.unload = @{ ok = $unloaded; response = $unloadResp }
    if (-not $unloaded) { throw "/unload did not confirm 'unloaded' (got: $($unloadResp | ConvertTo-Json -Compress)). Model may still be resident; aborting." }
    Write-Log 'Unload confirmed.'

    # --- step 3: verify VRAM freed ----------------------------------------------
    $freed = $false
    $deadline = (Get-Date).AddSeconds(60)
    while ((Get-Date) -lt $deadline) {
        $u = Get-VramUsedMiB
        if ($u -ge 0 -and $u -le $UnloadedFloor) { $freed = $true; break }
        Write-Log "VRAM still $u MiB used; waiting for unload to settle..."
        Start-Sleep -Seconds 3
    }
    $Result.steps.verify_freed = @{ ok = $freed; vram_used_mib = (Get-VramUsedMiB); floor_mib = $UnloadedFloor }
    if (-not $freed) { Write-Log "VRAM not confirmed freed; continuing anyway (Basalt may keep cache resident)." 'WARN' }

    # --- step 4: train -----------------------------------------------------------
    if ($SkipTrain) {
        Write-Log 'SkipTrain: skipping training.'
        $Result.steps.train = @{ ok = $true; skipped = $true }
    } else {
        if (-not (Test-Path $TrainScript)) { throw "Training script not found: $TrainScript" }
        $ta = if ($TrainArgs -is [array]) { $TrainArgs } elseif ($TrainArgs) { @($TrainArgs) } else { @() }
        $trainOut = Join-Path $ReportDir "train-$stamp.log"
        Write-Log "Training: $TrainScript $ta (timeout ${TimeoutSec}s) -> log $trainOut"

        $psi = New-Object System.Diagnostics.ProcessStartInfo
        $psi.FileName = 'python'
        $psi.Arguments = (@("`"$TrainScript`"") + $ta | ForEach-Object { if ($_ -match '\s') { "`"$_`"" } else { "$_" } }) -join ' '
        $psi.WorkingDirectory = $PSScriptRoot
        $psi.RedirectStandardOutput = $true
        $psi.RedirectStandardError  = $true
        $psi.UseShellExecute = $false
        $psi.CreateNoWindow = $true

        $proc = [System.Diagnostics.Process]::Start($psi)
        # Async pipe reads: a chatty training job must never deadlock on a
        # full stdout/stderr pipe buffer.
        $outTask = $proc.StandardOutput.ReadToEndAsync()
        $errTask = $proc.StandardError.ReadToEndAsync()
        $trainOk = $false
        $trainTimeout = $false
        $trainReloads = 0
        $trainStart = Get-Date
        $lastMonitor = $trainStart
        while ($true) {
            $elapsed = (Get-Date) - $trainStart
            if ($proc.HasExited) {
                $trainOk = ($proc.ExitCode -eq 0)
                break
            }
            if ($elapsed.TotalSeconds -gt $TimeoutSec) {
                $trainTimeout = $true
                Write-Log "Training exceeded ${TimeoutSec}s; killing PID $($proc.Id)" 'ERROR'
                try { $proc.Kill() } catch {}
                break
            }
            Start-Sleep -Seconds $TrainPollSec
            # Monitor for auto-reload during the training window.
            if (((Get-Date) - $lastMonitor).TotalSeconds -ge $TrainMonitorPollSec) {
                $lastMonitor = Get-Date
                $n = Get-InFlight
                if ($null -ne $n -and $n -gt 0) {
                    $trainReloads++
                    Write-Log "Inference request arrived during training (in_flight=$n); Basalt will auto-reload." 'WARN'
                }
            }
        }
        $proc.WaitForExit()
        $stdout = $outTask.Result
        $stderr = $errTask.Result
        Set-Content -Path $trainOut -Value ($stdout + "`n--- stderr ---`n" + $stderr) -Encoding UTF8

        $Result.steps.train = @{
            ok           = $trainOk
            timeout      = $trainTimeout
            exit_code    = $proc.ExitCode
            log          = $trainOut
            auto_reload_observed = ($trainReloads -gt 0)
            reload_checks = $trainReloads
        }
        if ($trainTimeout) { $Result.errors += "training timed out after ${TimeoutSec}s and was killed" }
        elseif (-not $trainOk) { $Result.errors += "training exited with code $($proc.ExitCode)" }
        if ($trainReloads -gt 0) {
            $Result.errors += "inference traffic arrived during training window $trainReloads time(s); model may have auto-reloaded mid-train"
            Write-Log "NOTE: $trainReloads reload event(s) recorded; see report." 'WARN'
        }
        Write-Log ("Training finished: ok={0} timeout={1} exit={2}" -f $trainOk, $trainTimeout, $proc.ExitCode)
    }

    # --- step 5: reload -----------------------------------------------------------
    # If an inference request auto-reloaded the model during training, /load is
    # a no-op; if not, this loads it. Either way we then health-check.
    [void](Wait-Reloaded)   # best-effort: park the model again if it auto-reloaded
    $reloadStart = Get-Date
    $loadResp = Invoke-Control -Uri "$BasaltBase/load" -Retries 1 -TimeoutSec $LoadClientTimeoutSec
    $clientConfirmed = ($null -ne $loadResp -and $loadResp.status -eq 'loaded')
    if ($clientConfirmed) {
        Write-Log '/load confirmed by server response.'
    } else {
        Write-Log "/load not confirmed client-side (timeout or non-'loaded' response); server may still be loading - verifying via /health" 'WARN'
    }
    $Result.steps.reload = @{
        client_confirmed = $clientConfirmed
        response         = $loadResp
        load_wait_sec    = [int]((Get-Date) - $reloadStart).TotalSeconds
    }

    # --- step 6: health-check -------------------------------------------------------
    # Bounded poll: a 35B reload takes minutes; a client-side /load timeout
    # is not failure. We wait until /health reports loaded && ok for
    # $HealthStableRounds consecutive rounds, or the budget expires.
    $healthy = Wait-Loaded -MaxWaitSec $HealthBudgetSec
    $Result.steps.health = @{
        ok            = $healthy
        budget_sec    = $HealthBudgetSec
        poll_sec      = $HealthPollSec
        stable_rounds = $HealthStableRounds
    }
    $Result.health_ok = $healthy
    if (-not $healthy) { $Result.errors += "server failed health-check within ${HealthBudgetSec}s after reload" }

    # --- exit decision ---------------------------------------------------------------
    $Result.exit_code = if ($Result.errors.Count -eq 0 -and $healthy) { 0 } else { 1 }

} catch {
    $Result.errors += $_.Exception.Message
    Write-Log "FATAL: $($_.Exception.Message)" 'ERROR'
    $Result.exit_code = 1
} finally {
    Exit-Lock
    Write-Report $Result
    Write-Log ("=== harness done exit={0} health_ok={1} ===" -f $Result.exit_code, $Result.health_ok)
    if ($Result.errors.Count -gt 0) {
        Write-Log ("Errors: " + ($Result.errors -join '; ')) 'ERROR'
    }
    Write-Log "Report: $ReportPath"
    exit $Result.exit_code
}