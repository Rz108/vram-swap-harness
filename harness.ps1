<#
.SYNOPSIS
    VRAM-aware inference/training swap harness (Basalt-compatible).

.DESCRIPTION
    Full lifecycle for sharing one GPU between a local inference model and
    a bounded training job:

        preflight -> idle gate -> unload model from VRAM -> verify freed
                   -> run training (hard timeout) -> reload model
                   -> poll health until ready/stable -> (optional) inference probe
                   -> write JSON report + append trend ledger line -> exit

    Contract:
      * The inference model is UNLOADED before training and RELOADED after,
        so both can share a single GPU.
      * Training is ALWAYS bounded: killed on timeout, never runs forever.
      * "Server back" is NEVER reported without an actual health check;
        a health failure is a failure, not a success with a note.
      * The global trap ALWAYS writes the report and exits non-zero on
        any error. Exit 0 only if no error AND health ok.
      * Before unloading, the harness waits for the server to become idle
        (activity.in_flight == 0) so in-flight requests are not disrupted.
        Set -IdleWaitSec 0 to skip (fail fast if not idle).
      * After health passes, an inference probe (small completion request)
        proves the model is actually usable, not merely responsive.
      * Every run appends one JSONL line to reports\trends.jsonl for
        longitudinal metrics tracking. The append is best-effort and can
        never fail the run.

    The watchdog (vram-watchdog.ps1) is only a trigger. The swap logic in
    this script is the single source of truth.

    Jobs: named training jobs can be resolved via -Job <name> when the
    watchdog passes its config; without -Job, use -TrainScript directly.
    (See -ListJobs.)

.PARAMETER TrainScript
    Absolute path to a Python training script. Defaults to the bundled
    smoke-train.py when empty. Ignored when -Job resolves successfully.

.PARAMETER TrainArgs
    Arguments for the training script. Accepts an array of tokens or a
    single whitespace-separated string (e.g. '--epochs 12 --batch 128').
    Tokens containing whitespace are quoted automatically.

.PARAMETER TimeoutSec
    Hard timeout for the training process. On timeout the process is killed.

.PARAMETER ReportPath
    Where the JSON report is written. Default: reports\harness-report-<ts>.json

.PARAMETER BasaltBase
    Basalt server base URL (unload/load/health endpoints).

.PARAMETER IdleWaitSec
    Seconds to wait for the server to become idle before unloading.
    0 = do not wait; proceed only if already idle/unknown.

.PARAMETER Job
    Named training job (resolved from watchdog config when the watchdog
    passes -ConfigPath/-Job). Requires the watchdog's config schema.

.PARAMETER ListJobs
    Print configured job names and exit (0 if any, 2 if none found).

.PARAMETER SkipTrain
    Unload + reload only; never launch training (still health-checks).

.PARAMETER DryRun
    Report planned actions without touching the server.

.PARAMETER SkipProbe
    Skip the post-reload inference probe (health check still runs).

.OUTPUTS
    Console output + JSON report file. Exit code: 0 = all ok,
    1 = failure (unload/train/health/probe), 2 = usage/config error.

.NOTES
    Requires: PowerShell 5.1+, Basalt with /unload + /load + /health +
    /v1/status + /v1/models endpoints, Python on PATH (training only).
    Tested against Basalt on http://127.0.0.1:8083 (Qwen 35B-A3B).
#>
[CmdletBinding()]
param(
    [string]$TrainScript = '',
    [object]$TrainArgs   = @(),
    [int]$TimeoutSec     = 900,
    [string]$ReportPath  = '',
    [string]$BasaltBase  = 'http://127.0.0.1:8083',
    [int]$IdleWaitSec    = 120,
    [string]$Job         = '',
    [switch]$ListJobs,
    [switch]$SkipTrain,
    [switch]$DryRun,
    [switch]$SkipProbe,
    [string]$ProbePrompt   = '',
    [int]$ProbeTimeoutSec  = 90,
    [int]$ProbeMaxTokens   = 32
)

$ErrorActionPreference = 'Stop'

# --- TrainArgs normalization (array or single whitespace-separated string) ---
$ta = if ($TrainArgs -is [array]) {
    @($TrainArgs)
} elseif ("$TrainArgs" -ne '') {
    @("$TrainArgs" -split '\s+' | Where-Object { $_ })
} else {
    @()
}

# --- paths -------------------------------------------------------------------
if (-not $ReportPath) {
    $ReportPath = Join-Path $PSScriptRoot ("reports\harness-report-{0}.json" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
}
$LogFile   = Join-Path $PSScriptRoot 'harness-run.log'
$LockPath  = Join-Path $PSScriptRoot 'harness.lock'
$TrendPath = Join-Path $PSScriptRoot 'reports\trends.jsonl'
$ReportsDir = Split-Path -Parent $ReportPath

# --- tunables -----------------------------------------------------------------
$BaselineMiB        = 14400   # VRAM floor the unload must bring usage under
$UnloadedFloor      = 6000    # sanity: usage below this after unload
$HealthPollSec      = 5
$HealthStableRounds = 2       # consecutive 'ok' rounds before declaring ready
$HealthBudgetSec    = 420     # max seconds to poll health after load returns
$UnloadRetries      = 6
$UnloadBackoff      = 5
$LoadClientTimeoutSec = 120   # /load can exceed this on big models (see note)
$TrainPollSec       = 3       # training stdout poll cadence
$TrainMonitorPollSec = 20     # VRAM monitor cadence during training

function Write-Log {
    param([string]$Msg, [string]$Level = 'INFO')
    $line = '[{0}] [{1}] {2}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Level, $Msg
    Write-Host $line
    Add-Content -Path $LogFile -Value $line -Encoding UTF8
}

# --- trend ledger (best-effort, never fails the run) --------------------------
function Update-TrendLedger {
    param([hashtable]$Result)
    try {
        if (-not (Test-Path $ReportsDir)) { New-Item -ItemType Directory -Path $ReportsDir -Force | Out-Null }
        $entry = [ordered]@{
            ts               = (Get-Date).ToString('s')
            job              = $Result.job
            train_skipped    = [bool]$Result.steps.train.skipped
            train_exit       = $Result.steps.train.exit_code
            train_elapsed_s  = $Result.steps.train.elapsed_s
            total_duration_s = $Result.duration_s
            health_ok        = $Result.health_ok
            probe_ok         = $Result.steps.probe.ok
            probe_ms         = $Result.steps.probe.latency_ms
            error            = $Result.error
        }
        # Metrics harvested generically from the training report JSON.
        $m = $Result.steps.train.metrics
        if ($m) {
            foreach ($k in @('val_auc','val_acc','val_accuracy','accuracy','auc','loss','peak_vram_mib','peak_vram_mb','epochs')) {
                if ($m.PSObject.Properties[$k]) { $entry[$k] = $m.$k }
            }
        }
        Add-Content -Path $TrendPath -Value ($entry | ConvertTo-Json -Compress) -Encoding UTF8
    } catch {
        Write-Log "Trend ledger append failed (non-fatal): $($_.Exception.Message)" 'WARN'
    }
}

# --- report -------------------------------------------------------------------
$Result = [ordered]@{
    ts            = (Get-Date).ToString('s')
    dry_run       = [bool]$DryRun
    job           = $Job
    train_script  = $TrainScript
    timeout_sec   = $TimeoutSec
    basalt_base   = $BasaltBase
    idle_wait_sec = $IdleWaitSec
    steps         = @{
        preflight  = $null
        lock       = $null
        wait_idle  = $null
        unload     = $null
        verify_freed = $null
        train      = $null
        reload     = $null
        health     = $null
        probe      = $null
    }
    vram          = $null
    health_ok     = $false
    exit_code     = 1
    error         = ''
    duration_s    = $null
}
$StartAt = Get-Date

# --- global error trap ---------------------------------------------------------
# Contract: ANY unhandled failure (throw or terminating cmdlet error) must still
# produce a JSON report + trend-ledger entry and a non-zero exit code. Exit 0 is
# reserved for the success path below (full lifecycle OK). Usage errors (exit 2)
# are deliberate early exits and never reach this trap.
trap {
    $errMsg = if ($_.Exception -and $_.Exception.Message) { $_.Exception.Message } else { "$_" }
    try {
        $Result.error = $errMsg
        if ($Result.exit_code -eq 0) { $Result.exit_code = 1 }
        if ($null -eq $Result.duration_s) {
            $Result.duration_s = [math]::Round(((Get-Date) - $StartAt).TotalSeconds, 1)
        }
        Write-Report $Result
        Write-Log ("=== harness done (ERROR) exit={0} ===" -f $Result.exit_code)
    } catch {
        # Last resort: never exit 0 silently when reporting itself fails.
        try { Write-Log "Error handling failed: $($_.Exception.Message)" 'ERROR' } catch { }
    }
    if (Get-Command Release-Lock -ErrorAction SilentlyContinue) { Release-Lock }
    exit $Result.exit_code
}

function Write-Report {
    param([hashtable]$R)
    if (-not (Test-Path $ReportsDir)) { New-Item -ItemType Directory -Path $ReportsDir -Force | Out-Null }
    $R | ConvertTo-Json -Depth 8 | Set-Content -Path $ReportPath -Encoding UTF8
    Write-Log "Report written: $ReportPath"
    # Dry runs never touched the real pipeline - keep them out of the trend
    # ledger so the history stays trustworthy (report file is still written).
    if (-not $R.dry_run) { Update-TrendLedger $R }
}

# --- helpers ------------------------------------------------------------------
function Invoke-HealthRaw {
    # Returns the /health JSON object, or $null if unreachable.
    try { return Invoke-RestMethod -Uri "$BasaltBase/health" -TimeoutSec 15 -ErrorAction Stop }
    catch { return $null }
}

function Invoke-StatusRaw {
    try { return Invoke-RestMethod -Uri "$BasaltBase/v1/status" -TimeoutSec 15 -ErrorAction Stop }
    catch { return $null }
}

function Get-VramUsedMiB {
    try {
        $out = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null
        if ($out) { return [int]($out | Select-Object -First 1) }
    } catch { }
    return -1
}

function Wait-Idle {
    # Wait until activity.in_flight == 0 (busy + queued). Returns $true if
    # idle was reached (or server unreachable -> treat as idle, nothing to protect).
    param([int]$MaxWaitSec)
    if ($MaxWaitSec -le 0) {
        $st = Invoke-StatusRaw
        if ($null -eq $st) { return $true }   # server down: nothing in flight
        $inflight = 0
        if ($st.activity) {
            if ($st.activity.PSObject.Properties['in_flight']) { $inflight = [int]$st.activity.in_flight }
            elseif ($st.activity.PSObject.Properties['busy'])   { $inflight = [int]$st.activity.busy }
        }
        return ($inflight -le 0)
    }
    $deadline = (Get-Date).AddSeconds($MaxWaitSec)
    while ($true) {
        $st = Invoke-StatusRaw
        if ($null -eq $st) { Write-Log 'Status endpoint unreachable; assuming idle.' 'WARN'; return $true }
        $inflight = 0
        if ($st.activity) {
            if ($st.activity.PSObject.Properties['in_flight']) { $inflight = [int]$st.activity.in_flight }
            elseif ($st.activity.PSObject.Properties['busy'])   { $inflight = [int]$st.activity.busy }
        }
        if ($inflight -le 0) { return $true }
        if ((Get-Date) -ge $deadline) {
            Write-Log ("Server still busy (in_flight={0}); idle-wait timeout." -f $inflight) 'WARN'
            return $false
        }
        Start-Sleep -Seconds 2
    }
}

function Invoke-Control {
    # POST with JSON body; retries on 409 busy / transient errors.
    param([string]$Uri, [int]$Retries = 6, [int]$BackoffSec = 5, [int]$ClientTimeoutSec = 30)
    for ($i = 1; $i -le $Retries; $i++) {
        try {
            return Invoke-RestMethod -Uri $Uri -Method Post -ContentType 'application/json' -Body '{}' -TimeoutSec $ClientTimeoutSec -ErrorAction Stop
        } catch {
            $resp = $null
            try { $resp = $_.Exception.Response } catch { }
            if ($resp -and [int]$resp.StatusCode -eq 409) {
                Write-Log ("Server busy (409); retry {0}/{1} after {2}s" -f $i, $Retries, $BackoffSec) 'WARN'
                Start-Sleep -Seconds $BackoffSec
                continue
            }
            if ($i -lt $Retries) {
                Write-Log ("Control call to $Uri failed ({0}); retry {1}/{2}" -f $_.Exception.Message, $i, $Retries) 'WARN'
                Start-Sleep -Seconds $BackoffSec
            } else {
                throw "Control call to $Uri failed after $Retries tries: $($_.Exception.Message)"
            }
        }
    }
    return $null
}

function Enter-Lock {
    # Single-instance lock. Returns $true if acquired.
    if (Test-Path $LockPath) {
        $stale = $true
        try {
            $lockPid = [int](Get-Content $LockPath -Raw -ErrorAction Stop).Trim()
            $proc = Get-Process -Id $lockPid -ErrorAction SilentlyContinue
            if ($proc) { $stale = $false }
        } catch { }
        if (-not $stale) { return $false }
        Write-Log "Removing stale lock (pid not running)." 'WARN'
        Remove-Item $LockPath -Force -ErrorAction SilentlyContinue
    }
    Set-Content -Path $LockPath -Value $PID -Encoding ASCII
    return $true
}

function Release-Lock {
    # Release the single-instance lock. Safety: only delete the lock if its
    # recorded PID matches OUR PID (guards against PID reuse: if this process
    # died and its PID was recycled by another powershell, we must NOT delete
    # that other process's lock). Pre-acquisition exits simply find no match
    # and do nothing, so calling this unconditionally is safe.
    if (-not (Test-Path $LockPath)) { return }
    try {
        $lockPid = [int](Get-Content $LockPath -Raw -ErrorAction Stop).Trim()
        if ($lockPid -eq $PID) {
            Remove-Item $LockPath -Force -ErrorAction SilentlyContinue
            Write-Log "Lock released (pid $PID)."
        }
    } catch {
        # Lock file unreadable (locked by another writer?) - leave it alone;
        # Enter-Lock's stale-PID self-heal clears it on the next acquisition.
        Write-Log "Could not release lock: $($_.Exception.Message)" 'WARN'
    }
}

function Invoke-InferenceProbe {
    # Prove the reloaded model actually generates: small chat completion.
    # Returns hashtable @{ ok; latency_ms; completion_tokens; model; error }.
    param([string]$Prompt, [int]$MaxTokens, [int]$TimeoutSec)
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $probe = @{ ok = $false; latency_ms = $null; completion_tokens = $null; model = $null; error = '' }
    try {
        $body = @{
            messages    = @(@{ role = 'user'; content = $Prompt })
            max_tokens  = $MaxTokens
            temperature = 0
            stream      = $false
        } | ConvertTo-Json -Depth 5
        $resp = Invoke-RestMethod -Uri "$BasaltBase/v1/chat/completions" -Method Post `
            -ContentType 'application/json' -Body $body -TimeoutSec $TimeoutSec -ErrorAction Stop
        $sw.Stop()
        $probe.latency_ms = [int]$sw.ElapsedMilliseconds
        $probe.model = $resp.model
        if ($resp.usage -and $resp.usage.PSObject.Properties['completion_tokens']) {
            $probe.completion_tokens = [int]$resp.usage.completion_tokens
        }
        $text = ''
        if ($resp.choices -and $resp.choices.Count -gt 0) { $text = [string]$resp.choices[0].message.content }
        if ($text.Trim().Length -gt 0) {
            $probe.ok = $true
            Write-Log ("Inference probe OK ({0}ms, {1} completion tokens)." -f $probe.latency_ms, $probe.completion_tokens)
        } else {
            $probe.error = 'Empty completion text from probe.'
            Write-Log "Inference probe FAILED: empty completion." 'ERROR'
        }
    } catch {
        $sw.Stop()
        $probe.latency_ms = [int]$sw.ElapsedMilliseconds
        $probe.error = $_.Exception.Message
        Write-Log ("Inference probe FAILED after {0}ms: {1}" -f $probe.latency_ms, $probe.error) 'ERROR'
    }
    return $probe
}

# --- list jobs (watchdog passes config via -ConfigPath; standalone can't) -----
if ($ListJobs) {
    Write-Host 'Job listing requires a watchdog config (-ConfigPath).'
    Write-Host 'Run: powershell -File vram-watchdog.ps1 -ListJobs'
    exit 2
}

# --- job resolution -----------------------------------------------------------
# When the watchdog invokes the harness it passes -Job <name>; the watchdog
# already resolved script/args/timeout from its config and passes them via
# -TrainScript/-TrainArgs/-TimeoutSec. This harness treats -Job as a label
# recorded in the report, and -TrainScript as the authoritative script.
if ($Job -and -not $TrainScript) {
    Write-Host "Job '$Job' was requested but no -TrainScript was passed."
    Write-Host 'Jobs are resolved by the watchdog from its config (watchdog-config.json).'
    exit 2
}

# --- default train script when none given -------------------------------------
if (-not $TrainScript) {
    $TrainScript = Join-Path $PSScriptRoot 'smoke-train.py'
    Write-Log "No train script given; defaulting to bundled smoke-train.py."
}

# --- 0. preflight --------------------------------------------------------------
Write-Log '=== harness run start ==='
Write-Log "Train script: $TrainScript | Timeout: ${TimeoutSec}s | Basalt: $BasaltBase"

$preflight = @{ train_script_exists = (Test-Path $TrainScript); python_on_path = $false; basalt_reachable = $false }
$py = Get-Command python -ErrorAction SilentlyContinue
if ($py) { $preflight.python_on_path = $true }
$h0 = Invoke-HealthRaw
if ($null -ne $h0) { $preflight.basalt_reachable = $true }
$Result.steps.preflight = $preflight
$Result.vram = @{ before = (Get-VramUsedMiB) }
Write-Log "Preflight: train_script_exists=$($preflight.train_script_exists) python_on_path=$($preflight.python_on_path) basalt_reachable=$($preflight.basalt_reachable) vram_before=$($Result.vram.before) MiB"

if (-not $preflight.train_script_exists) { throw "Train script not found: $TrainScript" }
if (-not $preflight.python_on_path)      { throw 'python not found on PATH.' }
if (-not $preflight.basalt_reachable)    { throw "Basalt health endpoint unreachable at $BasaltBase" }
if ($h0.status -ne 'ok' -or $h0.loading -ne $false -or $h0.loaded -ne $true) {
    throw "Server not in a loadable state before run: $($h0 | ConvertTo-Json -Compress)"
}

# --- dry run -------------------------------------------------------------------
if ($DryRun) {
    Write-Log 'DRY-RUN: planned actions:'
    Write-Log "  1. wait for idle (activity.in_flight==0, up to ${IdleWaitSec}s)"
    Write-Log '  2. POST /unload (retry on 409 busy)'
    $taPreview = if ($ta.Count -gt 0) { ' ' + ($ta -join ' ') } else { '' }
    Write-Log "  3. run: python $TrainScript $ReportPath$taPreview (bounded ${TimeoutSec}s)"
    Write-Log '  4. POST /load'
    Write-Log "  5. poll /health until ok+stable ($HealthStableRounds rounds, budget ${HealthBudgetSec}s)"
    Write-Log '  6. inference probe (small completion request)'
    Write-Log "  7. write report + append trend ledger ($TrendPath)"
    $Result.exit_code = 0
    $Result.health_ok = ($null -ne $h0 -and $h0.status -eq 'ok')
    $Result.steps.probe = @{ ok = $null; latency_ms = $null; completion_tokens = $null; model = $null; error = ''; skipped = $true }
    Write-Report $Result
    Write-Log "=== harness done (dry-run) exit=$($Result.exit_code) ==="
    exit $Result.exit_code
}

# --- lock: single instance -----------------------------------------------------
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
if (-not $unloaded) { throw "Unload failed: $($unloadResp | ConvertTo-Json -Compress)" }
Write-Log 'Model unloaded.'

# --- step 3: verify VRAM freed ----------------------------------------------
Start-Sleep -Seconds 2
$Result.vram.unloaded = (Get-VramUsedMiB)
$freed = ($Result.vram.unloaded -ge 0 -and $Result.vram.unloaded -lt $UnloadedFloor)
$Result.steps.verify_freed = @{ ok = $freed; mib = $Result.vram.unloaded }
if (-not $freed) { throw "VRAM did not drop after unload: $($Result.vram.unloaded) MiB" }
Write-Log "VRAM after unload: $($Result.vram.unloaded) MiB"

# --- step 4: train (bounded) --------------------------------------------------
if ($SkipTrain) {
    Write-Log 'SkipTrain: not launching training.'
    $Result.steps.train = @{ skipped = $true; exit_code = $null; elapsed_s = $null; timeout = $false; auto_reload_detected = $false; report = $null }
} else {
    $trainReportPath = Join-Path $PSScriptRoot ("reports\train-report-{0}.json" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
    $trainLogPath    = Join-Path $PSScriptRoot ("reports\train-{0}.log" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
    $argLine = (@("`"$TrainScript`"", "`"$trainReportPath`"") + ($ta | ForEach-Object {
        if ("$_" -match '\s') { "`"$_`"" } else { "$_" }
    })) -join ' '
    Write-Log "Training start: python $argLine (bounded ${TimeoutSec}s)"

    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = 'python'
    $psi.Arguments = $argLine
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true

    $proc = [System.Diagnostics.Process]::Start($psi)
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $timedOut = $false
    $autoReload = $false
    $lastMonitor = Get-Date
    $trainOut = New-Object System.Text.StringBuilder
    $trainErr = New-Object System.Text.StringBuilder

    while (-not $proc.HasExited) {
        Start-Sleep -Milliseconds ($TrainPollSec * 1000)
        while (-not $proc.StandardOutput.EndOfStream) { [void]$trainOut.AppendLine($proc.StandardOutput.ReadLine()) }
        while (-not $proc.StandardError.EndOfStream)  { [void]$trainErr.AppendLine($proc.StandardError.ReadLine()) }
        $elapsed = $sw.Elapsed.TotalSeconds
        Write-Log ("Training running... {0:N0}s elapsed (limit {1}s)" -f $elapsed, $TimeoutSec)

        if (($elapsed -gt 0) -and (((Get-Date) - $lastMonitor).TotalSeconds -ge $TrainMonitorPollSec)) {
            $lastMonitor = Get-Date
            $v = Get-VramUsedMiB
            if ($v -ge $BaselineMiB) {
                $autoReload = $true
                Write-Log "Auto-reload detected during training (VRAM ${v} MiB >= ${BaselineMiB}); training continues but report will note it." 'WARN'
            }
        }

        if ($elapsed -ge $TimeoutSec) {
            $timedOut = $true
            Write-Log "Training TIMEOUT after ${TimeoutSec}s; killing process." 'ERROR'
            try { $proc.Kill() } catch { Write-Log "Kill failed: $($_.Exception.Message)" 'ERROR' }
            break
        }
    }
    $proc.WaitForExit()
    $sw.Stop()
    while (-not $proc.StandardOutput.EndOfStream) { [void]$trainOut.AppendLine($proc.StandardOutput.ReadLine()) }
    while (-not $proc.StandardError.EndOfStream)  { [void]$trainErr.AppendLine($proc.StandardError.ReadLine()) }

    $trainExit = $proc.ExitCode
    $trainElapsed = [math]::Round($sw.Elapsed.TotalSeconds, 1)
    Write-Log "Training exited code=$trainExit after ${trainElapsed}s"

    $trainOk = ($trainExit -eq 0 -and -not $timedOut)
    $trainMetrics = $null
    if (Test-Path $trainReportPath) {
        try { $trainMetrics = Get-Content $trainReportPath -Raw | ConvertFrom-Json } catch { }
    }
    if ($trainErr.ToString().Trim()) { Set-Content -Path $trainLogPath -Value $trainErr.ToString() -Encoding UTF8 }

    $Result.steps.train = @{
        skipped             = $false
        exit_code           = $trainExit
        elapsed_s           = $trainElapsed
        timeout             = $timedOut
        ok                  = $trainOk
        auto_reload_detected = $autoReload
        report              = $trainReportPath
        metrics             = $trainMetrics
        stderr_tail         = ($trainErr.ToString().Trim() -split "`r?`n" | Select-Object -Last 15) -join "`n"
    }
    if (-not $trainOk) {
        if ($timedOut) { throw "Training timed out after ${TimeoutSec}s (process killed)." }
        throw "Training failed with exit code $trainExit. See $trainLogPath"
    }
    if ($autoReload) {
        Write-Log 'NOTE: model auto-reloaded during training; VRAM contention may have affected timing.' 'WARN'
    }
}

# --- step 5: reload -----------------------------------------------------------
Write-Log 'Reloading model...'
$loadSw = [System.Diagnostics.Stopwatch]::StartNew()
$loadResp = $null
$loadTimedOut = $false
try {
    $loadResp = Invoke-Control -Uri "$BasaltBase/load" -Retries 1 -ClientTimeoutSec $LoadClientTimeoutSec
} catch {
    # Client timeout is NOT a failure here: big models can take minutes to
    # load while the HTTP request is still open. The health poll below is
    # the real judge.
    $loadTimedOut = $true
    Write-Log "Load request did not return within ${LoadClientTimeoutSec}s client timeout; polling health instead (this is normal for large models)." 'WARN'
}
$loadSw.Stop()
$Result.steps.reload = @{
    ok              = ($null -ne $loadResp)
    client_timeout  = $loadTimedOut
    response        = $loadResp
    elapsed_s       = [math]::Round($loadSw.Elapsed.TotalSeconds, 1)
}
if ($loadResp) { Write-Log "Load returned: $($loadResp | ConvertTo-Json -Compress)" }

# --- step 6: health poll until ready + stable ---------------------------------
$deadline = (Get-Date).AddSeconds($HealthBudgetSec)
$stable = 0
$lastHealth = $null
$healthOk = $false
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds $HealthPollSec
    $h = Invoke-HealthRaw
    if ($null -eq $h) { $stable = 0; continue }
    $lastHealth = $h
    if ($h.status -eq 'ok' -and $h.loading -eq $false -and $h.loaded -eq $true) {
        $stable++
        if ($stable -ge $HealthStableRounds) { $healthOk = $true; break }
    } else {
        $stable = 0
    }
}
$Result.vram.after = (Get-VramUsedMiB)
$Result.steps.health = @{ ok = $healthOk; last = $lastHealth; stable_rounds = $stable; budget_sec = $HealthBudgetSec }
$Result.health_ok = $healthOk
if (-not $healthOk) {
    $lastJson = if ($lastHealth) { ($lastHealth | ConvertTo-Json -Compress -ErrorAction SilentlyContinue) } else { 'unreachable' }
    $detail = if ($lastHealth) { "status=$($lastHealth.status) loading=$($lastHealth.loading) loaded=$($lastHealth.loaded)" } else { 'health endpoint unreachable' }
    Write-Log "Health check FAILED after reload. Last health: $lastJson" 'ERROR'
    throw "Model did not pass health check after reload ($detail)."
}
Write-Log "Health OK after reload ($stable stable rounds)."

# --- step 7: inference probe --------------------------------------------------
if ($SkipProbe) {
    Write-Log 'SkipProbe: inference probe skipped.'
    $Result.steps.probe = @{ ok = $null; latency_ms = $null; completion_tokens = $null; model = $null; error = ''; skipped = $true }
} else {
    if (-not $ProbePrompt) { $ProbePrompt = 'Reply with the single word: pong' }
    $probe = Invoke-InferenceProbe -Prompt $ProbePrompt -MaxTokens $ProbeMaxTokens -TimeoutSec $ProbeTimeoutSec
    $Result.steps.probe = $probe
    if (-not $probe.ok) {
        throw "Inference probe failed after reload: $($probe.error)"
    }
}

# --- success ------------------------------------------------------------------
$Result.exit_code = 0
Write-Log '=== harness run complete: swap lifecycle OK ==='

# --- success: report + exit (the trap above guarantees a report on every failure path) ---
$Result.duration_s = [math]::Round(((Get-Date) - $StartAt).TotalSeconds, 1)
Write-Report $Result
Write-Log "=== harness done exit=0 duration=$($Result.duration_s)s ==="
Release-Lock
exit 0