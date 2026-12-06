<#
.SYNOPSIS
    VRAM watchdog: the global trigger layer for the Basalt VRAM-swap harness.

.DESCRIPTION
    Polls GPU VRAM usage. Whenever usage is at/above the configured trigger
    and the cooldown has elapsed, it launches harness.ps1, which owns the
    full swap lifecycle (idle-gate -> unload -> train -> reload -> health ->
    probe -> report). The watchdog itself never unloads or trains; it only
    detects and triggers, then records the outcome in watchdog-state.json.

    This is what makes the harness "recalled globally whenever a local model
    is used for inference, even from a different directory": a scheduled task
    (or the profile function) runs this script, and it fires the harness
    regardless of the caller's working directory.

    Design notes:
      - The idle gate lives in harness.ps1 (-IdleWaitSec), NOT here. The
        watchdog only pre-checks in_flight so it does not spawn a harness
        that would immediately abort. -SkipIdleGate bypasses the pre-check
        (testing / manual fire); the harness still gates on its own.
      - Single instance: watchdog.lock (this script) + harness.lock
        (harness.ps1). A second watchdog exits immediately; -ScanOnce bypasses
        the lock so it can probe a running system safely.
      - Cooldown: state.last_trigger. A failed run does NOT clear the
        cooldown; the next attempt waits trigger_cooldown_min from the last
        attempt.
      - Jobs: config "jobs" maps job names to {train_script, train_args,
        timeout_sec}; "default_job" picks the job used when firing without
        -Job. Legacy top-level train_script/train_args/timeout_sec keys still
        work when no jobs map exists.
      - Schedule: config "schedule" {enabled, time "HH:mm", job} fires the
        harness at/after that time once per day (state.last_scheduled_run),
        regardless of VRAM pressure. The harness idle gate still applies.
      - TrainArgs is passed to the harness as ONE whitespace-joined string:
        PowerShell -File argument binding otherwise splits stray tokens into
        subsequent harness parameters (silent misbinding).

.PARAMETER ConfigPath
    Path to watchdog-config.json. Defaults to watchdog-config.json next to
    this script; falls back to watchdog-config.example.json (with a warning)
    when the default is missing. An EXPLICIT -ConfigPath that is missing is a
    hard error (exit 2).

.PARAMETER DryRun
    Do not launch the harness; log the decision only. Also forces the
    in-flight pre-check to be reported. Safe for repeated verification.

.PARAMETER ScanOnce
    Run one scan iteration and exit (no loop). Bypasses the single-instance
    lock so it can be used while the watchdog service is running.

.PARAMETER SkipIdleGate
    Do not pre-check /v1/status for in-flight requests before firing. The
    harness STILL applies its own idle gate. Intended for testing.

.PARAMETER Job
    Fire a specific job from the config "jobs" map (manual/testing).

.PARAMETER ListJobs
    Print the configured jobs and exit.

.PARAMETER RunScheduled
    Force the scheduled-training path once (uses config "schedule"; ignores
    the VRAM trigger and cooldown). Intended for testing.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File vram-watchdog.ps1
    (long-running poll loop; this is what arm-vram-watchdog.ps1 registers)

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File vram-watchdog.ps1 -ScanOnce
    (single probe; safe while running)

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File vram-watchdog.ps1 -ListJobs
    (print job registry)

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File vram-watchdog.ps1 -RunScheduled
    (force today's scheduled run now)

.NOTES
    Part of the VRAM-swap harness. Companion files: harness.ps1 (the swap),
    watchdog-config.example.json (config schema), arm-vram-watchdog.ps1
    (idempotent re-arm), verify-syntax.ps1 (parse checks).
#>
[CmdletBinding()]
param(
    [string]$ConfigPath,
    [switch]$DryRun,
    [switch]$ScanOnce,
    [switch]$SkipIdleGate,
    [string]$Job,
    [switch]$ListJobs,
    [switch]$RunScheduled
)

$ErrorActionPreference = 'Stop'

# --- config path resolution --------------------------------------------------
$defaultCfg = Join-Path $PSScriptRoot 'watchdog-config.json'
if (-not $ConfigPath) {
    if (Test-Path -LiteralPath $defaultCfg) {
        $ConfigPath = $defaultCfg
    } else {
        $ConfigPath = Join-Path $PSScriptRoot 'watchdog-config.example.json'
        Write-Warning "Default watchdog-config.json not found; using $ConfigPath (edit and re-run arm-vram-watchdog.ps1 to make it yours)."
    }
} elseif (-not (Test-Path -LiteralPath $ConfigPath)) {
    Write-Error "ConfigPath not found: $ConfigPath"
    exit 2
}

$Config = Get-Content -LiteralPath $ConfigPath -Raw -ErrorAction Stop | ConvertFrom-Json
$BaseUrl      = if ($Config.base_url)     { $Config.base_url }     else { 'http://127.0.0.1:8083' }
$TriggerMiB   = if ($Config.trigger_mib)  { [double]$Config.trigger_mib }  else { 15360 }
$CooldownMin  = if ($Config.trigger_cooldown_min) { [int]$Config.trigger_cooldown_min } else { 90 }
$PollSec      = if ($Config.poll_sec)     { [int]$Config.poll_sec } else { 60 }
$HarnessPath  = if ($Config.harness_path) { $Config.harness_path }  else { Join-Path $PSScriptRoot 'harness.ps1' }
$TrainTimeout = if ($Config.train_timeout_sec) { [int]$Config.train_timeout_sec } else { 7200 }
$StatePath    = if ($Config.state_path)   { $Config.state_path }    else { Join-Path $PSScriptRoot 'watchdog-state.json' }

# --- probe settings (passed through to harness.ps1) ---------------------------
$ProbeEnabled      = if ($null -ne $Config.probe_enabled)      { [bool]$Config.probe_enabled }      else { $true }
$ProbePrompt       = if ($Config.probe_prompt)                 { $Config.probe_prompt }             else { 'Reply with the single word: pong' }
$ProbeTimeoutSec   = if ($Config.probe_timeout_sec)            { [int]$Config.probe_timeout_sec }   else { 90 }
$ProbeMaxTokens    = if ($Config.probe_max_tokens)             { [int]$Config.probe_max_tokens }    else { 32 }

# --- schedule ------------------------------------------------------------------
$Schedule = $null
if ($Config.schedule) {
    $Schedule = [pscustomobject]@{
        Enabled = [bool]$Config.schedule.enabled
        Time    = "$($Config.schedule.time)"
        Job     = "$($Config.schedule.job)"
    }
}

# --- job resolution --------------------------------------------------------------
# Returns a spec hashtable: Name, TrainScript, TrainArgs (joined string),
# TimeoutSec. $null when a NAMED job is unknown; legacy fallback keeps old
# configs working when no "jobs" map exists.
function Resolve-JobSpec {
    param([object]$Cfg, [string]$Name)

    $jobsMap = $Cfg.jobs
    if ($jobsMap) {
        if ($Name) {
            $prop = $jobsMap.PSObject.Properties[$Name]
            if (-not $prop) { return $null }
            $j = $prop.Value
            return @{
                Name        = $Name
                TrainScript = "$($j.train_script)"
                TrainArgs   = (@($j.train_args) -join ' ').Trim()
                TimeoutSec  = if ($j.timeout_sec) { [int]$j.timeout_sec } else { $TrainTimeout }
            }
        }
        if ($Cfg.default_job) {
            return Resolve-JobSpec -Cfg $Cfg -Name "$($Cfg.default_job)"
        }
        # jobs map exists but no default_job and no name: first job wins
        $first = $jobsMap.PSObject.Properties | Select-Object -First 1
        if ($first) { return Resolve-JobSpec -Cfg $Cfg -Name $first.Name }
        return $null
    }

    # legacy top-level keys
    $script = if ($Cfg.train_script) { "$($Cfg.train_script)" } else { '' }
    if (-not $script) { return $null }
    return @{
        Name        = if ($Name) { $Name } else { 'default' }
        TrainScript = $script
        TrainArgs   = (@($Cfg.train_args) -join ' ').Trim()
        TimeoutSec  = $TrainTimeout
    }
}

# --- logging ---------------------------------------------------------------------
# Watchdog events are teed to watchdog.log so the invisible-window fire path
# (logon VBS launches the loop with no console) still leaves a forensic trace.
# Write-WatchDogLog never throws: logging must not kill the loop.
$WatchDogLogPath = Join-Path $PSScriptRoot 'watchdog.log'
function Write-WatchDogLog([string]$Message, [string]$Color = 'Gray') {
    try {
        $ts = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
        Add-Content -LiteralPath $WatchDogLogPath -Value ("[$ts] $Message") -Encoding UTF8
    } catch { }
    Write-Host $Message -ForegroundColor $Color
}

# --- -ListJobs -----------------------------------------------------------------
if ($ListJobs) {
    Write-WatchDogLog "Config: $ConfigPath"
    $jobsMap = $Config.jobs
    if ($jobsMap) {
        $props = $jobsMap.PSObject.Properties
        Write-WatchDogLog ("Jobs ({0}):" -f $props.Count)
        foreach ($p in $props) {
            $j = $p.Value
            $dflt = if ($Config.default_job -eq $p.Name) { '  [default]' } else { '' }
            Write-WatchDogLog ("  {0,-12} script={1} timeout={2}s args='{3}'{4}" -f `
                $p.Name, $j.train_script, $(if ($j.timeout_sec) { $j.timeout_sec } else { $TrainTimeout }), `
                (@($j.train_args) -join ' '), $dflt)
        }
    } else {
        Write-WatchDogLog 'Jobs: (none configured; using legacy top-level train_script/train_args)'
        Write-WatchDogLog ("  default       script={0} timeout={1}s args='{2}'" -f `
            $Config.train_script, $TrainTimeout, (@($Config.train_args) -join ' '))
    }
    if ($Schedule) {
        Write-WatchDogLog ("Schedule: {0} at {1} (job: {2})" -f `
            $(if ($Schedule.Enabled) { 'enabled' } else { 'disabled' }), $Schedule.Time, $Schedule.Job)
    } else {
        Write-WatchDogLog 'Schedule: (not configured)'
    }
    exit 0
}

# --- single-instance lock (ScanOnce bypasses) ------------------------------------
$LockPath = Join-Path $PSScriptRoot 'watchdog.lock'
if (-not $ScanOnce) {
    if (Test-Path -LiteralPath $LockPath) {
        $lockPid = (Get-Content -LiteralPath $LockPath -Raw).Trim()
        $alive = $false
        if ($lockPid -match '^\d+$') {
            $alive = [bool](Get-Process -Id ([int]$lockPid) -ErrorAction SilentlyContinue)
        }
        if ($alive) {
            Write-WatchDogLog "watchdog already running (PID $lockPid); exiting."
            exit 0
        }
        Write-WatchDogLog "Removing stale watchdog.lock (PID $lockPid not running)."
        Remove-Item -LiteralPath $LockPath -Force -ErrorAction SilentlyContinue
    }
    Set-Content -LiteralPath $LockPath -Value $PID -Encoding ascii
}

# --- state ------------------------------------------------------------------------
function Get-State {
    if (Test-Path -LiteralPath $StatePath) {
        try { return Get-Content -LiteralPath $StatePath -Raw -ErrorAction Stop | ConvertFrom-Json }
        catch { return $null }
    }
    return $null
}
function Save-State($obj) {
    $obj | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $StatePath -Encoding utf8
}
function Convert-StateDate($Value) {
    # PS 5.1 gotcha: ConvertTo-Json serializes [datetime] as
    # {value,DisplayHint,DateTime}; ConvertFrom-Json then yields a
    # PSCustomObject that cannot be cast to [datetime] (threw on every
    # restart after the first fire wrote state). Normalize all stored
    # shapes -- [datetime], legacy PSCustomObject, ISO string -- to [datetime].
    if ($null -eq $Value) { return $null }
    if ($Value -is [datetime]) { return $Value }
    if ($Value.PSObject -and $Value.PSObject.Properties['DateTime']) {
        try { return [datetime]$Value.DateTime } catch { return $null }
    }
    try { return [datetime]::Parse("$Value") } catch { return $null }
}

# --- helpers ----------------------------------------------------------------------
function Get-VramUsedMiB {
    try {
        $out = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null
        if ($LASTEXITCODE -eq 0 -and $out) { return [double](($out | Select-Object -First 1).Trim()) }
    } catch { }
    return -1.0
}

function Get-InFlight {
    # Returns in-flight request count (busy+queued) or -1 when status is unavailable.
    try {
        $s = Invoke-RestMethod -Uri "$BaseUrl/v1/status" -TimeoutSec 5 -ErrorAction Stop
        if ($s.activity) { return [int]($s.activity.busy) + [int]($s.activity.queued) }
    } catch { }
    return -1
}

function ConvertTo-FireArg {
    # PS 5.1 gotcha: Start-Process -ArgumentList joins array elements WITHOUT
    # quoting, so any value containing spaces gets tokenized by the child's
    # command-line parser (a stray token like 'single' used to bind
    # positionally to -IdleWaitSec and kill the harness before its body ran).
    # Values that need it get wrapped in escaped double quotes.
    param([string]$Value)
    if ($null -eq $Value) { return '' }
    if ($Value -match '[\s"]') { return '"' + ($Value -replace '"', '\"') + '"' }
    return $Value
}

function Invoke-Fire {
    param([string]$Tag, [hashtable]$Spec)

    Write-WatchDogLog ("FIRE ({0}): vram={1} MiB >= {2} MiB; launching harness.ps1" -f $Tag, [math]::Round($Vram,0), $TriggerMiB)

    if ($DryRun) {
        Write-WatchDogLog ("DryRun: would launch harness.ps1 (job={0}, probe={1}, timeout={2}s)" -f $Spec.Name, $ProbeEnabled, $Spec.TimeoutSec)
        return $true
    }

    # TrainArgs passed as ONE joined string: -File arg binding would otherwise
    # split stray tokens into subsequent harness parameters (silent misbinding).
    # Every value goes through ConvertTo-FireArg so multi-word values (probe
    # prompt, train args) survive Start-Process argument joining as one token.
    # Note: -SkipIdleGate is watchdog-only (skips the pre-check above). The
    # harness ALWAYS applies its own idle gate (-IdleWaitSec); it has no such
    # switch and must not be passed one.
    $fireArgs = @(
        '-NoProfile','-ExecutionPolicy','Bypass','-File', (ConvertTo-FireArg $HarnessPath),
        '-BasaltBase', (ConvertTo-FireArg $BaseUrl),
        '-Job', (ConvertTo-FireArg $Spec.Name),
        '-TrainScript', (ConvertTo-FireArg $Spec.TrainScript),
        '-TimeoutSec', [string]$Spec.TimeoutSec
    )
    if ($Spec.TrainArgs) {
        $fireArgs += '-TrainArgs'
        $fireArgs += (ConvertTo-FireArg $Spec.TrainArgs)
    }
    if (-not $ProbeEnabled)                    { $fireArgs += '-SkipProbe' }
    if ($ProbePrompt)                          { $fireArgs += @('-ProbePrompt', (ConvertTo-FireArg $ProbePrompt)) }
    if ($ProbeTimeoutSec)                      { $fireArgs += @('-ProbeTimeoutSec', $ProbeTimeoutSec) }
    if ($ProbeMaxTokens)                       { $fireArgs += @('-ProbeMaxTokens', $ProbeMaxTokens) }

    $p = Start-Process -FilePath 'powershell.exe' -ArgumentList $fireArgs -PassThru -WindowStyle Hidden
    # Cap the wait: harness bounds training itself; 2h covers even the largest jobs.
    if (-not $p.WaitForExit(7200000)) {
        Write-WatchDogLog ("harness exceeded 2h; killing PID {0}" -f $p.Id)
        try { $p.Kill() } catch { }
    }
    $harnessExit = try { $p.ExitCode } catch { $null }
    if ($null -eq $harnessExit) { $harnessExit = -1 }
    Write-WatchDogLog ("harness.ps1 exited with code {0}" -f $harnessExit)
    return ($harnessExit -eq 0)
}

# --- -RunScheduled: force the scheduled path once ----------------------------------
if ($RunScheduled) {
    if (-not $Schedule -or -not $Schedule.Enabled) {
        Write-Error 'No schedule configured/enabled in config.'
        exit 2
    }
    $spec = Resolve-JobSpec -Cfg $Config -Name $Schedule.Job
    if (-not $spec) {
        Write-Error "Scheduled job '$($Schedule.Job)' not found in config jobs map."
        exit 2
    }
    $Vram = Get-VramUsedMiB
    $ok = Invoke-Fire -Tag 'scheduled' -Spec $spec
    $st = Get-State
    if (-not $st) { $st = [pscustomobject]@{ last_trigger = $null; last_result = $null; last_scheduled_run = $null } }
    $st | Add-Member -NotePropertyName last_scheduled_run -NotePropertyValue (Get-Date -Format 'yyyy-MM-dd') -Force
    Save-State $st
    Write-WatchDogLog ("Scheduled run {0} (job {1})." -f $(if ($ok) { 'succeeded' } else { 'FAILED' }), $spec.Name)
    exit $(if ($ok) { 0 } else { 1 })
}

# --- main loop -----------------------------------------------------------------------
Write-WatchDogLog ("watchdog: base={0} trigger>={1} MiB cooldown={2}min poll={3}s harness={4} dry={5} skipIdleGate={6} job={7}" -f `
    $BaseUrl, $TriggerMiB, $CooldownMin, $PollSec, $HarnessPath, $DryRun, $SkipIdleGate, $(if ($Job) { $Job } else { '(default)' }))

try {
    while ($true) {
        $Vram = Get-VramUsedMiB
        if ($Vram -lt 0) {
            Write-WatchDogLog "nvidia-smi failed; retrying in ${PollSec}s"
        } else {
            $st = Get-State
            $lastTrigger = if ($st) { Convert-StateDate $st.last_trigger } else { $null }
            $cooldownOk = (-not $lastTrigger) -or ((Get-Date) -ge $lastTrigger.AddMinutes($CooldownMin))

            # --- scheduled training (independent of VRAM pressure) ---
            $schedDue = $false
            if ($Schedule -and $Schedule.Enabled -and $Schedule.Time) {
                $today = Get-Date -Format 'yyyy-MM-dd'
                $lastSched = if ($st -and $st.last_scheduled_run) { "$($st.last_scheduled_run)" } else { $null }
                $nowHHmm = (Get-Date).ToString('HH:mm')
                if ($lastSched -ne $today -and $nowHHmm -ge $Schedule.Time) { $schedDue = $true }
            }

            if ($schedDue) {
                $spec = Resolve-JobSpec -Cfg $Config -Name $Schedule.Job
                if (-not $spec) {
                    Write-WatchDogLog "SCHEDULE ERROR: job '$($Schedule.Job)' not found; marking today attempted to avoid daily spam."
                    if (-not $st) { $st = [pscustomobject]@{ last_trigger = $null; last_result = $null } }
                    $st | Add-Member -NotePropertyName last_scheduled_run -NotePropertyValue (Get-Date -Format 'yyyy-MM-dd') -Force
                    Save-State $st
                } else {
                    if (-not $SkipIdleGate) {
                        $infl = Get-InFlight
                        if ($infl -gt 0) {
                            Write-WatchDogLog ("Schedule due but in_flight={0}; deferring to next poll." -f $infl)
                            if ($ScanOnce) { break }
                            Start-Sleep -Seconds $PollSec
                            continue
                        }
                    }
                    $ok = Invoke-Fire -Tag 'scheduled' -Spec $spec
                    if (-not $st) { $st = [pscustomobject]@{ last_trigger = $null; last_result = $null } }
                    $st | Add-Member -NotePropertyName last_scheduled_run -NotePropertyValue (Get-Date -Format 'yyyy-MM-dd') -Force
                    $st | Add-Member -NotePropertyName last_result -NotePropertyValue $(if ($ok) { 'scheduled_ok' } else { 'scheduled_fail' }) -Force
                    Save-State $st
                    if ($ScanOnce) { break }
                    Start-Sleep -Seconds $PollSec
                    continue
                }
            }

            if ($Vram -ge $TriggerMiB -and $cooldownOk) {
                # Pre-check in-flight so we do not spawn a harness that instantly aborts.
                if (-not $SkipIdleGate) {
                    $infl = Get-InFlight
                    if ($infl -gt 0) {
                        Write-WatchDogLog ("VRAM at limit but in_flight={0}; deferring to next poll." -f $infl)
                        if ($ScanOnce) { break }
                        Start-Sleep -Seconds $PollSec
                        continue
                    }
                }

                # Resolve job: -Job > default_job > legacy top-level
                $spec = Resolve-JobSpec -Cfg $Config -Name $Job
                if (-not $spec) {
                    Write-Error "Job '$Job' not found in config. Use -ListJobs to see available jobs."
                    exit 2
                }

                # Record attempt BEFORE firing: failures must not bypass cooldown.
                if (-not $st) { $st = [pscustomobject]@{ last_trigger = $null; last_result = $null } }
                $st | Add-Member -NotePropertyName last_trigger -NotePropertyValue ((Get-Date).ToString('s')) -Force
                Save-State $st

                $ok = Invoke-Fire -Tag 'trigger' -Spec $spec

                $st = Get-State
                if (-not $st) { $st = [pscustomobject]@{ last_trigger = $null } }
                $st | Add-Member -NotePropertyName last_result -NotePropertyValue $(if ($ok) { 'ok' } else { 'fail' }) -Force
                Save-State $st
            }
        }
        if ($ScanOnce) { break }
        Start-Sleep -Seconds $PollSec
    }
} finally {
    if (-not $ScanOnce -and (Test-Path -LiteralPath $LockPath)) {
        Remove-Item -LiteralPath $LockPath -Force -ErrorAction SilentlyContinue
    }
}