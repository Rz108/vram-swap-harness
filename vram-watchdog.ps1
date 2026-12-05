<#
.SYNOPSIS
    VRAM watchdog: the global trigger layer for the Basalt VRAM-swap harness.

.DESCRIPTION
    Polls GPU VRAM usage. Whenever usage is at/above the configured trigger
    and the cooldown has elapsed, it launches harness.ps1, which owns the
    full swap lifecycle (idle-gate -> unload -> train -> reload -> health ->
    report). The watchdog itself never unloads or trains; it only detects and
    triggers, then records the outcome in watchdog-state.json.

    This is what makes the harness "recalled globally whenever a local model
    is used for inference, even from a different directory": a scheduled task
    (or the profile function) runs this script, and it fires the harness
    regardless of the caller's working directory.

    Design notes:
      - The idle gate lives in harness.ps1 (-IdleWaitSec), NOT here. The
        watchdog only pre-checks in_flight so it does not spawn a harness
        that would immediately abort. -SkipIdleGate bypasses the pre-check
        (testing / manual fire); the harness still gates on its own.
      - Single instance: watchdog.lock (this script) + harness.lock (harness).
      - Cooldown: at least cooldown_min between two fires, tracked in state.
      - All control endpoints are unauthenticated and reachable from any
        directory, so no cwd assumptions are made anywhere.

.PARAMETER ScanOnce
    Run a single scan (and possible fire), then exit. For scheduled tasks,
    cron-style triggers, and testing. Without this, the script loops every
    poll_sec.

.PARAMETER ConfigPath
    Path to watchdog-config.json. Default: watchdog-config.json beside this
    script.

.PARAMETER SkipIdleGate
    Bypass the in_flight pre-check before firing. The harness still runs its
    own idle gate, so this only affects whether the watchdog spawns the
    harness while the server is busy.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File .\vram-watchdog.ps1 -ScanOnce

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File .\vram-watchdog.ps1
#>
[CmdletBinding()]
param(
    [switch]$ScanOnce,
    [string]$ConfigPath = '',
    [switch]$SkipIdleGate
)

$ErrorActionPreference = 'Stop'

# NOTE: resolve $PSScriptRoot-dependent defaults in the body, not in param
# defaults (PS 5.1 + [CmdletBinding()] evaluates defaults before $PSScriptRoot).
if (-not $ConfigPath) { $ConfigPath = Join-Path $PSScriptRoot 'watchdog-config.json' }
$HarnessPath = Join-Path $PSScriptRoot 'harness.ps1'
$StatePath   = Join-Path $PSScriptRoot 'watchdog-state.json'
$LogFile     = Join-Path $PSScriptRoot 'watchdog.log'
$LockFile    = Join-Path $PSScriptRoot 'watchdog.lock'

# ------------------------------------------------------------ helpers -------
function Write-WLog {
    param([string]$Message, [string]$Level = 'INFO')
    $line = "[{0}] [{1}] {2}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Level, $Message
    Write-Host $line
    try { Add-Content -Path $LogFile -Value $line -Encoding UTF8 } catch {}
}

function Get-VramUsedMiB {
    try {
        $out = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null
        return [int]($out | Select-Object -First 1)
    } catch { return -1 }
}

function Get-InFlight {
    param([string]$BasaltBase)
    try {
        $s = Invoke-RestMethod -Uri "$BasaltBase/v1/status" -TimeoutSec 10
        if ($null -ne $s.activity -and $null -ne $s.activity.in_flight) { return [int]$s.activity.in_flight }
        return $null
    } catch { return $null }
}

function Test-ProcessAlive {
    param([int]$ProcessId)
    if ($ProcessId -le 0) { return $false }
    try { return ($null -ne (Get-Process -Id $ProcessId -ErrorAction Stop)) } catch { return $false }
}

# ------------------------------------------------------- state + lock -------
function Read-State {
    # Always return a plain hashtable: ConvertFrom-Json yields PSCustomObject,
    # whose keys cannot be mutated uniformly; normalize on read.
    if (-not (Test-Path $StatePath)) { return @{} }
    try {
        $raw = Get-Content $StatePath -Raw
        if (-not $raw.Trim()) { return @{} }
        $obj = $raw | ConvertFrom-Json
        $h = @{}
        foreach ($p in $obj.PSObject.Properties) { $h[$p.Name] = $p.Value }
        return $h
    } catch { return @{} }
}

function Write-State {
    param([hashtable]$State)
    try { $State | ConvertTo-Json -Depth 5 | Set-Content -Path $StatePath -Encoding UTF8 }
    catch { Write-WLog "Failed to write state: $_" 'ERROR' }
}

function Enter-WatchdogLock {
    if (Test-Path $LockFile) {
        $owner = 0
        try { $owner = [int](Get-Content $LockFile -Raw).Trim() } catch {}
        if (Test-ProcessAlive $owner) {
            Write-WLog "Another watchdog (PID $owner) is already running." 'WARN'
            return $false
        }
        Write-WLog "Removing stale watchdog lock (PID $owner dead)." 'WARN'
        Remove-Item $LockFile -Force -ErrorAction SilentlyContinue
    }
    try { Set-Content -Path $LockFile -Value $PID -Encoding ASCII; return $true }
    catch { Write-WLog "Failed to create watchdog lock: $_" 'ERROR'; return $false }
}

function Exit-WatchdogLock {
    try {
        if (Test-Path $LockFile) {
            $owner = 0
            try { $owner = [int](Get-Content $LockFile -Raw).Trim() } catch {}
            if ($owner -eq $PID) { Remove-Item $LockFile -Force -ErrorAction SilentlyContinue }
        }
    } catch {}
}

# ----------------------------------------------------------- config ---------
if (-not (Test-Path $ConfigPath)) {
    # Fall back to the bundled example config when the local config is missing
    # (only when using the default path, so an explicit -ConfigPath still errors).
    $examplePath = Join-Path $PSScriptRoot 'watchdog-config.example.json'
    if ((Test-Path $examplePath) -and ($ConfigPath -eq (Join-Path $PSScriptRoot 'watchdog-config.json'))) {
        Write-WLog "Config not found: $ConfigPath - using example config." 'WARN'
        $ConfigPath = $examplePath
    } else {
        Write-WLog "Config not found: $ConfigPath" 'ERROR'
        exit 2
    }
}
try { $cfg = Get-Content $ConfigPath -Raw | ConvertFrom-Json }
catch { Write-WLog "Config parse error: $($_.Exception.Message)" 'ERROR'; exit 2 }

function Get-CfgInt { param($Cfg, [string]$Name, $Default)
    if ($Cfg.PSObject.Properties[$Name]) { try { return [int]$Cfg.$Name } catch { return $Default } }
    return $Default
}
function Get-CfgStr { param($Cfg, [string]$Name, $Default)
    if ($Cfg.PSObject.Properties[$Name] -and "$($Cfg.$Name)" -ne '') { return [string]$Cfg.$Name }
    return $Default
}

$enabled       = if ($cfg.PSObject.Properties['enabled']) { [bool]$cfg.enabled } else { $true }
$trigger_mib   = Get-CfgInt $cfg 'trigger_mib'   14400
$poll_sec      = Get-CfgInt $cfg 'poll_sec'      60
$cooldown_min  = Get-CfgInt $cfg 'cooldown_min'  10
$idle_wait_sec = Get-CfgInt $cfg 'idle_wait_sec' 120
$basalt_base   = Get-CfgStr $cfg 'basalt_base'   'http://127.0.0.1:8083'
$passthrough   = Get-CfgStr $cfg 'harness_passthrough' ''

if ($poll_sec -lt 1) { $poll_sec = 1 }

# --------------------------------------------------------- idle gate --------
function Wait-IdlePreCheck {
    # Pre-check so we do not spawn a harness that immediately aborts.
    # idle_wait_sec == 0  -> fail fast: skip unless already idle/unknown.
    # idle_wait_sec >  0  -> poll up to that many seconds.
    $deadline = (Get-Date).AddSeconds($idle_wait_sec)
    while ($true) {
        $n = Get-InFlight -BasaltBase $basalt_base
        if ($null -eq $n) { Write-WLog 'Basalt unreachable for idle pre-check; firing anyway.' 'WARN'; return $true }
        if ($n -eq 0) { return $true }
        if ($idle_wait_sec -le 0) { return $false }
        if ((Get-Date) -ge $deadline) { return $false }
        Start-Sleep -Seconds 3
    }
}

# ----------------------------------------------------------- fire -----------
function Invoke-Fire {
    if (-not (Test-Path $HarnessPath)) {
        Write-WLog "Harness not found: $HarnessPath" 'ERROR'
        return -1
    }
    $hArgs = @('-NoProfile','-ExecutionPolicy','Bypass','-File', $HarnessPath, '-IdleWaitSec', [string]$idle_wait_sec)
    if ($cfg.PSObject.Properties['basalt_base'] -and "$($cfg.basalt_base)" -ne '') {
        $hArgs += @('-BasaltBase', [string]$cfg.basalt_base)
    }
    if ($cfg.PSObject.Properties['train_script'] -and "$($cfg.train_script)" -ne '') {
        $ts = [string]$cfg.train_script
        # Relative paths resolve against the watchdog's own directory.
        if (-not [System.IO.Path]::IsPathRooted($ts)) { $ts = Join-Path $PSScriptRoot $ts }
        $hArgs += @('-TrainScript', $ts)
    }
    if ($cfg.PSObject.Properties['train_args'] -and "$($cfg.train_args)" -ne '') {
        $tArgs = @("$($cfg.train_args)" -split '\s+' | Where-Object { $_ })
        if ($tArgs) { $hArgs += '-TrainArgs'; $hArgs += $tArgs }
    }
    if ($cfg.PSObject.Properties['timeout_sec']) {
        try { $hArgs += @('-TimeoutSec', [string][int]$cfg.timeout_sec) } catch {}
    }
    if ($passthrough) {
        foreach ($tok in ($passthrough -split '\s+' | Where-Object { $_ })) { $hArgs += $tok }
    }

    # Build a properly quoted argument string for ProcessStartInfo.Arguments.
    $quotedArgs = foreach ($a in $hArgs) {
        if ($a -match '[\s"]') { '"' + ($a -replace '"', '\"') + '"' } else { $a }
    }
    $argStr = $quotedArgs -join ' '

    Write-WLog ("Firing harness: powershell.exe {0}" -f $argStr)

    # Launch via System.Diagnostics.Process directly. Start-Process -PassThru
    # returns a Process object whose .ExitCode is unreliable in this environment
    # (observed empty), which made the watchdog misread a successful harness run
    # as a failure. Process.Start + WaitForExit returns a trustworthy ExitCode.
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName        = 'powershell.exe'
    $psi.Arguments       = $argStr
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow  = $true

    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    try {
        $null = $proc.Start()
    } catch {
        Write-WLog "Failed to launch harness: $($_.Exception.Message)" 'ERROR'
        return -1
    }

    # Bounded wait: the harness is itself bounded (TimeoutSec + HealthBudget),
    # but never trust a child to always exit. Cap at 2h, then kill.
    $capMs = 2 * 60 * 60 * 1000
    if (-not $proc.WaitForExit($capMs)) {
        Write-WLog 'Harness exceeded 2h cap; killing.' 'ERROR'
        try { $proc.Kill() } catch {}
        $proc.Dispose()
        return -1
    }
    # Process exited within the cap. A trailing no-arg WaitForExit guarantees the
    # exit code has been fully retrieved before we read it.
    try { $proc.WaitForExit() } catch {}
    $code = $proc.ExitCode
    $proc.Dispose()
    if ($null -eq $code) {
        Write-WLog 'Harness exited but exit code unavailable; treating as failure.' 'WARN'
        return -1
    }
    Write-WLog ("Harness exited with code {0}" -f $code)
    return $code
}

# ----------------------------------------------------------- scan -----------
function Invoke-Scan {
    $vram = Get-VramUsedMiB
    $now  = Get-Date
    $state = Read-State
    $result = @{
        scan_ts        = $now.ToString('s')
        vram_used_mib  = $vram
        trigger_mib    = $trigger_mib
        action         = 'skip'
        reason         = ''
        harness_exit   = $null
    }

    if (-not $enabled) {
        $result.action = 'disabled'; $result.reason = 'enabled=false'
        Write-WLog 'Watchdog disabled (enabled=false).'
        Write-State $state
        return $result
    }
    if ($vram -lt 0) {
        $result.action = 'vram_unknown'; $result.reason = 'nvidia-smi query failed'
        Write-WLog 'nvidia-smi query failed; skipping scan.' 'WARN'
        Write-State $state
        return $result
    }

    Write-WLog ("Scan: VRAM {0} MiB used (trigger {1} MiB)." -f $vram, $trigger_mib)
    $result.last_vram_used_mib = $vram
    $result.last_scan = $now.ToString('s')

    if ($vram -lt $trigger_mib) {
        $result.action = 'below_trigger'; $result.reason = "vram $vram < trigger $trigger_mib"
        Write-WLog "Below trigger ($vram < $trigger_mib MiB); nothing to do."
        Write-State $state
        return $result
    }

    # cooldown
    if ($state.ContainsKey('last_trigger') -and "$($state['last_trigger'])" -ne '') {
        $lt = [datetime]::MinValue
        if ([datetime]::TryParse([string]$state['last_trigger'], [ref]$lt)) {
            $elapsedMin = ($now - $lt).TotalMinutes
            if ($elapsedMin -lt $cooldown_min) {
                $remain = [math]::Round($cooldown_min - $elapsedMin, 1)
                $result.action = 'cooldown'; $result.reason = "$remain min remaining"
                Write-WLog "In cooldown; $remain min until next fire."
                Write-State $state
                return $result
            }
        }
    }

    # idle pre-check
    if (-not $SkipIdleGate) {
        $inFlight = Get-InFlight -BasaltBase $basalt_base
        $result.in_flight = $inFlight
        if (-not (Wait-IdlePreCheck)) {
            $result.action = 'busy'; $result.reason = "in_flight=$inFlight, idle_wait_sec=$idle_wait_sec"
            Write-WLog "Server busy (in_flight=$inFlight); skipping this cycle." 'WARN'
            Write-State $state
            return $result
        }
    }

    # fire
    $code = Invoke-Fire
    $result.action = 'fired'
    $result.harness_exit = $code
    $result.reason = if ($code -eq 0) { 'harness ok' } else { "harness exit $code" }

    $state['last_trigger']      = $now.ToString('s')
    $state['last_harness_exit'] = $code
    $state['last_result']       = $result.action
    if ($state.ContainsKey('fires_total')) {
        try { $state['fires_total'] = [int]$state['fires_total'] + 1 } catch { $state['fires_total'] = 1 }
    } else { $state['fires_total'] = 1 }
    Write-State $state

    if ($code -eq 0) { Write-WLog 'Fire complete: harness exited 0.' }
    else { Write-WLog "Fire complete: harness exited $code (see harness report)." 'WARN' }
    return $result
}

# ----------------------------------------------------------- main -----------
Write-WLog '=== watchdog start ==='
Write-WLog ("Config: {0} | trigger={1} MiB poll={2}s cooldown={3}min idle_wait={4}s passthrough='{5}'" -f `
    $ConfigPath, $trigger_mib, $poll_sec, $cooldown_min, $idle_wait_sec, $passthrough)

if (-not $ScanOnce) {
    if (-not (Enter-WatchdogLock)) { exit 0 }
}

$exitCode = 0
try {
    if ($ScanOnce) {
        $r = Invoke-Scan
        Write-WLog ("ScanOnce result: action={0} reason={1}" -f $r.action, $r.reason)
        # ScanOnce exits 0 even on skip/busy; only config/load errors exit non-zero.
        if ($r.action -eq 'fired' -and $r.harness_exit -ne 0) { $exitCode = 1 }
    }
    else {
        while ($true) {
            $r = Invoke-Scan
            Start-Sleep -Seconds $poll_sec
        }
    }
} catch {
    Write-WLog "FATAL: $($_.Exception.Message)" 'ERROR'
    $exitCode = 1
} finally {
    if (-not $ScanOnce) { Exit-WatchdogLock }
    Write-WLog ("=== watchdog done exit={0} ===" -f $exitCode)
}
exit $exitCode