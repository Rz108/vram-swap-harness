#Requires -Version 5.1
<#
.SYNOPSIS
    Arm the VRAM-swap watchdog: ensure exactly one loop instance is running and
    (unless -NoAutostart) that a user-level logon autostart entry exists to
    restart it after every logon. Idempotent and safe to call from anywhere.

.DESCRIPTION
    Called by:
      - the model launchers (start-qwen4.ps1 / start-inkling.ps1) right before
        `basalt serve`, so every server start also arms the watchdog;
      - the PowerShell profile (auto-arm on shell open, and Invoke-VramSwap);
      - manually, from any directory.

    Behaviour:
      1. If the watchdog loop is already running (live PID in watchdog.lock),
         do nothing and exit 0.
      2. Remove a stale watchdog.lock (loop died hard) so the next instance
         can acquire it.
      3. Register the Startup-folder autostart entry 'arm-vram-watchdog.vbs'
         if missing or changed (skipped with -NoAutostart). A hidden VBS
         wrapper re-launches the watchdog loop at every logon. This is the
         user-level equivalent of a logon scheduled task and needs NO admin
         rights (non-elevated schtasks /Create /SC ONLOGON is access-denied
         on this host, so the Startup folder is the persistence mechanism).
      4. Start the watchdog loop hidden (fire-and-forget). The loop
         self-guards via watchdog.lock, so overlapping starts are harmless.

    The watchdog itself (vram-watchdog.ps1) owns all swap logic: idle-gate,
    unload, bounded training, reload, health-check. This script only ensures
    the watchdog is armed; it never fires the harness directly.

.PARAMETER HarnessDir
    Directory containing vram-watchdog.ps1. Defaults to this script's folder.

.PARAMETER NoAutostart
    Do not register/verify the logon autostart entry; only ensure the loop
    process is running. Used by the profile auto-arm path so shell opens stay
    cheap (the Startup entry covers restarts across reboots). Alias:
    NoLogonTask (kept for backwards compatibility).

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File .\arm-vram-watchdog.ps1

.EXAMPLE
    .\arm-vram-watchdog.ps1 -NoAutostart
#>
[CmdletBinding()]
param(
    [string]$HarnessDir = '',
    [Alias('NoLogonTask')]
    [switch]$NoAutostart
)

$ErrorActionPreference = 'Stop'

if (-not $HarnessDir) { $HarnessDir = $PSScriptRoot }

$watchdogScript = Join-Path $HarnessDir 'vram-watchdog.ps1'
$lockPath       = Join-Path $HarnessDir 'watchdog.lock'
$configPath     = Join-Path $HarnessDir 'watchdog-config.json'
$vbsName        = 'arm-vram-watchdog.vbs'

function Write-ArmLog { param([string]$Msg, [string]$Level = 'INFO')
    Write-Host ('[{0}] [{1}] arm: {2}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Level, $Msg)
}

function Test-WatchdogLoopAlive {
    if (-not (Test-Path $lockPath)) { return $false }
    $owner = 0
    try { $owner = [int](Get-Content $lockPath -Raw).Trim() } catch { return $false }
    if ($owner -le 0) { return $false }
    try {
        $p = Get-Process -Id $owner -ErrorAction Stop
        return ($p.ProcessName -like 'powershell*')
    } catch { return $false }
}

if (-not (Test-Path $watchdogScript)) {
    Write-ArmLog "Watchdog script not found: $watchdogScript" 'ERROR'
    exit 1
}
if (-not (Test-Path $configPath)) {
    Write-ArmLog "Watchdog config not found: $configPath (loop will exit until config exists)" 'WARN'
}

# 1) already armed?
if (Test-WatchdogLoopAlive) {
    Write-ArmLog 'Watchdog loop already running; nothing to do.'
    exit 0
}

# 2) stale lock from a dead loop?
if (Test-Path $lockPath) {
    Write-ArmLog 'Stale watchdog.lock found (loop died); removing.' 'WARN'
    Remove-Item $lockPath -Force -ErrorAction SilentlyContinue
}

# 3) logon autostart via the user's Startup folder (no admin rights needed).
#    Hidden VBS wrapper -> launches the watchdog loop; the loop self-guards
#    via watchdog.lock, so a duplicate start at logon is harmless.
if (-not $NoAutostart) {
    try {
        $startupDir = [Environment]::GetFolderPath('Startup')
        $vbsPath = Join-Path $startupDir $vbsName
        # VBS: double the embedded quotes around the -File path.
        $vbsContent = @"
' VRAM-swap watchdog logon autostart (user-level, no admin rights).
' Managed by arm-vram-watchdog.ps1 -- do not edit by hand.
Set sh = CreateObject("WScript.Shell")
sh.Run "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ""$watchdogScript""", 0, False
"@
        $needsWrite = $true
        if (Test-Path $vbsPath) {
            $existing = Get-Content $vbsPath -Raw -ErrorAction SilentlyContinue
            if ($existing -eq $vbsContent) { $needsWrite = $false }
        }
        if ($needsWrite) {
            Set-Content -Path $vbsPath -Value $vbsContent -Encoding ASCII
            Write-ArmLog "Registered logon autostart: $vbsPath"
        } else {
            Write-ArmLog "Logon autostart already registered: $vbsPath"
        }
    } catch {
        Write-ArmLog "Autostart registration failed ($($_.Exception.Message)); loop will still start now." 'WARN'
    }
}

# 4) start the loop now (hidden; the loop self-guards via watchdog.lock)
try {
    Start-Process -FilePath 'powershell.exe' `
        -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-WindowStyle', 'Hidden', '-File', $watchdogScript) `
        -WindowStyle Hidden
    Write-ArmLog 'Watchdog loop start requested.'
} catch {
    Write-ArmLog "Failed to start watchdog loop: $($_.Exception.Message)" 'ERROR'
    exit 1
}
exit 0