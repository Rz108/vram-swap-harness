# VRAM Swap Harness

A VRAM-aware swap harness for Windows. It watches your local inference server's
GPU memory; when a model fills VRAM to its limit, it:

1. **Detects** the limit (VRAM used ≥ threshold, via `nvidia-smi`)
2. **Waits for idle** (no in-flight inference requests)
3. **Unloads** the inference model (`POST /unload`) and verifies VRAM was freed
4. **Runs a bounded training job** (hard timeout — the job is killed if it exceeds it)
5. **Reloads** the inference model (`POST /load`)
6. **Health-checks** the reloaded server (never reports "back" without proof)
7. **Probes** it with a real completion request (the server must answer, not just report healthy)
8. **Writes a JSON report** and appends a line to the trend ledger, then exits 0 only if everything succeeded

The whole cycle is driven by a background watchdog with a single-instance lock,
cooldown between fires, optional scheduled training, and a global arm script so
it survives reboots.

Built and verified against [Basalt](https://github.com/lora-network/basalt)-style
local inference servers on Windows (PowerShell 5.1, NVIDIA GPUs, CUDA training).

## Components

| File | Role |
|---|---|
| `harness.ps1` | The swap itself: idle-gate → unload → verify → train → reload → health-check → probe → report |
| `vram-watchdog.ps1` | Background loop: polls VRAM, applies cooldown, resolves job specs, fires the harness |
| `arm-vram-watchdog.ps1` | Idempotent entry point: registers logon autostart + starts the watchdog |
| `watchdog-config.example.json` | Config template (copy to `watchdog-config.json`) |
| `detector-train.py` | Example production training job (image-classification CNN, PyTorch) |
| `smoke-train.py` | Argument-less synthetic smoke-training job (for quick tests) |
| `probe-basalt.ps1` | Server probe: status, VRAM, endpoints |
| `probe-status.ps1` | Probes `/v1/status` and `/api/monitor` |
| `probe-unload-load.ps1` | Probes unload/load behavior while the server is up |
| `test-watchdog-fire.ps1` | Fire-path verification (dry-run, safe to run anytime) |
| `verify-syntax.ps1` | Parser check for all `.ps1`/`.py` files in this folder |

## Quick start

Requirements: Windows PowerShell 5.1+ (no PowerShell 7 needed), an NVIDIA GPU
with `nvidia-smi` on PATH, a Basalt-style inference server exposing
`/health`, `/v1/status`, `/unload`, `/load`, and (for real training jobs)
Python with PyTorch.

```powershell
# 1. Clone anywhere, then create your config from the template
Copy-Item watchdog-config.example.json watchdog-config.json
notepad watchdog-config.json   # set trigger_mib, base_url, jobs/default_job, ...

# 2. Arm it (registers logon autostart, starts the watchdog loop)
.\arm-vram-watchdog.ps1

# 3. Verify
.\vram-watchdog.ps1 -ListJobs
Get-Content watchdog.log -Tail 20
Get-Content watchdog-state.json
```

To stop: kill the watchdog process (PID is in `watchdog.lock`), then remove the
Startup-folder entry `%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\arm-vram-watchdog.vbs`.

## Configuration

`watchdog-config.json` (all keys optional — built-in defaults shown). If the
file is missing, the watchdog falls back to the bundled
`watchdog-config.example.json` with a warning; an explicit `-ConfigPath` that
does not exist is a hard error (exit 2).

### Trigger & loop

| Key | Default | Meaning |
|---|---|---|
| `base_url` | `http://127.0.0.1:8083` | Base URL of the inference server |
| `trigger_mib` | `15360` | Fire when `nvidia-smi` reports ≥ this many MiB used |
| `trigger_cooldown_min` | `90` | Minimum minutes between fires (attempt recorded before firing, so failures still count) |
| `poll_sec` | `60` | Seconds between VRAM polls |
| `harness_path` | `harness.ps1` next to the watchdog | Harness script to launch on fire |
| `state_path` | `watchdog-state.json` next to the watchdog | Cooldown/schedule state file |
| `train_timeout_sec` | `7200` | Default hard timeout for training jobs (overridable per job) |

### Jobs

The watchdog resolves which training job to run via a `jobs` map. Each entry
has `train_script` (required), optional `train_args` (array or whitespace
string) and optional `timeout_sec`:

```json
{
  "jobs": {
    "smoke":    { "train_script": "smoke-train.py", "train_args": "", "timeout_sec": 600 },
    "detector": { "train_script": "detector-train.py", "train_args": "--epochs 12 --batch 128", "timeout_sec": 3600 }
  },
  "default_job": "detector"
}
```

- Resolution order: `-Job` flag → `default_job` → the single entry (if only one job is defined).
- Relative `train_script` paths resolve against the watchdog's folder.
- **Legacy fallback:** with no `jobs` map, top-level `train_script` /
  `train_args` / `train_timeout_sec` are used as a job named `default`.
- `-ListJobs` prints the resolved job table and exits.

### Inference probe

After reload + health-check, the harness proves the server works by POSTing a
small chat completion (`temperature 0`, no streaming) and requiring non-empty
output. A probe failure fails the run.

| Key | Default | Meaning |
|---|---|---|
| `probe_enabled` | `true` | `false` passes `-SkipProbe` to the harness |
| `probe_prompt` | `Reply with the single word: pong` | Prompt for the probe completion |
| `probe_timeout_sec` | `90` | Client timeout for the probe request |
| `probe_max_tokens` | `32` | Max tokens for the probe completion |

### Scheduled training

Independent of VRAM pressure: fires once per day at `HH:mm` local time,
idle-gated, cooldown not applied.

```json
{ "schedule": { "enabled": true, "time": "02:30", "job": "detector" } }
```

The date of the last scheduled run is tracked in `watchdog-state.json`
(`last_scheduled_run`), so it fires at most once per day. An unknown scheduled
job is logged and marked attempted (to avoid daily error spam).

## Watchdog flags

| Flag | Meaning |
|---|---|
| `-ConfigPath <file>` | Use an explicit config (hard error if missing) |
| `-DryRun` | Log the fire plan without launching the harness |
| `-ScanOnce` | One scan pass, no lock, no loop (safe while a watchdog is running) |
| `-SkipIdleGate` | Skip the watchdog's *pre-fire* in-flight check (watchdog-only; never forwarded to the harness) |
| `-Job <name>` | Fire a specific job from the `jobs` map (unknown name → exit 2) |
| `-ListJobs` | Print the resolved job table + schedule, exit 0 |
| `-RunScheduled` | Force the scheduled path once now (requires `schedule.enabled`) |

## Harness flags

| Flag | Default | Meaning |
|---|---|---|
| `-TrainScript <path>` | `''` | Training script to run during the swap (required unless `-SkipTrain`/`-DryRun`) |
| `-TrainArgs` | `@()` | Args for the training script (array or whitespace string; quoted tokens with spaces are preserved) |
| `-TimeoutSec` | `900` | Hard timeout; the job is killed if exceeded |
| `-Job <name>` | `''` | Report label only (the watchdog resolves the actual job) |
| `-BasaltBase <url>` | `http://127.0.0.1:8083` | Inference server base URL |
| `-IdleWaitSec` | `120` | Max seconds to wait for in-flight requests to drain before giving up |
| `-ReportPath <file>` | auto | Report file path (default `reports/harness-report-<ts>.json`) |
| `-SkipTrain` | off | Skip the training step (still unload → reload → health → probe) |
| `-DryRun` | off | Print the 7-step plan and exit 0; changes nothing |
| `-SkipProbe` | off | Skip the post-reload completion probe |
| `-ProbePrompt` | pong prompt | Override the probe prompt |
| `-ProbeTimeoutSec` | `90` | Probe request timeout |
| `-ProbeMaxTokens` | `32` | Probe completion size |
| `-ListJobs` | off | Stub: prints guidance and exits 2 (job listing lives in the watchdog) |

## Safety contract

- **Bounded training.** The job gets a hard timeout and is killed if it runs long.
- **Never a silent "server is back."** After reload, the server must pass
  repeated health checks (`/health` clean for several consecutive polls) *and*
  answer a real completion probe before the harness reports success.
- **Always reports, always honest.** A script-scope error trap catches any
  unexpected failure: the error message is recorded in the report, the trend
  ledger gets the failed run, and the harness exits non-zero. Exit 0 means:
  no errors AND health verified AND probe answered.
- **Preflight before any side effect.** Train-script existence, python
  availability, server reachability and loadability are checked *before* the
  lock is taken and before anything is unloaded — a preflight failure never
  touches the server.
- **Idle gate.** Unload only happens when `/v1/status` reports no in-flight
  requests (`activity.in_flight`). If requests keep arriving, the harness
  aborts safely (model stays loaded) rather than yanking it mid-request.
- **409 "busy" is not failure.** `/unload` returning `{"status":"busy"}` is
  retried until the server goes idle.
- **Client timeout on `/load` is not failure.** Large models take a while to
  load; the harness keeps polling `/health` until the model reports loaded,
  instead of treating a slow client response as an error.
- **Single instance.** `watchdog.lock` holds the live PID; duplicate launches
  exit cleanly. Stale locks (dead PID) are removed automatically.

## Known limitation (Windows)

There is no Windows mechanism to *prevent* the inference server from
auto-reloading its model when a request arrives mid-training. The harness
monitors for this during the training window and records any auto-reload in
the report. (On Linux, `/sleep` exists but is not implemented on Windows —
the harness uses `/unload` + `/load` instead.)

## Global integration from any directory

The watchdog runs independently of where you invoke things. To make the swap
available as a one-liner from any PowerShell session, add this to your
`Microsoft.PowerShell_profile.ps1` (adjust the path to where you cloned):

```powershell
function Invoke-VramSwap {
    $harness = 'C:\tools\vram-swap-harness\harness.ps1'   # <- your clone path
    if (-not (Test-Path $harness)) { Write-Warning "Harness not found: $harness"; return 1 }
    $env:VRAM_SWAP_NO_AUTOARM = '1'
    & $harness @args | Out-Host
    return $LASTEXITCODE
}
```

The watchdog itself is armed at logon by `arm-vram-watchdog.ps1` (via a hidden
VBS wrapper in the Startup folder — no admin rights needed), so the loop is
always running regardless of directory.

## Manual usage

```powershell
# List configured jobs
.\vram-watchdog.ps1 -ListJobs

# Full swap with the smoke job (synthetic, no dataset needed)
.\harness.ps1 -TrainScript .\smoke-train.py -TimeoutSec 600

# Full swap with the example detector job (dataset root comes from the environment)
$env:VRAM_SWAP_DATASET_ROOT = 'C:\path\to\dataset'
.\harness.ps1 -Job detector -TrainScript .\detector-train.py -TrainArgs '--epochs 5' -TimeoutSec 600

# Dry run (print the plan, change nothing)
.\harness.ps1 -TrainScript .\smoke-train.py -DryRun

# One watchdog scan without firing (bypasses the single-instance lock)
.\vram-watchdog.ps1 -ScanOnce -DryRun

# Force the daily scheduled job once, right now
.\vram-watchdog.ps1 -RunScheduled
```

### Environment variables

| Variable | Meaning |
|---|---|
| `VRAM_SWAP_DATASET_ROOT` | Dataset root for training jobs that need one (e.g. `detector-train.py` reads `<root>/manifest.json`). Set it as a *user* environment variable so logon-started processes inherit it. |

Exit codes:

- `harness.ps1` — 0 = success (no errors, health verified, probe answered); non-zero = failure
- `vram-watchdog.ps1` — 0 = normal (loop, skipped scan, `-ListJobs`, successful fire); 2 = config/job error
- `arm-vram-watchdog.ps1` — 0 = armed (already-armed is also 0)

## Reports & trend ledger

Every harness run writes `reports/harness-report-<timestamp>.json` containing
preflight results, VRAM before/after, unload verification, training exit code
and duration, reload timing, health-check rounds, probe result, and any errors.

Each run (including dry runs and failed runs) also appends one JSON line to
`reports/trends.jsonl`: timestamp, job, train skipped/exit/elapsed, total
duration, health/probe status, error, and any training metrics harvested from
the job's report. Useful for `Get-Content trends.jsonl | ConvertFrom-Json |
...` trend analysis. Per-run lines are also appended to `harness-run.log`
(next to the script).

## License

MIT — see [LICENSE](LICENSE).