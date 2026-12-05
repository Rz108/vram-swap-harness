# VRAM Swap Harness

A VRAM-aware swap harness for Windows. It watches your local inference server's
GPU memory; when a model fills VRAM to its limit, it:

1. **Detects** the limit (VRAM used ≥ threshold, via `nvidia-smi`)
2. **Waits for idle** (no in-flight inference requests)
3. **Unloads** the inference model (`POST /unload`) and verifies VRAM was freed
4. **Runs a bounded training job** (hard timeout — the job is killed if it exceeds it)
5. **Reloads** the inference model (`POST /load`)
6. **Health-checks** the reloaded server (never reports "back" without proof)
7. **Writes a JSON report** of every step, then exits 0 only if everything succeeded

The whole cycle is driven by a background watchdog with a single-instance lock,
cooldown between fires, and a global arm script so it survives reboots.

Built and verified against [Basalt](https://github.com/lora-network/basalt)-style
local inference servers on Windows (PowerShell 5.1, NVIDIA GPUs, CUDA training).

## Components

| File | Role |
|---|---|
| `harness.ps1` | The swap itself: idle-gate → unload → verify → train → reload → health-check → report |
| `vram-watchdog.ps1` | Background loop: polls VRAM, applies cooldown, fires the harness |
| `arm-vram-watchdog.ps1` | Idempotent entry point: registers logon autostart + starts the watchdog |
| `watchdog-config.example.json` | Config template (copy to `watchdog-config.json`) |
| `detector-train.py` | Example production training job (image-classification CNN, PyTorch) |
| `smoke-train.py` | Argument-less synthetic smoke-training job (default for quick tests) |
| `probe-basalt.ps1` | Server probe: status, VRAM, endpoints |
| `probe-status.ps1` | Probes `/v1/status` and `/api/monitor` |
| `probe-unload-load.ps1` | Probes unload/load behavior while the server is up |
| `test-watchdog-fire.ps1` | Fire-path verification (dry-run, safe to run anytime) |

## Quick start

Requirements: Windows PowerShell 5.1+ (no PowerShell 7 needed), an NVIDIA GPU
with `nvidia-smi` on PATH, a Basalt-style inference server exposing
`/health`, `/v1/status`, `/unload`, `/load`, and (for real training jobs)
Python with PyTorch.

```powershell
# 1. Clone anywhere, then create your config from the template
Copy-Item watchdog-config.example.json watchdog-config.json
notepad watchdog-config.json   # set trigger_mib, basalt_base, train_script, ...

# 2. Arm it (registers logon autostart, starts the watchdog loop)
.\arm-vram-watchdog.ps1

# 3. Verify
Get-Content watchdog.log -Tail 20
Get-Content watchdog-state.json
```

To stop: kill the watchdog process (PID is in `watchdog.lock`), then remove the
Startup-folder entry `%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\arm-vram-watchdog.vbs`.

## Configuration

`watchdog-config.json` (all keys optional — built-in defaults shown):

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `true` | Set `false` to keep the loop idle |
| `trigger_mib` | `14400` | Fire when `nvidia-smi` reports ≥ this many MiB used |
| `poll_sec` | `60` | Seconds between VRAM polls |
| `cooldown_min` | `10` | Minimum minutes between fires |
| `idle_wait_sec` | `120` | Max seconds to wait for in-flight requests to drain |
| `basalt_base` | `http://127.0.0.1:8083` | Base URL of the inference server |
| `train_script` | `smoke-train.py` (harness default) | Training job to run during the swap; relative paths resolve against the harness folder |
| `train_args` | `""` | Whitespace-split args passed to the training script |
| `timeout_sec` | `1800` | Hard timeout for the training job; it is killed if exceeded |
| `harness_passthrough` | `""` | Extra args appended to every harness invocation |

## Safety contract

- **Bounded training.** The job gets a hard timeout and is killed if it runs long.
- **Never a silent "server is back."** After reload, the server must pass
  repeated health checks (`/health` clean for several consecutive polls) before
  the harness reports success.
- **`finally`-block always reports.** Every run writes a JSON report; the harness
  exits non-zero on any error. Exit 0 means: no errors AND health verified.
- **Idle gate.** Unload only happens when `/v1/status` reports no in-flight
  requests. If requests keep arriving, the harness aborts safely (model stays
  loaded) rather than yanking it mid-request.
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
# Full swap with the smoke job (synthetic, no dataset needed)
.\harness.ps1

# Full swap with the example detector job
$env:VRAM_SWAP_DATASET_ROOT = 'C:\path\to\dataset'
.\harness.ps1 -TrainScript detector-train.py -TrainArgs @('report.json','--epochs','5') -TimeoutSec 600

# Dry run (validate everything, change nothing)
.\harness.ps1 -DryRun

# One watchdog scan without firing (exit 0 = below trigger / busy, 1 = fired, 2 = config error)
.\vram-watchdog.ps1 -ScanOnce
```

Exit codes:

- `harness.ps1` — 0 = success (no errors, health verified); non-zero = failure
- `vram-watchdog.ps1 -ScanOnce` — 0 = skipped (below trigger or busy), 1 = fired, 2 = config error
- `arm-vram-watchdog.ps1` — 0 = armed (already-armed is also 0)

## Reports

Every harness run writes `reports/harness-report-<timestamp>.json` containing
VRAM before/after, unload verification, training exit code and duration, reload
timing, health-check rounds, and any errors. Runs are appended to
`reports/harness-run.log`.

## License

MIT — see [LICENSE](LICENSE).
