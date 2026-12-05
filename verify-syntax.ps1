# verify-syntax.ps1 - parse-check the publishable .ps1 files (CI-style, no execution)
$ErrorActionPreference = 'Stop'
$files = @(
    'harness.ps1',
    'vram-watchdog.ps1',
    'arm-vram-watchdog.ps1'
)
$fail = 0
foreach ($f in $files) {
    $p = Join-Path $PSScriptRoot $f
    if (-not (Test-Path $p)) { Write-Output "MISSING  $f"; $fail = 1; continue }
    $errors = $null
    [System.Management.Automation.Language.Parser]::ParseFile($p, [ref]$null, [ref]$errors) | Out-Null
    if ($errors -and $errors.Count -gt 0) {
        Write-Output "SYNTAX ERRORS in ${f}:"
        $errors | ForEach-Object { Write-Output ("  " + $_.ToString()) }
        $fail = 1
    } else {
        Write-Output "OK  $f"
    }
}
# python syntax check
foreach ($py in @('smoke-train.py','detector-train.py')) {
    $p = Join-Path $PSScriptRoot $py
    if (-not (Test-Path $p)) { Write-Output "MISSING  $py"; $fail = 1; continue }
    & python -m py_compile $p 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0) { Write-Output "PY SYNTAX ERROR in $py"; $fail = 1 }
    else { Write-Output "OK  $py" }
}
exit $fail