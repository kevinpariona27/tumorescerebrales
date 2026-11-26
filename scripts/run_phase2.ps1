# Phase 2 launcher: LR tuning (once) -> T2/T3 CNN grid -> T1 linear probe
# -> hybrid baseline -> aggregation.
# Every step resumes: rerunning skips finished trials and runs.
#
#   .\scripts\run_phase2.ps1 -Seeds 42
#   .\scripts\run_phase2.ps1 -Seeds 1337,2024
param(
    # Comma-separated so it also works with "powershell -File ... -Seeds 1337,2024".
    [string]$Seeds = "42,1337,2024",
    [string]$FeatureCache = "notebooks/results/ct_features_cache.npz"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$python = Join-Path $root ".venv\Scripts\python.exe"
$logDir = Join-Path $root "results\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$seedList = @($Seeds -split "," | ForEach-Object { [int]$_.Trim() })
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$seedText = ($seedList -join "-")
$log = Join-Path $logDir "phase2-seeds$seedText-$stamp.log"
$env:PYTHONUNBUFFERED = "1"

function Invoke-Step([string]$name, [string[]]$arguments) {
    $start = Get-Date
    Write-Host "`n=== $name ($(Get-Date -Format 'HH:mm:ss')) ===" -ForegroundColor Cyan
    "=== $name ($start) ===" | Out-File -Append -Encoding utf8 $log
    # Windows PowerShell 5.1 turns native stderr lines (e.g. library warnings)
    # into terminating errors under "Stop"; only the exit code decides failure.
    $ErrorActionPreference = "Continue"
    & $python @arguments 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
    $code = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    if ($code -ne 0) {
        throw "$name failed with exit code $code (log: $log)"
    }
    $minutes = [math]::Round(((Get-Date) - $start).TotalMinutes, 1)
    Write-Host "=== $name done in $minutes min ===" -ForegroundColor Green
}

$seedArgs = @($seedList | ForEach-Object { "$_" })
Write-Host "Log: $log"
# Prevent idle sleep for as long as this launcher runs (no power settings changed).
Start-Process -WindowStyle Hidden -FilePath $python -ArgumentList @("scripts\keep_awake.py", "--pid", "$PID") | Out-Null
Invoke-Step "LR tuning" @("-m", "src.tune_lr")
Invoke-Step "CNN grid seeds $seedText" (@("-m", "src.run_grid", "--seeds") + $seedArgs)
Invoke-Step "T1 linear probe seeds $seedText" (@("-m", "src.linear_probe", "--seeds") + $seedArgs)
Invoke-Step "Hybrid baseline seeds $seedText" (@("src/train_hybrid.py", "--splits_seed") + $seedArgs + @("--cache_file", $FeatureCache))
Invoke-Step "Aggregate" @("-m", "src.aggregate")
Write-Host "`nPhase 2 finished for seeds $seedText. Tables: results/group_cv/summary.csv" -ForegroundColor Green
