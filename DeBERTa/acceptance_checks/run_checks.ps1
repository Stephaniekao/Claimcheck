param(
    [string]$Python = "python",
    [string]$Checkpoint = $env:CLAIMCHECK_DEBERTA_CHECKPOINT
)
$ErrorActionPreference = 'Continue'
$PSNativeCommandUseErrorActionPreference = $false
$taskRoot = $PSScriptRoot
$projectRoot = Split-Path (Split-Path $taskRoot -Parent) -Parent
if ([string]::IsNullOrWhiteSpace($Checkpoint)) {
    $Checkpoint = Join-Path $projectRoot 'DeBERTa/checkpoints/lr1e-05_ep2_seed1'
}
$taskOutput = Join-Path $taskRoot 'results'
New-Item -ItemType Directory -Path (Join-Path $taskOutput 'tmp') -Force | Out-Null
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:TEMP = Join-Path $taskOutput 'tmp'
$env:TMP = $env:TEMP
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'
Set-Location -LiteralPath $projectRoot
Write-Host 'Synthetic checks with real seed1. No training or official datasets.' -ForegroundColor Cyan
& $Python -B -u (Join-Path $taskRoot 'run_model_checks.py') --checkpoint $Checkpoint 2>&1 | Tee-Object -FilePath (Join-Path $taskOutput 'workflow.log')
$taskCode = $LASTEXITCODE
Set-Content -LiteralPath (Join-Path $taskOutput 'process_exit_code.txt') -Value $taskCode
Write-Host "Acceptance rehearsal finished: $taskCode"
