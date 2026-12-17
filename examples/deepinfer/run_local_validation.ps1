# One-command Phase 1 local validation runner for Windows PowerShell 5.1
$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$UcmRoot = (Resolve-Path (Join-Path $ScriptDir "..\..")).Path
$DeepRoot = (Resolve-Path (Join-Path $UcmRoot "..\DeepInfer")).Path

$env:PYTHONPATH = "$UcmRoot;$DeepRoot"
$env:DEEPINFER_BATCH_INVARIANT = "1"
$env:DEEPINFER_ENABLE_MTP_VARLEN = "0"

python (Join-Path $ScriptDir "run_local_validation.py") @args
exit $LASTEXITCODE
