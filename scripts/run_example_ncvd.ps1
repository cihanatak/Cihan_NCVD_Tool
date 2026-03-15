$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$python = "python"

& $python "$projectRoot\scripts\run_ncvd.py"

Write-Host ""
Write-Host "NCVD example completed."
Write-Host "Outputs:"
Write-Host "  $projectRoot\outputs\pycharm_ncvd_demo"
