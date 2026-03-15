$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$python = "python"

& $python -m pip install -r "$projectRoot\requirements.txt"

Write-Host ""
Write-Host "Dependencies installed from:"
Write-Host "  $projectRoot\requirements.txt"
