$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$python = "python"

& $python "$projectRoot\scripts\run_thesis_simulation.py"

Write-Host ""
Write-Host "Thesis demo completed."
Write-Host "Outputs:"
Write-Host "  $projectRoot\outputs\pycharm_thesis_demo"
