$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$python = "python"

& $python "$projectRoot\scripts\run_cpu_gpu_benchmark.py"

Write-Host ""
Write-Host "CPU/GPU benchmark completed."
Write-Host "Outputs:"
Write-Host "  $projectRoot\outputs\cpu_gpu_benchmark"
