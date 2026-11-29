$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$python = "python"

& $python "$projectRoot\scripts\run_thesis_simulation.py" `
  --output-dir "$projectRoot\outputs\rat_sciatic_reference" `
  --bundle-radius-um 650 `
  --axons 8000 `
  --p-a 0.29 `
  --p-c 0.71 `
  --near-distance-cm 0 `
  --far-distance-cm 4 `
  --seed 42 `
  --method fft `
  --forward-backend cpu_binned `
  --template-mode thesis_bap `
  --recording-sigma-ms 0.08 `
  --sigma-bins 3.0

Write-Host ""
Write-Host "Rat sciatic reference run completed."
Write-Host "Outputs:"
Write-Host "  $projectRoot\outputs\rat_sciatic_reference"
