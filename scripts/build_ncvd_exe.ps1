param(
    [string]$Name = "NCVD_Tool"
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$entry = Join-Path $root "scripts\run_ncvd_gui.py"
$distDir = Join-Path $root "dist"
$buildRoot = Join-Path $root "build\pyinstaller"

New-Item -ItemType Directory -Force -Path $distDir | Out-Null
New-Item -ItemType Directory -Force -Path $buildRoot | Out-Null

python -m PyInstaller `
  --noconfirm `
  --clean `
  --onefile `
  --windowed `
  --name $Name `
  --distpath $distDir `
  --workpath $buildRoot `
  --specpath $buildRoot `
  --paths (Join-Path $root "src") `
  --hidden-import openpyxl `
  --hidden-import tkinter `
  --hidden-import tkinterdnd2 `
  --collect-submodules pnba `
  --collect-data matplotlib `
  --collect-all tkinterdnd2 `
  --exclude-module torch `
  --exclude-module torchvision `
  --exclude-module torchaudio `
  --exclude-module tensorflow `
  --exclude-module transformers `
  --exclude-module sklearn `
  --exclude-module librosa `
  --exclude-module soundfile `
  --exclude-module numba `
  --exclude-module llvmlite `
  --exclude-module cupy `
  --exclude-module cupyx `
  --exclude-module huggingface_hub `
  --exclude-module IPython `
  --exclude-module pytest `
  $entry

Copy-Item -Path (Join-Path $root "README.md") -Destination (Join-Path $distDir "README.md") -Force
(Join-Path $distDir "QUICK_START.txt") | ForEach-Object {
@"
NCVD Tool Quick Start

1. Open NCVD_Tool.exe
2. Select your input file
3. Enter the distance in cm
4. Click Run NCVD

Main output files:
- cap1_cap2_graph.png
- ncvd_graph.png
- ncvd_result.csv

The program creates a new NCVD_Results_YYYYMMDD_HHMMSS folder inside the selected output folder.
"@ | Set-Content -Path $_ -Encoding UTF8
}

Write-Output "EXE: $(Join-Path $distDir ($Name + '.exe'))"
