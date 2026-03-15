# NCVD Thesis Workspace

This workspace contains the thesis materials and a rebuilt Python implementation for
estimating nerve conduction velocity distribution (NCVD) from two compound action
potential (CAP) recordings.

## Current scope

The rebuilt code currently focuses on the article-critical part of the lost software:

- loading paired CAP recordings,
- preprocessing and alignment,
- non-negative deconvolution,
- latency-to-velocity mapping,
- and NCVD figure generation.

The workspace now also includes a rebuilt thesis-style forward model:

- simulated histological nerve-bundle generation,
- literature-based diameter-to-velocity mapping,
- a single-fiber recording template derived from a Hodgkin-Huxley action potential,
- CAP synthesis at two stimulation distances,
- and comparison between the underlying bundle-derived distribution and the recovered NCVD.

## Project layout

- `src/pnba/`: reusable Python functions
- `scripts/run_ncvd.py`: command-line entry point
- `scripts/run_ncvd_gui.py`: simple desktop GUI for file selection and distance entry
- `scripts/run_thesis_simulation.py`: thesis-style full pipeline
- `scripts/run_cpu_gpu_benchmark.py`: CPU/GPU benchmark entry point
- `literature_forward_model_spec.md`: thesis-compatible literature basis for the forward model
- `NCVD_Çalışmalar/cvds/`: bundled example CAP datasets

## Final result folders

The workspace was cleaned so the main review folders are:

- `outputs/article_package/`: current article DOCX/PDF package
- `outputs/rat_sciatic_reference/`: literature-oriented synthetic reference run
- `outputs/two_cap_distance_review/`: real two-CAP distance-sensitivity review
- `outputs/paper_benchmark/`: CPU/GPU benchmark figures and CSV summaries

## Example

```powershell
python .\scripts\run_ncvd.py `
  --input ".\NCVD_Çalışmalar\cvds\cvd2.csv" `
  --distance-cm 4 `
  --output-dir ".\outputs\cvd2_4cm"
```

This produces:

- a processed CAP figure,
- an NCVD figure,
- an NCVD CSV,
- a kernel CSV,
- and a small JSON summary.

## Desktop GUI

If you want to pick the file and enter the distance manually, run:

```powershell
python .\scripts\run_ncvd_gui.py
```

The GUI supports:

- direct `time/cap1/cap2` input files,
- A/B continuous-trace extraction mode,
- manual distance entry in cm,
- and saving the NCVD outputs to a chosen folder.

Each run creates a timestamped subfolder such as `NCVD_Results_YYYYMMDD_HHMMSS`
inside the selected output folder.

The GUI writes the main user-facing files as:

- `cap1_cap2_graph.png`
- `ncvd_graph.png`
- `ncvd_result.csv`

## Build EXE

To build a standalone Windows executable for the GUI:

```powershell
.\scripts\build_ncvd_exe.ps1
```

This creates:

- `dist\NCVD_Tool.exe`
- `dist\README.md`

## Thesis-style simulation example

```powershell
python .\scripts\run_thesis_simulation.py `
  --output-dir ".\outputs\thesis_demo" `
  --bundle-radius-um 150 `
  --axons 500 `
  --p-a 0.2 `
  --p-c 0.8 `
  --near-distance-cm 0 `
  --far-distance-cm 4 `
  --seed 42
```

This produces:

- a simulated histological cross-section,
- a single-fiber template figure derived from a membrane action potential,
- the fiber table as CSV,
- a fiber-type summary CSV,
- a simulated CAP pair,
- an estimated NCVD curve,
- and an overlay between the histology-derived velocity distribution and the recovered NCVD.

## Rat sciatic literature reference run

For a larger literature-oriented mixed-bundle reference run, use:

```powershell
python .\scripts\run_thesis_simulation.py `
  --output-dir ".\outputs\rat_sciatic_reference" `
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
```

This run is intended as a literature-informed rat sciatic reference rather than a
claim of one-to-one anatomical reconstruction of the full nerve.

## CPU/GPU benchmark example

```powershell
python .\scripts\run_cpu_gpu_benchmark.py `
  --output-dir ".\outputs\cpu_gpu_benchmark" `
  --axons 500 `
  --repeats 5
```

This produces:

- a CSV summary of stage timings,
- a benchmark JSON summary,
- and a benchmark bar figure.

Notes:

- histology generation and the current CAP forward model run on CPU,
- the FFT/deconvolution stage can optionally use CuPy on GPU if it is installed,
- if CuPy is not installed, the benchmark still runs and reports GPU as unavailable.

## Current thesis-style defaults

The default thesis demo now runs with:

- the `rat_sciatic_literature` histology profile,
- the `thesis_bap` single-fiber recording template derived from a Hodgkin-Huxley waveform,
- the `cpu_direct` CAP forward backend,
- `CAP1` at `0 cm` and `CAP2` at `4 cm`,
- and synthetic-data inverse recovery with preprocessing/alignment disabled by default.

That default configuration was chosen because alignment can remove the physically
meaningful propagation delay when both CAP signals come from the same synthetic bundle.

Alternative CAP forward backends:

- `cpu_direct`: per-fiber reference implementation
- `cpu_binned`: delay-histogram + template-convolution implementation
- `gpu_cupy`: GPU version of the binned forward model when CuPy is available
