# Run In PyCharm

## Open the project

Open this folder in PyCharm:

- `G:\NCVD_Tez`

## Ready-to-run entries

If PyCharm detects shared run configurations, you should see:

- `Thesis Simulation Demo`
- `NCVD Example`

These are stored in:

- `G:\NCVD_Tez\.run`

## If the shared configs do not appear

You can still run the scripts directly without entering arguments:

- `G:\NCVD_Tez\scripts\run_thesis_simulation.py`
- `G:\NCVD_Tez\scripts\run_ncvd.py`
- `G:\NCVD_Tez\scripts\run_cpu_gpu_benchmark.py`

Both now include built-in defaults for a demo run.

For the thesis pipeline, the built-in demo defaults are:

- `rat_sciatic_literature` histology
- `thesis_bap` single-fiber recording template derived from a Hodgkin-Huxley waveform
- `cpu_direct` CAP forward backend
- `CAP1 = 0 cm`, `CAP2 = 4 cm`
- inverse recovery with preprocessing/alignment off

The literature basis and thesis-compatibility notes are documented in:

- `G:\NCVD_Tez\literature_forward_model_spec.md`

## PowerShell shortcuts

You can also run:

- `G:\NCVD_Tez\scripts\setup_requirements.ps1`
- `G:\NCVD_Tez\scripts\run_thesis_demo.ps1`
- `G:\NCVD_Tez\scripts\run_example_ncvd.ps1`
- `G:\NCVD_Tez\scripts\run_cpu_gpu_benchmark.ps1`

## Demo output folders

- `G:\NCVD_Tez\outputs\pycharm_thesis_demo`
- `G:\NCVD_Tez\outputs\pycharm_ncvd_demo`
- `G:\NCVD_Tez\outputs\cpu_gpu_benchmark`

After running the thesis demo, the main files to inspect are:

- `G:\NCVD_Tez\outputs\pycharm_thesis_demo\bundle_histology.png`
- `G:\NCVD_Tez\outputs\pycharm_thesis_demo\fiber_type_summary.csv`
- `G:\NCVD_Tez\outputs\pycharm_thesis_demo\single_fiber_template_basis.png`
- `G:\NCVD_Tez\outputs\pycharm_thesis_demo\simulated_caps.png`
- `G:\NCVD_Tez\outputs\pycharm_thesis_demo\ncvd_overlay.png`

For the CPU/GPU benchmark, inspect:

- `G:\NCVD_Tez\outputs\cpu_gpu_benchmark\cpu_gpu_benchmark.csv`
- `G:\NCVD_Tez\outputs\cpu_gpu_benchmark\cpu_gpu_benchmark.png`
- `G:\NCVD_Tez\outputs\cpu_gpu_benchmark\benchmark_summary.json`
