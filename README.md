# NCVD Tool

Python code that estimates the **nerve conduction velocity distribution (NCVD)** of a peripheral nerve from two
compound action potentials (CAPs) recorded at two conduction distances, together with a small forward model that
simulates such a pair of CAPs from a synthetic nerve bundle.

This is research code. It is not a medical device and must not be used for diagnosis or treatment.

## Background

A CAP is the sum of the action potentials of the fibres of a nerve. Fast fibres arrive early and slow fibres late, so
the CAP spreads out as the conduction distance grows. The NCVD is the share of the fibres (weighted by their
contribution to the CAP) at each conduction velocity.

The approach follows the author's MSc thesis (see [How to cite](#how-to-cite)), which built a synthetic cross-section
of a nerve bundle, formed two CAPs at two distances and recovered the distribution from the two signals. The original
thesis code was lost; this repository is a re-implementation of that workflow. Where the thesis does not give an
equation, the choice made here is written down in `literature_forward_model_spec.md`.

## Method

**Estimate (`src/pnba/ncvd.py`).** The far CAP is modelled as the near CAP convolved with a non-negative kernel of
delays. The kernel is estimated in one of two ways:

- `fft`: regularised division in the frequency domain, with negative values of the kernel set to zero;
- `nnls`: non-negative least squares on the convolution matrix with a Tikhonov (L2) penalty.

Each delay τ of the kernel stands for the velocity v = Δd / τ, where Δd is the difference between the two conduction
distances. The kernel is binned over velocity, optionally smoothed, and normalised to a sum of one. The result holds
both the smoothed and the unsmoothed distribution. Baseline detrending and onset alignment of the two CAPs are
optional.

**Forward model.**

- `src/pnba/bundle.py`: a synthetic nerve bundle. Fibre diameters are drawn from truncated normal distributions for
  small, medium and large myelinated fibres and for unmyelinated fibres (a rat sciatic profile with values taken from
  the literature; see the code comments and `literature_basis_histology.md`). Conduction velocity is proportional to
  diameter for myelinated fibres and linear in diameter for unmyelinated fibres.
- `src/pnba/hh.py`: a Hodgkin–Huxley membrane action potential (Hodgkin & Huxley, 1952), from which the single-fibre
  template is derived.
- `src/pnba/forward.py`: the CAP at a given distance as the sum of delayed single-fibre templates, weighted by the
  square of the fibre diameter (with a much smaller factor for unmyelinated fibres), for a near and a far distance.
- `src/pnba/accelerators.py`: an optional GPU backend (CuPy) for the forward model and for the FFT estimate.

Because the simulated pair comes from a known bundle, the estimate can be compared with the distribution that
produced the signals.

## Repository layout

| Path | Content |
|---|---|
| `src/pnba/` | the library: estimate, forward model, file input |
| `scripts/run_ncvd.py` | estimate the NCVD of a CAP pair from the command line |
| `scripts/run_thesis_simulation.py` | bundle → CAP pair → estimate, with figures and tables |
| `scripts/run_ncvd_gui.py` | desktop GUI (Tkinter) for choosing a file and a distance |
| `scripts/run_two_cap_distance_sweep.py` | the estimate for several assumed distances, from one continuous trace |
| `scripts/run_cpu_gpu_benchmark.py`, `scripts/run_scaling_benchmark.py` | timing of the CPU and GPU backends |
| `scripts/make_literature_comparison_figure.py` | a schematic figure beside an estimated NCVD |
| `scripts/*.ps1` | PowerShell shortcuts for the scripts above; `build_ncvd_exe.ps1` packages the GUI with PyInstaller |
| `examples/` | one simulated CAP pair |
| `literature_forward_model_spec.md`, `literature_basis_histology.md` | the modelling choices and their sources |

## Installation

Python 3.11 was used. From the repository root:

```bash
python -m venv .venv
```

```bash
.venv\Scripts\activate
```

```bash
python -m pip install -r requirements.txt
```

On Linux or macOS the second command is `source .venv/bin/activate`. The scripts add `src/` to the import path
themselves; nothing has to be installed as a package.

## Usage

Estimate the NCVD of the simulated example (the default input), with the two CAPs 4 cm apart:

```bash
python scripts/run_ncvd.py --input examples/synthetic_two_cap_example_4cm.csv --distance-cm 4 --output-dir outputs/example
```

This writes `caps_processed.png`, `ncvd_curve.png`, `ncvd_result.csv` (velocity, density), `latency_kernel.csv` and
`summary.json`. `--method nnls` selects the other estimator; `python scripts/run_ncvd.py --help` lists every option.

The input is a CSV or XLSX file with the columns `time`, `cap1` (near) and `cap2` (far); `--time-unit` is `ms` or `s`.
A single continuous trace that holds both CAPs can be read with `--input-format ab_windows` and the window options.

Simulate a nerve bundle and a CAP pair, then estimate the NCVD and compare it with the distribution of the bundle:

```bash
python scripts/run_thesis_simulation.py --output-dir outputs/thesis_demo --bundle-radius-um 150 --axons 500 --p-a 0.2 --p-c 0.8 --near-distance-cm 0 --far-distance-cm 4 --seed 42
```

This writes the simulated cross-section, the fibre table, the single-fibre template, the simulated CAPs, the
estimated NCVD and an overlay of the estimate on the velocity distribution of the bundle.

The desktop GUI starts with `python scripts/run_ncvd_gui.py`.

## Example data

`examples/synthetic_two_cap_example_4cm.csv` (and the same data as `.xlsx`) is a noise-free simulated CAP pair from
the forward model; `examples/README.txt` says how it was made. This repository contains **no laboratory recordings**.

## Status and limitations

- There is no automated test suite. The three commands above (`run_ncvd.py` with both estimators and
  `run_thesis_simulation.py`) and `make_literature_comparison_figure.py` were run with Python 3.11.9 and the versions
  in `requirements.txt` on Windows 11 before this release. The GUI, the benchmark scripts and the PowerShell
  shortcuts were not run for it.
- No claim is made here about the accuracy of the estimate. The estimate rests on the assumption that the far CAP is
  the near CAP convolved with a kernel of delays, and it depends on the regularisation, on the kernel length and on
  the smoothing.
- The forward model is a reduced one: every fibre contributes the same template shape, scaled and delayed. The
  parameter values of the rat sciatic profile come from the literature, not from measurements made for this code.
  The two literature notes were written during development; their citations were not re-checked for this release.
- The schematic curves of `make_literature_comparison_figure.py` are drawn for orientation; they are not digitised
  from published figures.
- Parts of the development version are not included: the import of raw laboratory recordings, the preparation of
  recordings before the estimate, and the analysis of histology images. They depend on laboratory data and are
  planned to be released together with the associated publication.

## How to cite

If you use this code, please cite the thesis the approach comes from:

> Atak, C. (2021). *Periferik sinir iletim hız dağılımının modern programlama dilleri ve veri analiz yöntemleri
> kullanılarak modellenmesi* [Modelling of the peripheral nerve conduction velocity distribution using modern
> programming languages and data analysis methods; title translated here]. Master's thesis, Necmettin Erbakan
> University, Institute of Health Sciences, Department of Biophysics, Konya.
> https://hdl.handle.net/20.500.12452/7910

Reference for the action potential model:

> Hodgkin, A. L., & Huxley, A. F. (1952). A quantitative description of membrane current and its application to
> conduction and excitation in nerve. *The Journal of Physiology*, 117(4), 500–544.
> https://doi.org/10.1113/jphysiol.1952.sp004764

## Licence

The source code and the simulated example in this repository are released under the MIT licence (see `LICENSE`).
