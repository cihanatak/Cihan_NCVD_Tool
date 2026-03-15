from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pnba import compute_ncvd_from_two_caps, generate_bundle_model, simulate_cap_pair
from pnba.accelerators import available_backends, estimate_latency_kernel_fft_backend, synchronize_backend
from pnba.ncvd import latency_to_velocity_distribution


@dataclass
class StageBenchmark:
    stage: str
    backend: str
    available: bool
    repeats: int
    mean_seconds: float | None
    min_seconds: float | None
    max_seconds: float | None
    notes: str


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark CPU/GPU stages for the thesis pipeline.")
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "outputs" / "cpu_gpu_benchmark"),
        help="Output directory for benchmark artifacts.",
    )
    parser.add_argument("--bundle-radius-um", default=150.0, type=float)
    parser.add_argument("--axons", default=500, type=int)
    parser.add_argument("--p-a", default=0.2, type=float)
    parser.add_argument("--p-c", default=0.8, type=float)
    parser.add_argument("--near-distance-cm", default=0.0, type=float)
    parser.add_argument("--far-distance-cm", default=4.0, type=float)
    parser.add_argument("--fs-hz", default=50000.0, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--repeats", default=5, type=int)
    parser.add_argument("--warmup", default=1, type=int)
    parser.add_argument("--k-len-ms", default=8.0, type=float)
    parser.add_argument("--l2", default=1e-3, type=float)
    parser.add_argument("--v-min", default=0.5, type=float)
    parser.add_argument("--v-max", default=120.0, type=float)
    parser.add_argument("--bins", default=100, type=int)
    parser.add_argument("--sigma-bins", default=3.0, type=float)
    return parser


def benchmark_call(fn, repeats: int, warmup: int, sync_backend: str | None = None) -> tuple[list[float], object]:
    last_result = None
    for _ in range(max(0, warmup)):
        last_result = fn()
        if sync_backend:
            synchronize_backend(sync_backend)

    durations: list[float] = []
    for _ in range(max(1, repeats)):
        start = time.perf_counter()
        last_result = fn()
        if sync_backend:
            synchronize_backend(sync_backend)
        durations.append(time.perf_counter() - start)
    return durations, last_result


def summarize(stage: str, backend: str, available: bool, repeats: int, durations: list[float] | None, notes: str) -> StageBenchmark:
    if not available or not durations:
        return StageBenchmark(
            stage=stage,
            backend=backend,
            available=available,
            repeats=repeats,
            mean_seconds=None,
            min_seconds=None,
            max_seconds=None,
            notes=notes,
        )
    return StageBenchmark(
        stage=stage,
        backend=backend,
        available=available,
        repeats=repeats,
        mean_seconds=float(statistics.mean(durations)),
        min_seconds=float(min(durations)),
        max_seconds=float(max(durations)),
        notes=notes,
    )


def save_plot(results: list[StageBenchmark], output_path: Path) -> None:
    plot_rows = [row for row in results if row.available and row.mean_seconds is not None]
    if not plot_rows:
        return

    labels = [f"{row.stage}\n{row.backend}" for row in plot_rows]
    values = [row.mean_seconds for row in plot_rows]
    palette = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2", "#ff9da6"]
    colors = [palette[i % len(palette)] for i in range(len(values))]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(labels, values, color=colors)
    ax.set_ylabel("Mean runtime (s)")
    ax.set_title("CPU/GPU benchmark for the thesis pipeline")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    backend_info = available_backends()
    results: list[StageBenchmark] = []

    bundle_durations, bundle = benchmark_call(
        lambda: generate_bundle_model(
            bundle_radius_um=args.bundle_radius_um,
            number_of_axons=args.axons,
            p_A=args.p_a,
            p_C=args.p_c,
            seed=args.seed,
            profile_name="rat_sciatic_literature",
        ),
        repeats=args.repeats,
        warmup=args.warmup,
    )
    results.append(
        summarize(
            stage="bundle_generation",
            backend="cpu",
            available=True,
            repeats=args.repeats,
            durations=bundle_durations,
            notes="Histology placement currently uses CPU-only rejection sampling.",
        )
    )

    cap_durations, cap_pair = benchmark_call(
        lambda: simulate_cap_pair(
            bundle,
            near_distance_cm=args.near_distance_cm,
            far_distance_cm=args.far_distance_cm,
            fs_hz=args.fs_hz,
            template_mode="thesis_bap",
            recording_sigma_ms=0.08,
            backend="cpu_direct",
        ),
        repeats=args.repeats,
        warmup=args.warmup,
    )
    results.append(
        summarize(
            stage="cap_forward",
            backend="cpu_direct",
            available=True,
            repeats=args.repeats,
            durations=cap_durations,
            notes="Reference direct CPU forward synthesis using per-fiber superposition.",
        )
    )

    cap_binned_durations, _ = benchmark_call(
        lambda: simulate_cap_pair(
            bundle,
            near_distance_cm=args.near_distance_cm,
            far_distance_cm=args.far_distance_cm,
            fs_hz=args.fs_hz,
            template_mode="thesis_bap",
            recording_sigma_ms=0.08,
            backend="cpu_binned",
        ),
        repeats=args.repeats,
        warmup=args.warmup,
    )
    results.append(
        summarize(
            stage="cap_forward",
            backend="cpu_binned",
            available=True,
            repeats=args.repeats,
            durations=cap_binned_durations,
            notes="CPU forward synthesis using delay histogram + template convolution.",
        )
    )

    if backend_info["gpu_cupy"]:
        cap_gpu_durations, _ = benchmark_call(
            lambda: simulate_cap_pair(
                bundle,
                near_distance_cm=args.near_distance_cm,
                far_distance_cm=args.far_distance_cm,
                fs_hz=args.fs_hz,
                template_mode="thesis_bap",
                recording_sigma_ms=0.08,
                backend="gpu_cupy",
            ),
            repeats=args.repeats,
            warmup=args.warmup,
            sync_backend="gpu_cupy",
        )
        results.append(
            summarize(
                stage="cap_forward",
                backend="gpu_cupy",
                available=True,
                repeats=args.repeats,
                durations=cap_gpu_durations,
                notes="GPU forward synthesis using delay histogram + template convolution.",
            )
        )
    else:
        results.append(
            summarize(
                stage="cap_forward",
                backend="gpu_cupy",
                available=False,
                repeats=args.repeats,
                durations=None,
                notes="CuPy is not installed in the active Python environment.",
            )
        )

    cpu_inverse_durations, cpu_result = benchmark_call(
        lambda: compute_ncvd_from_two_caps(
            cap_pair.cap_near,
            cap_pair.cap_far,
            fs_hz=args.fs_hz,
            distance_m=(args.far_distance_cm - args.near_distance_cm) / 100.0,
            preprocess=False,
            align=False,
            k_len_ms=args.k_len_ms,
            l2=args.l2,
            method="fft",
            v_min=args.v_min,
            v_max=args.v_max,
            n_bins=args.bins,
            sigma_bins=args.sigma_bins,
        ),
        repeats=args.repeats,
        warmup=args.warmup,
    )
    results.append(
        summarize(
            stage="ncvd_inverse_fft",
            backend="cpu",
            available=True,
            repeats=args.repeats,
            durations=cpu_inverse_durations,
            notes="Reference CPU inverse timing using FFT-based deconvolution.",
        )
    )

    gpu_result_payload: dict[str, float | str] = {"status": "unavailable"}
    if backend_info["gpu_cupy"]:
        gpu_inverse_durations, gpu_kernel = benchmark_call(
            lambda: estimate_latency_kernel_fft_backend(
                cap_pair.cap_near,
                cap_pair.cap_far,
                fs_hz=args.fs_hz,
                k_len_ms=args.k_len_ms,
                reg=args.l2,
                backend="gpu_cupy",
            ),
            repeats=args.repeats,
            warmup=args.warmup,
            sync_backend="gpu_cupy",
        )
        gpu_velocity, gpu_density = latency_to_velocity_distribution(
            gpu_kernel,
            fs_hz=args.fs_hz,
            distance_m=(args.far_distance_cm - args.near_distance_cm) / 100.0,
            v_min=args.v_min,
            v_max=args.v_max,
            n_bins=args.bins,
            sigma_bins=args.sigma_bins,
        )
        gpu_result_payload = {
            "status": "available",
            "peak_velocity_m_s": float(gpu_velocity[int(gpu_density.argmax())]),
        }
        results.append(
            summarize(
                stage="ncvd_inverse_fft",
                backend="gpu_cupy",
                available=True,
                repeats=args.repeats,
                durations=gpu_inverse_durations,
                notes="Optional CuPy GPU benchmark for the FFT/deconvolution stage.",
            )
        )
    else:
        results.append(
            summarize(
                stage="ncvd_inverse_fft",
                backend="gpu_cupy",
                available=False,
                repeats=args.repeats,
                durations=None,
                notes="CuPy is not installed in the active Python environment.",
            )
        )

    df = pd.DataFrame([asdict(row) for row in results])
    df.to_csv(output_dir / "cpu_gpu_benchmark.csv", index=False)
    save_plot(results, output_dir / "cpu_gpu_benchmark.png")

    cpu_peak_idx = int(cpu_result.density.argmax())
    summary = {
        "bundle_radius_um": args.bundle_radius_um,
        "axons": args.axons,
        "p_A": args.p_a,
        "p_C": args.p_c,
        "near_distance_cm": args.near_distance_cm,
        "far_distance_cm": args.far_distance_cm,
        "repeats": args.repeats,
        "warmup": args.warmup,
        "available_backends": backend_info,
        "cpu_reference_peak_velocity_m_s": float(cpu_result.velocity_m_s[cpu_peak_idx]),
        "gpu_result": gpu_result_payload,
    }
    (output_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Benchmark outputs written to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
