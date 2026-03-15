from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run scaling benchmarks across multiple axon counts.")
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "outputs" / "scaling_benchmark"),
        help="Output directory for scaling results.",
    )
    parser.add_argument(
        "--axon-counts",
        default="500,1000,2000,4000,8000",
        help="Comma-separated list of axon counts.",
    )
    parser.add_argument("--base-radius-um", default=150.0, type=float)
    parser.add_argument("--base-axons", default=500, type=int)
    parser.add_argument("--p-a", default=0.2, type=float)
    parser.add_argument("--p-c", default=0.8, type=float)
    parser.add_argument("--near-distance-cm", default=0.0, type=float)
    parser.add_argument("--far-distance-cm", default=4.0, type=float)
    parser.add_argument("--repeats", default=5, type=int)
    parser.add_argument("--warmup", default=2, type=int)
    return parser


def scaled_radius(base_radius_um: float, base_axons: int, axons: int) -> float:
    return float(base_radius_um * math.sqrt(axons / base_axons))


def run_process(command: list[str], cwd: Path) -> None:
    subprocess.run(command, cwd=str(cwd), check=True)


def save_runtime_plot(df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))

    for backend, color in [("cpu", "#4c78a8"), ("gpu_cupy", "#f58518")]:
        subset = df[(df["stage"] == "ncvd_inverse_fft") & (df["backend"] == backend) & (df["available"] == True)]
        if subset.empty:
            continue
        ax.plot(subset["axons"], subset["mean_seconds"], marker="o", linewidth=2, label=f"Inverse FFT ({backend})", color=color)

    for backend, color in [("cpu_direct", "#54a24b"), ("cpu_binned", "#e45756"), ("gpu_cupy", "#72b7b2")]:
        cap_subset = df[(df["stage"] == "cap_forward") & (df["backend"] == backend) & (df["available"] == True)]
        if cap_subset.empty:
            continue
        ax.plot(cap_subset["axons"], cap_subset["mean_seconds"], marker="s", linewidth=2, label=f"CAP forward ({backend})", color=color)

    hist_subset = df[(df["stage"] == "bundle_generation") & (df["backend"] == "cpu")]
    if not hist_subset.empty:
        ax.plot(hist_subset["axons"], hist_subset["mean_seconds"], marker="^", linewidth=2, label="Bundle generation (cpu)", color="#e45756")

    ax.set_xlabel("Axon count")
    ax.set_ylabel("Mean runtime (s)")
    ax.set_title("Scaling benchmark across axon counts")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_ncvd_plot(df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(df["axons"], df["hist_peak_velocity_m_s"], marker="o", linewidth=2, label="Histology-derived peak")
    ax.plot(df["axons"], df["est_peak_velocity_m_s"], marker="s", linewidth=2, label="Estimated NCVD peak")
    ax.set_xlabel("Axon count")
    ax.set_ylabel("Peak velocity (m/s)")
    ax.set_title("Peak NCVD comparison across axon counts")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    python_exe = sys.executable
    axon_counts = [int(item.strip()) for item in args.axon_counts.split(",") if item.strip()]

    scaling_rows: list[dict[str, object]] = []
    runtime_rows: list[dict[str, object]] = []

    for axons in axon_counts:
        radius_um = scaled_radius(args.base_radius_um, args.base_axons, axons)
        simulation_dir = output_dir / f"sim_{axons}"
        benchmark_dir = output_dir / f"bench_{axons}"

        run_process(
            [
                python_exe,
                str(ROOT / "scripts" / "run_thesis_simulation.py"),
                "--output-dir",
                str(simulation_dir),
                "--bundle-radius-um",
                str(radius_um),
                "--axons",
                str(axons),
                "--p-a",
                str(args.p_a),
                "--p-c",
                str(args.p_c),
                "--near-distance-cm",
                str(args.near_distance_cm),
                "--far-distance-cm",
                str(args.far_distance_cm),
                "--seed",
                "42",
            ],
            cwd=ROOT,
        )

        run_process(
            [
                python_exe,
                str(ROOT / "scripts" / "run_cpu_gpu_benchmark.py"),
                "--output-dir",
                str(benchmark_dir),
                "--bundle-radius-um",
                str(radius_um),
                "--axons",
                str(axons),
                "--p-a",
                str(args.p_a),
                "--p-c",
                str(args.p_c),
                "--near-distance-cm",
                str(args.near_distance_cm),
                "--far-distance-cm",
                str(args.far_distance_cm),
                "--repeats",
                str(args.repeats),
                "--warmup",
                str(args.warmup),
            ],
            cwd=ROOT,
        )

        hist = pd.read_csv(simulation_dir / "histology_velocity_distribution.csv")
        est = pd.read_csv(simulation_dir / "estimated_ncvd.csv")
        caps = pd.read_csv(simulation_dir / "simulated_caps.csv")

        hist_peak = hist.loc[hist["density"].idxmax()]
        est_peak = est.loc[est["density"].idxmax()]
        cap1_peak = caps.loc[caps["cap1"].idxmax()]
        cap2_peak = caps.loc[caps["cap2"].idxmax()]

        scaling_rows.append(
            {
                "axons": axons,
                "bundle_radius_um": radius_um,
                "hist_peak_velocity_m_s": float(hist_peak["velocity_m_s"]),
                "est_peak_velocity_m_s": float(est_peak["velocity_m_s"]),
                "cap1_peak_time_ms": float(cap1_peak["time"]),
                "cap2_peak_time_ms": float(cap2_peak["time"]),
                "cap2_peak_amp": float(cap2_peak["cap2"]),
            }
        )

        bench_df = pd.read_csv(benchmark_dir / "cpu_gpu_benchmark.csv")
        bench_df.insert(0, "axons", axons)
        bench_df.insert(1, "bundle_radius_um", radius_um)
        runtime_rows.extend(bench_df.to_dict(orient="records"))

    scaling_df = pd.DataFrame(scaling_rows)
    runtime_df = pd.DataFrame(runtime_rows)
    scaling_df.to_csv(output_dir / "scaling_summary.csv", index=False)
    runtime_df.to_csv(output_dir / "scaling_runtime_summary.csv", index=False)

    save_runtime_plot(runtime_df, output_dir / "scaling_runtime_plot.png")
    save_ncvd_plot(scaling_df, output_dir / "scaling_ncvd_plot.png")

    summary = {
        "axon_counts": axon_counts,
        "base_radius_um": args.base_radius_um,
        "base_axons": args.base_axons,
        "radius_scaling_rule": "radius = base_radius * sqrt(axons / base_axons)",
    }
    (output_dir / "scaling_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Scaling benchmark outputs written to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
