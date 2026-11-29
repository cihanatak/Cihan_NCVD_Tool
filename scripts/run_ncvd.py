from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pnba import compute_ncvd_from_two_caps, load_cap_pair, load_cap_pair_from_ab_windows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Estimate NCVD from a paired CAP file containing time/cap1/cap2 columns."
    )
    parser.add_argument(
        "--input",
        default=str(ROOT / "examples" / "synthetic_two_cap_example_4cm.csv"),
        help="CSV or XLSX file with time, cap1, cap2.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "outputs" / "pycharm_ncvd_demo"),
        help="Directory for figures and result files.",
    )
    parser.add_argument("--distance-cm", default=4.0, type=float, help="Distance difference in cm.")
    parser.add_argument("--time-unit", default="ms", choices=["ms", "s"], help="Unit of the time column.")
    parser.add_argument(
        "--input-format",
        default="standard",
        choices=["standard", "ab_windows"],
        help="Use 'standard' for time/cap1/cap2 files or 'ab_windows' for a continuous A/B trace cropped into near/far windows.",
    )
    parser.add_argument("--near-start-ms", default=5.0, type=float, help="Near-window start time for ab_windows mode.")
    parser.add_argument("--near-end-ms", default=7.26, type=float, help="Near-window end time for ab_windows mode.")
    parser.add_argument("--far-start-ms", default=7.28, type=float, help="Far-window start time for ab_windows mode.")
    parser.add_argument("--far-end-ms", default=20.0, type=float, help="Far-window end time for ab_windows mode.")
    parser.add_argument(
        "--window-mode",
        default="local",
        choices=["local", "global"],
        help="Use 'local' to rebase each event to its own window origin or 'global' to keep both events in a shared time window.",
    )
    parser.add_argument("--common-start-ms", default=None, type=float, help="Shared global-window start for ab_windows/global mode.")
    parser.add_argument("--common-end-ms", default=None, type=float, help="Shared global-window end for ab_windows/global mode.")
    parser.add_argument("--time-column", default="A", help="Time column for ab_windows mode.")
    parser.add_argument("--cap-column", default="B", help="Amplitude column for ab_windows mode.")
    parser.add_argument("--k-len-ms", default=8.0, type=float, help="Maximum latency-kernel length in ms.")
    parser.add_argument("--l2", default=1e-3, type=float, help="Tikhonov regularization strength.")
    parser.add_argument("--method", default="fft", choices=["fft", "nnls"], help="Inverse method for kernel estimation.")
    parser.add_argument("--v-min", default=1.0, type=float, help="Minimum velocity bin in m/s.")
    parser.add_argument("--v-max", default=150.0, type=float, help="Maximum velocity bin in m/s.")
    parser.add_argument("--bins", default=100, type=int, help="Number of NCVD histogram bins.")
    parser.add_argument("--sigma-bins", default=3.0, type=float, help="Gaussian smoothing sigma in bins.")
    parser.add_argument("--no-preprocess", action="store_true", help="Disable baseline detrending.")
    parser.add_argument("--no-align", action="store_true", help="Disable onset alignment.")
    return parser


def save_cap_figure(time_ms, result, output_path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    axes[0].plot(time_ms, result.cap_near_raw, label="CAP1 raw")
    axes[0].plot(time_ms, result.cap_far_raw, label="CAP2 raw")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title("Raw CAP Signals")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(time_ms, result.cap_near_processed, label="CAP1 processed")
    axes[1].plot(time_ms, result.cap_far_processed, label="CAP2 processed")
    axes[1].set_xlabel("Time (ms)")
    axes[1].set_ylabel("Amplitude")
    axes[1].set_title("Processed CAP Signals")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_ncvd_figure(result, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(result.velocity_m_s, result.density, linewidth=2)
    ax.set_xlabel("Velocity (m/s)")
    ax.set_ylabel("Normalized density")
    ax.set_title("NCVD Estimate")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.input_format == "ab_windows":
        time_ms, cap1, cap2, fs_hz = load_cap_pair_from_ab_windows(
            args.input,
            near_start=args.near_start_ms,
            near_end=args.near_end_ms,
            far_start=args.far_start_ms,
            far_end=args.far_end_ms,
            time_unit=args.time_unit,
            time_column=args.time_column,
            cap_column=args.cap_column,
            window_mode=args.window_mode,
            common_start=args.common_start_ms,
            common_end=args.common_end_ms,
        )
        pd.DataFrame({"time_ms": time_ms, "cap1": cap1, "cap2": cap2}).to_csv(
            output_dir / "extracted_cap_pair.csv", index=False
        )
    else:
        time_ms, cap1, cap2, fs_hz = load_cap_pair(args.input, time_unit=args.time_unit)

    result = compute_ncvd_from_two_caps(
        cap1,
        cap2,
        fs_hz=fs_hz,
        distance_m=args.distance_cm / 100.0,
        preprocess=not args.no_preprocess,
        align=not args.no_align,
        k_len_ms=args.k_len_ms,
        l2=args.l2,
        method=args.method,
        v_min=args.v_min,
        v_max=args.v_max,
        n_bins=args.bins,
        sigma_bins=args.sigma_bins,
    )

    save_cap_figure(time_ms, result, output_dir / "caps_processed.png")
    save_ncvd_figure(result, output_dir / "ncvd_curve.png")

    pd.DataFrame(
        {"velocity_m_s": result.velocity_m_s, "density": result.density}
    ).to_csv(output_dir / "ncvd_result.csv", index=False)
    pd.DataFrame({"kernel": result.kernel}).to_csv(output_dir / "latency_kernel.csv", index=False)

    summary = {
        "input_file": str(Path(args.input).resolve()),
        "input_format": args.input_format,
        "fs_hz": result.fs_hz,
        "distance_m": result.distance_m,
        "onset_shift_samples": result.onset_shift_samples,
        "preprocess": not args.no_preprocess,
        "align": not args.no_align,
        "k_len_ms": args.k_len_ms,
        "l2": args.l2,
        "method": args.method,
        "v_min": args.v_min,
        "v_max": args.v_max,
        "bins": args.bins,
        "sigma_bins": args.sigma_bins,
    }
    if args.input_format == "ab_windows":
        summary.update(
            {
                "time_column": args.time_column,
                "cap_column": args.cap_column,
                "window_mode": args.window_mode,
                "near_window_ms": [args.near_start_ms, args.near_end_ms],
                "far_window_ms": [args.far_start_ms, args.far_end_ms],
                "common_window_ms": [args.common_start_ms, args.common_end_ms],
            }
        )
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"NCVD outputs written to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
