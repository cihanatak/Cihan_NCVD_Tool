from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pnba import compute_ncvd_from_two_caps, load_cap_pair_from_ab_windows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the recommended FFT/no-align two-CAP NCVD workflow for multiple distance assumptions."
    )
    parser.add_argument(
        "--input",
        default=str(ROOT / "NCVD_Çalışmalar" / "two cap cvd.xlsx"),
        help="Continuous A/B Excel trace.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "outputs" / "two_cap_distance_review"),
        help="Single output folder for the current review.",
    )
    parser.add_argument(
        "--distances-cm",
        nargs="+",
        type=float,
        default=[4.0, 5.0, 6.0, 7.0],
        help="Distance assumptions in cm.",
    )
    parser.add_argument("--time-unit", default="ms", choices=["ms", "s"])
    parser.add_argument("--time-column", default="A")
    parser.add_argument("--cap-column", default="B")
    parser.add_argument("--near-start-ms", default=5.0, type=float)
    parser.add_argument("--near-end-ms", default=7.0, type=float)
    parser.add_argument("--far-start-ms", default=7.2, type=float)
    parser.add_argument("--far-end-ms", default=9.4, type=float)
    parser.add_argument("--common-start-ms", default=4.8, type=float)
    parser.add_argument("--common-end-ms", default=9.6, type=float)
    parser.add_argument("--k-len-ms", default=8.0, type=float)
    parser.add_argument("--l2", default=1e-3, type=float)
    parser.add_argument("--v-min", default=5.0, type=float)
    parser.add_argument("--v-max", default=120.0, type=float)
    parser.add_argument("--bins", default=80, type=int)
    parser.add_argument("--sigma-bins", default=3.0, type=float)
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
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_distance_overlay(results: dict[float, pd.DataFrame], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for distance_cm, df in results.items():
        ax.plot(df["velocity_m_s"], df["density"], linewidth=2, label=f"{distance_cm:g} cm")
    ax.set_xlabel("Velocity (m/s)")
    ax.set_ylabel("Normalized density")
    ax.set_title("NCVD Sensitivity to Distance Assumption")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_literature_overlay(results: dict[float, pd.DataFrame], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    literature_bands = [
        ("Aδ", 2.2, 8.0, "#d9edf7"),
        ("Aβ", 14.0, 30.0, "#dff0d8"),
        ("Aα", 30.0, 55.0, "#fcf8e3"),
    ]
    for label, x0, x1, color in literature_bands:
        ax.axvspan(x0, x1, color=color, alpha=0.7)
        ax.text((x0 + x1) / 2.0, 0.105, label, ha="center", va="bottom", fontsize=11)

    ax.axvspan(45.0, 60.0, color="#f2dede", alpha=0.45)
    ax.text(52.5, 0.115, "Typical adult rat\ntrunk motor/sensory", ha="center", va="bottom", fontsize=10)

    for distance_cm, df in results.items():
        ax.plot(df["velocity_m_s"], df["density"], linewidth=2.2, label=f"Our NCVD ({distance_cm:g} cm)")

    ax.set_xlim(0, 80)
    ax.set_ylim(0, 0.12)
    ax.set_xlabel("Velocity (m/s)")
    ax.set_ylabel("Normalized density")
    ax.set_title("Current NCVD Results vs Rat Sciatic Literature Bands")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    time_ms, cap1, cap2, fs_hz = load_cap_pair_from_ab_windows(
        args.input,
        near_start=args.near_start_ms,
        near_end=args.near_end_ms,
        far_start=args.far_start_ms,
        far_end=args.far_end_ms,
        time_unit=args.time_unit,
        time_column=args.time_column,
        cap_column=args.cap_column,
        window_mode="global",
        common_start=args.common_start_ms,
        common_end=args.common_end_ms,
    )
    pd.DataFrame({"time_ms": time_ms, "cap1": cap1, "cap2": cap2}).to_csv(
        output_dir / "extracted_cap_pair.csv", index=False
    )

    results_for_plot: dict[float, pd.DataFrame] = {}
    summary_rows: list[dict[str, float]] = []
    first_result = None

    for distance_cm in args.distances_cm:
        result = compute_ncvd_from_two_caps(
            cap1,
            cap2,
            fs_hz=fs_hz,
            distance_m=distance_cm / 100.0,
            preprocess=True,
            align=False,
            k_len_ms=args.k_len_ms,
            l2=args.l2,
            method="fft",
            v_min=args.v_min,
            v_max=args.v_max,
            n_bins=args.bins,
            sigma_bins=args.sigma_bins,
        )
        if first_result is None:
            first_result = result

        df = pd.DataFrame({"velocity_m_s": result.velocity_m_s, "density": result.density})
        results_for_plot[distance_cm] = df
        df.to_csv(output_dir / f"ncvd_{distance_cm:g}cm.csv", index=False)

        peak_idx = int(df["density"].idxmax())
        summary_rows.append(
            {
                "distance_cm": distance_cm,
                "peak_velocity_m_s": float(df.loc[peak_idx, "velocity_m_s"]),
                "peak_density": float(df.loc[peak_idx, "density"]),
                "fs_hz": float(result.fs_hz),
            }
        )

    if first_result is not None:
        save_cap_figure(time_ms, first_result, output_dir / "caps_processed.png")

    save_distance_overlay(results_for_plot, output_dir / "distance_sweep_overlay.png")
    save_literature_overlay(results_for_plot, output_dir / "distance_sweep_literature_overlay.png")

    summary_df = pd.DataFrame(summary_rows).sort_values("distance_cm")
    summary_df.to_csv(output_dir / "distance_summary.csv", index=False)

    run_summary = {
        "input_file": str(Path(args.input).resolve()),
        "recommended_method": "fft",
        "align": False,
        "window_mode": "global",
        "time_column": args.time_column,
        "cap_column": args.cap_column,
        "near_window_ms": [args.near_start_ms, args.near_end_ms],
        "far_window_ms": [args.far_start_ms, args.far_end_ms],
        "common_window_ms": [args.common_start_ms, args.common_end_ms],
        "distances_cm": args.distances_cm,
        "k_len_ms": args.k_len_ms,
        "l2": args.l2,
        "v_min": args.v_min,
        "v_max": args.v_max,
        "bins": args.bins,
        "sigma_bins": args.sigma_bins,
    }
    (output_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")

    print(f"Two-CAP distance review outputs written to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
