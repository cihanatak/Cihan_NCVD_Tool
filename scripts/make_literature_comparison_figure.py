from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def gaussian_mixture(x: np.ndarray, components: list[tuple[float, float, float]]) -> np.ndarray:
    y = np.zeros_like(x, dtype=float)
    for amplitude, center, sigma in components:
        y += amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2)
    return y


def normalize_to_peak(y: np.ndarray) -> np.ndarray:
    peak = float(np.max(y))
    if peak <= 0:
        return y
    return y / peak


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create a schematic literature comparison figure for NCVD.")
    parser.add_argument(
        "--estimated",
        default=str(ROOT / "outputs" / "pycharm_thesis_demo" / "estimated_ncvd.csv"),
        help="Estimated NCVD CSV produced by the thesis pipeline.",
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "outputs" / "pycharm_thesis_demo" / "literature_ncvd_comparison.png"),
        help="Output figure path.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    estimated = pd.read_csv(Path(args.estimated))

    x = estimated["velocity_m_s"].to_numpy(dtype=float)
    y_est = normalize_to_peak(estimated["density"].to_numpy(dtype=float))

    # These curves are intentionally schematic and are meant to summarize
    # qualitative NCVD shapes discussed in the thesis, not to reproduce
    # copyrighted published figures point-for-point.
    cummins_like = normalize_to_peak(
        gaussian_mixture(x, [(1.0, 52.0, 8.0), (0.24, 28.0, 9.0), (0.10, 10.0, 4.0)])
    )
    hirose_like = normalize_to_peak(
        gaussian_mixture(x, [(1.0, 50.0, 7.0), (0.12, 20.0, 8.5)])
    )
    gu_like = normalize_to_peak(
        gaussian_mixture(x, [(1.0, 47.0, 9.5), (0.18, 18.0, 7.0)])
    )
    gcp_like = normalize_to_peak(
        gaussian_mixture(x, [(1.0, 50.0, 7.5), (0.15, 33.0, 6.0), (0.08, 9.0, 3.0)])
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)

    axes[0].plot(x, y_est, linewidth=2.5, color="#0f4c81", label="Present study (estimated NCVD)")
    axes[0].plot(x, cummins_like, linewidth=1.7, linestyle="--", color="#d1495b", label="Cummins-like")
    axes[0].plot(x, hirose_like, linewidth=1.7, linestyle="--", color="#2a9d8f", label="Hirose-like")
    axes[0].plot(x, gu_like, linewidth=1.7, linestyle="--", color="#f4a261", label="Gu-like")
    axes[0].plot(x, gcp_like, linewidth=1.7, linestyle="--", color="#7b6d8d", label="Gonzalez-Cueto/Parker-like")
    axes[0].set_title("Shape-Level Comparison")
    axes[0].set_xlabel("Velocity (m/s)")
    axes[0].set_ylabel("Peak-normalized density")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].fill_between(x, np.minimum.reduce([cummins_like, hirose_like, gu_like, gcp_like]),
                         np.maximum.reduce([cummins_like, hirose_like, gu_like, gcp_like]),
                         color="#bfc9d9", alpha=0.55, label="Qualitative literature envelope")
    axes[1].plot(x, y_est, linewidth=2.5, color="#0f4c81", label="Present study (estimated NCVD)")
    axes[1].set_title("Estimated NCVD vs Literature Envelope")
    axes[1].set_xlabel("Velocity (m/s)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.suptitle(
        "Schematic comparison of the present NCVD with representative literature-reported NCVD patterns",
        fontsize=12,
    )
    fig.tight_layout()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
