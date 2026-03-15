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

from pnba import compute_ncvd_from_two_caps, generate_bundle_model, simulate_cap_pair
from pnba.bundle import estimate_true_ncvd
from pnba.hh import build_recording_template, generate_hh_waveform


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Rebuild the thesis-style pipeline: bundle model -> CAP pair -> NCVD."
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "outputs" / "pycharm_thesis_demo"),
        help="Directory for outputs.",
    )
    parser.add_argument("--bundle-radius-um", default=150.0, type=float)
    parser.add_argument("--axons", default=500, type=int)
    parser.add_argument("--profile", default="rat_sciatic_literature")
    parser.add_argument("--p-a", default=0.2, type=float, help="Myelinated fiber proportion.")
    parser.add_argument("--p-c", default=0.8, type=float, help="Unmyelinated fiber proportion.")
    parser.add_argument("--near-distance-cm", default=0.0, type=float)
    parser.add_argument("--far-distance-cm", default=4.0, type=float)
    parser.add_argument("--fs-hz", default=50000.0, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--k-len-ms", default=8.0, type=float)
    parser.add_argument("--l2", default=1e-3, type=float)
    parser.add_argument("--method", default="fft", choices=["fft", "nnls"])
    parser.add_argument(
        "--template-mode",
        default="thesis_bap",
        choices=["thesis_bap", "full_sfap"],
        help="Single-fiber recording template derived from the HH waveform.",
    )
    parser.add_argument(
        "--recording-sigma-ms",
        default=0.08,
        type=float,
        help="Temporal smoothing applied after fiber summation to mimic recording/volume-conductor filtering.",
    )
    parser.add_argument(
        "--forward-backend",
        default="cpu_direct",
        choices=["cpu_direct", "cpu_binned", "gpu_cupy"],
        help="Backend used for CAP forward synthesis.",
    )
    parser.add_argument("--preprocess", action="store_true", help="Apply CAP preprocessing before inverse solution.")
    parser.add_argument("--align", action="store_true", help="Apply onset alignment before inverse solution.")
    parser.add_argument("--v-min", default=0.5, type=float)
    parser.add_argument("--v-max", default=120.0, type=float)
    parser.add_argument("--bins", default=100, type=int)
    parser.add_argument("--sigma-bins", default=3.0, type=float)
    return parser


def save_overlay_plot(
    true_velocity,
    true_density,
    estimated_velocity,
    estimated_density,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(true_velocity, true_density, linewidth=2, label="Histology-derived velocity distribution")
    ax.plot(estimated_velocity, estimated_density, linewidth=2, label="Estimated NCVD from CAP pair")
    ax.set_xlabel("Velocity (m/s)")
    ax.set_ylabel("Normalized density")
    ax.set_title("Thesis-Style Bundle-to-NCVD Pipeline")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_kon_plot(
    time_ms,
    cap_near,
    cap_far,
    kernel,
    fs_hz: float,
    output_path: Path,
) -> None:
    kernel_time_ms = (1000.0 / fs_hz) * pd.Series(range(len(kernel)))

    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=False)

    axes[0].plot(time_ms, cap_near, linewidth=2)
    axes[0].axhline(0.0, color="black", linewidth=1, alpha=0.35)
    axes[0].set_title("CAP1")
    axes[0].set_xlabel("Time (ms)")
    axes[0].set_ylabel("Amplitude (a.u.)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(time_ms, cap_far, linewidth=2)
    axes[1].axhline(0.0, color="black", linewidth=1, alpha=0.35)
    axes[1].set_title("CAP2")
    axes[1].set_xlabel("Time (ms)")
    axes[1].set_ylabel("Amplitude (a.u.)")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(kernel_time_ms, kernel, linewidth=2)
    axes[2].fill_between(kernel_time_ms, kernel, alpha=0.25)
    axes[2].set_title("Recovered convolution / delay kernel (KON)")
    axes[2].set_xlabel("Delay (ms)")
    axes[2].set_ylabel("Normalized weight")
    axes[2].grid(True, alpha=0.3)

    active = ((abs(cap_near) > 0.01 * max(abs(cap_near).max(), 1e-12)) | (abs(cap_far) > 0.01 * max(abs(cap_far).max(), 1e-12))).nonzero()[0]
    if len(active):
        right = min(len(time_ms) - 1, int(active[-1] + 0.05 * len(time_ms)))
        axes[0].set_xlim(float(time_ms[0]), float(time_ms[right]))
        axes[1].set_xlim(float(time_ms[0]), float(time_ms[right]))

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_single_fiber_template_plot(template_mode: str, output_path: Path) -> None:
    waveform = generate_hh_waveform()
    template = build_recording_template(base_waveform=waveform, mode=template_mode)

    fig, axes = plt.subplots(2, 1, figsize=(8, 6))
    axes[0].plot(waveform.time_ms, waveform.membrane_v_mV, linewidth=2)
    axes[0].set_title("Membrane Action Potential Used to Derive the Single-Fiber Template")
    axes[0].set_xlabel("Time (ms)")
    axes[0].set_ylabel("Vm (mV)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(template.time_ms, template.amplitude, linewidth=2)
    axes[1].set_title(f"Single-Fiber Recording Template Used in CAP Synthesis ({template_mode})")
    axes[1].set_xlabel("Time relative to template peak (ms)")
    axes[1].set_ylabel("Amplitude (a.u.)")
    axes[1].grid(True, alpha=0.3)

    active = abs(template.amplitude) > 0.01 * max(abs(template.amplitude).max(), 1e-12)
    if active.any():
        last_idx = int(active.nonzero()[0][-1])
        axes[1].set_xlim(0.0, float(template.time_ms[last_idx] + 0.3))

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    bundle = generate_bundle_model(
        bundle_radius_um=args.bundle_radius_um,
        number_of_axons=args.axons,
        p_A=args.p_a,
        p_C=args.p_c,
        seed=args.seed,
        profile_name=args.profile,
    )
    bundle.save_csv(output_dir / "bundle_fibers.csv")
    bundle_df = bundle.to_dataframe()
    (
        bundle_df.groupby(["fiber_type", "myelinated"])
        .agg(
            fibers=("fiber_id", "count"),
            mean_diameter_um=("diameter_um", "mean"),
            mean_velocity_m_s=("velocity_m_s", "mean"),
        )
        .reset_index()
        .to_csv(output_dir / "fiber_type_summary.csv", index=False)
    )
    bundle.save_histology_plot(output_dir / "bundle_histology.png")
    save_single_fiber_template_plot(args.template_mode, output_dir / "single_fiber_template_basis.png")
    save_single_fiber_template_plot(args.template_mode, output_dir / "hh_basis.png")

    cap_pair = simulate_cap_pair(
        bundle,
        near_distance_cm=args.near_distance_cm,
        far_distance_cm=args.far_distance_cm,
        fs_hz=args.fs_hz,
        template_mode=args.template_mode,
        recording_sigma_ms=args.recording_sigma_ms,
        backend=args.forward_backend,
    )
    cap_pair.save_csv(output_dir / "simulated_caps.csv")
    cap_pair.save_plot(output_dir / "simulated_caps.png")
    cap_pair.save_aligned_plot(output_dir / "simulated_caps_aligned.png")

    result = compute_ncvd_from_two_caps(
        cap_pair.cap_near,
        cap_pair.cap_far,
        fs_hz=args.fs_hz,
        distance_m=(args.far_distance_cm - args.near_distance_cm) / 100.0,
        preprocess=args.preprocess,
        align=args.align,
        k_len_ms=args.k_len_ms,
        l2=args.l2,
        method=args.method,
        v_min=args.v_min,
        v_max=args.v_max,
        n_bins=args.bins,
        sigma_bins=args.sigma_bins,
    )

    true_velocity, true_density = estimate_true_ncvd(
        bundle,
        v_min=args.v_min,
        v_max=args.v_max,
        n_bins=args.bins,
        sigma_bins=1.5,
    )
    save_overlay_plot(
        true_velocity,
        true_density,
        result.velocity_m_s,
        result.density,
        output_dir / "ncvd_overlay.png",
    )

    pd.DataFrame(
        {"velocity_m_s": result.velocity_m_s, "density": result.density}
    ).to_csv(output_dir / "estimated_ncvd.csv", index=False)
    pd.DataFrame(
        {"velocity_m_s": true_velocity, "density": true_density}
    ).to_csv(output_dir / "histology_velocity_distribution.csv", index=False)
    pd.DataFrame(
        {
            "delay_ms": (1000.0 / args.fs_hz) * pd.Series(range(len(result.kernel))),
            "weight": result.kernel,
        }
    ).to_csv(output_dir / "kon_delay_kernel.csv", index=False)
    save_kon_plot(
        cap_pair.time_ms,
        cap_pair.cap_near,
        cap_pair.cap_far,
        result.kernel,
        args.fs_hz,
        output_dir / "cap_kon_pipeline.png",
    )

    summary = {
        "bundle_radius_um": args.bundle_radius_um,
        "axons": args.axons,
        "profile": args.profile,
        "p_A": args.p_a,
        "p_C": args.p_c,
        "near_distance_cm": args.near_distance_cm,
        "far_distance_cm": args.far_distance_cm,
        "distance_difference_cm": args.far_distance_cm - args.near_distance_cm,
        "fs_hz": args.fs_hz,
        "seed": args.seed,
        "inverse_method": args.method,
        "template_mode": args.template_mode,
        "forward_backend": args.forward_backend,
        "forward_model_type": "histology-driven superposition of delayed single-fiber responses",
        "single_fiber_template_basis": "Hodgkin-Huxley-derived template used only as the single-fiber temporal basis",
        "recording_sigma_ms": args.recording_sigma_ms,
        "preprocess": args.preprocess,
        "align": args.align,
        "model_note": (
            "This rebuild follows the thesis workflow. Since the original source code was lost "
            "and the thesis does not provide all forward-model equations, diameter sampling, "
            "velocity mapping, and single-fiber waveform generation were reconstructed with "
            "explicit physiological assumptions."
        ),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Thesis-style simulation outputs written to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
