from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    outputs = ROOT / "outputs"
    df_fft_4 = pd.read_csv(outputs / "excel_ab_global_compact_fft_4cm" / "ncvd_result.csv")
    df_fft_3 = pd.read_csv(outputs / "excel_ab_global_compact_fft_3cm" / "ncvd_result.csv")

    out_dir = outputs / "excel_rat_sciatic_literature_compare"
    out_dir.mkdir(parents=True, exist_ok=True)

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

    ax.axvline(37.5, color="#7f8c8d", linestyle="--", linewidth=1.8, label="Example myelinated peak ~37.5 m/s")

    ax.plot(df_fft_4["velocity_m_s"], df_fft_4["density"], linewidth=2.5, label="Our NCVD (FFT, 4 cm)")
    ax.plot(df_fft_3["velocity_m_s"], df_fft_3["density"], linewidth=2.5, label="Our NCVD (FFT, 3 cm)")

    ax.set_xlim(0, 80)
    ax.set_ylim(0, 0.12)
    ax.set_xlabel("Velocity (m/s)")
    ax.set_ylabel("Normalized density")
    ax.set_title("Our NCVD vs Rat Sciatic Literature Bands")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "rat_sciatic_literature_overlay.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary_lines = [
        "Rat sciatic literature comparison",
        "",
        "Bands used in the overlay:",
        "- Aδ: 2.2-8.0 m/s",
        "- Aβ: 14-30 m/s",
        "- Aα: 30-55 m/s",
        "- Typical adult trunk-level motor/sensory studies: about 45-60 m/s",
        "- Example single-fiber myelinated distribution peak: about 37.5 m/s",
        "",
        f"FFT 4 cm peak: {df_fft_4.loc[df_fft_4['density'].idxmax(), 'velocity_m_s']:.2f} m/s",
        f"FFT 3 cm peak: {df_fft_3.loc[df_fft_3['density'].idxmax(), 'velocity_m_s']:.2f} m/s",
    ]
    (out_dir / "literature_overlay_notes.txt").write_text("\n".join(summary_lines), encoding="utf-8")
    print(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
