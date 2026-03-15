from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


SOURCE_FILE = Path(r"G:\NCVD_Tez\dist\CAP_2_3_4_5 cm.xls")
OUTPUT_ROOT = Path(r"G:\NCVD_Tez\dist\examples\cap_2_3_4_5_pairs")
TARGET_SHEET_INDEX = 2


def main() -> int:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    frame = pd.read_excel(SOURCE_FILE, sheet_name=TARGET_SHEET_INDEX, header=None)

    # Sheet3 contains multiple CAP blocks. The block matching the thesis-style
    # plotted CAP waveforms is in columns 45:49.
    time_ms = pd.to_numeric(frame.iloc[:, 45], errors="coerce").dropna().reset_index(drop=True)
    cap_columns = {
        "2cm": pd.to_numeric(frame.iloc[:, 46], errors="coerce").dropna().reset_index(drop=True),
        "3cm": pd.to_numeric(frame.iloc[:, 47], errors="coerce").dropna().reset_index(drop=True),
        "4cm": pd.to_numeric(frame.iloc[:, 48], errors="coerce").dropna().reset_index(drop=True),
        "5cm": pd.to_numeric(frame.iloc[:, 49], errors="coerce").dropna().reset_index(drop=True),
    }

    length = int(min(len(time_ms), *(len(series) for series in cap_columns.values())))
    time_ms = time_ms.iloc[:length].reset_index(drop=True)
    cap_columns = {key: value.iloc[:length].reset_index(drop=True) for key, value in cap_columns.items()}

    combined = pd.DataFrame(
        {
            "time": time_ms,
            "cap_2cm": cap_columns["2cm"],
            "cap_3cm": cap_columns["3cm"],
            "cap_4cm": cap_columns["4cm"],
            "cap_5cm": cap_columns["5cm"],
        }
    )
    combined.to_excel(OUTPUT_ROOT / "cap_2_3_4_5_all_distances.xlsx", index=False)

    diameter_reference = (
        frame.iloc[1:22, 20:26]
        .copy()
        .set_axis(["diameter_um", "histologic", "2cm", "3cm", "4cm", "5cm"], axis=1)
    )
    for column in diameter_reference.columns:
        diameter_reference[column] = pd.to_numeric(diameter_reference[column], errors="coerce")
    diameter_reference = diameter_reference.dropna(subset=["diameter_um"]).reset_index(drop=True)
    diameter_reference.to_csv(OUTPUT_ROOT / "sheet3_diameter_reference.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=160)
    styles = {
        "histologic": {"color": "black", "marker": "o"},
        "2cm": {"color": "#d100d1", "marker": "s"},
        "3cm": {"color": "#1637c9", "marker": "s"},
        "4cm": {"color": "#10a6bf", "marker": "^"},
        "5cm": {"color": "#7a0f46", "marker": "D"},
    }
    for column in ["histologic", "2cm", "3cm", "4cm", "5cm"]:
        ax.plot(
            diameter_reference["diameter_um"],
            diameter_reference[column],
            linewidth=2.0,
            markersize=4.5,
            label=column,
            **styles[column],
        )
    ax.set_title("Sheet3 Diameter Reference")
    ax.set_xlabel("Fiber diameter (um)")
    ax.set_ylabel("Relative number of fibers")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUTPUT_ROOT / "sheet3_diameter_reference.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    created_rows: list[dict[str, object]] = []
    for near, far in combinations(["2cm", "3cm", "4cm", "5cm"], 2):
        pair_frame = pd.DataFrame(
            {
                "time": time_ms,
                "cap1": cap_columns[near],
                "cap2": cap_columns[far],
            }
        )
        output_name = f"cap_{near}_{far}.xlsx"
        output_path = OUTPUT_ROOT / output_name
        pair_frame.to_excel(output_path, index=False)
        created_rows.append(
            {
                "cap1_distance": near,
                "cap2_distance": far,
                "distance_difference_cm": int(far.replace("cm", "")) - int(near.replace("cm", "")),
                "samples": length,
                "dt_ms": float(time_ms.iloc[1] - time_ms.iloc[0]) if length > 1 else None,
                "output_file": str(output_path),
            }
        )

    pd.DataFrame(created_rows).to_csv(OUTPUT_ROOT / "index.csv", index=False)
    (OUTPUT_ROOT / "README.txt").write_text(
        "\n".join(
            [
                "CAP 2_3_4_5 pair export",
                "",
                "Source:",
                str(SOURCE_FILE),
                "Sheet: Sheet3",
                "",
                "Selected block:",
                "- time column: 45",
                "- CAP columns: 46..49 for 2, 3, 4, 5 cm",
                "- common sample count: 512",
                "- dt: 0.04 ms",
                "",
                "Generated pair files are in the NCVD tool standard format:",
                "time, cap1, cap2",
                "",
                "cap1/cap2 distances are written in index.csv.",
                "",
                "Reference files:",
                "- sheet3_diameter_reference.csv",
                "- sheet3_diameter_reference.png",
            ]
        ),
        encoding="utf-8",
    )

    print(f"Created {len(created_rows)} pair files in {OUTPUT_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
