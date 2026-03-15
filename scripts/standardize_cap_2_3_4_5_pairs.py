from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


SOURCE_FILE = Path(r"G:\NCVD_Tez\dist\examples\cap_2_3_4_5_pairs\cap_2_3_4_5_all_distances.xlsx")
OUTPUT_ROOT = Path(r"G:\NCVD_Tez\dist\examples\cap_2_3_4_5_pairs_standardized")
WINDOW_START_MS = 0.80
WINDOW_END_MS = 4.00
BASELINE_SAMPLES = 8


def standardize_window(frame: pd.DataFrame, start_ms: float, end_ms: float, baseline_samples: int) -> pd.DataFrame:
    windowed = frame[(frame["time"] >= start_ms) & (frame["time"] <= end_ms)].copy().reset_index(drop=True)
    if len(windowed) < baseline_samples * 2 + 4:
        raise ValueError("Selected standardization window is too short.")

    windowed["time"] = windowed["time"] - float(windowed["time"].iloc[0])
    t = windowed["time"].to_numpy(dtype=float)
    total_span = max(float(t[-1]), 1e-12)

    for column in windowed.columns[1:]:
        y = windowed[column].to_numpy(dtype=float).copy()
        start_level = float(y[:baseline_samples].mean())
        end_level = float(y[-baseline_samples:].mean())
        baseline = start_level + (end_level - start_level) * (t / total_span)
        windowed[column] = y - baseline
    return windowed


def main() -> int:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    combined = pd.read_excel(SOURCE_FILE)
    standardized = standardize_window(combined, WINDOW_START_MS, WINDOW_END_MS, BASELINE_SAMPLES)
    standardized.to_excel(OUTPUT_ROOT / "cap_2_3_4_5_all_distances_standardized.xlsx", index=False)

    created_rows: list[dict[str, object]] = []
    for near, far in combinations(["2cm", "3cm", "4cm", "5cm"], 2):
        pair_frame = pd.DataFrame(
            {
                "time": standardized["time"],
                "cap1": standardized[f"cap_{near}"],
                "cap2": standardized[f"cap_{far}"],
            }
        )
        output_name = f"cap_{near}_{far}_standardized.xlsx"
        output_path = OUTPUT_ROOT / output_name
        pair_frame.to_excel(output_path, index=False)
        created_rows.append(
            {
                "cap1_distance": near,
                "cap2_distance": far,
                "distance_difference_cm": int(far.replace("cm", "")) - int(near.replace("cm", "")),
                "window_ms": f"{WINDOW_START_MS:.2f}-{WINDOW_END_MS:.2f}",
                "baseline_samples": BASELINE_SAMPLES,
                "output_file": str(output_path),
            }
        )

    pd.DataFrame(created_rows).to_csv(OUTPUT_ROOT / "index.csv", index=False)
    (OUTPUT_ROOT / "README.txt").write_text(
        "\n".join(
            [
                "CAP_2_3_4_5 standardized pairs",
                "",
                f"Source workbook: {SOURCE_FILE}",
                f"Window: {WINDOW_START_MS:.2f}-{WINDOW_END_MS:.2f} ms",
                f"Linear baseline removal using first/last {BASELINE_SAMPLES} samples",
                "",
                "Purpose:",
                "- keep CAPs on a common baseline plane",
                "- remove the leading shared artifact region from the exported pair files",
                "- make each pair start near 0 and end near 0",
                "",
                "Important:",
                "- this is a standardized analysis view, not the untouched raw pair",
                "- 1 cm baseline pairs can still remain numerically unstable",
            ]
        ),
        encoding="utf-8",
    )
    print(f"Standardized files written to {OUTPUT_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
