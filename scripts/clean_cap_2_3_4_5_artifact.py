from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


SOURCE_FILE = Path(r"G:\NCVD_Tez\dist\examples\cap_2_3_4_5_pairs\cap_2_3_4_5_all_distances.xlsx")
OUTPUT_ROOT = Path(r"G:\NCVD_Tez\dist\examples\cap_2_3_4_5_pairs_cleaned")
ARTIFACT_START_MS = 4.24
ARTIFACT_END_MS = 4.60


def interpolate_artifact_window(frame: pd.DataFrame, start_ms: float, end_ms: float) -> pd.DataFrame:
    cleaned = frame.copy()
    time_ms = cleaned["time"].to_numpy()
    mask = (time_ms >= start_ms) & (time_ms <= end_ms)
    idx = mask.nonzero()[0]
    if len(idx) == 0:
        return cleaned

    left = idx[0] - 1
    right = idx[-1] + 1
    for column in cleaned.columns[1:]:
        y = cleaned[column].to_numpy(dtype=float).copy()
        if left < 0 or right >= len(y):
            y[idx] = 0.0
        else:
            y[idx] = np.interp(time_ms[idx], [time_ms[left], time_ms[right]], [y[left], y[right]])
        cleaned[column] = y
    return cleaned


def main() -> int:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    combined = pd.read_excel(SOURCE_FILE)
    cleaned = interpolate_artifact_window(combined, ARTIFACT_START_MS, ARTIFACT_END_MS)
    cleaned.to_excel(OUTPUT_ROOT / "cap_2_3_4_5_all_distances_cleaned.xlsx", index=False)

    created_rows: list[dict[str, object]] = []
    distance_columns = ["2cm", "3cm", "4cm", "5cm"]
    for near, far in combinations(distance_columns, 2):
        near_col = f"cap_{near}"
        far_col = f"cap_{far}"
        pair_frame = pd.DataFrame(
            {
                "time": cleaned["time"],
                "cap1": cleaned[near_col],
                "cap2": cleaned[far_col],
            }
        )
        output_name = f"cap_{near}_{far}_cleaned.xlsx"
        output_path = OUTPUT_ROOT / output_name
        pair_frame.to_excel(output_path, index=False)
        created_rows.append(
            {
                "cap1_distance": near,
                "cap2_distance": far,
                "distance_difference_cm": int(far.replace("cm", "")) - int(near.replace("cm", "")),
                "artifact_window_ms": f"{ARTIFACT_START_MS:.2f}-{ARTIFACT_END_MS:.2f}",
                "output_file": str(output_path),
            }
        )

    pd.DataFrame(created_rows).to_csv(OUTPUT_ROOT / "index.csv", index=False)
    (OUTPUT_ROOT / "README.txt").write_text(
        "\n".join(
            [
                "CAP_2_3_4_5 cleaned pairs",
                "",
                f"Source workbook: {SOURCE_FILE}",
                f"Artifact window removed by linear interpolation: {ARTIFACT_START_MS:.2f}-{ARTIFACT_END_MS:.2f} ms",
                "",
                "Generated files keep the NCVD tool standard format:",
                "time, cap1, cap2",
                "",
                "Note:",
                "- This cleanup suppresses the shared stimulation artifact.",
                "- It does not guarantee stable NCVD recovery for 1 cm baseline pairs.",
                "",
                "See index.csv for the generated pair files.",
            ]
        ),
        encoding="utf-8",
    )
    print(f"Cleaned files written to {OUTPUT_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
