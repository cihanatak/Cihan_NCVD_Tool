from __future__ import annotations

from itertools import combinations
from pathlib import Path

import pandas as pd


SOURCE_FILE = Path(r"G:\NCVD_Tez\dist\examples\cap_2_3_4_5_pairs\cap_2_3_4_5_all_distances.xlsx")
OUTPUT_ROOT = Path(r"G:\NCVD_Tez\dist\examples\cap_2_3_4_5_pairs_postartifact")
POST_ARTIFACT_START_MS = 4.90
BASELINE_SAMPLES = 3


def crop_and_rebase(frame: pd.DataFrame, start_ms: float, baseline_samples: int) -> pd.DataFrame:
    mask = frame["time"] >= start_ms
    cropped = frame.loc[mask].copy().reset_index(drop=True)
    if len(cropped) < baseline_samples + 4:
        raise ValueError("Post-artifact crop produced too few samples.")

    cropped["time"] = cropped["time"] - float(cropped["time"].iloc[0])
    for column in cropped.columns[1:]:
        baseline = float(cropped[column].iloc[:baseline_samples].mean())
        cropped[column] = cropped[column] - baseline
    return cropped


def main() -> int:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    combined = pd.read_excel(SOURCE_FILE)
    rebased = crop_and_rebase(combined, POST_ARTIFACT_START_MS, BASELINE_SAMPLES)
    rebased.to_excel(OUTPUT_ROOT / "cap_2_3_4_5_all_distances_postartifact.xlsx", index=False)

    created_rows: list[dict[str, object]] = []
    for near, far in combinations(["2cm", "3cm", "4cm", "5cm"], 2):
        pair_frame = pd.DataFrame(
            {
                "time": rebased["time"],
                "cap1": rebased[f"cap_{near}"],
                "cap2": rebased[f"cap_{far}"],
            }
        )
        output_name = f"cap_{near}_{far}_postartifact.xlsx"
        output_path = OUTPUT_ROOT / output_name
        pair_frame.to_excel(output_path, index=False)
        created_rows.append(
            {
                "cap1_distance": near,
                "cap2_distance": far,
                "distance_difference_cm": int(far.replace("cm", "")) - int(near.replace("cm", "")),
                "post_artifact_start_ms": POST_ARTIFACT_START_MS,
                "baseline_samples": BASELINE_SAMPLES,
                "output_file": str(output_path),
            }
        )

    pd.DataFrame(created_rows).to_csv(OUTPUT_ROOT / "index.csv", index=False)
    (OUTPUT_ROOT / "README.txt").write_text(
        "\n".join(
            [
                "CAP_2_3_4_5 post-artifact pairs",
                "",
                f"Source workbook: {SOURCE_FILE}",
                f"Common crop start: {POST_ARTIFACT_START_MS:.2f} ms",
                f"Baseline subtraction: first {BASELINE_SAMPLES} samples after crop",
                "",
                "Purpose:",
                "- remove the leading stimulation artifact from exported pair files",
                "- rebase time so the CAP begins near zero like the synthetic examples",
                "",
                "Important:",
                "- this is an aggressive cleanup for analysis/visualization",
                "- 1 cm baseline pairs may still remain unstable",
            ]
        ),
        encoding="utf-8",
    )
    print(f"Post-artifact files written to {OUTPUT_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
