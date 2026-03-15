from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


SOURCE_FILE = Path(r"G:\NCVD_Tez\dist\BAP 6_13cm.xlsx")
OUTPUT_ROOT = Path(r"G:\NCVD_Tez\dist\examples\bap_6_13cm_pairs")
DT_MS = 0.02


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def parse_header(header: object) -> tuple[str, str] | None:
    if header is None or (isinstance(header, float) and np.isnan(header)):
        return None
    text = str(header).strip()
    if not text:
        return None
    compact = text.lower().replace("ısı", "").replace(" ", "")
    match = re.search(r"(?P<temp>\d+)c(?P<distance>6|13)cm", compact)
    if not match:
        return None
    return f"{match.group('temp')}C", f"{match.group('distance')}cm"


def extract_numeric_series(frame: pd.DataFrame, column_index: int) -> pd.Series:
    series = pd.to_numeric(frame.iloc[1:, column_index], errors="coerce").dropna()
    series = series.reset_index(drop=True)
    return series


def build_pair_frame(cap1: pd.Series, cap2: pd.Series) -> pd.DataFrame:
    length = int(min(len(cap1), len(cap2)))
    time_ms = np.arange(length, dtype=float) * DT_MS
    return pd.DataFrame(
        {
            "time": time_ms,
            "cap1": cap1.iloc[:length].to_numpy(dtype=float),
            "cap2": cap2.iloc[:length].to_numpy(dtype=float),
        }
    )


def process_sheet(sheet_name: str, frame: pd.DataFrame) -> list[dict[str, object]]:
    parsed_headers: dict[tuple[str, str], int] = {}
    for idx, header in enumerate(frame.iloc[0].tolist()):
        parsed = parse_header(header)
        if parsed is not None:
            parsed_headers[parsed] = idx

    created: list[dict[str, object]] = []
    sheet_dir = OUTPUT_ROOT / slugify(sheet_name)
    sheet_dir.mkdir(parents=True, exist_ok=True)

    for temp in sorted({temp for temp, distance in parsed_headers if distance == "6cm"}):
        key_6 = (temp, "6cm")
        key_13 = (temp, "13cm")
        if key_6 not in parsed_headers or key_13 not in parsed_headers:
            continue

        cap1 = extract_numeric_series(frame, parsed_headers[key_6])
        cap2 = extract_numeric_series(frame, parsed_headers[key_13])
        pair_frame = build_pair_frame(cap1, cap2)

        output_path = sheet_dir / f"bap_{temp.lower()}_6cm_13cm.xlsx"
        pair_frame.to_excel(output_path, index=False)
        created.append(
            {
                "sheet": sheet_name,
                "temperature": temp,
                "samples": len(pair_frame),
                "dt_ms": DT_MS,
                "output_file": str(output_path),
            }
        )

    return created


def main() -> int:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    workbook = pd.ExcelFile(SOURCE_FILE)
    created_rows: list[dict[str, object]] = []

    for sheet_name in workbook.sheet_names:
        frame = workbook.parse(sheet_name, header=None)
        if frame.empty:
            continue
        created_rows.extend(process_sheet(sheet_name, frame))

    summary = pd.DataFrame(created_rows)
    summary.to_csv(OUTPUT_ROOT / "index.csv", index=False)
    readme = OUTPUT_ROOT / "README.txt"
    readme.write_text(
        "\n".join(
            [
                "BAP 6_13cm pair export",
                "",
                "Each Excel file is in the NCVD tool standard format:",
                "time, cap1, cap2",
                "",
                "Assumption:",
                f"- time step = {DT_MS} ms",
                "",
                "cap1 = 6 cm",
                "cap2 = 13 cm",
                "",
                "Separate folders were created for each non-empty source sheet so the original workbook structure is preserved.",
            ]
        ),
        encoding="utf-8",
    )
    print(f"Created {len(created_rows)} pair files in {OUTPUT_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
