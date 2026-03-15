from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, sep=None, engine="python")
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file type: {path.suffix}")


def _find_standard_columns(df: pd.DataFrame) -> tuple[str, str, str]:
    lower_map = {str(col).strip().lower(): col for col in df.columns}
    required = ["time", "cap1", "cap2"]
    if all(name in lower_map for name in required):
        return tuple(lower_map[name] for name in required)

    if df.shape[1] >= 3:
        return tuple(df.columns[:3])

    raise ValueError(
        "Could not find time/cap1/cap2 columns. Expected headers like "
        "'time', 'cap1', 'cap2' or at least three columns."
    )


def _to_time_ms(time_raw: np.ndarray, time_unit: str) -> tuple[np.ndarray, float]:
    unit = time_unit.strip().lower()
    if unit == "ms":
        time_ms = time_raw
        dt_seconds = np.median(np.diff(time_ms)) / 1000.0
    elif unit == "s":
        time_ms = time_raw * 1000.0
        dt_seconds = np.median(np.diff(time_raw))
    else:
        raise ValueError("time_unit must be 'ms' or 's'.")

    if dt_seconds <= 0:
        raise ValueError("Non-positive sampling interval detected.")

    return time_ms, 1.0 / dt_seconds


def _column_index(column: int | str) -> int:
    if isinstance(column, int):
        return column

    text = str(column).strip()
    if text.isdigit():
        return int(text)

    idx = 0
    for ch in text.upper():
        if not ("A" <= ch <= "Z"):
            raise ValueError(f"Invalid Excel column label: {column}")
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _numeric_series_with_header(df: pd.DataFrame, column: int | str) -> np.ndarray:
    col_idx = _column_index(column)
    values = pd.concat([pd.Series([df.columns[col_idx]]), df.iloc[:, col_idx]], ignore_index=True)
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    return numeric.to_numpy(dtype=float)


def load_cap_pair(
    path: str | Path,
    time_unit: str = "ms",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Load a paired CAP file and return time_ms, cap1, cap2, fs_hz."""
    file_path = Path(path)
    df = _read_table(file_path)
    time_col, cap1_col, cap2_col = _find_standard_columns(df)

    time_raw = pd.to_numeric(df[time_col], errors="coerce").to_numpy(dtype=float)
    cap1 = pd.to_numeric(df[cap1_col], errors="coerce").to_numpy(dtype=float)
    cap2 = pd.to_numeric(df[cap2_col], errors="coerce").to_numpy(dtype=float)

    mask = ~(np.isnan(time_raw) | np.isnan(cap1) | np.isnan(cap2))
    time_raw = time_raw[mask]
    cap1 = cap1[mask]
    cap2 = cap2[mask]

    if len(time_raw) < 2:
        raise ValueError("Time series is too short to estimate sampling rate.")

    time_ms, fs_hz = _to_time_ms(time_raw, time_unit)
    return time_ms, cap1, cap2, fs_hz


def load_cap_pair_from_ab_windows(
    path: str | Path,
    near_start: float,
    near_end: float,
    far_start: float,
    far_end: float,
    time_unit: str = "ms",
    time_column: int | str = 0,
    cap_column: int | str = 1,
    window_mode: str = "local",
    common_start: float | None = None,
    common_end: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Load a continuous A/B-style trace and extract near/far CAPs."""
    file_path = Path(path)
    df = _read_table(file_path)

    time_raw = _numeric_series_with_header(df, time_column)
    cap_raw = _numeric_series_with_header(df, cap_column)
    if len(time_raw) != len(cap_raw):
        raise ValueError("Time and CAP columns have different lengths after numeric cleanup.")
    if len(time_raw) < 2:
        raise ValueError("Continuous trace is too short to estimate sampling rate.")

    time_ms, _ = _to_time_ms(time_raw, time_unit)

    near_mask = (time_ms >= near_start) & (time_ms <= near_end)
    far_mask = (time_ms >= far_start) & (time_ms <= far_end)
    if near_mask.sum() < 2 or far_mask.sum() < 2:
        raise ValueError("Selected near/far windows are too short. Check the crop boundaries.")

    near_time_ms = time_ms[near_mask]
    far_time_ms = time_ms[far_mask]
    near_cap = cap_raw[near_mask]
    far_cap = cap_raw[far_mask]

    dt_ms = float(np.median(np.diff(near_time_ms)))
    if dt_ms <= 0:
        raise ValueError("Non-positive sampling interval detected in near window.")

    selected_mode = window_mode.strip().lower()
    if selected_mode == "local":
        near_local_ms = near_time_ms - near_time_ms[0]
        far_local_ms = far_time_ms - far_time_ms[0]
        max_duration_ms = float(max(near_local_ms[-1], far_local_ms[-1]))
        common_time_ms = np.arange(0.0, max_duration_ms + 0.5 * dt_ms, dt_ms)
        cap1 = np.interp(common_time_ms, near_local_ms, near_cap, left=0.0, right=0.0)
        cap2 = np.interp(common_time_ms, far_local_ms, far_cap, left=0.0, right=0.0)
    elif selected_mode == "global":
        global_start = near_start if common_start is None else common_start
        global_end = far_end if common_end is None else common_end
        common_mask = (time_ms >= global_start) & (time_ms <= global_end)
        if common_mask.sum() < 2:
            raise ValueError("Common global window is too short. Check common_start/common_end.")
        common_time_abs_ms = time_ms[common_mask]
        common_time_ms = common_time_abs_ms - common_time_abs_ms[0]
        cap1 = np.zeros_like(common_time_ms)
        cap2 = np.zeros_like(common_time_ms)
        near_common_mask = (common_time_abs_ms >= near_start) & (common_time_abs_ms <= near_end)
        far_common_mask = (common_time_abs_ms >= far_start) & (common_time_abs_ms <= far_end)
        cap1[near_common_mask] = cap_raw[(time_ms >= near_start) & (time_ms <= near_end)]
        cap2[far_common_mask] = cap_raw[(time_ms >= far_start) & (time_ms <= far_end)]
    else:
        raise ValueError("window_mode must be either 'local' or 'global'.")

    fs_hz = 1000.0 / dt_ms
    return common_time_ms, cap1, cap2, fs_hz
