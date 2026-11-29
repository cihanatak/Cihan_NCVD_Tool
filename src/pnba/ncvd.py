from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import nnls


@dataclass
class NCVDResult:
    velocity_m_s: np.ndarray
    density: np.ndarray
    density_raw: np.ndarray
    kernel: np.ndarray
    method: str
    cap_near_raw: np.ndarray
    cap_far_raw: np.ndarray
    cap_near_processed: np.ndarray
    cap_far_processed: np.ndarray
    fs_hz: float
    distance_m: float
    onset_shift_samples: int


def _baseline_detrend(x: np.ndarray, fs_hz: float, win_s: float = 0.02) -> np.ndarray:
    n = max(1, int(win_s * fs_hz))
    kernel_size = 2 * n + 1
    max_kernel = len(x) if len(x) % 2 == 1 else max(1, len(x) - 1)
    kernel_size = min(kernel_size, max_kernel)
    x_med = signal.medfilt(x, kernel_size=kernel_size)
    return signal.detrend(x - x_med, type="linear")


def _first_active_index(raw: np.ndarray, frac: float = 0.02) -> int:
    peak = float(np.max(np.abs(raw)))
    if peak <= 0:
        return 0
    active = np.where(np.abs(raw) >= frac * peak)[0]
    return int(active[0]) if len(active) else 0


def _align_onset(
    x: np.ndarray,
    fs_hz: float,
    thresh_std: float = 3.0,
    pre_smooth_ms: float = 0.5,
    min_index: int = 0,
) -> tuple[np.ndarray, int]:
    k = max(1, int(pre_smooth_ms * 1e-3 * fs_hz))
    if k > 1:
        x = signal.convolve(x, np.ones(k) / k, mode="same")

    dx = np.gradient(x)
    search_start = max(0, min(int(min_index), len(dx) - 1))
    base_n = max(10, int(0.01 * len(dx)))
    base_end = min(len(dx), max(base_n, search_start))
    s = np.std(dx[:base_end]) + 1e-12
    above = np.where(dx[search_start:] > thresh_std * s)[0]
    idx = int(search_start + above[0]) if len(above) else int(search_start + np.argmax(np.abs(x[search_start:])))
    return np.roll(x, -idx), idx


def _toeplitz_conv_matrix(y: np.ndarray, k_len: int) -> np.ndarray:
    n = len(y)
    a = np.zeros((n + k_len - 1, k_len))
    for i in range(k_len):
        a[:, i] = np.r_[np.zeros(i), y, np.zeros(k_len - 1 - i)]
    return a


def estimate_latency_kernel_nnls(
    cap_near: np.ndarray,
    cap_far: np.ndarray,
    fs_hz: float,
    k_len_ms: float = 8.0,
    l2: float = 1e-3,
) -> np.ndarray:
    if len(cap_near) != len(cap_far):
        raise ValueError("cap_near and cap_far must have the same length.")

    k_len = max(4, int(round(k_len_ms * 1e-3 * fs_hz)))
    a = _toeplitz_conv_matrix(cap_near, k_len)
    u = np.r_[cap_far, np.zeros(k_len - 1)]

    reg = np.sqrt(l2) * np.eye(k_len)
    a_aug = np.vstack([a, reg])
    u_aug = np.r_[u, np.zeros(k_len)]

    k_hat, _ = nnls(a_aug, u_aug)
    total = float(k_hat.sum())
    return k_hat / total if total > 0 else k_hat


def estimate_latency_kernel_fft(
    cap_near: np.ndarray,
    cap_far: np.ndarray,
    fs_hz: float,
    k_len_ms: float = 8.0,
    reg: float = 1e-3,
) -> np.ndarray:
    if len(cap_near) != len(cap_far):
        raise ValueError("cap_near and cap_far must have the same length.")

    k_len = max(4, int(round(k_len_ms * 1e-3 * fs_hz)))
    n_conv = len(cap_near) + k_len - 1
    n_fft = 1 << int(np.ceil(np.log2(max(8, n_conv))))

    y = np.fft.rfft(cap_near, n=n_fft)
    u = np.fft.rfft(cap_far, n=n_fft)
    denom = (np.abs(y) ** 2) + reg * np.max(np.abs(y) ** 2)
    k_freq = np.conj(y) * u / np.maximum(denom, 1e-12)
    k_time = np.fft.irfft(k_freq, n=n_fft)[:k_len]
    k_time = np.maximum(k_time, 0.0)
    total = float(k_time.sum())
    return k_time / total if total > 0 else k_time


def latency_to_velocity_distribution(
    kernel: np.ndarray,
    fs_hz: float,
    distance_m: float,
    v_min: float = 1.0,
    v_max: float = 150.0,
    n_bins: int = 100,
    sigma_bins: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    dt = 1.0 / fs_hz
    taus = np.arange(1, len(kernel)) * dt
    weights = kernel[1:]

    velocities = distance_m / np.maximum(taus, 1e-12)
    mask = (velocities >= v_min) & (velocities <= v_max)
    velocities = velocities[mask]
    weights = weights[mask]

    if weights.sum() <= 0:
        centers = np.linspace(v_min, v_max, n_bins)
        return centers, np.zeros_like(centers)

    weights = weights / weights.sum()
    hist, edges = np.histogram(
        velocities,
        bins=n_bins,
        range=(v_min, v_max),
        weights=weights,
        density=False,
    )
    density = hist.astype(float)

    if sigma_bins > 0:
        density = gaussian_filter1d(density, sigma=sigma_bins)

    total = float(density.sum())
    if total > 0:
        density /= total

    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, density


def compute_ncvd_from_two_caps(
    cap_near: np.ndarray,
    cap_far: np.ndarray,
    fs_hz: float,
    distance_m: float,
    preprocess: bool = True,
    align: bool = True,
    k_len_ms: float = 8.0,
    l2: float = 1e-3,
    method: str = "nnls",
    v_min: float = 1.0,
    v_max: float = 150.0,
    n_bins: int = 100,
    sigma_bins: float = 0.0,
) -> NCVDResult:
    near_raw = np.asarray(cap_near, dtype=float)
    far_raw = np.asarray(cap_far, dtype=float)
    if len(near_raw) != len(far_raw):
        raise ValueError("cap_near and cap_far must have the same length.")

    near = near_raw.copy()
    far = far_raw.copy()

    if preprocess:
        near = _baseline_detrend(near, fs_hz)
        far = _baseline_detrend(far, fs_hz)

    onset_shift_samples = 0
    if align:
        near_start = _first_active_index(near_raw)
        far_start = _first_active_index(far_raw)
        near, near_idx = _align_onset(near, fs_hz, min_index=near_start)
        far, far_idx = _align_onset(far, fs_hz, min_index=far_start)
        onset_shift_samples = far_idx - near_idx
        far = np.roll(far, -onset_shift_samples)

    selected_method = method.strip().lower()
    if selected_method == "nnls":
        kernel = estimate_latency_kernel_nnls(near, far, fs_hz, k_len_ms=k_len_ms, l2=l2)
    elif selected_method == "fft":
        kernel = estimate_latency_kernel_fft(near, far, fs_hz, k_len_ms=k_len_ms, reg=l2)
    else:
        raise ValueError("method must be either 'nnls' or 'fft'.")

    velocity_m_s, density_raw = latency_to_velocity_distribution(
        kernel,
        fs_hz,
        distance_m,
        v_min=v_min,
        v_max=v_max,
        n_bins=n_bins,
        sigma_bins=0.0,
    )
    _, density = latency_to_velocity_distribution(
        kernel,
        fs_hz,
        distance_m,
        v_min=v_min,
        v_max=v_max,
        n_bins=n_bins,
        sigma_bins=sigma_bins,
    )

    return NCVDResult(
        velocity_m_s=velocity_m_s,
        density=density,
        density_raw=density_raw,
        kernel=kernel,
        method=selected_method,
        cap_near_raw=near_raw,
        cap_far_raw=far_raw,
        cap_near_processed=near,
        cap_far_processed=far,
        fs_hz=fs_hz,
        distance_m=distance_m,
        onset_shift_samples=onset_shift_samples,
    )
