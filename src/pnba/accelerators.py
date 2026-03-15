from __future__ import annotations

import importlib.util

import numpy as np

from .hh import build_recording_template, generate_hh_waveform


def _cupy_available() -> bool:
    return importlib.util.find_spec("cupy") is not None


def available_backends() -> dict[str, bool]:
    return {
        "cpu": True,
        "gpu_cupy": _cupy_available(),
    }


def synchronize_backend(backend: str) -> None:
    if backend != "gpu_cupy":
        return
    if not _cupy_available():
        raise RuntimeError("CuPy is not available in the current Python environment.")
    import cupy as cp

    cp.cuda.Stream.null.synchronize()


def estimate_latency_kernel_fft_backend(
    cap_near: np.ndarray,
    cap_far: np.ndarray,
    fs_hz: float,
    k_len_ms: float = 8.0,
    reg: float = 1e-3,
    backend: str = "cpu",
) -> np.ndarray:
    if len(cap_near) != len(cap_far):
        raise ValueError("cap_near and cap_far must have the same length.")

    selected_backend = backend.strip().lower()
    if selected_backend not in {"cpu", "gpu_cupy"}:
        raise ValueError("backend must be 'cpu' or 'gpu_cupy'.")

    k_len = max(4, int(round(k_len_ms * 1e-3 * fs_hz)))
    n_conv = len(cap_near) + k_len - 1
    n_fft = 1 << int(np.ceil(np.log2(max(8, n_conv))))

    if selected_backend == "cpu":
        y = np.fft.rfft(np.asarray(cap_near, dtype=float), n=n_fft)
        u = np.fft.rfft(np.asarray(cap_far, dtype=float), n=n_fft)
        denom = (np.abs(y) ** 2) + reg * np.max(np.abs(y) ** 2)
        k_freq = np.conj(y) * u / np.maximum(denom, 1e-12)
        k_time = np.fft.irfft(k_freq, n=n_fft)[:k_len]
        k_time = np.maximum(k_time, 0.0)
        total = float(k_time.sum())
        return k_time / total if total > 0 else k_time

    if not _cupy_available():
        raise RuntimeError("CuPy is not available in the current Python environment.")

    import cupy as cp

    cap_near_gpu = cp.asarray(np.asarray(cap_near, dtype=float))
    cap_far_gpu = cp.asarray(np.asarray(cap_far, dtype=float))
    y = cp.fft.rfft(cap_near_gpu, n=n_fft)
    u = cp.fft.rfft(cap_far_gpu, n=n_fft)
    denom = (cp.abs(y) ** 2) + reg * cp.max(cp.abs(y) ** 2)
    k_freq = cp.conj(y) * u / cp.maximum(denom, 1e-12)
    k_time = cp.fft.irfft(k_freq, n=n_fft)[:k_len]
    k_time = cp.maximum(k_time, 0.0)
    total = float(cp.asnumpy(k_time.sum()))
    k_host = cp.asnumpy(k_time)
    return k_host / total if total > 0 else k_host


def _sample_template_on_time_grid(fs_hz: float, template_mode: str) -> np.ndarray:
    waveform = generate_hh_waveform()
    template = build_recording_template(base_waveform=waveform, mode=template_mode)
    dt_ms = 1000.0 / fs_hz
    template_time_ms = np.arange(0.0, float(template.time_ms[-1]) + dt_ms, dt_ms)
    template_amp = np.interp(template_time_ms, template.time_ms, template.amplitude, left=0.0, right=0.0)
    return template_amp.astype(float)


def _delay_histogram_cpu(delay_samples: np.ndarray, amplitudes: np.ndarray, length: int) -> np.ndarray:
    idx0 = np.floor(delay_samples).astype(np.int64)
    frac = delay_samples - idx0
    idx1 = idx0 + 1

    hist = np.bincount(
        idx0[(idx0 >= 0) & (idx0 < length)],
        weights=(amplitudes * (1.0 - frac))[(idx0 >= 0) & (idx0 < length)],
        minlength=length,
    ).astype(float)
    hist += np.bincount(
        idx1[(idx1 >= 0) & (idx1 < length)],
        weights=(amplitudes * frac)[(idx1 >= 0) & (idx1 < length)],
        minlength=length,
    ).astype(float)
    return hist


def _delay_histogram_gpu(delay_samples: np.ndarray, amplitudes: np.ndarray, length: int) -> np.ndarray:
    if not _cupy_available():
        raise RuntimeError("CuPy is not available in the current Python environment.")

    import cupy as cp

    delay_gpu = cp.asarray(delay_samples, dtype=cp.float32)
    amp_gpu = cp.asarray(amplitudes, dtype=cp.float32)

    idx0 = cp.floor(delay_gpu).astype(cp.int64)
    frac = delay_gpu - idx0
    idx1 = idx0 + 1

    hist = cp.zeros(length, dtype=cp.float32)
    mask0 = (idx0 >= 0) & (idx0 < length)
    mask1 = (idx1 >= 0) & (idx1 < length)
    cp.add.at(hist, idx0[mask0], (amp_gpu * (1.0 - frac))[mask0])
    cp.add.at(hist, idx1[mask1], (amp_gpu * frac)[mask1])
    return cp.asnumpy(hist).astype(float)


def synthesize_cap_from_delay_histogram(
    delays_ms: np.ndarray,
    amplitudes: np.ndarray,
    fs_hz: float,
    duration_ms: float,
    template_mode: str = "thesis_bap",
    backend: str = "cpu_binned",
) -> tuple[np.ndarray, np.ndarray]:
    dt_ms = 1000.0 / fs_hz
    time_ms = np.arange(0.0, duration_ms, dt_ms)
    template_amp = _sample_template_on_time_grid(fs_hz=fs_hz, template_mode=template_mode)
    delay_samples = np.asarray(delays_ms, dtype=float) / dt_ms
    amplitudes = np.asarray(amplitudes, dtype=float)

    selected_backend = backend.strip().lower()
    if selected_backend == "cpu_binned":
        delay_hist = _delay_histogram_cpu(delay_samples, amplitudes, len(time_ms))
        cap = np.convolve(delay_hist, template_amp, mode="full")[: len(time_ms)]
        return time_ms, cap

    if selected_backend == "gpu_cupy":
        if not _cupy_available():
            raise RuntimeError("CuPy is not available in the current Python environment.")

        import cupy as cp

        delay_hist = _delay_histogram_gpu(delay_samples, amplitudes, len(time_ms))
        hist_gpu = cp.asarray(delay_hist, dtype=cp.float32)
        template_gpu = cp.asarray(template_amp, dtype=cp.float32)
        n_conv = len(delay_hist) + len(template_amp) - 1
        n_fft = 1 << int(np.ceil(np.log2(max(8, n_conv))))
        cap_gpu = cp.fft.irfft(cp.fft.rfft(hist_gpu, n=n_fft) * cp.fft.rfft(template_gpu, n=n_fft), n=n_fft)[: len(time_ms)]
        synchronize_backend("gpu_cupy")
        return time_ms, cp.asnumpy(cap_gpu).astype(float)

    raise ValueError("backend must be 'cpu_binned' or 'gpu_cupy'.")
