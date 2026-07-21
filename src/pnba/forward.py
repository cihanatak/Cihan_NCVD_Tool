from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from .accelerators import synthesize_cap_from_delay_histogram
from .bundle import BundleModel
from .hh import generate_hh_waveform, sample_sfap_template


@dataclass
class SimulatedCAPPair:
    time_ms: np.ndarray
    cap_near: np.ndarray
    cap_far: np.ndarray
    near_distance_cm: float
    far_distance_cm: float

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "time": self.time_ms,
                "cap1": self.cap_near,
                "cap2": self.cap_far,
            }
        )

    def save_csv(self, path: str) -> None:
        self.to_dataframe().to_csv(path, index=False)

    @staticmethod
    def _active_window_indices(signal_a: np.ndarray, signal_b: np.ndarray) -> np.ndarray:
        max_amp = max(
            float(np.max(np.abs(signal_a))),
            float(np.max(np.abs(signal_b))),
            1e-12,
        )
        threshold = 0.01 * max_amp
        return np.where((np.abs(signal_a) > threshold) | (np.abs(signal_b) > threshold))[0]

    @staticmethod
    def _estimate_onset_ms(time_ms: np.ndarray, signal: np.ndarray) -> float:
        threshold = 0.05 * max(float(np.max(np.abs(signal))), 1e-12)
        active = np.where(np.abs(signal) > threshold)[0]
        return float(time_ms[active[0]]) if len(active) else float(time_ms[0])

    def save_plot(self, path: str) -> None:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(self.time_ms, self.cap_near, label=f"CAP1 ({self.near_distance_cm:.1f} cm)")
        ax.plot(self.time_ms, self.cap_far, label=f"CAP2 ({self.far_distance_cm:.1f} cm)")
        ax.axhline(0.0, color="black", linewidth=1, alpha=0.35)
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Amplitude (a.u.)")
        ax.set_title("Simulated CAP Pair from the Same Bundle")
        ax.legend()
        ax.grid(True, alpha=0.3)
        active = self._active_window_indices(self.cap_near, self.cap_far)
        if len(active):
            right = min(len(self.time_ms) - 1, int(active[-1] + 0.05 * len(self.time_ms)))
            ax.set_xlim(float(self.time_ms[0]), float(self.time_ms[right]))
        fig.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)

    def save_aligned_plot(self, path: str) -> None:
        near_onset_ms = self._estimate_onset_ms(self.time_ms, self.cap_near)
        far_onset_ms = self._estimate_onset_ms(self.time_ms, self.cap_far)

        aligned_near_t = self.time_ms - near_onset_ms
        aligned_far_t = self.time_ms - far_onset_ms

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(aligned_near_t, self.cap_near, label=f"CAP1 aligned onset ({self.near_distance_cm:.1f} cm)")
        ax.plot(aligned_far_t, self.cap_far, label=f"CAP2 aligned onset ({self.far_distance_cm:.1f} cm)")
        ax.axhline(0.0, color="black", linewidth=1, alpha=0.35)
        ax.set_xlabel("Time relative to onset (ms)")
        ax.set_ylabel("Amplitude (a.u.)")
        ax.set_title("Shape Comparison of CAP1 and CAP2 After Onset Alignment")
        ax.legend()
        ax.grid(True, alpha=0.3)

        active = self._active_window_indices(self.cap_near, self.cap_far)
        if len(active):
            left_idx = max(0, int(active[0] - 0.03 * len(self.time_ms)))
            right_idx = min(len(self.time_ms) - 1, int(active[-1] + 0.05 * len(self.time_ms)))
            left = min(float(aligned_near_t[left_idx]), float(aligned_far_t[left_idx]))
            right = max(float(aligned_near_t[right_idx]), float(aligned_far_t[right_idx]))
            ax.set_xlim(left, right)

        fig.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)


def _single_fiber_template(
    t_ms: np.ndarray,
    delay_ms: float,
    amplitude: float,
    base_waveform=None,
    template_mode: str = "thesis_bap",
) -> np.ndarray:
    support = t_ms - delay_ms
    return amplitude * sample_sfap_template(
        support,
        base_waveform=base_waveform,
        mode=template_mode,
    )


def simulate_cap_at_distance(
    bundle: BundleModel,
    distance_cm: float,
    fs_hz: float = 50_000.0,
    duration_ms: float | None = None,
    onset_offset_ms: float = 0.6,
    template_mode: str = "thesis_bap",
    recording_sigma_ms: float = 0.08,
    backend: str = "cpu_direct",
) -> tuple[np.ndarray, np.ndarray]:
    velocities = np.asarray([fiber.velocity_m_s for fiber in bundle.fibers], dtype=float)
    amplitudes = np.asarray([fiber.amplitude_weight for fiber in bundle.fibers], dtype=float)

    distance_m = distance_cm / 100.0
    delays_ms = onset_offset_ms + (distance_m / velocities) * 1000.0

    if duration_ms is None:
        duration_ms = float(np.max(delays_ms) + 6.0)

    selected_backend = backend.strip().lower()
    if selected_backend == "cpu_direct":
        dt_ms = 1000.0 / fs_hz
        time_ms = np.arange(0.0, duration_ms, dt_ms)
        cap = np.zeros_like(time_ms)
        base_waveform = generate_hh_waveform()

        for delay_ms, amplitude in zip(delays_ms, amplitudes):
            cap += _single_fiber_template(
                time_ms,
                delay_ms=float(delay_ms),
                amplitude=float(amplitude),
                base_waveform=base_waveform,
                template_mode=template_mode,
            )
    else:
        time_ms, cap = synthesize_cap_from_delay_histogram(
            delays_ms=delays_ms,
            amplitudes=amplitudes,
            fs_hz=fs_hz,
            duration_ms=duration_ms,
            template_mode=template_mode,
            backend=selected_backend,
        )

    # Recording electrodes and volume conductor effects smooth the summed CAP.
    if recording_sigma_ms > 0:
        sigma_samples = recording_sigma_ms * fs_hz / 1000.0
        cap = gaussian_filter1d(cap, sigma=sigma_samples)

    return time_ms, cap


def simulate_cap_pair(
    bundle: BundleModel,
    near_distance_cm: float,
    far_distance_cm: float,
    fs_hz: float = 50_000.0,
    duration_ms: float | None = None,
    onset_offset_ms: float = 0.6,
    template_mode: str = "thesis_bap",
    recording_sigma_ms: float = 0.08,
    backend: str = "cpu_direct",
    normalize_pair: bool = True,
) -> SimulatedCAPPair:
    velocities = np.asarray([fiber.velocity_m_s for fiber in bundle.fibers], dtype=float)
    max_delay_ms = onset_offset_ms + max(near_distance_cm, far_distance_cm) / 100.0 / np.min(velocities) * 1000.0
    total_duration_ms = duration_ms if duration_ms is not None else float(max_delay_ms + 6.0)

    time_ms, cap_near = simulate_cap_at_distance(
        bundle,
        near_distance_cm,
        fs_hz=fs_hz,
        duration_ms=total_duration_ms,
        onset_offset_ms=onset_offset_ms,
        template_mode=template_mode,
        recording_sigma_ms=recording_sigma_ms,
        backend=backend,
    )
    _, cap_far = simulate_cap_at_distance(
        bundle,
        far_distance_cm,
        fs_hz=fs_hz,
        duration_ms=total_duration_ms,
        onset_offset_ms=onset_offset_ms,
        template_mode=template_mode,
        recording_sigma_ms=recording_sigma_ms,
        backend=backend,
    )

    if normalize_pair:
        shared_scale = max(np.max(np.abs(cap_near)), np.max(np.abs(cap_far)), 1e-12)
        cap_near = cap_near / shared_scale
        cap_far = cap_far / shared_scale
    return SimulatedCAPPair(
        time_ms=time_ms,
        cap_near=cap_near,
        cap_far=cap_far,
        near_distance_cm=near_distance_cm,
        far_distance_cm=far_distance_cm,
    )
