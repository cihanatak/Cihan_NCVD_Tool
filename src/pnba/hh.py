from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class HHWaveform:
    time_ms: np.ndarray
    membrane_v_mV: np.ndarray
    sfap: np.ndarray


@dataclass(frozen=True)
class RecordingTemplate:
    time_ms: np.ndarray
    amplitude: np.ndarray


def _alpha_n(v: float) -> float:
    x = v + 55.0
    if abs(x) < 1e-9:
        return 0.1
    return 0.01 * x / (1.0 - np.exp(-x / 10.0))


def _beta_n(v: float) -> float:
    return 0.125 * np.exp(-(v + 65.0) / 80.0)


def _alpha_m(v: float) -> float:
    x = v + 40.0
    if abs(x) < 1e-9:
        return 1.0
    return 0.1 * x / (1.0 - np.exp(-x / 10.0))


def _beta_m(v: float) -> float:
    return 4.0 * np.exp(-(v + 65.0) / 18.0)


def _alpha_h(v: float) -> float:
    return 0.07 * np.exp(-(v + 65.0) / 20.0)


def _beta_h(v: float) -> float:
    return 1.0 / (1.0 + np.exp(-(v + 35.0) / 10.0))


def _steady_state_gates(v: float) -> tuple[float, float, float]:
    m = _alpha_m(v) / (_alpha_m(v) + _beta_m(v))
    h = _alpha_h(v) / (_alpha_h(v) + _beta_h(v))
    n = _alpha_n(v) / (_alpha_n(v) + _beta_n(v))
    return m, h, n


@lru_cache(maxsize=16)
def generate_hh_waveform(
    duration_ms: float = 12.0,
    dt_ms: float = 0.01,
    pulse_start_ms: float = 0.5,
    pulse_end_ms: float = 1.0,
    pulse_amplitude_uA_cm2: float = 20.0,
) -> HHWaveform:
    """Generate a classical Hodgkin-Huxley action potential waveform.

    Returns both membrane voltage and a derivative-based extracellular-like SFAP
    template that can be used in the CAP forward model.
    """

    c_m = 1.0
    g_na = 120.0
    g_k = 36.0
    g_l = 0.3
    e_na = 50.0
    e_k = -77.0
    e_l = -54.387
    v_rest = -65.0

    def stimulus(t_ms: float) -> float:
        return pulse_amplitude_uA_cm2 if pulse_start_ms <= t_ms <= pulse_end_ms else 0.0

    def rhs(t_ms: float, y: np.ndarray) -> np.ndarray:
        v, m, h, n = y
        i_na = g_na * (m**3) * h * (v - e_na)
        i_k = g_k * (n**4) * (v - e_k)
        i_l = g_l * (v - e_l)
        dv = (stimulus(t_ms) - i_na - i_k - i_l) / c_m
        dm = _alpha_m(v) * (1.0 - m) - _beta_m(v) * m
        dh = _alpha_h(v) * (1.0 - h) - _beta_h(v) * h
        dn = _alpha_n(v) * (1.0 - n) - _beta_n(v) * n
        return np.array([dv, dm, dh, dn], dtype=float)

    m0, h0, n0 = _steady_state_gates(v_rest)
    y0 = np.array([v_rest, m0, h0, n0], dtype=float)
    t_eval = np.arange(0.0, duration_ms + dt_ms, dt_ms)

    sol = solve_ivp(
        rhs,
        t_span=(0.0, duration_ms),
        y0=y0,
        t_eval=t_eval,
        method="RK45",
        rtol=1e-6,
        atol=1e-8,
    )
    if not sol.success:
        raise RuntimeError(f"Hodgkin-Huxley solver failed: {sol.message}")

    time_ms = sol.t
    v_mV = sol.y[0]

    # A differential recording is approximated here by the temporal derivative
    # of the membrane spike, which yields a biphasic extracellular-like template.
    sfap = -np.gradient(v_mV, time_ms)
    if np.max(np.abs(sfap)) > 0:
        sfap = sfap / np.max(np.abs(sfap))

    onset_candidates = np.where(np.abs(sfap) > 0.01 * np.max(np.abs(sfap)))[0]
    onset_idx = int(onset_candidates[0]) if len(onset_candidates) else 0
    causal_time_ms = time_ms - time_ms[onset_idx]
    return HHWaveform(time_ms=causal_time_ms, membrane_v_mV=v_mV, sfap=sfap)


def build_recording_template(
    base_waveform: HHWaveform | None = None,
    mode: str = "thesis_bap",
    recovery_delay_ms: float = 0.26,
    recovery_scale: float = 0.32,
) -> RecordingTemplate:
    waveform = base_waveform or generate_hh_waveform()

    if mode == "full_sfap":
        amplitude = waveform.sfap.copy()
        scale = np.max(np.abs(amplitude))
        if scale > 0:
            amplitude = amplitude / scale
        return RecordingTemplate(time_ms=waveform.time_ms, amplitude=amplitude)

    if mode != "thesis_bap":
        raise ValueError(f"Unsupported recording template mode: {mode}")

    dominant_lobe = np.maximum(-waveform.sfap, 0.0)
    dominant_scale = np.max(np.abs(dominant_lobe))
    if dominant_scale > 0:
        dominant_lobe = dominant_lobe / dominant_scale

    dt_ms = float(np.median(np.diff(waveform.time_ms)))
    recovery_shift = max(1, int(round(recovery_delay_ms / max(dt_ms, 1e-9))))
    recovery = np.roll(dominant_lobe, recovery_shift)
    recovery[:recovery_shift] = 0.0

    # A stronger delayed recovery term keeps the far-distance CAP from
    # developing an unrealistically positive late tail after dispersion.
    template = dominant_lobe - recovery_scale * recovery
    peak_idx = int(np.argmax(template))
    aligned_time_ms = waveform.time_ms - waveform.time_ms[peak_idx]
    causal_mask = aligned_time_ms >= 0.0
    amplitude = template[causal_mask]

    scale = np.max(np.abs(amplitude))
    if scale > 0:
        amplitude = amplitude / scale
    return RecordingTemplate(time_ms=aligned_time_ms[causal_mask], amplitude=amplitude)


def sample_sfap_template(
    support_ms: np.ndarray,
    base_waveform: HHWaveform | None = None,
    mode: str = "thesis_bap",
) -> np.ndarray:
    template = build_recording_template(base_waveform=base_waveform, mode=mode)
    return np.interp(support_ms, template.time_ms, template.amplitude, left=0.0, right=0.0)
