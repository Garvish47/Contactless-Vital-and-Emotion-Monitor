"""EEG signal processing: pure functions, no state, no clock.

Pipeline per channel and epoch (default 2 s at 256 Hz):

    raw uV -> remove mean -> mains notch (50 Hz) -> high-pass 0.5 Hz
           -> Welch PSD (1 s segments, 50 % overlap) -> band powers

Bands (Hz): delta 1-4, theta 4-8, alpha 8-13, beta 13-30, high 30-45.

Features
--------
* arousal index = ln(beta / alpha), with powers averaged over usable channels.
  Cortical activation suppresses alpha and raises beta, so the index rises with
  arousal. It is meaningless in absolute terms and is only ever used as a
  z-score against the same person's baseline in the same session.
* alpha asymmetry = ln(alpha_right) - ln(alpha_left) on the frontal pair.
  Logged for analysis only; consumer dry electrodes make it too unreliable to
  fuse (docs/eeg_module.md §1).
* EMG ratio = power 30-45 Hz / power 1-45 Hz. Muscle (talking, jaw clench,
  frowning) is broadband and dominates the top band; cortical EEG does not.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos, welch

BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "high": (30.0, 45.0),
}
_EPS = 1e-12


@dataclass(frozen=True)
class ChannelStats:
    sd_uv: float                    # after cleaning
    rms_uv: float
    ptp_uv: float                   # peak-to-peak, broadband
    lf_ptp_uv: float                # peak-to-peak below 8 Hz: blinks live here, muscle does not
    bands: dict[str, float]         # uV^2 per band
    emg_ratio: float


def clean(x: np.ndarray, fs: float, mains_hz: float | None = 50.0) -> np.ndarray:
    """Remove DC and mains, high-pass at 0.5 Hz. Returns a new array."""
    y = np.asarray(x, dtype=np.float64) - float(np.mean(x))
    if mains_hz and mains_hz < fs / 2 - 1:
        b, a = iirnotch(mains_hz, Q=30.0, fs=fs)
        y = sosfiltfilt(tf2sos(b, a), y)
    sos = butter(2, 0.5, btype="highpass", fs=fs, output="sos")
    return sosfiltfilt(sos, y)


def band_powers(x: np.ndarray, fs: float) -> dict[str, float]:
    nper = int(min(len(x), round(fs)))
    f, p = welch(x, fs=fs, nperseg=nper, noverlap=nper // 2)
    df = f[1] - f[0] if len(f) > 1 else 1.0
    return {name: float(p[(f >= lo) & (f < hi)].sum() * df) for name, (lo, hi) in BANDS.items()}


def channel_stats(x: np.ndarray, fs: float, mains_hz: float | None = 50.0) -> ChannelStats:
    y = clean(x, fs, mains_hz)
    bp = band_powers(y, fs)
    lf = sosfiltfilt(butter(4, 8.0, btype="lowpass", fs=fs, output="sos"), y)
    total = sum(bp.values())
    return ChannelStats(
        sd_uv=float(np.std(y)),
        rms_uv=float(np.sqrt(np.mean(y * y))),
        ptp_uv=float(np.ptp(y)),
        lf_ptp_uv=float(np.ptp(lf)),
        bands=bp,
        emg_ratio=float(bp["high"] / (total + _EPS)),
    )


def arousal_index(stats: list[ChannelStats]) -> float | None:
    """ln(beta / alpha) of the channel-mean band powers; None with no channels."""
    if not stats:
        return None
    alpha = float(np.mean([s.bands["alpha"] for s in stats]))
    beta = float(np.mean([s.bands["beta"] for s in stats]))
    return float(np.log((beta + _EPS) / (alpha + _EPS)))


def alpha_asymmetry(left: ChannelStats | None, right: ChannelStats | None) -> float | None:
    if left is None or right is None:
        return None
    return float(np.log(right.bands["alpha"] + _EPS) - np.log(left.bands["alpha"] + _EPS))


def mean_bands(stats: list[ChannelStats]) -> dict[str, float]:
    if not stats:
        return {}
    return {b: float(np.mean([s.bands[b] for s in stats])) for b in BANDS}
