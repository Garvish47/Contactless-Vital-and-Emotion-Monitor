"""Our own radar HR/BR estimator, run on raw chest phase.

Pipeline (docs/radar_module.md §DSP):

    wrapped phase -> unwrap -> linear detrend
        -> BR:  band-pass 0.15-0.5 Hz -> Welch -> dominant peak
        -> HR:  band-pass 1.0-2.5 Hz -> Welch -> mask breathing harmonics
                -> dominant remaining peak

Why the harmonic mask: breathing moves the chest ~10x more than the heartbeat,
and breathing is not a pure sine, so its 4th-10th harmonics land inside the
HR band with more power than the heart line. Once BR is known those bins are
known too, so they are removed before the HR peak is picked. The cost is a
blind spot: an HR sitting within `HARMONIC_HALF_WIDTH_HZ` of a breathing
harmonic is masked along with it. The module's own HR is the shown value
(decided 2026-11-29), so this blind spot only affects the comparison column.

SNR is peak power over mean in-band power, the same definition rppg.py uses,
so the two quality numbers read the same way.

Pure functions: no clock, no state, no config singleton.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, detrend, sosfiltfilt, welch

HARMONIC_HALF_WIDTH_HZ = 0.04
MAX_HARMONIC = 12
MIN_SECONDS = 4.0          # below this there is not one full breath at 9/min; return nothing
NFFT = 4096


@dataclass(frozen=True)
class DspResult:
    hr_bpm: float | None
    br_bpm: float | None
    hr_snr: float
    br_snr: float
    seconds: float          # length of phase the estimate used


def _bandpass(x: np.ndarray, fs: float, band: tuple[float, float]) -> np.ndarray:
    nyq = fs / 2.0
    lo, hi = max(band[0] / nyq, 1e-4), min(band[1] / nyq, 0.99)
    sos = butter(3, [lo, hi], btype="band", output="sos")
    return sosfiltfilt(sos, x)


def _spectrum(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    # One segment over the whole window: frequency resolution is what BR at
    # 9/min needs, and the window is already short (~20 s).
    return welch(x, fs=fs, nperseg=len(x), nfft=max(NFFT, len(x)))


def _peak(f: np.ndarray, p: np.ndarray, keep: np.ndarray) -> tuple[float | None, float]:
    if not keep.any():
        return None, 0.0
    fk, pk = f[keep], p[keep]
    i = int(np.argmax(pk))
    snr = float(pk[i] / (np.mean(pk) + 1e-20))
    return float(fk[i]), snr


def estimate(
    phase: np.ndarray,
    fs: float,
    hr_band_hz: tuple[float, float] = (1.0, 2.5),
    br_band_hz: tuple[float, float] = (0.15, 0.5),
) -> DspResult:
    """HR and BR from one contiguous window of wrapped phase sampled at `fs` Hz."""
    x = np.asarray(phase, dtype=np.float64)
    seconds = len(x) / fs if fs > 0 else 0.0
    if seconds < MIN_SECONDS:
        return DspResult(None, None, 0.0, 0.0, seconds)

    x = detrend(np.unwrap(x), type="linear")

    # Breathing first: its frequency defines the harmonics to remove from HR.
    f, p = _spectrum(_bandpass(x, fs, br_band_hz), fs)
    br_hz, br_snr = _peak(f, p, (f >= br_band_hz[0]) & (f <= br_band_hz[1]))

    f, p = _spectrum(_bandpass(x, fs, hr_band_hz), fs)
    keep = (f >= hr_band_hz[0]) & (f <= hr_band_hz[1])
    if br_hz is not None:
        for k in range(2, MAX_HARMONIC + 1):
            keep &= np.abs(f - k * br_hz) > HARMONIC_HALF_WIDTH_HZ
    hr_hz, hr_snr = _peak(f, p, keep)

    return DspResult(
        hr_bpm=None if hr_hz is None else 60.0 * hr_hz,
        br_bpm=None if br_hz is None else 60.0 * br_hz,
        hr_snr=hr_snr,
        br_snr=br_snr,
        seconds=seconds,
    )
