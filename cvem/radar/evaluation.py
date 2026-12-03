"""Score our radar DSP against the dataset's reference sensors (Phase 4).

Per recording, 20 s windows every 10 s (the live window length):

    radar phase  -> cvem.radar.dsp.estimate      -> HR, BR, SNR
    chest ECG    -> R-peaks (median beat interval) -> reference HR
    chest accel  -> breathing-band spectral peak  -> reference BR

Reference HR is used only where two independent ECG estimates (R-peak
intervals and the spectrum of the squared, band-passed ECG) agree within
REF_AGREE_BPM; otherwise that window has no HR reference. Reference BR is
derived from the accelerometer, not a counted breath, and is skipped for any
window overlapping the recording's breath-hold.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt, welch

from cvem.radar import dsp
from cvem.radar.replay import Recording, extract_phase

WINDOW_S = 20.0
STEP_S = 10.0
REF_AGREE_BPM = 5.0
BR_BAND_HZ = (0.1, 0.7)


def ecg_hr_bpm(t: np.ndarray, mv: np.ndarray, a: float, b: float) -> float | None:
    """Reference HR over [a, b), or None if the two ECG estimates disagree."""
    m = (t >= a) & (t < b)
    if m.sum() < 5 * 128:
        return None
    x, tt = mv[m] - np.median(mv[m]), t[m]
    fs = 1.0 / np.median(np.diff(tt))
    if abs(x.min()) > abs(x.max()):
        x = -x                                             # electrode polarity varies
    peaks, _ = find_peaks(x, height=0.5 * np.percentile(x, 99), distance=max(1, int(0.33 * fs)))
    if len(peaks) < 4:
        return None
    hr_peaks = 60.0 / float(np.median(np.diff(tt[peaks])))

    y = sosfiltfilt(butter(3, [5, min(30, 0.45 * fs)], btype="band", fs=fs, output="sos"), mv[m]) ** 2
    f, p = welch(y - y.mean(), fs=fs, nperseg=len(y), nfft=16384)
    band = (f > 0.6) & (f < 3.5)
    hr_spec = 60.0 * float(f[band][np.argmax(p[band])])
    return hr_peaks if abs(hr_peaks - hr_spec) <= REF_AGREE_BPM else None


def acc_br_per_min(t: np.ndarray, acc: np.ndarray, a: float, b: float) -> float | None:
    """Reference BR over [a, b) from whichever accelerometer axis breathes most."""
    m = (t >= a) & (t < b)
    if m.sum() < 50:
        return None
    fs = 1.0 / np.median(np.diff(t[m]))
    sos = butter(2, BR_BAND_HZ, btype="band", fs=fs, output="sos")
    best = None
    for k in range(acc.shape[1]):
        y = sosfiltfilt(sos, acc[m, k] - acc[m, k].mean())
        f, p = welch(y, fs=fs, nperseg=len(y), nfft=4096)
        band = (f >= BR_BAND_HZ[0]) & (f <= BR_BAND_HZ[1])
        i = int(np.argmax(p[band]))
        if best is None or p[band][i] > best[0]:
            best = (p[band][i], 60.0 * float(f[band][i]))
    return best[1]


@dataclass
class WindowResult:
    recording: str
    start_s: float
    range_m: float
    ref_hr: float | None
    dsp_hr: float | None
    dsp_snr: float
    ref_br: float | None
    dsp_br: float | None


def evaluate_recording(rec: Recording) -> list[WindowResult]:
    phase, b = extract_phase(rec.rffts, range_bins_m=rec.range_bins_m)
    fs = rec.fs
    out = []
    a = 0.0
    while a + WINDOW_S <= len(phase) / fs + 1e-9:
        i0, i1 = int(round(a * fs)), int(round((a + WINDOW_S) * fs))
        r = dsp.estimate(phase[i0:i1], fs)
        nb = rec.non_breathing
        holds = nb is not None and nb[0] < a + WINDOW_S and nb[1] > a
        out.append(WindowResult(
            recording=rec.name, start_s=a, range_m=float(rec.range_bins_m[b]),
            ref_hr=ecg_hr_bpm(rec.ecg_t, rec.ecg_mv, a, a + WINDOW_S),
            dsp_hr=r.hr_bpm, dsp_snr=r.hr_snr,
            ref_br=None if holds else acc_br_per_min(rec.acc_t, rec.acc, a, a + WINDOW_S),
            dsp_br=r.br_bpm,
        ))
        a += STEP_S
    return out


def summarise(rows: list[WindowResult], hr_range: tuple[float, float] = (60.0, 150.0)) -> dict:
    hr = np.array([abs(r.dsp_hr - r.ref_hr) for r in rows
                   if r.ref_hr is not None and r.dsp_hr is not None and hr_range[0] <= r.ref_hr <= hr_range[1]])
    br = np.array([abs(r.dsp_br - r.ref_br) for r in rows if r.ref_br is not None and r.dsp_br is not None])
    pct = lambda e, k: float(np.mean(e <= k)) if len(e) else float("nan")   # noqa: E731
    return {
        "windows": len(rows),
        "hr_windows": int(len(hr)),
        "hr_mae_bpm": float(hr.mean()) if len(hr) else float("nan"),
        "hr_within_6": pct(hr, 6.0),
        "br_windows": int(len(br)),
        "br_mae_per_min": float(br.mean()) if len(br) else float("nan"),
        "br_within_2": pct(br, 2.0),
    }
