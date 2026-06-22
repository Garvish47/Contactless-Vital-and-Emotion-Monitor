"""Remote photoplethysmography (rPPG) — the one genuinely custom algorithm.

Pipeline: forehead-ROI mean-RGB trace -> uniform resample (handles variable
webcam fps) -> POS projection (Wang et al. 2017) -> bandpass 0.7-4 Hz ->
Welch periodogram -> dominant peak -> heart rate (BPM) + a quality gate.

POS reference: W. Wang et al., "Algorithmic Principles of Remote PPG,"
IEEE TBME 64(7), 2017. Kept deliberately small and owned (no GPL/RAIL deps).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, welch

from cvem.contracts import HRResult, RGBSample
from cvem.quality import classify_quality

TARGET_FPS = 30.0          # uniform resample rate
WINDOW_SECONDS = 10.0      # analysis window
MIN_SECONDS = 6.0          # below this we can't resolve HR
HR_BAND = (0.7, 4.0)       # Hz -> 42..240 BPM


def sample_roi_rgb(frame_bgr: np.ndarray, roi_bbox: tuple[int, int, int, int]) -> tuple[float, float, float] | None:
    """Spatial-mean RGB of the ROI (input frame is BGR). Returns (r, g, b) or None."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = roi_bbox
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    roi = frame_bgr[y1:y2, x1:x2]
    return float(roi[..., 2].mean()), float(roi[..., 1].mean()), float(roi[..., 0].mean())


def _resample_uniform(ts: np.ndarray, rgb: np.ndarray, fps: float):
    n = int((ts[-1] - ts[0]) * fps)
    if n < 4:
        return None
    tu = ts[0] + np.arange(n) / fps
    out = np.empty((n, 3), dtype=np.float64)
    for c in range(3):
        out[:, c] = np.interp(tu, ts, rgb[:, c])
    return out


def _pos(rgb: np.ndarray, fps: float) -> np.ndarray:
    """POS projection with overlap-add. rgb is (N, 3); returns pulse signal (N,)."""
    n = rgb.shape[0]
    pulse = np.zeros(n)
    win = int(round(1.6 * fps))
    if win < 2 or win > n:
        win = n
    P = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])
    for m in range(0, n - win + 1):
        block = rgb[m:m + win]
        mu = block.mean(axis=0)
        mu[mu == 0] = 1e-8
        c_norm = (block / mu).T               # 3 x win
        s = P @ c_norm                        # 2 x win
        s0, s1 = s[0], s[1]
        sd1 = s1.std()
        alpha = (s0.std() / sd1) if sd1 > 1e-8 else 0.0
        h = s0 + alpha * s1
        pulse[m:m + win] += h - h.mean()      # overlap-add
    return pulse


def _bandpass(x: np.ndarray, fps: float, lo: float, hi: float) -> np.ndarray:
    nyq = fps / 2.0
    b, a = butter(3, [max(lo / nyq, 1e-4), min(hi / nyq, 0.99)], btype="band")
    return filtfilt(b, a, x)


def estimate_hr(samples: list[RGBSample]) -> HRResult:
    """Estimate HR from a window of ROI RGB samples. Pure (no wall-clock)."""
    ts_last = samples[-1].ts if samples else 0.0
    if len(samples) < int(MIN_SECONDS * TARGET_FPS * 0.5):
        return HRResult(bpm=None, quality="unavailable", ts=ts_last)

    ts = np.array([s.ts for s in samples], dtype=np.float64)
    rgb = np.array([[s.r, s.g, s.b] for s in samples], dtype=np.float64)

    # Keep only the most recent WINDOW_SECONDS.
    mask = ts >= ts[-1] - WINDOW_SECONDS
    ts, rgb = ts[mask], rgb[mask]
    span = ts[-1] - ts[0]
    if span < MIN_SECONDS:
        return HRResult(bpm=None, quality="unavailable", ts=ts_last)

    rgb_u = _resample_uniform(ts, rgb, TARGET_FPS)
    if rgb_u is None:
        return HRResult(bpm=None, quality="unavailable", ts=ts_last)

    pulse = _bandpass(_pos(rgb_u, TARGET_FPS), TARGET_FPS, *HR_BAND)

    nperseg = min(len(pulse), 256)
    f, pxx = welch(pulse, fs=TARGET_FPS, nperseg=nperseg, nfft=2048)
    band = (f >= HR_BAND[0]) & (f <= HR_BAND[1])
    if not band.any():
        return HRResult(bpm=None, quality="unavailable", ts=ts_last)

    fb, pb = f[band], pxx[band]
    k = int(np.argmax(pb))
    bpm = float(fb[k] * 60.0)
    snr = float(pb[k] / (np.mean(pb) + 1e-12))
    fill = span / WINDOW_SECONDS

    quality = classify_quality(snr, fill)
    return HRResult(bpm=(bpm if quality != "unavailable" else None), quality=quality, ts=ts_last)
