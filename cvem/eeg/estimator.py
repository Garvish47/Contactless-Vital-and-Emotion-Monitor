"""EegEstimator: chunks in, one EegState per update, no threads, no clock.

Call push() for every chunk and update(now) once a second.

Each update
-----------
1. Take the newest `epoch_seconds` of every channel and compute band powers
   and artifact metrics (dsp.py).
2. Classify the epoch: clean, or poor contact / blink / muscle (validity.py).
3. Keep the last `smooth_seconds` of epoch results. The reading is valid when
   at least `validity.min_clean_fraction` of them are clean; the arousal index
   shown is the median of the clean ones, which rides through single blinks.
4. Baseline: the first `baseline_seconds` worth of clean epochs (one per
   update) define this session's mean and SD of the arousal index. Until then
   arousal is None with reason "baseline". Afterwards
       arousal = clamp( (index - mean) / sd / arousal_z_scale, -1, 1 ).

Buffering rules (as in the radar estimator)
-------------------------------------------
* A gap in the stream clears the buffers and restarts warm-up. The baseline is
  kept: it belongs to the person, not the connection.
* Nothing older than `validity.max_gap_seconds` is ever shown as current.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

from cvem.contracts import EegSample, EegState, ModalityEstimate
from cvem.core.config import EegConfig
from cvem.eeg import dsp, validity

_GAP_TOLERANCE_S = 0.25      # real headsets jitter; a hole bigger than this is a gap
_SD_FLOOR = 0.05             # never divide by a near-zero baseline SD


@dataclass
class _Epoch:
    ts: float
    reason: str
    index: float | None
    asym: float | None
    bands: dict[str, float]


class EegEstimator:
    def __init__(self, cfg: EegConfig) -> None:
        self.cfg = cfg
        self._fs: float | None = None
        self._buf: dict[str, np.ndarray] = {}
        self._end: float | None = None            # monotonic time just after the newest sample
        self._last_ts: float | None = None
        self._stream_start: float | None = None
        self._contact: tuple[float, float] | None = None      # (ts, badness)
        self._attention: tuple[float, float] | None = None
        self._meditation: tuple[float, float] | None = None
        self._epochs: deque[_Epoch] = deque()
        self._baseline: list[float] = []
        self._base_mean: float | None = None
        self._base_sd: float | None = None

    # -- input ----------------------------------------------------------------
    def push(self, s: EegSample) -> None:
        # Headset-computed values first: a status-only read (no raw) still updates them.
        if s.contact is not None:
            self._contact = (s.ts, s.contact)
        if s.attention is not None:
            self._attention = (s.ts, s.attention)
        if s.meditation is not None:
            self._meditation = (s.ts, s.meditation)
        if not s.data or not any(len(x) for x in s.data.values()):
            return
        gap = self._end is not None and abs(s.t0 - self._end) > _GAP_TOLERANCE_S
        if self._stream_start is None or gap or s.rate_hz != self._fs:
            self._buf = {}
            self._stream_start = s.t0
            self._fs = s.rate_hz
        keep = int(round(self.cfg.epoch_seconds * s.rate_hz))
        for ch in self.cfg.channels:
            if ch not in s.data:
                continue
            x = np.asarray(s.data[ch], dtype=np.float64)
            old = self._buf.get(ch)
            self._buf[ch] = (x if old is None else np.concatenate([old, x]))[-keep:]
        self._end = s.t0 + len(next(iter(s.data.values()))) / s.rate_hz
        self._last_ts = s.ts

    def reset(self, keep_baseline: bool = True) -> None:
        """Forget the stream; keep the session baseline unless told otherwise."""
        base = (self._baseline, self._base_mean, self._base_sd)
        self.__init__(self.cfg)
        if keep_baseline:
            self._baseline, self._base_mean, self._base_sd = base

    def reset_baseline(self) -> None:
        """Start a new baseline, e.g. for a new subject."""
        self._baseline, self._base_mean, self._base_sd = [], None, None

    @property
    def baseline_ready(self) -> bool:
        return self._base_mean is not None

    # -- output ---------------------------------------------------------------
    def update(self, now: float) -> EegState:
        cfg, v = self.cfg, self.cfg.validity
        progress = min(1.0, len(self._baseline) / max(cfg.baseline_seconds, 1.0)) if not self.baseline_ready else 1.0

        fresh = lambda pair: pair[1] if pair is not None and now - pair[0] <= v.max_gap_seconds else None  # noqa: E731
        contact, att, med = fresh(self._contact), fresh(self._attention), fresh(self._meditation)
        frontal = tuple(ch for ch in (cfg.frontal_left, cfg.frontal_right) if ch)

        def out(valid=False, reason="", arousal=None, rel=0.0, idx=None, ep: _Epoch | None = None):
            return EegState(
                arousal=arousal, valid=valid, reason=reason, ts=now, reliability=rel,
                arousal_index=idx, alpha_asymmetry=ep.asym if ep else None,
                band_powers=dict(ep.bands) if ep else {}, baseline_progress=progress,
                contact=contact, device_attention=att, device_meditation=med,
                window_start=now - cfg.smooth_seconds, window_end=now,
            )

        if self._last_ts is None or now - self._last_ts > v.max_gap_seconds:
            self._epochs.clear()
            return out(reason=validity.NO_DATA)

        need = int(round(cfg.epoch_seconds * (self._fs or cfg.sample_rate_hz)))
        epoch = None
        if self._buf and all(len(x) >= need for x in self._buf.values()):
            stats = {ch: dsp.channel_stats(x, self._fs, cfg.mains_hz) for ch, x in self._buf.items()}
            reason, usable = validity.classify_epoch(stats, frontal, v, contact)
            good = [stats[ch] for ch in usable]
            epoch = _Epoch(
                ts=now, reason=reason,
                index=dsp.arousal_index(good) if reason == validity.CLEAN else None,
                asym=dsp.alpha_asymmetry(stats.get(cfg.frontal_left), stats.get(cfg.frontal_right or ""))
                if reason == validity.CLEAN else None,
                bands=dsp.mean_bands(good),
            )
            self._epochs.append(epoch)
        while self._epochs and self._epochs[0].ts < now - cfg.smooth_seconds + 1e-9:
            self._epochs.popleft()

        # Causes before symptoms: a lifted electrode explains everything after it.
        if epoch is not None and epoch.reason == validity.POOR_CONTACT:
            return out(reason=validity.POOR_CONTACT, ep=epoch)
        stream_s = (self._end or 0.0) - (self._stream_start or 0.0)
        if epoch is None or stream_s < v.min_seconds:
            return out(reason=validity.WARMING_UP, ep=epoch)

        clean = [e for e in self._epochs if e.reason == validity.CLEAN]
        frac = len(clean) / len(self._epochs) if self._epochs else 0.0
        if frac < v.min_clean_fraction:
            worst = Counter(e.reason for e in self._epochs if e.reason != validity.CLEAN).most_common(1)[0][0]
            return out(reason=worst, rel=frac, ep=epoch)

        idx = float(np.median([e.index for e in clean]))
        if not self.baseline_ready:
            if epoch.reason == validity.CLEAN:
                self._baseline.append(epoch.index)
            if len(self._baseline) >= cfg.baseline_seconds:
                arr = np.asarray(self._baseline)
                self._base_mean = float(np.mean(arr))
                self._base_sd = max(float(np.std(arr)), _SD_FLOOR)
                progress = 1.0
            else:
                progress = len(self._baseline) / max(cfg.baseline_seconds, 1.0)
                return out(reason=validity.BASELINE, rel=frac, idx=idx, ep=epoch)

        z = (idx - self._base_mean) / self._base_sd
        arousal = float(np.clip(z / cfg.arousal_z_scale, -1.0, 1.0))
        return out(valid=True, arousal=arousal, rel=frac, idx=idx, ep=epoch)


def as_modality_estimate(s: EegState | None) -> ModalityEstimate | None:
    """The fusion hand-off: EEG informs arousal only, never valence."""
    if s is None or not s.valid or s.arousal is None:
        return None
    return ModalityEstimate(
        modality="eeg", valence=None, arousal=s.arousal, reliability=s.reliability,
        window_start=s.window_start, window_end=s.window_end, ts=s.ts,
    )
