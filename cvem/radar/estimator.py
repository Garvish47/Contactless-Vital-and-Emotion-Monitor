"""RadarEstimator: samples in, one RadarVitals per update, no threads, no clock.

This is everything the radar worker does except the waiting. Keeping it pure
means the whole chain (buffering, both estimators, validity) is tested with
simulated time, and the Phase 3 worker is just a loop around push()/update().

Buffering rules
---------------
* Phase is kept for the last `radar.window_seconds`.
* A gap in the phase stream (a dropped chunk, a disconnect) clears the phase
  buffer: unwrapping across a gap would invent a phase jump. Warm-up restarts.
* Module values (HR, BR, distance, presence, motion) are kept as "latest", and
  are dropped once older than `validity.max_gap_seconds`.

Shown HR (decided 2026-11-29): the module's own HR, with our DSP's beside it.
If the module never reports HR, our DSP's HR is shown instead, but only when
its SNR clears `validity.dsp_snr_min`.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from cvem.contracts import RadarSample, RadarVitals
from cvem.core.config import RadarConfig
from cvem.radar import dsp, validity

# Two chunks further apart than this many sample periods count as a gap.
_GAP_TOLERANCE_SAMPLES = 1.5


class RadarEstimator:
    def __init__(self, cfg: RadarConfig) -> None:
        self.cfg = cfg
        self._chunks: deque[tuple[float, np.ndarray, float]] = deque()   # (t0, phase, fs)
        self._phase_end: float | None = None      # expected t0 of the next contiguous chunk
        self._last_ts: float | None = None
        self._stream_start: float | None = None
        self._latest: RadarSample | None = None   # newest sample, for presence/distance/motion
        self._module_hr: tuple[float, float] | None = None   # (ts, bpm)
        self._module_br: tuple[float, float] | None = None
        self._prev_hr: tuple[float, float] | None = None     # module HR before the current one

    # -- input ----------------------------------------------------------------
    def push(self, s: RadarSample) -> None:
        gap = self._last_ts is not None and s.ts - self._last_ts > self.cfg.validity.max_gap_seconds
        if self._stream_start is None or gap:
            self._stream_start = s.ts
        self._last_ts = s.ts
        self._latest = s

        if s.module_hr_bpm is not None:
            if self._module_hr is not None:
                self._prev_hr = self._module_hr
            self._module_hr = (s.ts, s.module_hr_bpm)
        if s.module_br_bpm is not None:
            self._module_br = (s.ts, s.module_br_bpm)

        if s.phase and s.phase_rate_hz and s.phase_t0 is not None:
            fs = s.phase_rate_hz
            if self._phase_end is not None and abs(s.phase_t0 - self._phase_end) > _GAP_TOLERANCE_SAMPLES / fs:
                self._chunks.clear()
            self._chunks.append((s.phase_t0, np.asarray(s.phase, dtype=np.float64), fs))
            self._phase_end = s.phase_t0 + len(s.phase) / fs
            horizon = self._phase_end - self.cfg.window_seconds
            while self._chunks and self._chunks[0][0] < horizon - 1e-9:
                self._chunks.popleft()

    def reset(self) -> None:
        """Forget everything, e.g. when the source is closed or switched."""
        self.__init__(self.cfg)

    # -- output ---------------------------------------------------------------
    def phase_seconds(self) -> float:
        return sum(len(c[1]) / c[2] for c in self._chunks)

    def update(self, now: float) -> RadarVitals:
        v = self.cfg.validity
        fresh = lambda pair: pair is not None and now - pair[0] <= v.max_gap_seconds  # noqa: E731
        module_hr = self._module_hr[1] if fresh(self._module_hr) else None
        module_br = self._module_br[1] if fresh(self._module_br) else None

        result = None
        stale = self._last_ts is None or now - self._last_ts > v.max_gap_seconds
        if self._chunks and not stale:   # never re-show an old window as current
            fs = self._chunks[-1][2]
            phase = np.concatenate([c[1] for c in self._chunks])
            result = dsp.estimate(phase, fs, self.cfg.hr_band_hz, self.cfg.br_band_hz)
        dsp_ok = result is not None and result.hr_bpm is not None and validity.dsp_trusted(result.hr_snr, v)
        dsp_br_ok = result is not None and result.br_bpm is not None and validity.dsp_trusted(result.br_snr, v)
        hr_dsp = result.hr_bpm if dsp_ok else None
        br_dsp = result.br_bpm if dsp_br_ok else None

        hr = module_hr if module_hr is not None else hr_dsp
        br = module_br if module_br is not None else br_dsp
        prev = self._prev_hr if (module_hr is not None and self._prev_hr is not None) else None

        latest = self._latest if (self._last_ts is not None and now - self._last_ts <= v.max_gap_seconds) else None
        stream_s = 0.0 if self._stream_start is None or self._last_ts is None else self._last_ts - self._stream_start
        ok, reason = validity.check(
            validity.GateInput(
                now=now,
                last_sample_ts=self._last_ts,
                stream_seconds=stream_s,
                hr_bpm=hr,
                br_bpm=br,
                presence=latest.presence if latest else None,
                distance_m=latest.distance_m if latest else None,
                motion=latest.motion if latest else None,
                prev_hr_bpm=prev[1] if prev else None,
                prev_hr_ts=prev[0] if prev else None,
                hr_ts=self._module_hr[0] if prev else None,
            ),
            v,
        )
        return RadarVitals(
            hr_bpm=hr,
            br_bpm=br,
            valid=ok,
            reason=reason,
            ts=now,
            hr_dsp_bpm=hr_dsp,
            br_dsp_bpm=br_dsp,
            dsp_snr=None if result is None else result.hr_snr,
            distance_m=latest.distance_m if latest else None,
            presence=latest.presence if latest else None,
        )
