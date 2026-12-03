"""FusionWorker: the fusion thread. Snapshot SharedState, fuse, publish.

Runs at fusion.rate_hz (1 Hz). Reads the newest result of every modality under
the lock, projects each into a ModalityEstimate, and publishes the AffectState
plus the estimates it was built from (the dashboard and the log show both).

It also owns the physiological baselines (§2.3). They fill from the first
trustworthy samples of the session and pause while the microphone hears speech,
because the baseline protocol is "seated and silent". `rebaseline()` starts a
new one, for a new subject.

Same shape as the other workers: start/stop, errors in `last_error`, one bad
tick never ends the loop. `tick(now)` is public so tests drive it with
simulated time and no thread.
"""

from __future__ import annotations

import threading
import time
from collections import deque

from cvem.contracts import AffectState, ModalityEstimate
from cvem.core.config import get_config
from cvem.fusion.baseline import PhysioBaseline
from cvem.fusion.engine import NEED_BOTH, FusionEngine
from cvem.fusion.projection import (
    project_eeg, project_face, project_radar, project_rppg, project_speech,
)

BASELINE_QUALITIES = ("good",)     # only a clean HR reading may enter the baseline


class FusionWorker:
    def __init__(self, shared, cfg=None) -> None:
        self.cfg = cfg or get_config()
        self.shared = shared
        self.engine = FusionEngine(self.cfg.fusion)

        b = self.cfg.baseline
        self.hr_baseline = PhysioBaseline(b.capture_seconds, b.hr_sd_floor_bpm, b.require_clean_baseline)
        self.radar_hr_baseline = PhysioBaseline(b.capture_seconds, b.hr_sd_floor_bpm, b.require_clean_baseline)
        self.radar_br_baseline = PhysioBaseline(b.capture_seconds, b.br_sd_floor_bpm, b.require_clean_baseline)

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._rebaseline = threading.Event()
        self.last_error: str | None = None
        self.updates = 0

    # ---------------------------------------------------------------- lifecycle
    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop.is_set()

    def start(self) -> None:
        if self.is_running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="fusion-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._thread = None

    def rebaseline(self) -> None:
        """Discard the physiological baselines; takes effect on the next tick."""
        self._rebaseline.set()

    @property
    def baseline_progress(self) -> float:
        """Camera HR baseline fill, 0..1 (radar's, if radar is the only HR source)."""
        if self.hr_baseline.count == 0 and self.radar_hr_baseline.count > 0:
            return self.radar_hr_baseline.progress
        return self.hr_baseline.progress

    # ---------------------------------------------------------------- loop
    def _loop(self) -> None:
        period = 1.0 / max(self.cfg.fusion.rate_hz, 0.1)
        while not self._stop.wait(period):
            try:
                self.tick(time.monotonic())
                self.updates += 1
            except Exception as e:              # pragma: no cover - guard
                self.last_error = f"{type(e).__name__}: {e}"

    def tick(self, now: float) -> AffectState:
        if self._rebaseline.is_set():
            self._rebaseline.clear()
            for b in (self.hr_baseline, self.radar_hr_baseline, self.radar_br_baseline):
                b.reset(since=now)
            self.engine.reset()

        with self.shared.lock:
            face = self.shared.latest_emotion
            speech = self.shared.latest_speech_emotion
            hr = self.shared.latest_hr
            radar = self.shared.latest_radar
            eeg = self.shared.latest_eeg
            talking = self.shared.speech_listening and self.shared.speech_vad_active

        self._feed_baselines(hr, radar, talking)

        f = self.cfg.fusion
        amap = self.cfg.affect_map
        estimates: list[ModalityEstimate] = [e for e in (
            project_face(face, amap),
            project_speech(speech, amap, f.speech_full_vad_fraction),
            project_rppg(hr, self.hr_baseline, f.physiology_weights, f.rppg_reliability,
                         self.cfg.rppg.window_seconds),
            project_radar(radar, self.radar_hr_baseline, self.radar_br_baseline,
                          f.physiology_weights, f.radar_reliability, self.cfg.radar.window_seconds),
            project_eeg(eeg),
        ) if e is not None]

        affect = self.engine.update(now, estimates)
        if affect.arousal is None and not self._any_baseline_ready(eeg):
            affect.reason = self._baseline_reason(affect.reason)

        fresh = {e.modality: e for e in self.engine.fresh(now, estimates)}
        with self.shared.lock:
            self.shared.latest_affect = affect
            self.shared.latest_estimates = fresh
            self.shared.affect_trend.append(affect)
        return affect

    # ---------------------------------------------------------------- baselines
    def _feed_baselines(self, hr, radar, talking: bool) -> None:
        if talking:
            return
        if hr is not None and hr.bpm is not None and hr.quality in BASELINE_QUALITIES:
            self.hr_baseline.add(hr.ts, hr.bpm)
        if radar is not None and radar.valid and radar.hr_bpm is not None:
            self.radar_hr_baseline.add(radar.ts, radar.hr_bpm)
            if radar.br_bpm is not None:
                self.radar_br_baseline.add(radar.ts, radar.br_bpm)

    def _any_baseline_ready(self, eeg) -> bool:
        eeg_ready = eeg is not None and eeg.reason != "baseline" and eeg.arousal is not None
        return self.hr_baseline.ready or self.radar_hr_baseline.ready or eeg_ready

    def _baseline_reason(self, reason: str) -> str:
        """Replace the arousal half of the reason with baseline progress, in one short line."""
        pct = f"HR baseline {self.baseline_progress:.0%}"
        if reason == NEED_BOTH:
            return f"needs face/speech · {pct}"
        return f"{pct} · sit still"


__all__ = ["FusionWorker"]
