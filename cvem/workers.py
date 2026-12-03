"""Background workers that are neither capture nor UI.

Currently just the 1 Hz heart-rate + session-logging loop, lifted out of the
Streamlit app. It lived there as a `@st.cache_resource`-returning-bool with no
stop path — an idiom the development memory already flagged as debt. As a plain
object it starts, stops and reports errors like everything else.
"""

from __future__ import annotations

import threading
import time

from cvem import rppg
from cvem.alerts import AlertEngine
from cvem.contracts import SessionRecord
from cvem.core.config import get_config
from cvem.core.logger import SessionLogger
from cvem.state import SharedState
from cvem.vitals import VitalsSelector


class HRWorker:
    """Once a second: estimate HR from the ROI buffer, then log one row.

    Freshness gating is the load-bearing part. A label from thirty seconds ago
    written against this second's timestamp is a falsehood the fusion evaluation
    has no way to detect later, so each modality is logged only while its own
    result is inside its own staleness window.
    """

    def __init__(self, shared: SharedState, logger: SessionLogger, cfg=None) -> None:
        self.cfg = cfg or get_config()
        self.shared = shared
        self.logger = logger

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_error: str | None = None
        self.updates = 0
        # Radar first, camera fallback (docs/radar_module.md). Lives here because
        # this loop already runs once a second and already owns the rPPG result.
        self.selector = VitalsSelector(
            return_seconds=self.cfg.radar.selector_return_seconds,
            radar_max_age=self.cfg.radar.validity.max_gap_seconds + 1.0,
        )
        # Threshold alerts (FR-13) on what the HR tile shows and the fused state.
        self.alerts = AlertEngine(self.cfg.alerts)

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop.is_set()

    def start(self) -> None:
        if self.is_running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="hr-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._thread = None

    def _loop(self) -> None:
        hr_stale = self.cfg.rppg.stale_seconds
        speech_stale = self.cfg.speech.stale_seconds

        while not self._stop.wait(1.0):
            try:
                self._tick(hr_stale, speech_stale)
                self.updates += 1
            except Exception as e:                      # pragma: no cover - guard
                # One bad estimate must not end heart rate for the session.
                self.last_error = f"{type(e).__name__}: {e}"

    def _tick(self, hr_stale: float, speech_stale: float) -> None:
        now = time.monotonic()
        with self.shared.lock:
            samples = list(self.shared.rgb_buffer)
            emotion = self.shared.latest_emotion
            speech = self.shared.latest_speech_emotion
            radar = self.shared.latest_radar
            eeg = self.shared.latest_eeg
            affect = self.shared.latest_affect

        if not samples or now - samples[-1].ts > hr_stale:
            hr = rppg.HRResult(bpm=None, quality="unavailable", ts=now)
        else:
            hr = rppg.estimate_hr(samples)

        chosen = self.selector.select(now, radar, hr)

        # The fusion worker publishes on its own 1 Hz clock; anything older than
        # two of its periods means it stopped, and its last state is not "now".
        fresh_affect = affect and (now - affect.ts) <= 2.0 / max(self.cfg.fusion.rate_hz, 0.1)
        alerts = self.alerts.update(now, chosen, affect if fresh_affect else None)

        with self.shared.lock:
            self.shared.latest_hr = hr
            self.shared.selected_vitals = chosen
            self.shared.active_alerts = alerts
            if hr.bpm is not None:
                self.shared.hr_trend.append((hr.ts, hr.bpm))

        fresh_face = emotion and (now - emotion.ts) < 3.0
        fresh_speech = speech and (now - speech.ts) < speech_stale
        self.logger.append(SessionRecord(
            ts=now,
            emotion=emotion.label if fresh_face else None,
            emotion_confidence=emotion.confidence if fresh_face else None,
            hr_bpm=hr.bpm,
            hr_quality=hr.quality,
            speech_emotion=speech.label if fresh_speech else None,
            speech_confidence=speech.confidence if fresh_speech else None,
            hr_shown_bpm=chosen.hr_bpm,
            hr_source=chosen.hr_source,
            br_bpm=chosen.br_bpm,
            radar_hr_bpm=radar.hr_bpm if radar else None,
            radar_hr_dsp_bpm=radar.hr_dsp_bpm if radar else None,
            radar_valid=radar.valid if radar else None,
            radar_reason=radar.reason if radar else None,
            eeg_arousal=eeg.arousal if eeg else None,
            eeg_arousal_index=eeg.arousal_index if eeg else None,
            eeg_alpha_asymmetry=eeg.alpha_asymmetry if eeg else None,
            eeg_valid=eeg.valid if eeg else None,
            eeg_reason=eeg.reason if eeg else None,
            eeg_contact=eeg.contact if eeg else None,
            eeg_attention=eeg.device_attention if eeg else None,
            eeg_meditation=eeg.device_meditation if eeg else None,
            affect_state=affect.state if fresh_affect else None,
            valence=affect.valence if fresh_affect else None,
            arousal=affect.arousal if fresh_affect else None,
            discordance=affect.discordance if fresh_affect else None,
            expressed_arousal=affect.expressed_arousal if fresh_affect else None,
            affect_confidence=affect.confidence if fresh_affect else None,
            affect_contributing=",".join(affect.contributing) if fresh_affect else None,
            alerts=",".join(a.kind for a in alerts) or None,
        ))


__all__ = ["HRWorker"]
