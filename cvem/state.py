"""SharedState — the single synchronization point between the camera capture
thread, the video analyzer, the 1 Hz HR worker, the speech pipeline's two
threads, the EEG/radar workers, the 1 Hz fusion worker, and the Tk main loop
that renders the dashboard.

Every cross-thread read/write goes through `self.lock`. This is intentionally the
only place threads share mutable state.
"""

from __future__ import annotations

import threading
from collections import deque

from cvem.contracts import (
    AffectState, EegState, EmotionResult, HRResult, ModalityEstimate, RadarVitals, RGBSample,
    SpeechEmotionResult,
)


class SharedState:
    def __init__(
        self,
        hr_trend_maxlen: int = 120,
        rgb_buffer_maxlen: int = 600,
        speech_trend_maxlen: int = 120,
        affect_trend_maxlen: int = 120,
    ) -> None:
        self.lock = threading.Lock()

        # Slice 0 — liveness proof that the cross-thread hand-off works.
        self.frame_count: int = 0
        self.last_frame_ts: float = 0.0

        # Slice 1 — is a face currently detected.
        self.face_detected: bool = False

        # Slice 2 — latest facial emotion.
        self.latest_emotion: EmotionResult | None = None

        # Slice 3 — latest heart rate + rolling trend + raw ROI RGB buffer.
        self.latest_hr: HRResult | None = None
        self.hr_trend: deque[tuple[float, float]] = deque(maxlen=hr_trend_maxlen)  # (ts, bpm)
        self.rgb_buffer: deque[RGBSample] = deque(maxlen=rgb_buffer_maxlen)

        # Speech modality (fusion_contract.md §8). Raw audio deliberately does NOT
        # live here: it stays inside the pipeline's bounded ring buffer, so the
        # object the dashboard reads never holds recoverable speech (NFR-02).
        self.latest_speech_emotion: SpeechEmotionResult | None = None
        self.speech_trend: deque[tuple[float, str, float]] = deque(maxlen=speech_trend_maxlen)
        self.speech_listening: bool = False   # microphone open — drives the UI indicator
        self.speech_vad_active: bool = False  # speech present in the most recent window

        # Radar modality (docs/radar_module.md). Raw phase stays inside the
        # radar worker's estimator; only the once-a-second result lives here.
        self.latest_radar: RadarVitals | None = None
        self.radar_running: bool = False      # source open — drives the Connect toggle

        # EEG modality (docs/eeg_module.md). Raw EEG stays inside the EEG
        # worker's estimator; only the once-a-second result lives here.
        self.latest_eeg: EegState | None = None
        self.eeg_running: bool = False        # headset stream open — drives the Connect toggle

        # Vitals selector output (cvem/vitals.py): the HR the HR tile shows and
        # where it came from. Written by the HR worker once a second.
        self.selected_vitals = None           # cvem.vitals.SelectedVitals | None

        # Fusion (docs/fusion_contract.md §4-5), written by the fusion worker once
        # a second: the fused state, and the per-modality estimates that were
        # fresh enough to count, keyed by modality name.
        self.latest_affect: AffectState | None = None
        self.latest_estimates: dict[str, ModalityEstimate] = {}
        self.affect_trend: deque[AffectState] = deque(maxlen=affect_trend_maxlen)

        # Threshold alerts (cvem/alerts.py) active now, written by the HR worker
        # once a second. Empty list = no alert.
        self.active_alerts: list = []
