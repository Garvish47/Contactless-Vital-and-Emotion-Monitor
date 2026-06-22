"""SharedState — the single synchronization point between the streamlit-webrtc
frame callback (a forked background thread), the rPPG worker, and the main
Streamlit script that renders the dashboard.

Every cross-thread read/write goes through `self.lock`. This is intentionally the
only place threads share mutable state.
"""

from __future__ import annotations

import threading
from collections import deque

from cvem.contracts import EmotionResult, HRResult, RGBSample


class SharedState:
    def __init__(self, hr_trend_maxlen: int = 120, rgb_buffer_maxlen: int = 600) -> None:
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
