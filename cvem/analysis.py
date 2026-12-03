"""Video analysis worker — landmarks, facial emotion and rPPG ROI sampling.

This is the old `video_frame_callback` from the Streamlit app, lifted out of the
webrtc callback and onto a thread we own, with three things added that the
callback could not express:

  * **Per-stage toggles.** Each stage can be switched off at runtime to shed CPU.
  * **Per-stage failure isolation.** A stage that raises is disabled and its
    error recorded; the remaining stages and the frame itself carry on.
  * **A published annotated frame.** The UI renders from a slot, so display rate
    is decoupled from analysis rate. Nothing the UI draws depends on a stage
    having succeeded.

Those three together are what stops the live feed collapsing when a feature goes
away: an unavailable module subtracts its overlay and nothing else.

Timestamps are `time.monotonic()`, per `cvem.contracts`.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from cvem import rppg
from cvem.capture import CameraCapture, Frame
from cvem.contracts import EmotionResult, RGBSample
from cvem.core.config import get_config
from cvem.landmarks import FaceLandmarker, draw
from cvem.state import SharedState

# Stage identifiers. The UI builds its toggles from this tuple, so adding a stage
# here and handling it in `_process` is the whole cost of adding one.
STAGES = ("landmarks", "emotion", "rppg", "overlay")


@dataclass
class StageStatus:
    """Runtime state of one analysis stage, as the UI sees it.

    Carries two timing views on purpose. `mean_ms` is a short rolling window —
    what a live diagnostics panel should show, since a stage that just started
    struggling must be visible immediately. `total_ms`/`runs` are cumulative and
    monotonic, which is what benchmarking needs: a rolling mean sampled once at
    the end of a run is a snapshot of the last two seconds, not an average of
    the run, and the two differ by 4x under CPU contention.
    """
    name: str
    enabled: bool = True
    error: str | None = None
    total_ms: float = 0.0
    runs: int = 0
    _timings: deque[float] = field(default_factory=lambda: deque(maxlen=60))

    @property
    def available(self) -> bool:
        return self.enabled and self.error is None

    @property
    def mean_ms(self) -> float:
        """Mean over the last ~60 executions. For live display."""
        return sum(self._timings) / len(self._timings) if self._timings else 0.0

    def record(self, ms: float) -> None:
        self._timings.append(ms)
        self.total_ms += ms
        self.runs += 1

    def counters(self) -> tuple[float, int]:
        """(total_ms, runs) — difference two of these to average over a window."""
        return self.total_ms, self.runs


class _Timer:
    """Times a stage and files the result against its status."""

    def __init__(self, status: StageStatus) -> None:
        self.status = status

    def __enter__(self) -> _Timer:
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.status.record((time.perf_counter() - self._t0) * 1000.0)


class VideoAnalyzer:
    """Runs the vision stages over the newest camera frame, on its own thread.

    Deliberately does *not* own the camera: capture must keep running (and the
    feed keep painting) even when analysis is stopped or wedged.
    """

    def __init__(
        self,
        camera: CameraCapture,
        shared: SharedState,
        cfg=None,
        landmarker: FaceLandmarker | None = None,
        recognizer=None,
    ) -> None:
        cfg = cfg or get_config()
        self.cfg = cfg
        self.camera = camera
        self.shared = shared

        self._landmarker = landmarker      # built lazily; injected in tests
        self._recognizer = recognizer
        # Public: the UI's Tuning row moves this live, and it is the cheapest
        # single lever on CPU load — the emotion stage is the most expensive
        # per-frame work in the pipeline.
        self.emotion_every = cfg.emotion.every_n_frames

        self.stages = {name: StageStatus(name) for name in STAGES}

        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()

        self._annotated: Frame | None = None
        self._last_index = 0
        self._processed = 0
        self._fps_window: deque[float] = deque(maxlen=120)

    # ------------------------------------------------------------------ status
    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop.is_set()

    @property
    def processed(self) -> int:
        return self._processed

    @property
    def fps(self) -> float:
        """Measured analysis rate over the last ~2 s."""
        with self._lock:
            stamps = list(self._fps_window)
        if len(stamps) < 2:
            return 0.0
        span = stamps[-1] - stamps[0]
        return (len(stamps) - 1) / span if span > 0 else 0.0

    def annotated(self) -> Frame | None:
        """Newest annotated frame, or None if analysis has not produced one."""
        with self._lock:
            return self._annotated

    def display_frame(self, max_age: float = 1.0) -> Frame | None:
        """The frame the UI should paint.

        Prefers the annotated frame, falls back to the raw camera frame when
        analysis is stopped, starting up, or lagging. This is the reason the feed
        survives an analysis failure: the overlay is an enhancement to the
        picture, never a precondition for showing one.
        """
        annotated = self.annotated()
        if annotated is not None and (time.monotonic() - annotated.ts) <= max_age:
            return annotated
        return self.camera.read()

    def set_enabled(self, stage: str, enabled: bool) -> None:
        """Toggle a stage at runtime. Re-enabling clears a previous error."""
        status = self.stages[stage]
        status.enabled = enabled
        if enabled:
            status.error = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self.is_running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="video-analyzer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self._thread = None

    def close(self) -> None:
        """Stop and release the models.

        MediaPipe holds a native graph and an XNNPACK thread pool that outlive
        the Python wrapper unless closed explicitly. Leaking them is invisible in
        normal use — the process exits — but it silently poisons anything that
        builds a second analyzer in the same process.
        """
        self.stop()
        inner = getattr(self._landmarker, "_landmarker", None)
        if inner is not None:
            try:
                inner.close()
            except Exception:
                pass
        self._landmarker = None
        self._recognizer = None

    # ------------------------------------------------------------------ thread
    def _loop(self) -> None:
        while not self._stop.is_set():
            frame = self.camera.read()
            if frame is None or frame.index == self._last_index:
                # No camera yet, or we have already processed this frame. Sleep
                # for well under a frame interval so we pick the next one up
                # promptly without spinning a core.
                self._stop.wait(0.004)
                continue
            self._last_index = frame.index

            try:
                self._process(frame)
            except Exception as e:                      # pragma: no cover - guard
                # The loop itself must never die: that would freeze the overlay
                # permanently, and `display_frame` would silently fall back to
                # raw video with no indication why.
                self.stages["landmarks"].error = f"{type(e).__name__}: {e}"

            self._processed += 1
            with self._lock:
                self._fps_window.append(time.monotonic())

    # ------------------------------------------------------------------ one frame
    def _process(self, frame: Frame) -> None:
        # Copy once: the capture thread owns `frame.image` and may hand the same
        # buffer to another consumer. Drawing into it in place would corrupt it.
        img = frame.image.copy()
        result = None

        with self.shared.lock:
            self.shared.frame_count = frame.index
            self.shared.last_frame_ts = frame.ts

        # --- landmarks -------------------------------------------------------
        landmarks = self.stages["landmarks"]
        if landmarks.available:
            try:
                with _Timer(landmarks):
                    # MediaPipe VIDEO mode demands strictly-increasing timestamps
                    # from a single thread. frame.index is monotonic by
                    # construction; the 33 ms scaling just keeps it near real time.
                    result = self._ensure_landmarker().process(img, frame.index * 33)
            except Exception as e:
                landmarks.error = f"{type(e).__name__}: {e}"
                result = None

        with self.shared.lock:
            self.shared.face_detected = bool(result and result.detected)

        # --- rPPG ROI sampling ----------------------------------------------
        rppg_stage = self.stages["rppg"]
        if rppg_stage.available and result is not None and result.roi_bbox:
            try:
                with _Timer(rppg_stage):
                    rgb = rppg.sample_roi_rgb(img, result.roi_bbox)
                if rgb is not None:
                    with self.shared.lock:
                        self.shared.rgb_buffer.append(
                            RGBSample(ts=frame.ts, r=rgb[0], g=rgb[1], b=rgb[2])
                        )
            except Exception as e:
                rppg_stage.error = f"{type(e).__name__}: {e}"

        # --- facial emotion (throttled) --------------------------------------
        emotion = self.stages["emotion"]
        should_run = (
            emotion.available
            and result is not None
            and result.detected
            and result.bbox
            and frame.index % self.emotion_every == 0
        )
        if should_run:
            try:
                with _Timer(emotion):
                    pred = self._ensure_recognizer().predict(img, result.bbox)
                if pred is not None:
                    label, conf, probs = pred
                    with self.shared.lock:
                        self.shared.latest_emotion = EmotionResult(
                            label=label, confidence=conf,
                            ts=time.monotonic(), probabilities=probs,
                        )
            except Exception as e:
                emotion.error = f"{type(e).__name__}: {e}"

        # --- overlay ----------------------------------------------------------
        overlay = self.stages["overlay"]
        if overlay.available:
            try:
                with _Timer(overlay):
                    self._draw(img, result)
            except Exception as e:
                overlay.error = f"{type(e).__name__}: {e}"

        with self._lock:
            self._annotated = Frame(image=img, ts=frame.ts, index=frame.index)

    def _draw(self, img: np.ndarray, result) -> None:
        """Mesh, boxes and the emotion caption. Purely cosmetic — never load-bearing."""
        if result is not None:
            draw(img, result)

        with self.shared.lock:
            latest = self.shared.latest_emotion
        fresh = latest and (time.monotonic() - latest.ts) < 3.0
        if fresh and result is not None and result.detected and result.bbox:
            x1, _, _, y2 = result.bbox
            cv2.putText(
                img, f"{latest.label} {latest.confidence * 100:.0f}%", (x1, y2 + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
            )

    # ------------------------------------------------------------------ lazy models
    def _ensure_landmarker(self) -> FaceLandmarker:
        if self._landmarker is None:
            self._landmarker = FaceLandmarker(self.cfg)
        return self._landmarker

    def _ensure_recognizer(self):
        if self._recognizer is None:
            from cvem.emotion import EmotionRecognizer

            self._recognizer = EmotionRecognizer()
        return self._recognizer


__all__ = ["VideoAnalyzer", "StageStatus", "STAGES"]
