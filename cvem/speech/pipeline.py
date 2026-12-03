"""Speech pipeline — the only part of the speech module the app talks to.

    mic ──► ingest thread ──► ring buffer ──► inference thread ──► SharedState
            (VAD per chunk)   (4 s window)    (gate, SER, EMA)      + JSONL log

Two threads, not one, and not zero:

  * The PortAudio callback must stay trivial, so it only enqueues (capture.py).
  * The ingest thread drains that queue at ~31 chunks/s and runs VAD. It has to
    keep up continuously, which it cannot do if it is also blocked for ~400 ms
    inside the SER model.
  * The inference thread wakes once per hop and scores the newest window.

Separating them gives drop-on-backlog for free: the inference thread always
takes the *latest* window, so if a hop is missed the stale one is skipped rather
than queued. A pipeline that queued windows would drift further behind forever.

Mirrors the existing HR worker's conventions (daemon thread, lock-guarded
SharedState writes, exceptions contained so a bad frame never kills the loop).
"""

from __future__ import annotations

import threading
import time

from cvem.contracts import SpeechEmotionResult
from cvem.core.config import get_config
from cvem.core.inference_log import InferenceLog
from cvem.speech.capture import CHUNK_SIZE, AudioDeviceError, MicCapture
from cvem.speech.window import AudioWindowBuffer

# The ring holds exactly window_seconds when full, so this only means "still
# filling" — it is not a tuning knob and deliberately not in config.yaml.
MIN_FILL_FRACTION = 0.99


class EmaSmoother:
    """Exponential moving average over probability vectors.

    EMA rather than majority voting (per the handoff): voting collapses the
    distribution to a label and reacts in discrete jumps, and fusion needs the
    distribution intact anyway.

    Silence handling is the part the handoff left open. If someone speaks
    angrily, falls silent for a minute, then says something neutral, a frozen
    EMA would still be carrying the anger. So a gap longer than `stale_seconds`
    resets the state — the same "don't show stale data as current" rule the
    dashboard already applies to face emotion and HR.
    """

    def __init__(self, alpha: float, stale_seconds: float) -> None:
        self.alpha = alpha
        self.stale_seconds = stale_seconds
        self._state: dict[str, float] | None = None
        self._last_ts: float | None = None

    def reset(self) -> None:
        self._state = None
        self._last_ts = None

    def update(self, probs: dict[str, float], ts: float) -> dict[str, float]:
        if self._last_ts is not None and (ts - self._last_ts) > self.stale_seconds:
            self._state = None
        if self._state is None:
            self._state = dict(probs)
        else:
            a = self.alpha
            self._state = {
                k: a * probs.get(k, 0.0) + (1.0 - a) * self._state.get(k, 0.0)
                for k in set(self._state) | set(probs)
            }
        self._last_ts = ts
        total = sum(self._state.values())
        if total > 0:
            self._state = {k: v / total for k, v in self._state.items()}
        return dict(self._state)


class SpeechPipeline:
    """Owns capture, VAD, windowing, inference and smoothing for the speech modality.

    The SER model is loaded lazily on the inference thread rather than in
    __init__, so `start()` returns immediately and the dashboard can show
    "loading model" instead of freezing for ~8 s on first run.
    """

    def __init__(
        self,
        shared,
        cfg=None,
        recognizer=None,
        detector=None,
        capture=None,
        inference_log: InferenceLog | None = None,
    ) -> None:
        self.cfg = (cfg or get_config()).speech
        self.shared = shared

        self._recognizer = recognizer          # injected in tests; else built lazily
        self._detector = detector
        self._log = inference_log if inference_log is not None else InferenceLog()

        self.capture = capture or MicCapture(
            sample_rate=self.cfg.sample_rate, chunk_size=CHUNK_SIZE,
            device=self.cfg.device,
        )
        self.buffer = AudioWindowBuffer(
            sample_rate=self.cfg.sample_rate,
            window_seconds=self.cfg.window_seconds,
            chunk_size=CHUNK_SIZE,
        )
        self._ema = EmaSmoother(self.cfg.smoothing_alpha, self.cfg.stale_seconds)

        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._state_lock = threading.Lock()

        # Observable status, for the dashboard.
        self.model_ready = False
        self.last_error: str | None = None
        self.inferences = 0
        self.skipped_windows = 0
        self.last_latency_ms: float | None = None

    # ------------------------------------------------------------------ lifecycle
    @property
    def is_running(self) -> bool:
        return bool(self._threads) and not self._stop.is_set()

    @property
    def device(self) -> int | str | None:
        """The input device capture is bound to. None = system default."""
        return getattr(self.capture, "device", None)

    def set_device(self, device: int | str | None) -> None:
        """Switch microphone, restarting capture if it was already listening.

        The stream has to be torn down and reopened — PortAudio binds the device
        at open time. Restarting also drops the ring buffer and the EMA, which is
        correct rather than incidental: audio from two different microphones must
        never end up spliced into one 4 s analysis window.

        Raises AudioDeviceError if the new device cannot be opened; the pipeline
        is left stopped in that case, with the selection applied, so the user can
        pick a different one rather than being silently reverted.
        """
        if device == self.device:
            return
        was_running = self.is_running
        if was_running:
            self.stop()
        self.capture.set_device(device)
        if was_running:
            self.start()

    def start(self) -> None:
        """Open the mic and spawn both threads. Raises AudioDeviceError if the
        device cannot be opened, so the UI can show a real reason."""
        if self.is_running:
            return
        self._stop.clear()
        self.last_error = None
        self.buffer.clear()
        self._ema.reset()

        self.capture.start()   # may raise AudioDeviceError — let it surface

        self._threads = [
            threading.Thread(target=self._ingest_loop, name="speech-ingest", daemon=True),
            threading.Thread(target=self._inference_loop, name="speech-worker", daemon=True),
        ]
        for t in self._threads:
            t.start()

        with self.shared.lock:
            self.shared.speech_listening = True

    def stop(self) -> None:
        """Close the mic and wind both threads down. Idempotent."""
        self._stop.set()
        try:
            self.capture.stop()
        except Exception:
            pass
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []
        self.buffer.clear()
        self._ema.reset()
        if self._detector is not None:
            self._detector.reset()   # LSTM state must not survive the gap
        with self.shared.lock:
            self.shared.speech_listening = False
            self.shared.speech_vad_active = False

    # ------------------------------------------------------------------ threads
    def _ingest_loop(self) -> None:
        """Drain captured chunks, tag each with a VAD verdict, feed the ring."""
        try:
            detector = self._ensure_detector()
        except Exception as e:
            self._fail(f"VAD unavailable: {e}")
            return

        while not self._stop.is_set():
            chunk = self.capture.read(timeout=0.25)
            if chunk is None:
                continue
            ts = time.monotonic()
            try:
                is_speech, _prob = detector.is_speech(chunk)
            except Exception:
                # A bad chunk must not stop capture; treat it as non-speech.
                is_speech = False
            try:
                self.buffer.append(chunk, is_speech, ts)
            except ValueError:
                # Device handed us an odd block size — drop it rather than
                # corrupt the window's sample alignment.
                continue

    def _inference_loop(self) -> None:
        """Once per hop: snapshot the newest window, gate it, score it, publish."""
        try:
            recognizer = self._ensure_recognizer()
        except Exception as e:
            self._fail(f"SER model failed to load: {e}")
            return
        self.model_ready = True

        hop = self.cfg.hop_seconds
        deadline = time.monotonic() + hop

        while not self._stop.is_set():
            now = time.monotonic()
            if now < deadline:
                self._stop.wait(min(0.05, deadline - now))
                continue

            # If we fell more than a hop behind, skip the missed windows outright
            # rather than working through a backlog that is already stale.
            behind = now - deadline
            missed = int(behind // hop) if hop > 0 else 0
            if missed:
                self.skipped_windows += missed
            deadline += hop * (1 + missed)

            try:
                self._score_once(recognizer)
            except Exception as e:                       # pragma: no cover - guard
                self.last_error = f"{type(e).__name__}: {e}"

    # ------------------------------------------------------------------ one window
    def _score_once(self, recognizer) -> None:
        window = self.buffer.snapshot()
        if window is None or window.fill_fraction < MIN_FILL_FRACTION:
            return

        vad_active = window.speech_fraction >= self.cfg.vad_min_active_fraction

        with self.shared.lock:
            self.shared.speech_vad_active = vad_active

        if not vad_active:
            # Silence is the common case; skipping inference here is the whole
            # point of running VAD first.
            self._log.append(
                ts=window.window_end, event="skipped_silence",
                window_start=window.window_start, window_end=window.window_end,
                vad_active=False, vad_active_fraction=round(window.speech_fraction, 4),
                model=recognizer.model_name,
            )
            return

        t0 = time.perf_counter()
        prediction = recognizer.predict(window.audio)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if prediction is None:
            return

        raw_label, raw_conf, raw_probs = prediction
        smoothed = self._ema.update(raw_probs, window.window_end)
        label = max(smoothed, key=smoothed.get)
        confidence = float(smoothed[label])

        result = SpeechEmotionResult(
            label=label,
            confidence=confidence,
            probabilities=smoothed,
            vad_active_fraction=window.speech_fraction,
            window_start=window.window_start,
            window_end=window.window_end,
            ts=time.monotonic(),
        )
        with self.shared.lock:
            self.shared.latest_speech_emotion = result
            self.shared.speech_trend.append((result.ts, label, confidence))

        self.inferences += 1
        self.last_latency_ms = latency_ms

        self._log.append(
            ts=result.ts, event="inference",
            window_start=window.window_start, window_end=window.window_end,
            label=label, confidence=round(confidence, 4),
            raw_label=raw_label, raw_confidence=round(raw_conf, 4),
            probabilities={k: round(v, 4) for k, v in smoothed.items()},
            raw_probabilities={k: round(v, 4) for k, v in raw_probs.items()},
            vad_active=True, vad_active_fraction=round(window.speech_fraction, 4),
            latency_ms=round(latency_ms, 1),
            model=recognizer.model_name, backend=recognizer.backend,
            low_confidence=confidence < self.cfg.confidence_threshold,
            dropped_chunks=self.capture.dropped_chunks,
            skipped_windows=self.skipped_windows,
        )

    # ------------------------------------------------------------------ helpers
    def _ensure_detector(self):
        with self._state_lock:
            if self._detector is None:
                from cvem.speech.vad import SpeechDetector

                self._detector = SpeechDetector(
                    sample_rate=self.cfg.sample_rate, threshold=self.cfg.vad_threshold,
                )
            return self._detector

    def _ensure_recognizer(self):
        with self._state_lock:
            if self._recognizer is None:
                from cvem.speech.ser import SpeechEmotionRecognizer

                self._recognizer = SpeechEmotionRecognizer(
                    model_name=self.cfg.model_name, num_threads=self.cfg.num_threads,
                )
            return self._recognizer

    def _fail(self, message: str) -> None:
        self.last_error = message
        self._stop.set()
        try:
            self.capture.stop()
        except Exception:
            pass
        with self.shared.lock:
            self.shared.speech_listening = False


__all__ = ["SpeechPipeline", "EmaSmoother", "AudioDeviceError"]
