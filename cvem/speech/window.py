"""Sliding audio window — the pure, testable core of the speech pipeline.

Holds the most recent `window_seconds` of audio as fixed-size chunks, each
paired with the VAD verdict computed for it when it arrived. Two consequences,
both deliberate:

  * VAD runs once per chunk, not once per window. Windows overlap by 75 % at a
    4 s / 1 s hop, so re-running VAD per window would do the same work 4 times.
  * The speech fraction of a window is then just a mean over stored verdicts.

No audio is ever written to disk (NFR-02); this buffer is the only place raw
samples exist, and it is bounded and in-memory.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AudioWindow:
    """One analysis window, ready for the SER model."""
    audio: np.ndarray       # float32, mono, `sample_rate` Hz
    speech_fraction: float  # 0..1 of chunks the VAD marked as speech
    fill_fraction: float    # 0..1 of the nominal window that is actually populated
    window_start: float     # time.monotonic() seconds
    window_end: float


class AudioWindowBuffer:
    """Thread-safe ring of (chunk, speech_flag). Producer: audio ingest thread.
    Consumer: the inference thread, once per hop."""

    def __init__(self, sample_rate: int, window_seconds: float, chunk_size: int) -> None:
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.window_seconds = window_seconds
        # Round up so the buffer can always cover a full window.
        self._maxlen = max(1, math.ceil(window_seconds * sample_rate / chunk_size))
        self._lock = threading.Lock()
        self._chunks: deque[np.ndarray] = deque(maxlen=self._maxlen)
        self._speech: deque[bool] = deque(maxlen=self._maxlen)
        self._last_ts: float = 0.0

    @property
    def capacity_chunks(self) -> int:
        return self._maxlen

    def append(self, chunk: np.ndarray, is_speech: bool, ts: float) -> None:
        """Add one chunk. `ts` is the time.monotonic() reading when it was captured."""
        if chunk.shape[0] != self.chunk_size:
            raise ValueError(f"expected {self.chunk_size}-sample chunk, got {chunk.shape[0]}")
        with self._lock:
            self._chunks.append(np.asarray(chunk, dtype=np.float32))
            self._speech.append(bool(is_speech))
            self._last_ts = ts

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._speech.clear()
            self._last_ts = 0.0

    def snapshot(self) -> AudioWindow | None:
        """Copy out the current window. None if nothing has been captured yet.

        `window_start` is derived from the actual sample count rather than from a
        stored per-chunk timestamp, so it cannot drift away from the audio it
        describes even if the ingest thread is briefly delayed.
        """
        with self._lock:
            if not self._chunks:
                return None
            audio = np.concatenate(self._chunks)
            speech_fraction = float(np.mean(self._speech))
            window_end = self._last_ts

        duration = audio.shape[0] / self.sample_rate
        return AudioWindow(
            audio=audio,
            speech_fraction=speech_fraction,
            fill_fraction=min(1.0, duration / self.window_seconds),
            window_start=window_end - duration,
            window_end=window_end,
        )
