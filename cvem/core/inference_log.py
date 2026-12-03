"""Per-inference diagnostic log — append-only JSONL on disk.

Separate from `logger.SessionLogger` on purpose, because they answer different
questions and have incompatible shapes:

  SessionLogger      the session summary the user exports. One row per second,
                     held in memory, written when the user clicks Export.
  InferenceLog       the debugging trace. Every SER inference with its window
                     bounds, full probability vector, VAD state and latency,
                     flushed to disk as it happens.

Putting the second into the first would mean a probability vector per row
accumulating in RAM for the whole session and vanishing if the process dies —
exactly when the log matters most. Writing straight to disk costs one small
append per second and survives a crash.

Privacy (NFR-02) is unchanged: derived metrics only. No audio samples are ever
written here, only statistics computed from them.

Clock: `ts` is `time.monotonic()` like every other timestamp in the system; a
wall-clock `ts_epoch` is written alongside it using the same anchor conversion
as `logger.py`, so a log line can be located in real time without giving up the
monotonic guarantee.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_LOG_DIR = os.path.join(_PROJECT_ROOT, "logs")


class InferenceLog:
    """Thread-safe JSONL writer with size-based rotation.

    Rotation is deliberately dumb — one rollover to `<name>.1` at the limit.
    A long session cannot fill a disk, and nobody needs a ten-generation
    history of a debug trace.
    """

    def __init__(
        self,
        filename: str = "speech_inference.jsonl",
        log_dir: str = DEFAULT_LOG_DIR,
        max_bytes: int = 16 * 1024 * 1024,
    ) -> None:
        self._lock = threading.Lock()
        self._max_bytes = max_bytes
        self.path = os.path.join(log_dir, filename)
        os.makedirs(log_dir, exist_ok=True)

        # Anchor both clocks together so monotonic -> epoch conversion is drift-free.
        self._mono_anchor = time.monotonic()
        self._epoch_anchor = time.time()
        self._written = 0
        self._failed = False

    def append(self, **fields: Any) -> None:
        """Write one record. Never raises — a broken debug log must not stop capture."""
        ts = fields.get("ts")
        if ts is None:
            ts = time.monotonic()
            fields["ts"] = ts
        fields["ts_epoch"] = self._epoch_anchor + (ts - self._mono_anchor)

        try:
            line = json.dumps(fields, default=str)
        except Exception:
            return

        with self._lock:
            try:
                self._rotate_if_needed()
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
                self._written += 1
                self._failed = False
            except Exception:
                # Disk full, permissions, file locked by a viewer — degrade silently
                # but remember it, so the dashboard can say the trace is incomplete.
                self._failed = True

    def _rotate_if_needed(self) -> None:
        try:
            if os.path.exists(self.path) and os.path.getsize(self.path) >= self._max_bytes:
                backup = self.path + ".1"
                if os.path.exists(backup):
                    os.remove(backup)
                os.replace(self.path, backup)
        except OSError:
            pass

    @property
    def written(self) -> int:
        with self._lock:
            return self._written

    @property
    def degraded(self) -> bool:
        """True if the most recent write failed."""
        with self._lock:
            return self._failed
