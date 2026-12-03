"""EegWorker: the EEG thread. Read the headset, publish once a second.

Same shape as the camera and speech workers: constructed by the dashboard,
started only when the user presses Connect (decided 2026-11-29), stopped on
Disconnect or shutdown, and errors reported through `last_error` instead of
taking the app down.

All the logic lives in EegEstimator; this file is only the loop and the
hand-off into SharedState. The estimator (and so the session baseline)
survives Disconnect/Connect; `rebaseline()` starts a new one for a new subject.
"""

from __future__ import annotations

import dataclasses
import threading
import time

from cvem.core.config import EegConfig
from cvem.eeg.estimator import EegEstimator
from cvem.eeg.source import EegSource, open_source
from cvem.state import SharedState

PUBLISH_PERIOD_S = 1.0
READ_TIMEOUT_S = 0.25      # keeps stop() responsive and publishing on time during a disconnect


class EegWorker:
    def __init__(self, shared: SharedState, cfg: EegConfig) -> None:
        self.shared = shared
        self.cfg = cfg
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._source: EegSource | None = None
        self.source_name = ""
        self.last_error: str | None = None
        self.samples = 0
        self.updates = 0
        self.estimator = EegEstimator(cfg)

    # -- settings the dashboard changes -----------------------------------------
    @property
    def source_kind(self) -> str:
        return self.cfg.source

    @property
    def scenario(self) -> str:
        return self.cfg.synthetic.scenario

    def configure(self, **changes) -> None:
        """Change source settings; a running worker restarts to apply them.

        Accepts EegConfig fields (source=, ...) and `scenario=` for the simulator.
        """
        scenario = changes.pop("scenario", None)
        cfg = dataclasses.replace(self.cfg, **changes)
        if scenario is not None:
            cfg = dataclasses.replace(cfg, synthetic=dataclasses.replace(cfg.synthetic, scenario=scenario))
        was_running = self.is_running
        if was_running:
            self.stop()
        self.cfg = cfg
        self.estimator = EegEstimator(cfg)   # new settings, new baseline
        if was_running:
            self.start()

    # -- lifecycle ----------------------------------------------------------------
    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop.is_set()

    def start(self) -> None:
        """Open the source on the caller's thread so a bad port fails the click, not silently."""
        if self.is_running:
            return
        source = open_source(self.cfg)
        source.open()
        self._source = source
        self.source_name = source.name
        self.last_error = None
        self._stop.clear()
        with self.shared.lock:
            self.shared.eeg_running = True
            self.shared.latest_eeg = None
        self._thread = threading.Thread(target=self._loop, name="eeg-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._thread = None
        if self._source is not None:
            try:
                self._source.close()
            except Exception:       # pragma: no cover - closing must not raise into the UI
                pass
            self._source = None
        with self.shared.lock:
            self.shared.eeg_running = False
            self.shared.latest_eeg = None

    def rebaseline(self) -> None:
        """Start a fresh session baseline (new subject). Takes effect on the next update."""
        self.estimator.reset_baseline()

    # -- loop -----------------------------------------------------------------------
    def _loop(self) -> None:
        est = self.estimator
        est.reset(keep_baseline=True)
        next_publish = time.monotonic() + PUBLISH_PERIOD_S
        while not self._stop.is_set():
            try:
                sample = self._source.read(timeout=READ_TIMEOUT_S)
            except Exception as e:
                # A device that throws (headset out of range) ends the session;
                # the tile shows the error and fusion drops EEG.
                self.last_error = f"{type(e).__name__}: {e}"
                break
            if sample is not None:
                est.push(sample)
                self.samples += 1

            now = time.monotonic()
            if now >= next_publish:
                next_publish += PUBLISH_PERIOD_S
                if next_publish < now:
                    next_publish = now + PUBLISH_PERIOD_S
                try:
                    state = est.update(now)
                except Exception as e:      # pragma: no cover - one bad estimate is not fatal
                    self.last_error = f"{type(e).__name__}: {e}"
                    continue
                with self.shared.lock:
                    self.shared.latest_eeg = state
                self.updates += 1

        with self.shared.lock:
            self.shared.eeg_running = False
            self.shared.latest_eeg = None


__all__ = ["EegWorker"]
