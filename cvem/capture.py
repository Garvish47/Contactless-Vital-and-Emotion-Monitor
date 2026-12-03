"""Camera capture — a background thread that owns the OpenCV device.

Replaces the streamlit-webrtc path. That path moved every frame through four
codec operations (browser VP8 encode -> aiortc decode -> callback -> re-encode
-> browser decode) to carry an image from a device on this machine into a
process on this machine. Reading the device directly costs one memcpy.

The thread keeps only the *newest* frame. It never queues: a consumer that falls
behind must skip frames, not work through a backlog that is already stale — the
same drop-on-backlog rule `speech/pipeline.py` applies to audio windows.

`cap.read()` blocks until the driver has a frame, so the loop is self-pacing at
the device's native rate and needs no sleep.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

# Media Foundation first. An earlier version preferred DirectShow because it
# reached its first frame in 47 ms against MSMF's ~250 ms — which turned out to
# be the wrong thing to measure entirely. On this machine DirectShow later
# settled into delivering 1.0 fps (read() median 1011 ms) while MSMF held 29.8
# fps, and DirectShow silently ignores both CAP_PROP_FPS and CAP_PROP_BUFFERSIZE
# (each reads back as -1). That second point matters more than the throughput:
# BUFFERSIZE=1 is what bounds latency to a single frame, so under DirectShow the
# central guarantee of this module was quietly not in force.
#
# A 200 ms difference in startup is worth nothing next to either.
_BACKENDS = (cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY)

# A freshly-opened device returns empty grabs for a few reads while it exposes.
_WARMUP_TRIES = 30
_WARMUP_SLEEP = 0.05

# A backend is rejected if it cannot sustain this. Set well below the 30 fps
# target so an ordinary slow frame never trips it, but far above the 1 fps a
# degraded backend delivers — the two cases are three orders apart, not close.
_MIN_ACCEPTABLE_FPS = 10.0
_PROBE_FRAMES = 5
_PROBE_MAX_SECONDS = 1.5


class CameraError(RuntimeError):
    """The camera could not be opened, or stopped delivering frames."""


@dataclass
class Frame:
    """One captured frame and the monotonic instant it was grabbed."""
    image: np.ndarray
    ts: float
    index: int


def list_cameras(max_index: int = 5) -> list[tuple[int, str]]:
    """Probe device indices that actually deliver a frame.

    There is no portable way to enumerate cameras through OpenCV, so this opens
    each index and tries to read. Slow (~0.3 s per present device), so call it
    when populating a picker, not on a timer.
    """
    found: list[tuple[int, str]] = []
    for index in range(max_index):
        cap = cv2.VideoCapture(index, _BACKENDS[0])
        try:
            if not cap.isOpened():
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            found.append((index, f"Camera {index} ({w}x{h})"))
        finally:
            cap.release()
    return found


class CameraCapture:
    """Owns one cv2.VideoCapture and publishes the newest frame.

    Start/stop are idempotent. Every failure mode is observable rather than
    fatal: `last_error` is set and `is_running` goes False, so the UI can report
    a dead camera instead of vanishing.
    """

    def __init__(
        self,
        device: int = 0,
        width: int = 640,
        height: int = 480,
        fps: float = 30.0,
    ) -> None:
        self.device = device
        self.width = width
        self.height = height
        self.target_fps = fps

        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()

        self._frame: Frame | None = None
        self._count = 0

        # Observable status.
        self.last_error: str | None = None
        self.dropped_reads = 0
        self.backend_name: str = "-"          # which backend actually won
        self.measured_open_fps: float = 0.0   # rate it proved at open time
        self.buffersize_honoured: bool = False
        self._fps_window: list[float] = []

    # ------------------------------------------------------------------ status
    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop.is_set()

    @property
    def frame_count(self) -> int:
        with self._lock:
            return self._count

    @property
    def fps(self) -> float:
        """Measured capture rate over the last ~2 s, 0.0 before enough samples."""
        with self._lock:
            stamps = list(self._fps_window)
        if len(stamps) < 2:
            return 0.0
        span = stamps[-1] - stamps[0]
        return (len(stamps) - 1) / span if span > 0 else 0.0

    def read(self) -> Frame | None:
        """The newest frame, or None if nothing has been captured yet.

        Returns the same Frame repeatedly if the consumer outruns the camera.
        Callers that care use `Frame.index` to tell a new frame from a repeat.
        """
        with self._lock:
            return self._frame

    # ------------------------------------------------------------------ lifecycle
    @staticmethod
    def _probe_rate(cap: cv2.VideoCapture) -> float:
        """Measured delivery rate over a few frames. 0.0 if it stops delivering.

        Time-capped, so probing a backend stuck at 1 fps costs 1.5 s rather than
        the 5 s that waiting for five frames would.
        """
        deadline = time.perf_counter() + _PROBE_MAX_SECONDS
        got = 0
        t0 = time.perf_counter()
        while got < _PROBE_FRAMES and time.perf_counter() < deadline:
            ok, frame = cap.read()
            if ok and frame is not None:
                got += 1
        elapsed = time.perf_counter() - t0
        return got / elapsed if got and elapsed > 0 else 0.0

    def _open(self) -> cv2.VideoCapture:
        """Open the first backend that both delivers frames and keeps up.

        Backends are validated rather than trusted. A hardcoded preference is a
        guess about someone else's driver stack, and this one was wrong on the
        machine it was written on within a single afternoon.
        """
        last_exc: str = "no backend succeeded"
        rejected: list[str] = []

        for backend in _BACKENDS:
            cap = cv2.VideoCapture(self.device, backend)
            if not cap.isOpened():
                cap.release()
                last_exc = f"device {self.device} would not open"
                continue

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.target_fps)
            # A 1-frame driver buffer keeps latency at one frame. Without it the
            # driver queues, and every consumer sees the camera lagging reality.
            # Not every backend honours it — see _BACKENDS.
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            warmed = False
            for _ in range(_WARMUP_TRIES):
                ok, frame = cap.read()
                if ok and frame is not None:
                    warmed = True
                    break
                time.sleep(_WARMUP_SLEEP)

            if not warmed:
                cap.release()
                last_exc = f"device {self.device} opened but delivered no frames"
                continue

            rate = self._probe_rate(cap)
            if rate < _MIN_ACCEPTABLE_FPS:
                # Delivering, but far too slowly to be usable. Fall through to
                # the next backend instead of shipping a 1 fps "live" feed.
                rejected.append(f"{self._backend_name(backend)} {rate:.1f}fps")
                cap.release()
                last_exc = (
                    f"device {self.device}: no backend reached "
                    f"{_MIN_ACCEPTABLE_FPS:.0f} fps ({', '.join(rejected)})"
                )
                continue

            self.backend_name = self._backend_name(backend)
            self.measured_open_fps = rate
            self.buffersize_honoured = cap.get(cv2.CAP_PROP_BUFFERSIZE) == 1
            if rejected:
                self.last_error = f"fell back past {', '.join(rejected)}"
            return cap

        raise CameraError(last_exc)

    @staticmethod
    def _backend_name(backend: int) -> str:
        return {
            cv2.CAP_MSMF: "MSMF", cv2.CAP_DSHOW: "DSHOW", cv2.CAP_ANY: "ANY",
        }.get(backend, str(backend))

    def _open_guarded(self, timeout: float = 10.0) -> cv2.VideoCapture:
        """`_open` with a wall-clock limit.

        `cv2.VideoCapture(...)` does not fail when another application already
        holds the device — on Windows it can block inside the driver
        indefinitely. Called straight from a button handler that would freeze the
        whole window, which is the worst possible way to report "Zoom has your
        webcam". Opening on a throwaway thread turns that hang into an error.
        """
        outcome: dict = {}
        abandoned = threading.Event()

        def attempt() -> None:
            try:
                cap = self._open()
            except BaseException as e:      # noqa: BLE001 - re-raised on the caller
                outcome["error"] = e
                return
            if abandoned.is_set():
                # We already gave up and reported failure. Releasing here stops
                # a late success from leaking the device for the process's life.
                cap.release()
            else:
                outcome["cap"] = cap

        worker = threading.Thread(target=attempt, name="camera-open", daemon=True)
        worker.start()
        worker.join(timeout)

        if worker.is_alive():
            abandoned.set()
            raise CameraError(
                f"camera {self.device} did not respond within {timeout:.0f}s — "
                "another application is probably using it"
            )
        if "error" in outcome:
            raise outcome["error"]
        return outcome["cap"]

    def start(self) -> None:
        """Open the device and begin capturing. Raises CameraError if it fails."""
        if self.is_running:
            return
        self._stop.clear()
        self.last_error = None

        try:
            self._cap = self._open_guarded()
        except CameraError as e:
            self.last_error = str(e)
            raise

        self._thread = threading.Thread(target=self._loop, name="camera-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Release the device and wind the thread down. Idempotent."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        with self._lock:
            self._frame = None

    def set_device(self, device: int) -> None:
        """Switch cameras, restarting capture if it was already running."""
        if device == self.device:
            return
        was_running = self.is_running
        if was_running:
            self.stop()
        self.device = device
        if was_running:
            self.start()

    # ------------------------------------------------------------------ thread
    def _loop(self) -> None:
        cap = self._cap
        assert cap is not None
        consecutive_failures = 0

        while not self._stop.is_set():
            ok, image = cap.read()
            if not ok or image is None:
                # A single dropped read is normal; a sustained run means the
                # device is gone (unplugged, or grabbed by another process).
                self.dropped_reads += 1
                consecutive_failures += 1
                if consecutive_failures >= 60:
                    self.last_error = "camera stopped delivering frames"
                    break
                time.sleep(0.01)
                continue

            consecutive_failures = 0
            now = time.monotonic()
            with self._lock:
                self._count += 1
                self._frame = Frame(image=image, ts=now, index=self._count)
                self._fps_window.append(now)
                # Keep roughly the last 2 s of stamps for the rate estimate.
                cutoff = now - 2.0
                while self._fps_window and self._fps_window[0] < cutoff:
                    self._fps_window.pop(0)

        self._stop.set()


__all__ = ["CameraCapture", "CameraError", "Frame", "list_cameras"]
