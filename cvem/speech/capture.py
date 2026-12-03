"""Microphone capture — sounddevice (PortAudio) at 16 kHz mono float32.

Why sounddevice and not streamlit-webrtc's audio track: the speech pipeline then
runs headless. It can be exercised from a test or a script without a browser
session, which is what makes the module debuggable on its own. The cost is that
audio comes from the *server's* default input device while video comes from the
*browser* — fine for CVEM, which is local-only by design (NFR-02), but it does
mean the app is same-machine-only.

On the "capture at 16 kHz, never resample" rule: honoured here, but note it is
partly delegated rather than achieved. Windows WASAPI shared mode runs the
device at its own rate (usually 44.1/48 kHz) and resamples in the OS. Asking
PortAudio for 16 kHz gets a good resampler, not a 16 kHz ADC. That is fine — it
just isn't the same thing the phrase suggests.

The PortAudio callback runs on a realtime-ish thread: it copies and enqueues,
nothing more. VAD and inference happen downstream (see pipeline.py).
"""

from __future__ import annotations

import queue
import threading

import numpy as np

CHUNK_SIZE = 512   # Silero VAD requires exactly 512 samples at 16 kHz (32 ms)


class AudioDeviceError(RuntimeError):
    """Raised when the microphone cannot be opened — surfaced to the UI, never swallowed."""


class MicCapture:
    """Opens the default input device and streams fixed-size mono chunks.

    The queue is bounded and drops the *oldest* chunk on overflow: if the
    consumer stalls, we would rather lose old audio than grow without limit or
    block the audio thread.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_size: int = CHUNK_SIZE,
        device: int | str | None = None,
        max_queued_chunks: int = 256,   # ~8 s at 16 kHz/512
    ) -> None:
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.device = device
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=max_queued_chunks)
        self._stream = None
        self._lock = threading.Lock()
        self.dropped_chunks = 0     # queue overflow — consumer too slow
        self.overflow_events = 0    # PortAudio input overflow — OS-level loss

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        """Open the stream. Idempotent. Raises AudioDeviceError with a usable message."""
        with self._lock:
            if self._stream is not None:
                return
            try:
                import sounddevice as sd
            except Exception as e:  # pragma: no cover - import guard
                raise AudioDeviceError(f"sounddevice unavailable: {e}") from e

            def callback(indata, frames, time_info, status):
                if status:
                    self.overflow_events += 1
                # indata is (frames, channels); copy — PortAudio reuses the buffer.
                chunk = np.ascontiguousarray(indata[:, 0], dtype=np.float32).copy()
                try:
                    self._queue.put_nowait(chunk)
                except queue.Full:
                    try:
                        self._queue.get_nowait()      # drop oldest
                        self._queue.put_nowait(chunk)
                    except queue.Empty:               # pragma: no cover - race
                        pass
                    self.dropped_chunks += 1

            try:
                self._stream = sd.InputStream(
                    samplerate=self.sample_rate,
                    blocksize=self.chunk_size,
                    channels=1,
                    dtype="float32",
                    device=self.device,
                    callback=callback,
                )
                self._stream.start()
            except Exception as e:
                self._stream = None
                raise AudioDeviceError(
                    f"could not open microphone at {self.sample_rate} Hz mono: {e}"
                ) from e

    def stop(self) -> None:
        """Close the stream and discard buffered audio. Idempotent."""
        with self._lock:
            stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._stream is not None

    def set_device(self, device: int | str | None) -> None:
        """Choose the input device. Only valid while stopped.

        PortAudio binds the device when the stream opens, so there is no way to
        switch under a live stream — the caller must stop() first. Raising here
        rather than silently deferring keeps the UI from showing a device that
        is not the one being recorded.
        """
        with self._lock:
            if self._stream is not None:
                raise AudioDeviceError("cannot change device while the stream is open")
            self.device = device

    # ------------------------------------------------------------------ consumption
    def read(self, timeout: float = 0.5) -> np.ndarray | None:
        """Block for the next chunk. None on timeout (so callers stay interruptible)."""
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    @property
    def queued_chunks(self) -> int:
        return self._queue.qsize()


def describe_default_input() -> str:
    """Human-readable default input device, for the dashboard. Never raises."""
    try:
        import sounddevice as sd

        info = sd.query_devices(kind="input")
        return f"{info['name']} ({int(info['default_samplerate'])} Hz native)"
    except Exception as e:
        return f"unavailable ({e})"


# PortAudio exposes one entry per (physical device x host API), so a laptop with
# three microphones shows twenty-odd choices. Everything below exists to get back
# to the handful a user would recognise — the list Windows' own sound settings
# shows, not PortAudio's cross product.

# Host APIs, best first. Both DirectSound and MME open 16 kHz reliably; DS is
# preferred only because MME truncates device names to 31 characters. WASAPI and
# WDM-KS are tried last, not excluded: on this machine they refuse a 16 kHz
# stream, but that is a property of these drivers, not of the APIs.
_API_PREFERENCE = ("Windows DirectSound", "MME", "Windows WASAPI", "Windows WDM-KS")

# Host-API default routers, not real hardware. "System default" already occupies
# this role in the dropdown, and listing them again just adds choices that behave
# identically to it. Matched loosely; an unrecognised one costs one extra entry.
_ROUTER_NAMES = ("microsoft sound mapper", "primary sound capture driver")

# Two entries are the same microphone if one name is a prefix of the other —
# that is exactly the MME truncation ("External Microphone (Realtek(R)" vs
# "External Microphone (Realtek(R) Audio)"). Require a decent overlap first so
# that short generic names cannot swallow unrelated devices.
_MIN_PREFIX_MATCH = 10


def _probe_opens(sd, index: int, sample_rate: int) -> bool:
    """True if this device really opens for capture at `sample_rate`.

    `check_input_settings` is not usable for this. It passes for WDM-KS devices
    that then fail on open (measured: indices 32 and 37 on the dev machine), so
    the only trustworthy probe is opening the stream and closing it again.
    """
    try:
        stream = sd.InputStream(
            samplerate=sample_rate, blocksize=CHUNK_SIZE, channels=1,
            dtype="float32", device=index,
        )
    except Exception:
        return False
    try:
        stream.start()
        stream.stop()
    except Exception:
        return False
    finally:
        try:
            stream.close()
        except Exception:
            pass
    return True


def list_input_devices(sample_rate: int = 16000) -> list[tuple[int, str]]:
    """(index, label) for each *distinct, working* microphone. Never raises.

    Duplicates of one physical device are collapsed to a single entry, and each
    surviving entry has been opened at `sample_rate` to prove it works — so the
    dropdown offers only devices that will actually record, the way a video-call
    app lists the two or three microphones you really have.

    Probing costs one stream open per physical device (a few hundred ms in
    total), so callers should cache the result rather than call it per render.
    """
    try:
        import sounddevice as sd

        api_rank = {name: i for i, name in enumerate(_API_PREFERENCE)}
        groups: list[dict] = []

        for index, info in enumerate(sd.query_devices()):
            if info.get("max_input_channels", 0) < 1:
                continue
            name = " ".join(str(info["name"]).split())   # some names embed newlines
            if any(r in name.lower() for r in _ROUTER_NAMES):
                continue
            try:
                api = sd.query_hostapis(info["hostapi"])["name"]
            except Exception:
                api = ""

            key = name.lower()
            for group in groups:
                short = min(key, group["key"], key=len)
                if len(short) >= _MIN_PREFIX_MATCH and (
                    key.startswith(group["key"]) or group["key"].startswith(key)
                ):
                    group["key"] = short                 # keep matching on the truncation
                    if len(name) > len(group["name"]):
                        group["name"] = name             # but display the full name
                    group["candidates"].append((api_rank.get(api, 99), index))
                    break
            else:
                groups.append({
                    "key": key, "name": name,
                    "candidates": [(api_rank.get(api, 99), index)],
                })

        devices: list[tuple[int, str]] = []
        for group in groups:
            for _rank, index in sorted(group["candidates"]):
                if _probe_opens(sd, index, sample_rate):
                    devices.append((index, group["name"]))
                    break
            # No host API could open it — a disconnected jack or a driver that
            # will not do this rate. Offering it would only produce an error.
        return devices
    except Exception:
        return []
