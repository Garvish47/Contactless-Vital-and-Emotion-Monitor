"""Synthetic validation of the speech pipeline's logic — no microphone, no model.

Mirrors tests/test_rppg_synthetic.py: the parts worth testing are the ones CVEM
actually owns. The SER model and Silero are vendored artefacts and are not
retested here; the windowing, the VAD gate, the EMA and the threading hand-off
are ours, and all four are testable with fakes.

Run with:

    python -m pytest tests/test_speech_pipeline.py     # or:
    python tests/test_speech_pipeline.py
"""

import os
import sys
import tempfile
import threading
import time
from dataclasses import replace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from cvem.core.config import load_config
from cvem.core.inference_log import InferenceLog
from cvem.speech.pipeline import EmaSmoother, SpeechPipeline
from cvem.speech.window import AudioWindowBuffer
from cvem.state import SharedState

SR = 16000
CHUNK = 512


# --------------------------------------------------------------------- buffer
def test_buffer_fills_and_reports_duration():
    buf = AudioWindowBuffer(sample_rate=SR, window_seconds=1.0, chunk_size=CHUNK)
    assert buf.snapshot() is None, "empty buffer must report nothing, not a zero window"

    # Half fill.
    for i in range(buf.capacity_chunks // 2):
        buf.append(np.zeros(CHUNK, dtype=np.float32), False, ts=i * 0.032)
    w = buf.snapshot()
    assert w.fill_fraction < 0.9, f"half-full buffer reported fill={w.fill_fraction}"

    # Fill completely.
    for i in range(buf.capacity_chunks):
        buf.append(np.zeros(CHUNK, dtype=np.float32), False, ts=10.0 + i * 0.032)
    w = buf.snapshot()
    assert w.fill_fraction >= 0.99, f"full buffer reported fill={w.fill_fraction}"
    assert abs(w.audio.shape[0] / SR - 1.0) < 0.05, "window duration drifted from 1 s"
    assert abs((w.window_end - w.window_start) - 1.0) < 0.05, "window bounds disagree with audio"


def test_buffer_is_a_ring_and_speech_fraction_tracks_verdicts():
    buf = AudioWindowBuffer(sample_rate=SR, window_seconds=1.0, chunk_size=CHUNK)
    n = buf.capacity_chunks

    # Overfill with an identifiable tail so we can prove the oldest were evicted.
    for i in range(n * 2):
        value = 1.0 if i >= n else 0.0
        buf.append(np.full(CHUNK, value, dtype=np.float32), i >= n, ts=i * 0.032)

    w = buf.snapshot()
    assert w.audio.shape[0] == n * CHUNK, "ring grew past its window"
    assert np.allclose(w.audio, 1.0), "old chunks were not evicted"
    assert w.speech_fraction == 1.0, "speech fraction did not follow the verdicts"

    # Half speech.
    for i in range(n):
        buf.append(np.zeros(CHUNK, dtype=np.float32), i % 2 == 0, ts=100.0 + i * 0.032)
    assert abs(buf.snapshot().speech_fraction - 0.5) < 0.02


def test_buffer_rejects_wrong_chunk_size():
    buf = AudioWindowBuffer(sample_rate=SR, window_seconds=1.0, chunk_size=CHUNK)
    try:
        buf.append(np.zeros(256, dtype=np.float32), True, ts=0.0)
    except ValueError:
        return
    raise AssertionError("a wrong-sized chunk must be rejected, not silently misaligned")


# ------------------------------------------------------------------------ EMA
def test_ema_converges_and_stays_normalised():
    ema = EmaSmoother(alpha=0.3, stale_seconds=5.0)
    target = {"neutral": 0.0, "happy": 1.0, "angry": 0.0, "sad": 0.0}

    first = ema.update(target, ts=0.0)
    assert first["happy"] == 1.0, "first update should adopt the observation outright"

    # Push it toward 'angry' and check it moves gradually, not instantly.
    angry = {"neutral": 0.0, "happy": 0.0, "angry": 1.0, "sad": 0.0}
    out = ema.update(angry, ts=1.0)
    assert 0.2 < out["angry"] < 0.4, f"one EMA step jumped too far: {out['angry']}"

    for t in range(2, 30):
        out = ema.update(angry, ts=float(t))
    assert out["angry"] > 0.95, "EMA never converged on a sustained observation"
    assert abs(sum(out.values()) - 1.0) < 1e-9, "EMA output stopped being a distribution"


def test_ema_resets_after_silence_gap():
    ema = EmaSmoother(alpha=0.3, stale_seconds=5.0)
    happy = {"neutral": 0.0, "happy": 1.0, "angry": 0.0, "sad": 0.0}
    neutral = {"neutral": 1.0, "happy": 0.0, "angry": 0.0, "sad": 0.0}

    for t in range(10):
        ema.update(happy, ts=float(t))

    # Speak again after a long pause: the pre-pause mood must not leak through.
    out = ema.update(neutral, ts=100.0)
    assert out["neutral"] == 1.0, f"stale state survived the gap: {out}"
    assert out["happy"] == 0.0


# ------------------------------------------------------------------- pipeline
class FakeCapture:
    """Stands in for MicCapture.

    Paced at the real chunk rate (32 ms) and cycling through its script, because
    a fake that returns everything instantly would fill the 8-chunk ring and roll
    straight past it before the inference thread's first hop — testing nothing.
    """

    def __init__(self, chunks):
        self._chunks = list(chunks)
        self._i = 0
        self._period = CHUNK / SR
        self._next = None
        self._lock = threading.Lock()
        self.dropped_chunks = 0
        self.started = False

    def start(self):
        self.started = True
        self._next = None

    def stop(self):
        self.started = False

    def read(self, timeout=0.25):
        now = time.monotonic()
        with self._lock:
            if self._next is None:
                self._next = now
            delay = self._next - now
            self._next += self._period
            chunk = self._chunks[self._i % len(self._chunks)]
            self._i += 1
        if delay > 0:
            time.sleep(min(delay, timeout))
        return chunk


class FakeDetector:
    """Speech iff the chunk has non-trivial energy — deterministic, no torch."""

    def __init__(self):
        self.calls = 0

    def is_speech(self, chunk):
        self.calls += 1
        rms = float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)))
        return rms > 0.01, rms

    def reset(self):
        pass


class FakeRecognizer:
    model_name = "fake/ser"
    backend = "fake"

    def __init__(self):
        self.calls = 0

    def predict(self, audio):
        self.calls += 1
        return "angry", 0.9, {"neutral": 0.05, "happy": 0.02, "angry": 0.90, "sad": 0.03}


def _pipeline(chunks, **speech_overrides):
    base = load_config()
    speech = replace(
        base.speech,
        window_seconds=0.256,     # 8 chunks — keeps the test fast
        hop_seconds=0.02,
        vad_min_active_fraction=0.3,
        smoothing_alpha=0.5,
        **speech_overrides,
    )
    cfg = replace(base, speech=speech)

    shared = SharedState()
    recognizer = FakeRecognizer()
    pipe = SpeechPipeline(
        shared,
        cfg=cfg,
        recognizer=recognizer,
        detector=FakeDetector(),
        capture=FakeCapture(chunks),
        inference_log=InferenceLog(log_dir=tempfile.mkdtemp(prefix="cvem_test_")),
    )
    return pipe, shared, recognizer


def _wait(predicate, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_speech_window_produces_a_result():
    loud = [np.full(CHUNK, 0.2, dtype=np.float32) for _ in range(200)]
    pipe, shared, recognizer = _pipeline(loud)
    pipe.start()
    try:
        got = _wait(lambda: shared.latest_speech_emotion is not None)
    finally:
        pipe.stop()

    assert got, "no speech emotion was published for a window full of speech"
    r = shared.latest_speech_emotion
    assert r.label == "angry", f"unexpected label {r.label}"
    assert r.vad_active_fraction > 0.9, f"VAD fraction {r.vad_active_fraction} too low"
    assert r.window_end > r.window_start, "window bounds inverted"
    assert abs(sum(r.probabilities.values()) - 1.0) < 1e-6
    assert recognizer.calls > 0


def test_silence_is_gated_before_inference():
    """The whole point of running VAD first: no model call on silence."""
    quiet = [np.zeros(CHUNK, dtype=np.float32) for _ in range(200)]
    pipe, shared, recognizer = _pipeline(quiet)
    pipe.start()
    try:
        # Give it clearly longer than several hops.
        time.sleep(1.0)
        listening = shared.speech_listening
    finally:
        pipe.stop()

    assert listening, "pipeline should have reported itself as listening"
    assert recognizer.calls == 0, f"model was run on silence {recognizer.calls} times"
    assert shared.latest_speech_emotion is None
    assert shared.speech_vad_active is False


def test_stop_releases_the_microphone():
    loud = [np.full(CHUNK, 0.2, dtype=np.float32) for _ in range(50)]
    pipe, shared, _ = _pipeline(loud)
    pipe.start()
    assert pipe.capture.started is True
    assert shared.speech_listening is True

    pipe.stop()
    assert pipe.capture.started is False, "microphone left open after stop()"
    assert shared.speech_listening is False
    assert pipe.is_running is False


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS  {name}")
            except AssertionError as e:
                failures += 1
                print(f"FAIL  {name}: {e}")
    print(f"\n{'all speech tests passed' if not failures else f'{failures} failure(s)'}")
    sys.exit(1 if failures else 0)
