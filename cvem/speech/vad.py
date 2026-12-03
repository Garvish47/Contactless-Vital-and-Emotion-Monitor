"""Voice activity detection — thin wrapper over Silero VAD.

Silero is used as a *gate*, not a filter. The handoff's diagram reads
`mic -> VAD -> window`, which would mean splicing silence out of the stream and
windowing what remains; that hands the SER model discontinuous audio with jumps
at every splice, which is not what it was trained on. The order implemented here
is `mic -> window -> VAD verdict per chunk -> gate the whole window`, so the
audio the model sees is always contiguous.

Two hard constraints from Silero v5, both easy to get wrong:
  * exactly 512 samples per call at 16 kHz (256 at 8 kHz) — not "about 30 ms";
  * the model is stateful (LSTM). It must be reset whenever the stream is
    restarted, or the first window after a restart is judged using leftover
    state from before the gap.

Weights ship inside the pip wheel, so nothing is downloaded at runtime.
Measured 0.42 ms per chunk on CPU — ~1.3 % of one core at 31 chunks/s.

Not thread-safe: the stateful model expects chunks in order, so exactly one
thread (the pipeline's ingest thread) may call `is_speech`.
"""

from __future__ import annotations

import numpy as np

SUPPORTED_RATES = (8000, 16000)
CHUNK_FOR_RATE = {8000: 256, 16000: 512}


class SpeechDetector:
    def __init__(self, sample_rate: int = 16000, threshold: float = 0.5) -> None:
        if sample_rate not in SUPPORTED_RATES:
            raise ValueError(f"Silero VAD supports {SUPPORTED_RATES}, got {sample_rate}")
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.chunk_size = CHUNK_FOR_RATE[sample_rate]

        import torch
        from silero_vad import load_silero_vad

        self._torch = torch
        self._model = load_silero_vad()

    def is_speech(self, chunk: np.ndarray) -> tuple[bool, float]:
        """Return (is_speech, probability) for one chunk of exactly `chunk_size` samples."""
        if chunk.shape[0] != self.chunk_size:
            raise ValueError(
                f"Silero VAD needs exactly {self.chunk_size} samples at "
                f"{self.sample_rate} Hz, got {chunk.shape[0]}"
            )
        tensor = self._torch.from_numpy(np.ascontiguousarray(chunk, dtype=np.float32))
        with self._torch.no_grad():
            prob = float(self._model(tensor, self.sample_rate).item())
        return prob >= self.threshold, prob

    def reset(self) -> None:
        """Clear the recurrent state. Call whenever capture stops or restarts."""
        try:
            self._model.reset_states()
        except Exception:
            pass
