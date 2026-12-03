"""Speech emotion recognition — the project's interface to whichever SER model
is configured. Nothing outside this file imports speechbrain or transformers.

`predict(audio) -> (label, confidence, probabilities)` deliberately mirrors
`cvem.emotion.EmotionRecognizer.predict`, so both affect modalities present the
same shape to the rest of the system and the full distribution is always
available for the fusion projection (fusion_contract.md §2.2).

Two backends behind one interface, selected by `speech.model_name`:

  speechbrain/...  SpeechBrain wav2vec2-IEMOCAP. 78.7 % reported on IEMOCAP.
  anything else    A plain transformers audio-classification checkpoint, e.g.
                   superb/wav2vec2-base-superb-er. 62.6 % reported.

Benchmarked 2026-08-02 on identical torch 2.8, 4 s window, 4 threads:
404 ms median (p90 457) for SpeechBrain vs 406 ms (p90 483) for transformers —
the same, so the more accurate model is the default and costs nothing.

That equivalence only holds because inference runs under `eval()` + `no_grad()`.
An earlier measurement put SpeechBrain at 1060 ms; that was this file's absence,
not the model's cost — `classify_batch` otherwise builds an autograd graph
through a frozen 94 M-parameter encoder and throws it away. If a future change
makes speech inference suddenly overrun its hop, check that first.

The alternate backend stays because CPU headroom shared with MediaPipe + rPPG is
not yet proven; swapping is a one-line config change rather than a refactor.

Labels are normalised to SPEECH_EMOTION_LABELS here — IEMOCAP ships
`neu/hap/ang/sad`, and letting those spellings escape this module would force
every downstream consumer (and the shared affect_map) to know about them.
"""

from __future__ import annotations

import os

import numpy as np

from cvem.contracts import SPEECH_EMOTION_LABELS
from cvem.core.config import get_config

# cvem/speech/ser.py -> up three levels reaches the project root.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_SAVEDIR = os.path.join(_PROJECT_ROOT, "models", "ser_wav2vec2_iemocap")

# IEMOCAP / SUPERB short forms -> CVEM canonical spelling. Mirrors the
# _LABEL_MAP convention already used in cvem/emotion.py.
_LABEL_MAP = {
    "neu": "neutral",
    "hap": "happy",
    "ang": "angry",
    "sad": "sad",
    # Some checkpoints spell them out; pass those through unchanged.
    "neutral": "neutral",
    "happy": "happy",
    "angry": "angry",
    "anger": "angry",
    "happiness": "happy",
    "sadness": "sad",
    "excited": "happy",   # IEMOCAP's exc class is merged into hap by convention
}

MIN_SAMPLES = 8000   # 0.5 s at 16 kHz — below this the pooled embedding is noise


def _canonical(raw: str) -> str:
    return _LABEL_MAP.get(str(raw).strip().lower(), str(raw).strip().lower())


def _as_probabilities(vec: np.ndarray) -> np.ndarray:
    """Coerce a model output to a probability vector.

    SpeechBrain's `classify_batch` docstring claims log-posteriors while the
    hparams actually apply a plain softmax. Rather than trust either, detect it:
    an all-non-positive vector that does not sum to 1 is log-space.
    """
    vec = np.asarray(vec, dtype=np.float64).ravel()
    if vec.size == 0:
        return vec
    if np.all(vec <= 0.0) and not np.isclose(vec.sum(), 1.0, atol=1e-3):
        vec = np.exp(vec)
    total = vec.sum()
    return vec / total if total > 0 else np.full_like(vec, 1.0 / vec.size)


class SpeechEmotionRecognizer:
    """Loads the configured SER model once and scores fixed-length audio windows."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str = "cpu",
        savedir: str | None = None,
        num_threads: int | None = None,
    ) -> None:
        self.model_name = model_name or get_config().speech.model_name
        self.device = device
        self.backend = "speechbrain" if self.model_name.startswith("speechbrain/") else "transformers"

        import torch

        self._torch = torch
        if num_threads:
            torch.set_num_threads(num_threads)

        if self.backend == "speechbrain":
            self._load_speechbrain(savedir or DEFAULT_SAVEDIR)
        else:
            self._load_transformers()

    # ------------------------------------------------------------------ loading
    def _load_speechbrain(self, savedir: str) -> None:
        from speechbrain.inference.interfaces import foreign_class
        from speechbrain.utils.fetching import LocalStrategy

        os.makedirs(savedir, exist_ok=True)
        self._clf = foreign_class(
            source=self.model_name,
            pymodule_file="custom_interface.py",
            classname="CustomEncoderWav2vec2Classifier",
            savedir=savedir,
            # Windows symlinks need elevation or Developer Mode; without COPY this
            # raises WinError 1314 on first load.
            local_strategy=LocalStrategy.COPY,
            run_opts={"device": self.device},
        )
        self._clf.mods.eval()

        # label_encoder maps class index -> IEMOCAP short form.
        encoder = self._clf.hparams.label_encoder
        ind2lab = getattr(encoder, "ind2lab", None) or {}
        self._raw_labels = [str(ind2lab[i]) for i in sorted(ind2lab)] if ind2lab else []

    def _load_transformers(self) -> None:
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        self._fe = AutoFeatureExtractor.from_pretrained(self.model_name)
        self._model = AutoModelForAudioClassification.from_pretrained(self.model_name)
        self._model.eval()
        id2label = self._model.config.id2label
        self._raw_labels = [str(id2label[i]) for i in sorted(id2label)]

    # ------------------------------------------------------------------ inference
    @property
    def labels(self) -> tuple[str, ...]:
        """Canonical labels in model output order."""
        return tuple(_canonical(x) for x in self._raw_labels)

    def predict(self, audio: np.ndarray) -> tuple[str, float, dict[str, float]] | None:
        """Score one mono 16 kHz window. None if the window is too short to mean anything."""
        audio = np.asarray(audio, dtype=np.float32).ravel()
        if audio.shape[0] < MIN_SAMPLES:
            return None

        if self.backend == "speechbrain":
            probs = self._predict_speechbrain(audio)
        else:
            probs = self._predict_transformers(audio)

        names = self.labels
        if len(names) != probs.size:  # pragma: no cover - checkpoint sanity guard
            names = SPEECH_EMOTION_LABELS[: probs.size]

        probabilities = {name: float(p) for name, p in zip(names, probs)}
        label = max(probabilities, key=probabilities.get)
        return label, float(probabilities[label]), probabilities

    def _predict_speechbrain(self, audio: np.ndarray) -> np.ndarray:
        wav = self._torch.from_numpy(audio).unsqueeze(0)
        with self._torch.no_grad():
            out_prob, _score, _index, _text = self._clf.classify_batch(wav)
        return _as_probabilities(out_prob.squeeze().cpu().numpy())

    def _predict_transformers(self, audio: np.ndarray) -> np.ndarray:
        inputs = self._fe(audio, sampling_rate=16000, return_tensors="pt", padding=True)
        with self._torch.no_grad():
            logits = self._model(**inputs).logits
        return _as_probabilities(self._torch.softmax(logits, dim=-1).squeeze().cpu().numpy())
