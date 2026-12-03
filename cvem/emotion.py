"""Facial emotion recognition — thin wrapper over EmotiEffLib (successor to HSEmotion).

Operates on the face crop from the landmark bbox. Lightweight EfficientNet-B0
ONNX model, CPU real-time. Called throttled (~5 Hz), not every frame.

EmotiEffLib outputs 8 AffectNet classes; we map them to the CVEM label spelling
and pass disgust/contempt through unchanged (they extend the core 6).
"""

from __future__ import annotations

import cv2
import numpy as np
from emotiefflib.facial_analysis import EmotiEffLibRecognizer

from cvem.core.config import get_config

# AffectNet (EmotiEffLib) label -> CVEM canonical spelling.
_LABEL_MAP = {
    "anger": "angry",
    "happiness": "happy",
    "sadness": "sad",
    "surprise": "surprised",
    "fear": "fearful",
    "neutral": "neutral",
    "disgust": "disgust",
    "contempt": "contempt",
}


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


class EmotionRecognizer:
    def __init__(self, model_name: str | None = None, device: str = "cpu") -> None:
        model_name = model_name or get_config().emotion.model_name
        # ONNX engine -> no torch needed; model auto-downloads on first construction.
        self._fer = EmotiEffLibRecognizer(engine="onnx", model_name=model_name, device=device)

    def predict(
        self, frame_bgr: np.ndarray, bbox: tuple[int, int, int, int]
    ) -> tuple[str, float, dict[str, float]] | None:
        """Return (label, confidence, probabilities) for the face in bbox, or None.

        The full distribution is returned, not just the argmax: fusion projects onto
        the valence axis as a probability-weighted mean over all labels
        (fusion_contract.md §2.1), and a confident neutral must be distinguishable
        from a three-way tie when computing the reliability weight.
        """
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 < 10 or y2 - y1 < 10:
            return None

        face_rgb = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        emotions, scores = self._fer.predict_emotions(face_rgb, logits=True)

        label_raw = emotions[0] if isinstance(emotions, (list, tuple, np.ndarray)) else emotions
        scores = np.asarray(scores, dtype=np.float32)
        if scores.ndim == 2:
            scores = scores[0]
        probs = _softmax(scores)
        confidence = float(np.max(probs))

        # EmotiEffLib exposes its class order; fall back to the map's order if absent.
        raw_labels = getattr(self._fer, "idx_to_class", None)
        if isinstance(raw_labels, dict):
            names = [str(raw_labels[i]).lower() for i in range(len(raw_labels))]
        else:
            names = [str(n).lower() for n in _LABEL_MAP]
        probabilities = {
            _LABEL_MAP.get(n, n): float(p) for n, p in zip(names, probs)
        }

        label = _LABEL_MAP.get(str(label_raw).lower(), str(label_raw).lower())
        return label, confidence, probabilities
