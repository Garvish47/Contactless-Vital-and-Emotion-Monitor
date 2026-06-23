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

from cvem.config import get_config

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

    def predict(self, frame_bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> tuple[str, float] | None:
        """Return (label, confidence) for the face in bbox, or None if the crop is invalid."""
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
        confidence = float(np.max(_softmax(scores)))

        label = _LABEL_MAP.get(str(label_raw).lower(), str(label_raw).lower())
        return label, confidence
