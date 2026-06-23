"""Data contracts shared across CVEM modules.

These are the load-bearing interfaces: every module produces or consumes one of
these types and nothing else crosses a module boundary. Keep them stable so the
modules behind them can be rewritten independently.
"""

from __future__ import annotations

from dataclasses import dataclass

# Facial emotion labels the camera module reports (MVP set).
EMOTION_LABELS = ("neutral", "happy", "sad", "angry", "surprised", "fearful")

# Heart-rate trust states surfaced to the user.
HR_QUALITY = ("good", "weak", "unavailable")


@dataclass
class EmotionResult:
    label: str          # one of EMOTION_LABELS
    confidence: float   # 0..1
    ts: float           # epoch seconds


@dataclass
class HRResult:
    bpm: float | None   # None when quality == "unavailable"
    quality: str        # one of HR_QUALITY
    ts: float


@dataclass
class RGBSample:
    """Spatial-mean RGB of the rPPG ROI for a single frame."""
    ts: float
    r: float
    g: float
    b: float


@dataclass
class SessionRecord:
    """One logged row (no raw video/audio is ever stored — privacy)."""
    ts: float
    emotion: str | None
    emotion_confidence: float | None
    hr_bpm: float | None
    hr_quality: str
