"""Configuration — load tunable constants from config.yaml with safe defaults.

Every value has a default, so the app runs even if config.yaml is missing or
partial. `get_config()` loads once and caches. The YAML path resolves relative
to the project root, so it is found regardless of the working directory.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import yaml

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml")


@dataclass(frozen=True)
class RoiConfig:
    x: tuple[float, float] = (0.30, 0.70)   # forehead ROI horizontal span (fraction of face box)
    y: tuple[float, float] = (0.12, 0.28)   # forehead ROI vertical span


@dataclass(frozen=True)
class RppgConfig:
    target_fps: float = 30.0
    window_seconds: float = 10.0
    min_seconds: float = 6.0
    hr_band: tuple[float, float] = (0.7, 4.0)   # Hz -> 42..240 BPM
    stale_seconds: float = 2.0                  # no fresh ROI samples within this -> unavailable


@dataclass(frozen=True)
class QualityConfig:
    snr_good: float = 4.0
    snr_weak: float = 2.0
    min_fill: float = 0.6


@dataclass(frozen=True)
class EmotionConfig:
    model_name: str = "enet_b0_8_best_vgaf"
    every_n_frames: int = 6   # run emotion every Nth frame (~5 Hz at 30 fps)


@dataclass(frozen=True)
class AlertConfig:
    """Consumed by threshold alerting (C10); defined here so thresholds live in one place."""
    hr_max: float = 120.0
    hr_min: float = 40.0
    sustained_seconds: float = 10.0


@dataclass(frozen=True)
class Config:
    roi: RoiConfig
    rppg: RppgConfig
    quality: QualityConfig
    emotion: EmotionConfig
    alerts: AlertConfig


def _tuple2(value, default: tuple[float, float]) -> tuple[float, float]:
    if not value:
        return default
    return (float(value[0]), float(value[1]))


def load_config(path: str = DEFAULT_PATH) -> Config:
    data: dict = {}
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

    roi = data.get("roi") or {}
    rppg = data.get("rppg") or {}
    quality = data.get("quality") or {}
    emotion = data.get("emotion") or {}
    alerts = data.get("alerts") or {}

    return Config(
        roi=RoiConfig(
            x=_tuple2(roi.get("x"), (0.30, 0.70)),
            y=_tuple2(roi.get("y"), (0.12, 0.28)),
        ),
        rppg=RppgConfig(
            target_fps=float(rppg.get("target_fps", 30.0)),
            window_seconds=float(rppg.get("window_seconds", 10.0)),
            min_seconds=float(rppg.get("min_seconds", 6.0)),
            hr_band=_tuple2(rppg.get("hr_band"), (0.7, 4.0)),
            stale_seconds=float(rppg.get("stale_seconds", 2.0)),
        ),
        quality=QualityConfig(
            snr_good=float(quality.get("snr_good", 4.0)),
            snr_weak=float(quality.get("snr_weak", 2.0)),
            min_fill=float(quality.get("min_fill", 0.6)),
        ),
        emotion=EmotionConfig(
            model_name=str(emotion.get("model_name", "enet_b0_8_best_vgaf")),
            every_n_frames=int(emotion.get("every_n_frames", 6)),
        ),
        alerts=AlertConfig(
            hr_max=float(alerts.get("hr_max", 120.0)),
            hr_min=float(alerts.get("hr_min", 40.0)),
            sustained_seconds=float(alerts.get("sustained_seconds", 10.0)),
        ),
    )


_cached: Config | None = None


def get_config() -> Config:
    """Load config.yaml once and cache it."""
    global _cached
    if _cached is None:
        _cached = load_config()
    return _cached
