"""Fusion engine: every modality -> one point on the valence x arousal plane.

    projection.py   face / speech / rPPG / radar / EEG result -> ModalityEstimate   (pure)
    baseline.py     PhysioBaseline: per-session mean/SD that z-scores HR and BR    (pure)
    engine.py       FusionEngine: gating, weighted means, discordance, state rule (pure, clock-free)
    worker.py       FusionWorker: the 1 Hz thread that reads SharedState and publishes

The spec is docs/fusion_contract.md. The engine is deterministic and has no
learned parts (§0: the v1.0 learned context classifier stays dead).
"""

from cvem.fusion.baseline import PhysioBaseline
from cvem.fusion.engine import FusionEngine
from cvem.fusion.projection import (
    project_eeg, project_emotion, project_face, project_radar, project_rppg, project_speech,
)

__all__ = [
    "FusionEngine", "PhysioBaseline",
    "project_emotion", "project_face", "project_speech", "project_rppg", "project_radar", "project_eeg",
]
