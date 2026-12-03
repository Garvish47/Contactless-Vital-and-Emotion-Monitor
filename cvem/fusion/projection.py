"""Modality -> ModalityEstimate projections (fusion_contract.md §2-3).

Pure functions. Each takes one modality's own result type and returns the only
thing the fusion engine accepts, or None when that modality has nothing usable
to say right now (no result, a gated-out reading, no baseline yet).

Face and speech fill `valence` plus *expressed* arousal from the shared
affect_map; the engine routes that arousal to the discordance reference only
(§1.1). rPPG, radar and EEG fill `arousal` only.
"""

from __future__ import annotations

import math

from cvem.contracts import (
    EegState, EmotionResult, HRResult, ModalityEstimate, RadarVitals, SpeechEmotionResult,
)
from cvem.eeg.estimator import as_modality_estimate
from cvem.fusion.baseline import PhysioBaseline


def clamp(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def project_emotion(
    probabilities: dict[str, float], affect_map: dict[str, tuple[float, float]],
) -> tuple[float, float, float] | None:
    """Probability-weighted mean over the circumplex (§2.1), not the argmax point.

    Returns (valence, expressed_arousal, certainty). Labels missing from the map
    are dropped and the rest renormalised. `certainty` = 1 - H_norm^2, where
    H_norm is the entropy over the mapped labels divided by its maximum: 1 for a
    one-hot prediction, 0 for a uniform one, ~0.66 for one label at 0.7 among
    eight. Squaring keeps a clearly-peaked prediction usable while a three-way
    tie still scores low. The exponent is tuning.
    """
    items = [(k, float(p)) for k, p in probabilities.items() if k in affect_map and p > 0]
    total = sum(p for _, p in items)
    if not items or total <= 0:
        return None
    valence = sum(p * affect_map[k][0] for k, p in items) / total
    arousal = sum(p * affect_map[k][1] for k, p in items) / total
    if len(items) == 1:
        h_norm = 0.0
    else:
        h = -sum((p / total) * math.log(p / total) for _, p in items)
        h_norm = h / math.log(len([k for k in probabilities if k in affect_map]) or 2)
    certainty = clamp(1.0 - min(1.0, h_norm) ** 2, 0.0, 1.0)
    return clamp(valence), clamp(arousal), certainty


def project_face(e: EmotionResult | None, affect_map) -> ModalityEstimate | None:
    """Face: one frame, so the window is an instant. Reliability = prediction certainty.

    A result only exists while a face is detected; staleness is the engine's job.
    """
    if e is None or not e.probabilities:
        return None
    proj = project_emotion(e.probabilities, affect_map)
    if proj is None:
        return None
    v, a, certainty = proj
    return ModalityEstimate("face", v, a, certainty, e.ts, e.ts, e.ts)


def project_speech(
    s: SpeechEmotionResult | None, affect_map, full_vad_fraction: float = 0.6,
) -> ModalityEstimate | None:
    """Speech: reliability = certainty x how much of the 4 s window was speech."""
    if s is None or not s.probabilities:
        return None
    proj = project_emotion(s.probabilities, affect_map)
    if proj is None:
        return None
    v, a, certainty = proj
    vad = clamp(s.vad_active_fraction / max(full_vad_fraction, 1e-6), 0.0, 1.0)
    return ModalityEstimate("speech", v, a, certainty * vad, s.window_start, s.window_end, s.ts)


def physio_arousal(z_hr=None, z_rmssd=None, z_br=None, weights=None) -> float | None:
    """a_phys = clamp(w_hr*z_hr + w_hrv*(-z_rmssd) + w_br*z_br) over the terms present (§2.3).

    Absent terms contribute nothing; weights are *not* renormalised, so a source
    with HR only (camera rPPG) uses w_hr alone. RMSSD enters negated.
    """
    w = weights or {"hr": 0.50, "hrv": 0.35, "br": 0.15}
    terms = []
    if z_hr is not None:
        terms.append(w.get("hr", 0.0) * z_hr)
    if z_rmssd is not None:
        terms.append(w.get("hrv", 0.0) * -z_rmssd)
    if z_br is not None:
        terms.append(w.get("br", 0.0) * z_br)
    if not terms:
        return None
    return clamp(sum(terms))


def project_rppg(
    hr: HRResult | None, baseline: PhysioBaseline, weights, reliability_by_quality: dict[str, float],
    window_seconds: float = 10.0,
) -> ModalityEstimate | None:
    """Camera HR -> arousal against this session's HR baseline. None until the baseline exists."""
    if hr is None or hr.bpm is None:
        return None
    r = reliability_by_quality.get(hr.quality, 0.0)
    z = baseline.z(hr.bpm)
    if r <= 0 or z is None:
        return None
    a = physio_arousal(z_hr=z, weights=weights)
    return ModalityEstimate("rppg", None, a, r, hr.ts - window_seconds, hr.ts, hr.ts)


def project_radar(
    v: RadarVitals | None, hr_baseline: PhysioBaseline, br_baseline: PhysioBaseline,
    weights, reliability: float = 0.9, window_seconds: float = 8.0,
) -> ModalityEstimate | None:
    """Radar HR + BR -> arousal. Only a valid reading counts (same rule as the HR tile)."""
    if v is None or not v.valid or v.hr_bpm is None:
        return None
    z_hr = hr_baseline.z(v.hr_bpm)
    z_br = br_baseline.z(v.br_bpm) if v.br_bpm is not None else None
    a = physio_arousal(z_hr=z_hr, z_br=z_br, weights=weights)
    if a is None:
        return None
    return ModalityEstimate("radar", None, a, reliability, v.ts - window_seconds, v.ts, v.ts)


def project_eeg(e: EegState | None) -> ModalityEstimate | None:
    """EEG is already baseline-z-scored and clamped by its own estimator (§2.4).

    Delegates to the EEG module's own hand-off so there is one definition of it.
    """
    return as_modality_estimate(e)


__all__ = [
    "clamp", "project_emotion", "project_face", "project_speech", "physio_arousal",
    "project_rppg", "project_radar", "project_eeg",
]
