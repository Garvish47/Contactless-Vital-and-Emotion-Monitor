"""Fusion engine tests (docs/fusion_contract.md §2-5). No camera, mic or headset.

    python -m pytest tests/test_fusion.py
"""

import dataclasses
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cvem.contracts import (
    AFFECT_STATES, EegState, EmotionResult, HRResult, ModalityEstimate, SessionRecord,
    SpeechEmotionResult,
)
from cvem.core.config import DEFAULT_AFFECT_MAP, load_config
from cvem.core.logger import SessionLogger
from cvem.fusion import (
    FusionEngine, PhysioBaseline, project_eeg, project_emotion, project_face, project_rppg,
    project_speech,
)
from cvem.fusion.worker import FusionWorker
from cvem.state import SharedState
from cvem.workers import HRWorker

CFG = load_config(path="")          # built-in defaults, independent of the user's config.yaml
FC = CFG.fusion


def est(modality, valence=None, arousal=None, r=0.9, t=100.0):
    return ModalityEstimate(modality, valence, arousal, r, t - 1.0, t, t)


def calm_face(t=100.0, r=0.9):
    return est("face", valence=0.0, arousal=-0.1, r=r, t=t)


# ---------------------------------------------------------------- projections
def test_projection_is_probability_weighted_not_argmax():
    v, a, _ = project_emotion({"happy": 0.5, "sad": 0.5}, DEFAULT_AFFECT_MAP)
    assert v == pytest.approx((0.8 - 0.7) / 2)
    assert a == pytest.approx((0.5 - 0.4) / 2)


def test_certainty_separates_confident_neutral_from_a_tie():
    _, _, confident = project_emotion({"neutral": 0.94, "happy": 0.02, "sad": 0.02, "angry": 0.02},
                                      DEFAULT_AFFECT_MAP)
    _, _, tie = project_emotion({"neutral": 0.34, "happy": 0.33, "sad": 0.33, "angry": 0.0},
                                DEFAULT_AFFECT_MAP)
    assert confident > 0.8 and tie < 0.4 < FC.r_min


def test_face_and_speech_share_one_affect_map():
    face = project_face(EmotionResult("angry", 1.0, 5.0, {"angry": 1.0}), DEFAULT_AFFECT_MAP)
    speech = project_speech(SpeechEmotionResult("angry", 1.0, {"angry": 1.0}, 1.0, 1.0, 5.0, 5.0),
                            DEFAULT_AFFECT_MAP)
    assert face.valence == speech.valence == pytest.approx(-0.7)
    assert face.modality == "face" and speech.modality == "speech"
    assert speech.window_start == 1.0 and speech.window_end == 5.0


def test_speech_reliability_scales_with_vad_fraction():
    def r(vad):
        s = SpeechEmotionResult("happy", 1.0, {"happy": 1.0}, vad, 0.0, 4.0, 4.0)
        return project_speech(s, DEFAULT_AFFECT_MAP, full_vad_fraction=0.6).reliability
    assert r(0.3) == pytest.approx(0.5) and r(0.6) == pytest.approx(1.0) and r(0.9) == pytest.approx(1.0)


def test_rppg_needs_a_baseline_and_a_usable_quality():
    b = PhysioBaseline(capture_seconds=10, sd_floor=3.0)
    hr = HRResult(bpm=80.0, quality="good", ts=50.0)
    assert project_rppg(hr, b, FC.physiology_weights, FC.rppg_reliability) is None
    for t in range(10):
        b.add(float(t), 70.0)
    e = project_rppg(hr, b, FC.physiology_weights, FC.rppg_reliability)
    # z = (80 - 70) / 3 (SD floor) = 3.33; a = clamp(0.5 * 3.33) = 1.0
    assert e.modality == "rppg" and e.valence is None and e.arousal == pytest.approx(1.0)
    assert e.reliability == FC.rppg_reliability["good"]
    assert project_rppg(HRResult(None, "unavailable", 50.0), b, FC.physiology_weights,
                        FC.rppg_reliability) is None


def test_eeg_projects_arousal_only_and_only_when_valid():
    ok = EegState(arousal=0.6, valid=True, reason="", ts=20.0, reliability=0.8,
                  window_start=10.0, window_end=20.0)
    e = project_eeg(ok)
    assert (e.modality, e.valence, e.arousal, e.reliability) == ("eeg", None, 0.6, 0.8)
    assert project_eeg(dataclasses.replace(ok, valid=False, reason="muscle", arousal=None)) is None


# ---------------------------------------------------------------- baseline
def test_baseline_ignores_repeats_and_floors_sd():
    b = PhysioBaseline(capture_seconds=5, sd_floor=3.0)
    for t in (1.0, 1.0, 2.0, 3.0, 4.0, 5.0):
        b.add(t, 70.0)
    assert b.complete and b.count == 5 and b.mean == 70.0 and b.sd == 3.0
    assert b.z(76.0) == pytest.approx(2.0)
    assert not b.add(6.0, 200.0), "a completed baseline must not drift"


def test_partial_baseline_only_when_allowed():
    strict = PhysioBaseline(capture_seconds=60, sd_floor=3.0, require_full=True)
    loose = PhysioBaseline(capture_seconds=60, sd_floor=3.0, require_full=False)
    for t in range(12):
        strict.add(float(t), 70.0)
        loose.add(float(t), 70.0)
    assert strict.z(75.0) is None and loose.z(75.0) is not None


# ---------------------------------------------------------------- engine: gating
def test_no_arousal_means_unavailable_never_a_guess():
    eng = FusionEngine(FC)
    a = eng.update(100.0, [calm_face()])
    assert a.state == "unavailable" and a.arousal is None and a.valence is not None
    assert a.reason == "needs HR or EEG" and a.discordance is None


def test_stale_estimates_are_excluded():
    eng = FusionEngine(FC)
    old_face = calm_face(t=100.0 - FC.max_age_seconds["face"] - 0.5)
    a = eng.update(100.0, [old_face, est("eeg", arousal=0.2)])
    assert a.state == "unavailable" and "face" not in a.contributing


def test_axis_below_min_weight_is_none():
    eng = FusionEngine(FC)
    a = eng.update(100.0, [calm_face(r=FC.min_axis_weight - 0.05), est("eeg", arousal=0.2)])
    assert a.valence is None and a.state == "unavailable"


def test_reliability_weighted_mean_per_axis():
    eng = FusionEngine(FC)
    a = eng.update(100.0, [
        est("face", valence=0.8, arousal=0.5, r=0.9),
        est("speech", valence=-0.7, arousal=0.7, r=0.3),
        est("rppg", arousal=0.6, r=0.9),
        est("eeg", arousal=0.0, r=0.3),
    ])
    assert a.valence == pytest.approx((0.8 * 0.9 - 0.7 * 0.3) / 1.2)
    assert a.arousal == pytest.approx(0.6 * 0.9 / 1.2)
    assert a.expressed_arousal == pytest.approx((0.5 * 0.9 + 0.7 * 0.3) / 1.2)
    assert a.discordance == pytest.approx(a.arousal - a.expressed_arousal)
    assert a.contributing == ("eeg", "face", "rppg", "speech")
    assert a.confidence == pytest.approx(1.0)


def test_expression_never_votes_on_arousal():
    """§1.1: a calm face over a racing heart must not pull fused arousal down."""
    eng = FusionEngine(FC)
    alone = eng.update(100.0, [est("face", valence=0.0, arousal=-0.1), est("rppg", arousal=0.8)])
    eng2 = FusionEngine(FC)
    with_fear = eng2.update(100.0, [est("face", valence=-0.7, arousal=0.8), est("rppg", arousal=0.8)])
    assert alone.arousal == with_fear.arousal == pytest.approx(0.8)
    assert alone.discordance == pytest.approx(0.9)


# ---------------------------------------------------------------- engine: states
@pytest.mark.parametrize("valence, arousal, expected", [
    (0.1, -0.2, "calm"),
    (-0.6, -0.2, "unlabelled"),
    (-0.6, 0.8, "stress"),
    (0.7, 0.8, "excitement"),
])
def test_quadrants(valence, arousal, expected):
    eng = FusionEngine(FC)
    # Expressed arousal equal to physiological arousal: no discordance, plain quadrant.
    a = eng.update(100.0, [est("face", valence=valence, arousal=arousal), est("rppg", arousal=arousal)])
    assert a.state == expected and a.state in AFFECT_STATES


def masked(t):
    """Calm face over high physiological arousal: the hidden-anxiety picture."""
    return [calm_face(t=t), est("rppg", arousal=0.8, t=t), est("eeg", arousal=0.7, t=t)]


def test_hidden_anxiety_fires_only_after_sustain():
    eng = FusionEngine(FC)
    states = [eng.update(float(t), masked(float(t))) for t in range(100, 111)]
    first = next(i for i, s in enumerate(states) if s.state == "hidden_anxiety")
    assert first == int(FC.sustain_seconds)
    assert states[first - 1].held_seconds == pytest.approx(FC.sustain_seconds - 1)
    assert all(s.state == "unlabelled" for s in states[:first])
    assert states[-1].discordance >= FC.discordance_min


def test_one_broken_second_restarts_the_sustain_clock():
    eng = FusionEngine(FC)
    for t in range(100, 105):
        eng.update(float(t), masked(float(t)))
    broken = eng.update(105.0, [calm_face(t=105.0), est("rppg", arousal=0.1, t=105.0)])
    assert broken.held_seconds == 0.0 and broken.state == "calm"
    states = [eng.update(float(t), masked(float(t))) for t in range(106, 106 + int(FC.sustain_seconds))]
    assert all(s.state != "hidden_anxiety" for s in states)


def test_weak_evidence_cannot_claim_hidden_anxiety():
    eng = FusionEngine(FC)
    weak = lambda t: [calm_face(t=t, r=0.35), est("rppg", arousal=0.8, t=t, r=0.9)]
    states = [eng.update(float(t), weak(float(t))) for t in range(100, 120)]
    assert all(s.state != "hidden_anxiety" for s in states), "r_valence below r_min"


def test_clearly_positive_expression_is_excitement_not_hidden_anxiety():
    eng = FusionEngine(FC)
    happy = lambda t: [est("face", valence=0.8, arousal=0.0, t=t), est("rppg", arousal=0.9, t=t)]
    states = [eng.update(float(t), happy(float(t))) for t in range(100, 120)]
    assert {s.state for s in states} == {"excitement"}


def test_gap_in_updates_resets_sustain():
    eng = FusionEngine(FC)
    for t in range(100, 106):
        eng.update(float(t), masked(float(t)))
    late = eng.update(120.0, masked(120.0))
    assert late.held_seconds == 0.0


# ---------------------------------------------------------------- worker + log
def _hr(t, bpm):
    return HRResult(bpm=bpm, quality="good", ts=t)


def test_worker_builds_baseline_then_fuses_and_logs():
    cfg = dataclasses.replace(CFG, baseline=dataclasses.replace(CFG.baseline, capture_seconds=10))
    shared = SharedState()
    fw = FusionWorker(shared, cfg)

    t = 1000.0
    for i in range(10):                         # quiet baseline at 70 bpm
        with shared.lock:
            shared.latest_hr = _hr(t, 70.0 + (i % 2))
            shared.latest_emotion = EmotionResult("neutral", 0.95, t, {"neutral": 0.95, "happy": 0.05})
        a = fw.tick(t)
        t += 1.0
        if i == 8:
            assert a.state == "unavailable" and "HR baseline 90%" in a.reason
    assert fw.hr_baseline.complete and a.state == "calm"

    for _ in range(int(cfg.fusion.sustain_seconds) + 1):   # heart rate up, face still neutral
        with shared.lock:
            shared.latest_hr = _hr(t, 85.0)
            shared.latest_emotion = EmotionResult("neutral", 0.95, t, {"neutral": 0.95, "happy": 0.05})
        a = fw.tick(t)
        t += 1.0
    assert a.state == "hidden_anxiety" and a.contributing == ("face", "rppg")
    with shared.lock:
        assert shared.latest_affect is a and set(shared.latest_estimates) == {"face", "rppg"}

    logger = SessionLogger()
    hw = HRWorker(shared, logger, cfg)
    with shared.lock:
        shared.latest_affect = dataclasses.replace(a, ts=time.monotonic() - 10.0)
    hw._tick(cfg.rppg.stale_seconds, cfg.speech.stale_seconds)    # fusion stopped: not logged
    with shared.lock:
        shared.latest_affect = dataclasses.replace(a, ts=time.monotonic())
    hw._tick(cfg.rppg.stale_seconds, cfg.speech.stale_seconds)
    rows = logger._records
    assert rows[0].affect_state is None
    assert rows[1].affect_state == "hidden_anxiety" and rows[1].affect_contributing == "face,rppg"
    assert rows[1].discordance == pytest.approx(a.discordance)


def test_baseline_pauses_while_subject_talks_and_rebaseline_resets():
    cfg = dataclasses.replace(CFG, baseline=dataclasses.replace(CFG.baseline, capture_seconds=10))
    shared = SharedState()
    fw = FusionWorker(shared, cfg)
    with shared.lock:
        shared.speech_listening = True
        shared.speech_vad_active = True
    for i in range(5):
        with shared.lock:
            shared.latest_hr = _hr(float(i), 70.0)
        fw.tick(float(i))
    assert fw.hr_baseline.count == 0
    with shared.lock:
        shared.speech_vad_active = False
    for i in range(5, 10):
        with shared.lock:
            shared.latest_hr = _hr(float(i), 70.0)
        fw.tick(float(i))
    assert fw.hr_baseline.count == 5
    fw.rebaseline()
    fw.tick(10.5)
    assert fw.hr_baseline.count == 0, "the same HR reading is not re-added after a reset"


def test_session_record_defaults_keep_old_call_sites_working():
    r = SessionRecord(ts=0.0, emotion=None, emotion_confidence=None, hr_bpm=None, hr_quality="unavailable")
    assert r.affect_state is None and r.affect_contributing is None
