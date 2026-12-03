"""Threshold alerting (cvem/alerts.py, SRS FR-13).

    python -m pytest tests/test_alerts.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cvem.alerts import AFFECT, HR_HIGH, HR_LOW, MAX_GAP_S, AlertEngine, banner_text
from cvem.contracts import AffectState, SessionRecord
from cvem.core.config import AlertConfig, load_config
from cvem.vitals import SelectedVitals

CFG = AlertConfig(hr_max=120.0, hr_min=40.0, sustained_seconds=10.0, clear_seconds=3.0)


def hr(t, bpm, quality="good"):
    return SelectedVitals(bpm, "camera" if bpm is not None else None, quality if bpm is not None else "unavailable",
                          None, "radar off", t)


def affect(t, state, held=0.0):
    return AffectState(valence=-0.5, arousal=0.7, discordance=0.1, state=state, confidence=0.8,
                       contributing=("face", "rppg"), ts=t, held_seconds=held)


def kinds(alerts):
    return [a.kind for a in alerts]


def run_hr(engine, bpms, start=0):
    return [kinds(engine.update(start + i, hr(start + i, b))) for i, b in enumerate(bpms)]


# ---------------------------------------------------------------- HR thresholds
def test_hr_high_raises_only_after_sustained_seconds():
    e = AlertEngine(CFG)
    got = run_hr(e, [130.0] * 12)
    assert got[:10] == [[]] * 10, "no alert before 10 s have elapsed"
    assert got[10] == [HR_HIGH] and got[11] == [HR_HIGH]


def test_single_spike_never_alerts():
    e = AlertEngine(CFG)
    got = run_hr(e, [80, 80, 150, 80, 80, 150, 80] * 3)
    assert all(g == [] for g in got)


def test_dip_below_threshold_restarts_the_hold():
    e = AlertEngine(CFG)
    got = run_hr(e, [130.0] * 8 + [110.0] + [130.0] * 10)
    assert all(g == [] for g in got[:19])
    assert kinds(e.update(19, hr(19, 130.0))) == [HR_HIGH]


def test_hr_low_alert_and_message():
    e = AlertEngine(CFG)
    run_hr(e, [35.0] * 10)
    alerts = e.update(10, hr(10, 35.0))
    assert kinds(alerts) == [HR_LOW]
    assert alerts[0].message == "HR 35 < 40 bpm" and alerts[0].level == "bad"


def test_short_dropout_does_not_restart_the_hold():
    e = AlertEngine(CFG)
    seq = [130.0] * 5 + [None, None] + [130.0] * 3
    run_hr(e, seq)
    assert kinds(e.update(10, hr(10, 130.0))) == [HR_HIGH], "a 2 s gap keeps the clock running"


def test_long_dropout_restarts_the_hold():
    e = AlertEngine(CFG)
    seq = [130.0] * 5 + [None] * (int(MAX_GAP_S) + 2) + [130.0] * 3
    got = run_hr(e, seq)
    assert all(g == [] for g in got)


def test_alert_clears_only_after_clear_seconds():
    e = AlertEngine(CFG)
    run_hr(e, [130.0] * 11)
    got = run_hr(e, [100.0] * 4, start=11)
    assert got == [[HR_HIGH], [HR_HIGH], [HR_HIGH], []]


def test_hovering_at_threshold_does_not_flicker():
    e = AlertEngine(CFG)
    run_hr(e, [130.0] * 11)
    got = run_hr(e, [118, 125, 119, 124, 117, 126], start=11)
    assert all(g == [HR_HIGH] for g in got)


def test_alert_clears_when_hr_disappears():
    e = AlertEngine(CFG)
    run_hr(e, [130.0] * 11)
    got = run_hr(e, [None] * 4, start=11)
    assert got[-1] == [], "an alert about a reading nobody takes any more is not current"


def test_weak_quality_ignored_when_not_allowed():
    strict = AlertConfig(hr_qualities=("good",), sustained_seconds=2.0)
    e = AlertEngine(strict)
    got = [kinds(e.update(t, hr(t, 140.0, "weak"))) for t in range(6)]
    assert all(g == [] for g in got)
    e2 = AlertEngine(AlertConfig(sustained_seconds=2.0))
    got = [kinds(e2.update(t, hr(t, 140.0, "weak"))) for t in range(4)]
    assert got[-1] == [HR_HIGH]


def test_disabled_never_alerts():
    e = AlertEngine(AlertConfig(enabled=False, sustained_seconds=0.0))
    assert e.update(0, hr(0, 200.0), affect(0, "hidden_anxiety")) == []


# ---------------------------------------------------------------- affect
def test_sustained_stress_alerts_after_sustained_seconds():
    e = AlertEngine(CFG)
    got = [kinds(e.update(t, None, affect(t, "stress"))) for t in range(12)]
    assert got[9] == [] and got[10] == [AFFECT]
    a = e.update(12, None, affect(12, "stress"))[0]
    assert a.message == "STRESS" and a.level == "warn"


def test_hidden_anxiety_alerts_immediately_because_fusion_sustained_it():
    e = AlertEngine(CFG)
    assert e.update(0, None, affect(0, "unlabelled")) == []
    a = e.update(1, None, affect(1, "hidden_anxiety", held=8.0))
    assert kinds(a) == [AFFECT] and a[0].message == "HIDDEN ANXIETY" and a[0].level == "bad"


def test_calm_and_unavailable_never_raise_affect():
    e = AlertEngine(AlertConfig(sustained_seconds=0.0))
    for t, s in enumerate(["calm", "excitement", "unlabelled", "unavailable"] * 3):
        assert e.update(t, None, affect(t, s)) == []


def test_affect_alert_off_with_empty_states():
    e = AlertEngine(AlertConfig(affect_states=()))
    assert e.update(0, None, affect(0, "hidden_anxiety")) == []


def test_hr_and_affect_alerts_together_and_banner_order():
    e = AlertEngine(CFG)
    for t in range(11):
        alerts = e.update(t, hr(t, 130.0), affect(t, "stress"))
    assert sorted(kinds(alerts)) == sorted([HR_HIGH, AFFECT])
    assert banner_text(alerts) == "HR 130 > 120 bpm  ·  STRESS", "bad before warn"


def test_reset_clears_everything():
    e = AlertEngine(CFG)
    run_hr(e, [130.0] * 11)
    e.reset()
    assert e.update(11, hr(11, 130.0)) == []


# ---------------------------------------------------------------- config + log
def test_config_reads_alerts_section():
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write("alerts:\n  hr_max: 110\n  clear_seconds: 5\n  hr_qualities: [good]\n  affect_states: []\n")
        path = f.name
    try:
        a = load_config(path).alerts
    finally:
        os.unlink(path)
    assert (a.hr_max, a.hr_min, a.clear_seconds, a.hr_qualities, a.affect_states, a.enabled) == \
        (110.0, 40.0, 5.0, ("good",), (), True)


def test_config_defaults_when_section_missing():
    a = load_config("does-not-exist.yaml").alerts
    assert a.affect_states == ("stress", "hidden_anxiety") and a.hr_qualities == ("good", "weak")


def test_session_record_has_alerts_field():
    r = SessionRecord(ts=0.0, emotion=None, emotion_confidence=None, hr_bpm=None, hr_quality="unavailable")
    assert r.alerts is None
