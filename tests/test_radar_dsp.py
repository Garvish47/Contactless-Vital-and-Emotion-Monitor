"""Phase 2 radar tests: our DSP, the validity gate, and the estimator that joins them.

No hardware needed. Run with:

    python -m pytest tests/test_radar_dsp.py
"""

import dataclasses
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest

from cvem.core.config import RadarConfig, RadarValidityConfig
from cvem.radar import dsp, validity as V
from cvem.radar.estimator import RadarEstimator
from cvem.radar.synthetic import CHUNK_S, SyntheticRadar

FS = 20.0
CFG = RadarConfig()


def _phase(samples, t0=0.0):
    return np.concatenate([s.phase for s in samples if s is not None and s.phase_t0 >= t0])


# -- DSP ----------------------------------------------------------------------

@pytest.mark.parametrize("hr,br", [(62, 10), (72, 15), (80, 12), (96, 18), (140, 25)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dsp_recovers_hr_and_br(hr, br, seed):
    """Same bar as the rPPG self-test: HR within 6 bpm; BR within 2 /min."""
    r = dsp.estimate(_phase(SyntheticRadar(hr_bpm=hr, br_bpm=br, seed=seed).generate(20.0)), FS)
    assert abs(r.hr_bpm - hr) <= 6.0, r
    assert abs(r.br_bpm - br) <= 2.0, r
    assert r.hr_snr >= CFG.validity.dsp_snr_min, "a clean synthetic signal must be trusted"


def test_dsp_refuses_too_little_data():
    r = dsp.estimate(np.zeros(int(3 * FS)), FS)
    assert r.hr_bpm is None and r.br_bpm is None


def test_dsp_does_not_trust_an_empty_room():
    for seed in range(10):
        gen = SyntheticRadar(scenario="no_person", seed=seed)
        r = dsp.estimate(_phase(gen.generate(30.0), t0=20.0), FS)
        assert not V.dsp_trusted(r.hr_snr, CFG.validity), f"seed {seed}: snr {r.hr_snr:.1f}"


# -- validity gate ------------------------------------------------------------

VC = RadarValidityConfig()
GOOD = V.GateInput(now=100.0, last_sample_ts=99.9, stream_seconds=30.0, hr_bpm=72.0, br_bpm=15.0,
                   presence=True, distance_m=0.8, motion=False, prev_hr_bpm=71.0, prev_hr_ts=99.0)


@pytest.mark.parametrize("change,reason", [
    (dict(last_sample_ts=None), V.NO_DATA),
    (dict(last_sample_ts=97.0), V.NO_DATA),
    (dict(presence=False), V.NO_PERSON),
    (dict(distance_m=0.3), V.MOVE_FURTHER),
    (dict(distance_m=1.8), V.MOVE_CLOSER),
    (dict(motion=True), V.MOTION),
    (dict(stream_seconds=5.0), V.WARMING_UP),
    (dict(hr_bpm=None), V.NO_HR),
    (dict(hr_bpm=55.0, prev_hr_bpm=None), V.HR_RANGE),
    (dict(hr_bpm=155.0, prev_hr_bpm=None), V.HR_RANGE),
    (dict(br_bpm=35.0), V.BR_RANGE),
    (dict(hr_bpm=90.0), V.UNSTABLE),
])
def test_each_rule_fires_with_its_reason(change, reason):
    assert V.check(GOOD, VC) == (True, "")
    assert V.check(dataclasses.replace(GOOD, **change), VC) == (False, reason)


def test_causes_win_over_symptoms():
    g = dataclasses.replace(GOOD, presence=False, hr_bpm=200.0, motion=True)
    assert V.check(g, VC) == (False, V.NO_PERSON)


def test_unreported_optional_fields_skip_their_rules():
    g = dataclasses.replace(GOOD, presence=None, distance_m=None, motion=None, br_bpm=None)
    assert V.check(g, VC) == (True, "")


# -- estimator over scripted scenarios ---------------------------------------

def _run(scenario, seconds=60.0, strip_module=False, **kw):
    """Feed a scenario chunk by chunk; return {second: RadarVitals} at 1 Hz."""
    est = RadarEstimator(CFG)
    gen = SyntheticRadar(scenario=scenario, seed=kw.pop("seed", 0), **kw)
    out, t = {}, 0.0
    while t < seconds - 1e-9:
        s = gen.chunk(t)
        if s is not None:
            if strip_module:
                s.module_hr_bpm = s.module_br_bpm = None
            est.push(s)
        t += CHUNK_S
        if abs(t - round(t)) < 1e-9:
            out[int(round(t))] = est.update(now=t)
    return out


def _reasons(out, a, b):
    return {out[k].reason for k in range(a, b)}


def test_steady_warms_up_then_stays_valid():
    out = _run("steady", hr_bpm=72, br_bpm=15)
    assert all(out[k].reason == V.WARMING_UP for k in range(1, 10))
    assert all(out[k].valid for k in range(11, 60)), _reasons(out, 11, 60)
    late = out[59]
    assert abs(late.hr_bpm - 72) <= 6 and abs(late.br_bpm - 15) <= 2
    assert late.hr_dsp_bpm is not None and abs(late.hr_dsp_bpm - 72) <= 6


def test_disconnect_goes_invalid_then_recovers_after_warm_up():
    out = _run("disconnect", seconds=60.0)
    assert out[19].valid
    assert _reasons(out, 23, 30) == {V.NO_DATA}
    assert all(out[k].hr_dsp_bpm is None and out[k].hr_bpm is None for k in range(23, 30))
    assert not out[31].valid                     # buffer was cleared: warming up again
    assert all(out[k].valid for k in range(42, 60)), _reasons(out, 42, 60)


def test_no_person_out_of_range_and_motion_report_their_cause():
    assert _reasons(_run("no_person"), 21, 30) == {V.NO_PERSON}
    assert _reasons(_run("out_of_range"), 21, 30) == {V.MOVE_CLOSER}
    assert _reasons(_run("motion"), 21, 30) == {V.MOTION}


def test_hr_ramp_is_tracked_not_flagged_unstable():
    out = _run("hr_ramp", hr_bpm=70)
    assert all(out[k].valid for k in range(11, 60)), _reasons(out, 11, 60)
    assert max(out[k].hr_bpm for k in range(20, 31)) > 90


def test_module_without_hr_falls_back_to_our_dsp():
    out = _run("steady", strip_module=True, hr_bpm=80, br_bpm=12)
    late = out[59]
    assert late.valid
    assert late.hr_bpm == late.hr_dsp_bpm and abs(late.hr_bpm - 80) <= 6


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
