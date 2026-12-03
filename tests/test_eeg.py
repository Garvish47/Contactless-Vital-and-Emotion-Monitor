"""EEG module tests (docs/eeg_module.md). No hardware needed.

    python -m pytest tests/test_eeg.py
"""

import dataclasses
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest

from cvem.contracts import EegSample
from cvem.core.config import DEFAULT_PATH, EegConfig, load_config
from cvem.eeg import dsp, validity
from cvem.eeg.estimator import EegEstimator, as_modality_estimate
from cvem.eeg.source import EegSource, open_source
from cvem.eeg.synthetic import SCENARIOS, SyntheticEeg
from cvem.eeg.thinkgear import RAW_TO_UV, ThinkGearParser, encode_raw, encode_status
from cvem.eeg.worker import EegWorker
from cvem.state import SharedState

CFG = EegConfig()


def run(scenario, seconds=140.0, cfg=CFG, seed=0):
    """Drive the estimator with simulated time; returns {t: EegState} once a second."""
    g = SyntheticEeg(scenario=scenario, seed=seed, fs=cfg.sample_rate_hz)
    est = EegEstimator(cfg)
    step, k, nxt, out = g.chunk_seconds, 0, 1.0, {}
    while k * step < seconds:
        t = k * step
        s = g.chunk(t, duration=step)
        k += 1
        if s is not None:
            est.push(s)
        if t + step >= nxt - 1e-9:
            out[int(nxt)] = est.update(nxt)
            nxt += 1.0
    return out


# -- config + factory ----------------------------------------------------------
def test_config_yaml_loads_mindwave_defaults():
    c = load_config(DEFAULT_PATH).eeg
    assert c.sample_rate_hz == 512.0 and c.channels == ("Fp1",) and c.frontal_right is None
    assert c.baud == 57600 and c.mains_hz == 50.0
    assert load_config(DEFAULT_PATH).fusion.max_age_seconds["eeg"] == 4.0


def test_config_yaml_eeg_block_matches_defaults():
    assert load_config(DEFAULT_PATH).eeg == EegConfig(), "config.yaml eeg block drifted from the built-in defaults"


def test_factory():
    assert isinstance(open_source(CFG), EegSource)
    assert open_source(dataclasses.replace(CFG, source="thinkgear")).name.startswith("MindWave")
    with pytest.raises(ValueError):
        open_source(dataclasses.replace(CFG, source="nope"))
    with pytest.raises(RuntimeError, match="eeg.port"):
        open_source(dataclasses.replace(CFG, source="thinkgear", port=None)).open()


# -- ThinkGear parser ----------------------------------------------------------
def test_thinkgear_round_trip_across_arbitrary_splits():
    raws = [0, 1, -1, 2047, -2048, 300, -300]
    stream = b"".join(encode_raw(r) for r in raws) + encode_status(26, 55, 61)
    p = ThinkGearParser()
    for i in range(0, len(stream), 3):          # packets span feed() calls
        p.feed(stream[i:i + 3])
    got = p.take()
    assert np.allclose(got.raw_uv, [r * RAW_TO_UV for r in raws])
    assert (got.poor_signal, got.attention, got.meditation) == (26, 55, 61)
    assert p.take().raw_uv == []


def test_thinkgear_skips_garbage_and_bad_checksums():
    bad = bytearray(encode_raw(123))
    bad[-1] ^= 0xFF
    p = ThinkGearParser()
    p.feed(b"\x00\x13\xaa" + bytes(bad) + encode_raw(7))
    got = p.take()
    assert got.bad_checksums == 1 and np.allclose(got.raw_uv, [7 * RAW_TO_UV])


# -- DSP -------------------------------------------------------------------------
def test_band_powers_put_a_10hz_tone_in_alpha_and_notch_removes_mains():
    fs = 512.0
    t = np.arange(int(2 * fs)) / fs
    x = 10 * np.sin(2 * np.pi * 10 * t) + 20 * np.sin(2 * np.pi * 50 * t)
    st = dsp.channel_stats(x, fs, mains_hz=50.0)
    assert max(st.bands, key=st.bands.get) == "alpha"
    assert st.emg_ratio < 0.05


def test_arousal_index_rises_when_beta_replaces_alpha():
    fs, rng = 512.0, np.random.default_rng(0)
    t = np.arange(int(2 * fs)) / fs
    calm = 10 * np.sin(2 * np.pi * 10 * t) + 2 * np.sin(2 * np.pi * 20 * t) + rng.standard_normal(len(t))
    busy = 4 * np.sin(2 * np.pi * 10 * t) + 6 * np.sin(2 * np.pi * 20 * t) + rng.standard_normal(len(t))
    a = dsp.arousal_index([dsp.channel_stats(calm, fs)])
    b = dsp.arousal_index([dsp.channel_stats(busy, fs)])
    assert b > a + 1.0


# -- estimator + gate, every scenario end to end ---------------------------------
def test_baseline_comes_first():
    out = run("steady", seconds=75)
    assert out[5].reason == validity.WARMING_UP
    assert out[40].reason == validity.BASELINE and out[40].arousal is None
    assert 0 < out[40].baseline_progress < 1
    assert out[72].valid and out[72].arousal is not None


def test_steady_stays_near_zero():
    out = run("steady", seconds=200)
    a = np.array([s.arousal for t, s in out.items() if t > 75])
    assert all(s.valid for t, s in out.items() if t > 75)
    assert abs(a.mean()) < 0.2 and np.abs(a).max() < 0.7


def test_arousal_ramp_is_seen():
    out = run("arousal_ramp")
    assert max(out[t].arousal for t in range(88, 96)) > 0.6
    assert max(abs(out[t].arousal) for t in range(72, 80)) < 0.5


@pytest.mark.parametrize("scenario,reason", [
    ("blink", validity.BLINK),
    ("speaking", validity.MUSCLE),
    ("poor_contact", validity.POOR_CONTACT),
    ("disconnect", validity.NO_DATA),
])
def test_artifact_scenarios_invalidate_with_their_reason(scenario, reason):
    out = run(scenario)
    assert out[75].valid                                       # clean before the event
    during = [out[t] for t in range(90, 95)]
    assert all(not s.valid and s.reason == reason and s.arousal is None for s in during)
    assert out[110].valid                                      # recovers, baseline kept


def test_disconnect_rewarms_but_keeps_baseline():
    out = run("disconnect")
    assert out[97].reason == validity.WARMING_UP
    assert out[110].valid


def test_every_scenario_name_is_handled():
    for sc in SCENARIOS:
        SyntheticEeg(scenario=sc).generate(2.0)
    with pytest.raises(ValueError):
        SyntheticEeg(scenario="nope")


def test_device_values_pass_through_and_status_only_reads_count():
    est = EegEstimator(CFG)
    est.push(EegSample(ts=1.0, t0=1.0, rate_hz=512.0, data={}, contact=0.9, attention=40.0))
    st = est.update(1.1)
    assert st.reason == validity.NO_DATA            # no raw yet
    assert st.contact == 0.9 and st.device_attention == 40.0


def test_fusion_handoff_is_arousal_only():
    out = run("steady", seconds=80)
    me = as_modality_estimate(out[78])
    assert me.modality == "eeg" and me.valence is None and -1 <= me.arousal <= 1
    assert 0 < me.reliability <= 1
    assert as_modality_estimate(out[30]) is None     # baseline not ready


# -- worker ----------------------------------------------------------------------
def test_worker_publishes_and_stops():
    shared = SharedState()
    w = EegWorker(shared, CFG)
    w.start()
    try:
        time.sleep(2.6)
        with shared.lock:
            st, running = shared.latest_eeg, shared.eeg_running
        assert running and st is not None and st.reason == validity.WARMING_UP
        assert w.samples > 0 and w.updates >= 1
    finally:
        w.stop()
    assert not w.is_running and shared.latest_eeg is None and not shared.eeg_running


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
