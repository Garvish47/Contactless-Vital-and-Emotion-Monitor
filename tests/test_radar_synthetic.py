"""Phase 1 radar tests: config, contracts, source factory and the simulated radar.

No hardware needed. Run with:

    python -m pytest tests/test_radar_synthetic.py     # or:
    python tests/test_radar_synthetic.py

The spectral check here is a deliberately simple reference (unwrap -> band-pass
-> Welch peak) that proves the simulator puts HR and BR where it says it does.
It is not the radar DSP; that is Phase 2 and gets its own tests.
"""

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt, welch

from cvem.contracts import RadarSample
from cvem.core.config import DEFAULT_PATH, RadarConfig, load_config
from cvem.radar.source import RadarSource, open_source
from cvem.radar.synthetic import (
    CHUNK_S, EVENT_END_S, EVENT_START_S, SCENARIOS, SyntheticRadar, SyntheticRadarSource,
)

FS = 20.0


def _phase(samples, t_from=0.0, t_to=None):
    """Concatenate phase from chunks whose start lies in [t_from, t_to)."""
    parts = [s.phase for s in samples
             if s is not None and s.phase_t0 >= t_from and (t_to is None or s.phase_t0 < t_to)]
    return np.unwrap(np.concatenate(parts))


def _peak_per_min(x, band_hz):
    sos = butter(4, band_hz, btype="band", fs=FS, output="sos")
    y = sosfiltfilt(sos, x - x.mean())
    f, p = welch(y, fs=FS, nperseg=min(len(y), int(20 * FS)), nfft=4096)
    m = (f >= band_hz[0]) & (f <= band_hz[1])
    return 60.0 * f[m][np.argmax(p[m])]


# -- config -------------------------------------------------------------------

def test_config_yaml_has_radar_block_matching_defaults():
    cfg = load_config(DEFAULT_PATH).radar
    assert cfg == RadarConfig(), "config.yaml radar block drifted from the built-in defaults"


def test_config_missing_file_falls_back_to_defaults():
    cfg = load_config("does-not-exist.yaml").radar
    assert cfg.source == "synthetic"
    assert cfg.validity.hr_bpm == (60.0, 150.0)
    assert cfg.port is None


# -- source factory -----------------------------------------------------------

def test_factory_builds_synthetic_and_refuses_unbuilt_sources():
    src = open_source(RadarConfig())
    assert isinstance(src, RadarSource)
    assert isinstance(src, SyntheticRadarSource)
    with pytest.raises(NotImplementedError):
        open_source(RadarConfig(source="serial"))
    with pytest.raises(ValueError):
        open_source(RadarConfig(source="bogus"))


# -- simulator ----------------------------------------------------------------

@pytest.mark.parametrize("hr,br", [(66.0, 12.0), (72.0, 15.0), (96.0, 18.0)])
def test_steady_phase_carries_known_hr_and_br(hr, br):
    gen = SyntheticRadar(hr_bpm=hr, br_bpm=br, seed=1)
    samples = gen.generate(40.0)
    assert all(isinstance(s, RadarSample) for s in samples)
    x = _phase(samples)
    assert len(x) == int(40.0 * FS)
    assert np.all(np.abs(np.concatenate([s.phase for s in samples])) <= np.pi), "phase must be wrapped"
    assert abs(_peak_per_min(x, (0.15, 0.5)) - br) <= 1.0
    assert abs(_peak_per_min(x, (1.0, 2.5)) - hr) <= 3.0


def test_module_values_once_per_second_near_truth():
    samples = SyntheticRadar(hr_bpm=72, br_bpm=15, seed=2).generate(20.0)
    hrs = [s.module_hr_bpm for s in samples if s.module_hr_bpm is not None]
    brs = [s.module_br_bpm for s in samples if s.module_br_bpm is not None]
    assert len(hrs) == 20 and len(brs) == 20
    assert abs(np.mean(hrs) - 72) < 2 and abs(np.mean(brs) - 15) < 1


def _event(samples):
    """Chunks inside / outside the scripted event of the first cycle."""
    n0, n1 = int(EVENT_START_S / CHUNK_S), int(EVENT_END_S / CHUNK_S)
    return samples[n0:n1], samples[:n0]


def test_disconnect_scenario_drops_samples_only_during_event():
    inside, before = _event(SyntheticRadar(scenario="disconnect").generate(40.0))
    assert all(s is None for s in inside)
    assert all(s is not None for s in before)


def test_no_person_scenario_reports_absence_and_no_module_vitals():
    inside, before = _event(SyntheticRadar(scenario="no_person").generate(40.0))
    assert all(s.presence is False and s.module_hr_bpm is None for s in inside)
    assert all(s.presence is True for s in before)


def test_out_of_range_scenario_moves_subject_to_two_metres():
    inside, before = _event(SyntheticRadar(scenario="out_of_range").generate(40.0))
    assert all(abs(s.distance_m - 2.0) < 0.1 for s in inside)
    assert all(abs(s.distance_m - 0.8) < 0.1 for s in before)


def test_motion_scenario_flags_motion_and_scrambles_module_hr():
    gen = SyntheticRadar(hr_bpm=72, scenario="motion", seed=3)
    inside, before = _event(gen.generate(40.0))
    assert all(s.motion for s in inside) and not any(s.motion for s in before)
    err = [abs(s.module_hr_bpm - 72) for s in inside if s.module_hr_bpm is not None]
    assert max(err) > 10, "motion should produce visibly wrong module HR"


def test_hr_ramp_truth_peaks_mid_event():
    gen = SyntheticRadar(hr_bpm=70, scenario="hr_ramp")
    assert gen.truth(10.0).hr_bpm == 70
    assert gen.truth(25.0).hr_bpm == pytest.approx(100.0)
    assert gen.truth(85.0).hr_bpm == pytest.approx(100.0)   # repeats every 60 s cycle


def test_every_scenario_generates():
    for name in SCENARIOS:
        assert len(SyntheticRadar(scenario=name).generate(5.0)) == int(5.0 / CHUNK_S)
    with pytest.raises(ValueError):
        SyntheticRadar(scenario="nope")


def test_paced_source_delivers_in_real_time():
    src = SyntheticRadarSource(RadarConfig())
    with pytest.raises(RuntimeError):
        src.read()
    src.open()
    t = time.monotonic()
    got = [src.read(timeout=1.0) for _ in range(4)]
    elapsed = time.monotonic() - t
    src.close()
    assert all(s is not None and len(s.phase) == int(CHUNK_S * FS) for s in got)
    assert 0.8 <= elapsed <= 1.6, f"4 chunks of {CHUNK_S}s took {elapsed:.2f}s"
    assert got[1].phase_t0 - got[0].phase_t0 == pytest.approx(CHUNK_S)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
