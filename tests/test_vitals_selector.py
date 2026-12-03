"""Phase 3 tests: the vitals selector and the radar worker thread.

    python -m pytest tests/test_vitals_selector.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cvem.contracts import HRResult, RadarVitals
from cvem.core.config import RadarConfig
from cvem.radar.worker import RadarWorker
from cvem.state import SharedState
from cvem.vitals import CAMERA, RADAR, VitalsSelector


def radar(t, valid=True, hr=72.0, reason=""):
    return RadarVitals(hr_bpm=hr, br_bpm=15.0, valid=valid, reason=reason, ts=t)


def cam(t, bpm=80.0, quality="good"):
    return HRResult(bpm=bpm, quality=quality, ts=t)


def test_radar_wins_only_after_staying_valid_for_return_seconds():
    sel = VitalsSelector(return_seconds=3.0)
    got = [sel.select(t, radar(t), cam(t)) for t in range(0, 5)]
    assert [g.hr_source for g in got] == [CAMERA, CAMERA, CAMERA, RADAR, RADAR]
    assert got[1].radar_reason == "settling"
    assert got[4].hr_bpm == 72.0 and got[4].hr_quality == "good" and got[4].br_bpm == 15.0


def test_invalid_radar_falls_back_to_camera_immediately_with_reason():
    sel = VitalsSelector(return_seconds=0.0)
    assert sel.select(0, radar(0), cam(0)).hr_source == RADAR
    got = sel.select(1, radar(1, valid=False, reason="motion"), cam(1, quality="weak"))
    assert (got.hr_source, got.hr_bpm, got.hr_quality, got.radar_reason) == (CAMERA, 80.0, "weak", "motion")
    assert got.br_bpm is None, "BR has no fallback"


def test_flicker_does_not_flip_the_tile_back():
    sel = VitalsSelector(return_seconds=3.0)
    pattern = [True, True, False, True, True, False, True, True]
    sources = [sel.select(t, radar(t, valid=v), cam(t)).hr_source for t, v in enumerate(pattern)]
    assert RADAR not in sources


def test_unavailable_camera_quality_is_not_shown():
    sel = VitalsSelector()
    got = sel.select(0, None, cam(0, bpm=None, quality="unavailable"))
    assert got.hr_bpm is None and got.hr_source is None and got.radar_reason == "radar off"


def test_stale_radar_counts_as_off():
    sel = VitalsSelector(return_seconds=0.0, radar_max_age=3.0)
    assert sel.select(10, radar(10), cam(10)).hr_source == RADAR
    assert sel.select(20, radar(10), cam(20)).hr_source == CAMERA


def test_worker_publishes_and_stops_cleanly():
    shared = SharedState()
    w = RadarWorker(shared, RadarConfig())
    assert not w.is_running and not shared.radar_running
    w.start()
    try:
        assert shared.radar_running
        time.sleep(2.6)
        with shared.lock:
            v = shared.latest_radar
        assert v is not None and v.reason == "warming up"
        assert w.updates >= 2 and w.samples >= 8
        w.configure(scenario="motion")          # restarts with the new scenario
        assert w.is_running and w.scenario == "motion"
    finally:
        w.stop()
    assert not w.is_running and not shared.radar_running and shared.latest_radar is None
