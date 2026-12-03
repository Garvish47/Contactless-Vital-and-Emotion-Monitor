"""Phase 4 tests: safe loading, replay source and evaluation of the Zenodo dataset format.

Uses a tiny fixture zip built here in the dataset's exact layout, so no
download is needed. Run with:

    python -m pytest tests/test_radar_replay.py
"""

import json
import os
import pickle
import sys
import zipfile
import zlib

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest

from cvem.core.config import RadarConfig
from cvem.radar.evaluation import evaluate_recording, summarise
from cvem.radar.replay import (
    ReplayRadarSource, extract_phase, list_recordings, load_recording, safe_load_rffts,
)
from cvem.radar.source import open_source
from cvem.radar.synthetic import SyntheticRadar

FS = 10.0
REC = "P900/Sitting/Rest"


def _stamps(t0: np.datetime64, secs: np.ndarray, sep: str) -> list[str]:
    return [str(t0 + np.timedelta64(int(s * 1e6), "us")).replace("T", sep) for s in secs]


def _fixture_zip(path, hr=72.0, br=15.0, seconds=50.0, payload=None):
    """One recording in the real dataset's file layout, with known HR and BR."""
    n = int(seconds * FS)
    gen = SyntheticRadar(hr_bpm=hr, br_bpm=br, phase_rate_hz=FS, seed=4)
    phase = np.concatenate([s.phase for s in gen.generate(seconds)])[:n]
    rffts = (0.01 * (np.random.default_rng(0).standard_normal((n, 8, 64))
                     + 1j * np.random.default_rng(1).standard_normal((n, 8, 64))))
    rffts[:, :, 3] += 5.0 * np.exp(1j * phase)[:, None]           # chest at ~0.95 m
    bins = np.arange(64) * 0.3172407
    blob = payload if payload is not None else zlib.compress(pickle.dumps([rffts, bins], protocol=5))

    t0 = np.datetime64("2025-02-20T12:00:00.000000")
    radar_t = np.arange(n) / FS
    ecg_t = np.arange(int(seconds * 256)) / 256.0
    beat = (ecg_t * hr / 60.0) % 1.0
    ecg = np.where(beat < 0.02, 1.2, 0.0) + 0.01 * np.sin(2 * np.pi * 50 * ecg_t)
    acc_t = np.arange(int(seconds * 26)) / 26.0
    acc = np.stack([0.01 * np.ones_like(acc_t), 9.2 + 0.05 * np.sin(2 * np.pi * br / 60 * acc_t),
                    3.0 * np.ones_like(acc_t)], axis=1)

    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"{REC}/radar_rFFTs.zlib", blob)
        z.writestr(f"{REC}/radar_timestamps.csv", "\r\n".join(_stamps(t0, radar_t, "T")) + "\r\n")
        z.writestr(f"{REC}/radar_chirpConfig.json", json.dumps({"PERIODICITY": 100.0, "START_FREQ": 60.25e9}))
        z.writestr(f"{REC}/movesense_ecg.csv", "Timestamp,mV\r\n" + "".join(
            f"{s},{v:.5f}\r\n" for s, v in zip(_stamps(t0, ecg_t, " "), ecg)))
        z.writestr(f"{REC}/movesense_acc.csv", "Timestamp,X: (m/s^2),Y: (m/s^2),Z: (m/s^2)\r\n" + "".join(
            f"{s},{a[0]},{a[1]},{a[2]}\r\n" for s, a in zip(_stamps(t0, acc_t, " "), acc)))
        z.writestr("P900/Lying/Rest/radar_rFFTs.zlib", blob)
    return path


class _Evil:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


def test_safe_loader_accepts_numpy_and_refuses_code(tmp_path):
    arr = np.ones((4, 8, 64), dtype=complex)
    rffts, bins = safe_load_rffts(zlib.compress(pickle.dumps([arr, np.arange(64.0)], protocol=5)))
    assert rffts.shape == (4, 8, 64) and bins.shape == (64,)
    with pytest.raises(pickle.UnpicklingError):
        safe_load_rffts(zlib.compress(pickle.dumps([_Evil(), 1])))


def test_load_recording_and_extract_phase(tmp_path):
    z = _fixture_zip(tmp_path / "db.zip")
    assert list_recordings(str(z)) == [REC]
    assert list_recordings(str(z), "Lying") == ["P900/Lying/Rest"]
    rec = load_recording(str(z), REC)
    assert rec.fs == pytest.approx(10.0)
    assert rec.rffts.shape == (500, 8, 64)
    assert rec.radar_t[-1] == pytest.approx(49.9)
    assert rec.non_breathing is None
    _, b = extract_phase(rec.rffts, range_bins_m=rec.range_bins_m)
    assert b == 3


def test_evaluation_recovers_known_rates(tmp_path):
    rec = load_recording(str(_fixture_zip(tmp_path / "db.zip", hr=78, br=14)), REC)
    rows = evaluate_recording(rec)
    assert len(rows) == 4                      # 20 s windows every 10 s over 50 s
    assert all(r.ref_hr == pytest.approx(78, abs=2) for r in rows)
    assert all(r.ref_br == pytest.approx(14, abs=1) for r in rows)
    s = summarise(rows)
    assert s["hr_within_6"] == 1.0 and s["br_within_2"] == 1.0


def test_replay_source_plays_in_real_time(tmp_path):
    z = _fixture_zip(tmp_path / "db.zip")
    cfg = RadarConfig(source="replay", replay_path=str(z), replay_recording=REC)
    src = open_source(cfg)
    assert isinstance(src, ReplayRadarSource)
    src.open()
    s = src.read(timeout=1.0)
    src.close()
    assert s is not None and s.phase_rate_hz == pytest.approx(10.0) and len(s.phase) == 5
    assert s.module_hr_bpm is None and s.presence is None


def test_replay_without_path_is_refused():
    with pytest.raises(ValueError):
        open_source(RadarConfig(source="replay"))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
