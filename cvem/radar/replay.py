"""Replay of the public Zenodo mmWave vital-signs dataset (Phase 4).

Dataset: "Extensive Age-Balanced and Subject-Varied mmWave Radar Dataset of
Referenced Records for Vital Signs", Zenodo record 18599983, CC BY 4.0.
https://zenodo.org/records/18599983

Layout inside db_records.zip:  P###/{Lying|Sitting}/{Rest|Post-exercise}/
    radar_rFFTs.zlib       zlib-compressed pickle: [rFFTs (frames, 8 ant, 64 bins) complex, rBins (64,)]
    radar_timestamps.csv   one ISO timestamp per frame (10 Hz, PERIODICITY 100 ms)
    radar_chirpConfig.json chirp settings (60.25 GHz, IWR6843ISK-ODS when sitting)
    movesense_ecg.csv      chest ECG, 256 Hz  -> HR reference
    movesense_acc.csv      chest accelerometer -> BR reference (derived, not counted)
    non_breathing_ts.csv   Rest only: a breath-hold interval (BR reference invalid there)

Safety: the radar file is a pickle, and unpickling can run arbitrary code.
`_SafeUnpickler` allows only the two numpy constructors this dataset actually
uses (checked with pickletools on 2026-11-29) and refuses everything else, so
a tampered file fails to load instead of executing.

Everything reads straight from the zip; nothing is extracted to disk.
"""

from __future__ import annotations

import csv
import io
import json
import pickle
import time
import zipfile
import zlib
from dataclasses import dataclass

import numpy as np

from cvem.contracts import RadarSample
from cvem.core.config import RadarConfig

FRAME_RATE_HZ = 10.0          # dataset PERIODICITY = 100 ms
CHUNK_S = 0.5


class _SafeUnpickler(pickle.Unpickler):
    """Only numpy array reconstruction is allowed; any other global is refused."""

    _ALLOWED = {
        ("numpy", "dtype"),
        ("numpy.core.numeric", "_frombuffer"),     # numpy 1.x name, as written in the files
        ("numpy._core.numeric", "_frombuffer"),    # numpy 2.x name
    }

    def find_class(self, module: str, name: str):
        if (module, name) not in self._ALLOWED:
            raise pickle.UnpicklingError(f"refused to load {module}.{name} from radar file")
        if name == "dtype":
            return np.dtype
        try:
            from numpy._core.numeric import _frombuffer      # numpy >= 2
        except ImportError:                                   # pragma: no cover - numpy 1.x
            from numpy.core.numeric import _frombuffer
        return _frombuffer


def safe_load_rffts(blob: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Decompress and safely unpickle one radar_rFFTs.zlib payload."""
    obj = _SafeUnpickler(io.BytesIO(zlib.decompress(blob))).load()
    if not (isinstance(obj, (list, tuple)) and len(obj) == 2):
        raise ValueError("unexpected radar_rFFTs layout")
    rffts, rbins = (np.asarray(o) for o in obj)
    if rffts.ndim != 3 or not np.iscomplexobj(rffts):
        raise ValueError(f"unexpected rFFT array {rffts.shape} {rffts.dtype}")
    return rffts, rbins


def _dt(text: str) -> np.datetime64:
    return np.datetime64(text.strip().replace(" ", "T"))


@dataclass
class Recording:
    """One recording, all times in seconds from the first radar frame."""
    name: str                       # e.g. "P001/Sitting/Rest"
    rffts: np.ndarray               # (frames, antennas, bins) complex
    range_bins_m: np.ndarray
    radar_t: np.ndarray
    ecg_t: np.ndarray
    ecg_mv: np.ndarray
    acc_t: np.ndarray
    acc: np.ndarray                 # (n, 3) m/s^2
    non_breathing: tuple[float, float] | None
    chirp: dict

    @property
    def fs(self) -> float:
        return 1000.0 / float(self.chirp.get("PERIODICITY", 100.0))


def list_recordings(zip_path: str, posture: str | None = "Sitting") -> list[str]:
    with zipfile.ZipFile(zip_path) as z:
        names = {n.rsplit("/", 1)[0] for n in z.namelist() if n.endswith("radar_rFFTs.zlib")}
    if posture:
        names = {n for n in names if f"/{posture}/" in f"/{n}/"}
    return sorted(names)


def load_recording(zip_path: str, name: str) -> Recording:
    with zipfile.ZipFile(zip_path) as z:
        read = lambda f: z.read(f"{name}/{f}")      # noqa: E731
        rffts, rbins = safe_load_rffts(read("radar_rFFTs.zlib"))
        stamps = [_dt(s) for s in read("radar_timestamps.csv").decode().split()]
        chirp = json.loads(read("radar_chirpConfig.json"))
        ecg = list(csv.reader(io.StringIO(read("movesense_ecg.csv").decode())))[1:]
        acc = list(csv.reader(io.StringIO(read("movesense_acc.csv").decode())))[1:]
        nb = None
        if f"{name}/non_breathing_ts.csv" in z.namelist():
            d = dict(r[:2] for r in csv.reader(io.StringIO(read("non_breathing_ts.csv").decode())) if len(r) >= 2)
            nb = (d["begin"], d["end"])

    t0 = stamps[0]
    sec = lambda d: float((d - t0) / np.timedelta64(1, "us")) / 1e6   # noqa: E731
    return Recording(
        name=name,
        rffts=rffts,
        range_bins_m=rbins,
        radar_t=np.array([sec(s) for s in stamps]),
        ecg_t=np.array([sec(_dt(r[0])) for r in ecg]),
        ecg_mv=np.array([float(r[1]) for r in ecg]),
        acc_t=np.array([sec(_dt(r[0])) for r in acc]),
        acc=np.array([[float(v) for v in r[1:4]] for r in acc]),
        non_breathing=None if nb is None else (sec(_dt(nb[0])), sec(_dt(nb[1]))),
        chirp=chirp,
    )


def extract_phase(rffts: np.ndarray, min_range_m: float = 0.3, range_bins_m: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """Wrapped chest phase: strongest range bin (beyond min_range_m), antennas averaged.

    Mirrors the dataset authors' example. Bin 0 (DC / leakage) is skipped.
    Returns (phase, bin index).
    """
    mag = np.abs(rffts).mean(axis=(0, 1))
    if range_bins_m is not None:
        mag = np.where(range_bins_m >= min_range_m, mag, 0.0)
    else:
        mag[0] = 0.0
    b = int(np.argmax(mag))
    return np.angle(rffts[:, :, b].mean(axis=1)), b


class ReplayRadarSource:
    """RadarSource that plays one dataset recording at real speed, looping.

    The dataset has no module-computed HR/BR, presence or distance, so those
    fields stay None: the shown HR comes from our DSP (when its SNR passes)
    and the presence/distance validity rules are skipped.
    """

    def __init__(self, cfg: RadarConfig) -> None:
        if not cfg.replay_path:
            raise ValueError("radar.replay_path is not set (path to db_records.zip)")
        self.zip_path = cfg.replay_path
        self.recording = cfg.replay_recording
        self.name = f"replay {self.recording}"
        self._phase: np.ndarray | None = None
        self._fs = FRAME_RATE_HZ
        self._i = 0
        self._start = 0.0

    def open(self) -> None:
        rec = load_recording(self.zip_path, self.recording)
        self._phase, _ = extract_phase(rec.rffts, range_bins_m=rec.range_bins_m)
        self._fs = rec.fs
        self._i = 0
        self._start = time.monotonic()

    def read(self, timeout: float = 1.0) -> RadarSample | None:
        if self._phase is None:
            raise RuntimeError("ReplayRadarSource.read() before open()")
        n = int(round(CHUNK_S * self._fs))
        t_chunk = self._i / self._fs
        due = self._start + t_chunk + CHUNK_S
        wait = due - time.monotonic()
        if wait > timeout:
            time.sleep(timeout)
            return None
        if wait > 0:
            time.sleep(wait)
        idx = (np.arange(self._i, self._i + n)) % len(self._phase)
        self._i += n
        # Looping joins the end of the recording to its start; the estimator
        # sees continuous timestamps, so its window briefly spans the seam.
        return RadarSample(
            ts=self._start + t_chunk,
            phase=tuple(float(x) for x in self._phase[idx]),
            phase_rate_hz=self._fs,
            phase_t0=self._start + t_chunk,
        )

    def close(self) -> None:
        self._phase = None
