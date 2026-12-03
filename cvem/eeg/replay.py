"""SAM 40 dataset: loader and replay source (docs/eeg_module.md §8).

Dataset: Ghosh et al., "SAM 40: Dataset of 40 subject EEG recordings to
monitor the induced-stress while performing Stroop color-word test,
arithmetic task, and mirror image recognition task", Data in Brief 40 (2022)
107772. https://doi.org/10.6084/m9.figshare.14562090.v1 (open download, no
registration; article CC BY 4.0, check the Figshare record for the data terms).

40 subjects, Emotiv Epoc Flex, 32 channels including Fp1 (the MindWave's
position), 128 Hz. Per subject, three 25 s trials each of: relax (music),
Stroop, Arithmetic, Mirror_image. Files are MATLAB .mat, one per trial, under
raw_data/ and filtered_data/, named like  Arithmetic_sub_10_trial2.mat.

We use Fp1 only, so the dataset looks like our headset. Point `eeg.replay_path`
at the unzipped folder or at the zip itself; `filtered_data` is preferred.

Loading is safe: scipy.io.loadmat parses arrays and never executes code.
"""

from __future__ import annotations

import io
import os
import re
import time
import zipfile
from dataclasses import dataclass

import numpy as np

from cvem.contracts import EegSample
from cvem.core.config import EegConfig

FS = 128.0
CHANNELS = (
    "Cz", "Fz", "Fp1", "F7", "F3", "FC1", "C3", "FC5", "FT9", "T7", "CP5", "CP1", "P3", "P7",
    "PO9", "O1", "Pz", "Oz", "O2", "PO10", "P8", "P4", "CP2", "CP6", "T8", "FT10", "FC6", "C4",
    "FC2", "F4", "F8", "Fp2",
)
FP1 = CHANNELS.index("Fp1")
CONDITIONS = ("relax", "stroop", "arithmetic", "mirror_image")
STRESS = ("stroop", "arithmetic", "mirror_image")
_NAME = re.compile(r"(relax|stroop|arithmetic|mirror_image)_sub_(\d+)_trial(\d+)\.mat$", re.I)


@dataclass(frozen=True)
class Trial:
    subject: int
    condition: str        # one of CONDITIONS, lower case
    trial: int
    member: str           # path inside the folder or zip


@dataclass
class TrialData:
    trial: Trial
    fp1_uv: np.ndarray
    fs: float = FS


def _parse(name: str) -> Trial | None:
    m = _NAME.search(name.replace("\\", "/").split("/")[-1])
    if not m:
        return None
    return Trial(int(m.group(2)), m.group(1).lower(), int(m.group(3)), name)


def list_trials(path: str, variant: str = "filtered_data") -> list[Trial]:
    """Every trial file under `variant` (filtered_data | raw_data), sorted by subject, condition, trial."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
    else:
        names = [os.path.join(r, f) for r, _, fs in os.walk(path) for f in fs]
    names = [n for n in names if f"{variant}" in n.replace("\\", "/").split("/")] or names
    trials = [t for t in (_parse(n) for n in names) if t is not None]
    order = {c: i for i, c in enumerate(CONDITIONS)}
    return sorted(trials, key=lambda t: (t.subject, order[t.condition], t.trial))


def _matrix(mat: dict) -> np.ndarray:
    """The one 2-D numeric array with a 32-channel axis, oriented (channels, samples)."""
    for k, v in mat.items():
        if k.startswith("__") or not isinstance(v, np.ndarray) or v.ndim != 2 or v.dtype.kind not in "fiu":
            continue
        if v.shape[0] == len(CHANNELS):
            return v.astype(np.float64)
        if v.shape[1] == len(CHANNELS):
            return v.T.astype(np.float64)
    raise ValueError("no 32-channel matrix in this .mat file")


def load_trial(path: str, trial: Trial) -> TrialData:
    from scipy.io import loadmat

    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            mat = loadmat(io.BytesIO(z.read(trial.member)))
    else:
        mat = loadmat(trial.member)
    return TrialData(trial, _matrix(mat)[FP1])


def subject_session(path: str, subject: int, variant: str = "filtered_data") -> list[TrialData]:
    """One subject's trials in replay order: all relax trials first (the baseline), then the tasks."""
    return [load_trial(path, t) for t in list_trials(path, variant) if t.subject == subject]


class ReplayEegSource:
    """EegSource that plays one SAM 40 subject at real speed, Fp1 only.

    Relax trials come first (3 x 25 s = 75 s, enough for the 60 s baseline),
    then Stroop, Arithmetic and Mirror_image. The source name shows the
    condition currently playing, so the tile can be read against it.
    """

    CHUNK_S = 0.125

    def __init__(self, cfg: EegConfig) -> None:
        self.cfg = cfg
        self.name = f"SAM 40 subject {cfg.replay_subject}"
        self._signal: np.ndarray | None = None
        self._labels: list[tuple[float, str]] = []
        self._channel = cfg.channels[0] if cfg.channels else "Fp1"

    def open(self) -> None:
        if not self.cfg.replay_path:
            raise RuntimeError("eeg.replay_path is not set: point it at the SAM 40 folder or zip")
        trials = subject_session(self.cfg.replay_path, self.cfg.replay_subject)
        if not trials:
            raise RuntimeError(f"no trials for subject {self.cfg.replay_subject} in {self.cfg.replay_path}")
        t, parts = 0.0, []
        self._labels = []
        for td in trials:
            self._labels.append((t, f"{td.trial.condition} {td.trial.trial}"))
            parts.append(td.fp1_uv)
            t += len(td.fp1_uv) / FS
        self._signal = np.concatenate(parts)
        self._start = time.monotonic()
        self._k = 0

    def condition_at(self, t: float) -> str:
        label = ""
        for t0, name in self._labels:
            if t >= t0:
                label = name
        return label

    def read(self, timeout: float = 1.0) -> EegSample | None:
        if self._signal is None:
            raise RuntimeError("ReplayEegSource.read() before open()")
        n = int(round(self.CHUNK_S * FS))
        i0 = (self._k * n) % len(self._signal)          # loops at the end
        t0 = self._k * n / FS
        wait = self._start + t0 + n / FS - time.monotonic()
        if wait > timeout:
            time.sleep(timeout)
            return None
        if wait > 0:
            time.sleep(wait)
        self._k += 1
        self.name = f"SAM 40 s{self.cfg.replay_subject}: {self.condition_at(i0 / FS)}"
        x = self._signal[i0:i0 + n]
        return EegSample(ts=self._start + t0, t0=self._start + t0, rate_hz=FS,
                         data={self._channel: tuple(float(v) for v in x)})

    def close(self) -> None:
        self._signal = None
