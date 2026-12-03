"""SAM 40 loader, replay source and evaluation, on a small fabricated dataset.

    python -m pytest tests/test_eeg_replay.py
"""

import dataclasses
import os
import sys
import zipfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest
from scipy.io import savemat

from cvem.core.config import EegConfig
from cvem.eeg.evaluation import evaluate_subject, summarise
from cvem.eeg.replay import CHANNELS, FP1, FS, ReplayEegSource, list_trials, load_trial, subject_session
from cvem.eeg.source import open_source


def _trial(rng, stressed: bool) -> np.ndarray:
    t = np.arange(int(25 * FS)) / FS
    alpha, beta = (4.0, 6.0) if stressed else (10.0, 2.5)
    x = np.zeros((len(CHANNELS), len(t)))
    for c in range(len(CHANNELS)):
        x[c] = (alpha * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6))
                + beta * np.sin(2 * np.pi * 20 * t + rng.uniform(0, 6))
                + 3 * rng.standard_normal(len(t)) + 4000)
    return x


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("SAM40")
    rng = np.random.default_rng(1)
    for variant in ("filtered_data", "raw_data"):
        (root / variant).mkdir()
        for subj in (1, 2):
            for cond in ("relax", "Stroop", "Arithmetic", "Mirror_image"):
                for k in (1, 2, 3):
                    data = _trial(rng, cond != "relax")
                    if subj == 2:
                        data = data.T          # some files store (samples, channels)
                    savemat(root / variant / f"{cond}_sub_{subj}_trial{k}.mat", {"Clean_data": data})
    zpath = root.parent / "SAM40.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        for p in root.rglob("*.mat"):
            z.write(p, f"SAM40/{p.relative_to(root)}")
    return str(root), str(zpath)


def test_list_and_load_from_folder_and_zip(dataset):
    for path in dataset:
        trials = list_trials(path)
        assert len(trials) == 24
        assert all("filtered_data" in t.member.replace("\\", "/") for t in trials)
        assert [t.condition for t in trials[:4]] == ["relax"] * 3 + ["stroop"]
        td = load_trial(path, trials[0])
        assert td.fp1_uv.shape == (int(25 * FS),)
    assert len(list_trials(dataset[0], "raw_data")) == 24


def test_transposed_files_give_the_same_channel(dataset):
    a = subject_session(dataset[0], 1)[0].fp1_uv
    b = subject_session(dataset[0], 2)[0].fp1_uv
    assert a.shape == b.shape and abs(a.mean() - 4000) < 50 and abs(b.mean() - 4000) < 50
    assert FP1 == 2


def test_evaluation_separates_tasks_from_relax(dataset):
    cfg = EegConfig()
    scores = []
    for subj in (1, 2):
        scores += evaluate_subject(subject_session(dataset[0], subj), cfg)
    s = summarise(scores)
    assert s["subjects"] == 2 and s["trials_scored"] == 24
    assert s["auc_task_vs_relax"] > 0.95
    assert s["subjects_task_above_relax"] == 2
    assert s["clean_epoch_fraction"] > 0.9


def test_replay_source_plays_relax_first(dataset):
    cfg = dataclasses.replace(EegConfig(), source="replay", replay_path=dataset[1], replay_subject=2)
    src = open_source(cfg)
    assert isinstance(src, ReplayEegSource)
    src.open()
    try:
        assert src.condition_at(0.0) == "relax 1" and src.condition_at(80.0) == "stroop 1"
        s = src.read(timeout=1.0)
        assert s is not None and s.rate_hz == FS and len(s.data["Fp1"]) == 16
    finally:
        src.close()


def test_real_sam40_layout(tmp_path):
    """Mirrors the real files: capitalised names (Relax_sub_1_trial1.mat), (32, 3200)
    float64, key Clean_data in filtered_data/ and Data in raw_data/."""
    for variant, key in (("filtered_data", "Clean_data"), ("raw_data", "Data")):
        (tmp_path / variant).mkdir()
        for cond in ("Relax", "Stroop", "Arithmetic", "Mirror_image"):
            x = np.zeros((32, 3200))
            x[FP1] = 7.0 if variant == "raw_data" else 3.0
            savemat(tmp_path / variant / f"{cond}_sub_10_trial1.mat", {key: x})
    for variant, level in (("filtered_data", 3.0), ("raw_data", 7.0)):
        trials = list_trials(str(tmp_path), variant)
        assert [t.condition for t in trials] == ["relax", "stroop", "arithmetic", "mirror_image"]
        td = load_trial(str(tmp_path), trials[0])
        assert td.fp1_uv.shape == (3200,) and np.all(td.fp1_uv == level)


def test_replay_needs_a_path():
    with pytest.raises(RuntimeError, match="replay_path"):
        open_source(dataclasses.replace(EegConfig(), source="replay")).open()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
