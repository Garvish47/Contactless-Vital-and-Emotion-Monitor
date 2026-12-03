"""Score our EEG arousal index on SAM 40 (docs/eeg_module.md §8).

The question: does the index we compute live, on Fp1 alone, go up when people
are under induced stress? Per subject:

1. Cut every 25 s trial into 2 s epochs every 1 s (the live epoch), Fp1 only.
2. Run the same artifact gate as live; drop rejected epochs.
3. Baseline = mean and SD of the index over the subject's relax epochs
   (the same idea as the live 60 s quiet period).
4. Arousal per trial = median epoch index, z-scored against that baseline,
   divided by arousal_z_scale and clamped, exactly as live.

Reported:
* per subject, mean arousal for relax vs each task, and whether tasks > relax
* AUC over all trials: does arousal separate task trials from relax trials?
  (0.5 = chance). Relax trials are scored against a leave-one-trial-out
  baseline, so they are not compared with themselves.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cvem.core.config import EegConfig
from cvem.eeg import dsp, validity
from cvem.eeg.replay import STRESS, TrialData

_SD_FLOOR = 0.05


@dataclass
class TrialScore:
    subject: int
    condition: str
    trial: int
    epochs: int
    clean: int
    index: float | None         # median ln(beta/alpha) of clean epochs
    arousal: float | None       # vs the subject's relax baseline


def epoch_indices(td: TrialData, cfg: EegConfig) -> tuple[list[float], int]:
    """Clean-epoch arousal indices for one trial, and how many epochs there were."""
    n = int(round(cfg.epoch_seconds * td.fs))
    hop = int(round(td.fs))
    out, total = [], 0
    for i in range(0, len(td.fp1_uv) - n + 1, hop):
        total += 1
        st = dsp.channel_stats(td.fp1_uv[i:i + n], td.fs, cfg.mains_hz)
        reason, usable = validity.classify_epoch({"Fp1": st}, ("Fp1",), cfg.validity)
        if reason == validity.CLEAN:
            out.append(dsp.arousal_index([st]))
    return out, total


def evaluate_subject(trials: list[TrialData], cfg: EegConfig) -> list[TrialScore]:
    per = [(td, *epoch_indices(td, cfg)) for td in trials]
    relax = [(td, idx) for td, idx, _ in per if td.trial.condition == "relax"]
    scores = []
    for td, idx, total in per:
        # Leave-one-out for relax trials: never baseline a trial against itself.
        base = [x for r, ri in relax if r is not td for x in ri]
        score = TrialScore(td.trial.subject, td.trial.condition, td.trial.trial, total, len(idx), None, None)
        if idx:
            score.index = float(np.median(idx))
            if len(base) >= 10:
                z = (score.index - np.mean(base)) / max(float(np.std(base)), _SD_FLOOR)
                score.arousal = float(np.clip(z / cfg.arousal_z_scale, -1, 1))
        scores.append(score)
    return scores


def auc(pos: list[float], neg: list[float]) -> float | None:
    """Probability a random task trial scores above a random relax trial (ties count half)."""
    if not pos or not neg:
        return None
    p, q = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((p > q).sum() + 0.5 * (p == q).sum()) / (p.size * q.size))


def summarise(scores: list[TrialScore]) -> dict:
    ok = [s for s in scores if s.arousal is not None]
    task = [s.arousal for s in ok if s.condition in STRESS]
    rest = [s.arousal for s in ok if s.condition == "relax"]
    subjects = sorted({s.subject for s in ok})
    up = 0
    for subj in subjects:
        t = [s.arousal for s in ok if s.subject == subj and s.condition in STRESS]
        r = [s.arousal for s in ok if s.subject == subj and s.condition == "relax"]
        up += bool(t and r and np.mean(t) > np.mean(r))
    epochs = sum(s.epochs for s in scores)
    return {
        "subjects": len(subjects),
        "trials_scored": len(ok),
        "clean_epoch_fraction": (sum(s.clean for s in scores) / epochs) if epochs else 0.0,
        "auc_task_vs_relax": auc(task, rest),
        "subjects_task_above_relax": up,
        "mean_arousal_relax": float(np.mean(rest)) if rest else None,
        **{f"mean_arousal_{c}": (float(np.mean(v)) if (v := [s.arousal for s in ok if s.condition == c]) else None)
           for c in STRESS},
    }
