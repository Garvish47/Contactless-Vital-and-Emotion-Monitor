"""Synthetic validation of the rPPG HR estimator (the one custom algorithm).

Generates an ROI-RGB trace with a known pulse rate, variable fps, and noise,
then checks estimate_hr() recovers the rate. Run with:

    python -m pytest tests/test_rppg_synthetic.py     # or:
    python tests/test_rppg_synthetic.py
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from cvem.contracts import RGBSample
from cvem import rppg


def _synth_samples(true_bpm: float, duration: float = 12.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    f = true_bpm / 60.0
    t = 0.0
    samples = []
    while t < duration:
        pulse = 0.6 * np.sin(2 * np.pi * f * t)
        r = 130 + 0.2 * pulse + rng.normal(0, 0.3)
        g = 120 + 1.0 * pulse + rng.normal(0, 0.3)   # green carries the pulse
        b = 110 + 0.1 * pulse + rng.normal(0, 0.3)
        samples.append(RGBSample(ts=t, r=r, g=g, b=b))
        t += 1.0 / (28 + rng.uniform(0, 6))          # jittery 28-34 fps
    return samples


def test_recovers_known_rate():
    for true_bpm in (54.0, 72.0, 96.0):
        hr = rppg.estimate_hr(_synth_samples(true_bpm))
        assert hr.bpm is not None, f"no HR for {true_bpm}"
        assert abs(hr.bpm - true_bpm) <= 6.0, f"{true_bpm} -> {hr.bpm}"


if __name__ == "__main__":
    for true_bpm in (54.0, 72.0, 96.0):
        hr = rppg.estimate_hr(_synth_samples(true_bpm))
        status = "PASS" if (hr.bpm is not None and abs(hr.bpm - true_bpm) <= 6.0) else "CHECK"
        print(f"true={true_bpm:5.1f}  est={hr.bpm}  quality={hr.quality}  -> {status}")
