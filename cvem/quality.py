"""Heart-rate signal-quality gate.

Turns a spectral signal-to-noise ratio and a buffer-fill ratio into the
user-facing trust state. Thresholds are heuristic and meant to be tuned against
live software (see docs/architecture.md) — they are deliberately simple here.
"""

from __future__ import annotations

# Tunable thresholds (spectral peak prominence). Calibrate against a real signal.
_SNR_GOOD = 4.0
_SNR_WEAK = 2.0
_MIN_FILL = 0.6  # need ≥60% of the window populated to trust anything


def classify_quality(snr: float, fill_ratio: float) -> str:
    """Return 'good' | 'weak' | 'unavailable'."""
    if fill_ratio < _MIN_FILL:
        return "unavailable"
    if snr >= _SNR_GOOD:
        return "good"
    if snr >= _SNR_WEAK:
        return "weak"
    return "unavailable"
