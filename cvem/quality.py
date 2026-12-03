"""Heart-rate signal-quality gate.

Turns a spectral signal-to-noise ratio and a buffer-fill ratio into the
user-facing trust state. Thresholds come from QualityConfig (config.yaml) so
they can be tuned against live software without code edits.
"""

from __future__ import annotations

from cvem.core.config import QualityConfig


def classify_quality(snr: float, fill_ratio: float, q: QualityConfig) -> str:
    """Return 'good' | 'weak' | 'unavailable'."""
    if fill_ratio < q.min_fill:
        return "unavailable"
    if snr >= q.snr_good:
        return "good"
    if snr >= q.snr_weak:
        return "weak"
    return "unavailable"
