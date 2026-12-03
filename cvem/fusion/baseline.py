"""Per-session personal baseline for one physiological value (fusion_contract.md §2.3).

Absolute BPM means nothing across subjects, so arousal is a z-score against the
subject's own quiet period at the start of the session. One instance per value
(rPPG HR, radar HR, radar BR).

The quiet period is counted in accepted samples, not wall-clock seconds: the
caller feeds one value per second only while the source is trustworthy and the
subject is silent, so an interrupted baseline simply takes longer instead of
being built from half the data.
"""

from __future__ import annotations

import math

# With require_clean_baseline: false, arousal may start after this many samples.
# For demos only; the evaluation always uses a full baseline.
PARTIAL_BASELINE_SAMPLES = 10


class PhysioBaseline:
    def __init__(self, capture_seconds: float, sd_floor: float, require_full: bool = True) -> None:
        self.needed = max(2, int(round(capture_seconds)))
        self.sd_floor = sd_floor
        self.require_full = require_full
        self.reset()

    def reset(self, since: float | None = None) -> None:
        """Start over. Samples timestamped at or before `since` are refused, so a
        reading taken before the reset cannot seed the new baseline."""
        self._values: list[float] = []
        self._last_ts: float | None = since
        self.mean: float | None = None
        self.sd: float | None = None

    @property
    def count(self) -> int:
        return len(self._values)

    @property
    def complete(self) -> bool:
        return self.count >= self.needed

    @property
    def ready(self) -> bool:
        """True once z() may be used."""
        if self.complete:
            return True
        return not self.require_full and self.count >= min(PARTIAL_BASELINE_SAMPLES, self.needed)

    @property
    def progress(self) -> float:
        return min(1.0, self.count / self.needed)

    def add(self, ts: float, value: float) -> bool:
        """Offer one sample. Ignored once complete, or if `ts` is not newer than the
        last accepted sample (the same HR estimate read twice). Returns True if used."""
        if self.complete or value is None or not math.isfinite(value):
            return False
        if self._last_ts is not None and ts <= self._last_ts:
            return False
        self._values.append(float(value))
        self._last_ts = ts
        self._recompute()
        return True

    def _recompute(self) -> None:
        n = len(self._values)
        mean = sum(self._values) / n
        var = sum((v - mean) ** 2 for v in self._values) / (n - 1) if n > 1 else 0.0
        self.mean = mean
        self.sd = max(math.sqrt(var), self.sd_floor)

    def z(self, value: float) -> float | None:
        if not self.ready or self.mean is None:
            return None
        return (value - self.mean) / self.sd


__all__ = ["PhysioBaseline", "PARTIAL_BASELINE_SAMPLES"]
