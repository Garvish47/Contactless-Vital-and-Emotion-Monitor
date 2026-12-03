"""EegSource: the one interface every EEG input implements.

Same contract as cvem.radar.source: open(), read() in a loop, close().
Changing headset means one new implementation, not touching the pipeline.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from cvem.contracts import EegSample
from cvem.core.config import EegConfig


@runtime_checkable
class EegSource(Protocol):
    name: str   # short label for the dashboard, e.g. "synthetic (steady)" or "MindWave (COM7)"

    def open(self) -> None:
        """Connect to the headset or start the generator. Raises on failure."""

    def read(self, timeout: float = 1.0) -> EegSample | None:
        """Block up to `timeout` s for the next chunk. None means nothing arrived (not an error)."""

    def close(self) -> None:
        """Release the device. Safe to call more than once."""


def open_source(cfg: EegConfig) -> EegSource:
    """Build (but do not open) the source named by `eeg.source` in config.yaml."""
    kind = cfg.source.strip().lower()
    if kind == "synthetic":
        from cvem.eeg.synthetic import SyntheticEegSource
        return SyntheticEegSource(cfg)
    if kind == "thinkgear":
        from cvem.eeg.thinkgear import ThinkGearEegSource
        return ThinkGearEegSource(cfg)
    if kind == "replay":
        from cvem.eeg.replay import ReplayEegSource
        return ReplayEegSource(cfg)
    raise ValueError(f"unknown eeg.source {cfg.source!r}; expected synthetic | thinkgear | replay")
