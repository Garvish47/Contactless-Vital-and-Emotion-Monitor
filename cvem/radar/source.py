"""RadarSource: the one interface every radar input implements.

The rest of CVEM never talks to a device directly. A synthetic generator, a
replayed recording and a real module over USB-UART all look the same from the
worker's side: open(), then read() in a loop, then close(). Changing the radar
part means writing one new implementation, not touching the pipeline.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from cvem.contracts import RadarSample
from cvem.core.config import RadarConfig


@runtime_checkable
class RadarSource(Protocol):
    name: str   # short label for the dashboard, e.g. "synthetic (steady)" or "COM5"

    def open(self) -> None:
        """Acquire the device or start the generator. Raises on failure."""

    def read(self, timeout: float = 1.0) -> RadarSample | None:
        """Block up to `timeout` s for the next sample.

        Returns None when nothing arrived in time. None is not an error: the
        validity gate turns a long enough run of them into "no data".
        """

    def close(self) -> None:
        """Release the device. Safe to call more than once."""


def open_source(cfg: RadarConfig) -> RadarSource:
    """Build (but do not open) the source named by `radar.source` in config.yaml."""
    kind = cfg.source.strip().lower()
    if kind == "synthetic":
        from cvem.radar.synthetic import SyntheticRadarSource
        return SyntheticRadarSource(cfg)
    if kind == "replay":
        from cvem.radar.replay import ReplayRadarSource
        return ReplayRadarSource(cfg)
    if kind == "serial":
        raise NotImplementedError("radar.source 'serial' lands once the radar part is chosen (Phase 5)")
    raise ValueError(f"unknown radar.source {cfg.source!r}; expected synthetic | replay | serial")
