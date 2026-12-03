"""Vitals selector: which heart rate the HR tile shows (SRS UC-10, FR-10).

    radar HR   if the radar reading is valid
    camera HR  else, if rPPG quality is "good" or "weak" (decided 2026-11-29)
    nothing    else

Switching *to* camera is immediate: an invalid radar reading must never stay
on screen. Switching *back* to radar waits until radar has stayed valid for
`radar.selector_return_seconds`, so a reading that flickers valid/invalid
cannot make the tile flicker between sources.

BR comes from radar only; there is no fallback for it (SRS §9).

Pure and clock-free: `select()` takes `now`, so the switching rules are tested
with simulated time. The HR worker calls it once a second.
"""

from __future__ import annotations

from dataclasses import dataclass

from cvem.contracts import HRResult, RadarVitals

RADAR = "radar"
CAMERA = "camera"
CAMERA_QUALITIES = ("good", "weak")


@dataclass(frozen=True)
class SelectedVitals:
    hr_bpm: float | None
    hr_source: str | None        # "radar" | "camera" | None
    hr_quality: str              # "good" for radar; rPPG's own quality for camera; else "unavailable"
    br_bpm: float | None         # radar only
    radar_reason: str            # why radar is not the source ("" when it is)
    ts: float


class VitalsSelector:
    def __init__(self, return_seconds: float = 3.0, radar_max_age: float = 3.0) -> None:
        self.return_seconds = return_seconds
        self.radar_max_age = radar_max_age
        self._source: str | None = None
        self._radar_valid_since: float | None = None

    @property
    def source(self) -> str | None:
        return self._source

    def select(self, now: float, radar: RadarVitals | None, rppg: HRResult | None) -> SelectedVitals:
        if radar is not None and now - radar.ts > self.radar_max_age:
            radar = None                         # the radar worker stopped publishing
        radar_ok = radar is not None and radar.valid and radar.hr_bpm is not None

        if radar_ok:
            if self._radar_valid_since is None:
                self._radar_valid_since = now
        else:
            self._radar_valid_since = None

        if self._source == RADAR and not radar_ok:
            self._source = None                  # leave radar at once
        if self._source != RADAR and radar_ok and now - self._radar_valid_since >= self.return_seconds:
            self._source = RADAR

        if radar is None:
            reason = "radar off"
        elif radar_ok and self._source != RADAR:
            reason = "settling"
        else:
            reason = radar.reason

        br = radar.br_bpm if radar_ok else None
        if self._source == RADAR:
            return SelectedVitals(radar.hr_bpm, RADAR, "good", br, "", now)

        if rppg is not None and rppg.bpm is not None and rppg.quality in CAMERA_QUALITIES:
            self._source = CAMERA
            return SelectedVitals(rppg.bpm, CAMERA, rppg.quality, br, reason, now)

        self._source = None
        return SelectedVitals(None, None, "unavailable", br, reason, now)
