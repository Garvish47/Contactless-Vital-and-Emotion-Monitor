"""Radar validity gate: may this radar reading be shown?

`valid` decides whether the HR tile shows radar HR or falls back to camera
rPPG, so every rule here is written to fail closed: missing information makes
a reading invalid, never valid by default.

Rules run in a fixed order and the first one that fails supplies the reason
shown on the Radar tile. The order puts causes before symptoms: if nobody is
there, "no person" is more useful than "HR out of range".

All thresholds come from `radar.validity` in config.yaml (RadarValidityConfig).
"""

from __future__ import annotations

from dataclasses import dataclass

from cvem.core.config import RadarValidityConfig

# Reasons, in rule order. Kept as constants so the UI and tests match exactly.
NO_DATA = "no data"
NO_PERSON = "no person"
MOVE_CLOSER = "move closer"
MOVE_FURTHER = "move further"
MOTION = "motion"
WARMING_UP = "warming up"
NO_HR = "no HR yet"
HR_RANGE = "HR out of range"
BR_RANGE = "BR out of range"
UNSTABLE = "unstable"
WEAK_SIGNAL = "weak signal"      # applies to our DSP value only, never to `valid`


@dataclass(frozen=True)
class GateInput:
    now: float                         # time.monotonic() of this check
    last_sample_ts: float | None       # newest sample received, None if none ever
    stream_seconds: float              # continuous data since the last (re)connect
    hr_bpm: float | None               # the HR that would be shown
    br_bpm: float | None
    presence: bool | None = None       # None = the module does not report it
    distance_m: float | None = None
    motion: bool | None = None
    prev_hr_bpm: float | None = None   # the previous HR reading, for the jump rule
    prev_hr_ts: float | None = None
    hr_ts: float | None = None         # when hr_bpm was measured; defaults to `now`


def check(g: GateInput, v: RadarValidityConfig) -> tuple[bool, str]:
    """Return (valid, reason). reason is "" when valid."""
    if g.last_sample_ts is None or g.now - g.last_sample_ts > v.max_gap_seconds:
        return False, NO_DATA
    # presence / distance / motion are optional: a module that does not report
    # them simply skips those rules instead of failing them.
    if g.presence is False:
        return False, NO_PERSON
    if g.distance_m is not None:
        if g.distance_m < v.distance_m[0]:
            return False, MOVE_FURTHER
        if g.distance_m > v.distance_m[1]:
            return False, MOVE_CLOSER
    if g.motion:
        return False, MOTION
    if g.stream_seconds < v.min_seconds:
        return False, WARMING_UP
    if g.hr_bpm is None:
        return False, NO_HR
    if not v.hr_bpm[0] <= g.hr_bpm <= v.hr_bpm[1]:
        return False, HR_RANGE
    if g.br_bpm is not None and not v.br_bpm[0] <= g.br_bpm <= v.br_bpm[1]:
        return False, BR_RANGE
    if g.prev_hr_bpm is not None and g.prev_hr_ts is not None:
        dt = max((g.hr_ts if g.hr_ts is not None else g.now) - g.prev_hr_ts, 1e-3)
        if abs(g.hr_bpm - g.prev_hr_bpm) / dt > v.max_hr_jump_bpm_per_s:
            return False, UNSTABLE
    return True, ""


def dsp_trusted(snr: float, v: RadarValidityConfig) -> bool:
    """Whether our DSP's value is clean enough to show beside the module's."""
    return snr >= v.dsp_snr_min
