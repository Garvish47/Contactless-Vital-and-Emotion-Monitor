"""Threshold alerting (SRS FR-13, camera requirements C10).

Two kinds of alert, both read from the `alerts:` section of config.yaml:

    hr_high / hr_low   the HR the HR tile shows (vitals selector output) stays
                       above hr_max / below hr_min for sustained_seconds
    affect             a sustained negative-affect state from the fusion engine:
                       "stress" (negative expression + raised physiological
                       arousal, i.e. both channels agree) for sustained_seconds,
                       or "hidden_anxiety" as soon as fusion labels it, because
                       fusion has already required it to hold for
                       fusion.sustain_seconds and holding it again would only
                       delay the banner behind the Fused affect tile.

Debounce, both ways. An alert raises only after its condition has held for its
whole sustain time; a single reading never raises one. A missing reading (HR
unavailable for a second, fusion briefly stale) neither breaks nor extends the
hold unless the gap exceeds MAX_GAP_S, so a one-second dropout does not restart
a ten-second clock. Once raised, an alert clears only after its condition has
been absent for clear_seconds, so a value hovering at the threshold cannot make
the banner flicker. An alert whose data stops arriving clears the same way:
an alert about a reading nobody is taking any more is not true "now".

Pure and clock-free: `update(now, vitals, affect)` takes the time, so the rules
are tested with simulated seconds. The HR worker calls it once a second.
"""

from __future__ import annotations

from dataclasses import dataclass

from cvem.contracts import AffectState
from cvem.core.config import AlertConfig

# A gap in the data longer than this breaks a hold that is still building.
MAX_GAP_S = 3.0

HR_HIGH = "hr_high"
HR_LOW = "hr_low"
AFFECT = "affect"
ALERT_KINDS = (HR_HIGH, HR_LOW, AFFECT)

# Fusion states that have already been sustained by the fusion engine itself.
PRE_SUSTAINED_STATES = ("hidden_anxiety",)


@dataclass(frozen=True)
class Alert:
    kind: str           # one of ALERT_KINDS
    message: str        # short, banner-ready, e.g. "HR 132 > 120 bpm"
    level: str          # "warn" | "bad" (theme.STATE_COLOURS key)
    since: float        # when the alert was raised (monotonic)


class _Hold:
    """One debounced condition: raise after `required` s true, clear after `clear` s not."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.onset: float | None = None       # when the condition started holding
        self.last_true: float | None = None
        self.absent_since: float | None = None
        self.active_since: float | None = None

    @property
    def active(self) -> bool:
        return self.active_since is not None

    def update(self, now: float, cond: bool | None, required: float, clear: float) -> bool:
        if cond:
            if self.onset is None or (self.last_true is not None and now - self.last_true > MAX_GAP_S):
                self.onset = now
            self.last_true = now
            self.absent_since = None
            if not self.active and now - self.onset >= required:
                self.active_since = now
            return self.active

        # cond is False (condition measured absent) or None (no data).
        if cond is False:
            self.onset = None
        elif self.last_true is not None and now - self.last_true > MAX_GAP_S:
            self.onset = None
        if self.active:
            if self.absent_since is None:
                self.absent_since = now
            if now - self.absent_since >= clear:
                self.active_since = None
                self.absent_since = None
        return self.active


class AlertEngine:
    def __init__(self, cfg: AlertConfig) -> None:
        self.cfg = cfg
        self._holds = {kind: _Hold() for kind in ALERT_KINDS}
        self._last_hr: float | None = None
        self._last_state: str | None = None

    def reset(self) -> None:
        for h in self._holds.values():
            h.reset()
        self._last_hr = None
        self._last_state = None

    def update(self, now: float, vitals=None, affect: AffectState | None = None) -> list[Alert]:
        """Advance every condition to `now` and return the alerts active now.

        `vitals` is a cvem.vitals.SelectedVitals (what the HR tile shows);
        `affect` is the fusion engine's latest state, or None when it is stale.
        """
        c = self.cfg
        if not c.enabled:
            return []

        hr = None
        if vitals is not None and vitals.hr_bpm is not None and vitals.hr_quality in c.hr_qualities:
            hr = float(vitals.hr_bpm)
            self._last_hr = hr
        hold = self._holds
        hold[HR_HIGH].update(now, None if hr is None else hr > c.hr_max, c.sustained_seconds, c.clear_seconds)
        hold[HR_LOW].update(now, None if hr is None else hr < c.hr_min, c.sustained_seconds, c.clear_seconds)

        state = None
        if affect is not None and affect.state != "unavailable":
            state = affect.state
            if state in c.affect_states:
                self._last_state = state
        required = 0.0 if state in PRE_SUSTAINED_STATES else c.sustained_seconds
        hold[AFFECT].update(now, None if state is None else state in c.affect_states,
                            required, c.clear_seconds)

        out: list[Alert] = []
        if hold[HR_HIGH].active:
            out.append(Alert(HR_HIGH, self._hr_message(">", c.hr_max), "bad", hold[HR_HIGH].active_since))
        if hold[HR_LOW].active:
            out.append(Alert(HR_LOW, self._hr_message("<", c.hr_min), "bad", hold[HR_LOW].active_since))
        if hold[AFFECT].active:
            s = self._last_state or "stress"
            label = s.replace("_", " ").upper()
            level = "bad" if s in PRE_SUSTAINED_STATES else "warn"
            out.append(Alert(AFFECT, label, level, hold[AFFECT].active_since))
        return out

    def _hr_message(self, op: str, limit: float) -> str:
        hr = f"{self._last_hr:.0f}" if self._last_hr is not None else "?"
        return f"HR {hr} {op} {limit:.0f} bpm"


def banner_text(alerts: list[Alert]) -> str:
    """One line for the dashboard banner, most severe first."""
    ordered = sorted(alerts, key=lambda a: (a.level != "bad", ALERT_KINDS.index(a.kind)))
    return "  ·  ".join(a.message for a in ordered)


__all__ = ["Alert", "AlertEngine", "ALERT_KINDS", "AFFECT", "HR_HIGH", "HR_LOW", "MAX_GAP_S", "banner_text"]
