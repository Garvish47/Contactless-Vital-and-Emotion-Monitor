"""Simulated 60 GHz chest-phase radar.

Used until hardware arrives, and by the tests, so the whole radar path (DSP,
validity gate, vitals selector, dashboard) can be exercised with known truth.

Physical model
--------------
A FMCW radar sees chest displacement d(t) as phase: phi = 4*pi*d / lambda.
At 60.5 GHz, lambda ~= 4.96 mm, so the ~2 mm breathing excursion of a seated
adult is ~5 rad and the ~0.15 mm heartbeat is ~0.4 rad: heartbeat is roughly
20 dB under breathing, which is what makes radar HR hard. Phase is emitted
*wrapped* to [-pi, pi), as real devices report it, so the DSP must unwrap.

The module's own HR/BR are simulated too (truth plus small noise, once per
second), because the plan compares our DSP against the module's values.

Scenarios
---------
Each scenario scripts one event inside a repeating 60 s cycle, so a live demo
keeps exercising it: the event runs from t=20 s to t=30 s of every cycle.

    steady        no event
    motion        large broadband body motion; module flags motion, HR erratic
    no_person     nobody in front of the radar: noise only, no module HR/BR
    out_of_range  subject at 2.0 m (outside the 0.4..1.5 m band)
    disconnect    no samples at all (read() returns None)
    hr_ramp       HR ramps up by 30 bpm over the event, then back down
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from cvem.contracts import RadarSample
from cvem.core.config import RadarConfig

WAVELENGTH_M = 299_792_458.0 / 60.5e9     # ~4.96 mm
PHASE_PER_M = 4.0 * math.pi / WAVELENGTH_M

SCENARIOS = ("steady", "motion", "no_person", "out_of_range", "disconnect", "hr_ramp")
CYCLE_S = 60.0
EVENT_START_S = 20.0
EVENT_END_S = 30.0
CHUNK_S = 0.25            # one read() returns this much phase

BREATH_AMP_M = 2.0e-3     # peak chest excursion from breathing
HEART_AMP_M = 0.15e-3     # peak excursion from the heartbeat
PHASE_NOISE_RAD = 0.05    # white phase noise
DRIFT_RAD_PER_SQRT_S = 0.02
HR_RAMP_BPM = 30.0


@dataclass
class _Truth:
    hr_bpm: float
    br_bpm: float
    distance_m: float
    presence: bool
    motion: bool
    connected: bool


class SyntheticRadar:
    """Pure, clock-free generator: chunk(t0) -> RadarSample with known truth.

    Kept separate from the paced source so tests can generate minutes of data
    instantly and check the truth exactly.
    """

    def __init__(
        self,
        hr_bpm: float = 72.0,
        br_bpm: float = 15.0,
        distance_m: float = 0.8,
        scenario: str = "steady",
        seed: int = 0,
        phase_rate_hz: float = 20.0,
    ) -> None:
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}; expected one of {SCENARIOS}")
        self.hr_bpm = hr_bpm
        self.br_bpm = br_bpm
        self.distance_m = distance_m
        self.scenario = scenario
        self.fs = phase_rate_hz
        self._rng = np.random.default_rng(seed)
        # Running oscillator phases, so frequency changes (hr_ramp, HRV jitter)
        # stay continuous instead of jumping.
        self._heart_ph = 0.0
        self._breath_ph = 0.0
        self._drift = 0.0
        self._motion = 0.0
        self._next_module_s = 0.0

    # -- truth --------------------------------------------------------------
    def truth(self, t: float) -> _Truth:
        """Ground truth at scenario time t (seconds since start)."""
        in_event = EVENT_START_S <= (t % CYCLE_S) < EVENT_END_S
        hr = self.hr_bpm
        if self.scenario == "hr_ramp" and in_event:
            # Up over the first half of the event, back down over the second.
            u = ((t % CYCLE_S) - EVENT_START_S) / (EVENT_END_S - EVENT_START_S)
            hr += HR_RAMP_BPM * (1.0 - abs(2.0 * u - 1.0))
        return _Truth(
            hr_bpm=hr,
            br_bpm=self.br_bpm,
            distance_m=2.0 if (self.scenario == "out_of_range" and in_event) else self.distance_m,
            presence=not (self.scenario == "no_person" and in_event),
            motion=self.scenario == "motion" and in_event,
            connected=not (self.scenario == "disconnect" and in_event),
        )

    # -- generation ---------------------------------------------------------
    def chunk(self, t0: float, ts: float | None = None, duration: float = CHUNK_S) -> RadarSample | None:
        """Phase samples covering [t0, t0+duration), or None while disconnected.

        `ts` is the monotonic time stamped on the sample; tests pass scenario
        time, the paced source passes time.monotonic().
        """
        truth = self.truth(t0)
        n = max(1, int(round(duration * self.fs)))
        dt = 1.0 / self.fs
        if not truth.connected:
            self._advance(n, dt, truth)   # the body keeps breathing while unplugged
            return None

        phase = np.empty(n)
        for i in range(n):
            tr = self.truth(t0 + i * dt)
            # Mild beat-to-beat jitter (~2 %), so the heart line is not a perfect tone.
            f_heart = tr.hr_bpm / 60.0 * (1.0 + 0.02 * self._rng.standard_normal())
            f_breath = tr.br_bpm / 60.0
            self._heart_ph += 2 * math.pi * f_heart * dt
            self._breath_ph += 2 * math.pi * f_breath * dt
            self._drift += DRIFT_RAD_PER_SQRT_S * math.sqrt(dt) * self._rng.standard_normal()
            if tr.presence:
                # Breathing is not a pure sine: a 2nd harmonic gives the usual
                # faster-inhale shape and puts energy where HR search must ignore it.
                breath = BREATH_AMP_M * (math.sin(self._breath_ph) + 0.25 * math.sin(2 * self._breath_ph))
                heart = HEART_AMP_M * math.sin(self._heart_ph)
                # Reflected power falls with range; model it as a weaker chest signal.
                gain = min(1.0, (0.8 / tr.distance_m) ** 2)
                disp = gain * (breath + heart)
            else:
                disp = 0.0
            if tr.motion:
                # Body sway: a random walk of a few mm, far bigger than the heartbeat.
                self._motion += 1.5e-3 * math.sqrt(dt) * self._rng.standard_normal() * 4
            else:
                self._motion *= 0.9
            phase[i] = PHASE_PER_M * (disp + self._motion) + self._drift + PHASE_NOISE_RAD * self._rng.standard_normal()
        wrapped = (phase + math.pi) % (2 * math.pi) - math.pi

        sample = RadarSample(
            ts=t0 if ts is None else ts,
            phase=tuple(float(x) for x in wrapped),
            phase_rate_hz=self.fs,
            phase_t0=t0 if ts is None else ts,
            distance_m=truth.distance_m + 0.01 * float(self._rng.standard_normal()) if truth.presence else None,
            presence=truth.presence,
            motion=truth.motion,
        )
        # The module reports its own HR/BR once per second.
        if t0 >= self._next_module_s:
            self._next_module_s = math.floor(t0) + 1.0
            if truth.presence:
                if truth.motion:
                    sample.module_hr_bpm = float(truth.hr_bpm + self._rng.uniform(-35, 35))
                    sample.module_br_bpm = float(truth.br_bpm + self._rng.uniform(-8, 8))
                else:
                    sample.module_hr_bpm = float(truth.hr_bpm + 1.5 * self._rng.standard_normal())
                    sample.module_br_bpm = float(truth.br_bpm + 0.5 * self._rng.standard_normal())
        return sample

    def _advance(self, n: int, dt: float, truth: _Truth) -> None:
        self._heart_ph += 2 * math.pi * truth.hr_bpm / 60.0 * dt * n
        self._breath_ph += 2 * math.pi * truth.br_bpm / 60.0 * dt * n

    def generate(self, duration_s: float) -> list[RadarSample | None]:
        """Every chunk for [0, duration_s), with no sleeping. For tests and replay fixtures."""
        out: list[RadarSample | None] = []
        step = self.chunk_seconds
        t = 0.0
        while t < duration_s - 1e-9:
            out.append(self.chunk(t, duration=step))
            t += step
        return out

    @property
    def chunk_seconds(self) -> float:
        """CHUNK_S rounded to a whole number of samples at this phase rate."""
        return max(1, int(round(CHUNK_S * self.fs))) / self.fs


class SyntheticRadarSource:
    """RadarSource that paces SyntheticRadar in real time, for the live dashboard."""

    def __init__(self, cfg: RadarConfig) -> None:
        syn = cfg.synthetic
        self._gen_args = dict(
            hr_bpm=syn.hr_bpm,
            br_bpm=syn.br_bpm,
            distance_m=syn.distance_m,
            scenario=syn.scenario,
            seed=syn.seed,
            phase_rate_hz=cfg.phase_rate_hz,
        )
        self.name = f"synthetic ({syn.scenario})"
        self._gen: SyntheticRadar | None = None
        self._start = 0.0
        self._t = 0.0

    def open(self) -> None:
        self._gen = SyntheticRadar(**self._gen_args)
        self._start = time.monotonic()
        self._t = 0.0

    def read(self, timeout: float = 1.0) -> RadarSample | None:
        if self._gen is None:
            raise RuntimeError("SyntheticRadarSource.read() before open()")
        step = self._gen.chunk_seconds
        due = self._start + self._t + step        # a chunk is available once its span has elapsed
        wait = due - time.monotonic()
        if wait > timeout:
            time.sleep(timeout)
            return None
        if wait > 0:
            time.sleep(wait)
        t0 = self._t
        self._t += step
        return self._gen.chunk(t0, ts=self._start + t0, duration=step)

    def close(self) -> None:
        self._gen = None
