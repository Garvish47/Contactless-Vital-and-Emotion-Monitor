"""Simulated EEG headset. Default layout: NeuroSky MindWave Mobile 2
(one forehead channel, Fp1, at 512 Hz). Any channel list works.

Used until the headset driver is wired, and by the tests, so the whole EEG
path (DSP, artifact gate, baseline, dashboard) runs with known truth.

Signal model, per channel, in microvolts
----------------------------------------
* background: 1/f-like noise (white through a one-pole low-pass), ~10 uV RMS
* alpha: 10 Hz rhythm, amplitude slowly modulated, ~10 uV peak at rest
* beta: 13-30 Hz band-limited noise, ~3 uV RMS at rest
* arousal u in [0, 1] scales alpha down (x0.5 at u=1) and beta up (x1.8),
  which is the textbook direction for cortical activation.

Scenarios
---------
Nothing happens before `quiet_seconds` (default 70 s) so the 60 s session
baseline is clean. After that, each scenario's event runs from 20 s to 35 s of
every 60 s cycle.

    steady        no event
    arousal_ramp  u rises from 0 to 1 over the event and back
    blink         ~250 uV blinks on the frontal channel(s) every ~1.2 s
    speaking      broadband muscle artifact on every channel (talking, jaw)
    poor_contact  the last frontal electrode lifts off: large wandering signal,
                  and the headset's own fit value goes bad, as ThinkGear reports it

Like the MindWave, the simulator also reports the headset's fit value and
eSense-style attention / meditation once a second.
    disconnect    no samples at all (read() returns None)
"""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from cvem.contracts import EegSample
from cvem.core.config import EegConfig

SCENARIOS = ("steady", "arousal_ramp", "blink", "speaking", "poor_contact", "disconnect")
CYCLE_S = 60.0
EVENT_START_S = 20.0
EVENT_END_S = 35.0
CHUNK_S = 0.125            # the ThinkGear source hands over ~1/8 s of raw per read
REST_AROUSAL = 0.2

BACKGROUND_UV = 10.0
ALPHA_UV = 10.0
BETA_UV = 3.0
BLINK_UV = 250.0
EMG_UV = 25.0


class SyntheticEeg:
    """Pure, clock-free generator: chunk(t0) -> EegSample with known truth."""

    def __init__(
        self,
        channels: tuple[str, ...] = ("Fp1",),
        frontal: tuple[str, ...] = ("Fp1",),
        scenario: str = "steady",
        seed: int = 0,
        fs: float = 512.0,
        quiet_seconds: float = 70.0,
        mains_hz: float = 50.0,
    ) -> None:
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}; expected one of {SCENARIOS}")
        self.channels = tuple(channels)
        self.frontal = tuple(frontal)
        self._next_status = 0.0
        self.scenario = scenario
        self.fs = fs
        self.quiet_seconds = quiet_seconds
        self.mains_hz = mains_hz
        self._rng = np.random.default_rng(seed)
        nch = len(self.channels)
        self._bg = np.zeros(nch)
        self._alpha_ph = self._rng.uniform(0, 2 * math.pi, nch)
        self._beta_sos = butter(4, [13.0, 30.0], btype="band", fs=fs, output="sos")
        self._beta_zi = np.stack([sosfilt_zi(self._beta_sos) * 0.0 for _ in range(nch)])
        self._emg_sos = butter(4, [30.0, min(100.0, fs / 2 - 1)], btype="band", fs=fs, output="sos")
        self._emg_zi = np.stack([sosfilt_zi(self._emg_sos) * 0.0 for _ in range(nch)])
        self._next_blink = 0.0
        self._lift = 0.0

    # -- truth --------------------------------------------------------------
    def in_event(self, t: float) -> bool:
        return t >= self.quiet_seconds and EVENT_START_S <= (t % CYCLE_S) < EVENT_END_S

    def arousal(self, t: float) -> float:
        """True arousal u in [0, 1] at scenario time t."""
        if self.scenario == "arousal_ramp" and self.in_event(t):
            u = ((t % CYCLE_S) - EVENT_START_S) / (EVENT_END_S - EVENT_START_S)
            return REST_AROUSAL + (1.0 - REST_AROUSAL) * (1.0 - abs(2.0 * u - 1.0))
        return REST_AROUSAL

    # -- generation ---------------------------------------------------------
    def chunk(self, t0: float, ts: float | None = None, duration: float = CHUNK_S) -> EegSample | None:
        n = max(1, int(round(duration * self.fs)))
        dt = 1.0 / self.fs
        t = t0 + np.arange(n) * dt
        event = self.in_event(t0)
        if self.scenario == "disconnect" and event:
            self._alpha_ph += 2 * math.pi * 10.0 * dt * n
            return None

        u = np.array([self.arousal(x) for x in t])
        alpha_gain = 1.0 - 0.5 * u
        beta_gain = 1.0 + 0.8 * u
        nch = len(self.channels)
        out = np.empty((nch, n))
        for c, ch in enumerate(self.channels):
            # 1/f-ish background: one-pole low-pass of white noise, sample by sample.
            w = self._rng.standard_normal(n)
            bg = np.empty(n)
            b = self._bg[c]
            for i in range(n):
                b = 0.97 * b + w[i]
                bg[i] = b
            self._bg[c] = b
            bg *= BACKGROUND_UV * math.sqrt(1 - 0.97 ** 2)

            f_alpha = 10.0 + 0.3 * math.sin(0.05 * t0 + c)
            ph = self._alpha_ph[c] + 2 * math.pi * f_alpha * dt * np.arange(1, n + 1)
            self._alpha_ph[c] = ph[-1] % (2 * math.pi)
            alpha = ALPHA_UV * (0.9 + 0.1 * np.sin(0.3 * t)) * np.sin(ph)

            beta, self._beta_zi[c] = sosfilt(self._beta_sos, self._rng.standard_normal(n), zi=self._beta_zi[c])
            beta *= BETA_UV / 0.45          # band-pass of unit white noise has RMS ~0.45 at these edges

            x = bg + alpha_gain * alpha + beta_gain * beta
            x += 2.0 * np.sin(2 * math.pi * self.mains_hz * t)   # a little mains pickup
            out[c] = x + 800.0                                     # dry electrodes sit on a DC offset

            if event and self.scenario == "speaking":
                emg, self._emg_zi[c] = sosfilt(self._emg_sos, self._rng.standard_normal(n), zi=self._emg_zi[c])
                out[c] += EMG_UV * emg / 0.6
            if event and self.scenario == "poor_contact" and ch == self.frontal[-1]:
                self._lift = self._lift * 0.99 + 40.0 * self._rng.standard_normal()
                out[c] += self._lift + 300.0 * self._rng.standard_normal(n)

        if event and self.scenario == "blink":
            for i, tt in enumerate(t):
                if tt >= self._next_blink:
                    self._next_blink = tt + 1.0 + 0.4 * self._rng.random()
                    self._blink_t = tt
            for c, ch in enumerate(self.channels):
                if ch in self.frontal and hasattr(self, "_blink_t"):
                    shape = BLINK_UV * np.exp(-0.5 * ((t - self._blink_t - 0.15) / 0.07) ** 2)
                    out[c] += shape
        stamp = t0 if ts is None else ts
        sample = EegSample(
            ts=stamp, t0=stamp, rate_hz=self.fs,
            data={ch: tuple(float(v) for v in out[c]) for c, ch in enumerate(self.channels)},
        )
        if t0 >= self._next_status:            # headset status, once a second
            self._next_status = float(int(t0)) + 1.0
            bad = event and self.scenario == "poor_contact"
            sample.contact = 0.5 + 0.1 * float(self._rng.random()) if bad else 0.0
            u0 = self.arousal(t0)
            sample.attention = float(np.clip(40 + 50 * u0 + 10 * self._rng.standard_normal(), 0, 100))
            sample.meditation = float(np.clip(70 - 40 * u0 + 10 * self._rng.standard_normal(), 0, 100))
        return sample

    @property
    def chunk_seconds(self) -> float:
        return max(1, int(round(CHUNK_S * self.fs))) / self.fs

    def generate(self, duration_s: float) -> list[EegSample | None]:
        """Every chunk for [0, duration_s), with no sleeping. For tests."""
        out: list[EegSample | None] = []
        step = self.chunk_seconds
        k = 0
        while k * step < duration_s - 1e-9:
            out.append(self.chunk(k * step, duration=step))
            k += 1
        return out


class SyntheticEegSource:
    """EegSource that paces SyntheticEeg in real time, for the live dashboard."""

    def __init__(self, cfg: EegConfig) -> None:
        syn = cfg.synthetic
        self._gen_args = dict(
            channels=cfg.channels,
            frontal=tuple(ch for ch in (cfg.frontal_left, cfg.frontal_right) if ch),
            scenario=syn.scenario,
            seed=syn.seed,
            fs=cfg.sample_rate_hz,
            quiet_seconds=syn.quiet_seconds,
            mains_hz=cfg.mains_hz,
        )
        self.name = f"synthetic ({syn.scenario})"
        self._gen: SyntheticEeg | None = None
        self._start = 0.0
        self._k = 0

    def open(self) -> None:
        self._gen = SyntheticEeg(**self._gen_args)
        self._start = time.monotonic()
        self._k = 0

    def read(self, timeout: float = 1.0) -> EegSample | None:
        if self._gen is None:
            raise RuntimeError("SyntheticEegSource.read() before open()")
        step = self._gen.chunk_seconds
        t0 = self._k * step
        wait = self._start + t0 + step - time.monotonic()
        if wait > timeout:
            time.sleep(timeout)
            return None
        if wait > 0:
            time.sleep(wait)
        self._k += 1
        return self._gen.chunk(t0, ts=self._start + t0, duration=step)

    def close(self) -> None:
        self._gen = None
