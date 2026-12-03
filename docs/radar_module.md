# CVEM Radar Module

Radar is the **first-choice source for heart rate (HR) and breathing rate (BR)**. Camera rPPG HR
takes over whenever the radar reading is invalid. This document is the radar module's own spec.
[`fusion_contract.md`](fusion_contract.md) defers the BR band and frame parsing to it.

> Status (29 Nov 2026): Phases 1 to 4 are built. Phases 1 to 3 are tested on simulated data,
> including the dashboard. Phase 4 scores our DSP on a public dataset (§8). No radar hardware has
> been sourced yet. The target part is a 60 GHz module similar to the Hi-Link HLK-LD6002.

---

## 1. Decisions

| Topic | Decision |
|---|---|
| Role | Radar HR is shown first. Camera rPPG HR takes over when radar is invalid. |
| Must-have outputs | HR, BR, and a validity flag with a reason |
| Nice-to-have | Presence, distance and motion. Used only if the module gives them cheaply, to guide positioning and explain instability |
| Deferred | HRV (needs beat-to-beat timing). Arousal output for fusion (comes with the fusion engine) |
| HR range | 60 to 150 bpm (the module's limit), replacing the SRS's 40 to 180 |
| Hardware | Not sourced. Similar to HLK-LD6002, connected through a USB-UART adapter, on Windows 11 |
| Estimators | Both the module's own HR/BR and our DSP on raw phase, compared side by side |
| Shown HR | The module's HR, with our DSP's beside it. If the module reports no HR, our DSP's HR is shown when its SNR is high enough |
| Data before hardware | Synthetic first, then public recordings, then our own recorded sessions |
| Raw data | May be recorded to disk for replay |
| Goal | A repeatable capstone demo with seated volunteers at a marked distance |

## 2. Data flow

```
 Synthetic ─┐
 Replay ────┼─► RadarSource.read() ─► RadarEstimator.push()
 Serial ────┘                               │  once per second: update(now)
                                            ▼
                      ┌─────────── buffer: last 20 s of phase ───────────┐
                      │  module HR/BR (latest)     our DSP on phase       │
                      └──────────────► validity gate ◄───────────────────┘
                                            │ RadarVitals(valid, reason, …)
                                            ▼
                     SharedState ─► vitals selector ─► HR tile (labels its source)
                                       ▲
                          camera rPPG HR (fallback)
```

| File | Role |
|---|---|
| `cvem/radar/source.py` | `RadarSource` interface (`open`, `read`, `close`) and the `open_source()` factory |
| `cvem/radar/synthetic.py` | Simulated 60 GHz radar: wrapped chest phase plus the module's own HR/BR, with scripted scenarios |
| `cvem/radar/dsp.py` | Our HR/BR estimator (pure functions) |
| `cvem/radar/validity.py` | Rule gate that returns `valid` and the reason shown on the tile |
| `cvem/radar/estimator.py` | `RadarEstimator`: buffering, both estimators and the gate. Has no threads and no clock |
| `cvem/radar/worker.py` | `RadarWorker`: the radar thread. Starts only on **Connect** and publishes `RadarVitals` once a second |
| `cvem/radar/replay.py` | Safe loader for the Zenodo dataset, plus `ReplayRadarSource`, which plays one recording at real speed |
| `cvem/radar/evaluation.py` | ECG and accelerometer reference extraction, and per-window scoring of our DSP |
| `scripts/eval_radar_dataset.py` | Command-line scoring over the whole dataset; writes CSVs to `logs/radar_eval/` |
| `cvem/vitals.py` | `VitalsSelector`: radar HR if valid, else camera HR if its quality is good or weak, else nothing |
| `cvem/contracts.py` | `RadarSample` (input) and `RadarVitals` (output) |

To change the radar part, add one `RadarSource` implementation. Everything after the source sees
only `RadarSample`, where every field is optional because modules report different things.

## 3. Our DSP

```
wrapped phase → unwrap → linear detrend
   ├─ BR: band-pass 0.15–0.5 Hz (9–30/min) → Welch → peak
   └─ HR: band-pass 1.0–2.5 Hz (60–150 bpm) → Welch → remove breathing harmonics → peak
```

- **Why phase.** At 60.5 GHz the wavelength λ is about 4.96 mm. Chest displacement d shows up as
  phase φ = 4πd/λ. Breathing (about 2 mm) gives about 5 rad. The heartbeat (about 0.15 mm) gives
  about 0.4 rad, roughly 20 dB weaker.
- **Why the harmonic mask.** Breathing isn't a pure sine, so its higher harmonics fall inside the
  HR band and can be stronger than the heart line. Once BR is known, the bins within ±0.04 Hz of
  each harmonic from 2× to 12× BR are removed before the HR peak is picked. *Known blind spot:*
  an HR lying on a breathing harmonic is masked with it. This only affects the comparison column,
  because the shown HR is the module's.
- **SNR.** Peak power divided by mean in-band power, the same definition `rppg.py` uses. Our DSP's
  value is shown only when SNR ≥ `validity.dsp_snr_min` (8.0). On synthetic data, a real signal
  scores 14 to 40 and an empty room scores up to about 6. **Retune this on real data.**
- **Window.** 20 s, because BR at 9/min needs about 20 s of data to resolve. The cost is that our
  DSP lags fast HR changes and can lose confidence during them. The module's value is unaffected.

## 4. Validity gate

Rules run in this order, and the first one that fails supplies the reason. Causes come before
symptoms, so "no person" wins over "HR out of range". Missing data never counts as valid. Presence,
distance and motion rules are skipped when the module doesn't report those values.

| # | Rule | Default (`radar.validity`) | Reason |
|---|---|---|---|
| 1 | No samples for too long | > 2 s | `no data` |
| 2 | Module reports nobody | presence false | `no person` |
| 3 | Distance outside band | 0.4–1.5 m | `move further` / `move closer` |
| 4 | Module reports motion | motion true | `motion` |
| 5 | Not enough continuous data | < 10 s | `warming up` |
| 6 | No HR available | — | `no HR yet` |
| 7 | HR outside range | 60–150 bpm | `HR out of range` |
| 8 | BR outside range | 9–30 /min | `BR out of range` |
| 9 | HR jump between module readings | > 15 bpm/s | `unstable` |

Two buffering rules:

- A gap in the phase stream clears the phase buffer, because unwrapping across a gap would invent
  a jump. Warm-up then restarts.
- Values older than 2 s are dropped, and our DSP never re-shows an old window as current.

All of these numbers are starting points from the 29 Nov 2026 plan and are expected to be tuned.

## 5. Simulator scenarios

Each scenario fires its event between 20 s and 30 s of every 60 s cycle, so a live demo keeps
exercising it. Set the scenario with `radar.synthetic.scenario`.

| Scenario | Event | Expected tile |
|---|---|---|
| `steady` | none | valid after a 10 s warm-up |
| `motion` | body sway of a few mm; module HR off by up to 35 bpm | `motion` |
| `no_person` | nobody there | `no person` |
| `out_of_range` | subject at 2.0 m | `move closer` |
| `disconnect` | no samples | `no data`, then `warming up`, then valid |
| `hr_ramp` | HR +30 bpm and back over 10 s | valid throughout; our DSP lags |

## 6. Dashboard

- **HR tile.** Shows the selector's choice. Under the value it says `source: radar`, or
  `camera (good|weak)` followed by why radar isn't being used, such as `camera (weak) · radar: motion`.
  The switch to camera is immediate. The switch back to radar waits until radar has stayed valid for
  `selector_return_seconds` (3 s).
- **Radar tile.** Shows module HR and BR, then our DSP's HR and the distance. When the reading is
  invalid, it shows the reason instead.
- **Radar control row.** **Connect** turns the radar on and off. **Source** has only the simulator
  for now; serial and replay are added when they're built. **Scenario** picks the simulator event,
  which is useful for rehearsing the fallback.
- **Session log.** Each second it now also logs `hr_shown_bpm`, `hr_source`, `br_bpm`,
  `radar_hr_bpm`, `radar_hr_dsp_bpm`, `radar_valid` and `radar_reason`. `hr_bpm` and `hr_quality`
  still hold the camera rPPG values, so earlier analyses keep their meaning.
- **Tile sizes.** The column now holds seven tiles of 65 px each (previously six of 74 px).

## 7. Tests

```
python -m pytest tests/test_radar_synthetic.py tests/test_radar_dsp.py tests/test_vitals_selector.py tests/test_radar_replay.py
```

- **Phase 1 (simulator, config, factory).** 15 tests.
- **Phase 2 (DSP, gate, estimator).** HR within 6 bpm and BR within 2/min across five rate pairs and
  three seeds, each validity rule firing with its reason, and every scenario end to end.
- **Phase 3 (selector, worker).** The 3 s return delay, the immediate fallback, flicker staying on
  camera, stale radar treated as off, and the worker thread starting, publishing and stopping cleanly.

## 8. Public dataset results (Phase 4)

**Dataset.** [Extensive Age-Balanced and Subject-Varied mmWave Radar Dataset of Referenced Records
for Vital Signs](https://zenodo.org/records/18599983), Zenodo, CC BY 4.0. It has 110 participants
recorded with a TI IWR6843ISK(-ODS) at 60 GHz, lying and sitting, at rest and after exercise.
Recordings are 50 s long, with frames at 10 Hz, and include ECG and accelerometer data from a
chest-worn Movesense.

**Safe loading.** The radar files are Python pickles. `replay.py` loads them with an unpickler that
accepts only the two numpy constructors the files actually use, which was checked with `pickletools`.
Anything else is refused, so a tampered file can't run code.

**How it's scored.**

- Each recording is cut into 20 s windows every 10 s, the same length as the live window.
- Chest phase comes from the strongest range bin, with antennas averaged, as in the authors' example.
- Reference HR comes from ECG. A window counts only if the R-peak HR and the ECG-spectrum HR agree
  within 5 bpm, which happened in 94% of windows.
- Reference BR is the breathing-band peak of the chest accelerometer. It's derived, not counted,
  and windows that overlap the breath-hold are skipped.
- HR is scored only where the reference falls inside our 60 to 150 bpm band.

**First results** (29 Nov 2026, all 220 sitting recordings, current DSP unchanged):

| Subset | HR within 6 bpm | HR MAE | BR within 2/min | BR MAE |
|---|---|---|---|---|
| All sitting | 38% (n=728) | 14.8 bpm | 73% (n=584) | 2.3 /min |
| Rest | 47% (n=346) | 11.5 bpm | 72% (n=124) | 2.2 /min |
| Post-exercise | 30% (n=382) | 17.9 bpm | 73% (n=460) | 2.3 /min |

**What this means.**

- BR from our DSP is usable.
- HR from radar phase is much harder on real chests than on the simulator. That matches the
  literature, and it's why the module's own HR stays the shown value.
- Real-data HR SNR is low: the median is 4.6 and only about 7% of windows reach the current
  `dsp_snr_min` of 8. Those windows are more accurate (59% within 6 bpm).
- At 8, our DSP's HR will rarely be displayed on real hardware. Tune `dsp_snr_min` once the real
  module arrives.
- Simple variants made no improvement: phase differencing, best-antenna or best-bin selection,
  segment-averaged Welch, and dropping the harmonic mask. A stronger HR method is possible future
  work, such as VMD/EMD, beat-template matching or multi-antenna beamforming.

**Run it yourself:**

```
python scripts/eval_radar_dataset.py C:/Users/you/Downloads/radar_dataset/db_records.zip
python scripts/eval_radar_dataset.py <zip> --posture Lying
```

**Replay in the dashboard.** Set `radar.replay_path` to the zip in config.yaml, and optionally
`radar.replay_recording`. **Replay dataset** then appears under Source. The dataset has no
module-computed HR, presence or distance. The shown HR therefore comes from our DSP and appears only
when its SNR passes, so on most recordings the tile will show `no HR yet`. That is the honest result.

## 9. Still to build

1. **Phase 5.** Serial driver for the chosen part, and the raw-data recorder.
2. **Phase 6.** Validation with volunteers against a reference device, plus the disconnect rehearsal.

Hardware notes for buying:

- LD6002-class parts run at 1,382,400 baud. CP2102 adapters reportedly can't reach that, so use an
  FT232- or CH343-based adapter.
- The module needs 3.3 V at high current, which an adapter's 3.3 V pin may not supply.
